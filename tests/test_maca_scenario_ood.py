import json
import numbers
import os
from collections import Counter
from dataclasses import replace
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

EPYMARL_ROOT = Path(__file__).resolve().parents[1]
for path in (EPYMARL_ROOT, EPYMARL_ROOT / "src"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from envs.maca_scenario import (
    HOLDOUT_GROUPS,
    OOD_GROUPS,
    ScenarioSpec,
    build_holdout_benchmark_scenarios,
    build_map_dict,
    build_ood_benchmark_scenarios,
    clamp_train_scenario,
    coerce_scenario_spec,
    default_scenario_cache_dir,
    materialize_map_file,
    train_bound_violations,
    validate_physical,
)
from envs.maca_wrapper import MaCAWrapper, _find_maca_root
from tools import e7_ood_eval


class ScenarioSpecTest(unittest.TestCase):
    def test_clamp_and_train_bounds(self):
        original = ScenarioSpec(
            "outside", size_x=1000, size_y=655, enemy_speed=4, ally_s_missile=6,
            opponent_spec="rule:random_attack", opponent_mid_switch_spec="rule:still",
            opponent_mid_switch_step=20, benchmark_group="label",
        )
        self.assertIn("size_x=1000 not in [650, 950]", train_bound_violations(original))
        self.assertIn("opponent rule:random_attack not allowed", train_bound_violations(original))
        clamped = clamp_train_scenario(original)
        self.assertEqual(clamped, replace(
            original, size_x=950, size_y=660, enemy_speed=3, ally_s_missile=5,
            opponent_spec="rule:attack", opponent_mid_switch_spec="", opponent_mid_switch_step=0,
        ))
        self.assertEqual(train_bound_violations(clamped), [])
        self.assertEqual(clamp_train_scenario(clamped), clamped)
        policy = ScenarioSpec("policy", opponent_spec="policy:/example/run@best")
        self.assertEqual(clamp_train_scenario(policy), policy)
        self.assertEqual(train_bound_violations(policy), [])

    def test_spec_coercion_and_physical_validation(self):
        spec = coerce_scenario_spec({
            "scenario_id": "typed", "size_y": "650", "random_pos": 1,
            "enemy_s_missile": "0", "unrecognized": "ignored",
        })
        self.assertEqual(spec, ScenarioSpec("typed", size_y=650, random_pos=True, enemy_s_missile=0))
        self.assertEqual(ScenarioSpec.from_dict(spec.to_dict()), spec)
        self.assertIs(coerce_scenario_spec(spec), spec)
        with self.assertRaises(TypeError):
            coerce_scenario_spec("typed")
        validate_physical(spec)
        for changes in (
            {"size_x": 199}, {"size_y": 2001}, {"enemy_speed": 7}, {"ally_l_missile": -1},
            {"enemy_l_missile": 0}, {"ally_j_band": 5}, {"n_side2_fighters": 0},
            {"opponent_mid_switch_step": -1},
        ):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                validate_physical(replace(spec, **changes))

    def test_benchmark_groups(self):
        scenarios = build_ood_benchmark_scenarios(mid_switch_step=47)
        self.assertEqual(len(scenarios), 18)
        self.assertEqual(Counter(spec.benchmark_group for spec in scenarios), {
            "ID0": 3, "OOD1": 3, "OOD2": 3, "OOD3": 3, "OOD4": 3, "OOD5": 2, "OOD6": 1,
        })
        self.assertEqual(tuple(dict.fromkeys(s.benchmark_group for s in scenarios)), ("ID0", *OOD_GROUPS))
        self.assertEqual(len({spec.scenario_id for spec in scenarios}), 18)
        for spec in scenarios:
            with self.subTest(scenario=spec.scenario_id):
                validate_physical(spec)
                self.assertEqual((spec.n_side1_fighters, spec.n_side2_fighters), (5, 5))
                self.assertEqual(bool(train_bound_violations(spec)), spec.benchmark_group != "ID0")
        switch = scenarios[-2]
        self.assertEqual(switch.scenario_id, "OOD5_ood_unseen_switch__switch_kiting_to_focus")
        self.assertEqual(switch.opponent_spec, "rule:kiting")
        self.assertEqual(switch.opponent_mid_switch_spec, "rule:focus_fire")
        self.assertEqual(switch.opponent_mid_switch_step, 47)

    def test_frozen_holdout_benchmark_groups(self):
        scenarios = build_holdout_benchmark_scenarios(mid_switch_step=47)
        self.assertEqual(len(scenarios), 19)
        self.assertEqual(len({spec.scenario_id for spec in scenarios}), 19)
        self.assertEqual(Counter(spec.benchmark_group for spec in scenarios), {
            "ID0": 3, "H1": 3, "H2": 3, "H3": 3, "H4": 3, "H5": 3, "H6": 1,
        })
        self.assertEqual(tuple(dict.fromkeys(spec.benchmark_group for spec in scenarios)), ("ID0", *HOLDOUT_GROUPS))
        for spec in scenarios:
            with self.subTest(scenario=spec.scenario_id):
                validate_physical(spec)
        self.assertEqual(scenarios[:3], build_ood_benchmark_scenarios()[:3])
        arenas = {
            "H1": ("holdout_tall_600x1200", {"size_x": 600, "size_y": 1200}),
            "H2": ("holdout_compact_550", {"size_x": 550, "size_y": 550}),
            "H3": ("holdout_band_drop", {"ally_r_band": 1, "ally_j_band": 1, "enemy_r_band": 2, "enemy_j_band": 2}),
            "H4": ("holdout_zero_long_close", {
                "ally_l_missile": 0, "ally_s_missile": 8, "ally_speed": 2, "enemy_speed": 3,
            }),
        }
        self.assertEqual(scenarios[3:15], [
            ScenarioSpec(f"{group}_{name}__{rule}", benchmark_group=group, opponent_spec=f"rule:{rule}", **params)
            for group, (name, params) in arenas.items()
            for rule in ("attack", "focus_fire", "kiting")
        ])
        self.assertEqual(scenarios[15:], [
            ScenarioSpec("H5_holdout_unseen_opp__explore", benchmark_group="H5", opponent_spec="rule:explore"),
            ScenarioSpec(
                "H5_holdout_reverse_switch__focus_to_kiting", benchmark_group="H5",
                opponent_spec="rule:focus_fire", opponent_mid_switch_step=47, opponent_mid_switch_spec="rule:kiting",
            ),
            ScenarioSpec(
                "H5_holdout_late_switch__attack_to_random_attack", benchmark_group="H5",
                opponent_spec="rule:attack", opponent_mid_switch_step=67, opponent_mid_switch_spec="rule:random_attack",
            ),
            ScenarioSpec(
                "H6_holdout_compound_tall__focus_to_random_attack", benchmark_group="H6",
                size_x=600, size_y=1200, random_pos=True, enemy_speed=4,
                opponent_spec="rule:focus_fire", opponent_mid_switch_step=47, opponent_mid_switch_spec="rule:random_attack",
            ),
        ])

    def test_materialization_loads_as_native_map_and_reuses_cache(self):
        environment_path = Path(_find_maca_root()) / "environment"
        with patch.object(sys, "path", [str(environment_path), *sys.path]):
            from world.load_map import Map

        spec = ScenarioSpec("rect", size_x=1200, size_y=600, ally_r_band=3, enemy_speed=4)
        with tempfile.TemporaryDirectory() as directory:
            cache = Path(directory) / "maps"
            with patch.dict(os.environ, {"MACA_SCENARIO_CACHE": str(cache)}):
                self.assertEqual(default_scenario_cache_dir(), str(cache))
            path = Path(materialize_map_file(spec, cache))
            self.assertEqual(path, cache / f"scenario_{spec.map_signature()[:16]}.map")
            mtime = path.stat().st_mtime_ns
            self.assertEqual(materialize_map_file(spec, cache), str(path))
            metadata_only = replace(
                spec, scenario_id="same_map", random_pos=True, benchmark_group="tag",
                opponent_spec="rule:kiting", opponent_mid_switch_step=5,
                opponent_mid_switch_spec="rule:focus_fire",
            )
            self.assertEqual(materialize_map_file(metadata_only, cache), str(path))
            self.assertEqual(path.stat().st_mtime_ns, mtime)
            self.assertNotEqual(materialize_map_file(replace(spec, enemy_s_missile=3), cache), str(path))

            arena_map = Map(path)
            self.assertEqual(arena_map.get_map_size(), (1200, 600))
            self.assertEqual(arena_map.get_unit_num(), (0, 5, 0, 5))
            ally_det, allies, enemy_det, enemies = arena_map.get_unit_property_list()
            self.assertEqual((ally_det, enemy_det), ([], []))
            self.assertEqual(allies, [
                {"speed": 3, "r_band": 3, "j_band": 2, "l_missile_num": 2, "s_missile_num": 4}
            ] * 5)
            self.assertEqual(enemies, [
                {"speed": 4, "r_band": 2, "j_band": 2, "l_missile_num": 2, "s_missile_num": 4}
            ] * 5)
            self.assertEqual(json.loads(path.read_text()), build_map_dict(spec))


class ScenarioWrapperTest(unittest.TestCase):
    def make_wrapper(self, **kwargs):
        cache = tempfile.TemporaryDirectory()
        self.addCleanup(cache.cleanup)
        env = MaCAWrapper(map_name="5v5", time_limit=300, scenario_cache_dir=cache.name, **kwargs)
        self.addCleanup(env.close)
        return env

    def test_switch_and_restore_with_fixed_dimensions(self):
        env = self.make_wrapper(opponent_mid_switch_step=7, opponent_mid_switch_spec="rule:focus_fire")
        source_path = env.map_path
        source_agent = env._opponent_agent
        dimensions = (env.get_obs_size(), env.get_state_size(), env.get_total_actions())
        scenarios = build_ood_benchmark_scenarios()
        rect, loadout = scenarios[6], scenarios[12]
        for spec, options in (
            (rect, {"scenario_spec": rect.to_dict(), "opponent_spec": "rule:kiting"}),
            (loadout, {"scenario_spec": loadout}),
            (ScenarioSpec("source"), {"scenario_spec": "source"}),
        ):
            with self.subTest(scenario=spec.scenario_id):
                old_arena = env._env
                obs, _ = env.reset(seed=13, options=options)
                self.assertIsNot(env._env, old_arena)
                self.assertEqual(env.scenario_id, spec.scenario_id)
                self.assertEqual((env.size_x, env.size_y), (spec.size_x, spec.size_y))
                self.assertEqual((env.side2_codec.size_x, env.side2_codec.size_y), (spec.size_x, spec.size_y))
                self.assertEqual(env.episode_limit, 300)
                self.assertEqual(env._env.env.max_step, 300)
                self.assertEqual((env.get_obs_size(), env.get_state_size(), env.get_total_actions()), dimensions)
                self.assertEqual(np.asarray(obs).shape, (5, dimensions[0]))
                self.assertEqual(env.get_state().shape, (dimensions[1],))
                self.assertEqual(env._side1_raw["fighter_obs_list"][0]["l_missile_left"], spec.ally_l_missile)
                self.assertEqual(env.enemy_fgt_props[0]["speed"], spec.enemy_speed)
                self.assertEqual(env._side2_raw["fighter_obs_list"][0]["l_missile_left"], spec.enemy_l_missile)
                self.assertEqual((env.side1_codec.max_s_missile, env.side2_codec.max_l_missile), (4.0, 2.0))
                self.assertEqual(obs[0][12], spec.ally_s_missile / 4.0)
                self.assertEqual(env.opponent_spec, options.get("opponent_spec", spec.opponent_spec))
                context = env.get_card_context()
                self.assertEqual(context["first_kill_step"], -1)
                self.assertEqual(context["ally_l_missiles_left_frac"], 1.0)
                self.assertEqual(context["ally_s_missiles_left_frac"], 1.0)
                self.assertEqual(context["scenario_id"], spec.scenario_id)
                descriptor = env.get_card_env_descriptor()
                self.assertEqual(
                    (descriptor["scenario_id"], descriptor["size_x"], descriptor["size_y"], descriptor["random_pos"]),
                    (spec.scenario_id, spec.size_x, spec.size_y, False),
                )
        self.assertEqual(env.map_path, source_path)
        self.assertIs(env._opponent_agent, source_agent)
        self.assertEqual((env.opponent_mid_switch_step, env.opponent_mid_switch_spec), (7, "rule:focus_fire"))
        self.assertEqual(set(env._rule_cache), {("attack", 800, 800), ("kiting", 1200, 600)})

        rng = np.random.default_rng(12)
        first_kill_step = None
        for step in range(1, env.episode_limit + 1):
            actions = [rng.choice(np.flatnonzero(mask)) for mask in env.get_avail_actions()]
            _, _, done, truncated, info = env.step(actions)
            if first_kill_step is None and env._last_step_enemy_kills:
                first_kill_step = step
            if done or truncated:
                break
        self.assertTrue(done)
        self.assertTrue(all(isinstance(value, numbers.Real) for value in info.values()))
        self.assertNotIn("scenario_id", info)
        self.assertEqual(info["first_kill_step"], first_kill_step or env.episode_limit)
        for key in ("ally_l_missiles_left_frac", "ally_s_missiles_left_frac"):
            self.assertGreaterEqual(info[key], 0.0)
            self.assertLessEqual(info[key], 1.0)
            self.assertEqual(env.get_card_context()[key], info[key])

    def test_spawn_toggle_preserves_arena_and_rng(self):
        env = self.make_wrapper(seed=13)
        scenario = ScenarioSpec("fixed")
        env.reset(options={"scenario_spec": scenario})
        arena = env._env
        rng = arena.env.random_obj
        random_spawn = replace(scenario, scenario_id="random", random_pos=True)
        env.reset(options={"scenario_spec": random_spawn})
        self.assertIs(env._env, arena)
        self.assertIs(env._env.env.random_obj, rng)
        self.assertTrue(env.random_pos)
        self.assertTrue(env._env.env.random_pos)
        env.reset(options={"scenario_spec": None})
        self.assertEqual(env.scenario_id, "random")
        env.reset(options={"scenario_spec": scenario})
        self.assertIs(env._env, arena)
        self.assertFalse(env.random_pos)
        self.assertFalse(env._env.env.random_pos)

        bigger = replace(random_spawn, size_x=1000)
        env.reset(options={"scenario_spec": bigger})
        self.assertIsNot(env._env, arena)
        first_seed = env._env.env.random_seed
        env.reset(options={"scenario_spec": "source"})
        env.reset(options={"scenario_spec": bigger})
        self.assertNotEqual(env._env.env.random_seed, first_seed)

    def test_unit_count_mismatch_keeps_source_arena(self):
        env = self.make_wrapper()
        arena = env._env
        with self.assertRaisesRegex(ValueError, "fighter counts"):
            env.reset(options={"scenario_spec": ScenarioSpec("3v5", n_side1_fighters=3)})
        self.assertIs(env._env, arena)
        self.assertEqual(env.scenario_id, "source")

    def test_legacy_reset_paths_are_equal(self):
        with tempfile.TemporaryDirectory() as directory, patch.dict(
            os.environ, {"MACA_SCENARIO_CACHE": directory}
        ):
            env = MaCAWrapper(map_name="5v5", random_pos=True)
            self.addCleanup(env.close)
            obs, _ = env.reset(seed=67)
            same_obs, _ = env.reset(seed=67, options=None)
            np.testing.assert_array_equal(obs, same_obs)
            self.assertNotIn("scenario_id", env.get_card_env_descriptor())

            env.reset(options={"scenario_spec": "source"})
            descriptor = env.get_card_env_descriptor()
            self.assertEqual(descriptor["scenario_id"], "source")
            self.assertTrue(descriptor["random_pos"])


class OODEvalTest(unittest.TestCase):
    def test_rule_competitor_report(self):
        manifest = [{"name": "attack", "group": "rules", "spec": "rule:attack"}]
        with tempfile.TemporaryDirectory() as directory, patch.dict(
            os.environ, {"MACA_SCENARIO_CACHE": directory}
        ):
            report = e7_ood_eval.run_evaluation(
                manifest, episodes=1, workers=1, scenario_filter=("ID0", "OOD2"),
            )
        self.assertEqual(report["suite"], "e7")
        self.assertEqual(report["time_limit"], 300)
        self.assertEqual(len(report["scenarios"]), 6)
        self.assertEqual(len(report["results"]), 6)
        group = report["by_group"]["rules"]
        self.assertEqual(set(group["benchmark"]), {"ID0", "OOD2"})
        self.assertIn("win_rate_std", group["benchmark"]["ID0"])
        self.assertEqual(group["OOD_mean"]["win_rate_mean"], group["benchmark"]["OOD2"]["win_rate_mean"])
        self.assertAlmostEqual(
            group["ood_drop"]["win_rate"],
            group["benchmark"]["ID0"]["win_rate_mean"] - group["OOD_mean"]["win_rate_mean"],
        )
        self.assertEqual(group["per_group_drop"]["OOD2"], group["ood_drop"])
        self.assertNotIn("win_rate_std", report["by_competitor"]["attack"]["benchmark"]["ID0"])
        json.dumps(report, allow_nan=False)

    def test_filtered_holdout_evaluation(self):
        manifest = [{"name": "attack", "group": "rules", "spec": "rule:attack"}]
        with tempfile.TemporaryDirectory() as directory, patch.dict(
            os.environ, {"MACA_SCENARIO_CACHE": directory}
        ):
            report = e7_ood_eval.run_evaluation(
                manifest, suite="holdout", episodes=1, workers=1, time_limit=24, mid_switch_step=2,
                scenario_filter=["ID0", "H3", "H5"],
            )
        self.assertEqual(report["suite"], "holdout")
        self.assertEqual(Counter(row["benchmark_group"] for row in report["results"]), {"ID0": 3, "H3": 3, "H5": 3})
        h5_rows = [row for row in report["results"] if row["benchmark_group"] == "H5"]
        self.assertEqual([row["switched_episodes"] for row in h5_rows], [0, 1, 1])
        for summary in (report["by_group"]["rules"], report["by_competitor"]["attack"]):
            benchmark = summary["benchmark"]
            self.assertEqual(tuple(benchmark), ("ID0", "H3", "H5"))
            self.assertEqual(set(summary["per_group_drop"]), {"H3", "H5"})
            for metric in ("win_rate", "score_rate"):
                mean_key = f"{metric}_mean"
                expected_mean = (benchmark["H3"][mean_key] + benchmark["H5"][mean_key]) / 2
                self.assertAlmostEqual(summary["OOD_mean"][mean_key], expected_mean)
                self.assertAlmostEqual(summary["ood_drop"][metric], benchmark["ID0"][mean_key] - expected_mean)
                for group in ("H3", "H5"):
                    self.assertAlmostEqual(
                        summary["per_group_drop"][group][metric], benchmark["ID0"][mean_key] - benchmark[group][mean_key],
                    )
        json.dumps(report, allow_nan=False)

    def test_scenario_id_filter_switch_and_missing_id0(self):
        manifest = [{"name": "attack", "group": "rules", "spec": "rule:attack"}]
        scenario_id = "OOD5_ood_unseen_switch__switch_kiting_to_focus"
        with tempfile.TemporaryDirectory() as directory, patch.dict(
            os.environ, {"MACA_SCENARIO_CACHE": directory}
        ):
            report = e7_ood_eval.run_evaluation(
                manifest, episodes=1, workers=1, time_limit=4, mid_switch_step=2,
                scenario_filter=(scenario_id,),
            )
        row, = report["results"]
        self.assertEqual(row["scenario"], scenario_id)
        self.assertEqual(row["switched_episodes"], 1)
        self.assertEqual(row["mean_ep_len"], 4)
        self.assertEqual(row["mean_first_kill_step"], 4)
        self.assertIsNone(report["by_group"]["rules"]["ood_drop"]["win_rate"])
        self.assertIsNone(report["by_group"]["rules"]["per_group_drop"]["OOD5"])
        json.dumps(report, allow_nan=False)


if __name__ == "__main__":
    unittest.main()
