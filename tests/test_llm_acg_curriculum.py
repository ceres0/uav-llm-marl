import json
from collections import Counter
from dataclasses import asdict, replace
from pathlib import Path
import random
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, Mock, patch

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
for path in (ROOT, ROOT / "src"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from envs.maca_opponent_pool import OpponentPool
from envs.maca_scenario import ScenarioSpec, train_bound_violations, validate_physical
from envs.maca_wrapper import MaCAWrapper
from llm_marl.curriculum_designer import (
    CurriculumConfig,
    CurriculumDesigner,
    CurriculumEntry,
    trust_region_project,
    zpd_regret_score,
)
from llm_marl.llm_client import CardLLMError, LLMCompletionResult
from llm_marl.runtime import CardRuntime
from runners.parallel_runner import ParallelRunner, env_worker
from tools import run_llm_acg_suite as suite

OPPONENTS = ("rule:attack", "rule:focus_fire", "rule:kiting")


def client_with(*proposals):
    return Mock(**{"complete_json.return_value": LLMCompletionResult(
        200, json.dumps({"diagnosis": "Intermediate settings have room to improve.", "proposals": proposals}),
        {}, {"total_tokens": 65},
    )})


def designer_for(mode, **overrides):
    config = CurriculumConfig(enabled=True, mode=mode, warm_start_steps=0, warm_start_winrate=0)
    config_args = {key: overrides.pop(key) for key in asdict(config) if key in overrides}
    return CurriculumDesigner(replace(config, **config_args), **overrides)


def record_results(designer, spec, wins, episodes, **info):
    for index in range(episodes):
        designer.record_episode(spec, {"battle_won": index < wins, **info}, ep_len=99,
                                mean_engage_distance=0.31)


class CurriculumDesignerTests(unittest.TestCase):
    def assert_train_arena(self, spec):
        validate_physical(spec)
        # ScenarioSpec stores one Bernoulli draw. The entry carries the bounded probability.
        self.assertFalse(train_bound_violations(replace(spec, random_pos=False)))

    def test_warmup_macro_average_and_raw_activation(self):
        designer = designer_for("llm_acg", warm_start_steps=400000, warm_start_winrate=0.40,
                                llm_client=client_with({"size_x": 900}))
        source = ScenarioSpec("source")
        record_results(designer, source, 0, 32)
        for opponent in OPPONENTS[1:]:
            record_results(designer, replace(source, opponent_spec=opponent), 3, 4)
        self.assertEqual(designer.anchor_winrate(), 0.5)
        self.assertFalse(designer.is_active(399999))
        self.assertEqual({spec.scenario_id for spec in designer.sample_batch(32, 399999)}, {"source"})
        self.assertIsNone(designer.maybe_update(399999))
        self.assertIsNotNone(designer.maybe_update(400000))
        self.assertTrue(designer.is_active(400000))
        self.assertIsNone(designer.maybe_update(549999))
        self.assertIsNotNone(designer.maybe_update(550000))

        low = designer_for("plr_only", warm_start_steps=400000, warm_start_winrate=0.40)
        record_results(low, source, 1, 16)
        self.assertFalse(low.is_active(400000))
        self.assertEqual({spec.scenario_id for spec in low.sample_batch(32, 400000)}, {"source"})
        self.assertTrue(low.is_active(400000, test_source_winrate=0.45))
        self.assertTrue(designer_for("llm_raw", llm_client=client_with({"size_x": 900})).is_active(0))
        disabled = CurriculumDesigner({"enabled": False, "mode": "llm_raw"})
        self.assertFalse(disabled.is_active(1000000))
        self.assertIsNone(disabled.maybe_update(1000000))
        self.assertEqual({spec.scenario_id for spec in disabled.sample_batch(4, 1000000)}, {"source"})

    def test_collapse_pause_hysteresis_and_test_winrate(self):
        designer = designer_for("plr_only", warm_start_winrate=0.40, collapse_pause_winrate=0.20)
        spec = ScenarioSpec("source")
        record_results(designer, spec, 16, 32)
        self.assertTrue(designer.is_active(0))
        record_results(designer, spec, 4, 32)
        self.assertTrue(designer.is_active(1, test_source_winrate=0.25))
        self.assertFalse(designer.is_active(2, test_source_winrate=0.19))
        self.assertEqual({spec.scenario_id for spec in designer.sample_batch(24, 2)}, {"source"})
        self.assertIsNone(designer.maybe_update(2, test_source_winrate=0.50))
        record_results(designer, spec, 12, 32)
        self.assertFalse(designer.is_active(3))
        record_results(designer, spec, 13, 32)
        self.assertTrue(designer.is_active(4))

    def test_trust_region_projection_and_frontier_evidence(self):
        baseline = CurriculumEntry("source").arena_params()
        extreme = CurriculumEntry("extreme", size_x=1200, size_y=500, random_pos_prob=0.95,
                                  enemy_speed=5, ally_s_missile=7, opponent_spec="rule:random_attack")
        entry, clipped = trust_region_project(extreme, baseline)
        self.assertEqual((entry.size_x, entry.size_y, entry.random_pos_prob), (900, 700, 0.20))
        self.assertEqual((entry.enemy_speed, entry.ally_s_missile, entry.opponent_spec), (3, 5, ""))
        self.assertEqual(clipped["size_x"], (1200, 900))
        self.assertEqual(clipped["opponent_spec"], ("rule:random_attack", ""))
        self.assert_train_arena(entry.to_scenario_spec(random.Random(1), OPPONENTS[0]))
        narrow, _ = trust_region_project(extreme, baseline, max_delta={"size_x": 15, "size_y": 15})
        self.assertEqual((narrow.size_x, narrow.size_y), (810, 790))

        client = client_with({"size_x": 1200, "size_y": 500, "opponent_slot": "opp_0"})
        designer = designer_for("llm_acg", llm_client=client, update_interval_steps=1)
        designer.maybe_update(0)
        first = next(iter(designer.llm_frontier.values()))
        spec = first.to_scenario_spec(random.Random(0), OPPONENTS[0])
        record_results(designer, spec, 5, 15)
        second = designer.maybe_update(1)
        self.assertIn(first.entry_id, designer.plr_pool)
        self.assertNotIn(first.entry_id, designer.llm_frontier)
        self.assertEqual(set(designer.llm_frontier), {entry["entry_id"] for entry in second["proposals"]})
        self.assertEqual(designer.frontier_hi, baseline)
        designer.record_episode(spec, {"battle_won": 0})
        designer.maybe_update(2)
        self.assertEqual((designer.frontier_hi["size_x"], designer.frontier_lo["size_y"]), (900, 700))
        latest = list(designer.llm_frontier.values())[-1]
        self.assertEqual((latest.size_x, latest.size_y), (950, 650))
        record_results(designer, latest.to_scenario_spec(random.Random(0), OPPONENTS[0]), 0, 16)
        designer.maybe_update(3)
        self.assertEqual((designer.frontier_hi["size_x"], designer.frontier_lo["size_y"]), (900, 700))

    def test_sampling_mix_and_raw_ablation(self):
        client = client_with({"size_x": 1200, "random_pos_prob": 0.99, "opponent_slot": "opp_2"})
        designer = designer_for("llm_acg", llm_client=client, seed=42)
        designer.maybe_update(0)
        counts = Counter(spec.scenario_id.split("_")[0] for spec in designer.sample_batch(2000, 1))
        for branch, ratio in (("source", 0.35), ("plr", 0.35), ("llm", 0.30)):
            self.assertAlmostEqual(counts[branch] / 2000, ratio, delta=0.05)
        self.assertGreaterEqual(counts["source"], 600)
        pool = OpponentPool({"protocol": "p1", "rules": OPPONENTS}, seed=0)
        with_pool = designer.sample_batch(96, 1, opponent_pool=pool)
        self.assertEqual({spec.opponent_spec for spec in with_pool if spec.scenario_id == "source"}, {OPPONENTS[0]})
        self.assertEqual({spec.opponent_spec for spec in with_pool if spec.scenario_id.startswith("llm_")}, {OPPONENTS[2]})

        raw = designer_for("llm_raw", llm_client=client, update_interval_steps=1)
        self.assertEqual({spec.scenario_id for spec in raw.sample_batch(4, 0)}, {"source"})
        raw.maybe_update(0)
        batch = raw.sample_batch(2000, 1)
        self.assertTrue(all(spec.scenario_id.startswith("llm_") and spec.size_x == 950 for spec in batch))
        self.assertEqual(next(iter(raw.llm_frontier.values())).random_pos_prob, 0.7)
        record_results(raw, batch[0], 0, 16)
        record_results(raw, ScenarioSpec("source"), 1, 1)
        second = raw.maybe_update(1)
        self.assertNotIn(batch[0].scenario_id, raw.llm_frontier)
        self.assertEqual(set(raw.llm_frontier), {entry["entry_id"] for entry in second["proposals"]})
        _, prompt = raw._prompts({}, 3)
        self.assertEqual([row["scenario_features"]["size_x"] for row in json.loads(prompt)["windows"]], [800])
        self.assertEqual(raw.reverts_count, 0)
        self.assertFalse(raw.plr_pool)
        self.assertEqual(raw.frontier_hi, CurriculumEntry("source").arena_params())

        second_spec = raw.sample_batch(1, 1)[0]
        record_results(raw, second_spec, 0, 1)
        client.complete_json.side_effect = CardLLMError("offline")
        fallback = raw.maybe_update(2)
        self.assertTrue(fallback["fallback_used"])
        self.assertNotIn(second_spec.scenario_id, raw.llm_frontier)
        self.assertEqual(set(raw.llm_frontier), {entry["entry_id"] for entry in fallback["proposals"]})
        _, prompt = raw._prompts({}, 3)
        self.assertEqual([row["scenario_features"]["size_x"] for row in json.loads(prompt)["windows"]], [800])

    def test_telemetry_uses_recent_64_samples(self):
        designer = designer_for("llm_raw", llm_client=client_with({
            "size_x": 900, "size_y": 700, "random_pos_prob": 0.7,
        }))
        telemetry = designer.get_telemetry(0)
        self.assertEqual((telemetry["curr/mean_size_x"], telemetry["curr/mean_size_y"],
                          telemetry["curr/random_pos_rate"]), (800.0, 800.0, 0.0))

        designer.sample_batch(48, 0)
        designer.maybe_update(1)
        batch = designer.sample_batch(40, 1)
        telemetry = designer.get_telemetry(1)
        self.assertEqual(telemetry["curr/mean_size_x"], (24 * 800 + 40 * 900) / 64)
        self.assertEqual(telemetry["curr/mean_size_y"], (24 * 800 + 40 * 700) / 64)
        self.assertEqual(telemetry["curr/random_pos_rate"], sum(spec.random_pos for spec in batch) / 64)

    def test_zpd_reverts_and_blind_prompt(self):
        self.assertEqual(zpd_regret_score(None), 1.0)
        self.assertEqual(zpd_regret_score(0.5), 1.0)
        self.assertAlmostEqual(zpd_regret_score(0.0, status="too_hard"), 0.0025)
        self.assertAlmostEqual(zpd_regret_score(1.0, status="mastered"), 0.01)
        private = "policy:/var/private/snapshots/truth@best"
        client = client_with({"size_x": 900, "random_pos_prob": 0.2, "opponent_slot": "opp_0",
                              "rationale": f"Do not replay {OPPONENTS[0]} or {private}"})
        designer = designer_for("llm_acg", llm_client=client, default_opponents=(*OPPONENTS, private),
                                update_interval_steps=1)
        designer.maybe_update(0)
        entry = next(iter(designer.llm_frontier.values()))
        record_results(designer, entry.to_scenario_spec(random.Random(1), OPPONENTS[0]), 1, 16,
                       isolated_deaths=1, first_kill_step=42)
        record_results(designer, ScenarioSpec("source", opponent_spec=private), 1, 1)
        summary = designer.maybe_update(1, opponent_styles={OPPONENTS[0]: "evasive_kiting", private: private})
        self.assertEqual(designer.plr_pool[entry.entry_id].status, "too_hard")
        self.assertEqual(designer.reverts_count, 1)
        halfstep = next(entry for entry in designer.plr_pool.values() if entry.source == "revert_halfstep")
        self.assertEqual((halfstep.size_x, halfstep.random_pos_prob, halfstep.opponent_spec), (850, 0.1, OPPONENTS[0]))
        system, user = client.complete_json.call_args.args
        for spec in (*OPPONENTS, private, "/var/private/snapshots/truth"):
            self.assertNotIn(spec, system + user)
        prompt = json.loads(user)
        failure = prompt["previous_reverts"][0]["failure_diagnostics"][0]
        self.assertEqual(failure["opponent_slot"], "opp_0")
        self.assertEqual(failure["win_rate"], 0.0625)
        self.assertEqual(failure["isolated_loss_rate"], 0.9375)
        self.assertEqual(failure["mean_first_kill_step"], 42)
        self.assertEqual(failure["mean_engage_distance"], 0.31)
        self.assertEqual(prompt["opponents"][0]["inferred_style"], "evasive_kiting")
        self.assertEqual(prompt["opponents"][-1]["inferred_style"], "unknown")
        self.assertEqual(summary["revert_diagnostics"], prompt["previous_reverts"])
        designer.maybe_update(2)
        self.assertEqual(designer.reverts_count, 1)

    def test_llm_fallback_audit_and_success(self):
        for bad in ("not json", '{"diagnosis":"none","proposals":[]}',
                    SimpleNamespace(content={"malformed": True}), CardLLMError("offline")):
            with self.subTest(bad=bad), tempfile.TemporaryDirectory() as temp:
                output = Path(temp)
                client = client_with({"size_y": 850})
                if isinstance(bad, Exception):
                    client.complete_json.side_effect = bad
                else:
                    client.complete_json.return_value = bad
                designer = designer_for("llm_acg", output_dir=temp, llm_client=client, update_interval_steps=1)
                result = designer.maybe_update(0)
                self.assertTrue(result["fallback_used"])
                self.assertEqual(designer.llm_fallbacks, 1)
                self.assertTrue(designer.plr_pool)
                for entry in designer.plr_pool.values():
                    self.assert_train_arena(entry.to_scenario_spec(random.Random(0), OPPONENTS[0]))
                call_dir = output / "curriculum_llm_calls" / "call_0001"
                self.assertEqual({file.name for file in call_dir.iterdir()}, {"prompt.txt", "response.txt", "error.txt"})
                call = json.loads((output / "curriculum_llm_calls.jsonl").read_text())
                self.assertEqual(call["status"], "error")
                self.assertTrue(call["fallback_used"])
                self.assertGreaterEqual(call["latency_seconds"], 0)
                self.assertEqual(json.loads((output / "curriculum_history.jsonl").read_text())["call_id"], "call_0001")
                success = designer_for("llm_acg", output_dir=temp, llm_client=client_with({"size_x": 810}))
                self.assertFalse(success.maybe_update(1)["fallback_used"])
                calls = (output / "curriculum_llm_calls.jsonl").read_text().splitlines()
                self.assertEqual(json.loads(calls[-1])["token_usage"], {"total_tokens": 65})
                self.assertTrue((call_dir.with_name("call_0002") / "parsed.json").is_file())

    def test_llm_configuration_fallback_and_fail_fast(self):
        cfg = CurriculumConfig.from_dict({"mode": " LLM_ACG ", "llm_env_file": ""},
                                         fallback_llm_env_file="local.env", fallback_llm_model="test")
        self.assertEqual((cfg.mode, cfg.llm_env_file, cfg.llm_model), ("llm_acg", "local.env", "test"))
        with patch("llm_marl.curriculum_designer.load_llm_config", side_effect=FileNotFoundError("missing")) as load:
            with self.assertRaises(CardLLMError):
                designer_for("llm_acg")
            deferred = designer_for("llm_raw", validate_llm_on_init=False)
            self.assertEqual(load.call_count, 1)
            self.assertTrue(deferred.maybe_update(0)["fallback_used"])
            self.assertTrue(all(spec.scenario_id != "source" for spec in deferred.sample_batch(10, 1)))

    def test_udr_and_plr_use_legal_arenas_without_llm(self):
        client = Mock()
        udr = designer_for("udr", llm_client=client, seed=22, default_opponents=(OPPONENTS[1],))
        self.assertIsNotNone(udr.maybe_update(0))
        batch = udr.sample_batch(300, 1)
        self.assertEqual({spec.scenario_id for spec in batch}, {"udr"})
        self.assertEqual({spec.opponent_spec for spec in batch}, {OPPONENTS[1]})
        for spec in batch:
            self.assert_train_arena(spec)
        self.assertEqual({spec.random_pos for spec in batch}, {True, False})

        plr = designer_for("plr_only", llm_client=client, seed=12, anchor_weight=0,
                           proposals_per_update=0, default_opponents=(OPPONENTS[0],))
        plr.plr_pool.update({
            "medium": CurriculumEntry("medium", size_x=810, source="plr_rand"),
            "easy": CurriculumEntry("easy", size_x=820, source="plr_rand"),
        })
        record_results(plr, ScenarioSpec("medium", size_x=810), 10, 20)
        record_results(plr, ScenarioSpec("easy", size_x=820), 19, 20)
        plr.maybe_update(0)
        self.assertEqual(plr.plr_pool["easy"].status, "mastered")
        counts = Counter()
        for spec in plr.sample_batch(500, 1):
            counts[spec.scenario_id] += 1
            self.assert_train_arena(spec)
        self.assertGreater(counts["medium"], 5 * counts["easy"])
        telemetry = plr.get_telemetry(1)
        self.assertEqual(set(telemetry), {
            "curr/active", "curr/pool_size", "curr/anchor_wr", "curr/mean_size_x", "curr/mean_size_y",
            "curr/random_pos_rate", "curr/reverts", "curr/llm_calls", "curr/llm_fallbacks",
        })
        self.assertTrue(all(type(value) is float for value in telemetry.values()))
        client.complete_json.assert_not_called()


class CurriculumIntegrationTests(unittest.TestCase):
    def test_runner_records_training_diagnostics_and_restores_source(self):
        runner = ParallelRunner.__new__(ParallelRunner)
        runner.args = SimpleNamespace(common_reward=True, render=False, test_nepisode=1, runner_log_interval=50,
                                      env_args={"opponent_policy": "attack"})
        runner.batch_size = 1
        runner.t_env = runner.log_train_stats_t = 0
        runner.train_returns, runner.test_returns = [], []
        runner.train_stats, runner.test_stats = {}, {}
        runner.scheme, runner.card_runtime = {}, None
        runner.logger = Mock()
        runner.set_opponent_pool(None, test_opponent_spec=OPPONENTS[1])
        fields = {"state": [0], "avail_actions": [1], "obs": [0]}
        terminal_info = {"battle_won": 1}
        first = {**fields, "reward": 0, "terminated": False, "info": {}, "card_context": {"engage_distance": 0.2}}
        final_context = {"engage_distance": 0.6, "opponent_spec": OPPONENTS[2]}
        end = {**first, "terminated": True, "info": terminal_info, "card_context": final_context}
        connection = Mock(**{"recv.side_effect": [fields, first, end, {}, fields, end, {}, fields]})
        runner.parent_conns = (connection,)
        runner.mac = Mock(**{"select_actions.return_value": torch.zeros((1, 1), dtype=torch.long)})
        runner.new_batch = Mock(return_value=MagicMock())
        runner.new_batch.return_value.__getitem__.return_value = torch.ones((1, 3, 1, 1), dtype=torch.long)
        spec = ScenarioSpec("arena", size_x=900, opponent_spec=OPPONENTS[2])
        designer = Mock(**{"sample_batch.return_value": [spec]})
        runner.set_curriculum_designer(designer)
        runner.run()
        self.assertEqual(connection.send.call_args_list[0].args, (
            ("reset", {"scenario_spec": spec.to_dict(), "opponent_spec": OPPONENTS[2]}),
        ))
        designer.record_episode.assert_called_once_with(spec, terminal_info, ep_len=2,
                                                        mean_engage_distance=0.4, card_context=final_context)
        runner.run(test_mode=True)
        self.assertEqual(connection.send.call_args_list[4].args, (
            ("reset", {"scenario_spec": "source", "opponent_spec": OPPONENTS[1]}),
        ))
        self.assertEqual(designer.record_episode.call_count, 1)
        runner.set_curriculum_designer(None)
        runner.set_opponent_pool(None)
        runner.reset(test_mode=True)
        connection.send.assert_called_with(("reset", {"scenario_spec": "source", "opponent_spec": OPPONENTS[0]}))

    def test_worker_emits_context_for_curriculum_only(self):
        remote = Mock(**{"recv.side_effect": [("reset", None), ("step", [0]), ("close", None)]})
        env = Mock(**{"step.return_value": (None, 0, True, False, {}),
                      "get_card_context.return_value": {"engage_distance": 0.4}})
        env_worker(remote, SimpleNamespace(x=lambda: env), curriculum_active=True)
        self.assertEqual(remote.send.call_count, 2)
        for call in remote.send.call_args_list:
            self.assertEqual(call.args[0]["card_context"], {"engage_distance": 0.4})
            self.assertNotIn("card_env_descriptor", call.args[0])

    def test_real_wrapper_curriculum_roundtrip(self):
        with tempfile.TemporaryDirectory() as temp:
            env = MaCAWrapper(map_name="5v5", time_limit=300, scenario_cache_dir=temp, seed=13)
            self.addCleanup(env.close)
            source_path = env.map_path
            designer = designer_for("llm_acg", warm_start_steps=10, warm_start_winrate=0.40, anchor_weight=0,
                                    plr_weight=0, llm_weight=1, seed=7, max_band=2, llm_client=client_with({
                                        "size_x": 900, "ally_r_band": 3, "enemy_r_band": 3,
                                        "ally_j_band": 3, "enemy_j_band": 3,
                                    }))
            source = designer.sample_batch(1, 0)[0]
            self.assertEqual(source.scenario_id, "source")
            env.reset(options={"scenario_spec": "source", "opponent_spec": source.opponent_spec})
            record_results(designer, source, 9, 16)
            self.assertIsNotNone(designer.maybe_update(10))
            spec = designer.sample_batch(1, 10)[0]
            self.assertEqual((spec.ally_r_band, spec.enemy_r_band, spec.ally_j_band, spec.enemy_j_band), (2, 2, 2, 2))
            env.reset(options={"scenario_spec": spec.to_dict(), "opponent_spec": spec.opponent_spec})
            self.assertEqual((env.scenario_id, env.size_x), (spec.scenario_id, 900))
            rng = np.random.default_rng(8)
            distances = []
            for step in range(1, env.episode_limit + 1):
                actions = [rng.choice(np.flatnonzero(mask)) for mask in env.get_avail_actions()]
                _, _, done, truncated, info = env.step(actions)
                context = env.get_card_context()
                distances.append(context["engage_distance"])
                if done or truncated:
                    break
            self.assertTrue(done or truncated)
            designer.record_episode(spec.to_dict(), info, ep_len=step, mean_engage_distance=float(np.mean(distances)),
                                    card_context=context)
            _, user = designer._prompts({}, 3)
            diagnostic = next(row for row in json.loads(user)["windows"] if row["scenario_features"]["size_x"] == 900)
            for key, expected in (("episodes", 1), ("mean_ep_len", step),
                                  ("mean_first_kill_step", info["first_kill_step"]),
                                  ("mean_ally_l_left_frac", info["ally_l_missiles_left_frac"]),
                                  ("mean_ally_s_left_frac", info["ally_s_missiles_left_frac"])):
                self.assertAlmostEqual(diagnostic[key], expected, places=4)
            env.reset(options={"scenario_spec": "source", "opponent_spec": OPPONENTS[0]})
            self.assertEqual((env.map_path, env.scenario_id, env.size_x), (source_path, "source", 800))

    def test_runtime_style_is_read_only(self):
        runtime = CardRuntime.__new__(CardRuntime)
        profile = SimpleNamespace(opponent_style="evasive_kiting")
        runtime._opponent_profile_for = Mock(side_effect=[profile, None, SimpleNamespace(opponent_style="")])
        self.assertEqual(runtime.current_opponent_style(OPPONENTS[0]), "evasive_kiting")
        self.assertEqual(runtime.current_opponent_style(), "unknown")
        self.assertEqual(runtime.current_opponent_style(), "unknown")
        self.assertEqual(profile.opponent_style, "evasive_kiting")

    def test_yaml_and_dry_runs(self):
        def load(relative_path):
            return yaml.load((ROOT / "src" / "config" / relative_path).read_text(), Loader=yaml.FullLoader)

        self.assertEqual(load("default.yaml")["curriculum"], asdict(CurriculumConfig()))
        base = load("algs/Finetuned-LLM-OA-QMIX.yaml")
        acg = load("algs/Finetuned-LLM-ACG-OA-QMIX.yaml")
        self.assertEqual({key: acg[key] for key in base if key != "name"}, {
            key: value for key, value in base.items() if key != "name"
        })
        self.assertTrue(acg["curriculum"]["enabled"])
        self.assertEqual(acg["curriculum"]["mode"], "llm_acg")
        self.assertEqual(acg["env_args"]["time_limit"], 300)
        jobs, _ = suite.build_suite_jobs(protocol="p2")
        expected = ["B5_single", "B5_UDR", "B5_PLR", "Ours_LLM_ACG", "Abl_LLM_Raw", "B2_LLM_ACG"]
        self.assertEqual([job["method"] for job in jobs], expected)
        self.assertTrue(all("opponent_pool.protocol=p2" in job["extra"] for job in jobs))
        intervals = {
            "save_model_interval=500000", "log_interval=50000", "runner_log_interval=50000",
            "learner_log_interval=50000",
        }
        for job in jobs:
            self.assertTrue(intervals.issubset(job["extra"]), job["label"])
        self.assertNotIn("card.opponent.profile.per_opponent=True", jobs[-1]["extra"])
        command = [sys.executable, str(ROOT / "tools" / "run_llm_acg_suite.py"), "--dry-run", "--seeds", "42"]
        for extra, included in (([], expected), (["--methods", "B5_single,Ours_LLM_ACG"], [expected[0], expected[3]])):
            result = subprocess.run(command + extra, cwd=ROOT, capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual([method for method in expected if f"_{method}_s42" in result.stdout], included)

    def test_suite_completion_requires_both_llm_streams(self):
        with tempfile.TemporaryDirectory() as temp:
            jobs, root = suite.build_suite_jobs(methods="Ours_LLM_ACG", results_root=temp, t_max=100)
            job = jobs[0]
            card_dir = Path(root) / "card" / job["label"]
            metrics_path = Path(root) / "sacred" / job["sacred_name"] / job["map_name"] / "1" / "metrics.json"
            card_dir.mkdir(parents=True)
            metrics_path.parent.mkdir(parents=True)
            metrics_path.write_text(json.dumps({"test_battle_won_mean": {"steps": [92], "values": [0.5]}}))
            self.assertFalse(suite.is_job_completed(job))
            (card_dir / "llm_profile_calls.jsonl").write_text('{"status":"ok"}\n')
            self.assertFalse(suite.is_job_completed(job))
            curr_calls = card_dir / "curriculum_llm_calls.jsonl"
            curr_calls.write_text('{"status":"error","fallback_used":true}\n{"status":"ok"}\n')
            self.assertEqual(suite.get_curriculum_llm_call_stats(root, job["label"]), (1, 2))
            self.assertTrue(suite.is_job_completed(job))
            metrics_path.write_text(json.dumps({"test_battle_won_mean": {"steps": [91], "values": [0.5]}}))
            self.assertFalse(suite.is_job_completed(job))


if __name__ == "__main__":
    unittest.main()
