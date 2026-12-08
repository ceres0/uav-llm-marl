import json
from collections import Counter
from dataclasses import asdict, replace
from io import StringIO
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
        self.assertTrue(low._ever_reached_competent)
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

    def test_early_activation_does_not_false_pause_or_false_revert_during_cold_start(self):
        designer = CurriculumDesigner(CurriculumConfig(enabled=True, mode="llm_acg"), llm_client=Mock())
        source = ScenarioSpec("source")
        record_results(designer, source, 0, 32)
        self.assertFalse(designer.is_active(49_999))
        for _ in range(3):
            self.assertTrue(designer.is_active(50_000))
            self.assertFalse(designer._paused_for_collapse)
        self.assertFalse(designer._ever_reached_competent)

        hard = CurriculumEntry("hard", size_x=900)
        progressing = CurriculumEntry("progressing", size_y=900)
        designer.llm_frontier.update((entry.entry_id, entry) for entry in (hard, progressing))
        record_results(designer, ScenarioSpec(hard.entry_id, size_x=hard.size_x), 0, 16)
        record_results(designer, ScenarioSpec(progressing.entry_id, size_y=progressing.size_y), 5, 16)
        self.assertEqual(designer._audit(50_000), [])
        self.assertEqual(designer.llm_frontier[hard.entry_id].status, "active")
        self.assertEqual(designer.reverts_count, 0)
        self.assertEqual(designer.frontier_hi["size_y"], progressing.size_y)

        record_results(designer, source, 6, 32)
        self.assertTrue(designer.is_active(75_000))
        self.assertFalse(designer._ever_reached_competent)
        self.assertEqual(designer._audit(75_000), [])
        self.assertEqual(designer.llm_frontier[hard.entry_id].status, "active")
        self.assertEqual(designer.reverts_count, 0)

        record_results(designer, source, 12, 32)
        self.assertTrue(designer.is_active(100_000))
        self.assertTrue(designer._ever_reached_competent)
        record_results(designer, source, 4, 32)
        self.assertFalse(designer.is_active(150_000))
        self.assertEqual(designer._audit(150_000), [])

        record_results(designer, source, 5, 32)
        self.assertFalse(designer.is_active(200_000))
        reverts = designer._audit(200_000)
        self.assertEqual(designer.llm_frontier[hard.entry_id].status, "too_hard")
        self.assertEqual(designer.reverts_count, 1)
        self.assertEqual([(entry.source, entry.size_x) for entry in reverts], [("revert_halfstep", 850)])
        record_results(designer, source, 11, 32)
        self.assertFalse(designer.is_active(250_000))
        record_results(designer, source, 12, 32)
        self.assertTrue(designer.is_active(300_000))

    def test_audit_records_source_competence_without_activation(self):
        designer = designer_for("plr_only", warm_start_winrate=0.50)
        source = ScenarioSpec("source")
        record_results(designer, source, 12, 32)
        designer._audit(0)
        self.assertFalse(designer._ever_reached_competent)

        record_results(designer, source, 16, 32)
        designer._audit(1)
        self.assertTrue(designer._ever_reached_competent)

    def test_trust_region_projection_and_frontier_evidence(self):
        baseline = CurriculumEntry("source").arena_params()
        extreme = CurriculumEntry("extreme", size_x=1200, size_y=500, random_pos_prob=0.95,
                                  enemy_speed=5, ally_s_missile=7, opponent_spec="rule:random_attack")
        entry, clipped = trust_region_project(extreme, baseline)
        self.assertEqual((entry.size_x, entry.size_y, entry.random_pos_prob), (950, 650, 0.35))
        self.assertEqual((entry.enemy_speed, entry.ally_s_missile, entry.opponent_spec), (3, 5, ""))
        self.assertEqual(clipped["size_x"], (1200, 950))
        self.assertEqual(clipped["size_y"], (500, 650))
        self.assertEqual(clipped["random_pos_prob"], (0.95, 0.35))
        self.assertEqual(clipped["opponent_spec"], ("rule:random_attack", ""))
        self.assert_train_arena(entry.to_scenario_spec(random.Random(1), OPPONENTS[0]))
        narrow, _ = trust_region_project(
            extreme, baseline, max_delta={"size_x": 15, "size_y": 15, "random_pos_prob": 0.10},
        )
        self.assertEqual((narrow.size_x, narrow.size_y, narrow.random_pos_prob), (810, 790, 0.10))

        client = client_with({"size_x": 900, "size_y": 700, "opponent_slot": "opp_0"})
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
        client.complete_json.return_value = client_with({"size_x": 950, "size_y": 650}).complete_json.return_value
        designer.maybe_update(2)
        self.assertEqual((designer.frontier_hi["size_x"], designer.frontier_lo["size_y"]), (900, 700))
        latest = list(designer.llm_frontier.values())[-1]
        self.assertEqual((latest.size_x, latest.size_y), (950, 650))
        record_results(designer, latest.to_scenario_spec(random.Random(0), OPPONENTS[0]), 0, 16)
        designer.maybe_update(3)
        self.assertEqual((designer.frontier_hi["size_x"], designer.frontier_lo["size_y"]), (900, 700))
        self.assertEqual(designer.plr_pool[latest.entry_id].status, "too_hard")

    def test_sampling_mix_and_raw_ablation(self):
        client = client_with({"size_x": 1200, "random_pos_prob": 0.99, "opponent_slot": "opp_2"})
        designer = designer_for("llm_acg", llm_client=client, seed=42, update_interval_steps=1)
        self.assertFalse(designer.maybe_update(0)["fallback_used"])
        self.assertFalse(designer.plr_pool)
        first = next(iter(designer.llm_frontier.values()))
        counts = Counter(spec.scenario_id for spec in designer.sample_batch(2000, 0))
        self.assertEqual(set(counts), {"source", first.entry_id})
        self.assertAlmostEqual(counts["source"] / 2000, 0.10, delta=0.05)
        self.assertAlmostEqual(counts[first.entry_id] / 2000, 0.90, delta=0.05)
        pool = OpponentPool({"protocol": "p1", "rules": OPPONENTS}, seed=0)
        with_pool = designer.sample_batch(96, 0, opponent_pool=pool)
        self.assertEqual({spec.opponent_spec for spec in with_pool if spec.scenario_id == "source"}, {OPPONENTS[0]})
        self.assertEqual({spec.opponent_spec for spec in with_pool if spec.scenario_id.startswith("llm_")}, {OPPONENTS[2]})

        designer.llm_client = client_with({"size_y": 700})
        self.assertFalse(designer.maybe_update(1)["fallback_used"])
        self.assertEqual(designer.plr_pool, {first.entry_id: first})
        second_entry = next(iter(designer.llm_frontier.values()))
        self.assertNotEqual(first.entry_id, second_entry.entry_id)
        counts = Counter(spec.scenario_id for spec in designer.sample_batch(2000, 1))
        self.assertEqual(set(counts), {"source", first.entry_id, second_entry.entry_id})
        for entry_id, ratio in (("source", 0.10), (first.entry_id, 0.20), (second_entry.entry_id, 0.70)):
            self.assertAlmostEqual(counts[entry_id] / 2000, ratio, delta=0.05)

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

    def test_compact_prompt_prioritizes_windows_and_summarizes_curriculum_state(self):
        private = "policy:/private/curriculum/snapshot@latest"
        designer = designer_for("llm_acg", llm_client=Mock(), default_opponents=(*OPPONENTS, private))
        for opponent in (*OPPONENTS, private):
            record_results(designer, ScenarioSpec("source", opponent_spec=opponent), 1, 3)

        frontier = CurriculumEntry("frontier", size_x=890, random_pos_prob=0.123456, opponent_spec=private)
        designer.llm_frontier[frontier.entry_id] = frontier
        record_results(designer, frontier.to_scenario_spec(random.Random(0), private), 0, 1)
        evaluated = (
            (CurriculumEntry("old", size_x=900, created_t_env=99), 1),
            (CurriculumEntry("easy", size_x=910, created_t_env=100, status="mastered"), 15),
            (CurriculumEntry("hard", size_x=920, created_t_env=100), 5),
        )
        for entry, wins in evaluated:
            designer.plr_pool[entry.entry_id] = entry
            record_results(designer, entry.to_scenario_spec(random.Random(0), OPPONENTS[0]), wins, 16)
        for size_x, created in ((940, 101), (950, 102)):
            entry = CurriculumEntry(f"partial_{size_x}", size_x=size_x, created_t_env=created)
            designer.plr_pool[entry.entry_id] = entry
            record_results(designer, entry.to_scenario_spec(random.Random(0), OPPONENTS[0]), 1, 7)
        designer.plr_pool["rejected"] = CurriculumEntry("rejected", created_t_env=103, status="too_hard")
        for index in range(25):
            entry_id = f"other_{index}"
            spec = ScenarioSpec(entry_id, size_x=650 + 10 * index)
            record_results(designer, spec, 1, 8 if index == 0 else 1)
            designer.plr_pool[f"unmeasured_{index}"] = CurriculumEntry(f"unmeasured_{index}", created_t_env=index)

        designer.frontier_lo["size_x"], designer.frontier_hi["size_x"] = designer._bounds["size_x"]
        designer.frontier_hi["random_pos_prob"] = 0.123456
        designer.reverts_history = [{"t_env": index} for index in range(8)]
        designer.is_active(100, test_source_winrate=0.543219)
        _, user_prompt = designer._prompts({private: private}, 3)
        payload = json.loads(user_prompt)
        windows = payload["windows"]
        self.assertEqual(len(designer._windows), 35)
        self.assertLessEqual(len(windows), 4 + 12)
        self.assertEqual([row["scenario_role"] for row in windows[:4]], ["source"] * 4)
        self.assertEqual([row["status"] for row in windows[:4]], ["anchor"] * 4)
        self.assertEqual([row["scenario_features"]["size_x"] for row in windows[4:11]],
                         [890, 920, 910, 900, 650, 950, 940])
        self.assertEqual([row["scenario_role"] for row in windows[4:11]],
                         ["llm_frontier", "plr_pool", "plr_pool", "plr_pool", "other", "plr_pool", "plr_pool"])
        self.assertEqual(windows[6]["status"], "mastered")
        self.assertEqual(windows[8]["status"], "unknown")
        self.assertEqual(payload["source_defaults"], CurriculumEntry("source").arena_params())
        self.assertEqual(payload["anchor_win_rate"], 0.3333)
        self.assertEqual(payload["test_source_win_rate"], 0.5432)
        self.assertEqual(payload["train_bounds"], {key: list(bounds) for key, bounds in designer._bounds.items()})
        self.assertEqual(payload["current_frontier"], {"lo": designer.frontier_lo, "hi": designer.frontier_hi})
        self.assertNotIn("size_x", payload["unexplored_coverage"])
        self.assertEqual(payload["unexplored_coverage"]["random_pos_prob"], {
            "frontier": [0.0, 0.1235], "train_bounds": [0.0, 0.7], "allowed_now": [0.0, 0.473],
        })
        active = payload["active_pool_diffs"]
        self.assertEqual(active[0], {
            "entry_id": frontier.entry_id, "pool": "llm_frontier", "status": "active",
            "diff": {"size_x": 890, "random_pos_prob": 0.1235}, "opponent_slot": "opp_3",
        })
        self.assertEqual([(row["pool"], row["entry_id"]) for row in active[1:]], [
            ("plr_pool", entry_id)
            for entry_id in ("partial_950", "partial_940", "easy", "hard", "old", "unmeasured_24")
        ])
        self.assertEqual(payload["previous_reverts"], designer.reverts_history[-6:])
        self.assertLess(len(user_prompt), 12000)
        self.assertNotRegex(user_prompt, r"\b(?:OOD\d+|\d+\s*[x×]\s*\d+)\b|(?:rule|policy):")
        for identifier in (*OPPONENTS, private, private.removeprefix("policy:")):
            self.assertNotIn(identifier, user_prompt)

    def test_system_prompt_guides_zpd_challenge_without_benchmark_identifiers(self):
        designer = designer_for("llm_raw", llm_client=Mock())
        system_prompt, user_prompt = designer._prompts({}, 3)
        payload = json.loads(user_prompt)
        self.assertEqual(payload["allowed_intervals"], payload["train_bounds"])
        self.assertIsNone(payload["test_source_win_rate"])
        for guidance in (
            "Zone of Proximal Development (ZPD)", "0.40 to 0.65", "Anti-crutch",
            "When anchor_win_rate >= 0.40 or test_source_win_rate >= 0.40, require",
            "ally_l_missile <= source_defaults.ally_l_missile",
            "enemy_l_missile >= source_defaults.enemy_l_missile", "enemy_speed >= ally_speed",
            "Raising ally_s_missile is allowed with default or reduced ally_l_missile to train close-range engagement",
            '"diagnosis" to 2 to 3 sentences and at most 60 words, with no step-by-step deliberation',
            'each "rationale" to at most 25 words',
            "mean_ally_s_left_frac > 0.75", "win_rate >= 0.55", "combine 2 to 3",
            "1 to 3 materially distinct proposals", "Omit opponent_slot by default",
            "Balanced ZPD Portfolio Rule", "ally_l_missile < enemy_l_missile or ally_speed < enemy_speed",
            "in at most one proposal per round",
            "Avoid combining both a speed handicap and a long-range missile handicap in the same proposal "
            "unless prior single-axis adjustments reached win_rate >= 0.55.",
            "symmetric default combat loadouts in the remaining proposals (at least two of three)",
            "ally_l_missile == enemy_l_missile == source_defaults.ally_l_missile",
            "ally_speed == enemy_speed == source_defaults.ally_speed",
            "default bands, and opponent_slot omitted", "Band drops can abruptly push win rates below the ZPD",
            "Across rounds, use unexplored_coverage and active_pool_diffs to rotate symmetric proposals "
            "across all four arena shapes",
            "large square (size_x == size_y > source_defaults.size_x)",
            "compact square (size_x == size_y < source_defaults.size_x)",
            "wide rectangular (size_x > size_y)", "tall rectangular (size_y > size_x)",
            "progressively higher random_pos_prob toward allowed_intervals.random_pos_prob[1]",
            "Across rounds, rotate across unexplored combat axes in unexplored_coverage",
            "speed asymmetry (ally_speed < enemy_speed)",
            "long-range quota shifts (lower ally_l_missile or higher enemy_l_missile)",
            "close-range quota shifts (adjusted ally_s_missile, for example when mean_ally_s_left_frac > 0.75)",
            "pinning an anonymized opp_i slot only when a single inferred_style shows a clear outlier, "
            "such as high draw_rate or low win_rate",
        ):
            self.assertIn(guidance, system_prompt)
        self.assertNotIn("ally_l_missile=1", system_prompt)
        self.assertNotIn("enemy_l_missile=3", system_prompt)
        self.assertNotRegex(system_prompt, r"\d{3,}|OOD")
        self.assertNotRegex(system_prompt, r"\b(?:OOD\d*|\d{3,})\b|(?:rule|policy):")
        for prompt in (system_prompt, user_prompt):
            self.assertNotRegex(prompt, r"\b(?:OOD[1-6]|1000|1200|600)\b|(?:rule|policy):")
            for rule in ("attack", "focus_fire", "kiting", "random_attack", "switch_kiting_to_focus"):
                self.assertNotRegex(prompt, rf"\b{rule}\b")

    def test_proposals_drop_projected_source_copies_and_batch_duplicates(self):
        designer = designer_for("llm_acg", llm_client=Mock())
        repeated = {"size_x": 821}
        for first in ({"size_x": 802}, repeated):
            with self.subTest(first=first):
                entries, clips = designer._parse_proposals({
                    "diagnosis": "",
                    "proposals": [first, repeated, {"size_x": 820, "rationale": "Same arena"}],
                }, 0, 3)
                self.assertEqual([entry.size_x for entry in entries], [820])
                self.assertEqual(clips, {entries[0].entry_id: {"size_x": (821, 820)}})

        pinned, _ = designer._parse_proposals({
            "diagnosis": "", "proposals": [{"opponent_slot": "opp_0"}],
        }, 0, 1)
        self.assertEqual(pinned[0].arena_params(), CurriculumEntry("source").arena_params())
        self.assertEqual(pinned[0].opponent_spec, OPPONENTS[0])

    def test_source_only_proposal_uses_safe_fallback(self):
        source = CurriculumEntry("source").arena_params()
        designer = designer_for("llm_acg", llm_client=client_with(source))
        result = designer.maybe_update(0)
        self.assertTrue(result["fallback_used"])
        self.assertEqual(result["error"], "CardLLMError: Curriculum response contained no valid non-source proposals")
        self.assertFalse(designer.llm_frontier)
        self.assertEqual(len(designer.plr_pool), designer.config.proposals_per_update)
        for entry in designer.plr_pool.values():
            self.assert_train_arena(entry.to_scenario_spec(random.Random(0), OPPONENTS[0]))

    def test_boundary_revisits_preserve_all_three_frontier_slots(self):
        client = client_with(
            {"size_x": 951, "size_y": 650, "opponent_slot": "opp_0"},
            {"size_x": 650, "size_y": 951},
            {"size_x": 951, "size_y": 951},
        )
        designer = designer_for("llm_acg", llm_client=client, update_interval_steps=1)
        designer.plr_pool["square"] = CurriculumEntry("square", size_x=950, size_y=950)
        designer.llm_frontier.update({
            "wide": CurriculumEntry("wide", size_x=950, size_y=650, opponent_spec=OPPONENTS[0]),
            "tall": CurriculumEntry("tall", size_x=650, size_y=950),
        })
        for t_env in (1_000_000, 1_000_001):
            with self.subTest(t_env=t_env):
                update = designer.maybe_update(t_env)
                self.assertFalse(update["fallback_used"])
                self.assertEqual(len(update["proposals"]), 3)
                self.assertEqual([(entry.size_x, entry.size_y, entry.opponent_spec)
                                  for entry in designer.llm_frontier.values()],
                                 [(950, 650, OPPONENTS[0]), (650, 950, ""), (950, 950, "")])
        self.assertEqual(len(designer.plr_pool) + len(designer.llm_frontier), 9)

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

    def test_fair_baselines_lock_bands_and_opt_in_to_udr_anchor(self):
        band_fields = ("ally_r_band", "enemy_r_band", "ally_j_band", "enemy_j_band")
        udr = designer_for("udr", max_band=2, lock_default_bands=True, udr_use_anchor=True, seed=22)
        batch = udr.sample_batch(2000, 0)
        counts = Counter(spec.scenario_id for spec in batch)
        self.assertEqual(set(counts), {"source", "udr"})
        self.assertAlmostEqual(counts["source"] / len(batch), 0.10, delta=0.02)
        self.assertTrue(all(getattr(spec, field) == 2 for spec in batch for field in band_fields))
        self.assertGreater(len({spec.size_x for spec in batch}), 1)

        plr = designer_for("plr_only", max_band=2, lock_default_bands=True, seed=22)
        proposals = plr.maybe_update(0)["proposals"]
        self.assertTrue(proposals)
        self.assertTrue(all(entry[field] == 2 for entry in proposals for field in band_fields))
        capped = designer_for("udr", max_band=1, lock_default_bands=True)
        self.assertTrue(all(capped._bounds[field] == (1, 1) for field in band_fields))

        legacy = designer_for("udr", max_band=2, seed=22).sample_batch(128, 0)
        self.assertEqual({spec.scenario_id for spec in legacy}, {"udr"})
        for field in band_fields:
            self.assertEqual({getattr(spec, field) for spec in legacy}, {1, 2})

    @patch.object(CurriculumDesigner, "_build_llm_client")
    def test_replay_rounds_rotate_through_audited_pools(self, build_llm):
        recorded = CurriculumEntry(
            "llm_recorded", size_x=990, size_y=700, random_pos_prob=0.9, ally_r_band=3,
            opponent_spec=OPPONENTS[1], source="llm", status="mastered", created_t_env=1,
        )
        rounds = [
            {"proposals": [recorded.to_dict(), {"size_x": 750}]},
            {"proposals": [{"size_x": 820, "size_y": 730, "opponent_spec": "rule:explore"}]},
        ]
        with tempfile.TemporaryDirectory() as directory:
            schedule = Path(directory) / "history.jsonl"
            schedule.write_text(
                "invalid json\n" + "\n".join(map(json.dumps, rounds)) + "\n", encoding="utf-8",
            )
            designer = designer_for(
                "open_loop_replay", replay_schedule_path=str(schedule), max_band=2, seed=42,
                warm_start_steps=10, update_interval_steps=5, proposals_per_update=1,
                min_eval_episodes=2, window_episodes=2, max_pool_size=4,
            )

        source = ScenarioSpec("source")
        record_results(designer, source, 0, 2)
        self.assertIsNone(designer.maybe_update(9))
        first_update = designer.maybe_update(10)
        first, = designer.llm_frontier.values()
        self.assertEqual(first, replace(
            recorded, entry_id="replay_1", size_x=950, random_pos_prob=0.7, ally_r_band=2,
            source="replay", status="active", created_t_env=10,
        ))
        self.assertEqual(first_update["clipped_dims"][first.entry_id]["size_x"], (990, 950))
        self.assertIsNone(first_update["call_id"])
        self.assertFalse(designer.plr_pool)
        record_results(designer, first.to_scenario_spec(random.Random(0), first.opponent_spec), 0, 2)

        self.assertIsNone(designer.maybe_update(14))
        self.assertFalse(designer.maybe_update(15)["reverts"])
        second, = designer.llm_frontier.values()
        self.assertEqual((second.size_x, second.size_y, second.opponent_spec), (820, 730, ""))
        self.assertEqual(designer.plr_pool, {first.entry_id: first})
        counts = Counter(spec.scenario_id for spec in designer.sample_batch(2000, 15))
        for entry_id, weight in (("source", 0.10), (first.entry_id, 0.20), (second.entry_id, 0.70)):
            self.assertAlmostEqual(counts[entry_id] / 2000, weight, delta=0.03)

        record_results(designer, source, 1, 2)
        updated = designer.maybe_update(20)
        reverted, = updated["reverts"]
        self.assertEqual(reverted["source"], "revert_halfstep")
        self.assertEqual(designer.plr_pool[first.entry_id].status, "too_hard")
        self.assertIn(second.entry_id, designer.plr_pool)
        third, = designer.llm_frontier.values()
        self.assertNotEqual(third.entry_id, second.entry_id)
        self.assertEqual(third.arena_params(), second.arena_params())

        record_results(designer, source, 0, 2)
        self.assertIsNone(designer.maybe_update(25))
        self.assertEqual({spec.scenario_id for spec in designer.sample_batch(16, 25)}, {"source"})
        record_results(designer, source, 2, 2)
        self.assertEqual(designer.maybe_update(30)["pool_size"], 4)
        self.assertNotIn(first.entry_id, designer.plr_pool)
        self.assertEqual(designer.llm_calls, 0)
        build_llm.assert_not_called()

    def test_replay_schedule_resolves_relative_to_epymarl(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            schedule = root / f"{root.name}_schedule.jsonl"
            schedule.write_text('{"proposals": [{"size_x": 900}]}\n', encoding="utf-8")
            config = CurriculumConfig.from_dict({
                "enabled": True, "mode": "open_loop_replay", "warm_start_steps": 0,
                "replay_schedule_path": f"  {schedule.name}  ",
            })
            with patch("llm_marl.curriculum_designer.__file__", root / "src/llm_marl/curriculum_designer.py"):
                designer = CurriculumDesigner(config)
            self.assertEqual(designer.maybe_update(0)["proposals"][0]["size_x"], 900)

    def test_replay_schedule_rejects_missing_or_unusable_files(self):
        with tempfile.TemporaryDirectory() as directory:
            missing = Path(directory) / "missing.jsonl"
            invalid = Path(directory) / "invalid.jsonl"
            invalid.write_text(
                '{"proposals": []}\n{"proposals": [{} , 1]}\n{"proposals": [{"size_x": null}]}\n',
                encoding="utf-8",
            )
            for path, message in (("", "replay_schedule_path"), (missing, "Cannot read replay schedule"),
                                  (invalid, "no valid proposal rounds")):
                with self.subTest(path=path), self.assertRaisesRegex(ValueError, message):
                    designer_for("open_loop_replay", replay_schedule_path=str(path))

    @patch.object(CurriculumDesigner, "_build_llm_client")
    def test_rule_scheduler_rotates_arenas_and_single_combat_axes(self, build_llm):
        designer = designer_for("rule_scheduler", max_band=2, min_eval_episodes=2, update_interval_steps=1)
        rounds = (
            (((950, 950, 0.25), (650, 650, 0.20), (900, 700, 0.25)), {"ally_s_missile": 5}),
            (((950, 650, 0.29), (650, 950, 0.24), (800, 800, 0.24)), {"ally_speed": 2}),
            (((900, 900, 0.33), (700, 700, 0.28), (700, 900, 0.33)), {"ally_l_missile": 1}),
            (((900, 700, 0.37), (700, 900, 0.32), (850, 850, 0.32)), {"enemy_l_missile": 3}),
        )
        defaults = CurriculumEntry("source").arena_params()
        previous_ids = set()
        for t_env, (shapes, adjustment) in enumerate(rounds):
            with self.subTest(t_env=t_env):
                update = designer.maybe_update(t_env)
                entries = list(designer.llm_frontier.values())
                self.assertEqual(len(entries), 3)
                self.assertLessEqual(update["pool_size"], 9)
                self.assertTrue(previous_ids.issubset(designer.plr_pool))
                self.assertIsNone(update["call_id"])
                for entry, (x, y, probability), changes in zip(entries, shapes, ({}, {}, adjustment)):
                    self.assertEqual(entry.source, "rule_sched")
                    self.assertTrue(entry.entry_id.startswith("rule_"))
                    self.assertEqual(entry.opponent_spec, "")
                    self.assertEqual(entry.arena_params(), {
                        **defaults, "size_x": x, "size_y": y, "random_pos_prob": probability, **changes,
                    })
                previous_ids = set(designer.llm_frontier)
                spec = entries[0].to_scenario_spec(random.Random(0), OPPONENTS[0])
                self.assert_train_arena(spec)
                record_results(designer, spec, 1, 2)
        self.assertEqual(designer.llm_calls, 0)
        build_llm.assert_not_called()

    def test_rule_scheduler_projects_to_trust_region(self):
        designer = designer_for(
            "rule_scheduler", trust_region_size_delta=20, trust_region_random_pos_delta=0.10,
            trust_region_missile_delta=0, proposals_per_update=4,
        )
        summary = designer.maybe_update(0)
        large, small, adjustment = summary["proposals"]
        self.assertEqual((large["size_x"], large["size_y"], large["random_pos_prob"]), (820, 820, 0.10))
        self.assertEqual((small["size_x"], small["size_y"], small["random_pos_prob"]), (780, 780, 0.10))
        self.assertEqual(adjustment["ally_s_missile"], 4)
        self.assertEqual(summary["clipped_dims"][adjustment["entry_id"]]["ally_s_missile"], (5, 4))
        self.assertEqual(len(designer_for("rule_scheduler", proposals_per_update=0).maybe_update(0)["proposals"]), 1)

    def test_seeded_baseline_sampling_trajectories(self):
        expected = {
            "off": [[("source", 800, 800, False)] * 3] * 3,
            "udr": [
                [("udr", 950, 760, True), ("udr", 950, 880, False), ("udr", 670, 740, False)],
                [("udr", 890, 650, True), ("udr", 710, 880, True), ("udr", 900, 730, False)],
                [("udr", 830, 810, False), ("udr", 910, 820, False), ("udr", 770, 800, False)],
            ],
            "plr_only": [
                [("plr_2", 910, 880, False), ("plr_2", 910, 880, True), ("plr_2", 910, 880, False)],
                [("source", 800, 800, False), ("source", 800, 800, False), ("plr_3", 800, 850, False)],
                [("plr_5", 820, 820, True), ("plr_5", 820, 820, False), ("plr_1", 810, 780, False)],
                [("plr_2", 910, 880, False), ("plr_6", 900, 730, False), ("plr_4", 930, 890, True)],
                [("plr_2", 910, 880, False), ("plr_10", 950, 830, False), ("plr_5", 820, 820, True)],
            ],
        }
        for mode, expected_batches in expected.items():
            with self.subTest(mode=mode):
                designer = designer_for(mode, seed=17, update_interval_steps=1,
                                        proposals_per_update=2, min_eval_episodes=2)
                batches = []
                for t_env in range(len(expected_batches)):
                    designer.maybe_update(t_env)
                    batch = designer.sample_batch(3, t_env)
                    for index, spec in enumerate(batch):
                        record_results(designer, spec, index, 2)
                    batches.append([(spec.scenario_id, spec.size_x, spec.size_y, spec.random_pos) for spec in batch])
                self.assertEqual(batches, expected_batches)
                if mode == "plr_only":
                    self.assertEqual(len(designer.plr_pool), 9)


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

        default_curriculum = load("default.yaml")["curriculum"]
        self.assertEqual(default_curriculum, asdict(CurriculumConfig()))
        base = load("algs/Finetuned-LLM-OA-QMIX.yaml")
        acg = load("algs/Finetuned-LLM-ACG-OA-QMIX.yaml")
        self.assertEqual({key: acg[key] for key in base if key != "name"}, {
            key: value for key, value in base.items() if key != "name"
        })
        self.assertTrue(acg["curriculum"]["enabled"])
        self.assertEqual(acg["curriculum"]["mode"], "llm_acg")
        v4_defaults = {
            "warm_start_steps": 50000,
            "warm_start_winrate": 0.0,
            "anchor_weight": 0.10,
            "plr_weight": 0.20,
            "llm_weight": 0.70,
            "max_pool_size": 9,
            "trust_region_size_delta": 150,
            "trust_region_random_pos_delta": 0.35,
        }
        for key, value in v4_defaults.items():
            self.assertEqual(acg["curriculum"][key], value, key)
            self.assertEqual(default_curriculum[key], value, key)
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

    def test_supplementary_suite_methods_are_opt_in(self):
        expected = {
            "Abl_OpenLoop_Replay": {"curriculum.mode=open_loop_replay"},
            "Abl_Rule_Scheduler": {"curriculum.mode=rule_scheduler", "curriculum.lock_default_bands=True"},
            "B5_UDR_fair": {"curriculum.mode=udr", "curriculum.lock_default_bands=True", "curriculum.udr_use_anchor=True"},
            "B5_PLR_fair": {"curriculum.mode=plr_only", "curriculum.lock_default_bands=True"},
        }
        (default_replay,), _ = suite.build_suite_jobs(methods="Abl_OpenLoop_Replay")
        self.assertIn(
            "curriculum.replay_schedule_path=results_llm_acg/llm_acg_5v5_sparse_p1/card/"
            "llm_acg_5v5_sparse_p1_Ours_LLM_ACG_s42/curriculum_history.jsonl", default_replay["extra"],
        )
        methods = ",".join(expected)
        with tempfile.TemporaryDirectory() as directory:
            schedule = str(Path(directory) / "custom history.jsonl")
            jobs, _ = suite.build_suite_jobs(methods=methods, replay_schedule=schedule, results_root=directory)
            expected["Abl_OpenLoop_Replay"].add(f"curriculum.replay_schedule_path={schedule}")
            self.assertEqual([job["method"] for job in jobs], list(expected))
            for job in jobs:
                with self.subTest(method=job["method"]):
                    self.assertEqual(job["config"], "Finetuned-LLM-ACG-OA-QMIX")
                    self.assertTrue(job["uses_profile_llm"])
                    self.assertFalse(job["uses_curr_llm"])
                    self.assertEqual({arg for arg in job["extra"] if arg.startswith("curriculum.")}, {
                        "curriculum.enabled=True", *expected[job["method"]],
                    })
            with patch.object(suite, "build_suite_jobs", wraps=suite.build_suite_jobs) as build, patch(
                "sys.stdout", new_callable=StringIO,
            ) as stdout:
                result = suite.main([
                    "--dry-run", "--methods", methods, "--replay-schedule", schedule, "--results-root", directory,
                ])
            self.assertEqual(result, 0)
            self.assertEqual(build.call_args.kwargs["replay_schedule"], schedule)
            self.assertIn("jobs=4", stdout.getvalue())
            for job in jobs:
                self.assertIn(f"{job['label']} ({job['config']}, profile_llm=True, curr_llm=False)", stdout.getvalue())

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


class MultiMapCurriculumTests(unittest.TestCase):
    cases = {
        "3v3": (600, 3, 0, 3, (450, 750), (2, 3), 100),
        "10v10": (1000, 2, 0, 10, (800, 1200), (1, 3), 150),
        "2_10_vs_2_10": (1000, 3, 2, 10, (800, 1200), (2, 3), 150),
    }

    def test_source_bounds_trust_region_and_partial_llm_proposals(self):
        for name, (size, speed, detectors, fighters, bounds, speed_bounds, delta) in self.cases.items():
            with self.subTest(map_name=name):
                llm = client_with({"size_x": size + 300}, {"ally_s_missile": 5})
                designer = designer_for("llm_acg", map_name=name, llm_client=llm, max_radar_band=2)
                source, = designer.sample_batch(1, 0)
                self.assertEqual(source, ScenarioSpec(
                    "source", size_x=size, size_y=size, ally_speed=speed, enemy_speed=speed,
                    n_side1_detectors=detectors, n_side2_detectors=detectors,
                    n_side1_fighters=fighters, n_side2_fighters=fighters, opponent_spec=source.opponent_spec,
                ))
                update = designer.maybe_update(0)
                self.assertFalse(update["fallback_used"])
                prompt = json.loads(llm.complete_json.call_args.args[1])
                self.assertEqual(prompt["source_defaults"]["size_x"], size)
                self.assertEqual(prompt["train_bounds"]["size_x"], list(bounds))
                self.assertEqual(prompt["train_bounds"]["ally_speed"], list(speed_bounds))
                self.assertEqual(prompt["train_bounds"]["ally_r_band"], [1, 2])
                self.assertEqual(prompt["train_bounds"]["ally_j_band"], [1, 3])
                self.assertEqual(prompt["allowed_intervals"]["size_x"], [size - delta, size + delta])
                wide, loadout = update["proposals"]
                self.assertEqual((wide["size_x"], wide["size_y"]), (size + delta, size))
                self.assertEqual((loadout["size_x"], loadout["size_y"], loadout["ally_s_missile"]), (size, size, 5))
                for proposal in (wide, loadout):
                    self.assertEqual((proposal["ally_speed"], proposal["enemy_speed"]), (speed, speed))

    def test_partial_replay_proposals_inherit_the_active_map(self):
        with tempfile.TemporaryDirectory() as directory:
            schedule = Path(directory) / "curriculum_history.jsonl"
            schedule.write_text('{"proposals": [{"ally_s_missile": 5}]}\n', encoding="utf-8")
            for name, (size, speed, *_) in self.cases.items():
                with self.subTest(map_name=name):
                    designer = designer_for("open_loop_replay", map_name=name, replay_schedule_path=str(schedule))
                    proposal, = designer.maybe_update(0)["proposals"]
                    self.assertEqual((proposal["size_x"], proposal["size_y"], proposal["ally_s_missile"]), (size, size, 5))
                    self.assertEqual((proposal["ally_speed"], proposal["enemy_speed"]), (speed, speed))

    def test_rule_scheduler_uses_profile_geometry_and_speed(self):
        for name, (size, speed, _, _, (lo, hi), _, _) in self.cases.items():
            with self.subTest(map_name=name):
                designer = designer_for(
                    "rule_scheduler", map_name=name, trust_region_size_delta=250, update_interval_steps=1,
                    lock_default_bands=True,
                )
                mid_lo, mid_hi, mild_hi = (500, 700, 650) if name == "3v3" else (870, 1130, 1070)
                for t_env, (shapes, adjustment) in enumerate((
                    (((hi, hi), (lo, lo), (mid_hi, mid_lo)), {"ally_s_missile": 5}),
                    (((hi, lo), (lo, hi), (size, size)), {"ally_speed": 2, "enemy_speed": 3}),
                    (((mid_hi, mid_hi), (mid_lo, mid_lo), (mid_lo, mid_hi)), {"ally_l_missile": 1}),
                    (((mid_hi, mid_lo), (mid_lo, mid_hi), (mild_hi, mild_hi)), {"enemy_l_missile": 3}),
                )):
                    proposals = designer.maybe_update(t_env)["proposals"]
                    self.assertEqual(tuple((p["size_x"], p["size_y"]) for p in proposals), shapes)
                    for proposal, changes in zip(proposals, ({}, {}, adjustment)):
                        self.assertEqual((proposal["ally_speed"], proposal["enemy_speed"]),
                                         (changes.get("ally_speed", speed), changes.get("enemy_speed", speed)))
                        for field, value in changes.items():
                            self.assertEqual(proposal[field], value)

    def test_fair_udr_scenarios_roundtrip_through_native_wrapper(self):
        band_fields = ("ally_r_band", "ally_j_band", "enemy_r_band", "enemy_j_band")
        for name, (size, speed, detectors, fighters, _, _, _) in self.cases.items():
            with self.subTest(map_name=name), tempfile.TemporaryDirectory() as cache:
                designer = designer_for("udr", map_name=name, lock_default_bands=True, udr_use_anchor=True,
                                        anchor_weight=0.5, max_band=2, seed=17)
                specs = designer.sample_batch(24, 0)
                self.assertEqual({spec.scenario_id for spec in specs}, {"source", "udr"})
                for spec in specs:
                    self.assertEqual(tuple(getattr(spec, field) for field in band_fields), (2, 2, 2, 2))
                    self.assertFalse(train_bound_violations(replace(spec, random_pos=False), map_name=name))
                    self.assertEqual((spec.n_side1_detectors, spec.n_side1_fighters,
                                      spec.n_side2_detectors, spec.n_side2_fighters),
                                     (detectors, fighters, detectors, fighters))

                explicit = CurriculumEntry("explicit", size_x=size, size_y=size, ally_speed=speed, enemy_speed=speed)
                explicit_spec = explicit.to_scenario_spec(
                    random.Random(0), "rule:attack", n_side1_detectors=detectors, n_side2_detectors=detectors,
                    n_side1_fighters=fighters, n_side2_fighters=fighters,
                )
                env = MaCAWrapper(map_name=name, time_limit=4, scenario_cache_dir=cache)
                try:
                    for spec in (explicit_spec, next(spec for spec in specs if spec.scenario_id == "udr")):
                        env.reset(seed=17, options={"scenario_spec": spec})
                        self.assertEqual((env.scenario_id, env.size_x, env.size_y, env.n_agents),
                                         (spec.scenario_id, spec.size_x, spec.size_y, detectors + fighters))
                finally:
                    env.close()

    def test_replay_schedule_defaults_to_the_selected_map(self):
        for name in ("5v5", *self.cases):
            with self.subTest(map_name=name):
                (job,), _ = suite.build_suite_jobs(methods="Abl_OpenLoop_Replay", map_name=name)
                prefix = f"llm_acg_{name}_sparse_p1"
                self.assertIn(f"curriculum.replay_schedule_path=results_llm_acg/{prefix}/card/"
                              f"{prefix}_Ours_LLM_ACG_s42/curriculum_history.jsonl", job["extra"])


if __name__ == "__main__":
    unittest.main()
