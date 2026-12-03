#!/usr/bin/env python3
"""Gate 0: collect MaCA rollouts and blind-test LLM opponent profiles and weights."""

import argparse
from collections import Counter
import json
import math
from pathlib import Path
import random
import re
import tempfile
from types import SimpleNamespace

import numpy as np

if __package__:
    from . import e6_generalization_eval as rollout
else:
    import e6_generalization_eval as rollout

from envs.maca_wrapper import MaCAWrapper
from llm_marl.opponent_features import FEATURE_KEYS
from llm_marl.opponent_profile import OpponentProfileGenerator
from llm_marl.runtime import CardRuntime
from llm_marl.shaping_weights import rule_map_profile_to_weights
from llm_marl.trajectory import TrajectoryStore

DEFAULT_OPPONENTS = tuple(f"rule:{rule}" for rule in (*rollout.SEEN_RULES, "random_attack"))
DEFAULT_ENV_FILE = Path(rollout.crossplay.EPYMARL_ROOT) / "config" / "llm" / ".env.llm.local"
IDENTITY_MARKERS = ("rule:", "policy:", "opponent_policy", "opponent_spec", "random_attack")


def collect_rollouts(*, map_name="5v5", episodes=16, opponents=DEFAULT_OPPONENTS,
                     ally_policy=None, seed=42):
    opponents = list(opponents)
    if episodes < 1 or not opponents or len(set(opponents)) != len(opponents):
        raise ValueError("Require positive episodes and a nonempty list of unique opponents")
    rows = {}
    with tempfile.TemporaryDirectory(prefix="e4-rollout-") as work:
        for i, opponent in enumerate(opponents):
            env = MaCAWrapper(map_name=map_name, opponent_spec=opponent, seed=seed, reward_profile="sparse")
            try:
                red = rollout.RedController(env, ally_policy, epsilon=0.0, seed=seed + 101)
                descriptor = env.get_card_env_descriptor()
                # The store invokes the same extractor and aggregation as training.
                store = TrajectoryStore(str(Path(work) / str(i)), save_episodes=False)
                for ep in range(episodes):
                    rollout.reset_rollout(env, red, seed + ep * 9973)
                    prev = env.get_card_context()
                    store.start_episode(0, descriptor, prev, test_mode=False)
                    done = truncated = False
                    step = 0
                    while not (done or truncated):
                        actions = red.actions(step + 1)
                        _, reward, done, truncated, info = env.step(actions)
                        curr = env.get_card_context()
                        store.record_step(0, step, actions, reward, reward, {}, {}, prev, curr, done, truncated, info)
                        step += 1
                        prev = curr
                    outcome = ("win" if info.get("battle_won") else
                               "timeout" if info.get("episode_limit") or info.get("battle_draw") else "loss")
                    store.finish_episode(0, outcome, info)
                spec = env.opponent_spec
                features = store.aggregate_opponent_features(test_mode=False, opponent_spec=spec)
                profile = OpponentProfileGenerator(mode="heuristic").build(features, [])
                rows[opponent] = {
                    "feature_summary": features,
                    "casualty_summary": store.aggregate_friendly_casualties(opponent_spec=spec),
                    "rule_weights": rule_map_profile_to_weights(profile, feature_summary=features),
                }
            finally:
                env.close()
    return {
        "map_name": map_name, "episodes": episodes, "seed": seed, "ally_policy": ally_policy,
        "env_descriptor": descriptor, "opponents": rows,
    }


def _identity_leaks(spec, *prompts):
    text = "\n".join(prompts).casefold()
    return sorted({marker for marker in (*IDENTITY_MARKERS, spec.casefold()) if marker and marker in text})


class _BlindRuntime(CardRuntime):
    """Audit the actual runtime prompts; block a leaking user prompt before sending."""

    def __init__(self, args, logger, descriptor, spec):
        self.spec = spec
        self.call_record = {}
        self.blocked_markers = []
        super().__init__(args, logger, descriptor)

    def _opponent_profile_prompt(self, *args, **kwargs):
        prompt = super()._opponent_profile_prompt(*args, **kwargs)
        self.blocked_markers = _identity_leaks(self.spec, prompt)
        if self.blocked_markers:
            raise ValueError("Gate 0 blocked an identity leak in the user prompt")
        return prompt

    def _record_llm_profile_call(self, **kwargs):
        self.call_record = kwargs


def _out_of_range(payload):
    vector = payload.get("behavior_vector")
    values = list(vector) if isinstance(vector, list) else []
    for value in [*values, payload.get("confidence")]:
        try:
            number = float(value)
        except (TypeError, ValueError):
            continue  # Malformed fields are not numeric range violations.
        except OverflowError:
            return True
        if not math.isfinite(number) or not 0 <= number <= 1:
            return True
    return False


def _probe_call(spec, row, descriptor, repeat, seed, env_file):
    with tempfile.TemporaryDirectory(prefix="e4-blind-") as work:
        args = SimpleNamespace(
            learner="q_learner", mixer="oa_qmix", runner="episode", common_reward=True,
            seed=seed, local_results_path=work, unique_token="blind_probe",
            card={
                "save_episodes": False, "llm": {"env_file": str(env_file)},
                "opponent": {"enabled": True, "profile": {
                    "enabled": True, "mode": "llm", "min_episodes": 1, "per_opponent": True,
                    "include_heuristic_draft": False, "validate_llm_on_init": False,
                }},
            },
            pbrs={"enabled": True, "weights_source": "llm", "eta": 1.0, "w_min": 0.05, "w_max": 0.70},
        )
        logger = SimpleNamespace(log_stat=lambda *a, **k: None)
        rt = _BlindRuntime(args, logger, descriptor, spec)
        features = row["feature_summary"]
        profile = rt._build_llm_opponent_profile(
            feature_summary=features, source_episodes=[], casualty_summary=row["casualty_summary"],
            train_count=features["episodes"], opponent_spec=spec,
        )
        record = rt.call_record
        payload = record.get("parsed_response") or {}
        weights = record.get("shaping_weight_record") or {}
        system, user = record.get("system_prompt", ""), record.get("user_prompt", "")
        leaks = sorted(set(rt.blocked_markers + _identity_leaks(spec, system, user)))
        text = str(payload.get("counter_strategy", profile.counter_strategy))
        fallback = bool(leaks) or record.get("status") != "ok" or weights.get("status") == "fallback"
        return {
            "opponent": spec, "repeat": repeat, "generation_mode": profile.generation_mode,
            "status": "fallback" if fallback else "ok", "weight_status": weights.get("status"),
            "opponent_style": profile.opponent_style, "counter_strategy": profile.counter_strategy,
            "low_hp": bool(re.search(r"\blow[\s_‐‑–-]*hp\b", text, re.I)),
            "out_of_range": _out_of_range(payload),
            "identity_leaks": leaks, "system_prompt": system, "user_prompt": user,
            "tokens": int((record.get("token_usage") or {}).get("total_tokens", 0) or 0),
            "projected_weights": rt.current_shaping_weights(spec),
            "llm_raw_weights": weights.get("llm_raw_weights"),
        }


def _weight_anova(groups):
    """One-way ANOVA effect size per dimension and across dimensions (trace ratio)."""
    pooled = np.concatenate(list(groups.values()), axis=0)
    center = pooled.mean(axis=0)
    total = np.square(pooled - center).sum(axis=0)
    between = sum(len(vals) * np.square(vals.mean(axis=0) - center) for vals in groups.values())
    ratios = np.divide(between, total, out=np.zeros(4), where=total > 0)
    summary = {f"w{i + 1}": {"r2": float(r)} for i, r in enumerate(ratios)}
    summary["overall_r2"] = float(between.sum() / total.sum()) if total.sum() else 0.0
    focus, kite = "rule:focus_fire", "rule:kiting"
    if focus in groups and kite in groups:
        diff = groups[focus].mean(axis=0) - groups[kite].mean(axis=0)
        summary.update(focus_kiting_l1=float(np.abs(diff).sum()),
                       w3_evasion_diff=float(diff[2]), w2_range_diff=float(-diff[1]))
    return summary


def run_blind_probe(probe, *, repeats=3, seed=42, env_file=DEFAULT_ENV_FILE):
    opponents = probe["opponents"]
    if repeats < 1 or not opponents:
        raise ValueError("Require positive repeats and at least one opponent")
    order = [(i, spec) for i in range(1, repeats + 1) for spec in opponents]
    random.Random(seed).shuffle(order)
    calls = [
        _probe_call(spec, opponents[spec], probe["env_descriptor"], i, seed, env_file)
        for i, spec in order
    ]
    confusion, weights_by_opponent, groups = {}, {}, {}
    for spec in opponents:
        rows = [row for row in calls if row["opponent"] == spec]
        confusion[spec] = dict(Counter(row["opponent_style"] for row in rows))
        weights_by_opponent[spec] = {}
        for key in ("projected_weights", "llm_raw_weights"):
            values = np.array([row[key] for row in rows if row[key] is not None], dtype=float)
            weights_by_opponent[spec][key] = {
                "n": len(values), "mean": values.mean(axis=0).tolist() if len(values) else None,
                "std": values.std(axis=0).tolist() if len(values) else None,
            }
            if key == "projected_weights":
                groups[spec] = values
    ok = sum(call["status"] == "ok" for call in calls)
    return {
        "mode": "blind_probe", "rollout": probe, "repeats": repeats, "seed": seed, "calls": calls,
        "integrity": {
            "total_calls": len(calls), "ok_calls": ok, "fallback_calls": len(calls) - ok,
            "identity_leak_count": sum(bool(call["identity_leaks"]) for call in calls),
            "low_hp_count": sum(call["low_hp"] for call in calls),
            "out_of_range_count": sum(call["out_of_range"] for call in calls),
            "weight_projected_count": sum(call["weight_status"] == "projected" for call in calls),
            "mean_tokens": sum(call["tokens"] for call in calls) / len(calls),
        },
        "style_confusion": confusion, "weights_by_opponent": weights_by_opponent,
        "weight_anova": _weight_anova(groups),
    }


def _print_rollout(probe):
    labels = ("focus", "endgame", "switch", "distance", "spread", "burst", "fire")
    print(f"{'Opponent':24} " + " ".join(f"{label:>8}" for label in labels) + "   deaths   kills   rule weights")
    for spec, row in probe["opponents"].items():
        means = row["feature_summary"]["means"]
        cs = row["casualty_summary"]
        print(f"{spec:24} " + " ".join(f"{means[key]:8.4f}" for key in FEATURE_KEYS)
              + f" {cs['ally_deaths_mean']:8.2f} {cs['enemy_kills_mean']:7.2f}   "
              + ", ".join(f"{w:.3f}" for w in row["rule_weights"]))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--map", default="5v5")
    parser.add_argument("--episodes", type=int, default=16)
    parser.add_argument("--opponents", default=",".join(DEFAULT_OPPONENTS))
    parser.add_argument("--ally-policy")
    parser.add_argument("--probe-input", type=Path, help="Reuse a JSON report or --save-rollout file")
    parser.add_argument("--save-rollout", type=Path)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--env-file", type=Path, default=DEFAULT_ENV_FILE)
    parser.add_argument("--offline-rollout-only", action="store_true")
    parser.add_argument("--out-json", type=Path, default=rollout.RESULTS_DIR / "e4_live_llm_probe.json")
    args = parser.parse_args(argv)
    if args.probe_input:
        loaded = json.loads(args.probe_input.read_text(encoding="utf-8"))
        probe = loaded.get("rollout", loaded)
    else:
        probe = collect_rollouts(map_name=args.map, episodes=args.episodes, seed=args.seed,
                                 opponents=rollout.split_specs(args.opponents), ally_policy=args.ally_policy)
    if args.save_rollout:
        rollout.write_json(args.save_rollout, probe)
    _print_rollout(probe)
    if args.offline_rollout_only:
        report = {"mode": "offline_rollout_only", "rollout": probe}
    else:
        report = run_blind_probe(probe, repeats=args.repeats, seed=args.seed, env_file=args.env_file)
        print("Integrity:", json.dumps(report["integrity"]))
        print("Weight ANOVA:", json.dumps(report["weight_anova"]))
    rollout.write_json(args.out_json, report)
    return report


if __name__ == "__main__":
    main()
