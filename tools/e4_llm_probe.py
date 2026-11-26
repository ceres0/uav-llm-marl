#!/usr/bin/env python3
"""
E4 Live LLM Weight-Adaptation Probe.

Evaluates the M3 upgraded LPS-OA-QMIX prompt across real combat summaries
from distinct opponents (rule:attack, rule:random_attack, rule:explore,
policy:Finetuned-LLM-OA-QMIX, policy:qmix) to measure:
  1. Weight responsiveness to opponent switches (shaping_weights divergence)
  2. Exact token count vs archived LLM-OA-QMIX baseline (M3 <= 15% overhead check)
  3. Projection / fallback rate
  4. Elimination of MaCA-inconsistent 'low-HP' hallucinations in counter_strategy
"""

import json
import os
import sys
import tempfile
from types import SimpleNamespace

TOOLS_DIR = os.path.dirname(os.path.abspath(__file__))
EPYMARL_ROOT = os.path.dirname(TOOLS_DIR)
SRC_ROOT = os.path.join(EPYMARL_ROOT, "src")
if SRC_ROOT not in sys.path:
    sys.path.insert(0, SRC_ROOT)

from llm_marl.runtime import CardRuntime  # noqa: E402


DEFAULT_PROBE_INPUT = (
    "/Users/ceres/.gemini/antigravity/brain/"
    "02b72215-bc87-4d8b-9951-1ec81d1c174a/scratch/p1_opponent_feature_probe_fixed.json"
)
DEFAULT_OUT = (
    "/Users/ceres/.gemini/antigravity/brain/"
    "02b72215-bc87-4d8b-9951-1ec81d1c174a/scratch/e4_live_llm_probe.json"
)


def main():
    probe_path = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_PROBE_INPUT
    out_path = sys.argv[2] if len(sys.argv) > 2 else DEFAULT_OUT
    probe = json.load(open(probe_path, "r", encoding="utf-8"))

    env_file = os.path.join(EPYMARL_ROOT, "config", "llm", ".env.llm.local")
    opponents = [
        "rule:attack",
        "rule:random_attack",
        "rule:explore",
        "Finetuned-LLM-OA-QMIX_seed42_3v3_2026-11-25_22-48-33@1502034",
        "qmix_seed42_3v3_2026-11-25 16:00:58.153474@1501278",
    ]

    with tempfile.TemporaryDirectory() as td:
        args = SimpleNamespace(
            learner="q_learner",
            mixer="oa_qmix",
            runner="episode",
            common_reward=True,
            seed=42,
            local_results_path=td,
            unique_token="e4_live_probe",
            card={
                "save_episodes": False,
                "llm": {"env_file": env_file, "model": ""},
                "opponent": {
                    "enabled": True,
                    "feature_extraction": {"enabled": True},
                    "profile": {
                        "enabled": True,
                        "mode": "llm",
                        "vector_dim": 8,
                        "min_episodes": 999,
                        "refresh_episodes": 999,
                        "record_calls": True,
                    },
                    "critic": {"enabled": True},
                },
            },
            pbrs={
                "enabled": True,
                "weights_source": "llm",
                "eta": 1.0,  # eta=1.0 to observe raw LLM response per regime directly
                "w_min": 0.05,
                "w_max": 0.70,
            },
        )
        logger = SimpleNamespace(
            log_stat=lambda *a, **k: None,
            console_logger=SimpleNamespace(warning=lambda *a, **k: None),
        )
        rt = CardRuntime(
            args, logger, {"n_agents": 3, "n_actions": 15, "episode_limit": 200}
        )
        rt._latest_env_descriptor = {
            "map_name": "3v3",
            "n_agents": 3,
            "n_enemies": 3,
            "reward_profile": "sparse",
            "episode_limit": 200,
        }

        results = {}
        prev_means = None
        for opp_name in opponents:
            row = probe[opp_name]
            fs = {"episodes": 64, "means": row["means"], "diagnostics": []}
            cs = {
                "episodes": 64,
                "win_rate": row["win_rate"],
                "ally_survival_rate_mean": round(1.0 - row["mean_deaths"] / 3.0, 3),
                "enemy_kills_mean": row["mean_kills"],
                "ally_deaths_mean": row["mean_deaths"],
                "isolated_deaths_mean": row["mean_iso_deaths"],
                "ep_length_mean": row["mean_len"],
            }
            fshift = None
            if prev_means is not None:
                deltas = {
                    k: round(row["means"][k] - prev_means[k], 4)
                    for k in (
                        "focus_fire_rate",
                        "target_switch_rate",
                        "engage_distance_proxy",
                        "formation_spread_proxy",
                        "opponent_fire_rate",
                    )
                }
                fshift = {
                    "prev_episodes": 64,
                    "curr_episodes": 64,
                    "deltas": deltas,
                    "shift_l1": round(sum(abs(v) for v in deltas.values()), 4),
                }
            prev_means = row["means"]
            prof = rt._build_llm_opponent_profile(
                feature_summary=fs,
                source_episodes=[],
                casualty_summary=cs,
                feature_shift=fshift,
                train_count=64,
                opponent_spec=opp_name,
            )
            results[opp_name] = {
                "generation_mode": prof.generation_mode,
                "failure_reason": prof.failure_reason,
                "opponent_style": prof.opponent_style,
                "counter_strategy": prof.counter_strategy,
                "has_low_hp_text": (
                    "low-hp" in prof.counter_strategy.lower()
                    or "low hp" in prof.counter_strategy.lower()
                ),
                "shaping_weights_llm": [round(x, 4) for x in rt.current_shaping_weights()],
                "shaping_weights_rule": row["rule_weights"],
                "status": rt.shaping_weight_manager.last_status,
                "rationale": rt.shaping_weight_manager.last_rationale,
                "token_estimate": prof.token_estimate,
            }

        summary = {
            "llm_usage_totals": rt.llm_usage_totals,
            "weight_stats": rt.shaping_weight_manager.stats,
            "results": results,
        }

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2, ensure_ascii=False)
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
