#!/usr/bin/env python3
"""
Innovation 2 (LPS-OA-QMIX) Experiment Suite Orchestrator.

Provides reproducible presets for the full research plan:
  - pilot_b      : 4-way 500k-step 3v3 sparse + P1 pilot (Baseline vs Uniform vs Rule lam=1 vs Rule lam=2)
  - pilot_p2     : 500k-step 3v3 P2-PFSP population training pilot (Finetuned-QMIX vs Finetuned-LPS-OA-QMIX)
  - hparam_grid  : 3v3 lambda0 x decay_frac hyperparameter sweep
  - e2_core      : 5v5 sparse + P1 core 7-method x 5-seed benchmark (2M steps)
  - e3_ablation  : 5v5 sparse + P1 ablations A1..A9 (2M steps)
  - p2_train     : P2-PFSP population training line for E5 cross-play

Logs Sacred metrics and prints a comparative summary table (time-to-threshold,
win-rate AUC, final-5 win rate, undefeated rate, and ally deaths).
"""

import argparse
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np

TOOLS_DIR = os.path.dirname(os.path.abspath(__file__))
EPYMARL_ROOT = os.path.dirname(TOOLS_DIR)
SRC_MAIN = os.path.join(EPYMARL_ROOT, "src", "main.py")
PYTHON_BIN = sys.executable


def _common_p1_args(switch_interval=256):
    return [
        "opponent_pool.enabled=True",
        "opponent_pool.protocol=p1",
        f"opponent_pool.switch_interval={switch_interval}",
        "opponent_pool.test_opponent_spec=rule:attack",
    ]


def _common_p2_args(snapshot_interval=100000):
    return [
        "opponent_pool.enabled=True",
        "opponent_pool.protocol=p2",
        f"opponent_pool.snapshot_interval={snapshot_interval}",
        "opponent_pool.rule_weight=0.30",
        "opponent_pool.self_snapshot_weight=0.50",
        "opponent_pool.other_policy_weight=0.20",
        "opponent_pool.test_opponent_spec=rule:attack",
    ]


def build_preset_jobs(preset, map_name="3v3", t_max=500000, seeds=None, results_root=None):
    seeds = seeds or [42]
    results_root = results_root or os.path.join(EPYMARL_ROOT, "results_innov2", preset)
    jobs = []

    if preset == "pilot_b":
        # Fast 3v3 sparse + P1 pilot testing H1 (PBRS speedup) and D1 (lambda calibration)
        for seed in seeds:
            common = [
                f"env_args.map_name={map_name}",
                "env_args.reward_profile=sparse",
                "runner=parallel",
                "batch_size_run=4",
                "use_rnn=True",
                "epsilon_anneal_time=100000",
                f"t_max={t_max}",
                "test_interval=25000",
                "test_nepisode=40",
                "log_interval=25000",
                "runner_log_interval=25000",
                "learner_log_interval=25000",
                "save_model=True",
                "save_model_final_only=True",
                f"local_results_path={results_root}",
                f"seed={seed}",
            ] + _common_p1_args(switch_interval=128)

            jobs.extend(
                [
                    {
                        "label": f"B3_oa_qmix_s{seed}",
                        "config": "oa_qmix",
                        "extra": common
                        + [
                            f"name=pilotB_B3_oa_qmix",
                            f"unique_token=pilotB_B3_oa_qmix_s{seed}_{map_name}",
                            "card.opponent.profile.window_episodes=64",
                            "card.opponent.profile.refresh_episodes=16",
                        ],
                    },
                    {
                        "label": f"A1_lps_uniform_lam1_s{seed}",
                        "config": "lps_oa_qmix",
                        "extra": common
                        + [
                            f"name=pilotB_A1_uniform_lam1",
                            f"unique_token=pilotB_A1_uniform_lam1_s{seed}_{map_name}",
                            "card.opponent.profile.mode=heuristic",
                            "card.opponent.profile.min_episodes=0",
                            "card.opponent.profile.refresh_episodes=16",
                            "card.opponent.profile.window_episodes=64",
                            "pbrs.weights_source=uniform",
                            "pbrs.lambda0=1.0",
                            "pbrs.decay_frac=0.6",
                        ],
                    },
                    {
                        "label": f"A2_lps_rule_lam1_s{seed}",
                        "config": "lps_oa_qmix",
                        "extra": common
                        + [
                            f"name=pilotB_A2_rule_lam1",
                            f"unique_token=pilotB_A2_rule_lam1_s{seed}_{map_name}",
                            "card.opponent.profile.mode=heuristic",
                            "card.opponent.profile.min_episodes=0",
                            "card.opponent.profile.refresh_episodes=16",
                            "card.opponent.profile.window_episodes=64",
                            "pbrs.weights_source=rule",
                            "pbrs.lambda0=1.0",
                            "pbrs.decay_frac=0.6",
                        ],
                    },
                    {
                        "label": f"A2_lps_rule_lam2_s{seed}",
                        "config": "lps_oa_qmix",
                        "extra": common
                        + [
                            f"name=pilotB_A2_rule_lam2",
                            f"unique_token=pilotB_A2_rule_lam2_s{seed}_{map_name}",
                            "card.opponent.profile.mode=heuristic",
                            "card.opponent.profile.min_episodes=0",
                            "card.opponent.profile.refresh_episodes=16",
                            "card.opponent.profile.window_episodes=64",
                            "pbrs.weights_source=rule",
                            "pbrs.lambda0=2.0",
                            "pbrs.decay_frac=0.6",
                        ],
                    },
                ]
            )

    elif preset == "pilot_p2":
        # P2-PFSP population training pilot on Finetuned backbone (sparse reward, zero E5 leakage)
        for seed in seeds:
            common = [
                f"env_args.map_name={map_name}",
                "env_args.reward_profile=sparse",
                f"t_max={t_max}",
                "test_interval=50000",
                "test_nepisode=40",
                "log_interval=50000",
                "runner_log_interval=50000",
                "learner_log_interval=50000",
                "save_model=True",
                "save_model_final_only=True",
                f"local_results_path={results_root}",
                f"seed={seed}",
                "opponent_pool.enabled=True",
                "opponent_pool.protocol=p2",
                "opponent_pool.snapshot_interval=100000",
                "opponent_pool.rule_weight=0.40",
                "opponent_pool.self_snapshot_weight=0.60",
                "opponent_pool.other_policy_weight=0.0",
                "opponent_pool.test_opponent_spec=rule:attack",
            ]

            jobs.extend(
                [
                    {
                        "label": f"P2_Finetuned_QMIX_s{seed}",
                        "config": "Finetuned-QMIX",
                        "extra": common
                        + [
                            "name=P2_Finetuned-QMIX",
                            f"unique_token=P2_Finetuned-QMIX_s{seed}_{map_name}",
                        ],
                    },
                    {
                        "label": f"P2_Finetuned_LPS_uniform_s{seed}",
                        "config": "Finetuned-LPS-OA-QMIX",
                        "extra": common
                        + [
                            "name=P2_Finetuned-LPS-uniform",
                            f"unique_token=P2_Finetuned-LPS-uniform_s{seed}_{map_name}",
                            "card.opponent.profile.mode=heuristic",
                            "card.opponent.profile.min_episodes=0",
                            "card.opponent.profile.refresh_episodes=32",
                            "card.opponent.profile.window_episodes=64",
                            "pbrs.weights_source=uniform",
                            "pbrs.lambda0=4.0",
                            "pbrs.decay_frac=0.7",
                        ],
                    },
                    {
                        "label": f"P2_Finetuned_LPS_rule_s{seed}",
                        "config": "Finetuned-LPS-OA-QMIX",
                        "extra": common
                        + [
                            "name=P2_Finetuned-LPS-rule",
                            f"unique_token=P2_Finetuned-LPS-rule_s{seed}_{map_name}",
                            "card.opponent.profile.mode=heuristic",
                            "card.opponent.profile.min_episodes=0",
                            "card.opponent.profile.refresh_episodes=32",
                            "card.opponent.profile.window_episodes=64",
                            "pbrs.weights_source=rule",
                            "pbrs.lambda0=4.0",
                            "pbrs.decay_frac=0.7",
                        ],
                    },
                ]
            )

    elif preset == "pilot_llm":
        # Live-LLM experiments: Pilot B Ours-a (500k P1 sparse) + Pilot C Ours-b & B5 (600k P2 sparse)
        pb_root = os.path.join(EPYMARL_ROOT, "results_innov2", "pilot_b")
        p2_root = os.path.join(EPYMARL_ROOT, "results_innov2", "pilot_p2")
        for seed in seeds:
            pb_common = [
                f"env_args.map_name={map_name}",
                "env_args.reward_profile=sparse",
                "runner=parallel",
                "batch_size_run=4",
                "use_rnn=True",
                "epsilon_anneal_time=100000",
                "t_max=500000",
                "test_interval=25000",
                "test_nepisode=40",
                "log_interval=25000",
                "runner_log_interval=25000",
                "learner_log_interval=25000",
                "save_model=True",
                "save_model_final_only=True",
                f"local_results_path={pb_root}",
                f"seed={seed}",
            ] + _common_p1_args(switch_interval=128)

            p2_common = [
                f"env_args.map_name={map_name}",
                "env_args.reward_profile=sparse",
                f"t_max={t_max}",
                "test_interval=50000",
                "test_nepisode=40",
                "log_interval=50000",
                "runner_log_interval=50000",
                "learner_log_interval=50000",
                "save_model=True",
                "save_model_final_only=True",
                f"local_results_path={p2_root}",
                f"seed={seed}",
                "opponent_pool.enabled=True",
                "opponent_pool.protocol=p2",
                "opponent_pool.snapshot_interval=100000",
                "opponent_pool.rule_weight=0.40",
                "opponent_pool.self_snapshot_weight=0.60",
                "opponent_pool.other_policy_weight=0.0",
                "opponent_pool.test_opponent_spec=rule:attack",
            ]

            jobs.extend(
                [
                    {
                        "label": f"Ours_a_lps_llm_lam2_s{seed}",
                        "config": "lps_oa_qmix",
                        "extra": pb_common
                        + [
                            "name=pilotB_Ours_a_llm_lam2",
                            f"unique_token=pilotB_Ours_a_llm_lam2_s{seed}_{map_name}",
                            "card.opponent.profile.mode=llm",
                            "card.opponent.profile.min_episodes=64",
                            "card.opponent.profile.refresh_episodes=64",
                            "card.opponent.profile.window_episodes=64",
                            "pbrs.weights_source=llm",
                            "pbrs.lambda0=2.0",
                            "pbrs.decay_frac=0.6",
                            "pbrs.eta=0.25",
                        ],
                    },
                    {
                        "label": f"P2_Finetuned_LPS_LLM_s{seed}",
                        "config": "Finetuned-LPS-OA-QMIX",
                        "extra": p2_common
                        + [
                            "name=P2_Finetuned-LPS-LLM",
                            f"unique_token=P2_Finetuned-LPS-LLM_s{seed}_{map_name}",
                            "card.opponent.profile.mode=llm",
                            "card.opponent.profile.min_episodes=64",
                            "card.opponent.profile.refresh_episodes=64",
                            "card.opponent.profile.window_episodes=64",
                            "pbrs.weights_source=llm",
                            "pbrs.lambda0=4.0",
                            "pbrs.decay_frac=0.7",
                            "pbrs.eta=0.25",
                        ],
                    },
                    {
                        "label": f"P2_Finetuned_LLM_OA_QMIX_s{seed}",
                        "config": "Finetuned-LLM-OA-QMIX",
                        "extra": p2_common
                        + [
                            "name=P2_Finetuned-LLM-OA-QMIX",
                            f"unique_token=P2_Finetuned-LLM-OA-QMIX_s{seed}_{map_name}",
                            "card.opponent.profile.mode=llm",
                            "card.opponent.profile.min_episodes=64",
                            "card.opponent.profile.refresh_episodes=64",
                            "card.opponent.profile.window_episodes=64",
                        ],
                    },
                ]
            )

    elif preset == "e2_core":
        # Plan §4 core subset: 5v5, sparse, P1, 7 methods x seeds, 2M steps
        for seed in seeds:
            common = [
                f"env_args.map_name={map_name}",
                "env_args.reward_profile=sparse",
                f"t_max={t_max}",
                "test_interval=50000",
                "test_nepisode=40",
                "save_model=True",
                "save_model_interval=500000",
                f"local_results_path={results_root}",
                f"seed={seed}",
            ] + _common_p1_args(switch_interval=256)

            for label, cfg, extra_opts in (
                ("B1_qmix", "qmix", ["runner=parallel", "batch_size_run=4", "use_rnn=True", "epsilon_anneal_time=100000"]),
                ("B2_Finetuned-QMIX", "Finetuned-QMIX", []),
                ("B3_oa_qmix", "oa_qmix", ["runner=parallel", "batch_size_run=4", "use_rnn=True", "epsilon_anneal_time=100000"]),
                ("B4_llm_oa_qmix", "llm_oa_qmix", ["runner=parallel", "batch_size_run=4", "use_rnn=True", "epsilon_anneal_time=100000"]),
                ("B5_Finetuned-LLM-OA-QMIX", "Finetuned-LLM-OA-QMIX", []),
                ("Ours_a_lps_oa_qmix", "lps_oa_qmix", []),
                ("Ours_b_Finetuned-LPS-OA-QMIX", "Finetuned-LPS-OA-QMIX", []),
            ):
                jobs.append(
                    {
                        "label": f"{label}_s{seed}",
                        "config": cfg,
                        "extra": common
                        + extra_opts
                        + [
                            f"name={label}",
                            f"unique_token={label}_s{seed}_{map_name}",
                        ],
                    }
                )
    else:
        raise ValueError(f"Unknown preset: {preset}")

    return jobs, results_root


def run_job(job, log_dir):
    os.makedirs(log_dir, exist_ok=True)
    cmd = [
        PYTHON_BIN,
        SRC_MAIN,
        f"--config={job['config']}",
        "--env-config=maca",
        "with",
    ] + job["extra"]
    env = dict(os.environ)
    env["MAGPIE_SACRED_SAVE_GIT_INFO"] = "0"
    env.setdefault("MPLCONFIGDIR", "/tmp/mpl_cache")
    t0 = time.time()
    log_path = os.path.join(log_dir, f"{job['label']}.log")
    with open(log_path, "w", encoding="utf-8") as logf:
        proc = subprocess.run(
            cmd, cwd=EPYMARL_ROOT, env=env, stdout=logf, stderr=subprocess.STDOUT
        )
    elapsed = time.time() - t0
    return {
        "label": job["label"],
        "config": job["config"],
        "returncode": proc.returncode,
        "elapsed_seconds": round(elapsed, 2),
        "log_path": log_path,
    }


def summarize_sacred_metrics(sacred_root, map_name, name_prefix=""):
    rows = []
    if not os.path.isdir(sacred_root):
        return rows
    for alg_dir in sorted(os.listdir(sacred_root)):
        if name_prefix and not alg_dir.startswith(name_prefix):
            continue
        map_dir = os.path.join(sacred_root, alg_dir, map_name)
        if not os.path.isdir(map_dir):
            continue
        run_ids = sorted(
            [d for d in os.listdir(map_dir) if d.isdigit()], key=int
        )
        if not run_ids:
            continue
        m_path = os.path.join(map_dir, run_ids[-1], "metrics.json")
        if not os.path.isfile(m_path):
            continue
        metrics = json.load(open(m_path, "r", encoding="utf-8"))
        wr = metrics.get("test_battle_won_mean", {})
        dr = metrics.get("test_battle_draw_mean", {})
        ret = metrics.get("test_return_mean", {})
        da = metrics.get("test_dead_allies_mean", {})
        steps = np.array(wr.get("steps", []), dtype=float)
        vals = np.array(wr.get("values", []), dtype=float)
        dr_vals = np.array(dr.get("values", [0.0] * len(vals)), dtype=float)
        if len(vals) == 0:
            continue
        undefeated = vals + dr_vals[: len(vals)]
        auc_wr = float(np.trapezoid(vals, steps) / max(1.0, steps[-1] - steps[0])) if len(steps) > 1 else float(vals[0])
        auc_und = float(np.trapezoid(undefeated, steps) / max(1.0, steps[-1] - steps[0])) if len(steps) > 1 else float(undefeated[0])
        t40 = int(steps[vals >= 0.40][0]) if np.any(vals >= 0.40) else None
        t60 = int(steps[vals >= 0.60][0]) if np.any(vals >= 0.60) else None
        rows.append(
            {
                "name": alg_dir,
                "run_id": run_ids[-1],
                "max_step": int(steps[-1]),
                "peak_wr": round(float(vals.max()), 4),
                "final5_wr": round(float(vals[-5:].mean()), 4),
                "auc_wr": round(auc_wr, 4),
                "final5_undefeated": round(float(undefeated[-5:].mean()), 4),
                "auc_undefeated": round(auc_und, 4),
                "steps_to_40pct": t40,
                "steps_to_60pct": t60,
                "final5_return": round(float(np.mean(ret.get("values", [0.0])[-5:])), 3),
                "final5_dead_allies": round(float(np.mean(da.get("values", [0.0])[-5:])), 3),
            }
        )
    return rows


def main():
    parser = argparse.ArgumentParser(description="Innovation 2 Experiment Suite Runner")
    parser.add_argument("--preset", required=True, choices=["pilot_b", "pilot_p2", "pilot_llm", "e2_core"])
    parser.add_argument("--map", dest="map_name", default="3v3")
    parser.add_argument("--t-max", type=int, default=500000)
    parser.add_argument("--seeds", default="42")
    parser.add_argument("--concurrency", type=int, default=2)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    jobs, results_root = build_preset_jobs(
        args.preset, map_name=args.map_name, t_max=args.t_max, seeds=seeds
    )
    print(f"[suite] preset={args.preset} jobs={len(jobs)} concurrency={args.concurrency} results={results_root}", flush=True)
    if args.dry_run:
        for j in jobs:
            print(" ", j["label"], j["config"], " ".join(j["extra"]))
        return

    log_dir = os.path.join(results_root, "logs")
    results = []
    with ThreadPoolExecutor(max_workers=max(1, args.concurrency)) as pool:
        futs = {pool.submit(run_job, j, log_dir): j for j in jobs}
        for fut in as_completed(futs):
            res = fut.result()
            results.append(res)
            print(
                f"[done] {res['label']} rc={res['returncode']} elapsed={res['elapsed_seconds']}s",
                flush=True,
            )

    sacred_root = os.path.join(EPYMARL_ROOT, "results", "sacred")
    prefix = "pilotB_" if args.preset == "pilot_b" else ("P2_" if args.preset == "pilot_p2" else "")
    summary = summarize_sacred_metrics(sacred_root, args.map_name, name_prefix=prefix)
    out_summary = os.path.join(results_root, "summary.json")
    os.makedirs(results_root, exist_ok=True)
    with open(out_summary, "w", encoding="utf-8") as fh:
        json.dump({"jobs": results, "metrics": summary}, fh, indent=2)
    print("\n=== Summary ===")
    print(json.dumps(summary, indent=2))
    print(f"Saved summary: {out_summary}")


if __name__ == "__main__":
    main()
