#!/usr/bin/env python3
"""
Innovation 2 (LPS-OA-QMIX) Experiment Suite Orchestrator.

Presets:
  - pilot_b      : 4-way 500k-step 3v3 sparse + P1 pilot
  - pilot_p2     : 600k-step 3v3 sparse + P2-PFSP pilot
  - pilot_llm    : Live-LLM Pilot B (500k P1) + Pilot C (600k P2)
  - e2_core      : Full 7-method (B1..B5, Ours-a, Ours-b) benchmark (default: 5v5 sparse + P1, 2M steps)
  - e3_ablation  : Full A1..A9 ablation suite on 5v5 sparse + P1 (2M steps)
  - thesis_main  : Eight Finetuned-QMIX methods and ablations
  - p2_train     : Multi-seed P2-PFSP population training line for E5 cross-play

Features:
  - Resumable execution via `--skip-completed`
  - Clean separation of non-LLM vs live-LLM jobs (`--only-non-llm` / `--only-llm` / `--methods`)
  - Per-seed unique Sacred names (prevents FileStorageObserver directory races under concurrency)
  - rliable-style IQM + stratified bootstrap 95% CI + Welch/Mann-Whitney U tests + learning curve plots
"""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
import re
import subprocess
import sys
import time

import numpy as np

TOOLS_DIR = os.path.dirname(os.path.abspath(__file__))
EPYMARL_ROOT = os.path.dirname(TOOLS_DIR)
SRC_MAIN = os.path.join(EPYMARL_ROOT, "src", "main.py")
SACRED_ROOT = os.path.join(EPYMARL_ROOT, "results", "sacred")
PYTHON_BIN = sys.executable
VALIDATION_OPPONENTS = "opponent_pool.test_opponent_specs=rule:attack,rule:focus_fire,rule:kiting"
PER_OPPONENT_LLM_ARGS = [
    "card.opponent.profile.per_opponent=True",
    "card.opponent.profile.min_episodes=32",
    "card.opponent.profile.refresh_episodes=64",
    "card.opponent.profile.window_episodes=64",
]


def _common_p1_args(switch_interval=256):
    return [
        "opponent_pool.enabled=True",
        "opponent_pool.protocol=p1",
        f"opponent_pool.switch_interval={switch_interval}",
        "opponent_pool.test_opponent_spec=rule:attack",
        VALIDATION_OPPONENTS,
    ]


def _common_p2_args(snapshot_interval=200000):
    return [
        "opponent_pool.enabled=True",
        "opponent_pool.protocol=p2",
        f"opponent_pool.snapshot_interval={snapshot_interval}",
        "opponent_pool.rule_weight=0.35",
        "opponent_pool.self_snapshot_weight=0.65",
        "opponent_pool.other_policy_weight=0.0",
        "opponent_pool.test_opponent_spec=rule:attack",
        VALIDATION_OPPONENTS,
    ]


def build_preset_jobs(
    preset,
    *,
    map_name="5v5",
    reward_profile="sparse",
    protocol="p1",
    t_max=2000000,
    seeds=None,
    results_root=None,
    ablation_backbone="Finetuned-LPS-OA-QMIX",
    fixed_weights="0.25,0.25,0.25,0.25",
):
    seeds = seeds or [42]
    results_root = results_root or os.path.join(
        EPYMARL_ROOT, "results_innov2", f"{preset}_{map_name}_{reward_profile}_{protocol}"
    )
    jobs = []
    switch_interval = 128 if map_name == "2_10_vs_2_10" else 256
    proto_args = (
        _common_p1_args(switch_interval=switch_interval)
        if protocol == "p1"
        else (_common_p2_args() if protocol == "p2" else [])
    )
    if preset in ("thesis_main", "e3_ablation"):
        weights = [float(value) for value in fixed_weights.split(",")]
        if len(weights) != 4 or not all(np.isfinite(weights)) or min(weights) < 0 or sum(weights) <= 0:
            raise ValueError("--fixed-weights requires four finite, nonnegative values with a positive sum")
        fixed_ablation = [
            "pbrs.weights_source=fixed",
            f"pbrs.fixed_weights={json.dumps(weights, separators=(',', ':'))}",
        ]
        zero_ablation = [
            "pbrs.lambda0=0.0",
            "pbrs.gate_mixer_w_by_lambda=False",
            "pbrs.inject_weights_to_mixer=True",
        ]

    if preset in ("e2_core", "thesis_main"):
        prefix = f"e2_{map_name}_{reward_profile}_{protocol}"
        method_specs = [
            (
                "B1_qmix",
                "qmix",
                False,
                [
                    "runner=parallel",
                    "batch_size_run=4",
                    "use_rnn=True",
                    "epsilon_anneal_time=100000",
                ],
            ),
            ("B2_Finetuned-QMIX", "Finetuned-QMIX", False, []),
            (
                "B3_oa_qmix",
                "oa_qmix",
                False,
                [
                    "runner=parallel",
                    "batch_size_run=4",
                    "use_rnn=True",
                    "epsilon_anneal_time=100000",
                    "card.opponent.profile.window_episodes=128",
                    "card.opponent.profile.refresh_episodes=32",
                ],
            ),
            (
                "B4_llm_oa_qmix",
                "llm_oa_qmix",
                True,
                [
                    "runner=parallel",
                    "batch_size_run=4",
                    "use_rnn=True",
                    "epsilon_anneal_time=100000",
                ],
            ),
            ("B5_Finetuned-LLM-OA-QMIX", "Finetuned-LLM-OA-QMIX", True, []),
            ("Ours_a_lps_oa_qmix", "lps_oa_qmix", True, []),
            ("Ours_b_Finetuned-LPS-OA-QMIX", "Finetuned-LPS-OA-QMIX", True, []),
        ]
        if preset == "thesis_main":
            prefix = f"thesis_main_{map_name}_{reward_profile}_{protocol}"
            lps = "Finetuned-LPS-OA-QMIX"
            method_specs = [
                ("B2_Finetuned-QMIX", "Finetuned-QMIX", False, []),
                ("B3_Finetuned-OA-QMIX", "Finetuned-OA-QMIX", False, []),
                ("B5_Finetuned-LLM-OA-QMIX", "Finetuned-LLM-OA-QMIX", True, []),
                ("A1_uniform", lps, True, ["pbrs.weights_source=uniform"]),
                ("A2_rule", lps, True, ["pbrs.weights_source=rule"]),
                ("A_fixed", lps, True, fixed_ablation),
                ("A_zero_pbrs_mixw", lps, True, zero_ablation),
                ("Ours_b_Finetuned-LPS-OA-QMIX", lps, True, []),
            ]

        for seed in seeds:
            common = [
                f"env_args.map_name={map_name}",
                f"env_args.reward_profile={reward_profile}",
                f"t_max={t_max}",
                "test_interval=50000",
                "test_nepisode=48",
                "log_interval=50000",
                "runner_log_interval=50000",
                "learner_log_interval=50000",
                "save_model=True",
                "save_model_interval=500000",
                f"local_results_path={results_root}",
                f"seed={seed}",
            ] + proto_args

            for method_id, cfg, uses_llm, extra_opts in method_specs:
                sacred_name = f"{prefix}_{method_id}_s{seed}"
                jobs.append(
                    {
                        "label": sacred_name,
                        "method": method_id,
                        "seed": seed,
                        "uses_llm": uses_llm,
                        "sacred_name": sacred_name,
                        "map_name": map_name,
                        "t_max": t_max,
                        "config": cfg,
                        "extra": common
                        + (PER_OPPONENT_LLM_ARGS if uses_llm else [])
                        + extra_opts
                        + [
                            f"name={sacred_name}",
                            f"unique_token={sacred_name}",
                        ],
                    }
                )

    elif preset == "e3_ablation":
        # Plan §3.3: A1..A9 ablations on 5v5 sparse + P1 (holding LLM profile fixed across ablations)
        prefix = f"e3_{map_name}_{reward_profile}_{protocol}"
        ablation_specs = [
            ("A1_uniform", True, ["pbrs.weights_source=uniform"]),
            ("A2_rule", True, ["pbrs.weights_source=rule"]),
            ("A3_random_dirichlet", True, ["pbrs.weights_source=random"]),
            ("A4_no_ema", True, ["pbrs.eta=1.0"]),
            ("A5_no_decay", True, ["pbrs.decay_frac=null"]),
            ("A6_runner_clip", True, ["pbrs.mode=runner", "pbrs.clip=0.1"]),
            ("A7_drop_phi1", True, ["pbrs.phi_mask=[0.0,1.0,1.0,1.0]"]),
            ("A7_drop_phi2", True, ["pbrs.phi_mask=[1.0,0.0,1.0,1.0]"]),
            ("A7_drop_phi3", True, ["pbrs.phi_mask=[1.0,1.0,0.0,1.0]"]),
            ("A7_drop_phi4", True, ["pbrs.phi_mask=[1.0,1.0,1.0,0.0]"]),
            ("A8_no_mixer_w", True, ["pbrs.inject_weights_to_mixer=False"]),
            ("A9_legacy_phi", True, ["pbrs.phi_mode=legacy"]),
            ("A_fixed", True, fixed_ablation),
            ("A_zero_pbrs_mixw", True, zero_ablation),
        ]
        for seed in seeds:
            common = [
                f"env_args.map_name={map_name}",
                f"env_args.reward_profile={reward_profile}",
                f"t_max={t_max}",
                "test_interval=50000",
                "test_nepisode=48",
                "log_interval=50000",
                "runner_log_interval=50000",
                "learner_log_interval=50000",
                "save_model=True",
                "save_model_final_only=True",
                f"local_results_path={results_root}",
                f"seed={seed}",
            ] + proto_args
            for ab_id, uses_llm, extra_opts in ablation_specs:
                sacred_name = f"{prefix}_{ab_id}_s{seed}"
                jobs.append(
                    {
                        "label": sacred_name,
                        "method": ab_id,
                        "seed": seed,
                        "uses_llm": uses_llm,
                        "sacred_name": sacred_name,
                        "map_name": map_name,
                        "t_max": t_max,
                        "config": ablation_backbone,
                        "extra": common
                        + (PER_OPPONENT_LLM_ARGS if uses_llm else [])
                        + extra_opts
                        + [
                            f"name={sacred_name}",
                            f"unique_token={sacred_name}",
                        ],
                    }
                )

    elif preset == "pilot_b":
        results_root = os.path.join(EPYMARL_ROOT, "results_innov2", "pilot_b")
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
                "test_nepisode=48",
                "log_interval=25000",
                "runner_log_interval=25000",
                "learner_log_interval=25000",
                "save_model=True",
                "save_model_final_only=True",
                f"local_results_path={results_root}",
                f"seed={seed}",
            ] + _common_p1_args(switch_interval=switch_interval)
            for m_id, cfg, llm, ex in (
                ("B3_oa_qmix", "oa_qmix", False, ["card.opponent.profile.window_episodes=64", "card.opponent.profile.refresh_episodes=16"]),
                ("A1_uniform_lam2", "lps_oa_qmix", False, ["card.opponent.profile.mode=heuristic", "card.opponent.profile.min_episodes=0", "card.opponent.profile.refresh_episodes=16", "card.opponent.profile.window_episodes=64", "pbrs.weights_source=uniform", "pbrs.lambda0=2.0"]),
                ("A2_rule_lam2", "lps_oa_qmix", False, ["card.opponent.profile.mode=heuristic", "card.opponent.profile.min_episodes=0", "card.opponent.profile.refresh_episodes=16", "card.opponent.profile.window_episodes=64", "pbrs.weights_source=rule", "pbrs.lambda0=2.0"]),
                ("Ours_a_llm_lam2", "lps_oa_qmix", True, ["card.opponent.profile.mode=llm", "card.opponent.profile.min_episodes=64", "card.opponent.profile.refresh_episodes=64", "card.opponent.profile.window_episodes=64", "pbrs.weights_source=llm", "pbrs.lambda0=2.0"]),
            ):
                sname = f"pilotB_{m_id}_s{seed}"
                jobs.append(
                    {
                        "label": f"{m_id}_s{seed}",
                        "method": m_id,
                        "seed": seed,
                        "uses_llm": llm,
                        "sacred_name": sname,
                        "map_name": map_name,
                        "t_max": t_max,
                        "config": cfg,
                        "extra": common + ex + [f"name={sname}", f"unique_token={sname}_{map_name}"],
                    }
                )
    else:
        raise ValueError(f"Unknown preset: {preset}")

    return jobs, results_root


def get_llm_call_stats(results_root, label):
    """Return (ok_calls, total_calls) from card/<label>/llm_profile_calls.jsonl."""
    calls_path = os.path.join(results_root, "card", label, "llm_profile_calls.jsonl")
    if not os.path.isfile(calls_path):
        return 0, 0
    ok = 0
    total = 0
    try:
        with open(calls_path, "r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                total += 1
                if not row.get("error") and row.get("status", "ok") != "error":
                    ok += 1
    except Exception:
        return ok, total
    return ok, total


def verify_llm_connectivity(env_file=None):
    """Fail-fast live LLM preflight check before launching multi-hour LLM runs."""
    src_dir = os.path.join(EPYMARL_ROOT, "src")
    if src_dir not in sys.path:
        sys.path.insert(0, src_dir)
    from llm_marl.llm_client import OpenAICompatibleLLMClient
    from llm_marl.llm_config import load_llm_config

    cfg = load_llm_config(env_file)
    cfg.max_retries = 1
    cfg.timeout_seconds = min(cfg.timeout_seconds, 20)
    cfg.max_tokens = 32
    client = OpenAICompatibleLLMClient(cfg)
    res = client.complete_json(
        "Return one valid JSON object only.",
        'Reply with {"ok": true}',
    )
    return {
        "base_url": cfg.base_url,
        "model": cfg.model,
        "status_code": res.status_code,
        "latency_seconds": round(float(res.latency_seconds), 3),
    }


def is_job_completed(job, results_root=None):
    map_dir = os.path.join(SACRED_ROOT, job["sacred_name"], job["map_name"])
    if not os.path.isdir(map_dir):
        return False
    finished_steps = False
    for d in sorted(os.listdir(map_dir), key=lambda x: int(x) if x.isdigit() else -1, reverse=True):
        if not d.isdigit():
            continue
        m_path = os.path.join(map_dir, d, "metrics.json")
        if not os.path.isfile(m_path):
            continue
        try:
            metrics = json.load(open(m_path, "r", encoding="utf-8"))
            steps = (metrics.get("test_battle_won_mean") or {}).get("steps") or []
            if steps and max(steps) >= 0.92 * float(job["t_max"]):
                finished_steps = True
                break
        except Exception:
            continue
    if not finished_steps:
        return False
    if job.get("uses_llm") and results_root:
        ok, total = get_llm_call_stats(results_root, job["label"])
        if total == 0 or (ok / float(total)) < 0.5:
            return False
    return True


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
        "method": job["method"],
        "seed": job["seed"],
        "config": job["config"],
        "returncode": proc.returncode,
        "elapsed_seconds": round(elapsed, 2),
        "log_path": log_path,
    }


def extract_run_metrics(sacred_name, map_name, t_max=2000000):
    map_dir = os.path.join(SACRED_ROOT, sacred_name, map_name)
    if not os.path.isdir(map_dir):
        return None
    run_ids = sorted((d for d in os.listdir(map_dir) if d.isdigit()), key=int, reverse=True)
    for run_id in run_ids:
        m_path = os.path.join(map_dir, run_id, "metrics.json")
        try:
            with open(m_path, encoding="utf-8") as fh:
                metrics = json.load(fh)
        except (FileNotFoundError, json.JSONDecodeError):
            continue
        wr = metrics.get("test_battle_won_mean", {})
        if wr.get("values"):
            break
    else:
        return None
    dr = metrics.get("test_battle_draw_mean", {})
    ret = metrics.get("test_return_mean", {})
    da = metrics.get("test_dead_allies_mean", {})
    de = metrics.get("test_dead_enemies_mean", {})
    steps = np.array(wr.get("steps", []), dtype=float)
    vals = np.array(wr.get("values", []), dtype=float)
    dr_vals = np.array(dr.get("values", [0.0] * len(vals)), dtype=float)
    if len(vals) == 0:
        return None
    undefeated = vals + dr_vals[: len(vals)]
    _trapz = getattr(np, "trapezoid", None) or getattr(np, "trapz")
    auc_wr = (
        float(_trapz(vals, steps) / max(1.0, steps[-1] - steps[0]))
        if len(steps) > 1
        else float(vals[0])
    )
    auc_und = (
        float(_trapz(undefeated, steps) / max(1.0, steps[-1] - steps[0]))
        if len(steps) > 1
        else float(undefeated[0])
    )
    t40 = int(steps[vals >= 0.40][0]) if np.any(vals >= 0.40) else int(t_max)
    t60 = int(steps[vals >= 0.60][0]) if np.any(vals >= 0.60) else int(t_max)
    reached_40 = bool(np.any(vals >= 0.40))
    reached_60 = bool(np.any(vals >= 0.60))
    return {
        "sacred_name": sacred_name,
        "run_id": run_id,
        "max_step": int(steps[-1]),
        "peak_wr": round(float(vals.max()), 4),
        "smooth5_peak_wr": round(
            float(
                max(
                    vals[max(0, i - 4) : i + 1].mean()
                    for i in range(len(vals))
                )
            ),
            4,
        ),
        "final5_wr": round(float(vals[-5:].mean()), 4),
        "auc_wr": round(auc_wr, 4),
        "final5_undefeated": round(float(undefeated[-5:].mean()), 4),
        "auc_undefeated": round(auc_und, 4),
        "steps_to_40pct": t40,
        "reached_40pct": reached_40,
        "steps_to_60pct": t60,
        "reached_60pct": reached_60,
        "final5_return": round(float(np.mean(ret.get("values", [0.0])[-5:])), 3),
        "final5_dead_allies": round(float(np.mean(da.get("values", [0.0])[-5:])), 3),
        "final5_dead_enemies": round(float(np.mean(de.get("values", [0.0])[-5:])), 3),
        "steps": steps.tolist(),
        "wr_curve": vals.tolist(),
        "undefeated_curve": undefeated.tolist(),
        "return_curve": list(ret.get("values", [])),
    }


def iqm(values):
    """Interquartile mean (rliable style); reduces to mean for n < 4."""
    arr = np.sort(np.asarray(values, dtype=float))
    n = len(arr)
    if n == 0:
        return float("nan")
    if n < 4:
        return float(arr.mean())
    lo = int(np.floor(0.25 * n))
    hi = int(np.ceil(0.75 * n))
    return float(arr[lo:hi].mean())


def aggregate_by_method(run_rows):
    grouped = {}
    for row in run_rows:
        grouped.setdefault(row["method"], []).append(row)
    summary = {}
    rng = np.random.default_rng(42)
    for method, items in sorted(grouped.items()):
        n = len(items)
        agg = {"n_seeds": n, "seeds": [it["seed"] for it in items]}
        for k in (
            "peak_wr",
            "smooth5_peak_wr",
            "final5_wr",
            "auc_wr",
            "final5_undefeated",
            "auc_undefeated",
            "steps_to_40pct",
            "steps_to_60pct",
            "final5_return",
            "final5_dead_allies",
        ):
            vals = np.array([it[k] for it in items], dtype=float)
            metric = {
                "mean": round(float(vals.mean()), 4),
                "iqm": round(iqm(vals), 4),
                "std": None,
                "ci95": None,
            }
            if n >= 2:
                boot = [iqm(vals[rng.integers(0, n, size=n)]) for _ in range(500)]
                metric["std"] = round(float(vals.std(ddof=1)), 4)
                metric["ci95"] = [
                    round(float(value), 4) for value in np.percentile(boot, [2.5, 97.5])
                ]
            agg[k] = metric
        agg["frac_reached_40pct"] = round(
            float(np.mean([it["reached_40pct"] for it in items])), 4
        )
        agg["frac_reached_60pct"] = round(
            float(np.mean([it["reached_60pct"] for it in items])), 4
        )
        summary[method] = agg
    return summary


def discover_summary_jobs(all_jobs):
    jobs = {(job["method"], job["seed"]): job for job in all_jobs}
    templates = {
        job["sacred_name"].rsplit("_s", 1)[0]: job for job in all_jobs
    }
    if os.path.isdir(SACRED_ROOT):
        for entry in os.scandir(SACRED_ROOT):
            prefix, _, seed_text = entry.name.rpartition("_s")
            if prefix not in templates or not re.fullmatch(r"-?\d+", seed_text):
                continue
            template = templates[prefix]
            if not os.path.isdir(os.path.join(entry.path, template["map_name"])):
                continue
            seed = int(seed_text)
            label_prefix = template["label"].rsplit("_s", 1)[0]
            jobs.setdefault(
                (template["method"], seed),
                dict(template, seed=seed, sacred_name=entry.name, label=f"{label_prefix}_s{seed}"),
            )
    return [jobs[key] for key in sorted(jobs)]


def main():
    parser = argparse.ArgumentParser(description="Innovation 2 Experiment Suite Runner")
    parser.add_argument(
        "--preset",
        required=True,
        choices=["pilot_b", "e2_core", "e3_ablation", "thesis_main"],
    )
    parser.add_argument("--map", dest="map_name", default="5v5")
    parser.add_argument("--reward-profile", default="sparse")
    parser.add_argument("--protocol", default="p1", choices=["p0", "p1", "p2"])
    parser.add_argument("--t-max", type=int, default=2000000)
    parser.add_argument("--seeds", default="42")
    parser.add_argument("--methods", default="", help="Comma-separated method IDs to include")
    parser.add_argument("--only-non-llm", action="store_true")
    parser.add_argument("--only-llm", action="store_true")
    parser.add_argument("--ablation-backbone", default="Finetuned-LPS-OA-QMIX")
    parser.add_argument("--fixed-weights", default="0.25,0.25,0.25,0.25")
    parser.add_argument("--skip-completed", action="store_true")
    parser.add_argument("--no-llm-preflight", action="store_true")
    parser.add_argument("--concurrency", type=int, default=2)
    parser.add_argument("--summarize-only", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    try:
        all_jobs, results_root = build_preset_jobs(
            args.preset,
            map_name=args.map_name,
            reward_profile=args.reward_profile,
            protocol=args.protocol,
            t_max=args.t_max,
            seeds=seeds,
            ablation_backbone=args.ablation_backbone,
            fixed_weights=args.fixed_weights,
        )
    except ValueError as exc:
        parser.error(str(exc))

    jobs = list(all_jobs)
    if args.methods:
        allow = {m.strip() for m in args.methods.split(",") if m.strip()}
        jobs = [j for j in jobs if j["method"] in allow]
    if args.only_non_llm:
        jobs = [j for j in jobs if not j["uses_llm"]]
    if args.only_llm:
        jobs = [j for j in jobs if j["uses_llm"]]

    print(
        f"[suite] preset={args.preset} map={args.map_name} reward={args.reward_profile} "
        f"proto={args.protocol} t_max={args.t_max} jobs={len(jobs)} "
        f"concurrency={args.concurrency} results={results_root}",
        flush=True,
    )
    if args.dry_run:
        for j in jobs:
            done = is_job_completed(j, results_root=results_root)
            llm_tag = ""
            if j["uses_llm"]:
                ok, tot = get_llm_call_stats(results_root, j["label"])
                llm_tag = f", llm_calls={ok}/{tot}"
            print(
                f"  [{'DONE' if done else 'TODO'}] {j['label']} ({j['config']}, llm={j['uses_llm']}{llm_tag})"
            )
        return

    run_results = []
    if not args.summarize_only:
        to_run = []
        for j in jobs:
            if args.skip_completed and is_job_completed(j, results_root=results_root):
                print(f"[skip] {j['label']} already completed", flush=True)
            else:
                to_run.append(j)
        if to_run and any(j["uses_llm"] for j in to_run) and not args.no_llm_preflight:
            print("[preflight] Verifying live LLM endpoint connectivity...", flush=True)
            try:
                info = verify_llm_connectivity()
                print(
                    f"[preflight] OK: {info['model']} @ {info['base_url']} "
                    f"(HTTP {info['status_code']}, {info['latency_seconds']}s)",
                    flush=True,
                )
            except Exception as exc:
                print(
                    f"[preflight] FAILED: {exc}\n"
                    "[preflight] Aborting before launching LLM jobs to prevent silent fallback runs.",
                    file=sys.stderr,
                    flush=True,
                )
                sys.exit(2)
        log_dir = os.path.join(results_root, "logs")
        if to_run:
            with ThreadPoolExecutor(max_workers=max(1, args.concurrency)) as pool:
                futs = {pool.submit(run_job, j, log_dir): j for j in to_run}
                for fut in as_completed(futs):
                    res = fut.result()
                    run_results.append(res)
                    print(
                        f"[done] {res['label']} rc={res['returncode']} elapsed={res['elapsed_seconds']}s",
                        flush=True,
                    )

    rows = []
    for j in discover_summary_jobs(all_jobs):
        m = extract_run_metrics(j["sacred_name"], j["map_name"], t_max=j["t_max"])
        if m is not None:
            m["method"] = j["method"]
            m["seed"] = j["seed"]
            m["uses_llm"] = j["uses_llm"]
            if j["uses_llm"]:
                ok, tot = get_llm_call_stats(results_root, j["label"])
                m["llm_calls_ok"] = ok
                m["llm_calls_total"] = tot
                m["llm_valid"] = bool(tot > 0 and (ok / float(tot)) >= 0.5)
            rows.append(m)

    agg = aggregate_by_method(rows)
    os.makedirs(results_root, exist_ok=True)
    out_summary = os.path.join(results_root, "summary.json")
    compact_rows = [
        {k: v for k, v in r.items() if not k.endswith("_curve") and k != "steps"}
        for r in rows
    ]
    with open(out_summary, "w", encoding="utf-8") as fh:
        json.dump(
            {
                "preset": args.preset,
                "map_name": args.map_name,
                "reward_profile": args.reward_profile,
                "protocol": args.protocol,
                "t_max": args.t_max,
                "jobs_executed": run_results,
                "runs": compact_rows,
                "by_method": agg,
            },
            fh,
            indent=2,
        )
    print("\n=== Per-Run Summary ===")
    for r in compact_rows:
        llm_str = ""
        if r.get("uses_llm"):
            tag = "OK" if r.get("llm_valid") else "INVALID"
            llm_str = f" llm={r.get('llm_calls_ok',0)}/{r.get('llm_calls_total',0)}({tag})"
        print(
            f"  {r['method']:<28} s{r['seed']:<3} max={r['max_step']:<7} "
            f"peak={r['peak_wr']*100:5.1f}% fin5={r['final5_wr']*100:5.1f}% "
            f"auc={r['auc_wr']:.4f} und_fin5={r['final5_undefeated']*100:5.1f}% "
            f"t40={r['steps_to_40pct'] if r['reached_40pct'] else '-':<7} "
            f"ret5={r['final5_return']:+6.2f}{llm_str}"
        )
    print(f"Saved summary: {out_summary}")


if __name__ == "__main__":
    main()
