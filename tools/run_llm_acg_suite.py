#!/usr/bin/env python3
"""Run and summarize LLM-ACG MaCA training methods and opt-in ablations."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

if __package__:
    from . import run_innovation2_suite as reference_suite
else:
    import run_innovation2_suite as reference_suite

EPYMARL_ROOT = Path(__file__).resolve().parents[1]
_ACG_CONFIG = "Finetuned-LLM-ACG-OA-QMIX"
_METHODS = (
    ("B5_single", "Finetuned-LLM-OA-QMIX", "off", True, False),
    ("B5_UDR", _ACG_CONFIG, "udr", True, False),
    ("B5_PLR", _ACG_CONFIG, "plr_only", True, False),
    ("Ours_LLM_ACG", _ACG_CONFIG, "llm_acg", True, True),
    ("Abl_LLM_Raw", _ACG_CONFIG, "llm_raw", True, True),
    ("B2_LLM_ACG", "Finetuned-QMIX", "llm_acg", False, True),
)
_SUPPLEMENTARY_METHODS = (
    ("Abl_OpenLoop_Replay", _ACG_CONFIG, "open_loop_replay", True, False),
    ("Abl_Rule_Scheduler", _ACG_CONFIG, "rule_scheduler", True, False),
    ("B5_UDR_fair", _ACG_CONFIG, "udr", True, False),
    ("B5_PLR_fair", _ACG_CONFIG, "plr_only", True, False),
)
_DEFAULT_REPLAY_SCHEDULE = (
    "results_llm_acg/llm_acg_{map_name}_sparse_p1/card/"
    "llm_acg_{map_name}_sparse_p1_Ours_LLM_ACG_s42/curriculum_history.jsonl"
)


def build_suite_jobs(*, methods=None, map_name="5v5", reward_profile="sparse", protocol="p1",
                     t_max=2000000, time_limit=300, seeds=None, results_root=None,
                     replay_schedule=None):
    """Build jobs in benchmark method order for each seed."""
    if isinstance(methods, str):
        methods = [name.strip() for name in methods.split(",") if name.strip()]
    all_methods = (*_METHODS, *_SUPPLEMENTARY_METHODS)
    method_ids = {method for method, *_ in all_methods}
    selected = set(methods or ()) or {method for method, *_ in _METHODS}
    if selected - method_ids:
        raise ValueError(f"Unknown method IDs: {', '.join(sorted(selected - method_ids))}")
    if protocol not in ("p1", "p2"):
        raise ValueError(f"Unknown opponent protocol: {protocol}")
    prefix = f"llm_acg_{map_name}_{reward_profile}_{protocol}"
    root = str(Path(results_root or EPYMARL_ROOT / "results_llm_acg" / prefix).resolve())
    protocol_args = (
        reference_suite._common_p1_args(switch_interval=128 if map_name == "2_10_vs_2_10" else 256)
        if protocol == "p1" else reference_suite._common_p2_args()
    )
    common = [
        f"env_args.time_limit={time_limit}",
        f"env_args.map_name={map_name}",
        f"env_args.reward_profile={reward_profile}",
        f"t_max={t_max}",
        "test_interval=50000",
        "test_nepisode=48",
        "save_model=True",
        "save_model_interval=500000",
        "save_best_model=True",
        "log_interval=50000",
        "runner_log_interval=50000",
        "learner_log_interval=50000",
        f"local_results_path={root}",
        *protocol_args,
    ]
    replay_schedule = replay_schedule or _DEFAULT_REPLAY_SCHEDULE.format(map_name=map_name)
    method_args = {
        "Abl_OpenLoop_Replay": (
            f"curriculum.replay_schedule_path={replay_schedule}",
        ),
        "Abl_Rule_Scheduler": ("curriculum.lock_default_bands=True",),
        "B5_UDR_fair": ("curriculum.lock_default_bands=True", "curriculum.udr_use_anchor=True"),
        "B5_PLR_fair": ("curriculum.lock_default_bands=True",),
    }
    jobs = []
    for seed in seeds or [42]:
        for method, cfg, mode, profile_llm, curr_llm in all_methods:
            if method not in selected:
                continue
            label = f"{prefix}_{method}_s{seed}"
            jobs.append({
                "label": label, "sacred_name": label, "method": method, "seed": seed,
                "config": cfg, "map_name": map_name, "t_max": t_max, "results_root": root,
                "uses_profile_llm": profile_llm, "uses_curr_llm": curr_llm,
                "extra": [
                    *common,
                    *(reference_suite.PER_OPPONENT_LLM_ARGS if profile_llm else ()),
                    f"curriculum.enabled={mode != 'off'}",
                    f"curriculum.mode={mode}",
                    *method_args.get(method, ()),
                    f"seed={seed}", f"name={label}", f"unique_token={label}",
                ],
            })
    return jobs, root


def get_curriculum_llm_call_stats(results_root, label):
    """Return successful calls and total attempts recorded by the curriculum."""
    path = Path(results_root) / "card" / label / "curriculum_llm_calls.jsonl"
    if not path.is_file():
        return 0, 0
    ok = total = 0
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            total += 1
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if (isinstance(row, dict) and row.get("status") == "ok"
                    and not row.get("error") and not row.get("fallback_used")):
                ok += 1
    return ok, total


def _sacred_dir(results_root, label, map_name):
    invalid_chars = str.maketrans({char: "_" for char in '<>:"/\\|?*'})
    return Path(results_root) / "sacred" / label.translate(invalid_chars) / map_name.translate(invalid_chars)


def _winrate_curves(job, results_root):
    map_dir = _sacred_dir(results_root, job["sacred_name"], job["map_name"])
    if not map_dir.is_dir():
        return
    for run_dir in sorted((path for path in map_dir.iterdir() if path.name.isdigit()),
                          key=lambda path: int(path.name), reverse=True):
        try:
            metrics = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
            curve = metrics["test_battle_won_mean"]
            steps, values = curve["steps"], curve["values"]
            if steps and len(steps) == len(values):
                yield steps, values
        except (OSError, ValueError, TypeError, KeyError):
            continue


def is_job_completed(job, results_root=None):
    results_root = results_root or job["results_root"]
    if not any(max(steps) >= 0.92 * job["t_max"] for steps, _ in _winrate_curves(job, results_root)):
        return False
    for flag, get_stats in (("uses_profile_llm", reference_suite.get_llm_call_stats),
                            ("uses_curr_llm", get_curriculum_llm_call_stats)):
        if job[flag]:
            ok, total = get_stats(results_root, job["label"])
            if not total or ok / total < 0.5:
                return False
    return True


def _train_job(argv):
    """Use the normal Sacred experiment with a suite-local file observer."""
    sys.path.insert(0, str(EPYMARL_ROOT / "src"))
    import main as training

    results_root, label, map_name, *options = argv
    params = [str(EPYMARL_ROOT / "src" / "main.py"), *options]
    training.th.set_num_threads(1)
    with (EPYMARL_ROOT / "src" / "config" / "default.yaml").open(encoding="utf-8") as handle:
        config = training.yaml.load(handle, Loader=training.yaml.FullLoader)
    env = training._get_config(params, "--env-config", "envs")
    algorithm = training._get_config(params, "--config", "algs")
    training.recursive_dict_update(config, env)
    training.recursive_dict_update(config, algorithm)
    training.ex.add_config(config)
    training.ex.observers.append(training.FileStorageObserver.create(
        str(_sacred_dir(results_root, label, map_name)),
    ))
    training.ex.run_commandline(params)
    return 0


def _run_job(job, results_root):
    log_path = Path(results_root) / "logs" / f"{job['label']}.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable, str(Path(__file__).resolve()), "--_train-job", results_root,
        job["sacred_name"], job["map_name"], f"--config={job['config']}",
        "--env-config=maca", "with", *job["extra"],
    ]
    env = {**os.environ, "MAGPIE_SACRED_SAVE_GIT_INFO": "0"}
    env.setdefault("MPLCONFIGDIR", "/tmp/mpl_cache")
    started = time.monotonic()
    with log_path.open("w", encoding="utf-8") as log:
        process = subprocess.run(cmd, cwd=EPYMARL_ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
    return {
        "label": job["label"], "returncode": process.returncode,
        "elapsed_seconds": round(time.monotonic() - started, 2), "log_path": str(log_path),
    }


def _write_summary(jobs, results_root, executed):
    trapezoid = getattr(np, "trapezoid", None) or getattr(np, "trapz")
    runs = []
    for job in jobs:
        curve = next(_winrate_curves(job, results_root), None)
        if curve is None:
            continue
        steps, values = curve
        auc = float(trapezoid(values, steps) / max(1, steps[-1] - steps[0])) if len(steps) > 1 else values[0]
        runs.append({
            "label": job["label"], "method": job["method"], "seed": job["seed"],
            "max_step": max(steps), "peak_wr": max(values), "final5_wr": float(np.mean(values[-5:])),
            "auc_wr": auc, "complete": is_job_completed(job, results_root),
            "profile_llm_calls": reference_suite.get_llm_call_stats(results_root, job["label"]),
            "curriculum_llm_calls": get_curriculum_llm_call_stats(results_root, job["label"]),
        })
    summary = {"jobs_executed": executed, "runs": runs}
    Path(results_root).mkdir(parents=True, exist_ok=True)
    path = Path(results_root) / "summary.json"
    path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"[summary] {len(runs)} runs in {path}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--methods", default="", help="Comma-separated method IDs")
    parser.add_argument("--replay-schedule", help="Curriculum history JSONL for Abl_OpenLoop_Replay")
    parser.add_argument("--map", dest="map_name", default="5v5")
    parser.add_argument("--reward-profile", default="sparse")
    parser.add_argument("--protocol", choices=("p1", "p2"), default="p1")
    parser.add_argument("--t-max", type=int, default=2000000)
    parser.add_argument("--time-limit", type=int, default=300)
    parser.add_argument("--seeds", default="42")
    parser.add_argument("--concurrency", type=int, default=1)
    parser.add_argument("--skip-completed", action="store_true")
    parser.add_argument("--no-llm-preflight", action="store_true")
    parser.add_argument("--summarize-only", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--results-root")
    args = parser.parse_args(argv)
    if min(args.concurrency, args.t_max, args.time_limit) < 1:
        parser.error("concurrency, t-max, and time-limit must be positive")
    try:
        seeds = list(dict.fromkeys(int(seed) for seed in args.seeds.split(",") if seed.strip()))
        jobs, results_root = build_suite_jobs(
            methods=args.methods, map_name=args.map_name, reward_profile=args.reward_profile,
            protocol=args.protocol, t_max=args.t_max, time_limit=args.time_limit,
            seeds=seeds, results_root=args.results_root, replay_schedule=args.replay_schedule,
        )
    except ValueError as exc:
        parser.error(str(exc))

    print(f"[suite] jobs={len(jobs)} protocol={args.protocol} results={results_root}", flush=True)
    if args.dry_run:
        for job in jobs:
            status = "DONE" if is_job_completed(job, results_root) else "TODO"
            print(f"  [{status}] {job['label']} ({job['config']}, profile_llm={job['uses_profile_llm']}, "
                  f"curr_llm={job['uses_curr_llm']})")
        return 0

    executed = []
    if not args.summarize_only:
        pending = []
        for job in jobs:
            if args.skip_completed and is_job_completed(job, results_root):
                print(f"[skip] {job['label']}", flush=True)
            else:
                pending.append(job)
        if not args.no_llm_preflight and any(job["uses_profile_llm"] or job["uses_curr_llm"] for job in pending):
            try:
                endpoint = reference_suite.verify_llm_connectivity()
            except Exception as exc:
                print(f"[preflight] FAILED: {exc}", file=sys.stderr)
                return 2
            print(f"[preflight] OK: {endpoint['model']} (HTTP {endpoint['status_code']})", flush=True)
        with ThreadPoolExecutor(max_workers=args.concurrency) as executor:
            futures = [executor.submit(_run_job, job, results_root) for job in pending]
            for future in as_completed(futures):
                result = future.result()
                executed.append(result)
                print(f"[done] {result['label']} rc={result['returncode']}", flush=True)
    _write_summary(jobs, results_root, executed)
    return int(any(result["returncode"] != 0 for result in executed))


if __name__ == "__main__":
    sys.exit(_train_job(sys.argv[2:]) if sys.argv[1:2] == ["--_train-job"] else main())
