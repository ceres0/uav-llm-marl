#!/usr/bin/env python3
"""Evaluate frozen MaCA policies on source and held-out arenas."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np

if __package__:
    from . import crossplay
    from .e6_generalization_eval import RedController, split_specs, write_json
else:
    import crossplay
    from e6_generalization_eval import RedController, split_specs, write_json

from envs.maca_scenario import (
    HOLDOUT_GROUPS,
    OOD_GROUPS,
    build_holdout_benchmark_scenarios,
    build_ood_benchmark_scenarios,
)
from envs.maca_wrapper import MaCAWrapper


BENCHMARK_GROUPS = ("ID0", *OOD_GROUPS)
_SUITES = {
    "e7": (build_ood_benchmark_scenarios, BENCHMARK_GROUPS),
    "holdout": (build_holdout_benchmark_scenarios, ("ID0", *HOLDOUT_GROUPS)),
}
RATE_METRICS = ("win_rate", "score_rate")


def _eval_task(task):
    competitor, scenario, episodes, epsilon, seed, time_limit, map_name = task
    red_spec = competitor["spec"]
    if competitor["resolved_checkpoint"]:
        red_spec = f"policy:{competitor['resolved_checkpoint']}"

    env = MaCAWrapper(
        map_name=map_name, seed=seed, time_limit=time_limit,
        reward_profile="sparse", opponent_epsilon=epsilon,
    )
    options = {"scenario_spec": scenario.to_dict()}
    terminal_metrics = {
        "mean_dead_allies": "dead_allies",
        "mean_dead_enemies": "dead_enemies",
        "mean_first_kill_step": "first_kill_step",
        "mean_ally_l_left_frac": "ally_l_missiles_left_frac",
        "mean_ally_s_left_frac": "ally_s_missiles_left_frac",
    }
    totals = dict.fromkeys(terminal_metrics, 0)
    wins = draws = steps = switches = 0
    try:
        env.reset(seed=seed, options=options)
        red = RedController(env, red_spec, competitor["effective_epsilon"], seed + 101)
        for ep in range(episodes):
            episode_seed = seed + ep * 9973
            env.reset(seed=episode_seed, options=options)
            red.reset(episode_seed + 17)
            if env._opponent_agent is not None:
                env._opponent_agent.rng.seed(episode_seed + 53)
            elif env._policy_opponent is not None:
                env._policy_opponent.seed(episode_seed + 53)

            done = truncated = False
            step = 0
            while not (done or truncated):
                step += 1
                _, _, done, truncated, info = env.step(red.actions(step))
            wins += info["battle_won"]
            draws += info["battle_draw"]
            steps += step
            switches += env._mid_switched
            for metric, key in terminal_metrics.items():
                totals[metric] += info[key]
    finally:
        env.close()

    return {
        "competitor": competitor["name"],
        "group": competitor["group"],
        "spec": competitor["spec"],
        "checkpoint_step": competitor["checkpoint_step"],
        "scenario": scenario.scenario_id,
        "benchmark_group": scenario.benchmark_group,
        "win_rate": wins / episodes,
        "draw_rate": draws / episodes,
        "score_rate": (wins + 0.5 * draws) / episodes,
        "mean_ep_len": steps / episodes,
        **{metric: total / episodes for metric, total in totals.items()},
        "switched_episodes": switches,
    }


def _summarize(competitor_rows, *, include_std, benchmark_groups=BENCHMARK_GROUPS):
    benchmark = {}
    for bg in benchmark_groups:
        rows_by_competitor = [rows[bg] for rows in competitor_rows if bg in rows]
        if not rows_by_competitor:
            continue
        stats = {}
        for metric in (*RATE_METRICS, "mean_dead_allies"):
            means = [np.mean([row[metric] for row in rows]) for rows in rows_by_competitor]
            stats[f"{metric}_mean"] = float(np.mean(means))
            if include_std and metric in RATE_METRICS:
                stats[f"{metric}_std"] = float(np.std(means))
        benchmark[bg] = stats

    ood_stats = {bg: benchmark[bg] for bg in benchmark_groups if bg != "ID0" and bg in benchmark}
    ood_mean = {
        f"{metric}_mean": (
            float(np.mean([stats[f"{metric}_mean"] for stats in ood_stats.values()]))
            if ood_stats else None
        )
        for metric in RATE_METRICS
    }
    source = benchmark.get("ID0")
    ood_drop = {
        metric: source[f"{metric}_mean"] - ood_mean[f"{metric}_mean"]
        if source is not None and ood_stats else None
        for metric in RATE_METRICS
    }
    per_group_drop = {
        bg: {
            metric: source[f"{metric}_mean"] - stats[f"{metric}_mean"]
            for metric in RATE_METRICS
        } if source is not None else None
        for bg, stats in ood_stats.items()
    }
    return {
        "benchmark": benchmark,
        "OOD_mean": ood_mean,
        "ood_drop": ood_drop,
        "per_group_drop": per_group_drop,
    }


def run_evaluation(competitors, *, episodes=24, epsilon=0.0, seed=42, workers=2,
                   time_limit=300, mid_switch_step=60, scenario_filter=(), suite: str = "e7",
                   map_name: str = "5v5") -> dict:
    if suite not in _SUITES:
        raise ValueError(f"Unknown benchmark suite {suite!r}")
    build_scenarios, benchmark_groups = _SUITES[suite]
    if episodes < 1 or workers < 1 or time_limit < 1 or mid_switch_step < 1 or not 0 <= epsilon <= 1:
        raise ValueError(
            "Require positive episodes/workers/time-limit/mid-switch-step and epsilon in [0, 1]"
        )
    if not isinstance(competitors, list) or not competitors or any(
        not isinstance(row, dict) or any(not isinstance(row.get(key), str) or not row[key].strip()
                                         for key in ("name", "group", "spec"))
        for row in competitors
    ):
        raise ValueError("Manifest must be a nonempty JSON list with name, group, and spec strings")
    if len({row["name"] for row in competitors}) != len(competitors):
        raise ValueError("Manifest competitor names must be unique")
    competitors = crossplay._normalize_competitors(competitors, epsilon)

    scenarios = build_scenarios(mid_switch_step, map_name=map_name)
    if scenario_filter:
        selected = set(scenario_filter)
        scenarios = [
            scenario for scenario in scenarios
            if scenario.scenario_id in selected or scenario.benchmark_group in selected
        ]
        if not scenarios:
            raise ValueError("Scenario filter did not match any scenario IDs or benchmark groups")

    tasks = [
        (competitor, scenario, episodes, epsilon, seed, time_limit, map_name)
        for competitor in competitors for scenario in scenarios
    ]
    if workers == 1:
        results = list(map(_eval_task, tasks))
    else:
        with ProcessPoolExecutor(max_workers=workers) as executor:
            results = list(executor.map(_eval_task, tasks))

    groups = {}
    for row in results:
        group = groups.setdefault(row["group"], {})
        rows = group.setdefault(row["competitor"], {})
        rows.setdefault(row["benchmark_group"], []).append(row)
    return {
        "suite": suite,
        "map_name": map_name,
        "time_limit": time_limit,
        "episodes": episodes,
        "epsilon": epsilon,
        "seed": seed,
        "mid_switch_step": mid_switch_step,
        "scenarios": [scenario.to_dict() for scenario in scenarios],
        "results": results,
        "by_group": {
            group: _summarize(rows.values(), include_std=True, benchmark_groups=benchmark_groups)
            for group, rows in groups.items()
        },
        "by_competitor": {
            name: _summarize([rows], include_std=False, benchmark_groups=benchmark_groups)
            for group in groups.values() for name, rows in group.items()
        },
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--suite", choices=tuple(_SUITES), default="e7")
    parser.add_argument("--map", dest="map_name", default="5v5")
    parser.add_argument("--episodes", type=int, default=24)
    parser.add_argument("--epsilon", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--time-limit", type=int, default=300)
    parser.add_argument("--mid-switch-step", type=int, default=60)
    parser.add_argument("--scenarios", default="")
    parser.add_argument("--out-json", type=Path)
    args = parser.parse_args(argv)
    competitors = json.loads(args.manifest.read_text(encoding="utf-8"))
    report = run_evaluation(
        competitors, episodes=args.episodes, epsilon=args.epsilon, seed=args.seed,
        workers=args.workers, time_limit=args.time_limit, mid_switch_step=args.mid_switch_step,
        scenario_filter=split_specs(args.scenarios), suite=args.suite, map_name=args.map_name,
    )
    out_json = args.out_json or Path(f"results_llm_acg/{args.suite}_ood.json")
    write_json(Path(crossplay.EPYMARL_ROOT) / out_json, report)

    _, benchmark_groups = _SUITES[args.suite]
    columns = (*benchmark_groups, "OOD_mean", "drop")
    print(f"{'Group':24} " + " ".join(f"{column:>8}" for column in columns))
    for group, summary in report["by_group"].items():
        values = [
            summary["benchmark"].get(bg, {}).get("win_rate_mean") for bg in benchmark_groups
        ]
        values.extend((summary["OOD_mean"]["win_rate_mean"], summary["ood_drop"]["win_rate"]))
        formatted = ["-" if value is None else f"{value:.3f}" for value in values]
        print(f"{group:24} " + " ".join(f"{value:>8}" for value in formatted))
    return report


if __name__ == "__main__":
    main()
