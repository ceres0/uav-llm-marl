#!/usr/bin/env python3
"""Evaluate frozen MaCA policies in seen, held-out, and switching scenarios."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import math
from pathlib import Path
import re

import numpy as np

if __package__:
    from . import crossplay
else:
    import crossplay

from envs.maca_wrapper import MaCAWrapper

RESULTS_DIR = Path(crossplay.EPYMARL_ROOT) / "results_innov2"
SEEN_RULES = ("attack", "focus_fire", "kiting")


def split_specs(value):
    return [spec.strip() for spec in value.split(",") if spec.strip()]


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def build_scenarios(mid_switch_step=60, extra_opponents=()):
    scenarios = [{"name": f"seen_{rule}", "opponent_spec": f"rule:{rule}"} for rule in SEEN_RULES]
    scenarios.append({"name": "unseen_random_attack", "opponent_spec": "rule:random_attack"})
    for label, before, after in (
        ("switch_focus_to_kiting", "focus_fire", "kiting"),
        ("switch_kiting_to_focus", "kiting", "focus_fire"),
    ):
        scenarios.append({
            "name": label, "opponent_spec": f"rule:{before}",
            "opponent_mid_switch_step": mid_switch_step,
            "opponent_mid_switch_spec": f"rule:{after}",
        })
    for i, spec in enumerate(extra_opponents):
        slug = re.sub(r"[^a-zA-Z0-9]+", "_", spec).strip("_")[-80:] or "opponent"
        scenarios.append({"name": f"extra_{i}_{slug}", "opponent_spec": spec})
    return scenarios


def _masked_move(codec, mask, course):
    moves = [i for i in range(1, 1 + codec.n_move_dirs) if mask[i]]
    return min(moves, key=lambda i: abs((codec.move_courses[i - 1] - course + 180) % 360 - 180)) if moves else 0


def _center_attack_actions(env, avail):
    codec = env.side1_codec
    units = env._side1_raw["detector_obs_list"] + env._side1_raw["fighter_obs_list"]
    first_attack = 1 + codec.n_move_dirs
    actions = []
    for unit, mask in zip(units, avail):
        shot = next((i for i in range(first_attack, len(mask)) if mask[i]), None)
        if shot is not None:
            actions.append(shot)
        else:
            dx = codec.size_x / 2 - unit["pos_x"]
            dy = codec.size_y / 2 - unit["pos_y"]
            actions.append(_masked_move(codec, mask, math.degrees(math.atan2(dy, dx))))
    return actions


class RedController:
    """Red executes only actions representable in the wrapper's discrete codec."""

    def __init__(self, env, spec, epsilon, seed):
        self.env = env
        self.controller = None if not spec else crossplay._make_side_controller(
            spec, side=1, codec=env.side1_codec, size_x=env.size_x, size_y=env.size_y,
            n_det=env.n_ally_detectors, n_fgt=env.n_ally_fighters, n_enemy_total=env.n_enemies,
            epsilon=epsilon, seed=seed, RuleOpponentCls=env._RuleOpponentCls,
            RuleObsConstructCls=env._RuleObsConstructCls,
        )

    def reset(self, seed):
        if self.controller is not None:
            kind, _, agent = self.controller
            if kind == "rule":
                agent.rng.seed(seed)
            else:
                agent.seed(seed)
            agent.reset()

    def actions(self, step):
        env = self.env
        avail = env.get_avail_actions()
        if self.controller is None:
            return _center_attack_actions(env, avail)
        kind, adapter, agent = self.controller
        if kind == "policy":
            return agent.select_actions(env.get_obs(), avail)

        detectors, fighters = agent.get_action(adapter.obs_construct(env._side1_raw), step)
        codec = env.side1_codec
        actions = []
        for command, mask in zip(detectors + fighters, avail):
            tid = command.get("hit_target", 0)
            missile = command.get("missile_type", 0)
            # In the discrete space a shot takes precedence over a movement command.
            if 1 <= tid <= codec.n_enemies and missile in (1, 2):
                shot = codec.n_move_dirs + tid + (missile - 1) * codec.n_enemies
                if mask[shot]:
                    actions.append(shot)
                    continue
            actions.append(_masked_move(codec, mask, command["course"]))
        return actions


def reset_rollout(env, red, seed):
    env.reset(seed=seed)
    red.reset(seed + 17)
    if env._opponent_agent is not None:
        env._opponent_agent.rng.seed(seed + 53)
    elif env._policy_opponent is not None:
        env._policy_opponent.seed(seed + 53)


def _eval_task(task):
    competitor, scenario, map_name, episodes, epsilon, seed = task
    # Pin resolution across scenarios: a moving @latest must not change the experiment.
    red_spec = competitor["spec"]
    if competitor["resolved_checkpoint"]:
        red_spec = f"policy:{competitor['resolved_checkpoint']}"
    env = MaCAWrapper(
        map_name=map_name, seed=seed, reward_profile="sparse", opponent_epsilon=epsilon,
        **{key: value for key, value in scenario.items() if key != "name"},
    )
    wins = draws = dead_allies = dead_enemies = steps = switches = 0
    try:
        red = RedController(env, red_spec, competitor["effective_epsilon"], seed + 101)
        for ep in range(episodes):
            reset_rollout(env, red, seed + ep * 9973)
            done = truncated = False
            step = 0
            while not (done or truncated):
                step += 1
                _, _, done, truncated, info = env.step(red.actions(step))
            wins += info["battle_won"]
            draws += info["battle_draw"]
            dead_allies += info["dead_allies"]
            dead_enemies += info["dead_enemies"]
            steps += step
            switches += env._mid_switched
    finally:
        env.close()
    return {
        "competitor": competitor["name"], "group": competitor["group"], "spec": competitor["spec"],
        "scenario": scenario["name"], "checkpoint_step": competitor["checkpoint_step"],
        "win_rate": wins / episodes, "draw_rate": draws / episodes,
        "score_rate": (wins + 0.5 * draws) / episodes,
        "mean_dead_allies": dead_allies / episodes, "mean_dead_enemies": dead_enemies / episodes,
        "mean_ep_len": steps / episodes, "switched_episodes": switches,
    }


def _summarize_groups(results, scenarios):
    groups = {}
    for row in results:
        groups.setdefault(row["group"], {}).setdefault(row["scenario"], []).append(row)
    return {
        group: {
            "scenarios": {
                scenario["name"]: {
                    f"{metric}_{stat}": float(fn([row[metric] for row in rows[scenario["name"]]]))
                    for metric in ("win_rate", "score_rate")
                    for stat, fn in (("mean", np.mean), ("std", np.std))
                } for scenario in scenarios
            },
            "overall": {
                f"{metric}_mean": float(np.mean([
                    np.mean([row[metric] for row in scenario_rows]) for scenario_rows in rows.values()
                ])) for metric in ("win_rate", "score_rate")
            },
        } for group, rows in groups.items()
    }


def run_evaluation(competitors, *, map_name="5v5", episodes=32, epsilon=0.0, seed=42,
                   workers=4, mid_switch_step=60, extra_opponents=()):
    if episodes < 1 or workers < 1 or mid_switch_step < 1 or not 0 <= epsilon <= 1:
        raise ValueError("Require positive episodes/workers/mid-switch-step and epsilon in [0, 1]")
    if not isinstance(competitors, list) or not competitors or any(
        not isinstance(row, dict) or any(not isinstance(row.get(key), str) or not row[key].strip()
                                         for key in ("name", "group", "spec"))
        for row in competitors
    ):
        raise ValueError("Manifest must be a nonempty JSON list with name, group, and spec strings")
    if len({row["name"] for row in competitors}) != len(competitors):
        raise ValueError("Manifest competitor names must be unique")
    competitors = crossplay._normalize_competitors(competitors, epsilon)
    scenarios = build_scenarios(mid_switch_step, extra_opponents)
    tasks = [(c, s, map_name, episodes, epsilon, seed) for c in competitors for s in scenarios]
    if workers == 1:
        results = list(map(_eval_task, tasks))
    else:
        with ProcessPoolExecutor(max_workers=workers) as executor:
            results = list(executor.map(_eval_task, tasks))
    return {
        "map_name": map_name, "episodes": episodes, "epsilon": epsilon, "seed": seed,
        "mid_switch_step": mid_switch_step, "scenarios": scenarios, "results": results,
        "by_group": _summarize_groups(results, scenarios),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--map", default="5v5")
    parser.add_argument("--episodes", type=int, default=32)
    parser.add_argument("--epsilon", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--mid-switch-step", type=int, default=60)
    parser.add_argument("--extra-opponents", default="")
    parser.add_argument("--out-json", type=Path, default=RESULTS_DIR / "e6_generalization.json")
    args = parser.parse_args(argv)
    competitors = json.loads(args.manifest.read_text(encoding="utf-8"))
    report = run_evaluation(
        competitors, map_name=args.map, episodes=args.episodes, epsilon=args.epsilon, seed=args.seed,
        workers=args.workers, mid_switch_step=args.mid_switch_step, extra_opponents=split_specs(args.extra_opponents),
    )
    write_json(args.out_json, report)
    print(f"{'Group':24} {'Scenario':28} {'Win':>8} {'Score':>8}")
    for group, block in report["by_group"].items():
        for scenario, stats in [*block["scenarios"].items(), ("overall", block["overall"])]:
            print(f"{group:24} {scenario:28} {stats['win_rate_mean']:8.3f} {stats['score_rate_mean']:8.3f}")
    return report


if __name__ == "__main__":
    main()
