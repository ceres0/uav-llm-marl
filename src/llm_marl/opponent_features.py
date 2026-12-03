import json
import math
import os
from collections import Counter


FEATURE_KEYS = [
    "focus_fire_rate",
    "low_hp_chase_ratio",
    "target_switch_rate",
    "engage_distance_proxy",
    "formation_spread_proxy",
    "damage_burst_window_proxy",
    "opponent_fire_rate",
]


def _as_float(value, default=0.0):
    if value is None:
        return default
    try:
        value = float(value)
    except (TypeError, ValueError, OverflowError):
        return default
    return value if math.isfinite(value) else default


def _distance_proxy(context):
    for key in ("engage_distance", "enemy_distance", "mean_enemy_distance"):
        if key in context:
            return _as_float(context.get(key), None)
    return None


def _spread_proxy(context):
    for key in ("formation_spread", "enemy_spread", "mean_enemy_pair_distance"):
        if key in context:
            return _as_float(context.get(key), None)
    return None


def _target_id(step):
    env_info = step.get("env_info", {}) or {}
    for key in ("enemy_focus_target", "target_enemy", "focus_target"):
        if key in env_info:
            return env_info.get(key)
    return None


class OpponentFeatureExtractor:
    def extract_episode(self, episode):
        steps = episode.get("steps", [])
        diagnostics = []
        if not steps:
            return self._empty_features(["no_steps"])

        focus_events = 0
        multi_target_events = 0
        fire_step_events = 0
        low_hp_chase_events = 0
        low_hp_windows = 0
        target_switches = 0
        previous_target = None
        distances = []
        spreads = []
        max_ally_loss = 0.0
        initial_context = episode.get("initial_context") or {}
        init_ally_total = max(1.0, _as_float(initial_context.get("ally_health_total")))

        for step in steps:
            prev_context = step.get("prev_context", {}) or {}
            curr_context = step.get("curr_context", {}) or {}

            fire_targets = curr_context.get("opponent_targets")
            inflight_targets = curr_context.get("opponent_inflight_targets")
            if not isinstance(fire_targets, (list, tuple)):
                fire_targets = ()
            if not isinstance(inflight_targets, (list, tuple)):
                inflight_targets = ()
            if fire_targets:
                fire_step_events += 1
                fire_counts = Counter(str(item) for item in fire_targets)
                target = fire_counts.most_common(1)[0][0]
                if previous_target is not None and target != previous_target:
                    target_switches += 1
                previous_target = target
            if len(fire_targets) >= 2:
                active, counts = fire_targets, fire_counts
            else:
                active = inflight_targets
                counts = Counter(str(item) for item in active) if len(active) >= 2 else None
            if counts is not None:
                top_count = counts.most_common(1)[0][1]
                multi_target_events += 1
                if top_count >= 2 and top_count / len(active) >= 0.5:
                    focus_events += 1

            prev_ally_total = _as_float(prev_context.get("ally_health_total"), None)
            curr_ally_total = _as_float(curr_context.get("ally_health_total"), None)
            init_ally_total = max(init_ally_total, prev_ally_total or 0.0, curr_ally_total or 0.0)
            ally_loss = 0.0
            if prev_ally_total is not None and curr_ally_total is not None:
                ally_loss = prev_ally_total - curr_ally_total
                max_ally_loss = max(max_ally_loss, ally_loss)

            ally_hp = _as_float(curr_context.get("ally_health_fraction"), None)
            enemy_hp = _as_float(curr_context.get("enemy_health_fraction"), None)
            if ally_hp is None:
                diagnostics.append("missing_ally_health_fraction")
            if enemy_hp is None:
                diagnostics.append("missing_enemy_health_fraction")
            if ally_hp is not None and ally_hp < 0.6:
                low_hp_windows += 1
                if ally_loss > 0.0 or fire_targets or inflight_targets:
                    low_hp_chase_events += 1

            distance = _distance_proxy(curr_context)
            if distance is None:
                diagnostics.append("missing_engage_distance_proxy")
            else:
                distances.append(min(1.0, max(0.0, distance)))

            spread = _spread_proxy(curr_context)
            if spread is None:
                diagnostics.append("missing_formation_spread_proxy")
            else:
                spreads.append(min(1.0, max(0.0, spread)))

        features = {
            "focus_fire_rate": focus_events / multi_target_events if multi_target_events else 0.0,
            "low_hp_chase_ratio": low_hp_chase_events / max(1, low_hp_windows),
            "target_switch_rate": target_switches / max(1, fire_step_events - 1),
            "engage_distance_proxy": sum(distances) / len(distances) if distances else 0.0,
            "formation_spread_proxy": sum(spreads) / len(spreads) if spreads else 0.0,
            "damage_burst_window_proxy": min(1.0, max_ally_loss / init_ally_total),
            "opponent_fire_rate": fire_step_events / max(1, len(steps)),
            "diagnostics": sorted(set(diagnostics)),
        }
        return features

    def aggregate(self, summaries):
        rows = [row.get("opponent_features") or {} for row in summaries]
        rows = [row for row in rows if row]
        if not rows:
            return {"episodes": 0, "means": {}, "diagnostics": ["no_opponent_features"]}
        means = {}
        for key in FEATURE_KEYS:
            values = [min(1.0, max(0.0, _as_float(row.get(key)))) for row in rows]
            means[key] = sum(values) / len(values)
        diagnostics = sorted(
            set(item for row in rows for item in row.get("diagnostics", []))
        )
        return {"episodes": len(rows), "means": means, "diagnostics": diagnostics}

    def _empty_features(self, diagnostics):
        return {key: 0.0 for key in FEATURE_KEYS} | {"diagnostics": diagnostics}


def load_episode_file(path):
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def summarize_episode_file(path):
    episode = load_episode_file(path)
    features = OpponentFeatureExtractor().extract_episode(episode)
    summary = dict(episode.get("summary", {}))
    summary["opponent_features"] = features
    summary["episode_path"] = path
    return summary


def summarize_episode_tree(root):
    summaries = []
    if not os.path.isdir(root):
        return summaries
    for dirpath, _, filenames in os.walk(root):
        for filename in sorted(filenames):
            if filename.endswith(".json") and filename.startswith("episode_"):
                summaries.append(summarize_episode_file(os.path.join(dirpath, filename)))
    return summaries
