import json
import os

from .opponent_features import FEATURE_KEYS, OpponentFeatureExtractor


def opponent_bucket_key(opponent_spec):
    return str(opponent_spec or "").strip() or "__default__"


def _to_jsonable(value):
    if isinstance(value, dict):
        return {str(key): _to_jsonable(val) for key, val in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_jsonable(item) for item in value]
    if hasattr(value, "tolist"):
        return value.tolist()
    if isinstance(value, (int, float, str, bool)) or value is None:
        return value
    try:
        return float(value)
    except (TypeError, ValueError):
        return str(value)


class _FeatureAccumulator:
    def __init__(self):
        self.count = 0
        self.sums = {key: 0.0 for key in FEATURE_KEYS}
        self.diagnostics = set()

    def add(self, features):
        if not features:
            return
        self.count += 1
        for key in FEATURE_KEYS:
            try:
                self.sums[key] += float(features.get(key, 0.0) or 0.0)
            except (TypeError, ValueError):
                pass
        for item in features.get("diagnostics", []) or []:
            self.diagnostics.add(item)

    def to_summary(self):
        if self.count <= 0:
            return {"episodes": 0, "means": {}, "diagnostics": ["no_opponent_features"]}
        return {
            "episodes": self.count,
            "means": {key: self.sums[key] / self.count for key in FEATURE_KEYS},
            "diagnostics": sorted(self.diagnostics),
        }


class TrajectoryStore:
    def __init__(self, output_dir, save_episodes=True, summary_write_interval=20):
        self.output_dir = output_dir
        self.save_episodes = bool(save_episodes)
        self.summary_write_interval = max(1, int(summary_write_interval or 1))
        self.episodes_dir = os.path.join(output_dir, "episodes")
        os.makedirs(output_dir, exist_ok=True)
        if self.save_episodes:
            os.makedirs(self.episodes_dir, exist_ok=True)
        self._active = {}
        self._completed = []
        self._train_summaries = []
        self._train_summaries_by_opp = {}
        self._test_summaries = []
        self._accumulators = {
            "train": _FeatureAccumulator(),
            "test": _FeatureAccumulator(),
            "all": _FeatureAccumulator(),
        }
        self._counter = self._initial_counter() if self.save_episodes else 0
        self._log_buffer = {"train": [], "test": []}
        self._feature_extractor = OpponentFeatureExtractor()

    def _initial_counter(self):
        highest = -1
        if not os.path.isdir(self.episodes_dir):
            return 0
        for _, _, files in os.walk(self.episodes_dir):
            for filename in files:
                if not filename.startswith("episode_") or not filename.endswith(".json"):
                    continue
                stem = filename[len("episode_") : -len(".json")]
                try:
                    highest = max(highest, int(stem))
                except ValueError:
                    continue
        return highest + 1

    def start_episode(self, env_id, metadata, initial_context, test_mode):
        self._active[env_id] = {
            "env_id": env_id,
            "metadata": _to_jsonable(metadata),
            "initial_context": _to_jsonable(initial_context),
            "steps": [],
            "test_mode": bool(test_mode),
        }

    def record_step(
        self,
        env_id,
        step_index,
        actions,
        env_reward,
        shaped_reward,
        subrewards,
        aux_stats,
        prev_context,
        curr_context,
        terminated,
        truncated,
        env_info,
    ):
        episode = self._active[env_id]
        episode["steps"].append(
            {
                "step_index": int(step_index),
                "actions": _to_jsonable(actions),
                "env_reward": _to_jsonable(env_reward),
                "shaped_reward": _to_jsonable(shaped_reward),
                "subrewards": _to_jsonable(subrewards),
                "aux_stats": _to_jsonable(aux_stats),
                "prev_context": _to_jsonable(prev_context),
                "curr_context": _to_jsonable(curr_context),
                "terminated": bool(terminated),
                "truncated": bool(truncated),
                "env_info": _to_jsonable(env_info),
            }
        )

    def finish_episode(self, env_id, outcome, env_info):
        episode = self._active.pop(env_id)
        steps = episode["steps"]

        team_return = 0.0
        subreward_totals = {}
        final_context = {}
        for step in steps:
            shaped = step["shaped_reward"]
            if isinstance(shaped, list):
                team_return += float(sum(shaped))
            else:
                team_return += float(shaped)
            for key, value in step["subrewards"].items():
                subreward_totals[key] = subreward_totals.get(key, 0.0) + float(value)
            final_context = step["curr_context"]

        episode_length = len(steps)
        opponent_features = self._feature_extractor.extract_episode(episode)
        summary = {
            "episode_id": self._counter,
            "env_id": env_id,
            "test_mode": episode["test_mode"],
            "metadata": episode["metadata"],
            "outcome": outcome,
            "episode_length": episode_length,
            "team_return": team_return,
            "normalized_team_return": team_return / max(1, episode_length),
            "subreward_totals": subreward_totals,
            "opponent_features": opponent_features,
            "combat_summary": {
                "ally_alive": final_context.get("ally_alive"),
                "enemy_alive": final_context.get("enemy_alive"),
                "ally_health_total": final_context.get("ally_health_total"),
                "enemy_health_total": final_context.get("enemy_health_total"),
                "ally_survival_rate": float(
                    final_context.get("ally_health_fraction", 0.0) or 0.0
                ),
                "enemy_kills": int(env_info.get("dead_enemies", 0) or 0),
                "ally_deaths": int(env_info.get("dead_allies", 0) or 0),
                "isolated_deaths": int(env_info.get("isolated_deaths", 0) or 0),
                "opponent_spec": str(
                    final_context.get("opponent_spec")
                    or (episode.get("initial_context") or {}).get("opponent_spec")
                    or (episode.get("metadata") or {}).get("opponent_spec")
                    or (episode.get("metadata") or {}).get("opponent_policy")
                    or ""
                ),
                "battle_won": bool(env_info.get("battle_won", False)),
            },
            "env_info": _to_jsonable(env_info),
        }
        episode["summary"] = summary
        episode["opponent_features"] = opponent_features

        bucket = "test" if episode["test_mode"] else "train"
        self._log_buffer[bucket].append(summary)
        if episode["test_mode"]:
            self._test_summaries.append(summary)
        else:
            self._train_summaries.append(summary)
            opp_key = opponent_bucket_key(summary["combat_summary"]["opponent_spec"])
            self._train_summaries_by_opp.setdefault(opp_key, []).append(summary)
        self._accumulators[bucket].add(opponent_features)
        self._accumulators["all"].add(opponent_features)

        episode_path = ""
        if self.save_episodes:
            bucket_dir = os.path.join(self.episodes_dir, bucket)
            os.makedirs(bucket_dir, exist_ok=True)
            episode_path = os.path.join(bucket_dir, f"episode_{self._counter:06d}.json")
            with open(episode_path, "w", encoding="utf-8") as handle:
                json.dump(_to_jsonable(episode), handle, indent=2, sort_keys=True)
                handle.write("\n")

        summary["episode_path"] = episode_path
        # Retain lightweight summary record only (avoid keeping millions of step dicts in RAM)
        self._completed.append({"summary": summary})
        self._counter += 1
        if self._counter == 1 or self._counter % self.summary_write_interval == 0:
            self._write_opponent_feature_summary()
        return summary

    def _summaries_for(self, test_mode, opponent_spec):
        if not opponent_spec:
            return self._test_summaries if test_mode else self._train_summaries
        opp_key = opponent_bucket_key(opponent_spec)
        if not test_mode:
            return self._train_summaries_by_opp.get(opp_key, [])
        return [
            row for row in self._test_summaries
            if opponent_bucket_key(row["combat_summary"]["opponent_spec"]) == opp_key
        ]

    def train_episode_count(self, opponent_spec=None):
        return len(self._summaries_for(False, opponent_spec))

    def recent_summaries(self, test_mode=False, limit=10, opponent_spec=None):
        source = self._summaries_for(test_mode, opponent_spec)
        if limit is None or limit <= 0:
            return list(source)
        return list(source[-int(limit) :])

    def completed_summaries(self, test_mode=None):
        if test_mode is None:
            return [episode["summary"] for episode in self._completed]
        if test_mode:
            return list(self._test_summaries)
        return list(self._train_summaries)

    def consume_log_summaries(self, test_mode):
        bucket = "test" if test_mode else "train"
        payload = list(self._log_buffer[bucket])
        self._log_buffer[bucket].clear()
        return payload

    def aggregate_opponent_features(self, test_mode=None, window=0, opponent_spec=None):
        window = int(window or 0)
        if opponent_spec:
            summaries = self._summaries_for(test_mode, opponent_spec)
            return self._feature_extractor.aggregate(summaries[-window:] if window > 0 else summaries)
        if window > 0:
            if test_mode is None:
                recent = self._completed[-window:]
                summaries = [item["summary"] for item in recent]
            else:
                source = self._test_summaries if test_mode else self._train_summaries
                summaries = source[-window:]
            return self._feature_extractor.aggregate(summaries)
        if test_mode is None:
            return self._accumulators["all"].to_summary()
        bucket = "test" if test_mode else "train"
        return self._accumulators[bucket].to_summary()

    def aggregate_friendly_casualties(self, test_mode=False, window=0, opponent_spec=None):
        source = self._summaries_for(test_mode, opponent_spec)
        window = int(window or 0)
        rows = source[-window:] if (window > 0 and len(source) > window) else list(source)
        if not rows:
            return {
                "episodes": 0,
                "win_rate": 0.0,
                "ally_survival_rate_mean": 0.0,
                "enemy_kills_mean": 0.0,
                "ally_deaths_mean": 0.0,
                "isolated_deaths_mean": 0.0,
                "ep_length_mean": 0.0,
            }
        n = float(len(rows))
        wins = sum(1 for r in rows if r.get("outcome") == "win")
        surv = sum(
            float((r.get("combat_summary") or {}).get("ally_survival_rate", 0.0) or 0.0)
            for r in rows
        )
        kills = sum(
            float((r.get("combat_summary") or {}).get("enemy_kills", 0.0) or 0.0)
            for r in rows
        )
        deaths = sum(
            float((r.get("combat_summary") or {}).get("ally_deaths", 0.0) or 0.0)
            for r in rows
        )
        iso = sum(
            float((r.get("combat_summary") or {}).get("isolated_deaths", 0.0) or 0.0)
            for r in rows
        )
        ep_len = sum(float(r.get("episode_length", 0.0) or 0.0) for r in rows)
        return {
            "episodes": len(rows),
            "win_rate": round(wins / n, 4),
            "ally_survival_rate_mean": round(surv / n, 4),
            "enemy_kills_mean": round(kills / n, 3),
            "ally_deaths_mean": round(deaths / n, 3),
            "isolated_deaths_mean": round(iso / n, 3),
            "ep_length_mean": round(ep_len / n, 1),
        }

    def aggregate_feature_shift(self, test_mode=False, window=64, opponent_spec=None):
        """Compare recent window vs preceding window opponent features to expose non-stationarity."""
        source = self._summaries_for(test_mode, opponent_spec)
        win = max(1, int(window or 64))
        if len(source) < win + max(4, win // 4):
            return None
        curr_rows = source[-win:]
        prev_rows = source[max(0, len(source) - 2 * win) : len(source) - win]
        if not prev_rows:
            return None
        curr_means = self._feature_extractor.aggregate(curr_rows).get("means", {})
        prev_means = self._feature_extractor.aggregate(prev_rows).get("means", {})
        keys = (
            "focus_fire_rate",
            "target_switch_rate",
            "engage_distance_proxy",
            "formation_spread_proxy",
            "opponent_fire_rate",
        )
        deltas = {}
        l1 = 0.0
        for k in keys:
            d = float(curr_means.get(k, 0.0)) - float(prev_means.get(k, 0.0))
            deltas[k] = round(d, 4)
            l1 += abs(d)
        return {
            "prev_episodes": len(prev_rows),
            "curr_episodes": len(curr_rows),
            "deltas": deltas,
            "shift_l1": round(l1, 4),
        }

    def flush_summary(self):
        self._write_opponent_feature_summary()

    def _write_opponent_feature_summary(self):
        path = os.path.join(self.output_dir, "opponent_feature_summary.json")
        payload = {
            "train": self.aggregate_opponent_features(test_mode=False),
            "test": self.aggregate_opponent_features(test_mode=True),
            "all": self.aggregate_opponent_features(test_mode=None),
        }
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(_to_jsonable(payload), handle, indent=2, sort_keys=True)
            handle.write("\n")
