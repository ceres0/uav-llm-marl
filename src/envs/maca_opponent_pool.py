import json
import os
import random


DEFAULT_P1_RULES = ["rule:attack", "rule:focus_fire", "rule:kiting"]
DEFAULT_WARMUP_RULES = ["rule:still", "rule:random"]


class OpponentPool:
    """
    Training opponent protocol manager (M4) supporting:
      - P0 ("p0" / "single"): fixed single opponent (default "rule:attack")
      - P1 ("p1" / "switching"): non-stationary switching rule pool every K episodes
        with optional warmup rules and optional holdout rule (for E6 generalization)
      - P2 ("p2" / "pfsp"): population training with Prioritized Fictitious Self-Play
        mixing rule pool (30%), own historical snapshots (50%), and optional frozen
        other-method networks (20%).

    Opponent switches occur strictly at episode boundaries via sample_for_episode().
    """

    def __init__(self, cfg=None, seed=0):
        cfg = dict(cfg or {})
        self.protocol = str(cfg.get("protocol", "p0") or "p0").strip().lower()
        self.rng = random.Random(int(seed))

        # P0 settings
        self.default_spec = str(
            cfg.get("default_spec", "rule:attack") or "rule:attack"
        ).strip()

        # P1 settings
        rules = cfg.get("rules")
        if rules is None:
            rules = DEFAULT_P1_RULES
        if isinstance(rules, str):
            rules = [r.strip() for r in rules.split(",") if r.strip()]
        self.rules = [
            r if (r.startswith("rule:") or r.startswith("policy:")) else f"rule:{r}"
            for r in rules
        ]
        holdout = cfg.get("holdout_rules") or []
        if isinstance(holdout, str):
            holdout = [r.strip() for r in holdout.split(",") if r.strip()]
        holdout_norm = {
            r if (r.startswith("rule:") or r.startswith("policy:")) else f"rule:{r}"
            for r in holdout
        }
        self.rules = [r for r in self.rules if r not in holdout_norm]
        if not self.rules:
            raise ValueError("opponent_pool.rules is empty after applying holdout_rules")

        warmup_rules = cfg.get("warmup_rules")
        if warmup_rules is None:
            warmup_rules = list(DEFAULT_WARMUP_RULES)
        elif isinstance(warmup_rules, str):
            warmup_rules = [r.strip() for r in warmup_rules.split(",") if r.strip()]
        self.warmup_rules = [
            r if (r.startswith("rule:") or r.startswith("policy:")) else f"rule:{r}"
            for r in warmup_rules
        ]
        self.warmup_rules = [r for r in self.warmup_rules if r not in holdout_norm]
        self.warmup_episodes = max(0, int(cfg.get("warmup_episodes", 0) or 0))
        self.switch_interval = max(1, int(cfg.get("switch_interval", 256) or 256))
        self.p1_random_order = bool(cfg.get("random_order", False))

        # P2 (PFSP) settings
        self.rule_weight = float(cfg.get("rule_weight", 0.30))
        self.self_snapshot_weight = float(cfg.get("self_snapshot_weight", 0.50))
        self.other_policy_weight = float(cfg.get("other_policy_weight", 0.20))
        self.pfsp_power = float(cfg.get("pfsp_power", 2.0))
        self.pfsp_floor = float(cfg.get("pfsp_floor", 0.05))
        self.win_rate_ema = float(cfg.get("win_rate_ema", 0.05))
        self.max_snapshots = max(1, int(cfg.get("max_snapshots", 32) or 32))

        self.self_snapshots = []
        for s in cfg.get("initial_self_snapshots") or []:
            self.add_snapshot(s)

        other_specs = cfg.get("other_policies") or []
        if isinstance(other_specs, str):
            other_specs = [s.strip() for s in other_specs.split(",") if s.strip()]
        self.other_policies = [
            s if (s.startswith("policy:") or s.startswith("rule:")) else f"policy:{s}"
            for s in other_specs
        ]

        # Tracking stats
        self.episode_counter = 0
        self._p1_last_block = -1
        self._p1_current_spec = self.rules[0]
        self.opponent_stats = {}  # spec -> {games, wins, draws, losses, ema_win_rate}
        self.switch_history = []  # list of {episode, spec, reason}

    def _ensure_stat(self, spec):
        if spec not in self.opponent_stats:
            self.opponent_stats[spec] = {
                "games": 0,
                "wins": 0,
                "draws": 0,
                "losses": 0,
                "ema_win_rate": 0.5,
            }
        return self.opponent_stats[spec]

    def add_snapshot(self, spec_or_path):
        spec = str(spec_or_path).strip()
        if not spec:
            return
        if not (spec.startswith("policy:") or spec.startswith("rule:")):
            spec = f"policy:{spec}"
        if spec not in self.self_snapshots:
            self.self_snapshots.append(spec)
            if len(self.self_snapshots) > self.max_snapshots:
                self.self_snapshots = self.self_snapshots[-self.max_snapshots :]
            self._ensure_stat(spec)

    def current_p1_spec(self, episode_index=None):
        ep = self.episode_counter if episode_index is None else int(episode_index)
        if self.warmup_episodes > 0 and ep < self.warmup_episodes and self.warmup_rules:
            block_size = max(1, self.warmup_episodes // len(self.warmup_rules))
            idx = min(len(self.warmup_rules) - 1, ep // block_size)
            return self.warmup_rules[idx]
        eff_ep = max(0, ep - self.warmup_episodes)
        block = eff_ep // self.switch_interval
        if block != self._p1_last_block:
            self._p1_last_block = block
            if self.p1_random_order and len(self.rules) > 1:
                candidates = [r for r in self.rules if r != self._p1_current_spec]
                self._p1_current_spec = self.rng.choice(candidates)
            else:
                self._p1_current_spec = self.rules[block % len(self.rules)]
            self.switch_history.append(
                {
                    "episode": ep,
                    "block": block,
                    "spec": self._p1_current_spec,
                }
            )
        return self._p1_current_spec

    def _pfsp_sample(self, candidates):
        if len(candidates) == 1:
            return candidates[0]
        weights = []
        for spec in candidates:
            st = self._ensure_stat(spec)
            wr = min(1.0, max(0.0, float(st["ema_win_rate"])))
            # Prioritize opponents that defeat us (low our win rate => high weight)
            w = ((1.0 - wr) ** self.pfsp_power) + self.pfsp_floor
            weights.append(w)
        total = sum(weights)
        if total <= 0.0:
            return self.rng.choice(candidates)
        r = self.rng.random() * total
        acc = 0.0
        for spec, w in zip(candidates, weights):
            acc += w
            if r <= acc:
                return spec
        return candidates[-1]

    def sample_for_episode(self):
        """Sample an opponent spec for the next training episode."""
        if self.protocol in ("p0", "single", "fixed"):
            spec = self.default_spec
        elif self.protocol in ("p1", "switching"):
            spec = self.current_p1_spec(self.episode_counter)
        elif self.protocol in ("p2", "pfsp", "population"):
            buckets = []
            if self.rules and self.rule_weight > 0:
                buckets.append(("rule", self.rule_weight, self.rules))
            if self.self_snapshots and self.self_snapshot_weight > 0:
                buckets.append(
                    ("self", self.self_snapshot_weight, self.self_snapshots)
                )
            if self.other_policies and self.other_policy_weight > 0:
                buckets.append(
                    ("other", self.other_policy_weight, self.other_policies)
                )
            if not buckets:
                spec = self.default_spec
            else:
                total_w = sum(b[1] for b in buckets)
                r = self.rng.random() * total_w
                acc = 0.0
                chosen_bucket = buckets[-1]
                for b in buckets:
                    acc += b[1]
                    if r <= acc:
                        chosen_bucket = b
                        break
                bucket_name, _, candidates = chosen_bucket
                if bucket_name == "self":
                    spec = self._pfsp_sample(candidates)
                elif bucket_name == "other":
                    spec = self._pfsp_sample(candidates)
                else:
                    spec = self.rng.choice(candidates)
        else:
            raise ValueError(f"Unknown opponent pool protocol: {self.protocol}")

        self._ensure_stat(spec)
        return spec

    def sample_batch(self, batch_size):
        """Sample opponent specs for a batch of parallel workers at reset."""
        if self.protocol in ("p1", "switching"):
            # Synchronize all parallel workers on the same regime block for clean P1 transitions
            spec = self.current_p1_spec(self.episode_counter)
            self._ensure_stat(spec)
            return [spec for _ in range(int(batch_size))]
        return [self.sample_for_episode() for _ in range(int(batch_size))]

    def record_outcome(self, spec, battle_won=0, battle_draw=0):
        """Update episode counter and PFSP win-rate estimate after an episode ends."""
        self.episode_counter += 1
        if not spec:
            return
        st = self._ensure_stat(spec)
        won = 1 if battle_won else 0
        draw = 1 if (not won and battle_draw) else 0
        lost = 1 if (not won and not draw) else 0
        st["games"] += 1
        st["wins"] += won
        st["draws"] += draw
        st["losses"] += lost
        score = 1.0 if won else (0.5 if draw else 0.0)
        alpha = self.win_rate_ema if st["games"] > 1 else 0.25
        st["ema_win_rate"] = (1.0 - alpha) * st["ema_win_rate"] + alpha * score

    def summary(self):
        return {
            "protocol": self.protocol,
            "episode_counter": self.episode_counter,
            "n_self_snapshots": len(self.self_snapshots),
            "n_other_policies": len(self.other_policies),
            "rules": list(self.rules),
            "self_snapshots": list(self.self_snapshots),
            "other_policies": list(self.other_policies),
            "opponent_stats": {k: dict(v) for k, v in self.opponent_stats.items()},
            "switch_history": list(self.switch_history[-50:]),
        }

    def save_registry(self, path):
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(self.summary(), fh, indent=2, sort_keys=True)
            fh.write("\n")
