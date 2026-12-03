import math
import torch as th

from llm_marl.shaping_weights import UNIFORM_WEIGHTS, compute_pbrs_lambda


def parse_center_phi(raw) -> tuple[str, float]:
    if raw is None or raw is False:
        return "none", 0.0
    if raw is True:
        return "initial", 0.0
    if isinstance(raw, str):
        raw = raw.strip().lower()
        if raw in ("", "none", "null", "false", "off"):
            return "none", 0.0
        if raw in ("initial", "init", "s0", "true"):
            return "initial", 0.0
    if isinstance(raw, (int, float, str)):
        try:
            value = float(raw)
        except (ValueError, OverflowError):
            pass
        else:
            if math.isfinite(value):
                return "const", value
    raise ValueError(f"pbrs.center_phi must be 'none', 'initial', or a finite number; got {raw!r}")


def _parse_decay_frac(raw):
    if raw is None:
        return None
    if isinstance(raw, str):
        s = raw.strip().lower()
        if s in ("", "none", "null", "inf", "infinity", "false"):
            return None
        return float(s)
    val = float(raw)
    if math.isinf(val) or val <= 0.0:
        return None
    return val


class LearnerPBRSHelper:
    """
    Learner-side dynamic Potential-Based Reward Shaping (M2).

    Computes on-the-fly shaping bonuses using the episode's EMA weight vector w
    and annealing factor lambda(t_env) without storing shaped rewards in the
    replay buffer:
        r_pbrs(t) = lambda(t_env) * [gamma * (1 - term_t) * Phi_eff(t+1) - Phi_eff(t)]
    Phi_eff is the optionally centered weighted potential.
    No clipping is applied (preserving exact telescoping / Ng 1999 & Devlin 2012 invariance).
    """

    def __init__(self, args, device):
        self.args = args
        self.device = device
        cfg = dict(getattr(args, "pbrs", {}) or {})
        self.enabled = bool(cfg.get("enabled", False))
        self.mode = str(cfg.get("mode", "learner") or "learner").strip().lower()
        self.lambda0 = float(cfg.get("lambda0", 1.0))
        self.decay_frac = _parse_decay_frac(cfg.get("decay_frac", 0.6))
        self.center_phi_mode, self.center_phi_const = parse_center_phi(cfg.get("center_phi", "none"))
        self.inject_weights_to_mixer = bool(
            cfg.get("inject_weights_to_mixer", True)
        )
        self.gate_mixer_w_by_lambda = bool(cfg.get("gate_mixer_w_by_lambda", True))
        raw_mask = cfg.get("phi_mask", [1.0, 1.0, 1.0, 1.0]) or [1.0, 1.0, 1.0, 1.0]
        if len(raw_mask) != 4:
            raise ValueError(f"pbrs.phi_mask must have length 4, got {raw_mask}")
        self.phi_mask = th.tensor(
            [float(x) for x in raw_mask], dtype=th.float32
        ).view(1, 1, 4)
        self.weight_provider = None

    def set_weight_provider(self, provider):
        self.weight_provider = provider

    def current_weights_list(self):
        if self.weight_provider is not None and callable(
            getattr(self.weight_provider, "current_shaping_weights", None)
        ):
            w = self.weight_provider.current_shaping_weights()
            if w is not None and len(w) == 4:
                return [float(x) for x in w]
        return list(UNIFORM_WEIGHTS)

    def weights_tensor(self, batch_size, seq_len, ref_tensor):
        w = th.tensor(
            self.current_weights_list(),
            dtype=ref_tensor.dtype,
            device=ref_tensor.device,
        )
        return w.view(1, 1, 4).expand(batch_size, seq_len, 4)

    def _effective_batch_weights(self, batch, ref_tensor):
        if "pbrs_weights" in batch.scheme:
            weights = batch["pbrs_weights"].to(ref_tensor).unsqueeze(1)
            valid = weights.abs().sum(dim=-1, keepdim=True) > 0
            if not valid.all():
                fallback = self.weights_tensor(batch.batch_size, 1, ref_tensor)
                weights = th.where(valid, weights, fallback)
        else:
            weights = self.weights_tensor(batch.batch_size, 1, ref_tensor)

        effective = weights * self.phi_mask.to(ref_tensor)
        total = effective.sum(dim=-1, keepdim=True)
        return effective / th.where(total > 1e-8, total, 1.0)

    def _mixer_gate(self, lam):
        if not self.gate_mixer_w_by_lambda:
            return 1.0
        return min(1.0, max(0.0, lam / self.lambda0)) if self.lambda0 > 0.0 else 0.0

    def mixer_weights_tensor(self, batch, seq_len, t_env, ref_tensor):
        effective = self._effective_batch_weights(batch, ref_tensor)
        gate = self._mixer_gate(self.current_lambda(t_env))
        return (effective * gate).expand(-1, seq_len, -1)

    def current_lambda(self, t_env):
        if not self.enabled or self.mode != "learner":
            return 0.0
        return compute_pbrs_lambda(
            t_env=t_env,
            t_max=getattr(self.args, "t_max", 2000000),
            lambda0=self.lambda0,
            decay_frac=self.decay_frac,
        )

    def compute_shaping_bonus(self, batch, terminated, mask, t_env):
        """
        Returns (r_pbrs_tensor_or_None, stats_dict).
        When lambda(t_env) == 0.0, returns (None, stats) so the reward tensor is
        bit-for-bit identical to the unshaped baseline.
        """
        if not self.enabled or self.mode != "learner" or "phi" not in batch.scheme:
            return None, {}

        lam = self.current_lambda(t_env)
        phi_all = batch["phi"]  # (B, T+1, 4)
        effective = self._effective_batch_weights(batch, phi_all)
        mean_weights = effective.mean(dim=0).flatten().tolist()
        phi_t = phi_all[:, :-1] * self.phi_mask.to(phi_all)

        Phi_all = (phi_all * effective).sum(dim=-1, keepdim=True)
        Phi_t, Phi_next = Phi_all[:, :-1], Phi_all[:, 1:]
        Phi_t_eff, Phi_next_eff = Phi_t, Phi_next
        if self.center_phi_mode != "none":
            Phi_ref = Phi_all[:, 0:1] if self.center_phi_mode == "initial" else self.center_phi_const
            Phi_t_eff, Phi_next_eff = Phi_t - Phi_ref, Phi_next - Phi_ref

        mask_sum = max(1.0, float(mask.sum().item()))
        stats = {
            "pbrs/lambda": float(lam),
            "pbrs/mixer_gate": self._mixer_gate(lam),
            "pbrs/w1_damage": mean_weights[0],
            "pbrs/w2_range": mean_weights[1],
            "pbrs/w3_evasion": mean_weights[2],
            "pbrs/w4_formation": mean_weights[3],
            "pbrs/phi_total_mean": float((Phi_t * mask).sum().item() / mask_sum),
        }
        if "reward" in batch.scheme:
            env_reward = batch["reward"][:, :-1]
            stats["pbrs/env_r_abs_mean"] = (
                (env_reward.abs().mean(dim=-1, keepdim=True) * mask).sum().item() / mask_sum
            )
        for k in range(4):
            stats[f"pbrs/phi{k + 1}_mean"] = float(
                (phi_t[:, :, k : k + 1] * mask).sum().item() / mask_sum
            )

        if self.center_phi_mode != "none":
            stats["pbrs/phi_centered_mean"] = float((Phi_t_eff * mask).sum().item() / mask_sum)

        if lam == 0.0:
            stats["pbrs/r_abs_mean"] = 0.0
            return None, stats

        # True terminal transitions have zero effective next potential, even after centering.
        r_pbrs = lam * (self.args.gamma * (1.0 - terminated) * Phi_next_eff - Phi_t_eff)
        stats["pbrs/r_abs_mean"] = float((r_pbrs.abs() * mask).sum().item() / mask_sum)
        stats["pbrs/r_mean"] = float((r_pbrs * mask).sum().item() / mask_sum)
        return r_pbrs, stats

    @staticmethod
    def log_stats(logger, stats, t_env):
        if not stats or logger is None:
            return
        for key, value in stats.items():
            logger.log_stat(key, value, t_env)
