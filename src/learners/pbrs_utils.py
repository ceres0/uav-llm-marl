import math
import torch as th

from llm_marl.shaping_weights import UNIFORM_WEIGHTS, compute_pbrs_lambda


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

    Computes on-the-fly shaping bonuses using the current EMA weight vector w
    and annealing factor lambda(t_env) without storing shaped rewards in the
    replay buffer:
        r_pbrs(t) = lambda(t_env) * [gamma * (1 - term_t) * (w . phi_{t+1}) - (w . phi_t)]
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
        self.inject_weights_to_mixer = bool(
            cfg.get("inject_weights_to_mixer", True)
        )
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
        w_list = self.current_weights_list()
        phi_all = batch["phi"]  # (B, T+1, 4)
        phi_mask = self.phi_mask.to(device=phi_all.device, dtype=phi_all.dtype)
        phi_t = phi_all[:, :-1] * phi_mask
        phi_next = phi_all[:, 1:] * phi_mask
        w_t = th.tensor(w_list, dtype=phi_all.dtype, device=phi_all.device).view(
            1, 1, 4
        )

        # Effective potential Phi_w(s) = w^T phi(s)
        Phi_t = (phi_t * w_t).sum(dim=-1, keepdim=True)
        Phi_next = (phi_next * w_t).sum(dim=-1, keepdim=True)

        mask_sum = max(1.0, float(mask.sum().item()))
        stats = {
            "pbrs/lambda": float(lam),
            "pbrs/w1_damage": float(w_list[0]),
            "pbrs/w2_range": float(w_list[1]),
            "pbrs/w3_evasion": float(w_list[2]),
            "pbrs/w4_formation": float(w_list[3]),
            "pbrs/phi_total_mean": float((Phi_t * mask).sum().item() / mask_sum),
        }
        for k in range(4):
            stats[f"pbrs/phi{k + 1}_mean"] = float(
                (phi_t[:, :, k : k + 1] * mask).sum().item() / mask_sum
            )

        if lam == 0.0:
            stats["pbrs/r_abs_mean"] = 0.0
            return None, stats

        r_pbrs = lam * (self.args.gamma * (1.0 - terminated) * Phi_next - Phi_t)
        stats["pbrs/r_abs_mean"] = float((r_pbrs.abs() * mask).sum().item() / mask_sum)
        stats["pbrs/r_mean"] = float((r_pbrs * mask).sum().item() / mask_sum)
        return r_pbrs, stats

    @staticmethod
    def log_stats(logger, stats, t_env):
        if not stats or logger is None:
            return
        for key, value in stats.items():
            logger.log_stat(key, value, t_env)
