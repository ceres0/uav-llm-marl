import json
import math
import os
import random


UNIFORM_WEIGHTS = [0.25, 0.25, 0.25, 0.25]
WEIGHT_NAMES = ("damage", "range", "evasion", "formation")
WEIGHT_KEY_ALIASES = (
    ("damage", "phi1", "w1", "expected_damage", "focus_fire"),
    ("range", "phi2", "w2", "engage_distance", "engagement_range"),
    ("evasion", "phi3", "w3", "threat_evasion", "survival"),
    ("formation", "phi4", "w4", "cohesion", "formation_cohesion"),
)


def project_bounded_simplex(values, w_min=0.05, w_max=0.70, tol=1e-12):
    """
    Exact Euclidean projection onto the capped simplex:
        C = { w in R^d : sum(w) = 1, w_min <= w_k <= w_max }

    Uses bisection on the scalar Lagrange multiplier tau such that
        sum_k clip(v_k - tau, w_min, w_max) = 1.
    """
    v = [float(x) for x in values]
    d = len(v)
    if d == 0:
        raise ValueError("Cannot project empty vector onto simplex.")
    w_min = float(w_min)
    w_max = float(w_max)
    if d * w_min > 1.0 + 1e-9 or d * w_max < 1.0 - 1e-9 or w_min > w_max:
        raise ValueError(
            f"Infeasible simplex bounds [{w_min}, {w_max}] for dimension {d}."
        )

    lo = min(v) - w_max - 1.0
    hi = max(v) - w_min + 1.0

    def _clipped(tau):
        return [min(w_max, max(w_min, x - tau)) for x in v]

    for _ in range(80):
        mid = 0.5 * (lo + hi)
        s = sum(_clipped(mid))
        if abs(s - 1.0) <= tol:
            lo = hi = mid
            break
        if s > 1.0:
            lo = mid
        else:
            hi = mid

    proj = _clipped(0.5 * (lo + hi))
    # Final tiny renormalization absorption on unconstrained coordinates
    err = 1.0 - sum(proj)
    if abs(err) > 0.0:
        free = [i for i, x in enumerate(proj) if w_min + 1e-9 < x < w_max - 1e-9]
        if free:
            adj = err / len(free)
            for i in free:
                proj[i] = min(w_max, max(w_min, proj[i] + adj))
    return proj


def _extract_raw_weight_vector(raw):
    """Extract a 4-element numeric list from list/tuple or keyed dict, or raise ValueError."""
    if raw is None:
        raise ValueError("shaping_weights is missing")
    if isinstance(raw, dict):
        extracted = []
        lowered = {str(k).strip().lower(): v for k, v in raw.items()}
        for aliases in WEIGHT_KEY_ALIASES:
            found = None
            for alias in aliases:
                if alias in lowered:
                    found = lowered[alias]
                    break
            if found is None:
                raise ValueError(f"shaping_weights dict missing key for {aliases[0]}")
            extracted.append(found)
        seq = extracted
    elif isinstance(raw, (list, tuple)):
        seq = list(raw)
    else:
        raise ValueError(f"shaping_weights must be a list of 4 numbers, got {type(raw).__name__}")

    if len(seq) != 4:
        raise ValueError(f"shaping_weights must have length 4, got {len(seq)}")

    nums = []
    for idx, item in enumerate(seq):
        if isinstance(item, bool) or item is None:
            raise ValueError(f"shaping_weights[{idx}] is invalid ({item!r})")
        try:
            val = float(item)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(f"shaping_weights[{idx}] is not numeric ({item!r})") from exc
        if not math.isfinite(val):
            raise ValueError(f"shaping_weights[{idx}] is non-finite ({val})")
        nums.append(val)
    return nums


def validate_and_project_shaping_weights(
    raw,
    prev_weights=None,
    *,
    w_min=0.05,
    w_max=0.70,
):
    """
    Validate and project LLM/external shaping_weights independently of opponent_profile.

    Returns (weights_list, status, message) where status is one of:
      - "ok": raw weights already satisfied bounds and sum-to-1
      - "projected": raw weights were finite 4-vectors but out-of-bounds / unnormalized -> projected
      - "fallback": structural error, wrong dimension, non-numeric, or NaN/Inf -> kept prev_weights
    """
    fallback = list(prev_weights) if prev_weights is not None else list(UNIFORM_WEIGHTS)
    try:
        nums = _extract_raw_weight_vector(raw)
    except ValueError as exc:
        return fallback, "fallback", str(exc)

    in_bounds = all(w_min - 1e-6 <= x <= w_max + 1e-6 for x in nums)
    sum_ok = abs(sum(nums) - 1.0) <= 1e-4
    projected = project_bounded_simplex(nums, w_min=w_min, w_max=w_max)
    max_diff = max(abs(a - b) for a, b in zip(nums, projected))
    if in_bounds and sum_ok and max_diff <= 1e-4:
        return projected, "ok", ""
    return (
        projected,
        "projected",
        f"projected from {[round(x, 4) for x in nums]} to {[round(x, 4) for x in projected]}",
    )


def rule_map_profile_to_weights(
    profile=None,
    *,
    opponent_style=None,
    feature_summary=None,
    w_min=0.05,
    w_max=0.70,
):
    """
    Handcrafted domain rule mapping (ablation A2):
    8-D opponent profile + combat features -> 4-D potential weights [w1, w2, w3, w4]
    corresponding to [expected_damage, engagement_range, threat_evasion, formation].
    """
    style = str(opponent_style or "").strip().lower()
    vec = []
    means = {}

    if isinstance(profile, dict):
        style = style or str(profile.get("opponent_style", "") or "").strip().lower()
        vec = list(profile.get("behavior_vector") or [])
        fs = profile.get("feature_summary") or {}
        if isinstance(fs, dict):
            means = dict(fs.get("means") or {})
    elif hasattr(profile, "behavior_vector"):
        style = style or str(getattr(profile, "opponent_style", "") or "").strip().lower()
        vec = list(getattr(profile, "behavior_vector") or [])
        fs = getattr(profile, "feature_summary", None) or {}
        if isinstance(fs, dict):
            means = dict(fs.get("means") or {})
    elif isinstance(profile, (list, tuple)):
        vec = [float(x) for x in profile]

    if isinstance(feature_summary, dict) and feature_summary.get("means"):
        means = dict(feature_summary["means"])

    # Infer style from one-hot prefix if not provided
    if not style and len(vec) >= 4:
        prefix = [float(x) for x in vec[:4]]
        if max(prefix) >= 0.8 and sum(1 for x in prefix if x >= 0.8) == 1:
            idx = prefix.index(max(prefix))
            style = (
                "aggressive_focus_fire",
                "evasive_kiting",
                "scattered_target_switching",
                "balanced",
            )[idx]

    # Style-specific tactical prior: [damage, range, evasion, formation]
    priors = {
        "aggressive_focus_fire": [0.28, 0.14, 0.38, 0.20],
        "evasive_kiting": [0.32, 0.38, 0.14, 0.16],
        "scattered_target_switching": [0.38, 0.20, 0.16, 0.26],
        "balanced": [0.28, 0.24, 0.26, 0.22],
        "unknown": [0.25, 0.25, 0.25, 0.25],
    }
    base = list(priors.get(style, priors["unknown"]))

    # Extract behavioral indicators (works with both feature means & 8D vector)
    focus = float(means.get("focus_fire_rate", vec[4] if len(vec) >= 8 else 0.0) or 0.0)
    switch = float(means.get("target_switch_rate", vec[6] if len(vec) >= 8 else 0.0) or 0.0)
    dist = float(means.get("engage_distance_proxy", vec[7] if len(vec) >= 8 else 0.0) or 0.0)
    spread = float(means.get("formation_spread_proxy", 0.0) or 0.0)
    fire_rate = float(means.get("opponent_fire_rate", 0.25) if "opponent_fire_rate" in means else 0.25)

    # Smooth continuous adjustments anchored around nominal operating points
    w1 = base[0] + 0.12 * (switch - 0.3) - 0.06 * (focus - 0.5) + 0.12 * (0.25 - fire_rate)
    w2 = base[1] + 0.18 * (dist - 0.35) + 0.10 * (0.25 - fire_rate)
    w3 = base[2] + 0.18 * (focus - 0.5) - 0.10 * (dist - 0.35) + 0.22 * (fire_rate - 0.25)
    w4 = base[3] + 0.10 * (spread - 0.25) - 0.06 * (focus - 0.5)

    return project_bounded_simplex([w1, w2, w3, w4], w_min=w_min, w_max=w_max)


def compute_pbrs_lambda(t_env, t_max, lambda0=1.0, decay_frac=0.6):
    """
    Linear annealing schedule for learner-side PBRS scale lambda(t_env).
    When decay_frac is None, <= 0, or inf, returns constant lambda0 (A5 ablation).
    """
    lam0 = float(lambda0)
    if lam0 <= 0.0:
        return 0.0
    if decay_frac is None:
        return lam0
    df = float(decay_frac)
    if df <= 0.0 or math.isinf(df):
        return lam0
    t_decay = max(1.0, df * float(max(1, t_max)))
    progress = min(1.0, max(0.0, float(t_env) / t_decay))
    return lam0 * (1.0 - progress)


class ShapingWeightManager:
    """
    Manages the 4-D PBRS potential weight vector w in C = {sum w = 1, w_min <= w <= w_max}
    with independent validation, capped-simplex projection, EMA smoothing, and logging.
    """

    def __init__(self, pbrs_cfg=None, output_dir=None, seed=0):
        cfg = dict(pbrs_cfg or {})
        self.enabled = bool(cfg.get("enabled", False))
        self.source = str(cfg.get("weights_source", "llm") or "llm").strip().lower()
        self.eta = float(cfg.get("eta", 0.55))
        self.eta = min(1.0, max(0.0, self.eta))
        self.w_min = float(cfg.get("w_min", 0.05))
        self.w_max = float(cfg.get("w_max", 0.70))
        self.output_dir = output_dir
        self.rng = random.Random(int(seed) + 31337)

        fixed = cfg.get("fixed_weights")
        if self.source == "fixed" and fixed is not None:
            init_w, _, _ = validate_and_project_shaping_weights(
                fixed, UNIFORM_WEIGHTS, w_min=self.w_min, w_max=self.w_max
            )
            self.weights = init_w
        else:
            self.weights = list(UNIFORM_WEIGHTS)

        self.last_raw_weights = list(self.weights)
        self.last_status = "init"
        self.last_rationale = ""
        self.stats = {
            "updates": 0,
            "ok": 0,
            "projected": 0,
            "fallback": 0,
        }
        self.history = []

    def current_shaping_weights(self, opponent_spec=None):
        return list(self.weights)

    def _sample_dirichlet_weights(self):
        # Symmetric Dirichlet(1,1,1,1) via Exp(1) draws
        draws = [-math.log(max(1e-12, self.rng.random())) for _ in range(4)]
        s = sum(draws)
        raw = [x / s for x in draws]
        return project_bounded_simplex(raw, w_min=self.w_min, w_max=self.w_max)

    def _apply_ema(self, target_w):
        # Convex combination preserves sum=1 and [w_min, w_max] bounds
        new_w = [
            (1.0 - self.eta) * old + self.eta * new
            for old, new in zip(self.weights, target_w)
        ]
        # Clean tiny floating point drift without moving valid interior weights
        return project_bounded_simplex(new_w, w_min=self.w_min, w_max=self.w_max)

    def update(
        self,
        *,
        llm_raw_weights=None,
        rationale="",
        opponent_profile=None,
        feature_summary=None,
        episode_count=0,
        t_env=0,
        opponent_spec="",
    ):
        """
        Update shaping weights at a refresh event according to `self.source`:
          - uniform: stay [0.25]*4
          - fixed: stay fixed_weights
          - random: sample Dirichlet -> project -> EMA
          - rule: rule_map_profile_to_weights -> EMA
          - llm: validate_and_project_shaping_weights(llm_raw_weights) -> EMA
        """
        self.stats["updates"] += 1
        status = "ok"
        detail = ""
        llm_raw = None

        if self.source == "uniform":
            target = list(UNIFORM_WEIGHTS)
            self.weights = target
        elif self.source == "fixed":
            target = list(self.weights)
        elif self.source == "random":
            target = self._sample_dirichlet_weights()
            self.weights = self._apply_ema(target)
        elif self.source == "rule":
            target = rule_map_profile_to_weights(
                opponent_profile,
                feature_summary=feature_summary,
                w_min=self.w_min,
                w_max=self.w_max,
            )
            self.weights = self._apply_ema(target)
        elif self.source == "llm":
            target, status, detail = validate_and_project_shaping_weights(
                llm_raw_weights,
                prev_weights=self.weights,
                w_min=self.w_min,
                w_max=self.w_max,
            )
            if status in self.stats:
                self.stats[status] += 1
            if status != "fallback":
                llm_raw = _extract_raw_weight_vector(llm_raw_weights)
                self.weights = self._apply_ema(target)
        else:
            raise ValueError(f"Unknown pbrs weights_source: {self.source}")

        if self.source != "llm":
            self.stats["ok"] += 1

        self.last_raw_weights = list(target)
        self.last_status = status
        self.last_rationale = str(rationale or "")

        projected = [round(float(x), 6) for x in target]
        record = {
            "episode_count": int(episode_count),
            "t_env": int(t_env),
            "source": self.source,
            "opponent_spec": str(opponent_spec or ""),
            "opponent_style": (
                opponent_profile.opponent_style
                if hasattr(opponent_profile, "opponent_style")
                else (
                    opponent_profile.get("opponent_style", "")
                    if isinstance(opponent_profile, dict)
                    else ""
                )
            ),
            "llm_raw_weights": llm_raw,
            "raw_weights": list(projected),
            "projected_weights": projected,
            "ema_weights": [round(float(x), 6) for x in self.weights],
            "status": status,
            "detail": detail,
            "rationale": self.last_rationale,
        }
        self.history.append(record)
        self._persist(record)
        return list(self.weights), record

    def _persist(self, record):
        if not self.output_dir:
            return
        os.makedirs(self.output_dir, exist_ok=True)
        hist_path = os.path.join(self.output_dir, "shaping_weights_history.jsonl")
        with open(hist_path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")
        latest_path = os.path.join(self.output_dir, "shaping_weights.json")
        with open(latest_path, "w", encoding="utf-8") as fh:
            json.dump(
                {
                    "weights": list(self.weights),
                    "source": self.source,
                    "eta": self.eta,
                    "stats": dict(self.stats),
                    "latest": record,
                },
                fh,
                indent=2,
                ensure_ascii=False,
                sort_keys=True,
            )
            fh.write("\n")
