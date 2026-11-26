import math
import numpy as np


# Matches MaCA strike_calc.py: detection_hit_probability[src] / detection_hit_probability[0]
# where detection_hit_probability = [0.2, 0.3, 0.9, 0.6]
SRC_RATIO = {0: 1.0, 1: 1.5, 2: 4.5, 3: 3.0}


def missile_kill_prob(strike_item):
    """Exact expected kill probability of an in-flight MaCA missile."""
    mtype = int(strike_item.get("missile_type", 1))
    base = 0.06 if mtype == 1 else 0.14
    op_count = int(strike_item.get("op_count", 0) or 0)
    src = int(strike_item.get("information_source_type", 2))
    ratio = SRC_RATIO.get(src, 4.5)
    return min(1.0, max(0.0, (base + 0.01 * op_count) * ratio))


def compute_soft_hp(target_units, strike_list):
    """
    Continuous soft survival probability h_tilde in [0, 1] for MaCA units
    based on in-flight missiles and radar illumination op_count.
    """
    hp = [1.0 if u.get("alive", False) else 0.0 for u in target_units]
    for st in strike_list or []:
        tid = int(st.get("target_id", 0) or 0) - 1
        if 0 <= tid < len(hp) and hp[tid] > 0.0:
            hp[tid] *= 1.0 - missile_kill_prob(st)
    return hp


def default_formation_distance(size_y, n_ally_fighters):
    """Map-calibrated initial fighter formation spacing: size_y / (n_fighters + 1)."""
    return float(size_y) / float(max(2, int(n_ally_fighters) + 1))


def compute_potential_from_state_dict(
    state_dict,
    *,
    mode="revised",
    d_opt=110.0,
    sigma_d=40.0,
    d_safe=180.0,
    d_coll=10.0,
    d_form=None,
    sigma_f=40.0,
    awacs_safe_dist=400.0,
):
    """
    Compute 4-D tactical potential phi(s) in [0, 1]^4 from a standardized state dict.

    Forward-compatible interface for both MaCA (soft HP from in-flight missiles)
    and future 3D/PyBullet UAV combat (continuous unit `hp` in [0, 1]).

    state_dict keys:
      - ally_units: list of dicts {pos_x, pos_y, alive, is_fighter, hp(optional)}
      - enemy_units: list of dicts {pos_x, pos_y, alive, is_fighter, hp(optional)}
      - ally_strike_list: in-flight missiles fired by allies targeting enemies
      - enemy_strike_list: in-flight missiles fired by enemies targeting allies
      - size_y: map height (used for auto d_form calibration)
    """
    a_units = state_dict["ally_units"]
    e_units = state_dict["enemy_units"]
    nA0 = max(1, len(a_units))
    nE0 = max(1, len(e_units))
    n_ally_fgts = sum(1 for u in a_units if u.get("is_fighter", True))

    if d_form is None or float(d_form) <= 0.0:
        d_form_val = default_formation_distance(
            state_dict.get("size_y", 600.0), n_ally_fgts
        )
    else:
        d_form_val = float(d_form)

    d_opt = float(d_opt)
    sigma_d = max(1e-6, float(sigma_d))
    d_safe = max(1e-6, float(d_safe))
    d_coll = float(d_coll)
    sigma_f = max(1e-6, float(sigma_f))
    awacs_safe_dist = max(1e-6, float(awacs_safe_dist))

    use_legacy = str(mode).strip().lower() == "legacy"

    # 1. Survival / soft health vectors
    if use_legacy:
        h_e = [1.0 if u.get("alive", False) else 0.0 for u in e_units]
        h_a = [1.0 if u.get("alive", False) else 0.0 for u in a_units]
    else:
        if e_units and "hp" in e_units[0] and e_units[0]["hp"] is not None:
            h_e = [
                min(1.0, max(0.0, float(u["hp"]))) if u.get("alive", False) else 0.0
                for u in e_units
            ]
        else:
            h_e = compute_soft_hp(e_units, state_dict.get("ally_strike_list", []))
        if a_units and "hp" in a_units[0] and a_units[0]["hp"] is not None:
            h_a = [
                min(1.0, max(0.0, float(u["hp"]))) if u.get("alive", False) else 0.0
                for u in a_units
            ]
        else:
            h_a = compute_soft_hp(a_units, state_dict.get("enemy_strike_list", []))

    alive_a = [
        (i, float(u["pos_x"]), float(u["pos_y"]), bool(u.get("is_fighter", True)))
        for i, u in enumerate(a_units)
        if u.get("alive", False)
    ]
    alive_e = [
        (float(u["pos_x"]), float(u["pos_y"]))
        for u in e_units
        if u.get("alive", False)
    ]

    # phi1: Expected damage potential
    phi1 = 1.0 - sum(math.sqrt(max(0.0, h)) for h in h_e) / float(nE0)

    # Nearest-enemy distances for alive allies
    d_min = {}
    for i, x, y, _ in alive_a:
        d_min[i] = min(
            (math.hypot(x - ex, y - ey) for ex, ey in alive_e),
            default=float("inf"),
        )

    # phi2: Engagement distance potential
    inv_2sig_d2 = 1.0 / (2.0 * sigma_d * sigma_d)
    if use_legacy:
        g2 = [
            math.exp(-((d_min[i] - d_opt) ** 2) * inv_2sig_d2) if alive_e else 0.0
            for i, _, _, _ in alive_a
        ]
        phi2 = sum(g2) / float(max(1, len(alive_a)))
    else:
        g2 = [
            math.exp(-((d_min[i] - d_opt) ** 2) * inv_2sig_d2) if alive_e else 0.0
            for i, _, _, is_fgt in alive_a
            if is_fgt
        ]
        phi2 = sum(g2) / float(nA0)

    # phi3: Threat evasion (+ AWACS rear-safety in heterogeneous maps)
    phi3_terms = []
    for i, _, _, is_fgt in alive_a:
        hi = h_a[i]
        if use_legacy or is_fgt:
            safe_ratio = min(d_min[i], d_safe) / d_safe if alive_e else 1.0
            phi3_terms.append(hi + 0.5 * (1.0 - hi) * safe_ratio)
        else:
            # AWACS / detector: stay alive and maintain rear standoff >= radar range
            rear_ratio = (
                min(d_min[i], awacs_safe_dist) / awacs_safe_dist
                if alive_e
                else 1.0
            )
            phi3_terms.append(hi * (0.5 + 0.5 * rear_ratio))
    phi3 = sum(phi3_terms) / float(nA0)

    # phi4: Formation cohesion & collision avoidance
    inv_2sig_f2 = 1.0 / (2.0 * sigma_f * sigma_f)
    g4 = []
    for i, x, y, _ in alive_a:
        da = min(
            (math.hypot(x - x2, y - y2) for j, x2, y2, _ in alive_a if j != i),
            default=float("inf"),
        )
        if da <= d_coll or math.isinf(da):
            g4.append(0.0)
        else:
            g4.append(math.exp(-((da - d_form_val) ** 2) * inv_2sig_f2))
    denom4 = float(max(1, len(alive_a))) if use_legacy else float(nA0)
    phi4 = sum(g4) / denom4

    arr = np.array([phi1, phi2, phi3, phi4], dtype=np.float32)
    return np.clip(arr, 0.0, 1.0)


def compute_maca_potential(
    side1_raw,
    side2_raw,
    *,
    size_y=600.0,
    mode="revised",
    d_opt=110.0,
    sigma_d=40.0,
    d_safe=180.0,
    d_coll=10.0,
    d_form=None,
    sigma_f=40.0,
    awacs_safe_dist=400.0,
):
    """Build standardized state dict from MaCA raw observations and return phi in [0, 1]^4."""
    ally_units = [
        {
            "pos_x": u["pos_x"],
            "pos_y": u["pos_y"],
            "alive": bool(u["alive"]),
            "is_fighter": False,
        }
        for u in side1_raw.get("detector_obs_list", [])
    ] + [
        {
            "pos_x": u["pos_x"],
            "pos_y": u["pos_y"],
            "alive": bool(u["alive"]),
            "is_fighter": True,
        }
        for u in side1_raw.get("fighter_obs_list", [])
    ]
    enemy_units = [
        {
            "pos_x": u["pos_x"],
            "pos_y": u["pos_y"],
            "alive": bool(u["alive"]),
            "is_fighter": False,
        }
        for u in side2_raw.get("detector_obs_list", [])
    ] + [
        {
            "pos_x": u["pos_x"],
            "pos_y": u["pos_y"],
            "alive": bool(u["alive"]),
            "is_fighter": True,
        }
        for u in side2_raw.get("fighter_obs_list", [])
    ]
    state_dict = {
        "ally_units": ally_units,
        "enemy_units": enemy_units,
        "ally_strike_list": side1_raw.get("joint_obs_dict", {}).get("strike_list", []),
        "enemy_strike_list": side2_raw.get("joint_obs_dict", {}).get("strike_list", []),
        "size_y": float(size_y),
    }
    return compute_potential_from_state_dict(
        state_dict,
        mode=mode,
        d_opt=d_opt,
        sigma_d=sigma_d,
        d_safe=d_safe,
        d_coll=d_coll,
        d_form=d_form,
        sigma_f=sigma_f,
        awacs_safe_dist=awacs_safe_dist,
    )
