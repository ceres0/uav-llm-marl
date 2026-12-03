#!/usr/bin/env python3
"""
M5 Cross-Play Tournament Evaluator for MaCA (Network-vs-Network & Rule Anchors).

Uses the exact shared M0 SideCodec (Side 1 canonical mirror=False, Side 2 mirrored
mirror=True) and PolicyOpponent so decentralized execution matches training identically.

Features:
  - Round-robin tournament with Red/Blue side swap (2 x N episodes per pair)
  - Multiprocessing parallel evaluation across CPU workers
  - W/D/L matrix, MaCA points (3/1/0), side-bias diagnostics
  - Davidson Bradley-Terry Elo ratings with bootstrap 95% CIs
  - Nash equilibrium average score (Balduzzi 2018) & alpha-Rank stationary distribution
  - Reproducible JSON report + publication-quality heatmap PNG
"""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import math
import os
import sys
import time

import numpy as np

TOOLS_DIR = os.path.dirname(os.path.abspath(__file__))
EPYMARL_ROOT = os.path.dirname(TOOLS_DIR)
SRC_ROOT = os.path.join(EPYMARL_ROOT, "src")
if SRC_ROOT not in sys.path:
    sys.path.insert(0, SRC_ROOT)

from envs.maca_codec import SideCodec  # noqa: E402
from envs.maca_policy_opponent import (  # noqa: E402
    PolicyOpponent,
    parse_opponent_spec,
    resolve_agent_checkpoint_file,
)
from envs.maca_rule_opponents import create_rule_opponent  # noqa: E402
from envs.maca_wrapper import MAP_ALIASES, _find_maca_root  # noqa: E402


def _make_side_controller(
    spec,
    *,
    side,
    codec,
    size_x,
    size_y,
    n_det,
    n_fgt,
    n_enemy_total,
    epsilon,
    seed,
    RuleOpponentCls,
    RuleObsConstructCls,
):
    parsed = parse_opponent_spec(spec)
    if parsed["kind"] == "rule":
        obs_builder = RuleObsConstructCls(size_x, size_y, n_det, n_fgt)
        agent = create_rule_opponent(RuleOpponentCls, rule_set=parsed["rule_set"], seed=seed)
        agent.set_map_info(
            size_x, size_y, n_det, n_fgt, enemy_total_num=n_enemy_total
        )
        return ("rule", obs_builder, agent)

    eps = parsed["epsilon"] if parsed["epsilon"] is not None else float(epsilon)
    pol = PolicyOpponent(
        parsed["path"],
        obs_size=codec.get_obs_size(),
        n_agents=codec.n_agents,
        n_actions=codec.get_total_actions(),
        step=parsed["step"],
        epsilon=eps,
        seed=seed,
    )
    return ("policy", codec, pol)


def _act_for_side(controller, side_raw, step_cnt):
    kind = controller[0]
    if kind == "rule":
        _, obs_builder, agent = controller
        obs_dict = obs_builder.obs_construct(side_raw)
        return agent.get_action(obs_dict, step_cnt)
    _, codec, pol = controller
    obs = codec.build_all_obs(side_raw)
    avail = codec.get_avail_actions(side_raw)
    actions = pol.select_actions(obs, avail)
    return codec.decode_actions(side_raw, actions)


def run_match_episodes(
    red_spec,
    blue_spec,
    *,
    map_name="3v3",
    n_episodes=50,
    seed=0,
    epsilon=0.0,
    time_limit=None,
    random_pos=False,
    maca_path=None,
):
    """
    Run `n_episodes` matches with `red_spec` controlling Side 1 (canonical)
    and `blue_spec` controlling Side 2 (x-mirrored).
    """
    maca_root = _find_maca_root(maca_path)
    env_dir = os.path.join(maca_root, "environment")
    for p in (maca_root, env_dir):
        if p not in sys.path:
            sys.path.insert(0, p)

    from interface import Environment as MaCAEnvironment
    import world.config as maca_config
    import world.position_calc as position_calc
    from world.load_map import Map as MaCAMap
    from agent.airc_homo_rule.agent import Agent as RuleOpponent
    from obs_construct.airc_homo_rule.construct import (
        ObsConstruct as RuleObsConstruct,
    )

    resolved = MAP_ALIASES.get(str(map_name), str(map_name))
    if resolved.endswith(".map") and os.path.exists(resolved):
        map_path = os.path.abspath(resolved)
    else:
        fname = resolved if resolved.endswith(".map") else f"{resolved}.map"
        map_path = os.path.join(maca_root, "maps", fname)

    map_meta = MaCAMap(map_path)
    sx, sy = map_meta.get_map_size()
    if time_limit is None or int(time_limit) <= 0:
        if max(sx, sy) <= 600:
            ep_limit = 200
        elif max(sx, sy) <= 800:
            ep_limit = 250
        else:
            ep_limit = 400
    else:
        ep_limit = int(time_limit)

    env = MaCAEnvironment(
        map_path,
        "raw",
        "raw",
        max_step=ep_limit,
        render=False,
        random_pos=bool(random_pos),
        log=False,
        random_seed=int(seed),
    )

    size_x, size_y = env.get_map_size()
    n_s1_d, n_s1_f, n_s2_d, n_s2_f = env.get_unit_num()
    s1_dp, s1_fp, s2_dp, s2_fp = env.get_unit_property_list()
    n_s1 = n_s1_d + n_s1_f
    n_s2 = n_s2_d + n_s2_f

    codec_kwargs = dict(
        size_x=size_x,
        size_y=size_y,
        n_move_dirs=8,
        l_missile_range=float(maca_config.get_l_missile_dis()),
        s_missile_range=float(maca_config.get_s_missile_dis()),
        max_l_missile=float(max(1, maca_config.get_l_missile_num())),
        max_s_missile=float(max(1, maca_config.get_s_missile_num())),
        mask_invalid_attacks=True,
        obs_share_radar=True,
        position_calc=position_calc,
    )
    red_codec = SideCodec(
        side=1,
        mirror=False,
        ally_det_props=s1_dp,
        ally_fgt_props=s1_fp,
        n_enemies=n_s2,
        **codec_kwargs,
    )
    blue_codec = SideCodec(
        side=2,
        mirror=True,
        ally_det_props=s2_dp,
        ally_fgt_props=s2_fp,
        n_enemies=n_s1,
        **codec_kwargs,
    )

    red_ctrl = _make_side_controller(
        red_spec,
        side=1,
        codec=red_codec,
        size_x=size_x,
        size_y=size_y,
        n_det=n_s1_d,
        n_fgt=n_s1_f,
        n_enemy_total=n_s2,
        epsilon=epsilon,
        seed=int(seed) + 101,
        RuleOpponentCls=RuleOpponent,
        RuleObsConstructCls=RuleObsConstruct,
    )
    blue_ctrl = _make_side_controller(
        blue_spec,
        side=2,
        codec=blue_codec,
        size_x=size_x,
        size_y=size_y,
        n_det=n_s2_d,
        n_fgt=n_s2_f,
        n_enemy_total=n_s1,
        epsilon=epsilon,
        seed=int(seed) + 10007,
        RuleOpponentCls=RuleOpponent,
        RuleObsConstructCls=RuleObsConstruct,
    )

    wins = 0
    draws = 0
    losses = 0
    total_steps = 0
    red_dead_total = 0
    blue_dead_total = 0

    try:
        for ep in range(int(n_episodes)):
            ep_seed = int(seed) + ep * 9973
            env.env.seed(ep_seed)
            env.reset()
            if red_ctrl[0] == "rule":
                red_ctrl[2].rng.seed(ep_seed + 17)
                red_ctrl[2].reset()
            else:
                red_ctrl[2].seed(ep_seed + 17)
                red_ctrl[2].reset()
            if blue_ctrl[0] == "rule":
                blue_ctrl[2].rng.seed(ep_seed + 53)
                blue_ctrl[2].reset()
            else:
                blue_ctrl[2].seed(ep_seed + 53)
                blue_ctrl[2].reset()

            step_cnt = 0
            while not env.get_done():
                step_cnt += 1
                s1_raw, s2_raw = env.get_obs_raw()
                s1_det, s1_fgt = _act_for_side(red_ctrl, s1_raw, step_cnt)
                s2_det, s2_fgt = _act_for_side(blue_ctrl, s2_raw, step_cnt)
                env.step(s1_det, s1_fgt, s2_det, s2_fgt)

            _, _, o_game_rew, _, _, e_game_rew = env.get_reward()
            s1_raw, s2_raw = env.get_obs_raw()
            red_alive = sum(
                1
                for u in s1_raw["detector_obs_list"] + s1_raw["fighter_obs_list"]
                if u["alive"]
            )
            blue_alive = sum(
                1
                for u in s2_raw["detector_obs_list"] + s2_raw["fighter_obs_list"]
                if u["alive"]
            )
            red_dead_total += n_s1 - red_alive
            blue_dead_total += n_s2 - blue_alive
            total_steps += step_cnt

            if o_game_rew > e_game_rew:
                wins += 1
            elif o_game_rew < e_game_rew:
                losses += 1
            else:
                draws += 1
    finally:
        env.close()

    n = max(1, int(n_episodes))
    return {
        "red_spec": red_spec,
        "blue_spec": blue_spec,
        "games": int(n_episodes),
        "red_wins": wins,
        "draws": draws,
        "red_losses": losses,
        "red_win_rate": wins / n,
        "draw_rate": draws / n,
        "red_loss_rate": losses / n,
        "red_score": (wins + 0.5 * draws) / n,
        "mean_ep_len": total_steps / n,
        "mean_red_dead": red_dead_total / n,
        "mean_blue_dead": blue_dead_total / n,
    }


def _match_task_worker(task):
    res = run_match_episodes(
        task["red_spec"],
        task["blue_spec"],
        map_name=task["map_name"],
        n_episodes=task["episodes"],
        seed=task["seed"],
        epsilon=task["epsilon"],
        time_limit=task["time_limit"],
        random_pos=task["random_pos"],
        maca_path=task["maca_path"],
    )
    res["red_idx"] = task["red_idx"]
    res["blue_idx"] = task["blue_idx"]
    return res


def fit_davidson_elo(wins_mat, draws_mat, losses_mat, reg=0.1, max_iter=500):
    """
    Maximum-a-posteriori Davidson (1970) Bradley-Terry model with draws:
      P(i beats j) = exp(r_i) / (exp(r_i) + exp(r_j) + nu * exp(0.5*(r_i + r_j)))
      P(draw)      = nu * exp(0.5*(r_i + r_j)) / denom
    L2 Gaussian prior (reg=0.1) guarantees finite convergence even when a competitor
    has 0% win rate (e.g., rule:explore). Uses L-BFGS-B if scipy is installed.
    Returns (elo_array_centered_at_1500, nu_draw_param).
    """
    n = wins_mat.shape[0]
    pairs = []
    for i in range(n):
        for j in range(i + 1, n):
            w_ij = float(wins_mat[i, j])
            d_ij = float(draws_mat[i, j])
            l_ij = float(losses_mat[i, j])
            tot = w_ij + d_ij + l_ij
            if tot > 0:
                pairs.append((i, j, w_ij, d_ij, l_ij, tot))

    if not pairs:
        return np.full(n, 1500.0), 1.0

    def _neg_ll_and_grad(params):
        rv = params[:n]
        lnu = float(np.clip(params[n], -6.0, 6.0))
        nu = math.exp(lnu)
        nll = 0.5 * reg * float(np.sum(rv * rv)) + 0.5 * reg * (lnu * lnu)
        g = np.zeros(n + 1, dtype=np.float64)
        g[:n] = reg * rv
        g[n] = reg * lnu

        for i, j, w_ij, d_ij, l_ij, tot in pairs:
            m = max(rv[i], rv[j])
            ei = math.exp(rv[i] - m)
            ej = math.exp(rv[j] - m)
            ed = nu * math.exp(0.5 * (rv[i] + rv[j]) - m)
            denom = ei + ej + ed
            pi = ei / denom
            pj = ej / denom
            pd = ed / denom
            nll -= (
                w_ij * math.log(max(1e-15, pi))
                + d_ij * math.log(max(1e-15, pd))
                + l_ij * math.log(max(1e-15, pj))
            )
            g[i] += tot * (pi + 0.5 * pd) - (w_ij + 0.5 * d_ij)
            g[j] += tot * (pj + 0.5 * pd) - (l_ij + 0.5 * d_ij)
            g[n] += tot * pd - d_ij
        return nll, g

    x0 = np.zeros(n + 1, dtype=np.float64)
    try:
        from scipy.optimize import minimize

        res = minimize(
            _neg_ll_and_grad,
            x0,
            jac=True,
            method="L-BFGS-B",
            options={"maxiter": max_iter, "ftol": 1e-12, "gtol": 1e-8},
        )
        params = res.x
    except Exception:
        params = x0.copy()
        step = 0.05
        for _ in range(max_iter):
            val, grad = _neg_ll_and_grad(params)
            grad[:n] -= grad[:n].mean()
            gnorm = float(np.linalg.norm(grad))
            if gnorm < 1e-7:
                break
            cur_step = step
            accepted = False
            for _ in range(30):
                cand = params - cur_step * grad
                cand[:n] -= cand[:n].mean()
                cval, _ = _neg_ll_and_grad(cand)
                if cval <= val - 1e-4 * cur_step * (gnorm ** 2):
                    params = cand
                    step = min(0.5, cur_step * 1.2)
                    accepted = True
                    break
                cur_step *= 0.5
            if not accepted:
                break

    r_final = params[:n] - params[:n].mean()
    elo = 1500.0 + (400.0 / math.log(10.0)) * r_final
    return elo, math.exp(float(np.clip(params[n], -6.0, 6.0)))


def bootstrap_davidson_elo(wins_mat, draws_mat, losses_mat, n_boot=300, seed=0):
    """Bootstrap 95% CI for Davidson Elo by resampling multinomial (W, D, L) per pair."""
    base_elo, base_nu = fit_davidson_elo(wins_mat, draws_mat, losses_mat)
    rng = np.random.default_rng(int(seed))
    n = wins_mat.shape[0]
    samples = np.zeros((n_boot, n), dtype=np.float64)
    for b in range(n_boot):
        wb = np.zeros_like(wins_mat, dtype=np.float64)
        db = np.zeros_like(draws_mat, dtype=np.float64)
        lb = np.zeros_like(losses_mat, dtype=np.float64)
        for i in range(n):
            for j in range(i + 1, n):
                w = int(round(wins_mat[i, j]))
                d = int(round(draws_mat[i, j]))
                l = int(round(losses_mat[i, j]))
                tot = w + d + l
                if tot <= 0:
                    continue
                probs = np.array([w / tot, d / tot, l / tot], dtype=np.float64)
                probs = probs / probs.sum()
                draw_cnts = rng.multinomial(tot, probs)
                wb[i, j] = lb[j, i] = draw_cnts[0]
                db[i, j] = db[j, i] = draw_cnts[1]
                lb[i, j] = wb[j, i] = draw_cnts[2]
        elo_b, _ = fit_davidson_elo(wb, db, lb)
        samples[b] = elo_b
    ci_lo = np.percentile(samples, 2.5, axis=0)
    ci_hi = np.percentile(samples, 97.5, axis=0)
    return base_elo, ci_lo, ci_hi, base_nu


def solve_symmetric_nash(score_mat):
    """
    Solve the symmetric 2-player zero-sum game with payoff matrix
    A = score_mat - 0.5 (antisymmetric: A^T = -A, value = 0).

    Returns (nash_dist, nash_avg_score) where nash_avg_score[i] = (score_mat @ p)[i]
    is agent i's expected score against the Nash equilibrium mixture (Balduzzi 2018).
    """
    n = score_mat.shape[0]
    A = 0.5 * ((score_mat - 0.5) - (score_mat - 0.5).T)

    # Try exact LP via scipy if available, else multiplicative weights (Hedge)
    try:
        from scipy.optimize import linprog

        # Maximize v s.t. A^T p >= v (equivalently -A p <= -v), sum p = 1, p >= 0
        # For antisymmetric A, optimal v = 0, so solve max 0 s.t. A p <= 0, sum p = 1, p >= 0
        # To pick a well-centered Nash (max min-entropy proxy / interior point), use HiGHS
        c = np.zeros(n + 1, dtype=np.float64)
        c[-1] = -1.0  # maximize v
        A_ub = np.hstack([-A.T, np.ones((n, 1))])  # -A^T p + v <= 0 => (A^T p)_j >= v
        b_ub = np.zeros(n, dtype=np.float64)
        A_eq = np.zeros((1, n + 1), dtype=np.float64)
        A_eq[0, :n] = 1.0
        b_eq = np.array([1.0], dtype=np.float64)
        bounds = [(0.0, 1.0)] * n + [(None, None)]
        res = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=bounds, method="highs")
        if res.success:
            p = np.maximum(0.0, res.x[:n])
            if p.sum() > 0:
                p = p / p.sum()
                return p, score_mat @ p
    except Exception:
        pass

    # Pure-NumPy Hedge / Multiplicative Weights (guaranteed convergence to Nash mixture)
    p = np.full(n, 1.0 / n, dtype=np.float64)
    avg_p = np.zeros(n, dtype=np.float64)
    T = 5000
    eta = math.sqrt(2.0 * math.log(max(2, n)) / T)
    for _ in range(T):
        payoff = A @ p
        p = p * np.exp(eta * payoff)
        p /= p.sum()
        avg_p += p
    avg_p /= T
    return avg_p, score_mat @ avg_p


def compute_alpha_rank(score_mat, alpha=10.0, m_pop=50):
    """
    Single-population symmetric alpha-Rank (Omidshafiei et al. 2019).
    Returns stationary distribution pi over strategies.
    """
    n = score_mat.shape[0]
    if n == 1:
        return np.array([1.0])
    M = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            # Payoff difference for mutant j invading resident i
            f_ji = float(score_mat[j, i])
            f_ij = float(score_mat[i, j])
            # Fixation probability under Fermi selection
            diff = alpha * (f_ij - f_ji)
            if abs(diff) < 1e-8:
                rho = 1.0 / m_pop
            else:
                # rho = (1 - exp(diff)) / (1 - exp(m_pop * diff))
                if diff > 0:
                    exp_neg = math.exp(-diff)
                    num = 1.0 - exp_neg
                    den = 1.0 - math.exp(-m_pop * diff)
                    rho = (num / max(1e-15, den)) * math.exp(-(m_pop - 1) * diff)
                else:
                    rho = (1.0 - math.exp(diff)) / max(1e-15, 1.0 - math.exp(m_pop * diff))
            M[i, j] = (1.0 / (n - 1)) * rho
        M[i, i] = max(0.0, 1.0 - M[i].sum())

    # Stationary distribution via power iteration
    pi = np.full(n, 1.0 / n, dtype=np.float64)
    for _ in range(5000):
        pi_next = pi @ M
        if np.linalg.norm(pi_next - pi, 1) < 1e-12:
            pi = pi_next
            break
        pi = pi_next
    pi = np.maximum(0.0, pi)
    return pi / max(1e-15, pi.sum())


def _checkpoint_step(agent_file):
    directory = os.path.dirname(agent_file)
    name = os.path.basename(directory)
    if name.isdigit():
        return int(name)
    if name == "best":
        try:
            with open(os.path.join(directory, "best_meta.json"), encoding="utf-8") as fh:
                return int(json.load(fh)["t_env"])
        except FileNotFoundError:
            return None
    return None


def auto_discover_competitors(map_name, models_dir, include_rules=True, prefer_best=False):
    """Discover checkpoints for `map_name` under `models_dir` plus rule anchors."""
    competitors = []
    if os.path.isdir(models_dir):
        for name in sorted(os.listdir(models_dir)):
            full = os.path.join(models_dir, name)
            if not os.path.isdir(full):
                continue
            if f"_{map_name}_" not in name:
                continue
            steps = [
                int(d)
                for d in os.listdir(full)
                if d.isdigit() and os.path.isfile(os.path.join(full, d, "agent.th"))
            ]
            best_file = os.path.join(full, "best", "agent.th")
            if prefer_best and os.path.isfile(best_file):
                step = "best"
                checkpoint_step = _checkpoint_step(best_file)
            elif steps:
                step = checkpoint_step = max(steps)
            else:
                continue
            short_label = name.split("_seed")[0]
            competitors.append(
                {
                    "name": name,
                    "group": short_label,
                    "kind": "policy",
                    "spec": f"policy:{full}@{step}",
                    "checkpoint_step": checkpoint_step,
                }
            )
    if include_rules:
        for rule in ("attack", "focus_fire", "kiting", "random_attack"):
            competitors.append(
                {
                    "name": f"rule:{rule}",
                    "group": f"rule:{rule}",
                    "kind": "rule",
                    "spec": f"rule:{rule}",
                }
            )
    return competitors


def plot_crossplay_heatmap(report, out_png):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = [c["name"] for c in report["competitors"]]
    score = np.array(report["matrices"]["score_rate"], dtype=np.float64)
    elo = np.array(report["ratings"]["elo"], dtype=np.float64)
    elo_lo = np.array(report["ratings"]["elo_ci_low"], dtype=np.float64)
    elo_hi = np.array(report["ratings"]["elo_ci_high"], dtype=np.float64)
    nash_avg = np.array(report["ratings"]["nash_avg_score"], dtype=np.float64)

    # Sort by Elo descending
    order = np.argsort(-elo)
    names_s = [names[i] for i in order]
    score_s = score[np.ix_(order, order)]
    elo_s = elo[order]
    elo_lo_s = elo_lo[order]
    elo_hi_s = elo_hi[order]
    nash_s = nash_avg[order]

    n = len(names_s)
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(max(11, n * 1.15 + 4), max(5.5, n * 0.72 + 1.5)),
        gridspec_kw={"width_ratios": [1.55, 1.0]},
    )

    im = ax1.imshow(score_s, cmap="RdYlGn", vmin=0.0, vmax=1.0, aspect="auto")
    ax1.set_xticks(range(n))
    ax1.set_yticks(range(n))
    ax1.set_xticklabels(names_s, rotation=35, ha="right", fontsize=9)
    ax1.set_yticklabels(names_s, fontsize=9)
    ax1.set_title(
        f"MaCA {report['map_name']} Cross-Play Score Matrix (W + 0.5D, {2 * report['episodes_per_side']} ep/pair)",
        fontsize=11,
        fontweight="bold",
    )
    ax1.set_xlabel("Opponent (Column)")
    ax1.set_ylabel("Policy (Row)")

    for i in range(n):
        for j in range(n):
            val = score_s[i, j]
            txt_color = "white" if (val < 0.25 or val > 0.78) else "black"
            ax1.text(
                j, i, f"{val * 100:.1f}%", ha="center", va="center",
                color=txt_color, fontsize=8, fontweight="bold" if i != j else "normal",
            )
    fig.colorbar(im, ax=ax1, fraction=0.046, pad=0.04, label="Expected Score")

    y_pos = np.arange(n)
    xerr = np.vstack([elo_s - elo_lo_s, elo_hi_s - elo_s])
    colors = ["#2b6cb0" if not nm.startswith("rule:") else "#718096" for nm in names_s]
    ax2.barh(y_pos, elo_s - 1500.0, left=1500.0, color=colors, alpha=0.85, height=0.6)
    ax2.errorbar(
        elo_s, y_pos, xerr=np.maximum(0.0, xerr), fmt="none", ecolor="black", capsize=3, lw=1.2
    )
    ax2.axvline(1500.0, color="gray", linestyle="--", lw=1.0)
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(
        [f"{nm}\n(Nash:{ns * 100:.1f}%)" for nm, ns in zip(names_s, nash_s)],
        fontsize=8.5,
    )
    ax2.invert_yaxis()
    ax2.set_xlabel("Davidson Elo (95% Bootstrap CI)")
    ax2.set_title("Global Rating & Nash Avg Score", fontsize=11, fontweight="bold")
    ax2.grid(axis="x", alpha=0.3)

    plt.tight_layout()
    os.makedirs(os.path.dirname(os.path.abspath(out_png)), exist_ok=True)
    plt.savefig(out_png, dpi=160, bbox_inches="tight")
    plt.close(fig)


def _normalize_competitors(competitors, epsilon=0.0):
    normalized = []
    for entry in competitors:
        entry = dict(entry)
        parsed = parse_opponent_spec(entry["spec"])
        entry.setdefault("kind", parsed["kind"])
        entry.update(resolved_checkpoint=None, checkpoint_step=None, effective_epsilon=0.0)
        if parsed["kind"] == "policy":
            agent_file = resolve_agent_checkpoint_file(parsed["path"], parsed["step"])
            entry["resolved_checkpoint"] = os.path.realpath(agent_file)
            entry["checkpoint_step"] = _checkpoint_step(agent_file)
            effective_epsilon = parsed["epsilon"] if parsed["epsilon"] is not None else float(epsilon)
            if not 0.0 <= effective_epsilon <= 1.0:
                raise ValueError(f"Invalid epsilon for {entry['name']}: {effective_epsilon}")
            entry["effective_epsilon"] = effective_epsilon
        normalized.append(entry)
    return normalized


def _summarize_groups(competitors, leaderboard, score_rate, games_mat, elo, nash_avg):
    groups = {}
    for index, entry in enumerate(competitors):
        groups.setdefault(entry.get("group", entry["name"]), []).append(index)

    by_group = {}
    for group, indices in groups.items():
        row = {
            "n_members": len(indices),
            "members": [competitors[i]["name"] for i in indices],
            "elo_mean": round(float(np.mean(elo[indices])), 2),
            "elo_std": round(float(np.std(elo[indices])), 2),
            "nash_avg_score_mean": round(float(np.mean(nash_avg[indices])), 4),
        }
        for stat in ("mean_score", "mean_winrate"):
            for kind in ("policies", "rules"):
                key = f"{stat}_vs_{kind}"
                values = [leaderboard[i][key] for i in indices if leaderboard[i][key] is not None]
                row[key] = round(float(np.mean(values)), 4) if values else None
        by_group[group] = row

    matrix = []
    for group, indices in groups.items():
        row = []
        for other_group, other_indices in groups.items():
            pair_indices = np.ix_(indices, other_indices)
            played = games_mat[pair_indices] > 0
            scores = score_rate[pair_indices][played]
            row.append(round(float(scores.mean()), 4) if group != other_group and scores.size else None)
        matrix.append(row)
    return by_group, {"groups": list(groups), "score_rate": matrix}


def run_tournament(
    competitors,
    *,
    map_name="3v3",
    episodes_per_side=50,
    seed=42,
    epsilon=0.0,
    workers=4,
    include_selfplay=True,
    time_limit=None,
    random_pos=False,
    maca_path=None,
    n_boot=300,
):
    competitors = _normalize_competitors(competitors, epsilon)
    n = len(competitors)
    tasks = []
    task_id = 0
    for i in range(n):
        for j in range(n):
            if i == j and not include_selfplay:
                continue
            tasks.append(
                {
                    "red_idx": i,
                    "blue_idx": j,
                    "red_spec": competitors[i]["spec"],
                    "blue_spec": competitors[j]["spec"],
                    "map_name": map_name,
                    "episodes": int(episodes_per_side),
                    "seed": int(seed) + task_id * 100003,
                    "epsilon": float(epsilon),
                    "time_limit": time_limit,
                    "random_pos": bool(random_pos),
                    "maca_path": maca_path,
                }
            )
            task_id += 1

    t0 = time.time()
    directed_results = {}
    max_workers = max(1, min(int(workers), len(tasks)))
    if max_workers == 1:
        for task in tasks:
            res = _match_task_worker(task)
            directed_results[(res["red_idx"], res["blue_idx"])] = res
    else:
        with ProcessPoolExecutor(max_workers=max_workers) as pool:
            futs = [pool.submit(_match_task_worker, t) for t in tasks]
            for fut in as_completed(futs):
                res = fut.result()
                directed_results[(res["red_idx"], res["blue_idx"])] = res
    elapsed = time.time() - t0

    # Aggregate red+blue swapped matrices
    wins_mat = np.zeros((n, n), dtype=np.float64)
    draws_mat = np.zeros((n, n), dtype=np.float64)
    losses_mat = np.zeros((n, n), dtype=np.float64)
    games_mat = np.zeros((n, n), dtype=np.float64)

    total_red_wins = 0
    total_blue_wins = 0
    total_draws = 0
    total_games = 0

    for (r_idx, b_idx), res in directed_results.items():
        total_red_wins += res["red_wins"]
        total_blue_wins += res["red_losses"]
        total_draws += res["draws"]
        total_games += res["games"]
        if r_idx == b_idx:
            # Self-play: split wins symmetrically for table consistency
            wins_mat[r_idx, b_idx] = 0.5 * (res["red_wins"] + res["red_losses"])
            losses_mat[r_idx, b_idx] = 0.5 * (res["red_wins"] + res["red_losses"])
            draws_mat[r_idx, b_idx] = res["draws"]
            games_mat[r_idx, b_idx] = res["games"]
        else:
            wins_mat[r_idx, b_idx] += res["red_wins"]
            draws_mat[r_idx, b_idx] += res["draws"]
            losses_mat[r_idx, b_idx] += res["red_losses"]
            games_mat[r_idx, b_idx] += res["games"]

            wins_mat[b_idx, r_idx] += res["red_losses"]
            draws_mat[b_idx, r_idx] += res["draws"]
            losses_mat[b_idx, r_idx] += res["red_wins"]
            games_mat[b_idx, r_idx] += res["games"]

    denom = np.maximum(1.0, games_mat)
    win_rate = wins_mat / denom
    draw_rate = draws_mat / denom
    loss_rate = losses_mat / denom
    score_rate = (wins_mat + 0.5 * draws_mat) / denom
    maca_points = (3.0 * wins_mat + 1.0 * draws_mat) / denom
    for i in range(n):
        if not include_selfplay:
            score_rate[i, i] = 0.5
            win_rate[i, i] = 0.5
            draw_rate[i, i] = 0.0
            loss_rate[i, i] = 0.5

    elo, elo_lo, elo_hi, nu = bootstrap_davidson_elo(
        wins_mat, draws_mat, losses_mat, n_boot=n_boot, seed=seed
    )
    nash_p, nash_avg = solve_symmetric_nash(score_rate)
    alpha_pi = compute_alpha_rank(score_rate, alpha=10.0)

    # Separate mean scores vs neural policies and vs rule anchors
    rule_idxs = [i for i, c in enumerate(competitors) if c.get("kind") == "rule"]
    pol_idxs = [i for i, c in enumerate(competitors) if c.get("kind") != "rule"]

    leaderboard = []
    for i, c in enumerate(competitors):
        other_pols = [j for j in pol_idxs if j != i]
        vs_pol = float(np.mean([score_rate[i, j] for j in other_pols])) if other_pols else float("nan")
        vs_pol_wr = float(np.mean([win_rate[i, j] for j in other_pols])) if other_pols else float("nan")
        other_rules = [j for j in rule_idxs if j != i]
        vs_rule = float(np.mean([score_rate[i, j] for j in other_rules])) if other_rules else float("nan")
        vs_rule_wr = float(np.mean([win_rate[i, j] for j in other_rules])) if other_rules else float("nan")
        vs_all = float(np.mean([score_rate[i, j] for j in range(n) if j != i])) if n > 1 else 0.5
        leaderboard.append(
            {
                "name": c["name"],
                "kind": c.get("kind", "policy"),
                "elo": round(float(elo[i]), 2),
                "elo_ci_low": round(float(elo_lo[i]), 2),
                "elo_ci_high": round(float(elo_hi[i]), 2),
                "nash_weight": round(float(nash_p[i]), 4),
                "nash_avg_score": round(float(nash_avg[i]), 4),
                "alpha_rank_mass": round(float(alpha_pi[i]), 4),
                "mean_score_all": round(vs_all, 4),
                "mean_score_vs_policies": None if math.isnan(vs_pol) else round(vs_pol, 4),
                "mean_winrate_vs_policies": None if math.isnan(vs_pol_wr) else round(vs_pol_wr, 4),
                "mean_score_vs_rules": None if math.isnan(vs_rule) else round(vs_rule, 4),
                "mean_winrate_vs_rules": None if math.isnan(vs_rule_wr) else round(vs_rule_wr, 4),
            }
        )
    by_group, group_score_matrix = _summarize_groups(
        competitors, leaderboard, score_rate, games_mat, elo, nash_avg
    )
    leaderboard.sort(key=lambda row: row["elo"], reverse=True)

    return {
        "map_name": map_name,
        "episodes_per_side": int(episodes_per_side),
        "epsilon": float(epsilon),
        "seed": int(seed),
        "elapsed_seconds": round(elapsed, 2),
        "competitors": competitors,
        "side_bias": {
            "total_games": int(total_games),
            "red_win_rate": round(total_red_wins / max(1, total_games), 4),
            "blue_win_rate": round(total_blue_wins / max(1, total_games), 4),
            "draw_rate": round(total_draws / max(1, total_games), 4),
        },
        "ratings": {
            "elo": [round(float(x), 2) for x in elo],
            "elo_ci_low": [round(float(x), 2) for x in elo_lo],
            "elo_ci_high": [round(float(x), 2) for x in elo_hi],
            "davidson_nu": round(float(nu), 4),
            "nash_equilibrium": [round(float(x), 4) for x in nash_p],
            "nash_avg_score": [round(float(x), 4) for x in nash_avg],
            "alpha_rank": [round(float(x), 4) for x in alpha_pi],
        },
        "leaderboard": leaderboard,
        "by_group": by_group,
        "group_score_matrix": group_score_matrix,
        "matrices": {
            "games": games_mat.tolist(),
            "wins": wins_mat.tolist(),
            "draws": draws_mat.tolist(),
            "losses": losses_mat.tolist(),
            "win_rate": np.round(win_rate, 4).tolist(),
            "draw_rate": np.round(draw_rate, 4).tolist(),
            "loss_rate": np.round(loss_rate, 4).tolist(),
            "score_rate": np.round(score_rate, 4).tolist(),
            "maca_points": np.round(maca_points, 4).tolist(),
        },
        "directed_matches": [
            directed_results[k] for k in sorted(directed_results.keys())
        ],
    }


def main():
    parser = argparse.ArgumentParser(description="MaCA M5 Cross-Play Tournament Evaluator")
    parser.add_argument("--map", dest="map_name", default="3v3")
    parser.add_argument("--manifest", default="", help="JSON file listing competitors")
    parser.add_argument(
        "--models-dir",
        default=os.path.join(EPYMARL_ROOT, "results", "models"),
        help="Models dir for auto-discovery when --manifest is omitted",
    )
    parser.add_argument("--no-rules", action="store_true", help="Exclude rule anchors in auto-discovery")
    parser.add_argument("--prefer-best", action="store_true", help="Prefer best/ checkpoints in auto-discovery")
    parser.add_argument("--episodes-per-side", type=int, default=50)
    parser.add_argument("--epsilon", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--no-selfplay", action="store_true")
    parser.add_argument("--random-pos", action="store_true")
    parser.add_argument("--out-json", default="")
    parser.add_argument("--out-png", default="")
    args = parser.parse_args()

    if args.manifest:
        with open(args.manifest, "r", encoding="utf-8") as fh:
            competitors = json.load(fh)
    else:
        competitors = auto_discover_competitors(
            args.map_name, args.models_dir, include_rules=not args.no_rules,
            prefer_best=args.prefer_best,
        )

    if len(competitors) < 2:
        raise SystemExit(f"Need at least 2 competitors, found {len(competitors)}")

    print(
        f"[crossplay] map={args.map_name} competitors={len(competitors)} "
        f"ep_per_side={args.episodes_per_side} eps={args.epsilon} workers={args.workers}",
        flush=True,
    )
    report = run_tournament(
        competitors,
        map_name=args.map_name,
        episodes_per_side=args.episodes_per_side,
        seed=args.seed,
        epsilon=args.epsilon,
        workers=args.workers,
        include_selfplay=not args.no_selfplay,
        random_pos=args.random_pos,
    )

    out_dir = os.path.join(EPYMARL_ROOT, "results", "crossplay")
    os.makedirs(out_dir, exist_ok=True)
    out_json = args.out_json or os.path.join(
        out_dir, f"crossplay_{args.map_name}_eps{args.epsilon:.2f}.json"
    )
    out_png = args.out_png or os.path.join(
        out_dir, f"crossplay_{args.map_name}_eps{args.epsilon:.2f}.png"
    )
    with open(out_json, "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2, ensure_ascii=False)
    plot_crossplay_heatmap(report, out_png)

    print(
        f"\nFinished in {report['elapsed_seconds']}s | Side bias: "
        f"Red WR={report['side_bias']['red_win_rate']*100:.1f}%, "
        f"Blue WR={report['side_bias']['blue_win_rate']*100:.1f}%, "
        f"Draw={report['side_bias']['draw_rate']*100:.1f}%"
    )
    print(
        f"{'Rank':<5} {'Competitor':<28} {'Elo (95% CI)':<22} {'NashAvg':<9} "
        f"{'vsPol(Sc/WR)':<14} {'vsRule(Sc/WR)':<14}"
    )
    for rank, row in enumerate(report["leaderboard"], 1):
        elo_str = f"{row['elo']:.1f} [{row['elo_ci_low']:.0f},{row['elo_ci_high']:.0f}]"
        vp = (
            f"{row['mean_score_vs_policies']*100:.1f}/{row['mean_winrate_vs_policies']*100:.1f}%"
            if row["mean_score_vs_policies"] is not None
            else "-"
        )
        vr = (
            f"{row['mean_score_vs_rules']*100:.1f}/{row['mean_winrate_vs_rules']*100:.1f}%"
            if row["mean_score_vs_rules"] is not None
            else "-"
        )
        print(
            f"{rank:<5} {row['name']:<28} {elo_str:<22} "
            f"{row['nash_avg_score']*100:5.1f}%   {vp:<14} {vr:<14}"
        )
    print(f"\nSaved JSON: {out_json}\nSaved PNG:  {out_png}")


if __name__ == "__main__":
    main()
