import copy
import glob
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch as th

EPYMARL_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC_ROOT = os.path.join(EPYMARL_ROOT, "src")
TOOLS_ROOT = os.path.join(EPYMARL_ROOT, "tools")
for _p in (SRC_ROOT, TOOLS_ROOT):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from components.episode_buffer import EpisodeBatch
from components.transforms import OneHot
from controllers.basic_controller import BasicMAC
from controllers.n_controller import NMAC
from envs.maca_codec import SideCodec
from envs.maca_opponent_pool import OpponentPool
from envs.maca_policy_opponent import PolicyOpponent
from envs.maca_potential import (
    compute_maca_potential,
    compute_potential_from_state_dict,
)
from envs.maca_wrapper import MaCAWrapper
from learners.nq_learner import NQLearner
from learners.pbrs_utils import LearnerPBRSHelper, parse_center_phi
from learners.q_learner import QLearner
from llm_marl.opponent_profile import OpponentProfileGenerator
from llm_marl.runtime import CardRuntime
from llm_marl.shaping_weights import (
    ShapingWeightManager,
    project_bounded_simplex,
    rule_map_profile_to_weights,
    validate_and_project_shaping_weights,
)
from modules.mixers.oa_qmix import OAQMixer
import crossplay


def _mirror_raw_obs(raw, size_x):
    """Create the exact horizontally mirrored raw observation for equivariance testing."""
    m = copy.deepcopy(raw)
    for key in ("detector_obs_list", "fighter_obs_list"):
        for u in m[key]:
            u["pos_x"] = size_x - u["pos_x"]
            u["course"] = (180 - u["course"]) % 360
            for item in u.get("r_visible_list", []):
                item["pos_x"] = size_x - item["pos_x"]
    for item in m["joint_obs_dict"].get("passive_detection_enemy_list", []):
        item["pos_x"] = size_x - item["pos_x"]
    return m


class Innovation2AcceptanceTest(unittest.TestCase):
    # =========================================================================
    # M0: Symmetric Codec & PolicyOpponent
    # =========================================================================
    def test_m0_mirror_equivariance_obs_avail_and_actions(self):
        env = MaCAWrapper(map_name="3v3", seed=123)
        try:
            env.reset()
            # Run 35 steps so units disperse, rotate, detect enemies, and fire missiles
            rng = np.random.default_rng(7)
            for _ in range(35):
                avail = env.get_avail_actions()
                acts = [
                    int(rng.choice([i for i, ok in enumerate(av) if ok]))
                    for av in avail
                ]
                _, _, done, _, _ = env.step(acts)
                if done:
                    break

            raw1 = copy.deepcopy(env._side1_raw)
            mirrored_raw = _mirror_raw_obs(raw1, env.size_x)

            codec_red = env.side1_codec
            codec_blue = SideCodec(
                side=2,
                mirror=True,
                size_x=env.size_x,
                size_y=env.size_y,
                ally_det_props=env.ally_det_props,
                ally_fgt_props=env.ally_fgt_props,
                n_enemies=env.n_enemies,
                n_move_dirs=env.n_move_dirs,
                l_missile_range=env.l_missile_range,
                s_missile_range=env.s_missile_range,
                max_l_missile=env.max_l_missile,
                max_s_missile=env.max_s_missile,
                mask_invalid_attacks=env.mask_invalid_attacks,
                obs_share_radar=env.obs_share_radar,
                position_calc=env._position_calc,
            )

            obs1 = codec_red.build_all_obs(raw1)
            obs2 = codec_blue.build_all_obs(mirrored_raw)
            for o1, o2 in zip(obs1, obs2):
                max_err = float(np.max(np.abs(o1 - o2)))
                self.assertLess(max_err, 1e-6, f"Mirror obs mismatch: {max_err}")

            avail1 = codec_red.get_avail_actions(raw1)
            avail2 = codec_blue.get_avail_actions(mirrored_raw)
            self.assertEqual(avail1, avail2)

            # Action decoding equivariance: same canonical action -> mirrored world course & identical hit_target
            sample_acts = [
                next(i for i, ok in enumerate(av) if ok) for av in avail1
            ]
            _, fgt1 = codec_red.decode_actions(raw1, sample_acts)
            _, fgt2 = codec_blue.decode_actions(mirrored_raw, sample_acts)
            for a1, a2 in zip(fgt1, fgt2):
                self.assertEqual(a1["hit_target"], a2["hit_target"])
                self.assertEqual(a1["missile_type"], a2["missile_type"])
                self.assertEqual((180 - a1["course"]) % 360, a2["course"] % 360)
        finally:
            env.close()

    def test_m0_load_all_5_existing_checkpoints(self):
        models_dir = os.path.join(EPYMARL_ROOT, "results", "models")
        ckpts_3v3 = sorted(glob.glob(os.path.join(models_dir, "*_3v3_*")))
        if not ckpts_3v3:
            self.skipTest("No pre-trained 3v3 checkpoints found")
        self.assertGreaterEqual(len(ckpts_3v3), 5)

        for run_dir in ckpts_3v3:
            env = MaCAWrapper(
                map_name="3v3",
                seed=42,
                time_limit=40,
                opponent_spec=f"policy:{run_dir}",
            )
            try:
                obs, _ = env.reset()
                self.assertEqual(len(obs), 3)
                for _ in range(15):
                    avail = env.get_avail_actions()
                    acts = [
                        next(i for i, ok in enumerate(av) if ok) for av in avail
                    ]
                    obs, rew, done, _, info = env.step(acts)
                    ctx = env.get_card_context()
                    self.assertIn("phi", ctx)
                    self.assertEqual(len(ctx["phi"]), 4)
                    if done:
                        break
            finally:
                env.close()

    # =========================================================================
    # M1: Tactical Potential Module
    # =========================================================================
    def test_m1_potential_bounds_heterogeneous_and_no_death_artifact(self):
        for map_name in ("3v3", "5v5", "2_10_vs_2_10"):
            env = MaCAWrapper(map_name=map_name, seed=11, time_limit=30)
            try:
                env.reset()
                phi0 = env.get_potential()
                self.assertEqual(phi0.shape, (4,))
                self.assertTrue(np.all(phi0 >= 0.0) and np.all(phi0 <= 1.0))
                for _ in range(10):
                    avail = env.get_avail_actions()
                    acts = [
                        next(i for i, ok in enumerate(av) if ok) for av in avail
                    ]
                    _, _, done, _, _ = env.step(acts)
                    phi = env.get_potential()
                    self.assertTrue(np.all(np.isfinite(phi)))
                    self.assertTrue(np.all(phi >= 0.0) and np.all(phi <= 1.0))
                    if done:
                        break
            finally:
                env.close()

        # Verify killing a poorly-positioned ally NEVER raises phi2 or phi4 in revised mode
        base_state = {
            "ally_units": [
                {"pos_x": 200.0, "pos_y": 300.0, "alive": True, "is_fighter": True},
                {"pos_x": 200.0, "pos_y": 450.0, "alive": True, "is_fighter": True},
                {"pos_x": 10.0, "pos_y": 10.0, "alive": True, "is_fighter": True},  # far out of position
            ],
            "enemy_units": [
                {"pos_x": 310.0, "pos_y": 300.0, "alive": True, "is_fighter": True},
                {"pos_x": 310.0, "pos_y": 450.0, "alive": True, "is_fighter": True},
                {"pos_x": 310.0, "pos_y": 150.0, "alive": True, "is_fighter": True},
            ],
            "ally_strike_list": [
                {"target_id": 1, "missile_type": 1, "op_count": 5, "information_source_type": 2}
            ],
            "enemy_strike_list": [],
            "size_y": 600.0,
        }
        after_death = copy.deepcopy(base_state)
        after_death["ally_units"][2]["alive"] = False

        phi_before_rev = compute_potential_from_state_dict(base_state, mode="revised")
        phi_after_rev = compute_potential_from_state_dict(after_death, mode="revised")
        self.assertLessEqual(phi_after_rev[1], phi_before_rev[1] + 1e-7)
        self.assertLessEqual(phi_after_rev[3], phi_before_rev[3] + 1e-7)
        # Soft HP should give positive phi1 even while all enemies are alive
        self.assertGreater(phi_before_rev[0], 0.0)

        # Whereas legacy |A_t|-normalized mode exhibits the known death artifact
        phi_before_leg = compute_potential_from_state_dict(base_state, mode="legacy")
        phi_after_leg = compute_potential_from_state_dict(after_death, mode="legacy")
        self.assertGreater(phi_after_leg[1], phi_before_leg[1])
        self.assertEqual(float(phi_before_leg[0]), 0.0)

        # PyBullet forward-compat: continuous HP directly supported
        pb_state = copy.deepcopy(base_state)
        pb_state["enemy_units"][0]["hp"] = 0.25
        pb_state["enemy_units"][1]["hp"] = 1.0
        pb_state["enemy_units"][2]["hp"] = 1.0
        phi_pb = compute_potential_from_state_dict(pb_state, mode="revised")
        expected_phi1 = 1.0 - (math.sqrt(0.25) + 1.0 + 1.0) / 3.0
        self.assertAlmostEqual(float(phi_pb[0]), expected_phi1, places=5)

    # =========================================================================
    # M2: Learner-Side Dynamic PBRS (Telescoping & lambda=0 exact match)
    # =========================================================================
    def _make_dummy_batch(self, B=2, T=12, n_agents=3, n_actions=15, obs_dim=73, state_dim=61):
        scheme = {
            "state": {"vshape": state_dim},
            "obs": {"vshape": obs_dim, "group": "agents"},
            "actions": {"vshape": (1,), "group": "agents", "dtype": th.long},
            "avail_actions": {"vshape": (n_actions,), "group": "agents", "dtype": th.int},
            "terminated": {"vshape": (1,), "dtype": th.uint8},
            "reward": {"vshape": (1,)},
            "opp_profile": {"vshape": (8,)},
            "phi": {"vshape": (4,)},
        }
        groups = {"agents": n_agents}
        preprocess = {"actions": ("actions_onehot", [OneHot(out_dim=n_actions)])}
        batch = EpisodeBatch(scheme, groups, B, T + 1, preprocess=preprocess, device="cpu")
        th.manual_seed(99)
        for t in range(T):
            batch.update(
                {
                    "state": th.randn(B, state_dim),
                    "obs": th.randn(B, n_agents, obs_dim),
                    "avail_actions": th.ones(B, n_agents, n_actions, dtype=th.int),
                    "actions": th.randint(0, n_actions, (B, n_agents, 1)),
                    "reward": th.randn(B, 1),
                    "terminated": th.tensor([[1] if t == T - 1 else [0] for _ in range(B)], dtype=th.uint8),
                    "opp_profile": th.rand(B, 8),
                    "phi": th.rand(B, 4),
                },
                ts=t,
            )
        batch.update(
            {
                "state": th.randn(B, state_dim),
                "obs": th.randn(B, n_agents, obs_dim),
                "avail_actions": th.ones(B, n_agents, n_actions, dtype=th.int),
                "actions": th.zeros(B, n_agents, 1, dtype=th.long),
                "opp_profile": th.rand(B, 8),
                "phi": th.rand(B, 4),
            },
            ts=T,
        )
        return batch, scheme, groups

    def test_m2_telescoping_sum_equals_minus_phi0(self):
        batch, _, _ = self._make_dummy_batch(B=3, T=20)
        args = SimpleNamespace(
            gamma=0.99,
            t_max=100000,
            pbrs={"enabled": True, "mode": "learner", "lambda0": 2.0, "decay_frac": None},
        )
        helper = LearnerPBRSHelper(args, device="cpu")
        w = [0.40, 0.20, 0.25, 0.15]
        helper.set_weight_provider(SimpleNamespace(current_shaping_weights=lambda: w))

        terminated = batch["terminated"][:, :-1].float()
        mask = batch["filled"][:, :-1].float()
        mask[:, 1:] = mask[:, 1:] * (1 - terminated[:, :-1])

        r_pbrs, _ = helper.compute_shaping_bonus(batch, terminated, mask, t_env=0)
        self.assertIsNotNone(r_pbrs)
        T = r_pbrs.size(1)
        gammas = (args.gamma ** th.arange(T, dtype=th.float32)).view(1, T, 1)
        disc_sum = (r_pbrs * gammas * mask).sum(dim=1).squeeze(-1)

        w_t = th.tensor(w, dtype=th.float32)
        expected = -2.0 * (batch["phi"][:, 0] * w_t).sum(dim=-1)
        max_diff = float((disc_sum - expected).abs().max().item())
        self.assertLess(max_diff, 1e-5, f"Telescoping error {max_diff}")

    def _centered_learner_episode(self, center_phi, lambda0):
        batch, _, _ = self._make_dummy_batch(B=3, T=12)
        args = SimpleNamespace(
            gamma=0.99,
            pbrs={
                "enabled": True, "center_phi": center_phi, "lambda0": lambda0,
                "decay_frac": None, "phi_mask": [1.0, 0.0, 0.5, 1.0],
            },
        )
        helper = LearnerPBRSHelper(args, device="cpu")
        w = [0.40, 0.20, 0.25, 0.15]
        helper.set_weight_provider(SimpleNamespace(current_shaping_weights=lambda: w))
        terminated = batch["terminated"][:, :-1].float()
        mask = batch["filled"][:, :-1].float()
        bonus, stats = helper.compute_shaping_bonus(batch, terminated, mask, t_env=0)
        phi = (batch["phi"][:, :-1] * th.tensor([0.40, 0.0, 0.125, 0.15])).sum(dim=-1)
        discounted = None
        if bonus is not None:
            gammas = (args.gamma ** th.arange(bonus.size(1))).view(1, -1, 1)
            discounted = (bonus * gammas).sum(dim=1).squeeze(-1)
        return discounted, phi, stats

    def test_m2_initial_centering_telescopes_to_zero_and_preserves_lambda_zero(self):
        discounted, phi, stats = self._centered_learner_episode("initial", 4.0)
        self.assertLess(discounted.abs().max().item(), 1e-5)
        self.assertAlmostEqual(stats["pbrs/phi_total_mean"], phi.mean().item(), places=6)
        self.assertAlmostEqual(
            stats["pbrs/phi_centered_mean"], (phi - phi[:, :1]).mean().item(), places=6,
        )
        bonus, _, stats = self._centered_learner_episode("initial", 0.0)
        self.assertIsNone(bonus)
        self.assertEqual(stats["pbrs/r_abs_mean"], 0.0)
        self.assertIn("pbrs/phi_centered_mean", stats)

    def test_m2_constant_centering_telescopes_to_minus_centered_phi0(self):
        discounted, phi, stats = self._centered_learner_episode(0.5, 4.0)
        expected = -4.0 * (phi[:, 0] - 0.5)
        self.assertLess((discounted - expected).abs().max().item(), 1e-5)
        self.assertAlmostEqual(stats["pbrs/phi_centered_mean"], (phi - 0.5).mean().item(), places=6)

    def test_m2_parse_center_phi(self):
        for mode, aliases in (
            ("none", (None, False, "", " NONE ", "NULL", "false", "Off")),
            ("initial", (True, "initial", "INIT", "s0", "TRUE")),
        ):
            for raw in aliases:
                with self.subTest(raw=raw):
                    self.assertEqual(parse_center_phi(raw), (mode, 0.0))
        for raw, value in ((0, 0.0), (1, 1.0), (0.5, 0.5), (" -5e-1 ", -0.5)):
            with self.subTest(raw=raw):
                self.assertEqual(parse_center_phi(raw), ("const", value))
        for raw in ("invalid", [], float("nan"), float("inf"), "-inf", 10**400):
            with self.subTest(raw=raw), self.assertRaises(ValueError):
                LearnerPBRSHelper(SimpleNamespace(pbrs={"center_phi": raw}), device="cpu")

    def test_m2_runner_initial_centering_telescopes_to_zero(self):
        contexts = [{"phi": phi} for phi in (
            [0.0, 0.0, 1.0, 1.0], [0.3, 0.9, 0.8, 0.7],
            [0.6, 0.2, 0.4, 0.5], [1.0, 0.2, 0.9, 0.8],
        )]
        with tempfile.TemporaryDirectory() as tmpdir:
            args = SimpleNamespace(
                gamma=0.97, unique_token="runner_pbrs", local_results_path=tmpdir,
                card={"opponent": {"enabled": True}},
                pbrs={
                    "enabled": True, "mode": "runner", "center_phi": "initial",
                    "lambda0": 4.0, "decay_frac": None, "clip": 0.0,
                    "weights_source": "fixed", "fixed_weights": [0.4, 0.2, 0.25, 0.15],
                    "phi_mask": [1.0, 0.0, 0.5, 1.0],
                },
            )
            rt = CardRuntime(args, logger=None, env_info={})
            rt.start_episode(0, {}, contexts[0], False)
            rt.start_episode(1, {}, contexts[1], False)
            bonuses = [
                rt.compute_reward(0, t, [], 0.0, pre, post, t == 2, False, {})
                for t, (pre, post) in enumerate(zip(contexts, contexts[1:]))
            ]
            self.assertNotEqual(bonuses[0], 0.0)  # Shaping was actually applied.
            self.assertLess(abs(sum(args.gamma**t * r for t, r in enumerate(bonuses))), 1e-5)
            rt.start_episode(0, {}, {}, False)
            reward = rt.compute_reward(0, 0, [], 0.0, contexts[0], contexts[1], True, False, {})
            self.assertAlmostEqual(reward, -4.0 * (0.25 * 0.5 + 0.15), places=6)

    def test_m2_lambda_zero_exact_loss_equivalence_q_and_nq_learner(self):
        batch, scheme, groups = self._make_dummy_batch(B=2, T=10)
        logged = {}

        def _make_logger(tag):
            logged[tag] = {}
            return SimpleNamespace(
                log_stat=lambda k, v, t: logged[tag].__setitem__(k, v),
                console_logger=SimpleNamespace(info=lambda *a, **k: None),
            )

        for learner_cls, mac_cls, agent_name in (
            (QLearner, BasicMAC, "rnn"),
            (NQLearner, NMAC, "n_rnn"),
        ):
            def _make_args(pbrs_enabled):
                return SimpleNamespace(
                    n_agents=3,
                    n_actions=15,
                    state_shape=61,
                    obs_agent_id=True,
                    obs_last_action=(mac_cls is NMAC),
                    agent=agent_name,
                    agent_output_type="q",
                    action_selector="epsilon_greedy",
                    epsilon_start=1.0,
                    epsilon_finish=0.05,
                    epsilon_anneal_time=50000,
                    evaluation_epsilon=0.0,
                    use_rnn=True,
                    hidden_dim=32,
                    rnn_hidden_dim=32,
                    mixer="oa_qmix",
                    oa_qmix_enabled=True,
                    opp_profile_dim=8,
                    pbrs_weight_dim=0,
                    mixing_embed_dim=16,
                    hypernet_layers=1,
                    hypernet_embed=32,
                    common_reward=True,
                    standardise_returns=False,
                    standardise_rewards=(learner_cls is QLearner),
                    double_q=True,
                    gamma=0.99,
                    lr=0.001,
                    grad_norm_clip=10.0,
                    target_update_interval_or_tau=200,
                    target_update_interval=200,
                    learner_log_interval=0,
                    use_cuda=False,
                    t_max=100000,
                    td_lambda=0.6,
                    q_lambda=False,
                    optimizer="adam",
                    pbrs={
                        "enabled": pbrs_enabled,
                        "mode": "learner",
                        "lambda0": 0.0,
                        "decay_frac": 0.6,
                        "inject_weights_to_mixer": False,
                    },
                )

            th.manual_seed(777)
            a0 = _make_args(False)
            l0 = learner_cls(mac_cls(batch.scheme, groups, a0), batch.scheme, _make_logger("off"), a0)
            l0.train(batch, t_env=100, episode_num=1)

            th.manual_seed(777)
            a1 = _make_args(True)
            l1 = learner_cls(mac_cls(batch.scheme, groups, a1), batch.scheme, _make_logger("on"), a1)
            l1.train(batch, t_env=100, episode_num=1)

            loss_key = "loss" if learner_cls is QLearner else "loss_td"
            self.assertAlmostEqual(logged["off"][loss_key], logged["on"][loss_key], places=6)

        # Also check OAQMixer with pbrs_weight_dim=4 forward/backward
        mix_args = SimpleNamespace(
            n_agents=3,
            state_shape=61,
            opp_profile_dim=8,
            pbrs_weight_dim=4,
            mixing_embed_dim=32,
            hypernet_layers=2,
            hypernet_embed=64,
        )
        mixer = OAQMixer(mix_args)
        self.assertEqual(mixer.critic_input_dim, 73)
        qs = th.randn(2, 5, 3, requires_grad=True)
        q_tot = mixer(qs, th.randn(2, 5, 61), th.rand(2, 5, 8), th.full((2, 5, 4), 0.25))
        self.assertEqual(tuple(q_tot.shape), (2, 5, 1))
        q_tot.mean().backward()
        self.assertGreater(qs.grad.abs().sum().item(), 0.0)

    # =========================================================================
    # M3: LLM Weight Head, Projection, Fallback, Archived Replay & Token Budget
    # =========================================================================
    def test_m3_projection_validation_rule_map_and_mock_llm_fault_injection(self):
        # 1. Capped simplex projection invariants
        for raw in (
            [1.0, 0.0, 0.0, 0.0],
            [-5.0, 10.0, 0.0, 0.1],
            [0.25, 0.25, 0.25, 0.25],
            [0.6, 0.6, 0.6, 0.6],
        ):
            proj = project_bounded_simplex(raw, w_min=0.05, w_max=0.70)
            self.assertAlmostEqual(sum(proj), 1.0, places=9)
            self.assertTrue(all(0.05 - 1e-9 <= x <= 0.70 + 1e-9 for x in proj))

        # 2. Malformed inputs -> fallback to prev_weights
        prev = [0.30, 0.20, 0.35, 0.15]
        for bad in (
            None,
            [0.5, 0.5],
            [0.25, float("nan"), 0.25, 0.25],
            [0.25, float("inf"), 0.25, 0.25],
            ["bad", 0.25, 0.25, 0.25],
            [True, 0.25, 0.25, 0.25],
            "not_a_list",
        ):
            w, status, _ = validate_and_project_shaping_weights(bad, prev_weights=prev)
            self.assertEqual(status, "fallback")
            self.assertEqual(w, prev)

        # Out-of-bounds -> projected
        w, status, _ = validate_and_project_shaping_weights([0.95, 0.02, 0.02, 0.01], prev_weights=prev)
        self.assertEqual(status, "projected")
        self.assertAlmostEqual(sum(w), 1.0, places=6)
        self.assertTrue(all(0.05 - 1e-6 <= x <= 0.70 + 1e-6 for x in w))

        # 3. Rule mapping produces distinct weights across opponent styles
        w_agg = rule_map_profile_to_weights({"opponent_style": "aggressive_focus_fire", "feature_summary": {"means": {"focus_fire_rate": 0.8, "engage_distance_proxy": 0.25}}})
        w_kite = rule_map_profile_to_weights({"opponent_style": "evasive_kiting", "feature_summary": {"means": {"focus_fire_rate": 0.1, "engage_distance_proxy": 0.7}}})
        w_scat = rule_map_profile_to_weights({"opponent_style": "scattered_target_switching", "feature_summary": {"means": {"target_switch_rate": 0.7}}})
        self.assertGreater(w_agg[2], w_kite[2])  # higher evasion vs focus fire
        self.assertGreater(w_kite[1], w_agg[1])  # higher range weight vs kiting
        self.assertGreater(w_scat[0], w_agg[0])  # higher damage weight vs scattered

        # 4. Mock LLM integration: malformed shaping_weights MUST NOT invalidate opponent_profile
        with tempfile.TemporaryDirectory() as tmpdir:
            good_env = os.path.join(tmpdir, ".env.llm.good")
            with open(good_env, "w", encoding="utf-8") as fh:
                fh.write(
                    "LLM_PROVIDER=openai_compatible\n"
                    "LLM_BASE_URL=https://api.deepseek.com/v1\n"
                    "LLM_API_KEY=sk-test-valid\n"
                    "LLM_MODEL=deepseek-chat\n"
                    "LLM_MAX_RETRIES=0\n"
                )
            args = SimpleNamespace(
                learner="q_learner",
                mixer="oa_qmix",
                runner="episode",
                common_reward=True,
                seed=42,
                local_results_path=tmpdir,
                unique_token="lps_mock_test",
                card={
                    "save_episodes": False,
                    "llm": {"env_file": good_env, "model": ""},
                    "opponent": {
                        "enabled": True,
                        "feature_extraction": {"enabled": True},
                        "profile": {
                            "enabled": True,
                            "mode": "llm",
                            "vector_dim": 8,
                            "min_episodes": 1,
                            "refresh_episodes": 1,
                            "record_calls": True,
                        },
                        "critic": {"enabled": True},
                    },
                },
                pbrs={
                    "enabled": True,
                    "weights_source": "llm",
                    "eta": 0.25,
                    "w_min": 0.05,
                    "w_max": 0.70,
                },
            )
            logger = SimpleNamespace(
                log_stat=lambda *a, **k: None,
                console_logger=SimpleNamespace(warning=lambda *a, **k: None),
            )
            responses = [
                # Call 1: valid weights
                {
                    "opponent_style": "aggressive_focus_fire",
                    "behavior_vector": [0.8, 0.5, 0.2, 0.3, 0.6, 0.5, 0.4, 0.1],
                    "counter_strategy": "break enemy radar lock and counter-focus",
                    "confidence": 0.9,
                    "profile_version": "magpie-profile-v2",
                    "shaping_weights": [0.25, 0.15, 0.45, 0.15],
                    "weights_rationale": "prioritize evasion against focus fire",
                },
                # Call 2: bad shaping_weights (wrong dim) -> profile STILL llm, weights keep prev
                {
                    "opponent_style": "evasive_kiting",
                    "behavior_vector": [0.2, 0.1, 0.2, 0.8, 0.3, 0.2, 0.5, 0.7],
                    "counter_strategy": "close to long missile range",
                    "confidence": 0.85,
                    "profile_version": "magpie-profile-v2",
                    "shaping_weights": [0.9, 0.1],
                },
                # Call 3: out-of-bounds weights -> projected & EMA updated
                {
                    "opponent_style": "evasive_kiting",
                    "behavior_vector": [0.2, 0.1, 0.2, 0.8, 0.3, 0.2, 0.5, 0.7],
                    "counter_strategy": "close to long missile range",
                    "confidence": 0.85,
                    "profile_version": "magpie-profile-v2",
                    "shaping_weights": [0.01, 0.95, 0.02, 0.02],
                },
            ]
            captured_prompts = []

            def fake_post(url, headers=None, json=None, timeout=None):
                captured_prompts.append(json["messages"][1]["content"])
                payload = responses.pop(0)
                resp = SimpleNamespace(
                    status_code=200,
                    raise_for_status=lambda: None,
                    json=lambda: {
                        "choices": [{"message": {"content": __import__("json").dumps(payload)}}],
                        "usage": {"prompt_tokens": 600, "completion_tokens": 90, "total_tokens": 690},
                    },
                )
                return resp

            init_ctx = {
                "ally_alive": 3.0,
                "enemy_alive": 3.0,
                "ally_health_total": 3.0,
                "enemy_health_total": 3.0,
                "ally_health_fraction": 1.0,
                "enemy_health_fraction": 1.0,
                "engage_distance": 0.4,
                "formation_spread": 0.2,
                "opponent_targets": [0, 0, 1],
                "phi": [0.0, 0.3, 1.0, 0.8],
            }
            with patch("llm_marl.llm_client.requests.post", side_effect=fake_post):
                rt = CardRuntime(args, logger, {"n_agents": 3, "n_actions": 15, "episode_limit": 200})

                def _one_ep():
                    rt.start_episode(0, {"env_name": "maca", "map_name": "3v3"}, init_ctx, False)
                    rt.compute_reward(0, 0, [1, 1, 1], 0.5, init_ctx, init_ctx, True, False, {"battle_won": 1, "dead_enemies": 3, "dead_allies": 1, "isolated_deaths": 0})
                    rt.finish_episode(0, {"battle_won": 1, "dead_enemies": 3, "dead_allies": 1, "isolated_deaths": 0})

                _one_ep()
                w1 = rt.current_shaping_weights()
                # EMA(0.25) from [0.25]*4 towards [0.25, 0.15, 0.45, 0.15] => [0.25, 0.225, 0.30, 0.225]
                self.assertAlmostEqual(w1[2], 0.30, places=5)
                self.assertEqual(rt.shaping_weight_manager.last_status, "ok")

                _one_ep()
                # Malformed weights fell back, while opponent_profile STILL succeeded as "llm"
                self.assertEqual(rt.opponent_profile.generation_mode, "llm")
                self.assertEqual(rt.opponent_profile.opponent_style, "evasive_kiting")
                self.assertEqual(rt.shaping_weight_manager.last_status, "fallback")
                self.assertEqual(rt.current_shaping_weights(), w1)

                _one_ep()
                self.assertEqual(rt.shaping_weight_manager.last_status, "projected")
                w3 = rt.current_shaping_weights()
                self.assertGreater(w3[1], w1[1])
                self.assertAlmostEqual(sum(w3), 1.0, places=6)

            # Check M3 prompt includes MaCA mechanics & friendly summary and respects <= 15% token overhead
            self.assertIn("one-shot-kill", captured_prompts[0])
            self.assertIn("Friendly combat summary", captured_prompts[0])
            # Compare against archived baseline prompt length (~3400 chars / ~911 prompt tokens)
            self.assertLess(len(captured_prompts[0]), 3400 * 1.15)

    def test_m3_offline_replay_archived_llm_calls(self):
        jsonl_files = sorted(
            glob.glob(
                os.path.join(
                    EPYMARL_ROOT, "results", "card", "*", "llm_profile_calls.jsonl"
                )
            )
        )
        if not jsonl_files:
            self.skipTest("No archived llm_profile_calls.jsonl found")

        gen = OpponentProfileGenerator(vector_dim=8, mode="llm")
        total = 0
        ok_profiles = 0
        for path in jsonl_files:
            with open(path, "r", encoding="utf-8") as fh:
                for line in fh:
                    if not line.strip():
                        continue
                    row = json.loads(line)
                    total += 1
                    parsed = row.get("parsed_response")
                    if row.get("status") == "ok" and isinstance(parsed, dict):
                        prof = gen._profile_from_payload(
                            parsed,
                            row.get("feature_summary") or {},
                            row.get("source_episodes") or [],
                        )
                        self.assertEqual(len(prof.behavior_vector), 8)
                        # Archived calls lack shaping_weights -> cleanly fall back to prev
                        w, status, _ = validate_and_project_shaping_weights(
                            parsed.get("shaping_weights"),
                            prev_weights=[0.25, 0.25, 0.25, 0.25],
                        )
                        self.assertEqual(status, "fallback")
                        self.assertEqual(w, [0.25, 0.25, 0.25, 0.25])
                        # Rule map works cleanly on every archived profile
                        w_rule = rule_map_profile_to_weights(prof)
                        self.assertAlmostEqual(sum(w_rule), 1.0, places=6)
                        ok_profiles += 1
        self.assertGreaterEqual(total, 258)
        self.assertGreater(ok_profiles, 200)

    # =========================================================================
    # M4: Opponent Pool (P0 / P1 / P2 PFSP)
    # =========================================================================
    def test_m4_opponent_pool_p0_p1_p2(self):
        # P1 switching every K=4 episodes + holdout
        p1 = OpponentPool(
            {
                "protocol": "p1",
                "rules": ["attack", "random_attack", "explore"],
                "holdout_rules": ["explore"],
                "switch_interval": 4,
            },
            seed=1,
        )
        seen = []
        for ep in range(12):
            spec = p1.sample_for_episode()
            seen.append(spec)
            p1.record_outcome(spec, battle_won=1)
        self.assertEqual(seen[:4], ["rule:attack"] * 4)
        self.assertEqual(seen[4:8], ["rule:random_attack"] * 4)
        self.assertEqual(seen[8:12], ["rule:attack"] * 4)
        self.assertNotIn("rule:explore", seen)

        # P2 PFSP prioritizes harder snapshots (lower win rate)
        p2 = OpponentPool(
            {
                "protocol": "p2",
                "rules": ["attack"],
                "rule_weight": 0.0,
                "self_snapshot_weight": 1.0,
                "other_policy_weight": 0.0,
                "pfsp_power": 2.0,
            },
            seed=7,
        )
        p2.add_snapshot("policy:/tmp/easy")
        p2.add_snapshot("policy:/tmp/hard")
        for _ in range(30):
            p2.record_outcome("policy:/tmp/easy", battle_won=1)
            p2.record_outcome("policy:/tmp/hard", battle_won=0)
        draws = [p2.sample_for_episode() for _ in range(200)]
        self.assertGreater(draws.count("policy:/tmp/hard"), draws.count("policy:/tmp/easy") * 3)

    # =========================================================================
    # M5: Cross-Play Evaluator (mini reproducible round-robin)
    # =========================================================================
    def test_m5_crossplay_infers_missing_manifest_kinds(self):
        manifest = [
            {"name": "anchor", "spec": " rule:attack "},
            {"name": "checkpoint", "spec": "policy:/tmp/checkpoint"},
            {"name": "override", "spec": "rule:explore", "kind": "policy"},
        ]

        def fake_match(task):
            return dict(task, games=1, red_wins=0, red_losses=0, draws=1)

        with patch.object(crossplay, "_match_task_worker", side_effect=fake_match):
            report = crossplay.run_tournament(manifest, workers=1, n_boot=2, include_selfplay=False)
        rows = {row["name"]: row for row in report["leaderboard"]}
        self.assertEqual(rows["anchor"]["kind"], "rule")
        self.assertIsNone(rows["anchor"]["mean_score_vs_rules"])
        for name in ("checkpoint", "override"):
            self.assertEqual(rows[name]["kind"], "policy")
            self.assertEqual(rows[name]["mean_score_vs_rules"], 0.5)

    def test_m5_crossplay_reproducible_mini_tournament(self):
        competitors = [
            {"name": "rule:attack", "kind": "rule", "spec": "rule:attack"},
            {"name": "rule:random_attack", "kind": "rule", "spec": "rule:random_attack"},
            {"name": "rule:explore", "kind": "rule", "spec": "rule:explore"},
        ]
        rep1 = crossplay.run_tournament(
            competitors, map_name="3v3", episodes_per_side=3, seed=42, workers=1, n_boot=30
        )
        rep2 = crossplay.run_tournament(
            competitors, map_name="3v3", episodes_per_side=3, seed=42, workers=1, n_boot=30
        )
        self.assertEqual(rep1["matrices"]["wins"], rep2["matrices"]["wins"])
        self.assertEqual(rep1["ratings"]["elo"], rep2["ratings"]["elo"])
        self.assertAlmostEqual(sum(rep1["ratings"]["nash_equilibrium"]), 1.0, places=3)
        self.assertAlmostEqual(sum(rep1["ratings"]["alpha_rank"]), 1.0, places=3)
        with tempfile.TemporaryDirectory() as tmpdir:
            png = os.path.join(tmpdir, "heatmap.png")
            crossplay.plot_crossplay_heatmap(rep1, png)
            self.assertTrue(os.path.isfile(png))

    # =========================================================================
    # M6: Sparse Reward Profile
    # =========================================================================
    def test_m6_sparse_reward_removes_radar_and_valid_attack_shaping(self):
        env_def = MaCAWrapper(map_name="3v3", seed=99, reward_profile="default")
        env_sp = MaCAWrapper(map_name="3v3", seed=99, reward_profile="sparse")
        try:
            env_def.reset()
            env_sp.reset()
            r_def_nonzero_nokill = 0
            r_sp_nonzero_nokill = 0
            for _ in range(80):
                avail = env_def.get_avail_actions()
                # Move east toward enemy, then attack when available
                acts = []
                for av in avail:
                    att = [i for i in range(9, len(av)) if av[i]]
                    acts.append(att[0] if att else (1 if av[1] else next(i for i, ok in enumerate(av) if ok)))
                prev_a = sum(1 for u in env_sp._side1_raw["fighter_obs_list"] if u["alive"])
                prev_e = sum(1 for u in env_sp._side2_raw["fighter_obs_list"] if u["alive"])
                _, rd, done_d, _, _ = env_def.step(acts)
                _, rs, done_s, _, _ = env_sp.step(acts)
                curr_a = sum(1 for u in env_sp._side1_raw["fighter_obs_list"] if u["alive"])
                curr_e = sum(1 for u in env_sp._side2_raw["fighter_obs_list"] if u["alive"])
                if not done_s and prev_a == curr_a and prev_e == curr_e:
                    if abs(rd) > 1e-9:
                        r_def_nonzero_nokill += 1
                    if abs(rs) > 1e-9:
                        r_sp_nonzero_nokill += 1
                if done_d or done_s:
                    break
            self.assertGreater(r_def_nonzero_nokill, 0)
            self.assertEqual(r_sp_nonzero_nokill, 0)
        finally:
            env_def.close()
            env_sp.close()

    # =========================================================================
    # End-to-End CLI Smoke: LPS-OA-QMIX & Finetuned-LPS-OA-QMIX with P1 + sparse
    # =========================================================================
    def test_e2e_lps_cli_smoke_both_backbones(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            for cfg_name in ("lps_oa_qmix", "Finetuned-LPS-OA-QMIX"):
                cmd = [
                    sys.executable,
                    os.path.join(SRC_ROOT, "main.py"),
                    "--unobserved",
                    f"--config={cfg_name}",
                    "--env-config=maca",
                    "with",
                    "env_args.map_name=3v3",
                    "env_args.time_limit=25",
                    "env_args.reward_profile=sparse",
                    "card.opponent.profile.mode=heuristic",
                    "card.opponent.profile.min_episodes=0",
                    "card.opponent.profile.refresh_episodes=2",
                    "pbrs.weights_source=rule",
                    "pbrs.lambda0=1.5",
                    "opponent_pool.enabled=True",
                    "opponent_pool.protocol=p1",
                    "opponent_pool.switch_interval=4",
                    "batch_size_run=2",
                    "batch_size=2",
                    "buffer_size=8",
                    "t_max=100",
                    "save_model=True",
                    "save_model_final_only=False",
                    "save_model_interval=1000" if cfg_name == "lps_oa_qmix" else "save_model_interval=1",
                    "test_interval=50",
                    "test_nepisode=2",
                    "log_interval=50",
                    "runner_log_interval=50",
                    "learner_log_interval=50",
                    f"local_results_path={tmpdir}",
                    "seed=13",
                ]
                env = dict(os.environ)
                env["MAGPIE_SACRED_SAVE_GIT_INFO"] = "0"
                proc = subprocess.run(
                    cmd,
                    cwd=EPYMARL_ROOT,
                    env=env,
                    capture_output=True,
                    text=True,
                    check=True,
                )
                combined = proc.stdout + "\n" + proc.stderr
                self.assertIn("Finished Training", combined)
                self.assertIn("pbrs/lambda", combined)
                self.assertRegex(combined, r"critic_input_dim:\s+73\.0000")
                saved_paths = re.findall(r"Saving models to (.+)", combined)
                self.assertGreaterEqual(len(saved_paths), 2)
                self.assertEqual(len(saved_paths), len(set(saved_paths)))
                self.assertLessEqual(int(os.path.basename(saved_paths[0])), 100)
                self.assertGreater(int(os.path.basename(saved_paths[-1])), 100)
                self.assertTrue(os.path.isfile(os.path.join(saved_paths[-1], "agent.th")))


if __name__ == "__main__":
    unittest.main()
