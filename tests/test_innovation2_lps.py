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
from unittest.mock import Mock, patch

import numpy as np
import torch as th

EPYMARL_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC_ROOT = os.path.join(EPYMARL_ROOT, "src")
TOOLS_ROOT = os.path.join(EPYMARL_ROOT, "tools")
for _p in (SRC_ROOT, TOOLS_ROOT):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from components.episode_buffer import EpisodeBatch, ReplayBuffer
from components.standarize_stream import RunningMeanStd
from components.transforms import OneHot
from controllers.basic_controller import BasicMAC
from controllers.n_controller import NMAC
from envs.maca_codec import SideCodec
from envs.maca_opponent_pool import DEFAULT_P1_RULES, OpponentPool
from envs.maca_policy_opponent import (
    PolicyOpponent,
    parse_opponent_spec,
    resolve_agent_checkpoint_file,
)
from envs.maca_potential import (
    compute_maca_potential,
    compute_potential_from_state_dict,
)
from envs.maca_rule_opponents import create_rule_opponent
from envs.maca_wrapper import MaCAWrapper
from learners.nq_learner import NQLearner
from learners.pbrs_utils import LearnerPBRSHelper, parse_center_phi
from learners.q_learner import QLearner
from llm_marl.opponent_features import FEATURE_KEYS
from llm_marl.opponent_profile import OpponentProfileGenerator
from llm_marl.runtime import CardRuntime
from llm_marl.shaping_weights import (
    ShapingWeightManager,
    project_bounded_simplex,
    rule_map_profile_to_weights,
    validate_and_project_shaping_weights,
)
from modules.mixers.oa_qmix import OAQMixer
from runners.episode_runner import EpisodeRunner
from runners.parallel_runner import ParallelRunner
from utils.rl_utils import build_q_lambda_targets, build_td_lambda_targets
import crossplay
import e4_llm_probe as e4
import e6_generalization_eval as e6
import run_innovation2_suite as suite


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
    def _make_dummy_batch(self, B=2, T=12, n_agents=3, n_actions=15, obs_dim=73,
                          state_dim=61, pbrs_weights=None):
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
        if pbrs_weights is not None:
            scheme["pbrs_weights"] = {"vshape": (4,), "episode_const": True}
        groups = {"agents": n_agents}
        preprocess = {"actions": ("actions_onehot", [OneHot(out_dim=n_actions)])}
        batch = EpisodeBatch(scheme, groups, B, T + 1, preprocess=preprocess, device="cpu")
        if pbrs_weights is not None:
            batch.update({"pbrs_weights": pbrs_weights}, ts=0)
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
        expected_weights = th.tensor([0.40, 0.0, 0.125, 0.15]) / 0.675
        phi = (batch["phi"][:, :-1] * expected_weights).sum(dim=-1)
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
            self.assertAlmostEqual(reward, -4.0 * (0.25 * 0.5 + 0.15) / 0.675, places=6)

    def test_m2_phi_mask_normalizes_each_single_component_ablation(self):
        batch, _, _ = self._make_dummy_batch()
        for component in range(4):
            with self.subTest(component=component):
                phi_mask = [1.0] * 4
                phi_mask[component] = 0.0
                args = SimpleNamespace(gamma=0.99, pbrs={
                    "enabled": True, "center_phi": "initial", "phi_mask": phi_mask,
                })
                helper = LearnerPBRSHelper(args, device="cpu")
                effective = helper._effective_batch_weights(batch, batch["phi"])
                th.testing.assert_close(
                    effective.sum(dim=-1), th.ones(2, 1), rtol=0, atol=0,
                )
                self.assertEqual(th.count_nonzero(effective[..., component]).item(), 0)
                bonus, _ = helper.compute_shaping_bonus(
                    batch, batch["terminated"][:, :-1].float(), batch["filled"][:, :-1], t_env=0,
                )
                discount = (args.gamma ** th.arange(bonus.size(1))).view(1, -1, 1)
                th.testing.assert_close(
                    (bonus * discount).sum(dim=1), th.zeros(2, 1), rtol=0, atol=1e-6,
                )

    def _m2_learner_args(self, mac_cls, agent_name, pbrs_enabled):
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
            standardise_rewards=(mac_cls is BasicMAC),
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

    def test_m2_lambda_zero_exact_loss_equivalence_q_and_nq_learner(self):
        batch, _, groups = self._make_dummy_batch(B=2, T=10)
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
            th.manual_seed(777)
            a0 = self._m2_learner_args(mac_cls, agent_name, False)
            l0 = learner_cls(mac_cls(batch.scheme, groups, a0), batch.scheme, _make_logger("off"), a0)
            l0.train(batch, t_env=100, episode_num=1)

            th.manual_seed(777)
            a1 = self._m2_learner_args(mac_cls, agent_name, True)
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

    def test_m2_episode_weights_route_to_both_mixers_and_follow_lambda(self):
        logger = SimpleNamespace(
            log_stat=lambda *args: None,
            console_logger=SimpleNamespace(info=lambda *args: None),
        )
        for learner_cls, mac_cls, agent_name in (
            (QLearner, BasicMAC, "rnn"),
            (NQLearner, NMAC, "n_rnn"),
        ):
            stored = th.tensor([[0.5, 0.125, 0.25, 0.125], [0.125, 0.5, 0.125, 0.25]])
            weighted_batch, weighted_scheme, groups = self._make_dummy_batch(B=2, T=10, pbrs_weights=stored)
            # The second row ends with a nonterminal bootstrap state at index 4.
            weighted_batch["filled"][1, 5:] = 0
            weighted_batch["reward"][1, 4:] = 1000
            weighted_batch["terminated"][1].zero_()
            a1 = self._m2_learner_args(mac_cls, agent_name, True)
            a1.pbrs.update(lambda0=2.0, decay_frac=0.5, inject_weights_to_mixer=True)
            a1.pbrs_weight_dim = 4
            a1.standardise_rewards = a1.standardise_returns = True
            learner = learner_cls(
                mac_cls(weighted_batch.scheme, groups, a1), weighted_scheme, logger, a1,
            )
            valid = weighted_batch["filled"][:, :-1] * weighted_batch["filled"][:, 1:]
            bonus, stats = learner.pbrs.compute_shaping_bonus(
                weighted_batch, weighted_batch["terminated"][:, :-1].float(), valid, t_env=25000,
            )
            phi = (weighted_batch["phi"] * stored[:, None]).sum(dim=-1, keepdim=True)
            expected_bonus = a1.gamma * (1 - weighted_batch["terminated"][:, :-1]) * phi[:, 1:] - phi[:, :-1]
            th.testing.assert_close(bonus, expected_bonus)
            self.assertEqual(stats["pbrs/mixer_gate"], 0.5)
            self.assertAlmostEqual(stats["pbrs/w1_damage"], stored[:, 0].mean().item())
            valid_rewards = weighted_batch["reward"][:, :-1][valid.bool()]
            self.assertAlmostEqual(stats["pbrs/env_r_abs_mean"], valid_rewards.abs().mean().item(), places=6)

            seen_weights = []

            def capture_weights(module, inputs, kwargs):
                seen_weights.append(kwargs["shaping_weights"].clone())

            for mixer in (learner.mixer, learner.target_mixer):
                mixer.register_forward_pre_hook(capture_weights, with_kwargs=True)
            for time, gate_enabled, expected_gate in (
                (25000, True, 0.5), (50000, True, 0.0), (60000, False, 1.0),
            ):
                with self.subTest(learner=learner_cls.__name__, t_env=time, gate=gate_enabled):
                    seen_weights.clear()
                    learner.pbrs.gate_mixer_w_by_lambda = gate_enabled
                    learner.train(weighted_batch, t_env=time, episode_num=1)
                    self.assertEqual(len(seen_weights), 2)
                    for weights in seen_weights:
                        expected = (stored[:, None] * expected_gate).expand_as(weights)
                        th.testing.assert_close(weights, expected, rtol=0, atol=0)
            self.assertAlmostEqual(learner.rew_ms.count, 3 * 14 + 0.0001)
            self.assertAlmostEqual(learner.ret_ms.count, 3 * 14 + 0.0001)

            weighted_batch["pbrs_weights"][1].zero_()
            learner.pbrs.set_weight_provider(
                SimpleNamespace(current_shaping_weights=lambda: [0.25, 0.25, 0.375, 0.125]),
            )
            effective = learner.pbrs._effective_batch_weights(weighted_batch, weighted_batch["state"])
            th.testing.assert_close(
                effective[:, 0], th.stack((stored[0], th.tensor([0.25, 0.25, 0.375, 0.125]))),
            )

    def test_m2_runners_snapshot_weights_at_episode_start(self):
        weights_by_spec = {
            "rule:attack": [0.5, 0.125, 0.25, 0.125],
            "rule:explore": [0.125, 0.5, 0.125, 0.25],
        }
        provider = SimpleNamespace(
            current_shaping_weights=Mock(side_effect=lambda opponent_spec: weights_by_spec[opponent_spec]),
        )
        scheme = {
            "state": {"vshape": (1,)},
            "avail_actions": {"vshape": (1,)},
            "obs": {"vshape": (1,)},
            "actions": {"vshape": (1,), "dtype": th.long},
            "reward": {"vshape": (1,)},
            "terminated": {"vshape": (1,), "dtype": th.uint8},
            "pbrs_weights": {"vshape": (4,), "episode_const": True},
        }
        args = SimpleNamespace(device="cpu", common_reward=True, runner_log_interval=100)
        reset_fields = {"state": [0.0], "avail_actions": [1], "obs": [0.0]}

        parallel = ParallelRunner.__new__(ParallelRunner)
        parallel.args, parallel.batch_size, parallel.episode_limit = args, 2, 2
        parallel.opponent_pool, parallel.card_runtime = None, None
        parallel._active_opponent_specs = {}
        parallel.parent_conns = [
            Mock(**{"recv.return_value": {**reset_fields, "opponent_spec": spec}})
            for spec in weights_by_spec
        ]
        parallel.setup(scheme, {}, {}, None)
        parallel.set_pbrs_weight_provider(provider)
        parallel.reset()
        self.assertEqual(parallel.batch["pbrs_weights"].tolist(), list(weights_by_spec.values()))
        self.assertEqual(provider.current_shaping_weights.call_count, 2)
        buffer = ReplayBuffer(scheme, {}, 2, 3)
        buffer.insert_episode_batch(parallel.batch)
        th.testing.assert_close(buffer[:, :1]["pbrs_weights"], parallel.batch["pbrs_weights"])

        provider.current_shaping_weights.reset_mock()
        runner = EpisodeRunner.__new__(EpisodeRunner)
        runner.args, runner.batch_size, runner.episode_limit = args, 1, 2
        runner.opponent_pool, runner.card_runtime, runner.t_env = None, provider, 0
        runner.train_returns, runner.train_stats, runner.log_train_stats_t = [], {}, 0
        runner.env = Mock(opponent_spec="rule:explore")
        runner.env.get_state.return_value = reset_fields["state"]
        runner.env.get_obs.return_value = reset_fields["obs"]
        runner.env.get_avail_actions.return_value = reset_fields["avail_actions"]
        runner.env.get_card_context.return_value = {"opponent_spec": "rule:explore"}
        runner.env.step.side_effect = [(None, 0.0, False, False, {}), (None, 0.0, True, False, {})]
        runner._active_opponent_spec = None
        provider.start_episode = Mock()
        provider.finish_episode = Mock()
        provider.compute_reward = Mock(return_value=0.0)
        mac = Mock(**{"select_actions.return_value": th.zeros(1, 1, dtype=th.long)})
        runner.setup(scheme, {}, {}, mac)
        runner.set_pbrs_weight_provider(None)
        episode = runner.run()
        self.assertEqual(episode["pbrs_weights"].tolist(), [weights_by_spec["rule:explore"]])
        provider.current_shaping_weights.assert_called_once_with(opponent_spec="rule:explore")

    def test_lambda_targets_isolate_padding_and_match_analytic_returns(self):
        gamma, lam = 0.5, 0.75
        rewards = th.tensor([[1, 2, 0, 0], [1, 2, 0, 0], [1, 2, 3, 4]], dtype=th.float32)[..., None]
        terminated = th.zeros_like(rewards)
        terminated[1, 1] = 1
        mask = th.tensor([[1, 1, 0, 0], [1, 1, 0, 0], [1, 1, 1, 1]])[..., None]
        expected_q = th.tensor([2, 4, 6, 8, 10], dtype=th.float32).expand(3, -1)[..., None].clone()
        taken_q = expected_q - 0.5
        rng = th.Generator().manual_seed(32)
        noisy_q, noisy_taken_q = expected_q.clone(), taken_q.clone()
        noisy_q[:2, 3:] = 1e9 * th.rand(2, 2, 1, generator=rng)
        noisy_taken_q[:2, 3:] = -1e9 * th.rand(2, 2, 1, generator=rng)

        for build, correction in (
            (lambda q, _: build_td_lambda_targets(rewards, terminated, mask, q, 1, gamma, lam), 0.0),
            (lambda q, taken: build_q_lambda_targets(rewards, terminated, mask, q, taken, gamma, lam), 0.5),
        ):
            actual = build(expected_q, taken_q)
            th.testing.assert_close(build(noisy_q, noisy_taken_q), actual, rtol=0, atol=0)
            short_tail = 2 + correction + gamma * 6
            terminal_tail = 2 + correction
            full_tail = 4 + correction + gamma * 10

            def mix(reward, next_q, next_return):
                return reward + correction + gamma * ((1 - lam) * next_q + lam * next_return)

            full_t2 = mix(3, 8, full_tail)
            full_t1 = mix(2, 6, full_t2)
            expected = th.tensor([
                [mix(1, 4, short_tail), short_tail, 0, 0],
                [mix(1, 4, terminal_tail), terminal_tail, 0, 0],
                [mix(1, 4, full_t1), full_t1, full_t2, full_tail],
            ])[..., None]
            th.testing.assert_close(actual, expected, rtol=0, atol=1e-6)

    def test_running_mean_std_ignores_padding_and_handles_single_sample(self):
        valid = th.tensor([[1.0, 8.0], [3.0, 4.0], [5.0, -3.0]])
        padded = th.zeros(1, 1000, 2)
        mask = th.zeros(1, 1000, 1)
        padded[0, [0, 5, 100]] = valid
        mask[0, [0, 5, 100]] = 1
        expected = RunningMeanStd(shape=(2,))
        expected.update(valid)
        actual = RunningMeanStd(shape=(2,))
        actual.update(padded, mask=mask)
        actual.update(padded, mask=th.zeros_like(mask))
        self.assertEqual(actual.count, expected.count)
        th.testing.assert_close(actual.mean, expected.mean, rtol=0, atol=0)
        th.testing.assert_close(actual.var, expected.var, rtol=0, atol=0)

        mask[:, 1:] = 0
        actual = RunningMeanStd(shape=(2,))
        expected = RunningMeanStd(shape=(2,))
        actual.update(padded, mask=mask)
        expected.update_from_moments(valid[0], th.zeros(2), 1)
        self.assertEqual(actual.count, expected.count)
        th.testing.assert_close(actual.mean, expected.mean, rtol=0, atol=0)
        th.testing.assert_close(actual.var, expected.var, rtol=0, atol=0)

    # =========================================================================
    # M3: LLM Weight Head, Projection, Fallback, Archived Replay & Token Budget
    # =========================================================================
    def test_m3_weight_history_preserves_pre_projection_llm_values(self):
        raw = [0.95, 0.020000123456, 0.02, 0.01]
        with tempfile.TemporaryDirectory() as tmpdir:
            manager = ShapingWeightManager(output_dir=tmpdir)
            self.assertEqual(manager.eta, 0.55)
            ema, record = manager.update(llm_raw_weights=raw)
            self.assertEqual(record["status"], "projected")
            self.assertEqual(record["llm_raw_weights"], raw)
            self.assertNotEqual(record["projected_weights"], raw)
            self.assertEqual(record["projected_weights"], record["raw_weights"])
            self.assertEqual(record["ema_weights"], [round(x, 6) for x in ema])
            self.assertNotEqual(record["projected_weights"], record["ema_weights"])
            _, invalid = manager.update(llm_raw_weights=[1, 2, 3, float("inf")])
            self.assertIsNone(invalid["llm_raw_weights"])
            with open(os.path.join(tmpdir, "shaping_weights_history.jsonl"), encoding="utf-8") as fh:
                self.assertEqual([json.loads(line) for line in fh], [record, invalid])
        _, fixed = ShapingWeightManager({"weights_source": "fixed"}).update(llm_raw_weights=raw)
        self.assertIsNone(fixed["llm_raw_weights"])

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
            self.assertIn("map diagonal", captured_prompts[0])
            self.assertIn("sparse shots yield high target_switch_rate", captured_prompts[0])
            self.assertIn("engagement_range (0.40–0.50)", captured_prompts[0])
            self.assertIn("Friendly combat summary", captured_prompts[0])
            # Compare against archived baseline prompt length (~3400 chars / ~911 prompt tokens)
            self.assertLess(len(captured_prompts[0]), 3400 * 1.15)

    def test_per_opponent_windows_profiles_and_runner_weights(self):
        attack, explore = "rule:attack", "rule:explore"
        contexts = {
            attack: {"engage_distance": 0.3, "opponent_targets": [0, 0]},
            explore: {"engage_distance": 0.6, "opponent_targets": []},
        }

        def begin(runtime, env_id, spec, behavior, test_mode=False):
            pre_context = {"opponent_spec": spec, "phi": [0.0] * 4}
            post_context = {
                **pre_context, **contexts[behavior], "formation_spread": 0.2,
                "ally_health_total": 3, "enemy_health_total": 3,
                "ally_health_fraction": 1.0, "enemy_health_fraction": 1.0,
                "phi": [0.0, 1.0, 0.0, 0.0],
            }
            runtime.start_episode(env_id, {}, pre_context, test_mode)
            return pre_context, post_context

        with tempfile.TemporaryDirectory() as tmpdir:
            args = SimpleNamespace(
                local_results_path=tmpdir, unique_token="per_opponent", opp_profile_dim=8,
                gamma=0.9, opponent_pool={"enabled": True, "protocol": "p2"},
                pbrs={"enabled": True, "mode": "runner", "weights_source": "rule",
                      "eta": 1.0, "decay_frac": None},
                card={"opponent": {"enabled": True, "profile": {
                    "enabled": True, "mode": "heuristic", "min_episodes": 2,
                    "refresh_episodes": 2, "window_episodes": 1,
                }}},
            )
            rt = CardRuntime(args, None, {})

            def step(env_id, pre, post):
                return rt.compute_reward(env_id, 0, [], 0.0, pre, post, False, False, {})

            for trial in range(2):
                for env_id, spec in ((0, attack), (2, explore)):
                    step(env_id, *begin(rt, env_id, spec, spec))
                rt.finish_episode(2, {"dead_allies": 0})
                rt.finish_episode(0, {"dead_allies": 2})
                if trial == 0:
                    self.assertNotIn(attack, rt.opponent_profiles_by_spec)
                    self.assertNotIn(explore, rt.opponent_profiles_by_spec)

            store = rt.trajectory_store
            self.assertEqual(store.train_episode_count(), 4)
            for spec, fire_rate, deaths in ((attack, 1.0, 2), (explore, 0.0, 0)):
                self.assertEqual(store.train_episode_count(spec), 2)
                self.assertEqual(len(store.recent_summaries(opponent_spec=spec, limit=1)), 1)
                means = store.aggregate_opponent_features(window=1, opponent_spec=spec)["means"]
                self.assertEqual(means["opponent_fire_rate"], fire_rate)
                self.assertEqual(store.aggregate_friendly_casualties(opponent_spec=spec)["ally_deaths_mean"], deaths)
                self.assertEqual(rt.opponent_profiles_by_spec[spec].feature_summary["means"], means)

            attack_vector = rt.current_opponent_profile_vector(attack)
            explore_vector = rt.current_opponent_profile_vector(explore)
            attack_weights = rt.current_shaping_weights(attack)
            explore_weights = rt.current_shaping_weights(explore)
            self.assertNotEqual(attack_vector, explore_vector)
            self.assertNotEqual(attack_weights, explore_weights)
            self.assertGreater(explore_weights[1], attack_weights[1])
            self.assertEqual(rt.current_shaping_weights("rule:unseen"), rt.current_shaping_weights())

            for env_id, spec, weights in ((0, attack, attack_weights), (2, explore, explore_weights)):
                self.assertAlmostEqual(step(env_id, *begin(rt, env_id, spec, spec)), args.gamma * weights[1])
                rt.finish_episode(env_id, {})
                self.assertEqual(rt._last_profile_refresh_ep_by_spec[spec], 2)

                self.assertEqual(step(env_id, *begin(rt, env_id, spec, spec, test_mode=True)), 0.0)
                rt.finish_episode(env_id, {})
                self.assertEqual(store.train_episode_count(spec), 3)
                self.assertEqual(rt._last_profile_refresh_ep_by_spec[spec], 2)

            self.assertIsNotNone(store.aggregate_feature_shift(window=1))
            self.assertIsNone(store.aggregate_feature_shift(window=1, opponent_spec=attack))

            parallel = ParallelRunner.__new__(ParallelRunner)
            parallel.args, parallel.card_runtime = args, rt
            parallel.scheme = {"opp_profile": {}, "opp_label_mask": {}}
            parallel._active_opponent_specs = {0: attack, 1: explore, 2: explore}
            self.assertEqual(parallel._opponent_batch_fields([2, 0])["opp_profile"], [explore_vector, attack_vector])
            self.assertEqual(parallel._opponent_batch_fields([2])["opp_style_label"], [(2,)])
            self.assertEqual(parallel._opponent_batch_fields(2)["opp_profile"], [attack_vector, explore_vector])

            runner = EpisodeRunner.__new__(EpisodeRunner)
            runner.args, runner.card_runtime = args, rt
            runner.batch = SimpleNamespace(scheme=parallel.scheme)
            runner._active_opponent_spec = explore
            self.assertEqual(runner._opponent_batch_fields()["opp_profile"], [explore_vector])

            old_snapshot, new_snapshot = "policy:/tmp/old", "policy:/tmp/new"
            for _ in range(2):
                step(0, *begin(rt, 0, old_snapshot, explore))
                rt.finish_episode(0, {})
            step(0, *begin(rt, 0, new_snapshot, attack))
            rt.finish_episode(0, {})
            self.assertEqual(store.train_episode_count(old_snapshot), 2)
            self.assertEqual(store.train_episode_count(new_snapshot), 1)
            self.assertNotIn(new_snapshot, rt.opponent_profiles_by_spec)
            self.assertEqual(rt.current_opponent_profile_vector(new_snapshot), explore_vector)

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
        def fake_match(task):
            return dict(task, games=1, red_wins=0, red_losses=0, draws=1)

        with tempfile.TemporaryDirectory() as tmpdir:
            run_dir = os.path.join(tmpdir, "baseline_seed42_3v3_test")
            best_dir = os.path.join(run_dir, "best")
            os.makedirs(best_dir)
            agent_file = os.path.join(best_dir, "agent.th")
            with open(agent_file, "wb"), open(
                os.path.join(best_dir, "best_meta.json"), "w", encoding="utf-8"
            ) as meta:
                json.dump({"t_env": 123}, meta)
            policy = crossplay.auto_discover_competitors(
                "3v3", tmpdir, include_rules=False, prefer_best=True
            )[0]
            self.assertEqual(policy["checkpoint_step"], 123)
            manifest = [
                {"name": "anchor", "spec": " rule:attack "},
                {"name": "checkpoint", "spec": policy["spec"] + "?eps=0.1", "group": "baseline"},
                {"name": "override", "spec": "rule:explore", "kind": "policy", "group": "baseline"},
            ]
            with patch.object(crossplay, "_match_task_worker", side_effect=fake_match):
                report = crossplay.run_tournament(
                    manifest, workers=1, n_boot=2, include_selfplay=False
                )
            actual = report["competitors"][1]
            self.assertEqual(actual["resolved_checkpoint"], os.path.realpath(agent_file))
            self.assertEqual(actual["checkpoint_step"], 123)
            self.assertEqual(actual["effective_epsilon"], 0.1)
        rows = {row["name"]: row for row in report["leaderboard"]}
        self.assertEqual(rows["anchor"]["kind"], "rule")
        self.assertIsNone(rows["anchor"]["mean_score_vs_rules"])
        for name in ("checkpoint", "override"):
            self.assertEqual(rows[name]["kind"], "policy")
            self.assertEqual(rows[name]["mean_score_vs_rules"], 0.5)
        self.assertEqual(report["by_group"]["baseline"]["n_members"], 2)
        self.assertEqual(report["group_score_matrix"]["score_rate"], [[None, 0.5], [0.5, None]])

    def test_t3_opponent_pool_strict_holdout(self):
        pool = OpponentPool({
            "protocol": "p1",
            "rules": ["attack", "random_attack"],
            "warmup_rules": ["attack", "still"],
            "holdout_rules": "rule:attack",
            "warmup_episodes": 1,
        })
        self.assertEqual(pool.rules, ["rule:random_attack"])
        self.assertEqual(pool.warmup_rules, ["rule:still"])
        self.assertEqual(pool.current_p1_spec(0), "rule:still")
        self.assertEqual(pool.current_p1_spec(1), "rule:random_attack")
        with self.assertRaisesRegex(ValueError, "after applying holdout_rules"):
            OpponentPool({"rules": ["attack"], "holdout_rules": ["rule:attack"]})

    def test_t3_multi_opponent_test_eval_and_best_checkpoint(self):
        specs = ["rule:attack", "rule:random_attack", "rule:explore"]
        for runner_type, batch_size in ((EpisodeRunner, 1), (ParallelRunner, 8)):
            with self.subTest(runner=runner_type.__name__):
                runner = runner_type.__new__(runner_type)
                runner.set_opponent_pool(None, test_opponent_specs=",".join(specs))
                runner.logger = Mock()
                runner.args = SimpleNamespace(common_reward=True)
                runner.t_env = 100
                runner.card_runtime = None
                returns = []
                for _ in range(48 // batch_size):
                    for spec in runner._next_test_specs(batch_size):
                        won = int(spec == specs[0])
                        runner._record_test_opponent(spec, {"battle_won": won}, won)
                        returns.append(won)
                runner._log(returns, {"n_episodes": 48, "battle_won": 16}, "test_")
                self.assertEqual(runner._test_ep_cursor, 0)
                self.assertEqual(runner.last_test_summary["battle_won_mean"], 1 / 3)
                for spec, result in runner.last_test_summary["by_opponent"].items():
                    self.assertEqual(result["games"], 16)
                    label = spec.replace(":", "_")
                    runner.logger.log_stat.assert_any_call(f"test_wr_{label}", result["win_rate"], 100)
        self.assertEqual(parse_opponent_spec("policy:/tmp/m@best")["step"], "best")
        with tempfile.TemporaryDirectory() as tmpdir:
            with self.assertRaisesRegex(FileNotFoundError, "Best policy checkpoint"):
                resolve_agent_checkpoint_file(tmpdir, "best")
            os.mkdir(os.path.join(tmpdir, "best"))
            agent_file = os.path.join(tmpdir, "best", "agent.th")
            with open(agent_file, "wb"):
                pass
            self.assertEqual(resolve_agent_checkpoint_file(tmpdir, "best"), agent_file)

    def test_t3_suite_summary_merge_and_single_seed_ci_null(self):
        jobs, _ = suite.build_preset_jobs("thesis_main", seeds=[43, 44], fixed_weights="0.1,0.2,0.3,0.4")
        self.assertEqual(len(jobs), 16)
        self.assertIn("B3_Finetuned-OA-QMIX", {job["method"] for job in jobs})
        fixed = next(job for job in jobs if job["method"] == "A_fixed")
        self.assertIn("pbrs.fixed_weights=[0.1,0.2,0.3,0.4]", fixed["extra"])
        self.assertIn("A_zero_pbrs_mixw", {job["method"] for job in jobs})
        with tempfile.TemporaryDirectory() as tmpdir, patch.object(suite, "SACRED_ROOT", tmpdir):
            old_name = fixed["sacred_name"].rsplit("_s", 1)[0] + "_s42"
            run_dir = os.path.join(tmpdir, old_name, "5v5", "1")
            os.makedirs(run_dir)
            with open(os.path.join(run_dir, "metrics.json"), "w", encoding="utf-8") as fh:
                json.dump({"test_battle_won_mean": {"steps": [50], "values": [0.5]}}, fh)
            os.mkdir(os.path.join(run_dir, "..", "2"))
            discovered = [job for job in suite.discover_summary_jobs(jobs) if job["method"] == "A_fixed"]
            self.assertEqual([job["seed"] for job in discovered], [42, 43, 44])
            old = discovered[0]
            metrics = suite.extract_run_metrics(old["sacred_name"], "5v5")
            self.assertEqual(metrics["run_id"], "1")
            stats = suite.aggregate_by_method([dict(metrics, method="A_fixed", seed=42)])
            self.assertIsNone(stats["A_fixed"]["peak_wr"]["std"])
            self.assertIsNone(stats["A_fixed"]["peak_wr"]["ci95"])

    def test_t3_new_combat_rule_opponents_behavior_and_separation(self):
        base = Mock()
        with self.assertRaisesRegex(ValueError, "Unsupported MaCA rule_set"):
            create_rule_opponent(base, "unknown")
        self.assertIs(create_rule_opponent(base, "random_attack", 42), base.return_value)
        base.assert_called_once_with(rule_set="random_attack", seed=42)

        opponents = ("rule:focus_fire", "rule:kiting")
        probe = e4.collect_rollouts(map_name="5v5", episodes=6)
        rows = probe["opponents"]
        focus, kite = (rows[spec]["feature_summary"]["means"] for spec in opponents)
        self.assertGreater(focus["opponent_fire_rate"], 0)
        self.assertGreaterEqual(kite["opponent_fire_rate"], 0.015)
        self.assertGreater(rows["rule:kiting"]["casualty_summary"]["ally_deaths_mean"], 0)
        self.assertLess(kite["focus_fire_rate"], 0.25)
        self.assertGreater(focus["focus_fire_rate"], kite["focus_fire_rate"])
        self.assertGreaterEqual(kite["engage_distance_proxy"] - focus["engage_distance_proxy"], 0.10)
        self.assertGreaterEqual(kite["engage_distance_proxy"], 0.38)
        for spec in e4.DEFAULT_OPPONENTS:
            if spec != "rule:kiting":
                self.assertGreater(kite["engage_distance_proxy"],
                                   rows[spec]["feature_summary"]["means"]["engage_distance_proxy"])

        for spec in opponents:
            with self.subTest(spec=spec):
                env = MaCAWrapper(map_name="2_10_vs_2_10", opponent_spec=spec, seed=42)
                try:
                    red = e6.RedController(env, None, 0.0, 42)
                    e6.reset_rollout(env, red, 42)
                    self.assertEqual(env.n_enemy_detectors, 2)
                    for step in range(1, 5):
                        env.step(red.actions(step))
                    agent = env._opponent_agent
                    obs = env._opponent_obs_builder.obs_construct(env._side2_raw)
                    self.assertEqual(agent.get_action(obs, 40)[0], [
                        {"course": 270, "r_iswork": True, "r_fre_point": 1},
                    ] * 2)
                finally:
                    env.close()

    def test_t3_kiting_retreat_persists_without_radar_contact(self):
        env = MaCAWrapper(map_name="3v3", opponent_spec="rule:kiting", seed=42)
        try:
            agent = env._opponent_agent
            unit = {"alive": True, "pos_x": 420, "pos_y": 300,
                    "l_missile_left": 1, "s_missile_left": 1,
                    "target_list": [{"id": 1, "distance": 119, "angle": 180}]}
            obs = {0: unit, 1: {"alive": False}, 2: {"alive": False}}
            shot = agent.get_action(obs, 1)[1][0]
            self.assertEqual((shot["hit_target"], shot["missile_type"], shot["course"]), (1, 1, 20))
            self.assertEqual(agent._home_x[0], env.size_x)
            unit.pop("target_list")
            self.assertEqual(agent.get_action(obs, 18)[1][0]["course"], 20)
            self.assertNotEqual(agent.get_action(obs, 19)[1][0]["course"], 20)
            agent.reset()
            self.assertEqual((agent._retreat_until, agent._retreat_heading, agent._home_x), ({}, {}, {}))
        finally:
            env.close()

    def test_t3_default_pool_and_crossplay_combat_anchors(self):
        self.assertEqual(DEFAULT_P1_RULES, ["rule:attack", "rule:focus_fire", "rule:kiting"])
        with tempfile.TemporaryDirectory() as tmpdir:
            anchors = crossplay.auto_discover_competitors("3v3", tmpdir)
        self.assertEqual([row["spec"] for row in anchors], DEFAULT_P1_RULES + ["rule:random_attack"])
        report = crossplay.run_tournament(
            anchors[1:3], map_name="3v3", episodes_per_side=1, seed=42, workers=1, n_boot=5,
        )
        self.assertAlmostEqual(sum(report["ratings"]["nash_equilibrium"]), 1.0)

    def test_t3_main_presets_parse_with_sacred(self):
        from sacred.arg_parser import get_config_updates

        for preset in ("thesis_main", "e2_core", "e3_ablation"):
            for map_name, protocol, interval in (("5v5", "p1", 256), ("2_10_vs_2_10", "p1", 128),
                                                  ("5v5", "p2", None)):
                jobs, _ = suite.build_preset_jobs(preset, map_name=map_name, protocol=protocol)
                for job in jobs:
                    cfg, names = get_config_updates(job["extra"])
                    self.assertFalse(names)
                    pool = cfg["opponent_pool"]
                    self.assertEqual(pool["test_opponent_spec"], "rule:attack")
                    self.assertEqual(pool["test_opponent_specs"].split(","), DEFAULT_P1_RULES)
                    self.assertEqual(pool.get("switch_interval"), interval)
                    if job["uses_llm"]:
                        profile = cfg["card"]["opponent"]["profile"]
                        self.assertTrue(profile["per_opponent"])
                        self.assertEqual([profile[f"{key}_episodes"] for key in ("min", "refresh", "window")],
                                         [32, 64, 64])

    def test_t3_e6_and_e4_offline_smoke(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            manifest = os.path.join(tmpdir, "manifest.json")
            e6_out = os.path.join(tmpdir, "e6.json")
            e4_out = os.path.join(tmpdir, "e4.json")
            with open(manifest, "w", encoding="utf-8") as fh:
                json.dump([{"name": "baseline", "group": "scripted", "spec": "rule:attack"}], fh)
            result = e6.main(["--manifest", manifest, "--map", "3v3", "--episodes", "2",
                              "--workers", "1", "--mid-switch-step", "20",
                              "--extra-opponents", "rule:still", "--out-json", e6_out])
            with open(e6_out, encoding="utf-8") as fh:
                self.assertEqual(result, json.load(fh))
            rows = {row["scenario"]: row for row in result["results"]}
            self.assertEqual(len(rows), 7)
            self.assertIn("unseen_random_attack", rows)
            for key in ("switch_focus_to_kiting", "switch_kiting_to_focus"):
                self.assertEqual(rows[key]["switched_episodes"], 2)
                self.assertIsNone(rows[key]["checkpoint_step"])
            group = result["by_group"]["scripted"]
            self.assertEqual(set(group["scenarios"]), set(rows))
            self.assertAlmostEqual(group["overall"]["score_rate_mean"],
                                   np.mean([row["score_rate"] for row in rows.values()]))

            with patch("llm_marl.runtime.load_llm_config", side_effect=AssertionError("offline")):
                report = e4.main(["--offline-rollout-only", "--map", "3v3", "--episodes", "2",
                                  "--out-json", e4_out])
            with open(e4_out, encoding="utf-8") as fh:
                self.assertEqual(report, json.load(fh))
            self.assertEqual(report["mode"], "offline_rollout_only")
            self.assertEqual(set(report["rollout"]["opponents"]), set(e4.DEFAULT_OPPONENTS))
            for row in report["rollout"]["opponents"].values():
                self.assertEqual(row["feature_summary"]["episodes"], 2)
                self.assertEqual(set(row["feature_summary"]["means"]), set(FEATURE_KEYS))
                self.assertEqual(row["casualty_summary"]["episodes"], 2)
                self.assertAlmostEqual(sum(row["rule_weights"]), 1.0)

    def test_t3_heuristic_distance_scale_calibration(self):
        generator = OpponentProfileGenerator(mode="heuristic")
        for distance, fire, focus, expected in (
            (0.397, 0.017, 0.0, "evasive_kiting"),
            (0.324, 0.0151, 0.0, "scattered_target_switching"),
            (0.260, 0.03, 0.08, "scattered_target_switching"),
            (0.410, 0.20, 0.72, "aggressive_focus_fire"),
        ):
            with self.subTest(distance=distance, fire=fire):
                features = {"episodes": 16, "means": {
                    "engage_distance_proxy": distance, "opponent_fire_rate": fire,
                    "focus_fire_rate": focus, "target_switch_rate": 0.889 if focus < 0.1 else 0.2,
                }}
                self.assertEqual(generator.build(features, []).opponent_style, expected)

    def test_t3_e4_mocked_blind_calls_and_weight_anova(self):
        focus, kite = "rule:focus_fire", "rule:kiting"
        probe = {
            "env_descriptor": {"map_name": "3v3", "n_agents": 3, "n_enemies": 3,
                               "episode_limit": 200, "opponent_spec": focus},
            "opponents": {spec: {
                "feature_summary": {"episodes": 4, "means": {"focus_fire_rate": rate}, "spec": spec},
                "casualty_summary": {"episodes": 4},
            } for spec, rate in ((focus, 0.9), (kite, 0.1))},
        }

        def fake_completion(system, user):
            self.assertEqual(e4._identity_leaks(focus, system, user), [])
            self.assertNotIn("Heuristic draft", user)
            self.assertIn('Previous shaping_weights: [0.25,0.25,0.25,0.25]', user)
            aggressive = '"focus_fire_rate":0.9' in user
            payload = {
                "opponent_style": "aggressive_focus_fire" if aggressive else "evasive_kiting",
                "behavior_vector": [0.5] * 8, "counter_strategy": "avoid concentration",
                "confidence": 0.9, "profile_version": "magpie-profile-v1",
                "shaping_weights": [0.25, 0.15, 0.45, 0.15] if aggressive else [0.3, 0.4, 0.15, 0.15],
            }
            return SimpleNamespace(content=json.dumps(payload), raw_json={},
                                   latency_seconds=0.1, token_usage={"total_tokens": 100})

        cfg = SimpleNamespace(model="fake", provider="mock")
        with patch("llm_marl.runtime.load_llm_config", return_value=cfg), \
             patch("llm_marl.runtime.OpenAICompatibleLLMClient") as client:
            client.return_value.complete_json.side_effect = fake_completion
            report = e4.run_blind_probe(probe, repeats=3, seed=42)
            again = e4.run_blind_probe(probe, repeats=3, seed=42)
            self.assertEqual(report["calls"], again["calls"])
            with patch.object(CardRuntime, "_opponent_profile_prompt", return_value="opponent_spec: rule:kiting"):
                blocked = e4.run_blind_probe(probe, repeats=1)
            self.assertEqual(client.return_value.complete_json.call_count, 12)

            def diagnostic_completion(system, user):
                response = fake_completion(system, user)
                payload = json.loads(response.content)
                if payload["opponent_style"] == "aggressive_focus_fire":
                    payload["shaping_weights"] = [0.25, 0.15, 0.45, 0.14]  # sum 0.99
                else:
                    payload["behavior_vector"][0] = 1.01
                response.content = json.dumps(payload)
                return response

            client.return_value.complete_json.side_effect = diagnostic_completion
            diagnostics = e4.run_blind_probe(probe, repeats=1)
        by_spec = {row["opponent"]: row for row in diagnostics["calls"]}
        self.assertEqual(diagnostics["integrity"]["weight_projected_count"], 1)
        self.assertEqual(diagnostics["integrity"]["out_of_range_count"], 1)
        self.assertEqual(by_spec[focus]["weight_status"], "projected")
        self.assertFalse(by_spec[focus]["out_of_range"])
        self.assertEqual(by_spec[kite]["weight_status"], "ok")
        self.assertTrue(by_spec[kite]["out_of_range"])
        self.assertTrue(e4._out_of_range({"confidence": float("nan")}))
        self.assertTrue(e4._out_of_range({"behavior_vector": [float("inf")]}))
        self.assertTrue(e4._out_of_range({"confidence": -0.01}))
        self.assertEqual(blocked["integrity"]["identity_leak_count"], 2)
        self.assertEqual(blocked["integrity"]["fallback_calls"], 2)
        self.assertEqual(report["integrity"], dict(total_calls=6, ok_calls=6, fallback_calls=0,
                         identity_leak_count=0, low_hp_count=0, out_of_range_count=0,
                         weight_projected_count=0, mean_tokens=100.0))
        self.assertEqual(report["style_confusion"][kite], {"evasive_kiting": 3})
        self.assertAlmostEqual(report["weight_anova"]["overall_r2"], 1.0)
        self.assertAlmostEqual(report["weight_anova"]["w3_evasion_diff"], 0.30)
        self.assertAlmostEqual(report["weight_anova"]["w2_range_diff"], 0.25)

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
                    "test_nepisode=6",
                    "opponent_pool.test_opponent_specs=rule:attack,rule:random_attack,rule:explore",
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
                run_dir = os.path.dirname(saved_paths[-1])
                with open(os.path.join(run_dir, "best", "best_meta.json"), encoding="utf-8") as fh:
                    best = json.load(fh)
                self.assertEqual(
                    {spec: row["games"] for spec, row in best["by_opponent"].items()},
                    {"rule:attack": 2, "rule:random_attack": 2, "rule:explore": 2},
                )
                if cfg_name == "Finetuned-LPS-OA-QMIX":
                    evaluation = subprocess.run(
                        cmd + [f"checkpoint_path={run_dir}", "load_step=best", "evaluate=True"],
                        cwd=EPYMARL_ROOT, env=env, capture_output=True, text=True,
                    )
                    output = evaluation.stdout + evaluation.stderr
                    self.assertEqual(evaluation.returncode, 0, output)
                    self.assertIn(f"Loading model from {os.path.join(run_dir, 'best')}", output)


if __name__ == "__main__":
    unittest.main()
