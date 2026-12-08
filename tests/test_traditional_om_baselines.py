import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import torch as th

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from components.episode_buffer import EpisodeBatch
from components.transforms import OneHot
from controllers.n_controller import NMAC
from envs.maca_policy_opponent import PolicyOpponent
from envs.maca_wrapper import MaCAWrapper
from learners.nq_learner import NQLearner
from modules.critics.traditional_om import (
    DPIQNPolicyInferenceHead,
    LIAMEncoder,
    LIAMOpponentModel,
    extract_maca_enemy_targets,
)


def make_batch_and_args(**overrides):
    args = SimpleNamespace(
        n_agents=2, n_actions=4, state_shape=41, use_cuda=False,
        action_selector="epsilon_greedy", epsilon_start=1.0, epsilon_finish=0.05,
        epsilon_anneal_time=1000, agent="n_rnn", agent_output_type="q",
        obs_last_action=True, obs_agent_id=True, rnn_hidden_dim=16,
        common_reward=True, mixer="qmix", mixing_embed_dim=8, hypernet_embed=16,
        hypernet_layers=2, lr=0.001, gamma=0.99, grad_norm_clip=10,
        learner_log_interval=1,
    )
    vars(args).update(overrides)
    obs_dim, b, t = 5, 2, 4
    groups = {"agents": args.n_agents}
    scheme = {
        "state": {"vshape": args.state_shape},
        "obs": {"vshape": obs_dim, "group": "agents"},
        "actions": {"vshape": (1,), "group": "agents", "dtype": th.long},
        "avail_actions": {"vshape": (args.n_actions,), "group": "agents", "dtype": th.int},
        "reward": {"vshape": (1,)},
        "terminated": {"vshape": (1,), "dtype": th.uint8},
    }
    batch = EpisodeBatch(
        scheme, groups, b, t, preprocess={"actions": ("actions_onehot", [OneHot(args.n_actions)])}
    )
    states = th.rand(b, t, args.state_shape)
    states[..., 20:-1:10] = 1.0  # Both enemies remain alive in this batch.
    batch.update({
        "state": states,
        "obs": th.randn(b, t, args.n_agents, obs_dim),
        "actions": th.randint(args.n_actions, (b, t, args.n_agents, 1)),
        "avail_actions": th.ones(b, t, args.n_agents, args.n_actions, dtype=th.int),
        "reward": th.randn(b, t, 1),
    })
    return batch, args


def make_learner(batch, args):
    return NQLearner(NMAC(batch.scheme, batch.groups, args), batch.scheme, Mock(), args)


class TraditionalOMTest(unittest.TestCase):
    def setUp(self):
        self.enterContext(th.random.fork_rng(devices=[]))
        th.random.default_generator.manual_seed(42)

    def test_extract_targets_and_mask_death(self):
        states = th.full((1, 3, 31), 0.9)
        states[0, :, 10:20] = th.tensor([
            [1, .2, .3, 1, 0, 1, 1, 1, 1, 0],
            [1, .4, .5, 0, 1, 1, 1, .5, 1, 0],
            [0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        ])
        states[0, :, 20:30] = th.tensor([1, 0, 0, -1, 0, 0, 0, .5, .5, 0])
        states[0, 2, 28] = .25
        targets = extract_maca_enemy_targets(states, n_agents=1, n_enemies=2)
        th.testing.assert_close(targets["state_target"], th.tensor([[
            [1, .2, .3, 1, 0, 1, 1, 1, 0, 0, -1, 0, .5, .5],
            [1, .4, .5, 0, 1, .5, 1, 1, 0, 0, -1, 0, .5, .5],
        ]]))
        th.testing.assert_close(targets["action_target"], th.tensor([[
            [0., 1, 1, 0, -1, 0, 0, 0], [0., 0, 0, 0, -1, 0, 0, 1],
        ]]))
        th.testing.assert_close(targets["action_mask"], th.tensor([[
            [1., 1, 1, 1, 1, 1, 1, 1], [0., 0, 0, 0, 1, 1, 1, 1],
        ]]))
        for invalid in (states[..., :-1], states[:, :1], states.squeeze(0)):
            with self.assertRaises(ValueError):
                extract_maca_enemy_targets(invalid, n_agents=1, n_enemies=2)

    def test_extract_target_shapes_across_team_sizes(self):
        for n_agents, n_enemies in ((3, 3), (12, 12), (3, 12)):
            with self.subTest(n_agents=n_agents, n_enemies=n_enemies):
                states = th.zeros(2, 4, (n_agents + n_enemies) * 10 + 1)
                states[..., -11] = 1.0  # Mark just the last enemy alive.
                targets = extract_maca_enemy_targets(states, n_agents, n_enemies)
                self.assertEqual(targets["state_target"].shape, (2, 3, n_enemies * 7))
                for key in ("action_target", "action_mask"):
                    self.assertEqual(targets[key].shape, (2, 3, n_enemies * 4))
                expected_mask = th.zeros(2, 3, n_enemies * 4)
                expected_mask[..., -4:] = 1.0
                th.testing.assert_close(targets["action_mask"], expected_mask, rtol=0, atol=0)

    def test_liam_encoder_uses_only_previous_actions(self):
        encoder = LIAMEncoder(obs_dim=5, n_actions=4)
        obs = th.randn(2, 5, 3, 5)
        actions = th.nn.functional.one_hot(th.zeros(2, 5, 3, dtype=th.long), 4).float()
        with th.no_grad():
            z = encoder(obs, actions)
            self.assertEqual(z.shape, (2, 5, 8))
            self.assertTrue(((z > 0) & (z < 1)).all())
            for t in (0, 2, 4):
                changed = actions.clone()
                changed[:, t] = changed[:, t].roll(1, dims=-1)
                z_changed = encoder(obs, changed)
                self.assertTrue(((z_changed > 0) & (z_changed < 1)).all())
                th.testing.assert_close(z[:, :t + 1], z_changed[:, :t + 1], rtol=0, atol=0)
                if t < 4:
                    self.assertFalse(th.allclose(z[:, t + 1:], z_changed[:, t + 1:]))

    def test_liam_reconstruction_normalizes_over_valid_features(self):
        model = LIAMOpponentModel(obs_dim=5, n_actions=4, n_enemies=2)
        with th.no_grad():
            for param in model.parameters():
                param.zero_()
        mask = th.tensor([[[1.], [0.]]])
        action_mask = th.zeros(1, 2, 8)
        action_mask[:, 0, :4] = 1
        targets = {
            "state_target": th.tensor([2., 5.]).reshape(1, 2, 1).expand(-1, -1, 14),
            "action_target": th.full((1, 2, 8), 9.),
            "action_mask": action_mask,
        }
        targets["action_target"][:, 0, :4] = 3
        _, metrics = model.compute_recon_loss(th.zeros(1, 2, 8), targets, mask)
        self.assertEqual(metrics, {"liam_recon_loss": 13., "liam_state_loss": 4., "liam_action_loss": 9.})
        targets["action_mask"].zero_()
        loss, metrics = model.compute_recon_loss(th.zeros(1, 2, 8), targets, mask)
        loss.backward()
        self.assertEqual(metrics["liam_action_loss"], 0.)
        self.assertEqual(model.action_head.weight.grad.count_nonzero().item(), 0)

    def test_dpiqn_masks_dead_agents_and_falls_back_if_no_liveness(self):
        head = DPIQNPolicyInferenceHead(input_dim=1, hidden_dim=1, action_target_dim=4)
        with th.no_grad():
            for param in head.parameters():
                param.fill_(0 if param.ndim == 1 else 1)
        hidden = th.tensor([[[[2.], [3.]], [[4.], [5.]]]])
        targets = {
            "action_target": th.zeros(1, 2, 4),
            "action_mask": th.tensor([[[1., 1, 1, 1], [0, 0, 0, 0]]]),
        }
        step_mask = th.ones(1, 2, 1)
        avail = th.ones(1, 3, 2, 2, dtype=th.int)
        avail[:, :, 1, 1] = 0  # Agent 1 has only no-op.
        loss, _ = head.compute_aux_loss(hidden, targets, step_mask, avail)
        self.assertEqual(loss.item(), 4.)
        avail[..., 1] = 0
        for avail_actions in (avail, None):
            loss, _ = head.compute_aux_loss(hidden, targets, step_mask, avail_actions)
            self.assertEqual(loss.item(), 6.5)
        loss, _ = head.compute_aux_loss(hidden, targets, th.zeros_like(step_mask), avail)
        self.assertEqual(loss.item(), 0.)

    def test_liam_rejects_card_opponent_profiles(self):
        with self.assertRaisesRegex(ValueError, "liam_om_enabled.*card.opponent.enabled"):
            NQLearner(
                Mock(parameters=lambda: []), {}, Mock(), SimpleNamespace(
                    n_agents=2, use_cuda=False, liam_om_enabled=True,
                    card={"opponent": {"enabled": True}},
                ),
            )

    def test_liam_detach_blocks_td_only_encoder_gradients(self):
        for detach in (True, False):
            with self.subTest(detach=detach):
                batch, args = make_batch_and_args(
                    mixer="oa_qmix", liam_om_enabled=True, liam_detach_z=detach,
                )
                learner = make_learner(batch, args)
                # Keep the real TD forward and backward, removing only reconstruction.
                with patch.object(
                    learner.liam_om, "compute_recon_loss", return_value=(th.tensor(0.), {}),
                ):
                    learner.train(batch, t_env=1, episode_num=1)
                td_grad = learner.mac.agent.fc2.weight.grad
                self.assertIsNotNone(td_grad)
                self.assertGreater(td_grad.count_nonzero().item(), 0)
                grads = [p.grad for p in learner.liam_om.encoder.parameters()]
                nonzero = any(g is not None and g.count_nonzero().item() for g in grads)
                self.assertEqual(nonzero, not detach)

    def assert_module_state_equal(self, a, b):
        th.testing.assert_close(a.state_dict(), b.state_dict(), rtol=0, atol=0)

    def assert_checkpoint_roundtrip(self, learner, batch, args, attr, filename):
        learner._update_targets()
        with tempfile.TemporaryDirectory() as directory:
            learner.save_models(directory)
            self.assertTrue((Path(directory) / filename).is_file())
            restored = make_learner(batch, args)
            restored.load_models(directory)
        self.assert_module_state_equal(learner.mac.agent, restored.mac.agent)
        self.assert_module_state_equal(learner.mixer, restored.mixer)
        self.assert_module_state_equal(getattr(learner, attr), getattr(restored, attr))
        if restored.liam_om is not None:
            self.assert_module_state_equal(restored.liam_om.encoder, restored.target_liam_encoder)
        # A second update with identical targets also verifies optimizer state restoration.
        for instance in (learner, restored):
            instance.train(batch, t_env=2, episode_num=2)
        self.assert_module_state_equal(learner.mac.agent, restored.mac.agent)
        self.assert_module_state_equal(getattr(learner, attr), getattr(restored, attr))

    def test_liam_learner_detach_target_sync_and_checkpoint(self):
        batch, args = make_batch_and_args(
            mixer="oa_qmix", liam_om_enabled=True, liam_detach_z=True, q_lambda=True
        )
        learner = make_learner(batch, args)
        self.assertEqual(learner.mixer.critic_input_dim, args.state_shape + 8)
        encoder_before = learner.liam_om.encoder.fc.weight.detach().clone()
        decoder_before = learner.liam_om.decoder[0].weight.detach().clone()
        with th.no_grad():
            learner.target_liam_encoder.project.bias.add_(1.)
            target_profile = learner.target_liam_encoder(batch["obs"], batch["actions_onehot"])
        seen_online, seen_target = [], []
        with (
            learner.mixer.register_forward_pre_hook(lambda _, inputs: seen_online.append(inputs[2])),
            learner.target_mixer.register_forward_pre_hook(lambda _, inputs: seen_target.append(inputs[2])),
        ):
            learner.train(batch, t_env=1, episode_num=1)
        self.assertEqual(len(seen_online), 1)
        self.assertFalse(seen_online[0].requires_grad)
        self.assertEqual(len(seen_target), 2)  # Greedy and Q(lambda) target passes.
        for profile in seen_target:
            self.assertFalse(profile.requires_grad)
            th.testing.assert_close(profile, target_profile)
        self.assertFalse(th.equal(encoder_before, learner.liam_om.encoder.fc.weight))
        self.assertFalse(th.equal(decoder_before, learner.liam_om.decoder[0].weight))
        self.assertFalse(th.equal(learner.liam_om.encoder.fc.weight, learner.target_liam_encoder.fc.weight))
        learner._update_targets()
        self.assert_module_state_equal(learner.liam_om.encoder, learner.target_liam_encoder)
        stats = {call.args[0]: call.args[1] for call in learner.logger.log_stat.call_args_list}
        for key in ("loss_td", "grad_norm", "liam_recon_loss", "liam_state_loss", "liam_action_loss"):
            self.assertTrue(math.isfinite(stats[key]), key)
        for name, param in learner.liam_om.named_parameters():
            self.assertTrue(th.isfinite(param).all().item(), name)
        self.assertGreater(stats["liam_recon_loss"], 0)
        self.assertAlmostEqual(stats["liam_recon_loss"], stats["liam_state_loss"] + stats["liam_action_loss"])
        self.assertAlmostEqual(stats["opp_profile_norm"], seen_online[0].norm(dim=-1).mean().item())
        self.assert_checkpoint_roundtrip(learner, batch, args, "liam_om", "liam_om.th")

    def test_dpiqn_learner_auxiliary_gradient_and_checkpoint(self):
        batch, args = make_batch_and_args(dpiqn_om_enabled=True)
        learner = make_learner(batch, args)
        agent = learner.mac.agent
        # Block TD gradients into the online agent; only the auxiliary loss can update it.
        with learner.mixer.register_forward_hook(lambda _, inputs, output: output * 0.):
            learner.train(batch, t_env=1, episode_num=1)
        for weight in (agent.fc1.weight, agent.rnn.weight_ih, agent.rnn.weight_hh):
            self.assertGreater(weight.grad.abs().sum().item(), 0.)
        self.assertEqual(agent.fc2.weight.grad.count_nonzero().item(), 0)
        stats = {call.args[0]: call.args[1] for call in learner.logger.log_stat.call_args_list}
        self.assertGreater(stats["dpiqn_aux_loss"], 0.)
        self.assert_checkpoint_roundtrip(learner, batch, args, "dpiqn_head", "dpiqn_head.th")

    def test_maca_5v5_train_and_load_agent_only(self):
        for name, metric, filename in (
            ("Finetuned-LIAM-QMIX", "liam_recon_loss", "liam_om.th"),
            ("Finetuned-DPIQN-QMIX", "dpiqn_aux_loss", "dpiqn_head.th"),
        ):
            with self.subTest(algorithm=name), tempfile.TemporaryDirectory() as directory:
                cmd = [
                    sys.executable, str(SRC / "main.py"), "--unobserved", f"--config={name}",
                    "--env-config=maca", "with", "env_args.map_name=5v5", "env_args.time_limit=30",
                    "t_max=300", "use_cuda=False", "save_model=True", "save_best_model=False",
                    "save_model_final_only=True", "batch_size_run=2", "batch_size=2", "buffer_size=4",
                    "test_nepisode=2", "log_interval=60", "learner_log_interval=60",
                    f"local_results_path={directory}", "seed=7",
                ]
                result = subprocess.run(
                    cmd, cwd=ROOT, env={**os.environ, "MAGPIE_SACRED_SAVE_GIT_INFO": "0"},
                    capture_output=True, text=True, timeout=120,
                )
                output = result.stdout + result.stderr
                self.assertEqual(result.returncode, 0, output)
                self.assertIn("Finished Training", output)
                self.assertIn(metric, output)
                (agent_file,) = (Path(directory) / "models").glob("*/*/agent.th")
                self.assertTrue(agent_file.with_name(filename).is_file())
                # Give PolicyOpponent only agent.th: no mixer, optimizer, or opponent model.
                actor_dir = Path(directory) / "actor_only"
                actor_dir.mkdir()
                isolated = actor_dir / "agent.th"
                isolated.write_bytes(agent_file.read_bytes())
                env = MaCAWrapper(map_name="5v5", seed=7)
                try:
                    env.reset()
                    policy = PolicyOpponent(
                        isolated, obs_size=env.get_obs_size(), n_agents=env.n_agents,
                        n_actions=env.get_total_actions(), epsilon=0.0, seed=7,
                    )
                    q_values = []
                    with policy.net.register_forward_hook(lambda _, inputs, out: q_values.append(out[0])):
                        for _ in range(2):
                            avail = env.get_avail_actions()
                            actions = policy.select_actions(env.get_obs(), avail)
                            self.assertEqual(len(actions), 5)
                            self.assertTrue(all(mask[action] for mask, action in zip(avail, actions)))
                            q = q_values.pop()
                            self.assertTrue(th.isfinite(q).all().item())
                            greedy = q.masked_fill(~th.as_tensor(avail, dtype=th.bool), -th.inf)
                            self.assertEqual(actions, greedy.argmax(dim=-1).tolist())
                            env.step(actions)
                finally:
                    env.close()


if __name__ == "__main__":
    unittest.main()
