import json
import os
import subprocess
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch as th

EPYMARL_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC_ROOT = os.path.join(EPYMARL_ROOT, "src")
if SRC_ROOT not in sys.path:
    sys.path.insert(0, SRC_ROOT)

from envs.maca_wrapper import MaCAWrapper
from llm_marl.llm_client import CardLLMError
from llm_marl.llm_config import load_llm_config
from llm_marl.opponent_features import OpponentFeatureExtractor
from llm_marl.opponent_profile import (
    BEHAVIOR_VECTOR_KEYS,
    OpponentProfileGenerator,
    OpponentProfileStore,
    normalize_opponent_style,
    style_label_for,
)
from llm_marl.runtime import CardRuntime
from modules.critics.opponent_aux import OpponentAuxHead, masked_aux_loss
from modules.mixers.oa_qmix import OAQMixer


class OAQMixIntegrationTest(unittest.TestCase):
    def test_oa_qmixer_forward_backward_2layer(self):
        args = SimpleNamespace(
            n_agents=3,
            state_shape=61,
            opp_profile_dim=8,
            mixing_embed_dim=32,
            hypernet_layers=2,
            hypernet_embed=64,
        )
        mixer = OAQMixer(args)
        self.assertEqual(mixer.critic_input_dim, 69)
        agent_qs = th.randn(4, 10, 3, requires_grad=True)
        states = th.randn(4, 10, 61)
        opp_profile = th.rand(4, 10, 8)
        q_tot = mixer(agent_qs, states, opp_profile)
        self.assertEqual(tuple(q_tot.shape), (4, 10, 1))
        q_tot.mean().backward()
        self.assertIsNotNone(agent_qs.grad)
        self.assertGreater(agent_qs.grad.abs().sum().item(), 0.0)

    def test_aux_head_masked_loss(self):
        head = OpponentAuxHead(input_dim=72, hidden_dim=32, style_classes=4, n_agents=5)
        agent_repr = th.randn(6, 64, requires_grad=True)
        opp_profile = th.rand(6, 8)
        outputs = head(agent_repr, opp_profile)
        labels = {
            "style": th.tensor([1, 2, 3, 0, 1, 2], dtype=th.long),
            "focus": th.zeros(6, dtype=th.long),
            "danger": th.zeros(6),
        }
        masks = {
            "style": th.ones(6, dtype=th.bool),
            "focus": th.zeros(6, dtype=th.bool),
            "danger": th.zeros(6, dtype=th.bool),
        }
        loss, metrics = masked_aux_loss(outputs, labels, masks)
        loss.backward()
        self.assertGreater(loss.item(), 0.0)
        self.assertGreater(metrics["opponent_aux_loss"], 0.0)
        self.assertIsNotNone(agent_repr.grad)

    def test_maca_card_context_and_feature_extraction_3v3_and_5v5(self):
        extractor = OpponentFeatureExtractor()
        for map_name, n_agents in (("3v3", 3), ("5v5", 5)):
            env = MaCAWrapper(map_name=map_name, seed=42)
            try:
                env.reset()
                desc = env.get_card_env_descriptor()
                self.assertEqual(desc["env_name"], "maca")
                self.assertEqual(desc["n_agents"], n_agents)
                with patch.object(env, "opponent_spec", "policy:/private/checkpoints/model.th"):
                    self.assertEqual(env.get_card_env_descriptor(), desc)
                self.assertEqual(set(desc), {
                    "env_name", "map_name", "reward_profile", "episode_limit",
                    "n_agents", "n_enemies", "n_actions",
                })

                prev_ctx = env.get_card_context()
                steps = []
                for step_i in range(60):
                    avail = env.get_avail_actions()
                    actions = [
                        next(i for i, flag in enumerate(av) if flag == 1)
                        for av in avail
                    ]
                    _, rew, term, trunc, info = env.step(actions)
                    curr_ctx = env.get_card_context()
                    steps.append(
                        {
                            "step_index": step_i,
                            "actions": actions,
                            "env_reward": rew,
                            "prev_context": prev_ctx,
                            "curr_context": curr_ctx,
                            "env_info": info,
                        }
                    )
                    prev_ctx = curr_ctx
                    if term or trunc:
                        break

                feats = extractor.extract_episode({"steps": steps})
                self.assertEqual(feats["diagnostics"], [])
                self.assertTrue(0.0 <= feats["engage_distance_proxy"] <= 1.0)
                self.assertTrue(0.0 <= feats["formation_spread_proxy"] <= 1.0)
                self.assertTrue(0.0 <= feats["focus_fire_rate"] <= 1.0)
            finally:
                env.close()

    def test_wrapper_keeps_inflight_targets_separate_and_ignores_friendly_spread(self):
        env = MaCAWrapper(map_name="3v3", seed=42)
        try:
            env.reset()
            refresh = env._refresh_raw_obs
            opponent_step = env._step_side2_opponent

            def refresh_with_inflight():
                refresh()
                env._side2_raw["joint_obs_dict"]["strike_list"] = [{"target_id": 2}]

            def no_launch():
                detector_actions, fighter_actions, _ = opponent_step()
                return detector_actions, fighter_actions, []

            with (
                patch.object(env, "_refresh_raw_obs", side_effect=refresh_with_inflight),
                patch.object(env, "_step_side2_opponent", side_effect=no_launch),
                patch.object(env, "get_potential", return_value=[0.0] * 4),
            ):
                env.step([0] * env.n_agents)
                for unit in env._side2_raw["fighter_obs_list"][1:]:
                    unit["alive"] = False
                ctx = env.get_card_context()
            self.assertEqual(ctx["opponent_targets"], [])
            self.assertEqual(ctx["opponent_inflight_targets"], [1])
            self.assertEqual(ctx["formation_spread"], 0.0)
            env.reset()
            self.assertEqual(env.get_card_context()["opponent_inflight_targets"], [])
        finally:
            env.close()

    def test_heuristic_profile_8d_vector(self):
        summary = {
            "episodes": 8,
            "means": {
                "focus_fire_rate": 0.72,
                "low_hp_chase_ratio": 0.35,
                "target_switch_rate": 0.25,
                "engage_distance_proxy": 0.41,
                "formation_spread_proxy": 0.18,
                "damage_burst_window_proxy": 1.0,
                "opponent_fire_rate": 0.2,
            },
            "diagnostics": [],
        }
        profile = OpponentProfileGenerator(vector_dim=8, mode="heuristic").build(
            summary, ["ep1"]
        )
        self.assertEqual(profile.opponent_style, "aggressive_focus_fire")
        self.assertEqual(len(profile.behavior_vector), 8)
        self.assertTrue(all(0.0 <= v <= 1.0 for v in profile.behavior_vector))
        self.assertEqual(profile.behavior_vector[:7], [0.72, 0.35, 0.25, 0.41, 0.18, 1.0, 0.2])
        self.assertAlmostEqual(profile.behavior_vector[7], 0.41 * 0.6)
        self.assertEqual(normalize_opponent_style("deathball", [0.4] * 8), "balanced")
        self.assertNotEqual(style_label_for("balanced"), style_label_for("unknown"))
        for index, expected in (
            (0, "aggressive_focus_fire"), (5, "aggressive_focus_fire"),
            (6, "aggressive_focus_fire"), (2, "scattered_target_switching"),
            (3, "evasive_kiting"), (7, "evasive_kiting"), (4, "balanced"),
        ):
            vector = [0.0] * 8
            vector[index] = 0.8
            self.assertEqual(normalize_opponent_style("unrecognized", vector), expected)

    def test_fit_vector_clips_and_rejects_invalid_values(self):
        gen = OpponentProfileGenerator()
        self.assertEqual(gen._fit_vector([1.0625, -0.2, "0.5"]), [1.0, 0.0, 0.5] + [0.0] * 5)
        for value in (float("nan"), float("inf"), float("-inf"), "invalid", None):
            with self.subTest(value=value), self.assertRaises(ValueError):
                gen._fit_vector([0.1] * 8 + [value])

    def test_opponent_features_use_friendly_losses_and_only_opponent_actions(self):
        def context(allies, enemies, **targets):
            return {
                "ally_health_total": allies, "enemy_health_total": enemies,
                "ally_health_fraction": allies / 5, "enemy_health_fraction": enemies / 5,
                "engage_distance": 1.2, "formation_spread": -0.1, **targets,
            }

        contexts = [
            context(5, 5),
            context(2, 5),
            context(2, 1),
            context(2, 1, opponent_targets=[0, 1], opponent_inflight_targets=[0, 0]),
            context(2, 1, opponent_inflight_targets=[0, 0]),
            context(2, 1, opponent_targets=[1]),
        ]
        steps = [
            {"prev_context": pre, "curr_context": post, "actions": [idx] * 5}
            for idx, (pre, post) in enumerate(zip(contexts, contexts[1:]))
        ]
        extractor = OpponentFeatureExtractor()
        feats = extractor.extract_episode({"steps": steps})
        self.assertEqual(feats["damage_burst_window_proxy"], 3 / 5)
        self.assertEqual(feats["low_hp_chase_ratio"], 4 / 5)
        self.assertEqual(feats["opponent_fire_rate"], 2 / 5)
        self.assertEqual(feats["focus_fire_rate"], 1 / 2)
        self.assertEqual(feats["target_switch_rate"], 1.0)
        self.assertEqual(feats["engage_distance_proxy"], 1.0)
        self.assertEqual(feats["formation_spread_proxy"], 0.0)

        legacy = extractor.extract_episode({"steps": steps[:2]})
        self.assertEqual(legacy["opponent_fire_rate"], 0.0)
        self.assertEqual(legacy["target_switch_rate"], 0.0)
        self.assertEqual(legacy["focus_fire_rate"], 0.0)

    def test_blind_llm_prompt_is_shared_by_both_weight_modes(self):
        checkpoint = "policy:/private/checkpoints/model.th"
        metadata = {
            "map_name": "3v3", "reward_profile": "sparse", "n_enemies": 3,
            "opponent_policy": "secret_policy", "opponent_spec": checkpoint,
        }
        context = {"opponent_spec": checkpoint, "ally_health_total": 3, "opponent_targets": [0]}
        response = SimpleNamespace(
            content=json.dumps({
                "opponent_style": "balanced", "behavior_vector": [0.25] * 8,
                "counter_strategy": "Maintain spacing", "confidence": 0.8,
                "profile_version": "magpie-profile-v1", "shaping_weights": [0.25] * 4,
            }),
            raw_json={}, token_usage={}, latency_seconds=0.0,
        )
        records = []
        with tempfile.TemporaryDirectory() as tmpdir:
            with patch("llm_marl.runtime.OpenAICompatibleLLMClient") as client:
                complete = client.return_value.complete_json
                complete.return_value = response
                for want_weights in (False, True):
                    args = SimpleNamespace(
                        local_results_path=tmpdir, unique_token=f"blind_{want_weights}",
                        card={"opponent": {"enabled": True, "profile": {
                            "enabled": True, "mode": "llm", "min_episodes": 1,
                            "validate_llm_on_init": False,
                        }}},
                        pbrs={"enabled": want_weights, "weights_source": "llm"},
                    )
                    rt = CardRuntime(args, None, {"n_agents": 3, "episode_limit": 200})
                    rt.llm_config = SimpleNamespace(model="mock", provider="mock")
                    rt.start_episode(0, metadata, context, False)
                    rt.compute_reward(0, 0, [0] * 3, 0.0, context, context, True, False, {})
                    rt.finish_episode(0, {})
                    system, prompt = complete.call_args.args
                    for identity in ("opponent_policy", "opponent_spec", "policy:", "model.th", "secret_policy"):
                        self.assertNotIn(identity, system + prompt)
                    for section in ("one-shot-kill", "Friendly combat summary", ", ".join(BEHAVIOR_VECTOR_KEYS)):
                        self.assertIn(section, prompt)
                    self.assertNotIn("Heuristic draft", prompt)
                    aux = rt.current_opponent_aux_labels(checkpoint)
                    self.assertEqual(aux["opp_style_label"], (4,))
                    self.assertEqual(aux["opp_label_mask"][0], 0.0)
                    with open(os.path.join(rt.output_dir, "llm_profile_calls.jsonl"), encoding="utf-8") as fh:
                        self.assertEqual(json.loads(fh.readline())["opponent_spec"], checkpoint)
                    records.append((system, prompt))

        self.assertEqual(records[0][0], records[1][0])
        self.assertEqual(records[0][1], records[1][1].split("\n\nPBRS potentials", 1)[0])
        self.assertNotIn("shaping_weights", records[0][1])
        self.assertIn("Previous shaping_weights", records[1][1])

    def test_llm_oa_qmix_startup_validation_and_mocked_api_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            bad_env = os.path.join(tmpdir, ".env.llm.bad")
            with open(bad_env, "w", encoding="utf-8") as f:
                f.write(
                    "LLM_PROVIDER=openai_compatible\n"
                    "LLM_BASE_URL=https://api.example.com/v1\n"
                    "LLM_API_KEY=YOUR_API_KEY_HERE\n"
                    "LLM_MODEL=YOUR_MODEL_NAME_HERE\n"
                )

            args_bad = SimpleNamespace(
                learner="q_learner",
                mixer="oa_qmix",
                runner="episode",
                common_reward=True,
                local_results_path=tmpdir,
                unique_token="bad_llm_test",
                card={
                    "llm": {"env_file": bad_env, "model": ""},
                    "opponent": {
                        "enabled": True,
                        "profile": {"enabled": True, "mode": "llm", "vector_dim": 8},
                        "critic": {"enabled": True},
                    },
                },
            )
            logger = SimpleNamespace(
                log_stat=lambda *a, **k: None,
                console_logger=SimpleNamespace(warning=lambda *a, **k: None),
            )
            with self.assertRaises(CardLLMError):
                CardRuntime(
                    args_bad,
                    logger,
                    {"n_agents": 3, "n_actions": 15, "episode_limit": 200},
                )

            good_env = os.path.join(tmpdir, ".env.llm.good")
            with open(good_env, "w", encoding="utf-8") as f:
                f.write(
                    "LLM_PROVIDER=openai_compatible\n"
                    "LLM_BASE_URL=https://api.deepseek.com/v1\n"
                    "LLM_API_KEY=sk-test-valid-key\n"
                    "LLM_MODEL=deepseek-chat\n"
                    "LLM_MAX_RETRIES=0\n"
                )
            cfg = load_llm_config(good_env)
            self.assertEqual(cfg.model, "deepseek-chat")

            args_good = SimpleNamespace(
                learner="q_learner",
                mixer="oa_qmix",
                runner="episode",
                common_reward=True,
                local_results_path=tmpdir,
                unique_token="good_llm_test",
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
            )

            class FakeResponse:
                status_code = 200

                def raise_for_status(self):
                    return None

                def json(self):
                    content = json.dumps(
                        {
                            "opponent_style": "aggressive_focus_fire",
                            "behavior_vector": [
                                0.78,
                                0.62,
                                0.25,
                                0.35,
                                0.60,
                                0.55,
                                0.48,
                                0.15,
                            ],
                            "counter_strategy": "maintain mutual radar support and focus nearest attacker",
                            "confidence": 0.85,
                            "profile_version": "magpie-profile-v1",
                        }
                    )
                    return {
                        "choices": [{"message": {"content": content}}],
                        "usage": {
                            "prompt_tokens": 220,
                            "completion_tokens": 65,
                            "total_tokens": 285,
                        },
                    }

            with patch("llm_marl.llm_client.requests.post", return_value=FakeResponse()) as mock_post:
                rt = CardRuntime(
                    args_good,
                    logger,
                    {"n_agents": 3, "n_actions": 15, "episode_limit": 200},
                )
                # Before min_episodes=1, no LLM call yet
                self.assertEqual(mock_post.call_count, 0)
                self.assertEqual(rt.current_opponent_profile_vector(), [0.0] * 8)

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
                }
                rt.start_episode(0, {"env_name": "maca", "map_name": "3v3"}, init_ctx, False)
                rt.compute_reward(
                    env_id=0,
                    step_index=0,
                    actions=[1, 2, 9],
                    env_reward=0.5,
                    pre_context=init_ctx,
                    post_context=init_ctx,
                    terminated=True,
                    truncated=False,
                    env_info={"battle_won": 1},
                )
                rt.finish_episode(0, {"battle_won": 1})

                self.assertEqual(mock_post.call_count, 1)
                self.assertEqual(rt.opponent_profile.generation_mode, "llm")
                self.assertEqual(rt.opponent_profile.opponent_style, "aggressive_focus_fire")
                self.assertAlmostEqual(rt.current_opponent_profile_vector()[0], 0.78)

                loaded_prof = OpponentProfileStore.load(
                    os.path.join(rt.output_dir, "opponent_profile.json")
                )
                self.assertEqual(loaded_prof["generation_mode"], "llm")
                self.assertEqual(rt.llm_usage_totals["total_tokens"], 285)

            # Also verify graceful fallback to heuristic on transient API error
            with patch(
                "llm_marl.llm_client.requests.post",
                side_effect=RuntimeError("network unreachable"),
            ):
                rt.start_episode(0, {"env_name": "maca", "map_name": "3v3"}, init_ctx, False)
                rt.compute_reward(
                    env_id=0,
                    step_index=0,
                    actions=[1, 2, 9],
                    env_reward=-0.2,
                    pre_context=init_ctx,
                    post_context=init_ctx,
                    terminated=True,
                    truncated=False,
                    env_info={"battle_won": 0},
                )
                rt.finish_episode(0, {"battle_won": 0})
                self.assertEqual(
                    rt.opponent_profile.generation_mode, "llm_fallback_heuristic"
                )

    def test_oa_qmix_cli_smoke_3v3_and_5v5(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            for map_name in ("3v3", "5v5"):
                cmd = [
                    sys.executable,
                    os.path.join(SRC_ROOT, "main.py"),
                    "--unobserved",
                    "--config=oa_qmix",
                    "--env-config=maca",
                    "with",
                    f"env_args.map_name={map_name}",
                    "env_args.time_limit=30",
                    "runner=parallel",
                    "batch_size_run=2",
                    "batch_size=2",
                    "buffer_size=8",
                    "use_rnn=True",
                    "t_max=120",
                    "test_interval=60",
                    "test_nepisode=2",
                    "log_interval=60",
                    "runner_log_interval=60",
                    "learner_log_interval=60",
                    f"local_results_path={tmpdir}",
                    "seed=7",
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
                self.assertIn("oa_qmix_enabled", combined)

    def test_finetuned_oa_qmix_nq_learner_smoke(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            cmd = [
                sys.executable,
                os.path.join(SRC_ROOT, "main.py"),
                "--unobserved",
                "--config=Finetuned-LLM-OA-QMIX",
                "--env-config=maca",
                "with",
                "env_args.map_name=3v3",
                "env_args.time_limit=30",
                "card.opponent.profile.mode=heuristic",
                "card.opponent.profile.min_episodes=0",
                "card.opponent.profile.refresh_episodes=2",
                "batch_size_run=2",
                "batch_size=2",
                "buffer_size=8",
                "t_max=120",
                "test_interval=60",
                "test_nepisode=2",
                "log_interval=60",
                "runner_log_interval=60",
                "learner_log_interval=60",
                f"local_results_path={tmpdir}",
                "seed=11",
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
            self.assertIn("Finetuned Mixer (OAQMixer)", combined)
            self.assertIn("oa_qmix_enabled", combined)


if __name__ == "__main__":
    unittest.main()
