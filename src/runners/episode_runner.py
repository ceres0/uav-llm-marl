# Modified from EPyMARL for OA-QMIX and LLM-OA-QMIX.
from functools import partial
import re

import numpy as np

from components.episode_buffer import EpisodeBatch
from envs import REGISTRY as env_REGISTRY
from envs import register_smac, register_smacv2


def _normalize_test_specs(test_opponent_spec, test_opponent_specs, default_spec):
    for value in (test_opponent_specs, test_opponent_spec, default_spec):
        if value is None:
            continue
        if isinstance(value, str):
            value = value.split(",")
        if not isinstance(value, (list, tuple)) or not all(
            isinstance(spec, str) for spec in value
        ):
            raise ValueError("Test opponent specs must be a string or a list of strings")
        specs = list(dict.fromkeys(spec.strip() for spec in value if spec.strip()))
        if specs:
            return specs
    return ["rule:attack"]


class _TestOpponentEvaluation:
    def set_opponent_pool(
        self, opponent_pool, test_opponent_spec=None, test_opponent_specs=None
    ):
        self.opponent_pool = opponent_pool
        self.test_opponent_specs = _normalize_test_specs(
            test_opponent_spec,
            test_opponent_specs,
            getattr(opponent_pool, "default_spec", None),
        )
        self.test_opponent_spec = self.test_opponent_specs[0]
        self._use_test_opponents = opponent_pool is not None or bool(
            test_opponent_spec or test_opponent_specs
        )
        self._test_ep_cursor = 0
        self._test_opp_stats = {}
        self.last_test_summary = None

    def _next_test_specs(self, count):
        specs = self.test_opponent_specs
        start = self._test_ep_cursor
        self._test_ep_cursor += count
        return [specs[i % len(specs)] for i in range(start, start + count)]

    def _record_test_opponent(self, spec, info, episode_return):
        if spec is None:
            return
        stats = self._test_opp_stats.setdefault(
            spec, {"games": 0, "wins": 0, "draws": 0, "returns": []}
        )
        stats["games"] += 1
        stats["wins"] += int(info.get("battle_won", 0))
        stats["draws"] += int(info.get("battle_draw", 0))
        stats["returns"].append(float(np.sum(episode_return)))

    def _finish_test_summary(self, returns, stats):
        by_opponent = {}
        for spec, entry in self._test_opp_stats.items():
            games = entry["games"]
            by_opponent[spec] = {
                "games": games,
                "win_rate": entry["wins"] / games,
                "draw_rate": entry["draws"] / games,
                "return_mean": float(np.mean(entry["returns"])),
            }
            if len(self._test_opp_stats) > 1:
                label = re.sub(r"[^a-zA-Z0-9]", "_", spec)
                self.logger.log_stat(
                    f"test_wr_{label}", by_opponent[spec]["win_rate"], self.t_env
                )
        self.last_test_summary = {
            "t_env": self.t_env,
            "battle_won_mean": float(stats.get("battle_won", 0) / stats["n_episodes"]),
            "battle_draw_mean": float(stats.get("battle_draw", 0) / stats["n_episodes"]),
            "return_mean": float(np.mean([np.sum(value) for value in returns])),
            "by_opponent": by_opponent,
        }
        self._test_ep_cursor = 0
        self._test_opp_stats.clear()


class EpisodeRunner(_TestOpponentEvaluation):
    def __init__(self, args, logger):
        self.args = args
        self.logger = logger
        self.card_runtime = None
        self.pbrs_weight_provider = None
        self.set_opponent_pool(None)
        self._active_opponent_spec = None
        self.batch_size = self.args.batch_size_run
        assert self.batch_size == 1

        if self.args.env == "sc2":
            register_smac()
        elif self.args.env == "sc2v2":
            register_smacv2()

        self.env = env_REGISTRY[self.args.env](
            **self.args.env_args,
            common_reward=self.args.common_reward,
            reward_scalarisation=self.args.reward_scalarisation,
            card=getattr(self.args, "card", {}),
            pbrs=getattr(self.args, "pbrs", {}),
        )
        self.episode_limit = self.env.episode_limit
        self.t = 0

        self.t_env = 0

        self.train_returns = []
        self.test_returns = []
        self.train_stats = {}
        self.test_stats = {}

        # Log the first run
        self.log_train_stats_t = -1000000

    def setup(self, scheme, groups, preprocess, mac):
        self.new_batch = partial(
            EpisodeBatch,
            scheme,
            groups,
            self.batch_size,
            self.episode_limit + 1,
            preprocess=preprocess,
            device=self.args.device,
        )
        self.mac = mac

    def get_env_info(self):
        return self.env.get_env_info()

    def save_replay(self):
        self.env.save_replay()

    def close_env(self):
        self.env.close()

    def set_card_runtime(self, card_runtime):
        self.card_runtime = card_runtime

    def set_pbrs_weight_provider(self, provider):
        self.pbrs_weight_provider = provider

    def _opponent_batch_fields(self):
        if "opp_profile" not in self.batch.scheme:
            return {}
        if getattr(self.args, "opponent_profile_source", None) == "environment":
            profile = np.asarray(self.env.get_opponent_profile(), dtype=np.float32)
            if (
                profile.shape != (self.args.opp_profile_dim,)
                or not np.isfinite(profile).all()
            ):
                raise ValueError("Invalid environment opponent profile")
            return {"opp_profile": [profile]}
        profile = None
        if self.card_runtime is not None:
            profile = self.card_runtime.current_opponent_profile_vector(
                opponent_spec=self._active_opponent_spec
            )
        if profile is None:
            profile = [0.0] * int(getattr(self.args, "opp_profile_dim", 0) or 0)
        fields = {"opp_profile": [profile]}
        if "opp_label_mask" in self.batch.scheme:
            labels = None
            if self.card_runtime is not None:
                labels = self.card_runtime.current_opponent_aux_labels(
                    opponent_spec=self._active_opponent_spec
                )
            if labels is None:
                labels = {
                    "opp_style_label": (0,),
                    "enemy_focus_target": (0,),
                    "danger_window": (0.0,),
                    "opp_label_mask": [0.0, 0.0, 0.0],
                }
            fields.update({key: [value] for key, value in labels.items()})
        return fields

    def reset(self, test_mode=False):
        self.batch = self.new_batch()
        spec = None
        if test_mode and self._use_test_opponents:
            spec = self._next_test_specs(1)[0]
        elif not test_mode and self.opponent_pool is not None:
            spec = self.opponent_pool.sample_for_episode()
        self._active_opponent_spec = spec
        if spec is not None:
            try:
                self.env.reset(options={"opponent_spec": spec})
            except TypeError:
                self.env.reset()
        else:
            self.env.reset()
        self._active_opponent_spec = (
            getattr(self.env, "opponent_spec", None) or self._active_opponent_spec
        )
        self.t = 0

    def run(self, test_mode=False):
        self.reset(test_mode=test_mode)
        if self.card_runtime is not None:
            if hasattr(self.card_runtime, "set_t_env"):
                self.card_runtime.set_t_env(self.t_env)
            current_card_context = self.env.get_card_context()
            self._active_opponent_spec = (
                current_card_context.get("opponent_spec") or self._active_opponent_spec
            )
            self.card_runtime.start_episode(
                env_id=0,
                metadata=self.env.get_card_env_descriptor(),
                initial_context=current_card_context,
                test_mode=test_mode,
            )
        else:
            current_card_context = None

        terminated = False
        if self.args.common_reward:
            episode_return = 0
        else:
            episode_return = np.zeros(self.args.n_agents)
        self.mac.init_hidden(batch_size=self.batch_size)
        include_phi = "phi" in self.batch.scheme

        while not terminated:
            pre_transition_data = {
                "state": [self.env.get_state()],
                "avail_actions": [self.env.get_avail_actions()],
                "obs": [self.env.get_obs()],
            }
            if include_phi:
                pre_transition_data["phi"] = [self.env.get_potential()]
            pre_transition_data.update(self._opponent_batch_fields())
            if self.t == 0 and "pbrs_weights" in self.batch.scheme:
                provider = self.pbrs_weight_provider or self.card_runtime
                if provider is not None:
                    pre_transition_data["pbrs_weights"] = [
                        provider.current_shaping_weights(
                            opponent_spec=self._active_opponent_spec
                        )
                    ]

            self.batch.update(pre_transition_data, ts=self.t)

            actions = self.mac.select_actions(
                self.batch, t_ep=self.t, t_env=self.t_env, test_mode=test_mode
            )

            pre_card_context = current_card_context
            _, reward, terminated, truncated, env_info = self.env.step(actions[0])
            terminated = terminated or truncated
            if self.card_runtime is not None:
                current_card_context = self.env.get_card_context()
                reward = self.card_runtime.compute_reward(
                    env_id=0,
                    step_index=self.t,
                    actions=actions[0].detach().cpu().numpy(),
                    env_reward=reward,
                    pre_context=pre_card_context,
                    post_context=current_card_context,
                    terminated=terminated,
                    truncated=truncated,
                    env_info=env_info,
                )
            if test_mode and self.args.render:
                self.env.render()
            episode_return += reward

            post_transition_data = {
                "actions": actions,
                "terminated": [(terminated != env_info.get("episode_limit", False),)],
            }
            if self.args.common_reward:
                post_transition_data["reward"] = [(reward,)]
            else:
                post_transition_data["reward"] = [tuple(reward)]

            self.batch.update(post_transition_data, ts=self.t)

            self.t += 1

        if self.card_runtime is not None:
            self.card_runtime.finish_episode(0, env_info)
        if test_mode:
            self._record_test_opponent(self._active_opponent_spec, env_info, episode_return)
        if self.opponent_pool is not None and not test_mode:
            self.opponent_pool.record_outcome(
                self._active_opponent_spec,
                battle_won=env_info.get("battle_won", 0),
                battle_draw=env_info.get("battle_draw", 0),
            )

        last_data = {
            "state": [self.env.get_state()],
            "avail_actions": [self.env.get_avail_actions()],
            "obs": [self.env.get_obs()],
        }
        if include_phi:
            last_data["phi"] = [self.env.get_potential()]
        last_data.update(self._opponent_batch_fields())
        if test_mode and self.args.render:
            print(f"Episode return: {episode_return}")
        self.batch.update(last_data, ts=self.t)

        actions = self.mac.select_actions(
            self.batch, t_ep=self.t, t_env=self.t_env, test_mode=test_mode
        )
        self.batch.update({"actions": actions}, ts=self.t)

        cur_stats = self.test_stats if test_mode else self.train_stats
        cur_returns = self.test_returns if test_mode else self.train_returns
        log_prefix = "test_" if test_mode else ""
        cur_stats.update(
            {
                k: cur_stats.get(k, 0) + env_info.get(k, 0)
                for k in set(cur_stats) | set(env_info)
            }
        )
        cur_stats["n_episodes"] = 1 + cur_stats.get("n_episodes", 0)
        cur_stats["ep_length"] = self.t + cur_stats.get("ep_length", 0)

        if not test_mode:
            self.t_env += self.t

        cur_returns.append(episode_return)

        if test_mode:
            if len(self.test_returns) == self.args.test_nepisode:
                self._log(cur_returns, cur_stats, log_prefix)
        elif self.t_env - self.log_train_stats_t >= self.args.runner_log_interval:
            self._log(cur_returns, cur_stats, log_prefix)
            if hasattr(self.mac.action_selector, "epsilon"):
                self.logger.log_stat(
                    "epsilon", self.mac.action_selector.epsilon, self.t_env
                )
            self.log_train_stats_t = self.t_env

        return self.batch

    def _log(self, returns, stats, prefix):
        if self.card_runtime is not None:
            self.card_runtime.log_runner_stats(
                self.logger,
                prefix,
                self.t_env,
                test_mode=(prefix == "test_"),
            )
        if self.args.common_reward:
            self.logger.log_stat(prefix + "return_mean", np.mean(returns), self.t_env)
            self.logger.log_stat(prefix + "return_std", np.std(returns), self.t_env)
        else:
            for i in range(self.args.n_agents):
                self.logger.log_stat(
                    prefix + f"agent_{i}_return_mean",
                    np.array(returns)[:, i].mean(),
                    self.t_env,
                )
                self.logger.log_stat(
                    prefix + f"agent_{i}_return_std",
                    np.array(returns)[:, i].std(),
                    self.t_env,
                )
            total_returns = np.array(returns).sum(axis=-1)
            self.logger.log_stat(
                prefix + "total_return_mean", total_returns.mean(), self.t_env
            )
            self.logger.log_stat(
                prefix + "total_return_std", total_returns.std(), self.t_env
            )
        if prefix == "test_":
            self._finish_test_summary(returns, stats)
        returns.clear()

        for k, v in stats.items():
            if k != "n_episodes":
                self.logger.log_stat(
                    prefix + k + "_mean", v / stats["n_episodes"], self.t_env
                )
        stats.clear()
