# Modified from EPyMARL for OA-QMIX and LLM-OA-QMIX.
from functools import partial
from multiprocessing import Pipe, Process
import time

import numpy as np

from components.episode_buffer import EpisodeBatch
from envs import REGISTRY as env_REGISTRY
from envs import register_smac, register_smacv2
from .episode_runner import _TestOpponentEvaluation
from .episode_runner import _normalize_test_specs as _normalize_test_specs


class ParallelRunner(_TestOpponentEvaluation):
    def __init__(self, args, logger):
        self.args = args
        self.logger = logger
        self.card_runtime = None
        self.pbrs_weight_provider = None
        self.card_contexts = {}
        self.set_opponent_pool(None)
        self._active_opponent_specs = {}
        self.curriculum_designer = None
        self._active_scenario_specs = {}
        self._curriculum_ever_used = False
        self.batch_size = self.args.batch_size_run
        self.env_start_delay = getattr(self.args, "parallel_env_start_delay", 0.0)
        if (
            self.env_start_delay <= 0
            and self.args.env in ("sc2", "sc2v2")
            and self.batch_size >= 64
        ):
            self.env_start_delay = 0.1
        self.env_reset_retries = int(
            getattr(self.args, "parallel_env_reset_retries", 0) or 0
        )
        if (
            self.env_reset_retries <= 0
            and self.args.env in ("sc2", "sc2v2")
            and self.batch_size >= 64
        ):
            self.env_reset_retries = 3
        self.env_reset_retry_delay = float(
            getattr(self.args, "parallel_env_reset_retry_delay", 5.0) or 5.0
        )

        self.parent_conns, self.worker_conns = zip(
            *[Pipe() for _ in range(self.batch_size)]
        )

        if self.args.env == "sc2":
            register_smac()
        elif self.args.env == "sc2v2":
            register_smacv2()

        card_cfg = getattr(self.args, "card", {}) or {}
        pbrs_cfg = getattr(self.args, "pbrs", {}) or {}
        card_active = bool(
            card_cfg.get("enabled", False)
            or (card_cfg.get("opponent") or {}).get("enabled", False)
        )
        pbrs_active = bool(pbrs_cfg.get("enabled", False))
        curr_cfg = getattr(self.args, "curriculum", {}) or {}
        curriculum_active = bool(curr_cfg.get("enabled", False)) and (
            str(curr_cfg.get("mode", "off") or "off").strip().lower() != "off"
        )

        env_fn = env_REGISTRY[self.args.env]
        env_args = [self.args.env_args.copy() for _ in range(self.batch_size)]
        for i in range(self.batch_size):
            env_args[i]["seed"] = int(env_args[i].get("seed") or 0) + i
            env_args[i]["common_reward"] = self.args.common_reward
            env_args[i]["reward_scalarisation"] = self.args.reward_scalarisation
            env_args[i]["card"] = card_cfg
            env_args[i]["pbrs"] = pbrs_cfg
        self.ps = [
            Process(
                target=env_worker,
                args=(
                    worker_conn,
                    CloudpickleWrapper(partial(env_fn, **env_arg)),
                    idx,
                    self.env_start_delay,
                    self.env_reset_retries,
                    self.env_reset_retry_delay,
                    card_active,
                    pbrs_active,
                ),
                kwargs={"curriculum_active": curriculum_active},
            )
            for idx, (env_arg, worker_conn) in enumerate(
                zip(env_args, self.worker_conns)
            )
        ]

        for p in self.ps:
            p.daemon = True
            p.start()

        self.parent_conns[0].send(("get_env_info", None))
        self.env_info = self.parent_conns[0].recv()
        self.episode_limit = self.env_info["episode_limit"]

        self.t = 0
        self.t_env = 0

        self.train_returns = []
        self.test_returns = []
        self.train_stats = {}
        self.test_stats = {}

        self.log_train_stats_t = -100000
        self._closed = False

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
        self.scheme = scheme
        self.groups = groups
        self.preprocess = preprocess

    def set_card_runtime(self, card_runtime):
        self.card_runtime = card_runtime

    def set_curriculum_designer(self, designer):
        self.curriculum_designer = designer

    def set_pbrs_weight_provider(self, provider):
        self.pbrs_weight_provider = provider

    def _opponent_batch_fields(self, env_indices):
        if "opp_profile" not in self.scheme:
            return {}
        if isinstance(env_indices, int):
            env_indices = range(env_indices)
        default_profile = [0.0] * int(getattr(self.args, "opp_profile_dim", 0) or 0)
        default_labels = {
            "opp_style_label": (0,),
            "enemy_focus_target": (0,),
            "danger_window": (0.0,),
            "opp_label_mask": [0.0, 0.0, 0.0],
        }
        include_labels = "opp_label_mask" in self.scheme
        fields = {"opp_profile": []}
        if include_labels:
            fields.update({key: [] for key in default_labels})
        for idx in env_indices:
            spec = self._active_opponent_specs.get(idx)
            profile = default_profile
            if self.card_runtime is not None:
                candidate = self.card_runtime.current_opponent_profile_vector(opponent_spec=spec)
                if candidate is not None:
                    profile = candidate
            fields["opp_profile"].append(profile)
            if include_labels:
                labels = (
                    self.card_runtime.current_opponent_aux_labels(opponent_spec=spec)
                    if self.card_runtime is not None else None
                )
                for key, value in (labels or default_labels).items():
                    fields[key].append(value)
        return fields

    def get_env_info(self):
        return self.env_info

    def save_replay(self):
        self.parent_conns[0].send(("save_replay", None))

    def close_env(self):
        if self._closed:
            return
        self._closed = True

        for parent_conn in self.parent_conns:
            try:
                parent_conn.send(("close", None))
            except (BrokenPipeError, EOFError, OSError):
                pass

        for parent_conn in self.parent_conns:
            try:
                parent_conn.close()
            except OSError:
                pass

        for worker_conn in self.worker_conns:
            try:
                worker_conn.close()
            except OSError:
                pass

        for process in self.ps:
            if process is None:
                continue
            process.join(timeout=5)
            if process.is_alive():
                process.terminate()
                process.join(timeout=5)
            if process.is_alive():
                process.kill()
                process.join(timeout=5)

    def reset(self, test_mode=False):
        self.batch = self.new_batch()

        designer = getattr(self, "curriculum_designer", None)
        force_source = test_mode and (
            designer is not None or getattr(self, "_curriculum_ever_used", False)
        )
        specs = [None] * self.batch_size
        self._active_scenario_specs = {}
        if test_mode and self._use_test_opponents:
            specs = self._next_test_specs(self.batch_size)
        elif force_source:
            env_args = getattr(self.args, "env_args", None)
            if env_args is not None:
                source_rule = env_args.get("opponent_policy") or "attack"
                source_opponent = env_args.get("opponent_spec") or f"rule:{source_rule}"
                specs = [source_opponent] * self.batch_size
        elif not test_mode and designer is not None:
            self._curriculum_ever_used = True
            scenarios = designer.sample_batch(self.batch_size, self.t_env, opponent_pool=self.opponent_pool)
            self._active_scenario_specs = dict(enumerate(scenarios))
            specs = [scenario.opponent_spec for scenario in scenarios]
        elif not test_mode and self.opponent_pool is not None:
            specs = self.opponent_pool.sample_batch(self.batch_size)
        self._active_opponent_specs = dict(enumerate(specs))
        reset_options = [
            {"opponent_spec": spec} if spec is not None else None for spec in specs
        ]
        if force_source:
            reset_options = [{**(opts or {}), "scenario_spec": "source"} for opts in reset_options]
        elif self._active_scenario_specs:
            for idx, scenario in self._active_scenario_specs.items():
                reset_options[idx]["scenario_spec"] = (
                    "source" if scenario.scenario_id == "source" else scenario.to_dict()
                )

        for parent_conn, opts in zip(self.parent_conns, reset_options):
            parent_conn.send(("reset", opts))

        include_phi = "phi" in self.scheme
        pre_transition_data = {"state": [], "avail_actions": [], "obs": []}
        if include_phi:
            pre_transition_data["phi"] = []
        for env_idx, parent_conn in enumerate(self.parent_conns):
            data = parent_conn.recv()
            self._raise_worker_error(data)
            pre_transition_data["state"].append(data["state"])
            pre_transition_data["avail_actions"].append(data["avail_actions"])
            pre_transition_data["obs"].append(data["obs"])
            if include_phi:
                pre_transition_data["phi"].append(data["phi"])
            spec = data.get("card_context", {}).get("opponent_spec") or data.get(
                "opponent_spec"
            )
            if spec:
                self._active_opponent_specs[env_idx] = spec
            if self.card_runtime is not None:
                self.card_contexts[env_idx] = data["card_context"]
                self.card_runtime.start_episode(
                    env_id=env_idx,
                    metadata=data["card_env_descriptor"],
                    initial_context=data["card_context"],
                    test_mode=test_mode,
                )

        pre_transition_data.update(self._opponent_batch_fields(range(self.batch_size)))
        if "pbrs_weights" in self.scheme:
            provider = self.pbrs_weight_provider or self.card_runtime
            if provider is not None:
                pre_transition_data["pbrs_weights"] = [
                    provider.current_shaping_weights(
                        opponent_spec=self._active_opponent_specs.get(idx)
                    )
                    for idx in range(self.batch_size)
                ]
        self.batch.update(pre_transition_data, ts=0)

        self.t = 0
        self.env_steps_this_run = 0

    def run(self, test_mode=False):
        self.reset(test_mode=test_mode)
        designer = None if test_mode else getattr(self, "curriculum_designer", None)
        engage_distances = [0.0] * self.batch_size if designer is not None else None

        if self.args.common_reward:
            episode_returns = [0 for _ in range(self.batch_size)]
        else:
            episode_returns = [
                np.zeros(self.args.n_agents) for _ in range(self.batch_size)
            ]
        episode_lengths = [0 for _ in range(self.batch_size)]
        self.mac.init_hidden(batch_size=self.batch_size)
        terminated = [False for _ in range(self.batch_size)]
        final_env_infos = []

        while True:
            envs_not_terminated = _live_env_indices(terminated)
            if not envs_not_terminated:
                break

            actions = self.mac.select_actions(
                self.batch,
                t_ep=self.t,
                t_env=self.t_env,
                bs=envs_not_terminated,
                test_mode=test_mode,
            )
            cpu_actions = actions.to("cpu").numpy()
            selected_avail_actions = (
                self.batch["avail_actions"][envs_not_terminated, self.t]
                .to("cpu")
                .numpy()
            )
            illegal_actions = _unavailable_action_report(
                cpu_actions, selected_avail_actions
            )
            if illegal_actions:
                raise RuntimeError(
                    "parallel runner selected unavailable actions before env.step "
                    f"at t_ep={self.t}, t_env={self.t_env}: {illegal_actions[:5]}"
                )

            actions_chosen = {"actions": actions.unsqueeze(1)}
            self.batch.update(
                actions_chosen, bs=envs_not_terminated, ts=self.t, mark_filled=False
            )

            action_idx = 0
            action_lookup = {}
            for idx, parent_conn in enumerate(self.parent_conns):
                if idx in envs_not_terminated:
                    parent_conn.send(("step", cpu_actions[action_idx]))
                    action_lookup[idx] = cpu_actions[action_idx]
                    action_idx += 1
                    if idx == 0 and test_mode and self.args.render:
                        parent_conn.send(("render", None))

            post_transition_data = {"reward": [], "terminated": []}
            include_phi = "phi" in self.scheme
            pre_transition_data = {"state": [], "avail_actions": [], "obs": []}
            if include_phi:
                pre_transition_data["phi"] = []

            if self.card_runtime is not None and hasattr(self.card_runtime, "set_t_env"):
                self.card_runtime.set_t_env(self.t_env)

            for idx, parent_conn in enumerate(self.parent_conns):
                if idx in envs_not_terminated:
                    data = parent_conn.recv()
                    self._raise_worker_error(data)
                    if self.card_runtime is not None:
                        reward = self.card_runtime.compute_reward(
                            env_id=idx,
                            step_index=self.t,
                            actions=action_lookup[idx],
                            env_reward=data["reward"],
                            pre_context=self.card_contexts[idx],
                            post_context=data["card_context"],
                            terminated=data["terminated"],
                            truncated=False,
                            env_info=data["info"],
                        )
                        self.card_contexts[idx] = data["card_context"]
                        data["reward"] = reward

                    if self.args.common_reward:
                        post_transition_data["reward"].append((data["reward"],))
                    else:
                        post_transition_data["reward"].append(tuple(data["reward"]))

                    if self.args.common_reward:
                        episode_returns[idx] += data["reward"]
                    else:
                        episode_returns[idx] += np.array(data["reward"])
                    episode_lengths[idx] += 1
                    if not test_mode:
                        self.env_steps_this_run += 1
                    if designer is not None:
                        engage_distances[idx] += (data.get("card_context") or {}).get("engage_distance", 0.0)

                    env_terminated = False
                    if data["terminated"]:
                        final_env_infos.append(data["info"])
                        if designer is not None:
                            designer.record_episode(
                                self._active_scenario_specs[idx],
                                data["info"],
                                ep_len=episode_lengths[idx],
                                mean_engage_distance=engage_distances[idx] / episode_lengths[idx],
                                card_context=data.get("card_context"),
                            )
                        if test_mode:
                            self._record_test_opponent(
                                self._active_opponent_specs.get(idx),
                                data["info"],
                                episode_returns[idx],
                            )
                        if self.card_runtime is not None:
                            self.card_runtime.finish_episode(idx, data["info"])
                        if self.opponent_pool is not None and not test_mode:
                            self.opponent_pool.record_outcome(
                                self._active_opponent_specs.get(idx),
                                battle_won=data["info"].get("battle_won", 0),
                                battle_draw=data["info"].get("battle_draw", 0),
                            )
                    if data["terminated"] and not data["info"].get(
                        "episode_limit", False
                    ):
                        env_terminated = True
                    terminated[idx] = data["terminated"]
                    post_transition_data["terminated"].append((env_terminated,))

                    pre_transition_data["state"].append(data["state"])
                    pre_transition_data["avail_actions"].append(data["avail_actions"])
                    pre_transition_data["obs"].append(data["obs"])
                    if include_phi:
                        pre_transition_data["phi"].append(data["phi"])

            self.batch.update(
                post_transition_data,
                bs=envs_not_terminated,
                ts=self.t,
                mark_filled=False,
            )

            self.t += 1

            pre_transition_data.update(self._opponent_batch_fields(envs_not_terminated))
            self.batch.update(
                pre_transition_data, bs=envs_not_terminated, ts=self.t, mark_filled=True
            )

        if not test_mode:
            self.t_env += self.env_steps_this_run

        for parent_conn in self.parent_conns:
            parent_conn.send(("get_stats", None))

        env_stats = []
        for parent_conn in self.parent_conns:
            env_stat = parent_conn.recv()
            self._raise_worker_error(env_stat)
            env_stats.append(env_stat)

        cur_stats = self.test_stats if test_mode else self.train_stats
        cur_returns = self.test_returns if test_mode else self.train_returns
        log_prefix = "test_" if test_mode else ""
        infos = [cur_stats] + final_env_infos
        cur_stats.update(
            {
                k: sum(d.get(k, 0) for d in infos)
                for k in set.union(*[set(d) for d in infos])
            }
        )
        cur_stats["n_episodes"] = self.batch_size + cur_stats.get("n_episodes", 0)
        cur_stats["ep_length"] = sum(episode_lengths) + cur_stats.get("ep_length", 0)

        cur_returns.extend(episode_returns)

        n_test_runs = (
            max(1, self.args.test_nepisode // self.batch_size) * self.batch_size
        )
        if test_mode:
            if len(self.test_returns) == n_test_runs:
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

    def _raise_worker_error(self, data):
        if isinstance(data, dict) and "error" in data:
            raise RuntimeError(data["error"])


def _close_env_quietly(env):
    if env is None:
        return
    try:
        env.close()
    except Exception as exc:
        print(f"[parallel_runner] ignoring env.close failure: {exc}", flush=True)


def _reset_env_with_retries(
    env, env_fn, worker_index, reset_retries, retry_delay, options=None
):
    last_error = None
    max_attempts = reset_retries + 1
    for attempt in range(max_attempts):
        try:
            if options is not None:
                try:
                    env.reset(options=options)
                except TypeError:
                    env.reset()
            else:
                env.reset()
            return env, None
        except Exception as exc:
            last_error = exc
            print(
                "[parallel_runner] worker "
                f"{worker_index} env.reset failed "
                f"attempt {attempt + 1}/{max_attempts}: {exc}",
                flush=True,
            )
            _close_env_quietly(env)
            if attempt < reset_retries:
                time.sleep(retry_delay * (attempt + 1))
                env = env_fn.x()
    return env, last_error


def _unavailable_action_report(actions, avail_actions):
    actions = np.asarray(actions)
    avail_actions = np.asarray(avail_actions)
    if actions.ndim == 2:
        report = []
        for env_position, env_actions in enumerate(actions):
            env_report = _unavailable_action_report(
                env_actions, avail_actions[env_position]
            )
            for item in env_report:
                item = dict(item)
                item["env_position"] = env_position
                report.append(item)
        return report

    report = []
    for agent_id, action in enumerate(actions):
        action = int(action)
        if action < 0 or action >= len(avail_actions[agent_id]):
            report.append(
                {
                    "agent_id": agent_id,
                    "action": action,
                    "available": None,
                    "n_actions": int(len(avail_actions[agent_id])),
                }
            )
        elif int(avail_actions[agent_id][action]) == 0:
            report.append(
                {
                    "agent_id": agent_id,
                    "action": action,
                    "available": 0,
                    "avail_actions": [int(v) for v in avail_actions[agent_id]],
                }
            )
    return report


def _live_env_indices(terminated):
    return [b_idx for b_idx, termed in enumerate(terminated) if not termed]


def env_worker(
    remote,
    env_fn,
    worker_index=0,
    initial_reset_delay=0.0,
    reset_retries=0,
    reset_retry_delay=5.0,
    card_active=False,
    pbrs_active=False,
    curriculum_active=False,
):
    env = env_fn.x()
    first_reset = True
    try:
        while True:
            try:
                cmd, data = remote.recv()
            except EOFError:
                break
            if cmd == "step":
                actions = data
                try:
                    _, reward, terminated, truncated, env_info = env.step(actions)
                except Exception as exc:
                    try:
                        action_availability = _unavailable_action_report(
                            actions, env.get_avail_actions()
                        )
                    except Exception as avail_exc:
                        action_availability = [
                            {"avail_actions_error": str(avail_exc)}
                        ]
                    remote.send(
                        {
                            "error": (
                                f"parallel env worker {worker_index} step failed: {exc}; "
                                f"current_action_availability={action_availability[:5]}"
                            )
                        }
                    )
                    break
                terminated = terminated or truncated
                state = env.get_state()
                avail_actions = env.get_avail_actions()
                obs = env.get_obs()
                payload = {
                    "state": state,
                    "avail_actions": avail_actions,
                    "obs": obs,
                    "reward": reward,
                    "terminated": terminated,
                    "info": env_info,
                }
                if card_active or curriculum_active:
                    payload["card_context"] = env.get_card_context()
                if pbrs_active:
                    payload["phi"] = env.get_potential()
                remote.send(payload)
            elif cmd == "reset":
                if first_reset and initial_reset_delay > 0:
                    time.sleep(worker_index * initial_reset_delay)
                first_reset = False
                env, reset_error = _reset_env_with_retries(
                    env,
                    env_fn,
                    worker_index,
                    reset_retries,
                    reset_retry_delay,
                    options=data if isinstance(data, dict) else None,
                )
                if reset_error is not None:
                    remote.send(
                        {
                            "error": (
                                f"parallel env worker {worker_index} reset failed "
                                f"after {reset_retries + 1} attempts: {reset_error}"
                            )
                        }
                    )
                    break
                payload = {
                    "state": env.get_state(),
                    "avail_actions": env.get_avail_actions(),
                    "obs": env.get_obs(),
                }
                if card_active or curriculum_active:
                    payload["card_context"] = env.get_card_context()
                if card_active:
                    payload["card_env_descriptor"] = env.get_card_env_descriptor()
                if pbrs_active:
                    payload["phi"] = env.get_potential()
                    payload["opponent_spec"] = getattr(env, "opponent_spec", None)
                remote.send(payload)
            elif cmd == "set_opponent":
                if hasattr(env, "set_opponent"):
                    env.set_opponent(data)
                remote.send({"ok": True})
            elif cmd == "close":
                break
            elif cmd == "get_env_info":
                remote.send(env.get_env_info())
            elif cmd == "get_stats":
                remote.send(env.get_stats())
            elif cmd == "render":
                env.render()
            elif cmd == "save_replay":
                env.save_replay()
            else:
                raise NotImplementedError
    finally:
        try:
            env.close()
        finally:
            try:
                remote.close()
            except OSError:
                pass


class CloudpickleWrapper:
    """
    Uses cloudpickle to serialize contents (otherwise multiprocessing tries to use pickle)
    """

    def __init__(self, x):
        self.x = x

    def __getstate__(self):
        import cloudpickle

        return cloudpickle.dumps(self.x)

    def __setstate__(self, ob):
        import pickle

        self.x = pickle.loads(ob)
