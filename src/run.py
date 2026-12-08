# Modified from EPyMARL for OA-QMIX and LLM-OA-QMIX.
import datetime
import json
import os
from os.path import dirname, abspath
import pprint
import shutil
import tempfile
import time
import threading
from types import SimpleNamespace as SN

import torch as th

from envs.maca_opponent_pool import OpponentPool
from envs.maca_scenario import MAP_PROFILES, normalize_map_name
from llm_marl.curriculum_designer import CurriculumConfig, CurriculumDesigner
from llm_marl.runtime import build_card_runtime
from llm_marl.shaping_weights import ShapingWeightManager
from controllers import REGISTRY as mac_REGISTRY
from components.episode_buffer import ReplayBuffer
from components.transforms import OneHot
from learners import REGISTRY as le_REGISTRY
from runners import REGISTRY as r_REGISTRY
from utils.general_reward_support import test_alg_config_supports_reward
from utils.logging import Logger
from utils.timehelper import time_left, time_str


def sanitize_path_fragment(value):
    invalid_chars = '<>:"/\\|?*'
    text = str(value)
    for char in invalid_chars:
        text = text.replace(char, "_")
    return text


def _save_best_checkpoint(learner, run_model_dir, summary):
    best_dir = os.path.join(run_model_dir, "best")
    metadata = {
        "t_env": summary["t_env"],
        "test_battle_won_mean": summary["battle_won_mean"],
        "test_battle_draw_mean": summary["battle_draw_mean"],
        "test_return_mean": summary["return_mean"],
        "by_opponent": summary["by_opponent"],
    }
    os.makedirs(run_model_dir, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=run_model_dir) as staging_dir:
        new_dir = os.path.join(staging_dir, "new")
        backup_dir = os.path.join(staging_dir, "previous")
        os.mkdir(new_dir)
        learner.save_models(new_dir)
        with open(os.path.join(new_dir, "best_meta.json"), "w", encoding="utf-8") as fh:
            json.dump(metadata, fh, indent=2)
        has_previous = os.path.isdir(best_dir)
        if has_previous:
            os.replace(best_dir, backup_dir)
        try:
            os.replace(new_dir, best_dir)
        except OSError:
            if has_previous:
                os.replace(backup_dir, best_dir)
            raise
    return best_dir


def run(_run, _config, _log):
    # check args sanity
    _config = args_sanity_check(_config, _log)

    args = SN(**_config)
    args.device = "cuda" if args.use_cuda else "cpu"
    assert test_alg_config_supports_reward(
        args
    ), "The specified algorithm does not support the general reward setup. Please choose a different algorithm or set `common_reward=True`."

    # setup loggers
    logger = Logger(_log)

    _log.info("Experiment Parameters:")
    experiment_params = pprint.pformat(_config, indent=4, width=1)
    _log.info("\n\n" + experiment_params + "\n")

    try:
        map_name = _config["env_args"]["map_name"]
    except Exception:
        map_name = _config["env_args"]["key"]
    safe_map_name = sanitize_path_fragment(map_name)
    configured_unique_token = str(_config.get("unique_token", "") or "").strip()
    if configured_unique_token:
        unique_token = sanitize_path_fragment(configured_unique_token)
    else:
        safe_timestamp = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        unique_token = (
            f"{sanitize_path_fragment(_config['name'])}_seed{_config['seed']}_{safe_map_name}_{safe_timestamp}"
        )

    args.unique_token = unique_token
    if args.use_tensorboard:
        tb_logs_direc = os.path.join(
            dirname(dirname(abspath(__file__))), "results", "tb_logs"
        )
        tb_exp_direc = os.path.join(tb_logs_direc, "{}").format(unique_token)
        logger.setup_tb(tb_exp_direc)

    if args.use_wandb:
        logger.setup_wandb(
            _config, args.wandb_team, args.wandb_project, args.wandb_mode
        )

    # sacred is on by default
    logger.setup_sacred(_run)

    # Run and train
    run_sequential(args=args, logger=logger)

    # Finish logging
    logger.finish()

    # Clean up after finishing
    print("Exiting Main")

    print("Stopping all threads")
    for t in threading.enumerate():
        if t.name != "MainThread":
            print("Thread {} is alive! Is daemon: {}".format(t.name, t.daemon))
            t.join(timeout=1)
            print("Thread joined")

    print("Exiting script")


def evaluate_sequential(args, runner):
    n_test_runs = max(1, args.test_nepisode // runner.batch_size)
    for _ in range(n_test_runs):
        runner.run(test_mode=True)

    if args.save_replay:
        runner.save_replay()

    runner.close_env()


def run_sequential(args, logger):
    # Init runner so we can get env info
    runner = r_REGISTRY[args.runner](args=args, logger=logger)
    try:
        # Set up schemes and groups here
        env_info = runner.get_env_info()
        args.n_agents = env_info["n_agents"]
        args.n_actions = env_info["n_actions"]
        args.state_shape = env_info["state_shape"]
        args.obs_shape = env_info["obs_shape"]
        args.n_enemies = int(env_info.get("n_enemies", args.n_agents))

        opponent_cfg = getattr(args, "card", {}).get("opponent", {})
        opponent_enabled = bool(opponent_cfg.get("enabled", False))
        profile_cfg = opponent_cfg.get("profile", {})
        critic_cfg = opponent_cfg.get("critic", {})
        aux_cfg = opponent_cfg.get("aux", {})
        environment_profile = (
            opponent_enabled and profile_cfg.get("mode") == "environment"
        )
        card_runtime = None
        if environment_profile:
            if (
                args.runner != "episode"
                or args.learner != "q_learner"
                or args.mixer not in ("qmix", "oa_qmix")
                or not profile_cfg.get("enabled")
                or not critic_cfg.get("enabled")
                or aux_cfg.get("enabled")
                or args.card.get("enabled")
                or not callable(getattr(runner.env, "get_opponent_profile", None))
                or not env_info.get("opponent_profile_dim")
            ):
                raise ValueError(
                    "Environment profiles require an EpisodeRunner, a profile-capable environment, and an OA-QMIX critic"
                )
            profile_dim = int(env_info["opponent_profile_dim"])
            args.opponent_profile_source = "environment"
        else:
            card_runtime = build_card_runtime(args, logger, env_info)
            if card_runtime is not None:
                runner.set_card_runtime(card_runtime)
            profile_dim = int(profile_cfg.get("vector_dim", 8) or 8)
        args.opp_profile_dim = profile_dim if opponent_enabled else 0
        if bool(getattr(args, "liam_om_enabled", False)) and not opponent_enabled:
            args.opp_profile_dim = int(getattr(args, "liam_embed_dim", 8) or 8)

        pbrs_cfg = getattr(args, "pbrs", {}) or {}
        pbrs_enabled = bool(pbrs_cfg.get("enabled", False))
        pool_cfg = getattr(args, "opponent_pool", {}) or {}
        pool_protocol = str(pool_cfg.get("protocol", "p0") or "p0").strip().lower()
        pool_enabled = bool(pool_cfg.get("enabled", False)) or pool_protocol not in (
            "p0",
            "single",
            "fixed",
            "",
        )
        opponent_pool = None
        if pool_enabled:
            opponent_pool = OpponentPool(pool_cfg, seed=args.seed)
        test_specs = pool_cfg.get("test_opponent_specs")
        if (pool_enabled or test_specs) and hasattr(runner, "set_opponent_pool"):
            runner.set_opponent_pool(
                opponent_pool,
                test_opponent_spec=pool_cfg.get("test_opponent_spec", "rule:attack"),
                test_opponent_specs=test_specs,
            )

        curriculum_designer = None
        curr_cfg = getattr(args, "curriculum", {}) or {}
        card_llm_cfg = (getattr(args, "card", {}) or {}).get("llm") or {}
        curriculum_config = CurriculumConfig.from_dict(
            curr_cfg,
            fallback_llm_env_file=card_llm_cfg.get("env_file", ""),
            fallback_llm_model=card_llm_cfg.get("model", ""),
        )
        if curriculum_config.enabled and curriculum_config.mode != "off":
            if not hasattr(runner, "set_curriculum_designer"):
                raise ValueError("Curriculum training requires ParallelRunner")
            output_dir = getattr(card_runtime, "output_dir", None) or os.path.join(
                args.local_results_path, "card", args.unique_token,
            )
            map_name = str((getattr(args, "env_args", {}) or {}).get("map_name", "5v5"))
            try:
                source = MAP_PROFILES[normalize_map_name(map_name)]["source"]
            except ValueError:
                source = None
            if source and source["n_side1_detectors"] + source["n_side1_fighters"] == env_info["n_agents"]:
                scenario_args = {"map_name": map_name}
            else:
                scenario_args = {
                    "n_side1_fighters": env_info["n_agents"],
                    "n_side2_fighters": env_info.get("n_enemies", env_info["n_agents"]),
                }
            curriculum_designer = CurriculumDesigner(
                curriculum_config,
                output_dir=output_dir,
                seed=args.seed,
                default_opponents=opponent_pool.rules if opponent_pool is not None else None,
                # MaCA's native radar and jamming lookups use indices 0 through 2.
                max_band=2,
                **scenario_args,
            )
            runner.set_curriculum_designer(curriculum_designer)

        # Default/Base scheme
        scheme = {
            "state": {"vshape": env_info["state_shape"]},
            "obs": {"vshape": env_info["obs_shape"], "group": "agents"},
            "actions": {"vshape": (1,), "group": "agents", "dtype": th.long},
            "avail_actions": {
                "vshape": (env_info["n_actions"],),
                "group": "agents",
                "dtype": th.int,
            },
            "terminated": {"vshape": (1,), "dtype": th.uint8},
        }
        if args.common_reward:
            scheme["reward"] = {"vshape": (1,)}
        else:
            scheme["reward"] = {"vshape": (args.n_agents,)}
        if pbrs_enabled:
            scheme["phi"] = {"vshape": (4,)}
            scheme["pbrs_weights"] = {"vshape": (4,), "episode_const": True}
        if opponent_enabled:
            scheme["opp_profile"] = {"vshape": (profile_dim,)}
            if bool(aux_cfg.get("enabled", False)):
                scheme["opp_style_label"] = {"vshape": (1,), "dtype": th.long}
                scheme["enemy_focus_target"] = {"vshape": (1,), "dtype": th.long}
                scheme["danger_window"] = {"vshape": (1,)}
                scheme["opp_label_mask"] = {"vshape": (3,)}
        args.oa_qmix_enabled = bool(critic_cfg.get("enabled", False)) and opponent_enabled
        args.pbrs_weight_dim = (
            4
            if (
                pbrs_enabled
                and bool(pbrs_cfg.get("inject_weights_to_mixer", True))
                and (args.mixer == "oa_qmix" or args.oa_qmix_enabled)
            )
            else 0
        )
        args.opponent_aux_enabled = bool(aux_cfg.get("enabled", False)) and opponent_enabled
        args.opponent_aux_loss_weight = float(aux_cfg.get("loss_weight", 0.0) or 0.0)
        groups = {"agents": args.n_agents}
        preprocess = {"actions": ("actions_onehot", [OneHot(out_dim=args.n_actions)])}

        buffer = ReplayBuffer(
            scheme,
            groups,
            args.buffer_size,
            env_info["episode_limit"] + 1,
            preprocess=preprocess,
            device="cpu" if args.buffer_cpu_only else args.device,
        )

        # Setup multiagent controller here
        mac = mac_REGISTRY[args.mac](buffer.scheme, groups, args)

        # Give runner the scheme
        runner.setup(scheme=scheme, groups=groups, preprocess=preprocess, mac=mac)

        # Learner
        learner = le_REGISTRY[args.learner](mac, buffer.scheme, logger, args)
        standalone_pbrs_manager = None
        if pbrs_enabled:
            if (
                card_runtime is not None
                and getattr(card_runtime, "shaping_weight_manager", None) is not None
            ):
                pbrs_provider = card_runtime
            else:
                standalone_pbrs_manager = ShapingWeightManager(
                    pbrs_cfg,
                    output_dir=os.path.join(
                        args.local_results_path, "pbrs", args.unique_token
                    ),
                    seed=args.seed,
                )
                pbrs_provider = standalone_pbrs_manager
                if card_runtime is None and hasattr(runner, "set_pbrs_weight_provider"):
                    runner.set_pbrs_weight_provider(pbrs_provider)
            if hasattr(learner, "set_pbrs_weight_provider"):
                learner.set_pbrs_weight_provider(pbrs_provider)

        if args.use_cuda:
            learner.cuda()

        if args.checkpoint_path != "":
            timesteps = []
            timestep_to_load = 0

            if not os.path.isdir(args.checkpoint_path):
                logger.console_logger.info(
                    "Checkpoint directiory {} doesn't exist".format(args.checkpoint_path)
                )
                return

            load_step = str(getattr(args, "load_step", 0)).strip().lower()
            if load_step == "best":
                model_path = os.path.join(args.checkpoint_path, "best")
                meta_path = os.path.join(model_path, "best_meta.json")
                with open(meta_path, encoding="utf-8") as fh:
                    timestep_to_load = int(json.load(fh)["t_env"])
            else:
                for name in os.listdir(args.checkpoint_path):
                    full_name = os.path.join(args.checkpoint_path, name)
                    if os.path.isdir(full_name) and name.isdigit():
                        timesteps.append(int(name))
                if not timesteps:
                    raise FileNotFoundError(f"No numbered checkpoints in {args.checkpoint_path}")
                step = int(load_step)
                timestep_to_load = max(timesteps) if step == 0 else min(
                    timesteps, key=lambda x: (abs(x - step), x)
                )
                model_path = os.path.join(args.checkpoint_path, str(timestep_to_load))

            logger.console_logger.info("Loading model from {}".format(model_path))
            learner.load_models(model_path)
            runner.t_env = timestep_to_load

            if args.evaluate or args.save_replay:
                runner.log_train_stats_t = runner.t_env
                evaluate_sequential(args, runner)
                if card_runtime is not None:
                    card_runtime.build_feedback_artifacts()
                logger.log_stat("episode", runner.t_env, runner.t_env)
                logger.print_recent_stats()
                logger.console_logger.info("Finished Evaluation")
                return

        # start training
        episode = 0
        last_test_T = -args.test_interval - 1
        last_log_T = 0
        model_save_time = 0

        start_time = time.time()
        last_time = start_time

        logger.console_logger.info("Beginning training for {} timesteps".format(args.t_max))

        if card_runtime is not None and card_runtime.should_skip_training():
            logger.console_logger.info(
                "Skipping training because LLM-MARL offline TPE rejected the current reward spec."
            )
            card_runtime.build_feedback_artifacts()
            logger.console_logger.info("Finished LLM-MARL offline evaluation")
            return

        run_model_dir = os.path.join(args.local_results_path, "models", args.unique_token)

        def save_checkpoint(t_env):
            save_path = os.path.join(run_model_dir, str(t_env))
            os.makedirs(save_path, exist_ok=True)
            logger.console_logger.info("Saving models to {}".format(save_path))
            learner.save_models(save_path)

            if args.use_wandb and args.wandb_save_model:
                wandb_save_dir = os.path.join(
                    logger.wandb.dir, "models", args.unique_token, str(t_env)
                )
                os.makedirs(wandb_save_dir, exist_ok=True)
                for f in os.listdir(save_path):
                    shutil.copyfile(
                        os.path.join(save_path, f), os.path.join(wandb_save_dir, f)
                    )

        save_model_final_only = bool(getattr(args, "save_model_final_only", False))
        save_best_model = args.save_model and bool(getattr(args, "save_best_model", True))
        best_test_wr = -1.0
        best_test_ret = -float("inf")
        last_best_check_t = None
        best_meta_path = os.path.join(run_model_dir, "best", "best_meta.json")
        if save_best_model and os.path.isfile(best_meta_path):
            with open(best_meta_path, encoding="utf-8") as fh:
                best_meta = json.load(fh)
            best_test_wr = best_meta["test_battle_won_mean"]
            best_test_ret = best_meta["test_return_mean"]
        last_snapshot_t = 0
        snapshot_interval = int(pool_cfg.get("snapshot_interval", 200000) or 0)
        last_standalone_w_ep = 0
        standalone_w_interval = max(
            1, int(profile_cfg.get("refresh_episodes", 128) or 128)
        )

        while runner.t_env <= args.t_max:
            episode_batch = runner.run(test_mode=False)
            buffer.insert_episode_batch(episode_batch)

            if buffer.can_sample(args.batch_size):
                episode_sample = buffer.sample(args.batch_size)

                max_ep_t = episode_sample.max_t_filled()
                episode_sample = episode_sample[:, :max_ep_t]

                if episode_sample.device != args.device:
                    episode_sample.to(args.device)

                learner.train(episode_sample, runner.t_env, episode)

            if (
                standalone_pbrs_manager is not None
                and standalone_pbrs_manager.source == "random"
                and episode - last_standalone_w_ep >= standalone_w_interval
            ):
                standalone_pbrs_manager.update(
                    episode_count=episode, t_env=runner.t_env
                )
                last_standalone_w_ep = episode

            if (
                opponent_pool is not None
                and opponent_pool.protocol in ("p2", "pfsp", "population")
                and snapshot_interval > 0
                and runner.t_env - last_snapshot_t >= snapshot_interval
            ):
                last_snapshot_t = runner.t_env
                snap_dir = os.path.join(
                    args.local_results_path,
                    "snapshots",
                    args.unique_token,
                    str(runner.t_env),
                )
                os.makedirs(snap_dir, exist_ok=True)
                mac.save_models(snap_dir)
                opponent_pool.add_snapshot(f"policy:{snap_dir}")
                opponent_pool.save_registry(
                    os.path.join(
                        args.local_results_path,
                        "snapshots",
                        args.unique_token,
                        "opponent_pool_registry.json",
                    )
                )
                logger.console_logger.info(
                    f"Registered P2 self-play snapshot at t_env={runner.t_env}: {snap_dir}"
                )

            if card_runtime is not None:
                card_runtime.maybe_build_feedback_artifacts(runner.t_env)

            n_test_runs = max(1, args.test_nepisode // runner.batch_size)
            if (runner.t_env - last_test_T) / args.test_interval >= 1.0:
                logger.console_logger.info(
                    "t_env: {} / {}".format(runner.t_env, args.t_max)
                )
                logger.console_logger.info(
                    "Estimated time left: {}. Time passed: {}".format(
                        time_left(last_time, last_test_T, runner.t_env, args.t_max),
                        time_str(time.time() - start_time),
                    )
                )
                last_time = time.time()

                last_test_T = runner.t_env
                for _ in range(n_test_runs):
                    runner.run(test_mode=True)
                summary = getattr(runner, "last_test_summary", None)
                if (
                    save_best_model
                    and summary
                    and summary["t_env"] == runner.t_env
                    and summary["t_env"] != last_best_check_t
                ):
                    last_best_check_t = summary["t_env"]
                    result = (summary["battle_won_mean"], summary["return_mean"])
                    if result > (best_test_wr, best_test_ret):
                        best_path = _save_best_checkpoint(learner, run_model_dir, summary)
                        best_test_wr, best_test_ret = result
                        logger.console_logger.info("Saved best validation model to %s", best_path)

            log_due = runner.t_env - last_log_T >= args.log_interval
            if curriculum_designer is not None:
                test_summary = getattr(runner, "last_test_summary", None) or {}
                opponent_styles = None
                if card_runtime is not None:
                    opponent_styles = {
                        spec: card_runtime.current_opponent_style(spec)
                        for spec in curriculum_designer.known_opponents()
                    }
                update = curriculum_designer.maybe_update(
                    runner.t_env,
                    opponent_styles=opponent_styles,
                    test_source_winrate=test_summary.get("battle_won_mean"),
                )
                if update is not None or log_due:
                    for key, value in curriculum_designer.get_telemetry(runner.t_env).items():
                        logger.log_stat(key, value, runner.t_env)

            if args.save_model and not save_model_final_only and (
                runner.t_env - model_save_time >= args.save_model_interval
                or model_save_time == 0
            ):
                model_save_time = runner.t_env
                save_checkpoint(runner.t_env)

            episode += args.batch_size_run

            if log_due:
                logger.log_stat("episode", episode, runner.t_env)
                logger.print_recent_stats()
                last_log_T = runner.t_env

        if card_runtime is not None:
            card_runtime.build_feedback_artifacts()

        if opponent_pool is not None:
            opponent_pool.save_registry(
                os.path.join(
                    args.local_results_path,
                    "opponent_pool",
                    f"{args.unique_token}.json",
                )
            )

        if args.save_model and (save_model_final_only or runner.t_env > model_save_time):
            save_checkpoint(runner.t_env)

        logger.console_logger.info("Finished Training")
    finally:
        runner.close_env()


def args_sanity_check(config, _log):
    if config["use_cuda"] and not th.cuda.is_available():
        config["use_cuda"] = False
        _log.warning(
            "CUDA flag use_cuda was switched OFF automatically because no CUDA devices are available!"
        )

    if config["test_nepisode"] < config["batch_size_run"]:
        config["test_nepisode"] = config["batch_size_run"]
    else:
        config["test_nepisode"] = (
            config["test_nepisode"] // config["batch_size_run"]
        ) * config["batch_size_run"]

    return config
