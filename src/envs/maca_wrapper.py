import math
import os
import random
import sys
import numpy as np

from .maca_codec import SideCodec
from .maca_policy_opponent import PolicyOpponent, parse_opponent_spec
from .maca_potential import compute_maca_potential, default_formation_distance
from .maca_rule_opponents import create_rule_opponent
from .maca_scenario import coerce_scenario_spec, default_scenario_cache_dir, materialize_map_file
from .multiagentenv import MultiAgentEnv


MAP_ALIASES = {
    "3v3": "600_600_fighter3v3",
    "fighter3v3": "600_600_fighter3v3",
    "3v3_large": "1000_1000_fighter3v3",
    "5v5": "800_800_fighter5v5",
    "fighter5v5": "800_800_fighter5v5",
    "5v5_large": "1000_1000_fighter5v5",
    "10v10": "1000_1000_fighter10v10",
    "fighter10v10": "1000_1000_fighter10v10",
    "2_10_vs_2_10": "1000_1000_2_10_vs_2_10",
    "12v12": "1000_1000_2_10_vs_2_10",
}


def _find_maca_root(maca_path=None):
    candidates = []
    if maca_path:
        candidates.append(maca_path)
    if os.environ.get("MACA_PATH"):
        candidates.append(os.environ["MACA_PATH"])

    # Relative to epymarl/src/envs/maca_wrapper.py -> workspace/MaCA
    here = os.path.dirname(os.path.abspath(__file__))
    epymarl_root = os.path.dirname(os.path.dirname(here))
    workspace_root = os.path.dirname(epymarl_root)
    candidates.extend(
        [
            os.path.join(workspace_root, "MaCA"),
            os.path.join(epymarl_root, "MaCA"),
            os.path.join(os.getcwd(), "MaCA"),
        ]
    )

    for path in candidates:
        abs_p = os.path.abspath(path)
        if os.path.isdir(os.path.join(abs_p, "environment")) and os.path.isdir(
            os.path.join(abs_p, "maps")
        ):
            return abs_p

    raise FileNotFoundError(
        "Could not locate MaCA directory. Set `env_args.maca_path` or `$MACA_PATH`."
    )


class MaCAWrapper(MultiAgentEnv):
    """
    EPyMARL MultiAgentEnv wrapper for the MaCA UAV combat arena.

    Controls Side 1 (Red) with MARL agents against Side 2 (Blue) controlled by
    either MaCA's rule-based opponent (`rule:<name>`) or a frozen neural policy
    checkpoint (`policy:<path>[@<step>]`) via symmetric x-axis mirroring (M0).

    Also supports CTDE 4-D tactical potential phi(s) (M1) and selectable reward
    profiles (`default` | `sparse` | `terminal_only`) (M6).
    """

    OWN_FEAT_DIM = SideCodec.OWN_FEAT_DIM
    ALLY_FEAT_DIM = SideCodec.ALLY_FEAT_DIM
    ENEMY_FEAT_DIM = SideCodec.ENEMY_FEAT_DIM
    STATE_UNIT_DIM = 10

    def __init__(
        self,
        map_name="3v3",
        seed=None,
        time_limit=None,
        maca_path=None,
        opponent_policy="attack",
        opponent_spec=None,
        opponent_epsilon=0.0,
        opponent_mid_switch_step=0,
        opponent_mid_switch_spec="",
        n_move_dirs=8,
        random_pos=False,
        mask_invalid_attacks=True,
        obs_share_radar=True,
        reward_profile="default",
        reward_scale=True,
        reward_scale_rate=20.0,
        reward_negative_scale=0.5,
        reward_only_positive=False,
        continuing_episode=False,
        common_reward=True,
        reward_scalarisation="sum",
        render=False,
        potential_mode="revised",
        potential_d_opt=110.0,
        potential_sigma_d=40.0,
        potential_d_safe=180.0,
        potential_d_coll=10.0,
        potential_d_form=None,
        potential_sigma_f=40.0,
        potential_awacs_safe_dist=400.0,
        *,
        scenario_cache_dir=None,
        **kwargs,
    ):
        self.maca_root = _find_maca_root(maca_path)
        env_dir = os.path.join(self.maca_root, "environment")
        for p in (self.maca_root, env_dir):
            if p not in sys.path:
                sys.path.insert(0, p)

        from interface import Environment as MaCAEnvironment
        import world.config as maca_config
        import world.position_calc as position_calc
        from agent.airc_homo_rule.agent import Agent as RuleOpponent
        from obs_construct.airc_homo_rule.construct import (
            ObsConstruct as RuleObsConstruct,
        )

        self._maca_config = maca_config
        self._position_calc = position_calc
        self._MaCAEnvironmentCls = MaCAEnvironment
        self._RuleOpponentCls = RuleOpponent
        self._RuleObsConstructCls = RuleObsConstruct

        resolved_name = MAP_ALIASES.get(str(map_name), str(map_name))
        if resolved_name.endswith(".map") and os.path.exists(resolved_name):
            self.map_path = os.path.abspath(resolved_name)
        else:
            fname = (
                resolved_name
                if resolved_name.endswith(".map")
                else f"{resolved_name}.map"
            )
            self.map_path = os.path.join(self.maca_root, "maps", fname)
        if not os.path.exists(self.map_path):
            raise FileNotFoundError(f"MaCA map file not found: {self.map_path}")

        self.map_name = map_name
        self._seed = int(seed) if seed is not None else 0
        self._scenario_rng = random.Random(self._seed)
        self.scenario_cache_dir = (
            default_scenario_cache_dir() if scenario_cache_dir is None else scenario_cache_dir
        )
        self.random_pos = bool(random_pos)
        self.render_flag = bool(render)
        self.n_move_dirs = int(n_move_dirs)
        self.move_courses = [
            int(round(360.0 * i / self.n_move_dirs)) % 360
            for i in range(self.n_move_dirs)
        ]
        self.mask_invalid_attacks = bool(mask_invalid_attacks)
        self.obs_share_radar = bool(obs_share_radar)

        self.reward_profile = str(reward_profile or "default").strip().lower()
        if self.reward_profile not in ("default", "sparse", "terminal_only"):
            raise ValueError(
                f"Invalid reward_profile: {self.reward_profile} "
                "(expected 'default', 'sparse', or 'terminal_only')"
            )
        self.reward_scale = bool(reward_scale)
        self.reward_scale_rate = float(reward_scale_rate)
        self.reward_negative_scale = float(reward_negative_scale)
        self.reward_only_positive = bool(reward_only_positive)
        self.continuing_episode = bool(continuing_episode)
        self.common_reward = bool(common_reward)
        self.reward_scalarisation = reward_scalarisation

        if self.reward_scalarisation not in ("sum", "mean"):
            raise ValueError(
                f"Invalid reward_scalarisation: {self.reward_scalarisation} (expected 'sum' or 'mean')"
            )

        # Optional PBRS potential configuration (can also be provided via kwargs["pbrs"])
        pbrs_cfg = kwargs.get("pbrs") or {}
        self.potential_mode = str(
            pbrs_cfg.get("phi_mode", potential_mode) or "revised"
        )
        self.potential_d_opt = float(pbrs_cfg.get("d_opt", potential_d_opt))
        self.potential_sigma_d = float(pbrs_cfg.get("sigma_d", potential_sigma_d))
        self.potential_d_safe = float(
            pbrs_cfg.get(
                "d_safe",
                120.0 if self.potential_mode == "legacy" else potential_d_safe,
            )
        )
        self.potential_d_coll = float(pbrs_cfg.get("d_coll", potential_d_coll))
        raw_d_form = pbrs_cfg.get("d_form", potential_d_form)
        self.potential_d_form = None if raw_d_form in (None, "", 0, 0.0) else float(raw_d_form)
        self.potential_sigma_f = float(pbrs_cfg.get("sigma_f", potential_sigma_f))
        self.potential_awacs_safe_dist = float(
            pbrs_cfg.get("awacs_safe_dist", potential_awacs_safe_dist)
        )

        # Probe map size to choose default episode_limit when time_limit is None
        from world.load_map import Map as MaCAMap

        map_meta = MaCAMap(self.map_path)
        size_x, size_y = map_meta.get_map_size()
        if time_limit is None or int(time_limit) <= 0:
            if max(size_x, size_y) <= 600:
                self.episode_limit = 200
            elif max(size_x, size_y) <= 800:
                self.episode_limit = 250
            else:
                self.episode_limit = 400
        else:
            self.episode_limit = int(time_limit)

        self._env = self._create_arena(self.map_path, self.random_pos, self._seed)

        self.l_missile_range = float(self._maca_config.get_l_missile_dis())
        self.s_missile_range = float(self._maca_config.get_s_missile_dis())
        self.max_l_missile = float(max(1, self._maca_config.get_l_missile_num()))
        self.max_s_missile = float(max(1, self._maca_config.get_s_missile_num()))
        self.max_missiles_total = self.max_l_missile + self.max_s_missile
        self._refresh_arena()

        # Side 2 opponent controller (rule or neural policy)
        self.opponent_epsilon = float(opponent_epsilon or 0.0)
        self.opponent_mid_switch_step = int(opponent_mid_switch_step or 0)
        self.opponent_mid_switch_spec = str(opponent_mid_switch_spec or "").strip()
        self._mid_switched = False
        self._policy_cache = {}
        self._rule_cache = {}
        self._opponent_kind = "rule"
        self._opponent_agent = None
        self._policy_opponent = None
        self.opponent_policy = str(opponent_policy or "attack")
        initial_spec = (
            str(opponent_spec).strip()
            if opponent_spec not in (None, "")
            else f"rule:{self.opponent_policy}"
        )
        self._base_opponent_spec = initial_spec
        self.opponent_spec = initial_spec
        self.set_opponent(initial_spec)

        self._step_cnt = 0
        self._side1_raw = None
        self._side2_raw = None
        self._obs = None
        self._last_opp_targets = []
        self._last_opp_fire_targets = []
        self._last_opp_inflight_targets = []
        self._last_step_ally_deaths = 0
        self._last_step_enemy_kills = 0
        self._last_step_isolated_deaths = 0
        self._ep_isolated_deaths = 0

        # Cumulative battle statistics
        self.battles_won = 0
        self.battles_game = 0
        self.battles_draw = 0
        self.timeouts = 0

        self.scenario_id = "source"
        self._scenario_descriptor_enabled = scenario_cache_dir is not None
        self._active_map_key = (self.map_path, self.random_pos)
        self._source_scenario = (
            self.map_path, self.random_pos,
            self.opponent_mid_switch_step, self.opponent_mid_switch_spec,
        )
        self._reset_episode_diagnostics()
        self._refresh_raw_obs()

    def _create_arena(self, map_path, random_pos, seed):
        return self._MaCAEnvironmentCls(
            map_path,
            "raw",
            "raw",
            max_step=self.episode_limit,
            render=self.render_flag,
            random_pos=random_pos,
            log=False,
            random_seed=seed,
        )

    def _refresh_arena(self):
        self.size_x, self.size_y = self._env.get_map_size()
        self.max_dist = math.hypot(self.size_x, self.size_y)
        (
            self.n_ally_detectors,
            self.n_ally_fighters,
            self.n_enemy_detectors,
            self.n_enemy_fighters,
        ) = self._env.get_unit_num()
        (
            self.ally_det_props,
            self.ally_fgt_props,
            self.enemy_det_props,
            self.enemy_fgt_props,
        ) = self._env.get_unit_property_list()

        self.n_agents = self.n_ally_detectors + self.n_ally_fighters
        self.n_enemies = self.n_enemy_detectors + self.n_enemy_fighters
        self.n_actions = 1 + self.n_move_dirs + 2 * self.n_enemies

        # M0 symmetric codecs for Side 1 (Red, canonical) and Side 2 (Blue, mirrored)
        self.side1_codec = SideCodec(
            side=1,
            mirror=False,
            size_x=self.size_x,
            size_y=self.size_y,
            ally_det_props=self.ally_det_props,
            ally_fgt_props=self.ally_fgt_props,
            n_enemies=self.n_enemies,
            n_move_dirs=self.n_move_dirs,
            l_missile_range=self.l_missile_range,
            s_missile_range=self.s_missile_range,
            max_l_missile=self.max_l_missile,
            max_s_missile=self.max_s_missile,
            mask_invalid_attacks=self.mask_invalid_attacks,
            obs_share_radar=self.obs_share_radar,
            position_calc=self._position_calc,
        )
        self.side2_codec = SideCodec(
            side=2,
            mirror=True,
            size_x=self.size_x,
            size_y=self.size_y,
            ally_det_props=self.enemy_det_props,
            ally_fgt_props=self.enemy_fgt_props,
            n_enemies=self.n_agents,
            n_move_dirs=self.n_move_dirs,
            l_missile_range=self.l_missile_range,
            s_missile_range=self.s_missile_range,
            max_l_missile=self.max_l_missile,
            max_s_missile=self.max_s_missile,
            mask_invalid_attacks=self.mask_invalid_attacks,
            obs_share_radar=self.obs_share_radar,
            position_calc=self._position_calc,
        )

        self._opponent_obs_builder = self._RuleObsConstructCls(
            self.size_x, self.size_y, self.n_enemy_detectors, self.n_enemy_fighters
        )

        # Isolated death threshold (outside X-band mutual support / 1.5 * d_form)
        d_form_eff = (
            self.potential_d_form
            if self.potential_d_form is not None
            else default_formation_distance(self.size_y, self.n_ally_fighters)
        )
        self._isolated_death_dist = max(180.0, 1.5 * d_form_eff)

    def set_opponent(self, spec):
        """
        Switch Side 2 opponent controller. Should be invoked at episode boundaries
        (or at configured mid-episode test step for E6).
        """
        parsed = parse_opponent_spec(spec)
        self.opponent_spec = parsed["raw"]
        if parsed["kind"] == "rule":
            rule_name = parsed["rule_set"]
            self._opponent_kind = "rule"
            self.opponent_policy = rule_name
            cache_key = (rule_name, int(self.size_x), int(self.size_y))
            if cache_key not in self._rule_cache:
                agent = create_rule_opponent(
                    self._RuleOpponentCls, rule_set=rule_name, seed=self._seed + 10007
                )
                agent.set_map_info(
                    self.size_x,
                    self.size_y,
                    self.n_enemy_detectors,
                    self.n_enemy_fighters,
                    enemy_total_num=self.n_agents,
                )
                self._rule_cache[cache_key] = agent
            self._opponent_agent = self._rule_cache[cache_key]
            self._policy_opponent = None
        else:
            self._opponent_kind = "policy"
            self.opponent_policy = parsed["raw"]
            cache_key = (parsed["path"], parsed["step"], parsed["epsilon"])
            if cache_key not in self._policy_cache:
                eps = (
                    parsed["epsilon"]
                    if parsed["epsilon"] is not None
                    else self.opponent_epsilon
                )
                self._policy_cache[cache_key] = PolicyOpponent(
                    parsed["path"],
                    obs_size=self.side2_codec.get_obs_size(),
                    n_agents=self.side2_codec.n_agents,
                    n_actions=self.side2_codec.get_total_actions(),
                    step=parsed["step"],
                    epsilon=eps,
                    seed=self._seed + 20011,
                )
            self._policy_opponent = self._policy_cache[cache_key]
            self._policy_opponent.reset()
            self._opponent_agent = None

    def _refresh_raw_obs(self):
        self._side1_raw, self._side2_raw = self._env.get_obs_raw()
        self._obs = self._build_all_obs()

    def _get_ally_units(self):
        return self.side1_codec._get_ally_units(self._side1_raw)

    def _collect_detected_enemies(self, ally_units):
        return self.side1_codec._collect_detected_enemies(self._side1_raw, ally_units)

    def _build_all_obs(self):
        return self.side1_codec.build_all_obs(self._side1_raw)

    def get_obs(self):
        return self._obs

    def get_obs_agent(self, agent_id):
        return self._obs[agent_id]

    def get_obs_size(self):
        return self.side1_codec.get_obs_size()

    def get_state(self):
        """Global state vector for centralized training (CTDE)."""
        state_feats = []

        o_strikes_by_attacker = {}
        o_strikes_by_target = {}
        for st in self._side1_raw["joint_obs_dict"].get("strike_list", []):
            o_strikes_by_attacker[st["attacker_id"]] = (
                o_strikes_by_attacker.get(st["attacker_id"], 0) + 1
            )
            o_strikes_by_target[st["target_id"]] = (
                o_strikes_by_target.get(st["target_id"], 0) + 1
            )

        def _append_side_units(det_list, fgt_list, strike_count_map):
            for u in det_list:
                if not u["alive"]:
                    state_feats.extend([0.0] * self.STATE_UNIT_DIM)
                else:
                    c_rad = math.radians(float(u["course"]))
                    state_feats.extend(
                        [
                            1.0,
                            float(u["pos_x"]) / self.size_x,
                            float(u["pos_y"]) / self.size_y,
                            math.cos(c_rad),
                            math.sin(c_rad),
                            1.0 if u.get("r_iswork", False) else 0.0,
                            0.0,
                            0.0,
                            0.0,
                            float(strike_count_map.get(u["id"], 0))
                            / self.max_missiles_total,
                        ]
                    )
            for u in fgt_list:
                if not u["alive"]:
                    state_feats.extend([0.0] * self.STATE_UNIT_DIM)
                else:
                    c_rad = math.radians(float(u["course"]))
                    state_feats.extend(
                        [
                            1.0,
                            float(u["pos_x"]) / self.size_x,
                            float(u["pos_y"]) / self.size_y,
                            math.cos(c_rad),
                            math.sin(c_rad),
                            1.0 if u.get("r_iswork", False) else 0.0,
                            1.0 if u.get("j_iswork", False) else 0.0,
                            float(u.get("l_missile_left", 0)) / self.max_l_missile,
                            float(u.get("s_missile_left", 0)) / self.max_s_missile,
                            float(strike_count_map.get(u["id"], 0))
                            / self.max_missiles_total,
                        ]
                    )

        _append_side_units(
            self._side1_raw["detector_obs_list"],
            self._side1_raw["fighter_obs_list"],
            o_strikes_by_attacker,
        )
        _append_side_units(
            self._side2_raw["detector_obs_list"],
            self._side2_raw["fighter_obs_list"],
            o_strikes_by_target,
        )
        state_feats.append(
            float(self._step_cnt) / float(max(1, self.episode_limit))
        )
        return np.asarray(state_feats, dtype=np.float32)

    def get_state_size(self):
        return (self.n_agents + self.n_enemies) * self.STATE_UNIT_DIM + 1

    def get_avail_actions(self):
        return self.side1_codec.get_avail_actions(self._side1_raw)

    def get_avail_agent_actions(self, agent_id):
        return self.side1_codec.get_avail_agent_actions(self._side1_raw, agent_id)

    def get_total_actions(self):
        return self.side1_codec.get_total_actions()

    def _decode_side1_actions(self, actions):
        return self.side1_codec.decode_actions(self._side1_raw, actions)

    def _shape_value(self, val):
        v = float(val)
        if v < 0.0:
            if self.reward_only_positive:
                v = 0.0
            else:
                v *= self.reward_negative_scale
        if self.reward_scale and self.reward_scale_rate > 0.0:
            v /= self.reward_scale_rate
        return v

    def _step_side2_opponent(self):
        """Compute Side 2 detector/fighter actions and decoded opponent targets."""
        if (
            self.opponent_mid_switch_step > 0
            and self.opponent_mid_switch_spec
            and not self._mid_switched
            and self._step_cnt >= self.opponent_mid_switch_step
        ):
            self._mid_switched = True
            self.set_opponent(self.opponent_mid_switch_spec)
            if self._opponent_agent is not None:
                self._opponent_agent.reset()

        opp_targets = []
        if self._opponent_kind == "rule":
            opp_obs = self._opponent_obs_builder.obs_construct(self._side2_raw)
            side2_det_act, side2_fgt_act = self._opponent_agent.get_action(
                opp_obs, self._step_cnt
            )
            for f_idx, f_act in enumerate(side2_fgt_act):
                u_info = opp_obs.get(f_idx)
                if not u_info or not u_info.get("alive", False):
                    continue
                hit_t = int(f_act.get("hit_target", 0) or 0)
                if 1 <= hit_t <= self.n_agents:
                    opp_targets.append(hit_t - 1)
            return side2_det_act, side2_fgt_act, opp_targets

        # Neural policy opponent in canonical mirrored frame
        s2_obs = self.side2_codec.build_all_obs(self._side2_raw)
        s2_avail = self.side2_codec.get_avail_actions(self._side2_raw)
        s2_actions = self._policy_opponent.select_actions(s2_obs, s2_avail)
        side2_det_act, side2_fgt_act = self.side2_codec.decode_actions(
            self._side2_raw, s2_actions
        )
        fgt_obs_list = self._side2_raw["fighter_obs_list"]
        for f_idx, f_act in enumerate(side2_fgt_act):
            if f_idx >= len(fgt_obs_list) or not fgt_obs_list[f_idx]["alive"]:
                continue
            hit_t = int(f_act.get("hit_target", 0) or 0)
            if 1 <= hit_t <= self.n_agents:
                opp_targets.append(hit_t - 1)
        return side2_det_act, side2_fgt_act, opp_targets

    def _snapshot_alive_state(self):
        a_units = (
            self._side1_raw["detector_obs_list"]
            + self._side1_raw["fighter_obs_list"]
        )
        e_units = (
            self._side2_raw["detector_obs_list"]
            + self._side2_raw["fighter_obs_list"]
        )
        a_alive = [bool(u["alive"]) for u in a_units]
        a_pos = [(float(u["pos_x"]), float(u["pos_y"])) for u in a_units]
        e_alive = [bool(u["alive"]) for u in e_units]
        return a_alive, a_pos, e_alive

    def step(self, actions):
        self._step_cnt += 1

        prev_a_alive, prev_a_pos, prev_e_alive = self._snapshot_alive_state()

        side1_det_act, side1_fgt_act = self._decode_side1_actions(actions)
        side2_det_act, side2_fgt_act, opp_targets = self._step_side2_opponent()

        self._env.step(
            side1_det_act, side1_fgt_act, side2_det_act, side2_fgt_act
        )
        self._refresh_raw_obs()

        self._last_opp_fire_targets = list(opp_targets)
        self._last_opp_inflight_targets = [
            target_id - 1
            for strike in self._side2_raw["joint_obs_dict"].get("strike_list", [])
            if 1 <= (target_id := int(strike.get("target_id", 0) or 0)) <= self.n_agents
        ]
        self._last_opp_targets = list(self._last_opp_fire_targets)

        curr_a_alive, _, curr_e_alive = self._snapshot_alive_state()

        # Compute step kills, ally deaths, and isolated deaths (for M3 & M6)
        newly_dead_allies = [
            i for i in range(self.n_agents) if prev_a_alive[i] and not curr_a_alive[i]
        ]
        newly_dead_enemies = [
            j
            for j in range(self.n_enemies)
            if prev_e_alive[j] and not curr_e_alive[j]
        ]
        if newly_dead_enemies and self._first_kill_step == -1:
            self._first_kill_step = self._step_cnt
        isolated_deaths = 0
        for idx in newly_dead_allies:
            x, y = prev_a_pos[idx]
            other_dists = [
                math.hypot(x - prev_a_pos[j][0], y - prev_a_pos[j][1])
                for j in range(self.n_agents)
                if j != idx and prev_a_alive[j]
            ]
            if other_dists and min(other_dists) > self._isolated_death_dist:
                isolated_deaths += 1
        self._last_step_ally_deaths = len(newly_dead_allies)
        self._last_step_enemy_kills = len(newly_dead_enemies)
        self._last_step_isolated_deaths = isolated_deaths
        self._ep_isolated_deaths += isolated_deaths

        (
            o_det_rew,
            o_fgt_rew,
            o_game_rew,
            _,
            _,
            e_game_rew,
        ) = self._env.get_reward()

        if self.reward_profile == "default":
            raw_agent_rews = np.concatenate([o_det_rew, o_fgt_rew]).astype(
                np.float64
            )
            shaped_agent_rews = [self._shape_value(r) for r in raw_agent_rews]
        elif self.reward_profile == "sparse":
            # M6: Keep only kills (+100), ally deaths (-100), and game win/loss
            kill_shaped = self._shape_value(100.0)
            death_shaped = self._shape_value(-100.0)
            if self.common_reward:
                shaped_agent_rews = (
                    [kill_shaped] * len(newly_dead_enemies)
                    + [death_shaped] * len(newly_dead_allies)
                )
            else:
                per_agent = [0.0] * self.n_agents
                for idx in newly_dead_allies:
                    per_agent[idx] += death_shaped
                if newly_dead_enemies:
                    share = (kill_shaped * len(newly_dead_enemies)) / float(
                        max(1, self.n_agents)
                    )
                    for idx in range(self.n_agents):
                        per_agent[idx] += share
                shaped_agent_rews = per_agent
        else:  # terminal_only
            shaped_agent_rews = [0.0] * self.n_agents

        terminated = bool(self._env.get_done())
        truncated = False
        info = {}

        ally_alive = sum(1 for flag in curr_a_alive if flag)
        enemy_alive = sum(1 for flag in curr_e_alive if flag)

        game_bonus = 0.0
        if terminated:
            self.battles_game += 1
            hit_time_limit = (
                self._step_cnt >= self.episode_limit
                and ally_alive > 0
                and enemy_alive > 0
            )
            if hit_time_limit:
                self.timeouts += 1

            info["episode_limit"] = bool(
                hit_time_limit and self.continuing_episode
            )
            info["dead_allies"] = int(self.n_agents - ally_alive)
            info["dead_enemies"] = int(self.n_enemies - enemy_alive)
            info["isolated_deaths"] = int(self._ep_isolated_deaths)
            info.update(self._episode_diagnostics(terminated=True))

            if o_game_rew > e_game_rew:
                self.battles_won += 1
                info["battle_won"] = 1
                info["battle_draw"] = 0
                info["battle_lost"] = 0
            elif o_game_rew < e_game_rew:
                info["battle_won"] = 0
                info["battle_draw"] = 0
                info["battle_lost"] = 1
            else:
                self.battles_draw += 1
                info["battle_won"] = 0
                info["battle_draw"] = 1
                info["battle_lost"] = 0

            game_bonus = self._shape_value(o_game_rew)

        if self.common_reward:
            total_r = float(sum(shaped_agent_rews) + game_bonus)
            if self.reward_scalarisation == "mean":
                total_r /= float(self.n_agents)
            reward_out = float(total_r)
        else:
            per_agent_bonus = game_bonus / float(self.n_agents)
            reward_out = [float(r + per_agent_bonus) for r in shaped_agent_rews]

        return self._obs, reward_out, terminated, truncated, info

    def _apply_scenario(self, scenario, seed):
        opponent_spec = None
        if isinstance(scenario, str) and scenario == "source":
            map_path, random_pos, switch_step, switch_spec = self._source_scenario
            scenario_id = "source"
        else:
            spec = coerce_scenario_spec(scenario)
            scenario_counts = (
                spec.n_side1_detectors, spec.n_side1_fighters, spec.n_side2_detectors, spec.n_side2_fighters,
            )
            wrapper_counts = (
                self.n_ally_detectors, self.n_ally_fighters, self.n_enemy_detectors, self.n_enemy_fighters,
            )
            if scenario_counts != wrapper_counts:
                raise ValueError(
                    "Scenario detector and fighter counts must match the wrapper teams "
                    f"(got {scenario_counts}, expected {wrapper_counts})"
                )
            map_path = materialize_map_file(spec, self.scenario_cache_dir)
            random_pos = bool(spec.random_pos)
            scenario_id = spec.scenario_id
            opponent_spec = spec.opponent_spec
            switch_step, switch_spec = spec.opponent_mid_switch_step, spec.opponent_mid_switch_spec

        current_path, current_random_pos = self._active_map_key
        map_changed = map_path != current_path
        if map_changed:
            arena_seed = int(seed) if seed is not None else self._scenario_rng.getrandbits(32)
            arena = self._create_arena(map_path, random_pos, arena_seed)
            ally_det, ally_fgt, enemy_det, enemy_fgt = arena.get_unit_num()
            if (ally_det + ally_fgt, enemy_det + enemy_fgt) != (self.n_agents, self.n_enemies):
                arena.close()
                raise ValueError("Changing the arena cannot change the wrapper team sizes")
            if (enemy_det, enemy_fgt) != (self.n_enemy_detectors, self.n_enemy_fighters):
                self._rule_cache.clear()
            self._env.close()
            self._env = arena
            self._refresh_arena()
        elif random_pos != current_random_pos:
            self._env.env.random_pos = random_pos

        self.map_path, self.random_pos = map_path, random_pos
        self._active_map_key = (map_path, random_pos)
        self.scenario_id = scenario_id
        self._scenario_descriptor_enabled = True
        self.opponent_mid_switch_step = switch_step
        self.opponent_mid_switch_spec = switch_spec
        return map_changed, opponent_spec

    def _reset_episode_diagnostics(self):
        self._first_kill_step = -1
        defaults = (
            ("l_missile_num", self._maca_config.get_l_missile_num()),
            ("s_missile_num", self._maca_config.get_s_missile_num()),
        )
        self._initial_missile_totals = tuple(
            tuple(sum(unit.get(key, default) for unit in fighters) for key, default in defaults)
            for fighters in (self.ally_fgt_props, self.enemy_fgt_props)
        )

    def _episode_diagnostics(self, terminated=False):
        fighters = self._side1_raw["fighter_obs_list"]
        l_total, s_total = self._initial_missile_totals[0]
        first_kill_step = self._first_kill_step
        if first_kill_step == -1 and terminated:
            first_kill_step = self.episode_limit
        return {
            "ally_l_missiles_left_frac": (
                sum(unit["l_missile_left"] for unit in fighters) / l_total if l_total else 0.0
            ),
            "ally_s_missiles_left_frac": (
                sum(unit["s_missile_left"] for unit in fighters) / s_total if s_total else 0.0
            ),
            "first_kill_step": first_kill_step,
        }

    def reset(self, seed=None, options=None):
        options = options if isinstance(options, dict) else {}
        scenario = options.get("scenario_spec")
        map_changed, scenario_opponent = False, None
        if scenario is not None:
            map_changed, scenario_opponent = self._apply_scenario(scenario, seed)
        opponent_override = options.get("opponent_spec")

        # Newly created opponent controllers use the current reset seed.
        if seed is not None:
            self._seed = int(seed)
        if opponent_override or scenario_opponent is not None:
            self._base_opponent_spec = str(opponent_override) if opponent_override else scenario_opponent
            self.set_opponent(self._base_opponent_spec)
        elif map_changed or self.opponent_spec != self._base_opponent_spec:
            self.set_opponent(self._base_opponent_spec)
        if seed is not None:
            self.seed(seed)

        self._mid_switched = False
        self._step_cnt = 0
        self._last_opp_targets = []
        self._last_opp_fire_targets = []
        self._last_opp_inflight_targets = []
        self._last_step_ally_deaths = 0
        self._last_step_enemy_kills = 0
        self._last_step_isolated_deaths = 0
        self._ep_isolated_deaths = 0
        self._reset_episode_diagnostics()
        self._env.reset()
        if self._opponent_agent is not None:
            self._opponent_agent.reset()
        if self._policy_opponent is not None:
            self._policy_opponent.reset()
        self._refresh_raw_obs()
        return self._obs, {}

    def render(self):
        self._env.render()

    def close(self):
        self._env.close()

    def seed(self, seed=None):
        if seed is not None:
            self._seed = int(seed)
            self._env.env.seed(self._seed)

    def save_replay(self):
        pass

    def get_potential(self):
        """CTDE 4-D tactical potential phi(s) in [0, 1]^4 (training-time only)."""
        return compute_maca_potential(
            self._side1_raw,
            self._side2_raw,
            size_y=self.size_y,
            mode=self.potential_mode,
            d_opt=self.potential_d_opt,
            sigma_d=self.potential_sigma_d,
            d_safe=self.potential_d_safe,
            d_coll=self.potential_d_coll,
            d_form=self.potential_d_form,
            sigma_f=self.potential_sigma_f,
            awacs_safe_dist=self.potential_awacs_safe_dist,
        )

    def get_stats(self):
        return {
            "battles_won": self.battles_won,
            "battles_game": self.battles_game,
            "battles_draw": self.battles_draw,
            "win_rate": (
                float(self.battles_won) / float(self.battles_game)
                if self.battles_game > 0
                else 0.0
            ),
            "timeouts": self.timeouts,
        }

    def get_card_context(self):
        """
        Centralized training-time combat context for OA-QMIX / LLM-OA-QMIX /
        LPS-OA-QMIX (never passed to decentralized actors).
        """
        ally_units = (
            self._side1_raw["detector_obs_list"]
            + self._side1_raw["fighter_obs_list"]
        )
        enemy_units = (
            self._side2_raw["detector_obs_list"]
            + self._side2_raw["fighter_obs_list"]
        )
        ally_pos = [
            (float(u["pos_x"]), float(u["pos_y"]))
            for u in ally_units
            if u["alive"]
        ]
        enemy_pos = [
            (float(u["pos_x"]), float(u["pos_y"]))
            for u in enemy_units
            if u["alive"]
        ]
        ally_alive = len(ally_pos)
        enemy_alive = len(enemy_pos)

        inv_max_dist = 1.0 / max(1e-6, self.max_dist)
        if ally_pos and enemy_pos:
            pair_dists = [
                math.hypot(ax - ex, ay - ey) * inv_max_dist
                for ax, ay in ally_pos
                for ex, ey in enemy_pos
            ]
            engage_distance = sum(pair_dists) / len(pair_dists)
        else:
            engage_distance = 0.0

        if len(enemy_pos) >= 2:
            spread_dists = []
            for i, (x1, y1) in enumerate(enemy_pos):
                for x2, y2 in enemy_pos[i + 1 :]:
                    spread_dists.append(math.hypot(x1 - x2, y1 - y2) * inv_max_dist)
            formation_spread = sum(spread_dists) / len(spread_dists)
        else:
            formation_spread = 0.0

        phi = self.get_potential()
        return {
            "ally_alive": float(ally_alive),
            "enemy_alive": float(enemy_alive),
            "ally_health_total": float(ally_alive),
            "enemy_health_total": float(enemy_alive),
            "ally_health_fraction": float(ally_alive) / float(max(1, self.n_agents)),
            "enemy_health_fraction": float(enemy_alive) / float(max(1, self.n_enemies)),
            "engage_distance": float(min(1.0, max(0.0, engage_distance))),
            "formation_spread": float(min(1.0, max(0.0, formation_spread))),
            "opponent_targets": list(self._last_opp_fire_targets),
            "opponent_inflight_targets": list(self._last_opp_inflight_targets),
            "phi": [float(v) for v in phi],
            "ally_deaths_step": int(self._last_step_ally_deaths),
            "enemy_kills_step": int(self._last_step_enemy_kills),
            "isolated_deaths_step": int(self._last_step_isolated_deaths),
            "opponent_spec": str(self.opponent_spec),
            "scenario_id": self.scenario_id,
            **self._episode_diagnostics(terminated=self._env.get_done()),
        }

    def get_card_env_descriptor(self):
        descriptor = {
            "env_name": "maca",
            "map_name": str(self.map_name),
            "reward_profile": str(self.reward_profile),
            "episode_limit": int(self.episode_limit),
            "n_agents": int(self.n_agents),
            "n_enemies": int(self.n_enemies),
            "n_actions": int(self.n_actions),
        }
        # Keep the legacy metadata schema until the scenario API is used.
        if self._scenario_descriptor_enabled:
            descriptor.update(
                scenario_id=self.scenario_id,
                size_x=int(self.size_x),
                size_y=int(self.size_y),
                random_pos=self.random_pos,
            )
        return descriptor
