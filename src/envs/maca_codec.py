import math
import numpy as np


class SideCodec:
    """
    Symmetric observation, action-mask, and action-decoding codec for MaCA.

    Maps either Side 1 (Red, mirror=False) or Side 2 (Blue, mirror=True) into a
    canonical Red-side frame via horizontal reflection across x = size_x / 2:
        x' = size_x - x
        y' = y
        course' = (180 - course) mod 360

    Unit IDs and target IDs are preserved because MaCA spawns units along the
    same y-ordering on both sides.
    """

    OWN_FEAT_DIM = 14
    ALLY_FEAT_DIM = 10
    ENEMY_FEAT_DIM = 13

    def __init__(
        self,
        *,
        side,
        mirror,
        size_x,
        size_y,
        ally_det_props,
        ally_fgt_props,
        n_enemies,
        n_move_dirs=8,
        l_missile_range=120.0,
        s_missile_range=50.0,
        max_l_missile=2.0,
        max_s_missile=4.0,
        mask_invalid_attacks=True,
        obs_share_radar=True,
        position_calc=None,
    ):
        self.side = int(side)
        self.mirror = bool(mirror)
        self.size_x = float(size_x)
        self.size_y = float(size_y)
        self.max_dist = math.hypot(self.size_x, self.size_y)

        self.ally_det_props = list(ally_det_props)
        self.ally_fgt_props = list(ally_fgt_props)
        self.n_ally_detectors = len(self.ally_det_props)
        self.n_ally_fighters = len(self.ally_fgt_props)
        self.n_agents = self.n_ally_detectors + self.n_ally_fighters
        self.n_enemies = int(n_enemies)

        self.n_move_dirs = int(n_move_dirs)
        self.move_courses = [
            int(round(360.0 * i / self.n_move_dirs)) % 360
            for i in range(self.n_move_dirs)
        ]
        self.n_actions = 1 + self.n_move_dirs + 2 * self.n_enemies

        self.l_missile_range = float(l_missile_range)
        self.s_missile_range = float(s_missile_range)
        self.max_l_missile = float(max(1.0, max_l_missile))
        self.max_s_missile = float(max(1.0, max_s_missile))
        self.max_missiles_total = self.max_l_missile + self.max_s_missile

        self.mask_invalid_attacks = bool(mask_invalid_attacks)
        self.obs_share_radar = bool(obs_share_radar)
        self._position_calc = position_calc

        # Precompute canonical <-> world discrete move index permutation
        self._mirror_move_map = []
        for c in self.move_courses:
            mc = (180 - c) % 360
            best_idx = min(
                range(self.n_move_dirs),
                key=lambda j: abs(((self.move_courses[j] - mc + 180) % 360) - 180),
            )
            self._mirror_move_map.append(best_idx)

    def tx(self, x):
        return self.size_x - float(x) if self.mirror else float(x)

    def ty(self, y):
        return float(y)

    def tc_deg(self, course_deg):
        c = float(course_deg)
        return (180.0 - c) % 360.0 if self.mirror else c % 360.0

    def canon_to_world_course(self, canon_course_deg):
        if self.mirror:
            return int(round(180.0 - float(canon_course_deg))) % 360
        return int(round(float(canon_course_deg))) % 360

    def mirror_action_index(self, action_idx):
        """Map an action index across horizontal reflection (involution)."""
        act = int(action_idx)
        if 1 <= act <= self.n_move_dirs:
            return 1 + self._mirror_move_map[act - 1]
        return act

    def get_obs_size(self):
        return (
            self.OWN_FEAT_DIM
            + max(0, self.n_agents - 1) * self.ALLY_FEAT_DIM
            + self.n_enemies * self.ENEMY_FEAT_DIM
        )

    def get_total_actions(self):
        return self.n_actions

    def _get_ally_units(self, side_raw):
        det_list = side_raw["detector_obs_list"]
        fgt_list = side_raw["fighter_obs_list"]
        units = []
        for idx, d in enumerate(det_list):
            units.append(("detector", idx, d, self.ally_det_props[idx]))
        for idx, f in enumerate(fgt_list):
            units.append(("fighter", idx, f, self.ally_fgt_props[idx]))
        return units

    def _collect_detected_enemies(self, side_raw, ally_units):
        team_detected = {}
        detector_seen_ids = set()

        for u_type, _, u_obs, _ in ally_units:
            if not u_obs["alive"]:
                continue
            for item in u_obs.get("r_visible_list", []):
                eid = item["id"]
                team_detected[eid] = item
                if u_type == "detector" and u_obs.get("r_iswork", False):
                    detector_seen_ids.add(eid)

        for item in side_raw["joint_obs_dict"].get("passive_detection_enemy_list", []):
            eid = item["id"]
            if eid not in team_detected:
                team_detected[eid] = item

        return team_detected, detector_seen_ids

    def _angle_cal(self, x1, y1, x2, y2):
        if self._position_calc is not None:
            return self._position_calc.angle_cal(x1, y1, x2, y2)
        angle = math.degrees(math.atan2(y2 - y1, x2 - x1))
        if angle < 0:
            angle += 360.0
        return int(angle)

    def _distance(self, x1, y1, x2, y2):
        if self._position_calc is not None:
            return self._position_calc.get_distance(x1, y1, x2, y2)
        return math.hypot(x2 - x1, y2 - y1)

    def build_all_obs(self, side_raw):
        ally_units = self._get_ally_units(side_raw)
        team_detected, _ = self._collect_detected_enemies(side_raw, ally_units)
        strike_targets = {
            st["target_id"]
            for st in side_raw["joint_obs_dict"].get("strike_list", [])
        }

        obs_size = self.get_obs_size()
        all_obs = []

        for agent_id, (u_type, _, u_obs, u_prop) in enumerate(ally_units):
            if not u_obs["alive"]:
                all_obs.append(np.zeros(obs_size, dtype=np.float32))
                continue

            feats = []
            own_x = self.tx(u_obs["pos_x"])
            own_y = self.ty(u_obs["pos_y"])
            own_course_rad = math.radians(self.tc_deg(u_obs["course"]))
            is_fighter = 1.0 if u_type == "fighter" else 0.0
            speed_norm = float(u_prop.get("speed", 3.0)) / 5.0
            r_work = 1.0 if u_obs.get("r_iswork", False) else 0.0
            r_fp_norm = float(u_obs.get("r_fre_point", 0)) / 20.0

            if u_type == "fighter":
                j_work = 1.0 if u_obs.get("j_iswork", False) else 0.0
                j_fp_norm = float(u_obs.get("j_fre_point", 0)) / 21.0
                l_left = float(u_obs.get("l_missile_left", 0)) / self.max_l_missile
                s_left = float(u_obs.get("s_missile_left", 0)) / self.max_s_missile
                striking_cnt = (
                    float(len(u_obs.get("striking_list", [])))
                    / self.max_missiles_total
                )
            else:
                j_work = 0.0
                j_fp_norm = 0.0
                l_left = 0.0
                s_left = 0.0
                striking_cnt = 0.0

            # 1. Own features (14 dims)
            feats.extend(
                [
                    1.0,
                    own_x / self.size_x,
                    own_y / self.size_y,
                    math.cos(own_course_rad),
                    math.sin(own_course_rad),
                    is_fighter,
                    speed_norm,
                    r_work,
                    r_fp_norm,
                    j_work,
                    j_fp_norm,
                    l_left,
                    s_left,
                    striking_cnt,
                ]
            )

            # 2. Allied features ((n_agents - 1) * 10 dims)
            for other_id, (o_type, _, o_obs, _) in enumerate(ally_units):
                if other_id == agent_id:
                    continue
                if not o_obs["alive"]:
                    feats.extend([0.0] * self.ALLY_FEAT_DIM)
                    continue
                dx = self.tx(o_obs["pos_x"]) - own_x
                dy = self.ty(o_obs["pos_y"]) - own_y
                dist = math.hypot(dx, dy)
                bearing = math.atan2(dy, dx)
                o_course_rad = math.radians(self.tc_deg(o_obs["course"]))
                o_l = (
                    float(o_obs.get("l_missile_left", 0)) / self.max_l_missile
                    if o_type == "fighter"
                    else 0.0
                )
                o_s = (
                    float(o_obs.get("s_missile_left", 0)) / self.max_s_missile
                    if o_type == "fighter"
                    else 0.0
                )
                feats.extend(
                    [
                        1.0,
                        dx / self.size_x,
                        dy / self.size_y,
                        dist / self.max_dist,
                        math.cos(bearing),
                        math.sin(bearing),
                        math.cos(o_course_rad),
                        math.sin(o_course_rad),
                        o_l,
                        o_s,
                    ]
                )

            # 3. Enemy features (n_enemies * 13 dims)
            self_visible_map = {
                item["id"]: item for item in u_obs.get("r_visible_list", [])
            }
            self_jam_ids = {item["id"] for item in u_obs.get("j_recv_list", [])}

            for k in range(self.n_enemies):
                eid = k + 1
                vis_self = (
                    1.0 if (eid in self_visible_map or eid in self_jam_ids) else 0.0
                )
                enemy_info = (
                    team_detected.get(eid)
                    if self.obs_share_radar
                    else self_visible_map.get(eid)
                )
                if enemy_info is None:
                    feats.extend([0.0] * self.ENEMY_FEAT_DIM)
                    continue

                ex = self.tx(enemy_info["pos_x"])
                ey = self.ty(enemy_info["pos_y"])
                dx = ex - own_x
                dy = ey - own_y
                dist = math.hypot(dx, dy)
                world_ang = math.atan2(dy, dx)
                rel_ang = world_ang - own_course_rad
                in_l_range = 1.0 if dist <= self.l_missile_range else 0.0
                in_s_range = 1.0 if dist <= self.s_missile_range else 0.0
                e_is_fighter = 1.0 if enemy_info.get("type", 1) == 1 else 0.0
                under_strike = 1.0 if eid in strike_targets else 0.0

                feats.extend(
                    [
                        vis_self,
                        1.0,
                        dx / self.size_x,
                        dy / self.size_y,
                        dist / self.max_dist,
                        math.cos(world_ang),
                        math.sin(world_ang),
                        math.cos(rel_ang),
                        math.sin(rel_ang),
                        in_l_range,
                        in_s_range,
                        e_is_fighter,
                        under_strike,
                    ]
                )

            all_obs.append(np.asarray(feats, dtype=np.float32))

        return all_obs

    def get_avail_agent_actions(self, side_raw, agent_id):
        ally_units = self._get_ally_units(side_raw)
        u_type, _, u_obs, u_prop = ally_units[agent_id]

        if not u_obs["alive"]:
            return [1] + [0] * (self.n_actions - 1)

        avail = [0] * self.n_actions
        own_x = self.tx(u_obs["pos_x"])
        own_y = self.ty(u_obs["pos_y"])
        speed = float(u_prop.get("speed", 3.0))

        # Check valid movement headings in canonical frame (exact invariant under x -> W - x)
        move_valid_any = False
        for m_idx, course in enumerate(self.move_courses):
            nx = own_x + round(math.cos(math.radians(course)) * speed)
            ny = own_y + round(math.sin(math.radians(course)) * speed)
            if 0.0 <= nx <= self.size_x and 0.0 <= ny <= self.size_y:
                avail[1 + m_idx] = 1
                move_valid_any = True
        if not move_valid_any:
            for m_idx in range(self.n_move_dirs):
                avail[1 + m_idx] = 1

        if u_type != "fighter":
            return avail

        l_left = int(u_obs.get("l_missile_left", 0))
        s_left = int(u_obs.get("s_missile_left", 0))
        if l_left <= 0 and s_left <= 0:
            return avail

        if not self.mask_invalid_attacks:
            for k in range(self.n_enemies):
                if l_left > 0:
                    avail[1 + self.n_move_dirs + k] = 1
                if s_left > 0:
                    avail[1 + self.n_move_dirs + self.n_enemies + k] = 1
            return avail

        team_detected, detector_seen_ids = self._collect_detected_enemies(
            side_raw, ally_units
        )
        own_radar_map = {
            item["id"]: item for item in u_obs.get("r_visible_list", [])
        }
        own_jam_ids = (
            {item["id"] for item in u_obs.get("j_recv_list", [])}
            if u_obs.get("j_iswork", False)
            else set()
        )

        world_own_x = float(u_obs["pos_x"])
        world_own_y = float(u_obs["pos_y"])

        for k in range(self.n_enemies):
            eid = k + 1
            can_lock = (
                (u_obs.get("r_iswork", False) and eid in own_radar_map)
                or (eid in own_jam_ids and eid in team_detected)
                or (eid in detector_seen_ids)
            )
            if not can_lock:
                continue
            target_info = own_radar_map.get(eid) or team_detected.get(eid)
            if target_info is None:
                continue
            dist = self._distance(
                world_own_x, world_own_y, target_info["pos_x"], target_info["pos_y"]
            )
            if l_left > 0 and dist <= self.l_missile_range:
                avail[1 + self.n_move_dirs + k] = 1
            if s_left > 0 and dist <= self.s_missile_range:
                avail[1 + self.n_move_dirs + self.n_enemies + k] = 1

        return avail

    def get_avail_actions(self, side_raw):
        return [
            self.get_avail_agent_actions(side_raw, i) for i in range(self.n_agents)
        ]

    def decode_actions(self, side_raw, actions):
        ally_units = self._get_ally_units(side_raw)
        team_detected, _ = self._collect_detected_enemies(side_raw, ally_units)

        det_actions = []
        fgt_actions = []

        for agent_id, act_raw in enumerate(actions):
            act = int(act_raw)
            u_type, _, u_obs, _ = ally_units[agent_id]
            own_x = u_obs["pos_x"]
            own_y = u_obs["pos_y"]
            cur_course = int(u_obs["course"]) % 360

            if not u_obs["alive"] or act == 0:
                if u_type == "detector":
                    det_actions.append(
                        {"course": cur_course, "r_iswork": False, "r_fre_point": 0}
                    )
                else:
                    fgt_actions.append(
                        {
                            "course": cur_course,
                            "r_iswork": False,
                            "r_fre_point": 0,
                            "j_iswork": False,
                            "j_fre_point": 0,
                            "hit_target": 0,
                            "missile_type": 0,
                        }
                    )
                continue

            if 1 <= act <= self.n_move_dirs:
                canon_course = self.move_courses[act - 1]
                chosen_course = self.canon_to_world_course(canon_course)
                if u_type == "detector":
                    det_actions.append(
                        {"course": chosen_course, "r_iswork": True, "r_fre_point": 1}
                    )
                else:
                    fgt_actions.append(
                        {
                            "course": chosen_course,
                            "r_iswork": True,
                            "r_fre_point": 2,
                            "j_iswork": True,
                            "j_fre_point": 2,
                            "hit_target": 0,
                            "missile_type": 0,
                        }
                    )
            else:
                att_offset = act - (1 + self.n_move_dirs)
                if att_offset < self.n_enemies:
                    target_id = att_offset + 1
                    missile_type = 1
                else:
                    target_id = (att_offset - self.n_enemies) + 1
                    missile_type = 2

                own_radar_map = {
                    item["id"]: item for item in u_obs.get("r_visible_list", [])
                }
                t_info = own_radar_map.get(target_id) or team_detected.get(target_id)
                if t_info is not None:
                    if self.mirror:
                        # Compute in canonical frame and reflect back so int() truncation is exact mirror
                        canon_angle = self._angle_cal(
                            self.tx(own_x),
                            self.ty(own_y),
                            self.tx(t_info["pos_x"]),
                            self.ty(t_info["pos_y"]),
                        )
                        chosen_course = self.canon_to_world_course(canon_angle)
                    else:
                        chosen_course = self._angle_cal(
                            own_x, own_y, t_info["pos_x"], t_info["pos_y"]
                        )
                else:
                    chosen_course = cur_course

                if u_type == "detector":
                    det_actions.append(
                        {"course": chosen_course, "r_iswork": True, "r_fre_point": 1}
                    )
                else:
                    fgt_actions.append(
                        {
                            "course": chosen_course,
                            "r_iswork": True,
                            "r_fre_point": 2,
                            "j_iswork": True,
                            "j_fre_point": 2,
                            "hit_target": target_id,
                            "missile_type": missile_type,
                        }
                    )

        return det_actions, fgt_actions
