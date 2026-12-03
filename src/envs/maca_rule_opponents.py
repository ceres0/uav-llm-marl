"""Scripted opponents for the MaCA simulator's discrete-action benchmark."""

import math
from collections import Counter


SUPPORTED_RULE_SETS = (
    "attack", "random_attack", "explore", "random", "still", "focus_fire", "kiting",
)
_TACTICAL_RULES = ("focus_fire", "kiting")


def create_rule_opponent(base_agent_cls, rule_set="attack", seed=None):
    if rule_set in _TACTICAL_RULES:
        return TacticalRuleOpponent(base_agent_cls, rule_set=rule_set, seed=seed)
    if rule_set in SUPPORTED_RULE_SETS:
        return base_agent_cls(rule_set=rule_set, seed=seed)
    raise ValueError(f"Unsupported MaCA rule_set: {rule_set!r}")


def _bearing(dx, dy):
    return math.degrees(math.atan2(dy, dx)) % 360


class TacticalRuleOpponent:
    obs_ind = "airc_homo_rule"

    def __init__(self, base_agent_cls, rule_set, seed=None):
        if rule_set not in _TACTICAL_RULES:
            raise ValueError(f"Unsupported MaCA rule_set: {rule_set!r}")
        self.rule_set = rule_set
        self._base = base_agent_cls(rule_set="attack", seed=seed)
        self.rng = self._base.rng
        self._clear_tactics()

    def get_obs_ind(self):
        return self.obs_ind

    def _clear_tactics(self):
        self._focus_target_id = None
        self._last_fire_step = {}
        self._retreat_until = {}
        self._retreat_heading = {}
        self._home_x = {}
        self._last_contact = {}

    def set_map_info(self, size_x, size_y, detector_num, fighter_num, enemy_total_num=None):
        self._base.set_map_info(size_x, size_y, detector_num, fighter_num, enemy_total_num)
        self._clear_tactics()

    def reset(self):
        self._base.reset()
        self._clear_tactics()

    def _primary_target(self, alive):
        visible = {t["id"]: t for u in alive for t in u.get("target_list", ())}
        if not visible:
            self._focus_target_id = None
            return None
        if self._focus_target_id not in visible:
            cx = sum(u["pos_x"] for u in alive) / len(alive)
            cy = sum(u["pos_y"] for u in alive) / len(alive)
            self._focus_target_id = min(visible, key=lambda tid: (
                (visible[tid]["pos_x"] - cx) ** 2 + (visible[tid]["pos_y"] - cy) ** 2, tid,
            ))
        return visible[self._focus_target_id]

    @staticmethod
    def _focus_action(unit, primary, at_cap):
        targets = unit.get("target_list", ())
        local = next((t for t in targets if t["id"] == primary["id"]), None)
        if local is not None:
            course = local["angle"]
            if at_cap:
                return course, 0, 0
        else:
            course = _bearing(primary["pos_x"] - unit["pos_x"], primary["pos_y"] - unit["pos_y"])
            if not targets or targets[0]["distance"] > 50:
                return course, 0, 0
            local = targets[0]
        dist = local["distance"]
        if dist <= 50 and unit["s_missile_left"] > 0:
            return course, local["id"], 2
        if dist <= 120 and unit["l_missile_left"] > 0:
            return course, local["id"], 1
        return course, 0, 0

    def _retreat_course(self, unit, course):
        x, y = unit["pos_x"], unit["pos_y"]
        sx, sy = self._base.size_x, self._base.size_y
        clearance = min(x, sx - x, y, sy - y)
        if clearance >= 60:
            return course
        # Blend toward the interior, increasingly strongly at the boundary.
        angle = math.radians(course)
        cx, cy = sx / 2 - x, sy / 2 - y
        norm = math.hypot(cx, cy)
        if not norm:
            return course
        mix = min(1.0, max(0.0, 1.0 - clearance / 60))
        return _bearing((1 - mix) * math.cos(angle) + mix * cx / norm,
                        (1 - mix) * math.sin(angle) + mix * cy / norm)

    def _kite_patrol(self, unit, index, step_cnt, armed):
        sx, sy = self._base.size_x, self._base.size_y
        x, y = unit["pos_x"], unit["pos_y"]
        home = self._home_x[index]
        inward = 1 if home == 0 else -1
        depth = abs(x - home) / sx
        idle = step_cnt - self._last_contact.setdefault(index, step_cnt)
        # Stagger forward searches rather than sending every fighter through the
        # center together. The other fighters fan out on the home-side wings.
        middle = self._base.fighter_num // 2
        opening_steps, watch_steps = 110, 85
        phase = 0 if step_cnt <= opening_steps else 1 + (step_cnt - opening_steps - 1) // watch_steps
        rotation = middle + (-phase if phase % 2 else phase)
        on_watch = abs(index - middle) <= 1 if phase == 0 else index == rotation % self._base.fighter_num
        scout = armed and on_watch
        if not scout:
            wing = 0.025 if index < middle else 0.975
            lateral = 1 if y < wing * sy else -1
            radial = -inward if depth > 0.035 else inward
            return _bearing(radial, lateral * 1.2)

        extension = min(0.12, max(0, idle - 30) * 0.003)
        front = 0.37 + extension
        lane = min(0.80, max(0.20, 0.5 + 0.09 * (index - middle))) * sy
        dx = home + inward * sx * front - x
        dy = lane - y
        if abs(dx) > 6 or abs(dy) > 8:
            return _bearing(dx, dy)
        return _bearing(inward, 1 if y < lane else -1)

    def _kite_action(self, unit, index, step_cnt, assigned):
        targets = unit.get("target_list", ())
        long_left, short_left = unit["l_missile_left"], unit["s_missile_left"]
        ammo = long_left + short_left
        sign = 1 if index % 2 == 0 else -1
        tid = missile = 0
        if targets:
            nearest = targets[0]
            dist, ang, tid = nearest["distance"], nearest["angle"], nearest["id"]
            self._last_contact[index] = step_cnt
            if long_left > 0 and tid not in assigned and (
                85 <= dist <= 120
                or (50 < dist < 85 and step_cnt - self._last_fire_step.get(index, -99) >= 3)
            ):
                missile = 1
            elif dist <= 50 and short_left > 0 and tid not in assigned:
                missile = 2
            if missile:
                self._last_fire_step[index] = step_cnt
                assigned.add(tid)
            if missile or dist < 118 or not ammo:
                self._retreat_until[index] = step_cnt + (25 if ammo - bool(missile) == 0 else 18)
                self._retreat_heading[index] = (ang + 180 + sign * 20) % 360

        if step_cnt < self._retreat_until.get(index, 0):
            course = self._retreat_course(unit, self._retreat_heading[index])
        elif not targets:
            course = self._kite_patrol(unit, index, step_cnt, bool(ammo))
        elif dist <= 120:
            # Hold a crossing angle just outside the retreat threshold if no shot is available.
            course = ang + sign * 60
        else:
            course = ang + sign * 35 if dist <= 150 else ang
        return course, tid if missile else 0, missile

    def get_action(self, obs_dict, step_cnt):
        base = self._base
        if step_cnt <= 1:
            self.reset()
            if self.rule_set == "focus_fire":
                for i in range(base.fighter_num):
                    unit = obs_dict[i]
                    if unit["alive"]:
                        base.explore_destination_set[i] = (base.size_x - unit["pos_x"], unit["pos_y"])

        detectors = [
            {"course": 90 if (step_cnt // 40) % 2 == 0 else 270, "r_iswork": True, "r_fre_point": 1}
            for _ in range(base.detector_num)
        ]
        alive = [obs_dict[i] for i in range(base.fighter_num) if obs_dict[i]["alive"]]
        inflight = Counter(s["target_id"] for s in obs_dict.get("strike_list", ()))
        assigned = set(inflight)
        primary = self._primary_target(alive) if self.rule_set == "focus_fire" else None
        cap = min(3, max(2, len(alive) // 2 + 1))
        fighters = []
        for i in range(base.fighter_num):
            unit = obs_dict[i]
            course, target, missile = 0, 0, 0
            if unit["alive"]:
                if primary is not None:
                    tid = primary["id"]
                    course, target, missile = self._focus_action(unit, primary, inflight[tid] >= cap)
                    if missile and target == tid:
                        inflight[tid] += 1
                elif self.rule_set == "kiting":
                    # Also initialize when this controller enters at a mid-episode switch.
                    self._home_x.setdefault(i, 0 if unit["pos_x"] < base.size_x / 2 else base.size_x)
                    course, target, missile = self._kite_action(unit, i, step_cnt, assigned)
                else:
                    course = base.choose_action_explore(obs_dict, i)[0]
            fighters.append({
                "course": int(course % 360), "r_iswork": True, "r_fre_point": 2,
                "j_iswork": True, "j_fre_point": 2, "hit_target": int(target), "missile_type": missile,
            })
        return detectors, fighters
