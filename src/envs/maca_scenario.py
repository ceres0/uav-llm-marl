"""Scenario specifications and native map materialization for MaCA arenas."""

from dataclasses import asdict, dataclass, fields, replace
import hashlib
import json
import os
import tempfile


@dataclass(frozen=True)
class ScenarioSpec:
    scenario_id: str
    size_x: int = 800
    size_y: int = 800
    random_pos: bool = False
    ally_speed: int = 3
    enemy_speed: int = 3
    ally_l_missile: int = 2
    ally_s_missile: int = 4
    enemy_l_missile: int = 2
    enemy_s_missile: int = 4
    ally_r_band: int = 2
    ally_j_band: int = 2
    enemy_r_band: int = 2
    enemy_j_band: int = 2
    opponent_spec: str = "rule:attack"
    opponent_mid_switch_step: int = 0
    opponent_mid_switch_spec: str = ""
    n_side1_fighters: int = 5
    n_side2_fighters: int = 5
    benchmark_group: str = ""

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "ScenarioSpec":
        values = {}
        for field in fields(cls):
            if field.name not in d:
                continue
            value = d[field.name]
            if field.type is int:
                value = int(value)
            elif field.type is bool:
                value = bool(value) and not (
                    isinstance(value, str) and value.strip().lower() in ("", "0", "false")
                )
            values[field.name] = value
        return cls(**values)

    def map_signature(self) -> str:
        values = {name: getattr(self, name) for name in _MAP_FIELDS}
        return hashlib.sha256(json.dumps(values, sort_keys=True).encode("utf-8")).hexdigest()


def coerce_scenario_spec(value) -> ScenarioSpec:
    if isinstance(value, ScenarioSpec):
        return value
    if isinstance(value, dict):
        return ScenarioSpec.from_dict(value)
    raise TypeError("scenario_spec must be a ScenarioSpec or dict")


_SEEN_RULES = ("attack", "focus_fire", "kiting")
TRAIN_BOUNDS = {
    "size": (650, 950),
    "size_step": 10,
    "speed": (2, 3),
    "l_missile": (1, 3),
    "s_missile": (2, 5),
    "band": (1, 3),
    "random_pos_prob": (0.0, 0.7),
    "rules": _SEEN_RULES,
}
TRAIN_ALLOWED_OPPONENT_PREFIXES = ("policy:",)
OOD_GROUPS = ("OOD1", "OOD2", "OOD3", "OOD4", "OOD5", "OOD6")
HOLDOUT_GROUPS = ("H1", "H2", "H3", "H4", "H5", "H6")

_SIZE_FIELDS = ("size_x", "size_y")
_COUNT_FIELDS = ("n_side1_fighters", "n_side2_fighters")
_SIDES = ("ally", "enemy")
_UNIT_MAP_KEYS = {
    "speed": "speed",
    "r_band": "r_band",
    "j_band": "j_band",
    "l_missile": "l_missile_num",
    "s_missile": "s_missile_num",
}
_BOUNDED_FIELDS = {
    **dict.fromkeys(_SIZE_FIELDS, "size"),
    **{
        f"{side}_{field}": "band" if field in ("r_band", "j_band") else field
        for side in _SIDES for field in _UNIT_MAP_KEYS
    },
}
_MAP_FIELDS = (*_BOUNDED_FIELDS, *_COUNT_FIELDS)
_PHYSICAL_BOUNDS = {
    "size": (200, 2000),
    "speed": (1, 6),
    "l_missile": (0, 10),
    "s_missile": (0, 10),
    "band": (1, 4),
}


def _train_opponent_allowed(opponent: str) -> bool:
    return opponent.startswith(TRAIN_ALLOWED_OPPONENT_PREFIXES) or opponent in (
        f"rule:{rule}" for rule in TRAIN_BOUNDS["rules"]
    )


def clamp_train_scenario(spec: ScenarioSpec) -> ScenarioSpec:
    values = {}
    for name, bound in _BOUNDED_FIELDS.items():
        low, high = TRAIN_BOUNDS[bound]
        value = min(high, max(low, getattr(spec, name)))
        if bound == "size":
            step = TRAIN_BOUNDS["size_step"]
            value = ((value + step // 2) // step) * step
        values[name] = value
    if not _train_opponent_allowed(spec.opponent_spec):
        values["opponent_spec"] = "rule:attack"
    if spec.opponent_mid_switch_spec and not _train_opponent_allowed(spec.opponent_mid_switch_spec):
        values.update(opponent_mid_switch_spec="", opponent_mid_switch_step=0)
    return replace(spec, **values)


def train_bound_violations(spec: ScenarioSpec) -> list[str]:
    violations = []
    step = TRAIN_BOUNDS["size_step"]
    for name, bound in _BOUNDED_FIELDS.items():
        value = getattr(spec, name)
        low, high = TRAIN_BOUNDS[bound]
        if not low <= value <= high:
            violations.append(f"{name}={value} not in [{low}, {high}]")
        elif bound == "size" and value % step:
            violations.append(f"{name}={value} not a multiple of {step}")

    # A fixed spawn setting represents probability 0 or 1 for this scenario.
    low, high = TRAIN_BOUNDS["random_pos_prob"]
    probability = float(spec.random_pos)
    if not low <= probability <= high:
        violations.append(f"random_pos_prob={probability} not in [{low}, {high}]")
    if not _train_opponent_allowed(spec.opponent_spec):
        violations.append(f"opponent {spec.opponent_spec} not allowed")
    if spec.opponent_mid_switch_spec:
        if not _train_opponent_allowed(spec.opponent_mid_switch_spec):
            violations.append(f"mid-switch opponent {spec.opponent_mid_switch_spec} not allowed")
        if spec.opponent_mid_switch_step > 0:
            violations.append("mid-episode opponent switching not allowed")
    return violations


def validate_physical(spec: ScenarioSpec) -> None:
    for name, bound in _BOUNDED_FIELDS.items():
        value = getattr(spec, name)
        low, high = _PHYSICAL_BOUNDS[bound]
        if type(value) is not int or not low <= value <= high:
            raise ValueError(f"{name}={value} must be an integer in [{low}, {high}]")
    for side in _SIDES:
        if getattr(spec, f"{side}_l_missile") + getattr(spec, f"{side}_s_missile") < 1:
            raise ValueError(f"{side} must have at least one missile per fighter")
    minimums = {**dict.fromkeys(_COUNT_FIELDS, 1), "opponent_mid_switch_step": 0}
    for name, minimum in minimums.items():
        value = getattr(spec, name)
        if type(value) is not int or value < minimum:
            raise ValueError(f"{name}={value} must be an integer >= {minimum}")


def build_map_dict(spec: ScenarioSpec) -> dict:
    validate_physical(spec)
    data = {
        "map_name": f"scenario_{spec.map_signature()[:12]}",
        "size_x": spec.size_x,
        "size_y": spec.size_y,
    }
    for number, (side, count_field) in enumerate(zip(_SIDES, _COUNT_FIELDS), start=1):
        count = getattr(spec, count_field)
        fighter = {
            key: getattr(spec, f"{side}_{field}")
            for field, key in _UNIT_MAP_KEYS.items()
        }
        data.update({
            f"side{number}_detector_num": 0,
            f"side{number}_fighter_num": count,
            f"side{number}_detector_list": [],
            f"side{number}_fighter_list": [fighter.copy() for _ in range(count)],
        })
    return data


def materialize_map_file(spec: ScenarioSpec, cache_dir: str) -> str:
    validate_physical(spec)
    path = os.path.abspath(os.path.join(cache_dir, f"scenario_{spec.map_signature()[:16]}.map"))
    if os.path.exists(path):
        return path
    data = build_map_dict(spec)
    os.makedirs(cache_dir, exist_ok=True)
    temporary_path = f"{path}.tmp.{os.getpid()}"
    try:
        with open(temporary_path, "w", encoding="utf-8") as output:
            json.dump(data, output, sort_keys=True, indent=2)
        os.replace(temporary_path, path)
    finally:
        if os.path.exists(temporary_path):
            os.unlink(temporary_path)
    return path


def default_scenario_cache_dir() -> str:
    return os.environ.get("MACA_SCENARIO_CACHE") or os.path.join(
        tempfile.gettempdir(), "maca_scenario_cache"
    )


def _benchmark_arenas(arenas) -> list[ScenarioSpec]:
    return [
        ScenarioSpec(f"{group}_{name}__{rule}", benchmark_group=group,
                     opponent_spec=f"rule:{rule}", **parameters)
        for group, name, parameters in arenas
        for rule in _SEEN_RULES
    ]


def build_ood_benchmark_scenarios(mid_switch_step: int = 60) -> list[ScenarioSpec]:
    arenas = (
        ("ID0", "id_source_800", {}),
        ("OOD1", "ood_scale_1000", {"size_x": 1000, "size_y": 1000}),
        ("OOD2", "ood_rect_1200x600", {"size_x": 1200, "size_y": 600}),
        ("OOD3", "ood_random_spawn", {"random_pos": True}),
        ("OOD4", "ood_loadout_shift", {
            "ally_l_missile": 1, "ally_s_missile": 6,
            "enemy_l_missile": 3, "enemy_s_missile": 3, "enemy_speed": 4,
        }),
    )
    scenarios = _benchmark_arenas(arenas)
    scenarios.extend((
        ScenarioSpec("OOD5_ood_unseen_switch__random_attack",
                     benchmark_group="OOD5", opponent_spec="rule:random_attack"),
        ScenarioSpec(
            "OOD5_ood_unseen_switch__switch_kiting_to_focus",
            benchmark_group="OOD5", opponent_spec="rule:kiting",
            opponent_mid_switch_step=mid_switch_step, opponent_mid_switch_spec="rule:focus_fire",
        ),
        ScenarioSpec(
            "OOD6_ood_compound_hard__random_attack",
            benchmark_group="OOD6", size_x=1000, size_y=1000, random_pos=True,
            enemy_speed=4, enemy_l_missile=3, enemy_s_missile=3,
            opponent_spec="rule:random_attack",
        ),
    ))
    return scenarios


def build_holdout_benchmark_scenarios(mid_switch_step: int = 60) -> list[ScenarioSpec]:
    arenas = (
        ("ID0", "id_source_800", {}),
        ("H1", "holdout_tall_600x1200", {"size_x": 600, "size_y": 1200}),
        ("H2", "holdout_compact_550", {"size_x": 550, "size_y": 550}),
        ("H3", "holdout_band_drop", {"ally_r_band": 1, "ally_j_band": 1}),
        ("H4", "holdout_zero_long_close", {
            "ally_l_missile": 0, "ally_s_missile": 8, "ally_speed": 2, "enemy_speed": 3,
        }),
    )
    scenarios = _benchmark_arenas(arenas)
    scenarios.extend((
        ScenarioSpec("H5_holdout_unseen_opp__explore", benchmark_group="H5", opponent_spec="rule:explore"),
        ScenarioSpec(
            "H5_holdout_reverse_switch__focus_to_kiting", benchmark_group="H5",
            opponent_spec="rule:focus_fire", opponent_mid_switch_step=mid_switch_step,
            opponent_mid_switch_spec="rule:kiting",
        ),
        ScenarioSpec(
            "H5_holdout_late_switch__attack_to_random_attack", benchmark_group="H5",
            opponent_spec="rule:attack", opponent_mid_switch_step=mid_switch_step + 20,
            opponent_mid_switch_spec="rule:random_attack",
        ),
        ScenarioSpec(
            "H6_holdout_compound_tall__focus_to_random_attack", benchmark_group="H6",
            size_x=600, size_y=1200, random_pos=True, enemy_speed=4,
            opponent_spec="rule:focus_fire", opponent_mid_switch_step=mid_switch_step,
            opponent_mid_switch_spec="rule:random_attack",
        ),
    ))
    return scenarios
