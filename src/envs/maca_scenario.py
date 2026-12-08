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
    n_side1_detectors: int = 0
    n_side2_detectors: int = 0

    def to_dict(self) -> dict:
        values = asdict(self)
        if not (self.n_side1_detectors or self.n_side2_detectors):
            for name in _DETECTOR_FIELDS:
                del values[name]
        return values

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
        # Fighter-only scenarios keep their original native map names and cache paths.
        if not (self.n_side1_detectors or self.n_side2_detectors):
            for name in _DETECTOR_FIELDS:
                del values[name]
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


def _map_profile(size, speed, fighters, train_bounds, trust_region_size_delta=150, *, detectors=0):
    return {
        "source": {
            "size_x": size, "size_y": size, "random_pos": False,
            "ally_speed": speed, "enemy_speed": speed,
            "ally_l_missile": 2, "ally_s_missile": 4,
            "enemy_l_missile": 2, "enemy_s_missile": 4,
            "ally_r_band": 2, "ally_j_band": 2, "enemy_r_band": 2, "enemy_j_band": 2,
            "n_side1_detectors": detectors, "n_side2_detectors": detectors,
            "n_side1_fighters": fighters, "n_side2_fighters": fighters,
        },
        "train_bounds": train_bounds,
        "trust_region_size_delta": trust_region_size_delta,
    }


MAP_PROFILES = {
    "3v3": _map_profile(600, 3, 3, {**TRAIN_BOUNDS, "size": (450, 750)}, 100),
    "5v5": _map_profile(800, 3, 5, TRAIN_BOUNDS),
    "10v10": _map_profile(1000, 2, 10, {**TRAIN_BOUNDS, "size": (800, 1200), "speed": (1, 3)}),
    "2_10_vs_2_10": _map_profile(1000, 3, 10, {**TRAIN_BOUNDS, "size": (800, 1200)}, detectors=2),
}
_MAP_ALIASES = {
    "fighter3v3": "3v3", "600_600_fighter3v3": "3v3",
    "fighter5v5": "5v5", "800_800_fighter5v5": "5v5",
    "fighter10v10": "10v10", "1000_1000_fighter10v10": "10v10",
    "12v12": "2_10_vs_2_10", "1000_1000_2_10_vs_2_10": "2_10_vs_2_10",
}


def normalize_map_name(map_name: str) -> str:
    canonical = _MAP_ALIASES.get(map_name, map_name)
    if canonical not in MAP_PROFILES:
        raise ValueError(f"Unknown MaCA map profile {map_name!r}")
    return canonical


def get_map_profile(map_name: str = "5v5") -> dict:
    return MAP_PROFILES[normalize_map_name(map_name)]


TRAIN_ALLOWED_OPPONENT_PREFIXES = ("policy:",)
OOD_GROUPS = ("OOD1", "OOD2", "OOD3", "OOD4", "OOD5", "OOD6")
HOLDOUT_GROUPS = ("H1", "H2", "H3", "H4", "H5", "H6")

_SIZE_FIELDS = ("size_x", "size_y")
_FIGHTER_FIELDS = ("n_side1_fighters", "n_side2_fighters")
_DETECTOR_FIELDS = ("n_side1_detectors", "n_side2_detectors")
_MIXED_FIGHTER_J_BANDS = (2, 2, 2, 2, 2, 2, 2, 2, 0, 1)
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
_MAP_FIELDS = (*_BOUNDED_FIELDS, *_FIGHTER_FIELDS, *_DETECTOR_FIELDS)
_PHYSICAL_BOUNDS = {
    "size": (200, 2000),
    "speed": (1, 6),
    "l_missile": (0, 10),
    "s_missile": (0, 10),
    "band": (1, 4),
}


def _train_opponent_allowed(opponent: str, bounds: dict) -> bool:
    return opponent.startswith(TRAIN_ALLOWED_OPPONENT_PREFIXES) or opponent in (
        f"rule:{rule}" for rule in bounds["rules"]
    )


def clamp_train_scenario(spec: ScenarioSpec, *, map_name: str = "5v5") -> ScenarioSpec:
    bounds = get_map_profile(map_name)["train_bounds"]
    values = {}
    for name, bound in _BOUNDED_FIELDS.items():
        low, high = bounds[bound]
        value = min(high, max(low, getattr(spec, name)))
        if bound == "size":
            step = bounds["size_step"]
            value = ((value + step // 2) // step) * step
        values[name] = value
    if not _train_opponent_allowed(spec.opponent_spec, bounds):
        values["opponent_spec"] = "rule:attack"
    if spec.opponent_mid_switch_spec and not _train_opponent_allowed(spec.opponent_mid_switch_spec, bounds):
        values.update(opponent_mid_switch_spec="", opponent_mid_switch_step=0)
    return replace(spec, **values)


def train_bound_violations(spec: ScenarioSpec, *, map_name: str = "5v5") -> list[str]:
    bounds = get_map_profile(map_name)["train_bounds"]
    violations = []
    step = bounds["size_step"]
    for name, bound in _BOUNDED_FIELDS.items():
        value = getattr(spec, name)
        low, high = bounds[bound]
        if not low <= value <= high:
            violations.append(f"{name}={value} not in [{low}, {high}]")
        elif bound == "size" and value % step:
            violations.append(f"{name}={value} not a multiple of {step}")

    # A fixed spawn setting represents probability 0 or 1 for this scenario.
    low, high = bounds["random_pos_prob"]
    probability = float(spec.random_pos)
    if not low <= probability <= high:
        violations.append(f"random_pos_prob={probability} not in [{low}, {high}]")
    if not _train_opponent_allowed(spec.opponent_spec, bounds):
        violations.append(f"opponent {spec.opponent_spec} not allowed")
    if spec.opponent_mid_switch_spec:
        if not _train_opponent_allowed(spec.opponent_mid_switch_spec, bounds):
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
    minimums = {
        **dict.fromkeys(_FIGHTER_FIELDS, 1),
        **dict.fromkeys(_DETECTOR_FIELDS, 0),
        "opponent_mid_switch_step": 0,
    }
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
    for number, side in enumerate(_SIDES, start=1):
        n_detectors = getattr(spec, f"n_side{number}_detectors")
        n_fighters = getattr(spec, f"n_side{number}_fighters")
        fighter = {
            key: getattr(spec, f"{side}_{field}")
            for field, key in _UNIT_MAP_KEYS.items()
        }
        fighters = [fighter.copy() for _ in range(n_fighters)]
        if n_detectors == 2 and n_fighters == len(_MIXED_FIGHTER_J_BANDS):
            for unit, base_band in zip(fighters, _MIXED_FIGHTER_J_BANDS):
                unit["j_band"] = min(base_band, fighter["j_band"])
        data.update({
            f"side{number}_detector_num": n_detectors,
            f"side{number}_fighter_num": n_fighters,
            f"side{number}_detector_list": [
                {"speed": 1, "r_band": min(index % 2, fighter["r_band"])}
                for index in range(n_detectors)
            ],
            f"side{number}_fighter_list": fighters,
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


_BENCHMARK_GEOMETRY = {
    # Source size: (OOD square, OOD wide dimensions, holdout square).
    600: (800, (900, 450), 400),
    800: (1000, (1200, 600), 550),
    1000: (1300, (1400, 750), 700),
}


def _benchmark_arenas(source, arenas) -> list[ScenarioSpec]:
    return [
        replace(source, scenario_id=f"{group}_{name}__{rule}", benchmark_group=group,
                opponent_spec=f"rule:{rule}", **parameters)
        for group, name, parameters in arenas
        for rule in _SEEN_RULES
    ]


def build_ood_benchmark_scenarios(mid_switch_step: int = 60, *, map_name: str = "5v5") -> list[ScenarioSpec]:
    source = ScenarioSpec("source", **get_map_profile(map_name)["source"])
    large, (wide_x, wide_y), _ = _BENCHMARK_GEOMETRY[source.size_x]
    arenas = (
        ("ID0", f"id_source_{source.size_x}", {}),
        ("OOD1", f"ood_scale_{large}", {"size_x": large, "size_y": large}),
        ("OOD2", f"ood_rect_{wide_x}x{wide_y}", {"size_x": wide_x, "size_y": wide_y}),
        ("OOD3", "ood_random_spawn", {"random_pos": True}),
        ("OOD4", "ood_loadout_shift", {
            "ally_l_missile": 1, "ally_s_missile": 6,
            "enemy_l_missile": 3, "enemy_s_missile": 3, "enemy_speed": 4,
        }),
    )
    scenarios = _benchmark_arenas(source, arenas)
    scenarios.extend((
        replace(source, scenario_id="OOD5_ood_unseen_switch__random_attack",
                benchmark_group="OOD5", opponent_spec="rule:random_attack"),
        replace(
            source, scenario_id="OOD5_ood_unseen_switch__switch_kiting_to_focus",
            benchmark_group="OOD5", opponent_spec="rule:kiting",
            opponent_mid_switch_step=mid_switch_step, opponent_mid_switch_spec="rule:focus_fire",
        ),
        replace(
            source, scenario_id="OOD6_ood_compound_hard__random_attack",
            benchmark_group="OOD6", size_x=large, size_y=large, random_pos=True,
            enemy_speed=4, enemy_l_missile=3, enemy_s_missile=3,
            opponent_spec="rule:random_attack",
        ),
    ))
    return scenarios


def build_holdout_benchmark_scenarios(mid_switch_step: int = 60, *, map_name: str = "5v5") -> list[ScenarioSpec]:
    source = ScenarioSpec("source", **get_map_profile(map_name)["source"])
    _, (tall_y, tall_x), compact = _BENCHMARK_GEOMETRY[source.size_x]
    arenas = (
        ("ID0", f"id_source_{source.size_x}", {}),
        ("H1", f"holdout_tall_{tall_x}x{tall_y}", {"size_x": tall_x, "size_y": tall_y}),
        ("H2", f"holdout_compact_{compact}", {"size_x": compact, "size_y": compact}),
        ("H3", "holdout_band_drop", {"ally_r_band": 1, "ally_j_band": 1}),
        ("H4", "holdout_zero_long_close", {
            "ally_l_missile": 0, "ally_s_missile": 8, "ally_speed": source.ally_speed - 1,
        }),
    )
    scenarios = _benchmark_arenas(source, arenas)
    scenarios.extend((
        replace(source, scenario_id="H5_holdout_unseen_opp__explore",
                benchmark_group="H5", opponent_spec="rule:explore"),
        replace(
            source, scenario_id="H5_holdout_reverse_switch__focus_to_kiting", benchmark_group="H5",
            opponent_spec="rule:focus_fire", opponent_mid_switch_step=mid_switch_step,
            opponent_mid_switch_spec="rule:kiting",
        ),
        replace(
            source, scenario_id="H5_holdout_late_switch__attack_to_random_attack", benchmark_group="H5",
            opponent_spec="rule:attack", opponent_mid_switch_step=mid_switch_step + 20,
            opponent_mid_switch_spec="rule:random_attack",
        ),
        replace(
            source, scenario_id="H6_holdout_compound_tall__focus_to_random_attack", benchmark_group="H6",
            size_x=tall_x, size_y=tall_y, random_pos=True, enemy_speed=4,
            opponent_spec="rule:focus_fire", opponent_mid_switch_step=mid_switch_step,
            opponent_mid_switch_spec="rule:random_attack",
        ),
    ))
    return scenarios
