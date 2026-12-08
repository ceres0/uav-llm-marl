"""Joint arena/opponent curriculum scheduling for MaCA training."""

from collections import deque
from dataclasses import asdict, dataclass, fields, replace
from itertools import count
import json
import math
from pathlib import Path
import random
from statistics import mean
import time

from envs.maca_scenario import (
    TRAIN_ALLOWED_OPPONENT_PREFIXES,
    TRAIN_BOUNDS,
    ScenarioSpec,
    clamp_train_scenario,
    coerce_scenario_spec,
    get_map_profile,
    normalize_map_name,
    validate_physical,
)
from .llm_client import CardLLMError, OpenAICompatibleLLMClient, extract_json_payload
from .llm_config import load_llm_config
from .opponent_profile import STYLE_CATALOG

VALID_CURRICULUM_MODES = (
    "off", "udr", "plr_only", "llm_acg", "llm_raw", "open_loop_replay", "rule_scheduler",
)
_LLM_MODES = ("llm_acg", "llm_raw")
_TRAIN_RULES = tuple(f"rule:{rule}" for rule in TRAIN_BOUNDS["rules"])
_BOUND_KEYS = {
    "size_x": "size",
    "size_y": "size",
    "random_pos_prob": "random_pos_prob",
    **{
        f"{side}_{dimension}": bound
        for side in ("ally", "enemy")
        for dimension, bound in (
            ("speed", "speed"), ("l_missile", "l_missile"), ("s_missile", "s_missile"),
            ("r_band", "band"), ("j_band", "band"),
        )
    },
}


@dataclass
class CurriculumConfig:
    enabled: bool = False
    mode: str = "off"
    warm_start_steps: int = 50000
    warm_start_winrate: float = 0.0
    collapse_pause_winrate: float = 0.20
    update_interval_steps: int = 150000
    anchor_weight: float = 0.10
    plr_weight: float = 0.20
    llm_weight: float = 0.70
    window_episodes: int = 32
    min_eval_episodes: int = 16
    too_hard_winrate: float = 0.15
    mastered_winrate: float = 0.85
    frontier_advance_winrate: float = 0.30
    proposals_per_update: int = 3
    max_pool_size: int = 9
    trust_region_size_delta: int = 150
    trust_region_random_pos_delta: float = 0.35
    trust_region_speed_delta: int = 1
    trust_region_missile_delta: int = 1
    trust_region_band_delta: int = 1
    llm_env_file: str = "config/llm/.env.llm.local"
    llm_model: str = ""
    validate_llm_on_init: bool = True
    record_calls: bool = True
    lock_default_bands: bool = False
    udr_use_anchor: bool = False
    replay_schedule_path: str = ""

    @classmethod
    def from_dict(cls, cfg: dict | None, *, fallback_llm_env_file: str = "",
                  fallback_llm_model: str = "") -> "CurriculumConfig":
        cfg = cfg or {}
        values = {field.name: cfg[field.name] for field in fields(cls) if field.name in cfg}
        values["mode"] = str(cfg.get("mode") or "off").strip().lower()
        values["llm_env_file"] = str(
            cfg.get("llm_env_file") or fallback_llm_env_file or cls.llm_env_file
        ).strip()
        values["llm_model"] = str(cfg.get("llm_model") or fallback_llm_model).strip()
        values["replay_schedule_path"] = str(cfg.get("replay_schedule_path") or "").strip()
        return cls(**values)

    def _max_delta(self) -> dict:
        deltas = {
            "size": self.trust_region_size_delta,
            "random_pos_prob": self.trust_region_random_pos_delta,
            "speed": self.trust_region_speed_delta,
            "l_missile": self.trust_region_missile_delta,
            "s_missile": self.trust_region_missile_delta,
            "band": self.trust_region_band_delta,
        }
        return {dimension: deltas[bound] for dimension, bound in _BOUND_KEYS.items()}


@dataclass(frozen=True)
class CurriculumEntry:
    entry_id: str
    size_x: int = 800
    size_y: int = 800
    random_pos_prob: float = 0.0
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
    opponent_spec: str = ""
    source: str = "anchor"
    status: str = "active"
    created_t_env: int = 0
    rationale: str = ""

    def arena_params(self) -> dict:
        return {name: getattr(self, name) for name in _BOUND_KEYS}

    def to_dict(self) -> dict:
        return asdict(self)

    def to_scenario_spec(self, rng: random.Random, opponent_spec: str, *,
                         n_side1_fighters: int = 5, n_side2_fighters: int = 5,
                         n_side1_detectors: int = 0, n_side2_detectors: int = 0) -> ScenarioSpec:
        params = self.arena_params()
        probability = params.pop("random_pos_prob")
        return ScenarioSpec(
            self.entry_id,
            **params,
            random_pos=probability > 0 and rng.random() < probability,
            opponent_spec=opponent_spec or self.opponent_spec or _TRAIN_RULES[0],
            n_side1_fighters=n_side1_fighters,
            n_side2_fighters=n_side2_fighters,
            n_side1_detectors=n_side1_detectors,
            n_side2_detectors=n_side2_detectors,
        )


_SOURCE = CurriculumEntry("source")


def _allowed_opponent(spec: str) -> bool:
    return isinstance(spec, str) and (
        spec in _TRAIN_RULES
        or any(spec.startswith(prefix) and spec[len(prefix):].strip()
               for prefix in TRAIN_ALLOWED_OPPONENT_PREFIXES)
    )


def _valid_proposal_values(proposal: dict) -> bool:
    return all(
        type(value) is int or (type(value) is float and math.isfinite(value))
        for name, value in proposal.items() if name in _BOUND_KEYS
    )


def _load_replay_rounds(schedule_path: str) -> list[list[dict]]:
    if not schedule_path:
        raise ValueError("open_loop_replay requires curriculum.replay_schedule_path")
    path = Path(schedule_path)
    if not path.is_absolute() and not path.exists():
        path = Path(__file__).resolve().parents[2] / path

    rounds = []
    try:
        with path.open(encoding="utf-8") as schedule:
            for line in schedule:
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if not isinstance(record, dict):
                    continue
                proposals = record.get("proposals")
                if isinstance(proposals, list) and proposals and all(
                    isinstance(proposal, dict) and _valid_proposal_values(proposal)
                    for proposal in proposals
                ):
                    rounds.append(proposals)
    except (OSError, UnicodeError) as exc:
        raise ValueError(f"Cannot read replay schedule {path}: {exc}") from exc
    if not rounds:
        raise ValueError(f"Replay schedule {path} contains no valid proposal rounds")
    return rounds


def zpd_regret_score(win_rate: float | None, *, status: str = "active", floor: float = 0.05) -> float:
    score = 1.0 if win_rate is None else max(floor, 1.0 - abs(win_rate - 0.5) / 0.5)
    return score * {"too_hard": 0.05, "mastered": 0.20}.get(status, 1.0)


def _clip(value, low, high):
    return min(high, max(low, value))


def _project(entry: CurriculumEntry, limits: dict, *,
             map_name: str = "5v5") -> tuple[CurriculumEntry, dict[str, tuple]]:
    before = entry.arena_params()
    values = {}
    for name, value in before.items():
        low, high = limits[name]
        clipped = _clip(value, low, high)
        if name == "random_pos_prob":
            values[name] = round(clipped, 3)
        else:
            values[name] = math.floor(clipped + 0.5)
    probability = values.pop("random_pos_prob")
    spec = clamp_train_scenario(ScenarioSpec(entry.entry_id, **values), map_name=map_name)
    for name in values:
        # The train clamp snaps size to a 10-unit grid. Keep that grid inside the trust region.
        values[name] = _clip(getattr(spec, name), *limits[name])
    values["random_pos_prob"] = probability
    values["opponent_spec"] = entry.opponent_spec if _allowed_opponent(entry.opponent_spec) else ""
    before["opponent_spec"] = entry.opponent_spec
    changes = {name: (before[name], value) for name, value in values.items() if value != before[name]}
    return replace(entry, **values), changes


def _train_limits(bounds=TRAIN_BOUNDS) -> dict:
    return {name: bounds[bound] for name, bound in _BOUND_KEYS.items()}


def _trust_limits(frontier_lo, frontier_hi, max_delta, train_limits=None, *,
                  source=_SOURCE, size_step=TRAIN_BOUNDS["size_step"]) -> dict:
    if frontier_hi is None:
        frontier_hi = frontier_lo
    limits = dict(train_limits) if train_limits is not None else _train_limits()
    deltas = {**CurriculumConfig()._max_delta(), **(max_delta or {})}
    for name, (train_lo, train_hi) in limits.items():
        baseline = getattr(source, name)
        lo = _clip(frontier_lo.get(name, baseline) - deltas[name], train_lo, train_hi)
        hi = _clip(frontier_hi.get(name, baseline) + deltas[name], train_lo, train_hi)
        if name == "random_pos_prob":
            limits[name] = (math.ceil(round(lo * 1000, 9)) / 1000,
                            math.floor(round(hi * 1000, 9)) / 1000)
        else:
            step = size_step if _BOUND_KEYS[name] == "size" else 1
            limits[name] = (math.ceil(lo / step) * step, math.floor(hi / step) * step)
    return limits


def trust_region_project(entry: CurriculumEntry, frontier_lo: dict,
                         frontier_hi: dict | None = None,
                         max_delta: dict | None = None) -> tuple[CurriculumEntry, dict[str, tuple]]:
    return _project(entry, _trust_limits(frontier_lo, frontier_hi, max_delta))


@dataclass
class _EpisodeWindow:
    scenario_features: dict
    outcomes: deque

    @property
    def win_rate(self):
        return mean(row["win_rate"] for row in self.outcomes)

    def summary(self):
        return {
            "scenario_features": self.scenario_features,
            "episodes": len(self.outcomes),
            **{key: round(mean(row[key] for row in self.outcomes), 4) for key in self.outcomes[0]},
        }


class CurriculumDesigner:
    def __init__(self, config: CurriculumConfig | dict, *, output_dir: str | None = None,
                 seed: int = 0, map_name: str = "5v5",
                 n_side1_fighters: int | None = None, n_side2_fighters: int | None = None,
                 n_side1_detectors: int | None = None, n_side2_detectors: int | None = None,
                 default_opponents: list[str] | tuple[str, ...] | None = None, llm_client=None,
                 max_radar_band: int | None = None, max_band: int | None = None):
        self.config = config if isinstance(config, CurriculumConfig) else CurriculumConfig.from_dict(config)
        if self.config.mode not in VALID_CURRICULUM_MODES:
            raise ValueError(f"Unknown curriculum mode {self.config.mode!r}")
        self.mode = self.config.mode if self.config.enabled else "off"
        self.rng = random.Random(seed)
        self.output_dir = Path(output_dir) if output_dir else None
        self._map_name = normalize_map_name(map_name)
        self._profile = get_map_profile(self._map_name)
        source = self._profile["source"]
        self._source = CurriculumEntry(
            "source", random_pos_prob=float(source["random_pos"]),
            **{name: source[name] for name in _BOUND_KEYS if name in source},
        )
        counts = dict(n_side1_fighters=n_side1_fighters, n_side2_fighters=n_side2_fighters,
                      n_side1_detectors=n_side1_detectors, n_side2_detectors=n_side2_detectors)
        self._unit_counts = {name: source[name] if value is None else value for name, value in counts.items()}
        if self.config.trust_region_size_delta == CurriculumConfig.trust_region_size_delta:
            size_delta = self._profile["trust_region_size_delta"]
            if size_delta != self.config.trust_region_size_delta:
                self.config = replace(self.config, trust_region_size_delta=size_delta)
        self._bounds = _train_limits(self._profile["train_bounds"])
        band_dims = ("ally_r_band", "enemy_r_band")
        if max_band is not None:
            band_dims += ("ally_j_band", "enemy_j_band")
        band_cap = max_band if max_band is not None else max_radar_band
        if band_cap is not None:
            for name in band_dims:
                low, high = self._bounds[name]
                self._bounds[name] = (low, min(high, band_cap))
        if self.config.lock_default_bands:
            for name in ("ally_r_band", "enemy_r_band", "ally_j_band", "enemy_j_band"):
                default = _clip(getattr(self._source, name), *self._bounds[name])
                self._bounds[name] = (default, default)
        self._available_opponents = tuple(filter(_allowed_opponent, default_opponents or _TRAIN_RULES)) or _TRAIN_RULES
        self._opp_to_anon = {}
        self._anon_to_opp = {}
        for spec in self._available_opponents:
            self._opponent_slot(spec)
        self._windows = {}
        self._recent_sampled = deque(maxlen=64)
        self._unlocked = False
        self._ever_reached_competent: bool = False
        self._paused_for_collapse = False
        self._test_source_winrate = None
        self._last_update_t_env = -1
        self.frontier_lo = self._source.arena_params()
        self.frontier_hi = self._source.arena_params()
        self.plr_pool = {}
        self.llm_frontier = {}
        self._entry_serial = count(1)
        if self.mode == "open_loop_replay":
            self._replay_rounds = _load_replay_rounds(self.config.replay_schedule_path)
            self._replay_round_idx = 0
        if self.mode == "rule_scheduler":
            self._rule_round_idx = 0
        self.reverts_count = 0
        self.reverts_history = []
        self.llm_calls = 0
        self.llm_fallbacks = 0
        self.llm_client = llm_client
        if self.mode in _LLM_MODES and self.llm_client is None and self.config.validate_llm_on_init:
            self.llm_client = self._build_llm_client()
        self._call_serial = 0
        if self.output_dir and self.config.record_calls:
            calls_dir = self.output_dir / "curriculum_llm_calls"
            self._call_serial = max((int(path.name[5:]) for path in calls_dir.glob("call_*")
                                     if path.name[5:].isdigit()), default=0)

    def _build_llm_client(self):
        try:
            cfg = load_llm_config(self.config.llm_env_file or None)
        except (OSError, ValueError) as exc:
            raise CardLLMError(f"Cannot load curriculum LLM configuration: {exc}") from exc
        cfg.model = self.config.llm_model.strip() or cfg.model
        if not cfg.base_url or "api.example.com" in cfg.base_url:
            raise CardLLMError("LLM-ACG requires a valid LLM_BASE_URL")
        if not cfg.model or cfg.model == "YOUR_MODEL_NAME_HERE":
            raise CardLLMError("LLM-ACG requires a valid LLM_MODEL")
        if cfg.provider != "ollama" and (not cfg.api_key or cfg.api_key == "YOUR_API_KEY_HERE"):
            raise CardLLMError("LLM-ACG requires a valid LLM_API_KEY")
        return OpenAICompatibleLLMClient(cfg)

    def _opponent_slot(self, spec):
        if spec not in self._opp_to_anon:
            slot = f"opp_{len(self._opp_to_anon)}"
            self._opp_to_anon[spec] = slot
            self._anon_to_opp[slot] = spec
        return self._opp_to_anon[spec]

    def known_opponents(self) -> list[str]:
        return list(self._opp_to_anon)

    def _source_windows(self):
        return [window for (scenario, _), window in self._windows.items() if scenario == "source"]

    def anchor_winrate(self) -> float:
        windows = self._source_windows()
        return mean(window.win_rate for window in windows) if windows else 0.0

    def is_active(self, t_env: int, *, test_source_winrate: float | None = None) -> bool:
        if self.mode == "off":
            return False
        if self.mode == "llm_raw":
            return True
        if test_source_winrate is not None:
            self._test_source_winrate = test_source_winrate
        cfg = self.config
        anchor_wr = self.anchor_winrate()
        source_wr = max(anchor_wr, test_source_winrate or 0.0)
        resume_wr = max(cfg.warm_start_winrate, cfg.collapse_pause_winrate + 0.15)
        self._ever_reached_competent = self._ever_reached_competent or source_wr >= resume_wr
        if not self._unlocked and t_env >= cfg.warm_start_steps:
            self._unlocked = source_wr >= cfg.warm_start_winrate
        if not self._unlocked or self.mode == "udr":
            return self._unlocked
        if self._paused_for_collapse:
            self._paused_for_collapse = anchor_wr < resume_wr
        elif (self._ever_reached_competent and source_wr < cfg.collapse_pause_winrate
              and sum(len(window.outcomes) for window in self._source_windows()) >= cfg.min_eval_episodes):
            self._paused_for_collapse = True
        return not self._paused_for_collapse

    def _random_entry(self, entry_id, limits, **metadata):
        values = {}
        for name, (low, high) in limits.items():
            if name == "random_pos_prob":
                values[name] = self.rng.uniform(low, high)
            else:
                step = self._profile["train_bounds"]["size_step"] if _BOUND_KEYS[name] == "size" else 1
                values[name] = self.rng.randrange(low, high + 1, step)
        return CurriculumEntry(entry_id, **values, **metadata)

    def _trust_limits(self):
        return _trust_limits(
            self.frontier_lo, self.frontier_hi, self.config._max_delta(), self._bounds,
            source=self._source, size_step=self._profile["train_bounds"]["size_step"],
        )

    def _random_proposals(self, t_env, number):
        limits = self._trust_limits()
        return [
            self._random_entry(f"plr_{next(self._entry_serial)}", limits,
                               source="plr_rand", created_t_env=t_env)
            for _ in range(number)
        ]

    def _project_proposal(self, entry, limits):
        entry, clips = _project(entry, limits, map_name=self._map_name)
        validate_physical(entry.to_scenario_spec(self.rng, entry.opponent_spec, **self._unit_counts))
        return entry, clips

    def _replay_proposals(self, t_env, proposal_limit):
        raw_round = self._replay_rounds[min(self._replay_round_idx, len(self._replay_rounds) - 1)]
        self._replay_round_idx += 1
        entries, clips = [], {}
        for proposal in raw_round[:proposal_limit]:
            params = self._source.arena_params()
            params.update({name: proposal[name] for name in _BOUND_KEYS if name in proposal})
            opponent = proposal.get("opponent_spec", "")
            rationale = proposal.get("rationale", "")
            entry = CurriculumEntry(
                f"replay_{next(self._entry_serial)}", **params,
                opponent_spec=opponent if opponent in self._available_opponents else "",
                source="replay", created_t_env=t_env,
                rationale=rationale if isinstance(rationale, str) else "",
            )
            entry, clipped = self._project_proposal(entry, self._bounds)
            entries.append(entry)
            clips[entry.entry_id] = clipped
        return entries, clips

    def _rule_proposals(self, t_env, proposal_limit):
        k = self._rule_round_idx
        limits = self._trust_limits()
        lo, hi = self._bounds["size_x"]
        src = self._source.size_x
        step = self._profile["train_bounds"]["size_step"]

        def snap(value):
            return int(round(value / step) * step)

        mid_lo = snap(src - (src - lo) * 2 / 3)
        mid_hi = snap(src + (hi - src) * 2 / 3)
        mild_hi = snap(src + (hi - src) / 3)
        speed = self._source.ally_speed
        speed_hi = self._bounds["enemy_speed"][1]
        ally_speed, enemy_speed = (speed - 1, speed) if speed >= 3 else (speed, min(speed_hi, speed + 1))
        rpos = round(min(0.65, 0.25 + 0.04 * k), 3)
        rpos_alt = round(max(0.0, rpos - 0.05), 3)
        shapes = (
            ((hi, hi, rpos), (lo, lo, rpos_alt)),
            ((hi, lo, rpos), (lo, hi, rpos_alt)),
            ((mid_hi, mid_hi, rpos), (mid_lo, mid_lo, rpos_alt)),
            ((mid_hi, mid_lo, rpos), (mid_lo, mid_hi, rpos_alt)),
        )[k % 4]
        combat = (
            dict(size_x=mid_hi, size_y=mid_lo, random_pos_prob=rpos,
                 ally_s_missile=self._source.ally_s_missile + 1),
            dict(size_x=src, size_y=src, random_pos_prob=rpos_alt, ally_speed=ally_speed, enemy_speed=enemy_speed),
            dict(size_x=mid_lo, size_y=mid_hi, random_pos_prob=rpos,
                 ally_l_missile=self._source.ally_l_missile - 1),
            dict(size_x=mild_hi, size_y=mild_hi, random_pos_prob=rpos_alt,
                 enemy_l_missile=self._source.enemy_l_missile + 1),
        )[k % 4]
        proposals = [dict(size_x=x, size_y=y, random_pos_prob=p) for x, y, p in shapes] + [combat]
        entries, clips = [], {}
        for params in proposals[:proposal_limit]:
            entry = CurriculumEntry(f"rule_{next(self._entry_serial)}", **{**self._source.arena_params(), **params},
                                    source="rule_sched", created_t_env=t_env)
            entry, clipped = self._project_proposal(entry, limits)
            entries.append(entry)
            clips[entry.entry_id] = clipped
        return entries, clips

    def _entry_windows(self, entry):
        return [(opponent, window) for (scenario, opponent), window in self._windows.items()
                if scenario == entry.entry_id and (not entry.opponent_spec or entry.opponent_spec == opponent)]

    def _sample_pool(self, entries, default_opponent):
        weights = []
        for entry in entries:
            opponent = entry.opponent_spec or default_opponent
            window = self._windows.get((entry.entry_id, opponent))
            win_rate = window.win_rate if window else None
            weights.append(zpd_regret_score(win_rate, status=entry.status))
        return self.rng.choices(entries, weights=weights)[0]

    def _sample_entries(self, opponents, t_env, active):
        if not active:
            return [self._source] * len(opponents)
        if self.mode == "udr":
            if self.config.udr_use_anchor:
                anchor_weight = _clip(self.config.anchor_weight, 0.0, 1.0)
                return [
                    self._source if self.rng.random() < anchor_weight
                    else self._random_entry("udr", self._bounds, source="plr_rand")
                    for _ in opponents
                ]
            return [self._random_entry("udr", self._bounds, source="plr_rand") for _ in opponents]

        available = set(self._available_opponents)
        plr = [entry for entry in self.plr_pool.values() if not entry.opponent_spec or entry.opponent_spec in available]
        llm = [entry for entry in self.llm_frontier.values() if not entry.opponent_spec or entry.opponent_spec in available]
        if self.mode == "llm_raw":
            return [self.rng.choice(llm) if llm else self._source for _ in opponents]
        if not plr and self.mode == "plr_only" and self.config.max_pool_size > 0:
            plr = self._random_proposals(t_env, 1)
            self._add_entries(self.plr_pool, plr)
        if not plr and not llm:
            return [self._source] * len(opponents)

        anchor_weight = _clip(self.config.anchor_weight, 0.0, 1.0)
        llm_share = float(bool(llm))
        if plr and llm:
            total = self.config.plr_weight + self.config.llm_weight
            llm_share = self.config.llm_weight / total if total > 0 else 0.5
        entries = []
        for opponent in opponents:
            draw = self.rng.random()
            if draw < anchor_weight:
                entries.append(self._source)
            else:
                plr_cutoff = 1.0 - (1.0 - anchor_weight) * llm_share
                pool = plr if draw < plr_cutoff else llm
                entries.append(self._sample_pool(pool, opponent))
        return entries

    def sample_batch(self, batch_size: int, t_env: int, *, opponent_pool=None,
                     available_opponents=None) -> list[ScenarioSpec]:
        if available_opponents is not None:
            available = list(filter(_allowed_opponent, available_opponents))
        elif opponent_pool is not None:
            available = [*getattr(opponent_pool, "rules", ()),
                         *getattr(opponent_pool, "self_snapshots", ()),
                         *getattr(opponent_pool, "other_policies", ())]
        else:
            available = list(filter(_allowed_opponent, self.known_opponents()))
        if opponent_pool is not None:
            opponents = opponent_pool.sample_batch(batch_size)
            if available_opponents is None:
                available = [*available, *opponents]
        else:
            opponents = [self.rng.choice(available or _TRAIN_RULES) for _ in range(batch_size)]
        self._available_opponents = tuple(dict.fromkeys(filter(_allowed_opponent, available))) or _TRAIN_RULES
        for opponent in self._available_opponents:
            self._opponent_slot(opponent)

        active = self.is_active(t_env, test_source_winrate=self._test_source_winrate)
        entries = self._sample_entries(opponents, t_env, active)
        batch = []
        for entry, opponent in zip(entries, opponents):
            if entry is not self._source and opponent not in self._available_opponents:
                opponent = self.rng.choice(self._available_opponents)
            batch.append(entry.to_scenario_spec(self.rng, entry.opponent_spec or opponent, **self._unit_counts))
        self._recent_sampled.extend(batch)
        return batch

    def record_episode(self, spec: ScenarioSpec | dict, info: dict, *, ep_len: int = 0,
                       mean_engage_distance: float = 0.0, card_context: dict | None = None) -> None:
        if self.mode == "off":
            return
        spec = coerce_scenario_spec(spec)
        context = card_context or {}
        opponent = context.get("opponent_spec") or spec.opponent_spec
        self._opponent_slot(opponent)
        key = (spec.scenario_id, opponent)
        entry = self.plr_pool.get(spec.scenario_id) or self.llm_frontier.get(spec.scenario_id)
        features = entry.arena_params() if entry else {
            name: getattr(spec, name) if name != "random_pos_prob" else float(spec.random_pos)
            for name in _BOUND_KEYS
        }
        if spec.scenario_id == "udr":
            # UDR has no persistent entries. Retain recent physical settings under its shared ID.
            key = (("udr", *features.values()), opponent)
            if key not in self._windows:
                udr_keys = [item for item in self._windows if isinstance(item[0], tuple)]
                if len(udr_keys) >= max(1, self.config.max_pool_size):
                    del self._windows[udr_keys[0]]
        if key not in self._windows:
            self._windows[key] = _EpisodeWindow(features, deque(maxlen=max(1, self.config.window_episodes)))
        won = bool(info.get("battle_won"))
        draw = bool(info.get("battle_draw"))
        self._windows[key].outcomes.append({
            "win_rate": float(won),
            "draw_rate": float(draw),
            "mean_ep_len": float(ep_len),
            "isolated_loss_rate": float(not won and not draw and info.get("isolated_deaths", 0) > 0),
            "mean_first_kill_step": float(info.get("first_kill_step", context.get("first_kill_step", ep_len))),
            "mean_ally_l_left_frac": float(info.get("ally_l_missiles_left_frac", context.get("ally_l_missiles_left_frac", 0.0))),
            "mean_ally_s_left_frac": float(info.get("ally_s_missiles_left_frac", context.get("ally_s_missiles_left_frac", 0.0))),
            "mean_engage_distance": float(mean_engage_distance),
        })

    def _add_entries(self, pool, entries):
        pool.update((entry.entry_id, entry) for entry in entries)
        limit = max(0, self.config.max_pool_size)
        while len(self.plr_pool) + len(self.llm_frontier) > limit:
            pools = (self.plr_pool, self.llm_frontier)
            # Preserve both sampling branches when there is room for at least one entry in each.
            candidates = [(branch, entry) for branch in pools if len(branch) > 1 or limit < 2
                          for entry in branch.values()]
            branch, evicted = min(candidates, key=lambda pair: (
                {"too_hard": 0, "mastered": 1, "active": 2}[pair[1].status],
                pair[1].created_t_env,
            ))
            del branch[evicted.entry_id]
            self._windows = {key: window for key, window in self._windows.items() if key[0] != evicted.entry_id}

    def _audit(self, t_env):
        cfg = self.config
        source_observed = bool(self._source_windows()) or self._test_source_winrate is not None
        source_wr = max(self.anchor_winrate(), self._test_source_winrate or 0.0)
        resume_wr = max(cfg.warm_start_winrate, cfg.collapse_pause_winrate + 0.15)
        if source_observed and source_wr >= resume_wr:
            self._ever_reached_competent = True
        cold_start = source_observed and (not self._ever_reached_competent or source_wr < cfg.too_hard_winrate)
        reverts = []
        for pool in (self.plr_pool, self.llm_frontier):
            for entry in list(pool.values()):
                windows = [(opponent, window) for opponent, window in self._entry_windows(entry)
                           if len(window.outcomes) >= cfg.min_eval_episodes]
                if not windows:
                    continue
                win_rate = mean(window.win_rate for _, window in windows)
                params = entry.arena_params()
                if win_rate >= cfg.frontier_advance_winrate and win_rate >= cfg.too_hard_winrate:
                    for name, value in params.items():
                        self.frontier_lo[name] = min(self.frontier_lo[name], value)
                        self.frontier_hi[name] = max(self.frontier_hi[name], value)
                if entry.status == "too_hard":
                    continue
                if win_rate < cfg.too_hard_winrate:
                    if cold_start:
                        continue
                    pool[entry.entry_id] = replace(entry, status="too_hard")
                    self.reverts_count += 1
                    halfstep, _ = _project(CurriculumEntry(
                        f"revert_{next(self._entry_serial)}",
                        **{name: (getattr(self._source, name) + value) / 2 for name, value in params.items()},
                        opponent_spec=entry.opponent_spec, source="revert_halfstep", created_t_env=t_env,
                        rationale="Reduced the arena shift after a below-ZPD win rate.",
                    ), self._bounds, map_name=self._map_name)
                    reverts.append(halfstep)
                    self.reverts_history.append({
                        "t_env": t_env,
                        "cause": "below_zpd",
                        "win_rate": round(win_rate, 4),
                        "failure_diagnostics": [
                            {"opponent_slot": self._opponent_slot(opponent), **window.summary()}
                            for opponent, window in windows
                        ],
                        "reverted_scenario_features": halfstep.arena_params(),
                    })
                else:
                    status = "mastered" if win_rate > cfg.mastered_winrate else "active"
                    pool[entry.entry_id] = replace(entry, status=status)
        self._add_entries(self.plr_pool, reverts)
        return reverts

    def _prompt_windows(self):
        source_windows, other_windows = [], []
        for (scenario, opponent), window in self._windows.items():
            if scenario == "source":
                source_windows.append((opponent, window, "source", "anchor"))
                continue

            if scenario in self.llm_frontier:
                entry = self.llm_frontier[scenario]
                role = "llm_frontier"
                priority = (0, 0, 0)
            else:
                entry = self.plr_pool.get(scenario)
                role = "plr_pool" if entry else "other"
                episodes = len(window.outcomes)
                created_t_env = entry.created_t_env if entry else 0
                if entry and episodes >= self.config.min_eval_episodes:
                    priority = (1, -created_t_env, window.win_rate)
                else:
                    priority = (2, -episodes, -created_t_env)
            status = entry.status if entry else "unknown"
            other_windows.append((priority, (opponent, window, role, status)))

        other_windows.sort(key=lambda item: item[0])
        return source_windows + [row for _, row in other_windows[:12]]

    def _prompts(self, styles, proposal_limit):
        def opponent_fields(opponent):
            style = styles.get(opponent, "unknown")
            return {"opponent_slot": self._opponent_slot(opponent),
                    "inferred_style": style if isinstance(style, str) and style in STYLE_CATALOG else "unknown"}

        def round_float(value):
            return round(value, 4) if isinstance(value, float) else value

        system_prompt = (
            "Design an adaptive multi-agent training curriculum using anonymized rollout telemetry. "
            "Propose diverse, progressively harder arenas inside allowed_intervals. Target the Zone of "
            "Proximal Development (ZPD), with an expected win rate of 0.40 to 0.65, to build generalization "
            "across arenas.\n"
            "size_x and size_y are arena width and height. random_pos_prob is the probability of randomized "
            "spawn positions. ally_l_missile and enemy_l_missile are long-range quotas. ally_s_missile and "
            "enemy_s_missile are short-range quotas. ally_speed and enemy_speed are movement speeds. "
            "*_r_band and *_j_band are discrete sensor and jamming tiers.\n"
            "Anti-crutch rule. When anchor_win_rate >= 0.40 or test_source_win_rate >= 0.40, require "
            "ally_l_missile <= source_defaults.ally_l_missile, enemy_l_missile >= source_defaults.enemy_l_missile, "
            "and enemy_speed >= ally_speed. Raising ally_s_missile is allowed with default or reduced "
            "ally_l_missile to train close-range engagement.\n"
            "Balanced ZPD Portfolio Rule. To keep training win rate in the ZPD and avoid over-handicapping, "
            "use asymmetric missile or speed handicaps (ally_l_missile < enemy_l_missile or "
            "ally_speed < enemy_speed) in at most one proposal per round. Avoid combining both a speed handicap "
            "and a long-range missile handicap in the same proposal unless prior single-axis adjustments reached "
            "win_rate >= 0.55. Keep symmetric default combat loadouts in the remaining proposals "
            "(at least two of three), with ally_l_missile == enemy_l_missile == "
            "source_defaults.ally_l_missile, ally_speed == enemy_speed == source_defaults.ally_speed, "
            "default short-range quotas, default bands, and opponent_slot omitted. Across rounds, use "
            "unexplored_coverage and active_pool_diffs to rotate symmetric proposals across all four arena shapes. "
            "Choose among large square (size_x == size_y > source_defaults.size_x), compact square "
            "(size_x == size_y < source_defaults.size_x), wide rectangular (size_x > size_y), and tall rectangular "
            "(size_y > size_x). Pair these shapes with progressively higher random_pos_prob toward "
            "allowed_intervals.random_pos_prob[1].\n"
            "Use the optional single proposal with a combat adjustment or opponent pin to address diagnosed "
            "weaknesses. Across rounds, rotate across unexplored combat axes in unexplored_coverage. Alternate "
            "among speed asymmetry (ally_speed < enemy_speed), long-range quota shifts (lower ally_l_missile or "
            "higher enemy_l_missile), close-range quota shifts (adjusted ally_s_missile, for example when "
            "mean_ally_s_left_frac > 0.75), or pinning an anonymized opp_i slot only when a single inferred_style "
            "shows a clear outlier, such as high draw_rate or low win_rate. Omit opponent_slot by default so each "
            "arena is practiced against all opponents.\n"
            "Use current_frontier and unexplored_coverage to explore uncovered regions of allowed_intervals. "
            "Avoid settings that triggered previous_reverts. Vary geometry, spawns, and missile or speed "
            "loadouts before lowering ally_r_band "
            "or ally_j_band below source_defaults. Band drops can abruptly push win rates below the ZPD.\n"
            "When single-axis shifts in windows reach win_rate >= 0.55, combine 2 to 3 stress dimensions, "
            "such as arena scale and spawn randomization. Reserve combat adjustments for the optional proposal.\n"
            f"Give 1 to {proposal_limit} materially distinct proposals. Each must differ from source_defaults, "
            "and the other proposals. Use the preceding frontier and recent replay entries in active_pool_diffs "
            "to guide diversity.\n"
            'Return only a JSON object with a string "diagnosis" and a list "proposals". '
            'Each proposal uses numeric values for fields in allowed_intervals, an optional "opponent_slot", and a '
            'string "rationale". Omitted arena fields use source_defaults. '
            'Keep "diagnosis" to 2 to 3 sentences and at most 60 words, with no step-by-step deliberation. '
            'Keep each "rationale" to at most 25 words.'
        )
        intervals = self._bounds if self.mode == "llm_raw" else self._trust_limits()
        source_defaults = self._source.arena_params()
        unexplored_coverage = {}
        for name in _BOUND_KEYS:
            train_lo, train_hi = self._bounds[name]
            frontier_lo, frontier_hi = self.frontier_lo[name], self.frontier_hi[name]
            if frontier_lo > train_lo or frontier_hi < train_hi:
                unexplored_coverage[name] = {
                    "frontier": [round_float(frontier_lo), round_float(frontier_hi)],
                    "train_bounds": [round_float(value) for value in self._bounds[name]],
                    "allowed_now": [round_float(value) for value in intervals[name]],
                }

        active_plr = sorted(
            (entry for entry in self.plr_pool.values() if entry.status != "too_hard"),
            key=lambda entry: entry.created_t_env, reverse=True,
        )
        active_entries = [("llm_frontier", entry) for entry in self.llm_frontier.values()]
        active_entries.extend(("plr_pool", entry) for entry in active_plr[:6])
        test_winrate = self._test_source_winrate
        payload = {
            "opponents": [opponent_fields(opponent) for opponent in self._available_opponents],
            "windows": [
                {**opponent_fields(opponent), **window.summary(), "scenario_role": role, "status": status}
                for opponent, window, role, status in self._prompt_windows()
            ],
            "source_defaults": source_defaults,
            "anchor_win_rate": round(self.anchor_winrate(), 4),
            "test_source_win_rate": round(test_winrate, 4) if test_winrate is not None else None,
            "train_bounds": {name: list(bounds) for name, bounds in self._bounds.items()},
            "current_frontier": {"lo": dict(self.frontier_lo), "hi": dict(self.frontier_hi)},
            "unexplored_coverage": unexplored_coverage,
            "active_pool_diffs": [
                {
                    "entry_id": entry.entry_id,
                    "pool": pool,
                    "status": entry.status,
                    "diff": {name: round_float(value) for name, value in entry.arena_params().items()
                             if value != source_defaults[name]},
                    "opponent_slot": self._opponent_slot(entry.opponent_spec) if entry.opponent_spec else "",
                }
                for pool, entry in active_entries
            ],
            "previous_reverts": self.reverts_history[-6:],
            "allowed_intervals": intervals,
        }
        windows = payload["windows"]
        user_prompt = json.dumps(payload, sort_keys=True, allow_nan=False, separators=(",", ":"))
        while len(user_prompt) >= 12000 and windows and windows[-1]["scenario_role"] != "source":
            windows.pop()
            user_prompt = json.dumps(payload, sort_keys=True, allow_nan=False, separators=(",", ":"))
        return system_prompt, user_prompt

    def _parse_proposals(self, payload, t_env, proposal_limit):
        if not isinstance(payload, dict) or not isinstance(payload.get("diagnosis"), str):
            raise CardLLMError("Curriculum response requires a diagnosis string")
        proposals = payload.get("proposals")
        if not isinstance(proposals, list):
            raise CardLLMError("Curriculum response requires a proposals list")

        def signature(entry):
            return (tuple(sorted(entry.arena_params().items())), entry.opponent_spec)

        source_defaults = self._source.arena_params()
        source_signature = signature(self._source)
        seen = set()
        entries, clips = [], {}
        limits = self._bounds if self.mode == "llm_raw" else self._trust_limits()
        for proposal in proposals[:proposal_limit]:
            if not isinstance(proposal, dict):
                continue
            slot = proposal.get("opponent_slot")
            opponent = self._anon_to_opp.get(slot, "") if isinstance(slot, str) else ""
            if opponent not in self._available_opponents:
                opponent = ""
            values = {name: proposal[name] for name in _BOUND_KEYS if name in proposal}
            if not _valid_proposal_values(proposal):
                continue
            if not values and not opponent:
                continue
            rationale = proposal.get("rationale", "")
            entry = CurriculumEntry(f"llm_{next(self._entry_serial)}", **{**source_defaults, **values},
                                    opponent_spec=opponent, source="llm", created_t_env=t_env,
                                    rationale=rationale if isinstance(rationale, str) else "")
            entry, clipped = self._project_proposal(entry, limits)
            projected_signature = signature(entry)
            if projected_signature == source_signature or projected_signature in seen:
                continue
            seen.add(projected_signature)
            entries.append(entry)
            clips[entry.entry_id] = clipped
        if not entries:
            raise CardLLMError("Curriculum response contained no valid non-source proposals")
        return entries, clips

    def _append_jsonl(self, name, record):
        if self.output_dir:
            self.output_dir.mkdir(parents=True, exist_ok=True)
            with (self.output_dir / name).open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")

    def _llm_proposals(self, t_env, styles):
        self.llm_calls += 1
        self._call_serial += 1
        call_id = f"call_{self._call_serial:04d}"
        proposal_limit = max(1, min(3, self.config.proposals_per_update))
        system_prompt = user_prompt = response = error = ""
        usage = {}
        payload = None
        started = time.perf_counter()
        try:
            system_prompt, user_prompt = self._prompts(styles, proposal_limit)
            if self.llm_client is None:
                self.llm_client = self._build_llm_client()
            result = self.llm_client.complete_json(system_prompt, user_prompt)
            content = result if isinstance(result, str) else result.content
            if not isinstance(content, str):
                response = repr(content)
                raise CardLLMError("Curriculum response content must be text")
            response = content
            usage = getattr(result, "token_usage", {}) or {}
            payload = extract_json_payload(response)
            entries, clips = self._parse_proposals(payload, t_env, proposal_limit)
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
            self.llm_fallbacks += 1
            entries, clips = self._random_proposals(t_env, self.config.proposals_per_update), {}
        call = {
            "call_id": call_id, "t_env": t_env, "status": "error" if error else "ok",
            "error": error, "latency_seconds": time.perf_counter() - started,
            "token_usage": usage, "fallback_used": bool(error),
        }
        if self.output_dir and self.config.record_calls:
            path = self.output_dir / "curriculum_llm_calls" / call_id
            path.mkdir(parents=True, exist_ok=False)
            (path / "prompt.txt").write_text(f"{system_prompt}\n\n{user_prompt}\n", encoding="utf-8")
            (path / "response.txt").write_text(response, encoding="utf-8")
            if error:
                (path / "error.txt").write_text(error + "\n", encoding="utf-8")
            else:
                (path / "parsed.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
            self._append_jsonl("curriculum_llm_calls.jsonl", call)
        return entries, clips, call

    def maybe_update(self, t_env: int, *, opponent_styles: dict[str, str] | None = None,
                     test_source_winrate: float | None = None) -> dict | None:
        if not self.is_active(t_env, test_source_winrate=test_source_winrate):
            return None
        if self._last_update_t_env >= 0 and t_env - self._last_update_t_env < self.config.update_interval_steps:
            return None
        self._last_update_t_env = t_env
        previous_revert_count = self.reverts_count
        reverts, proposals, clips = [], [], {}
        call = None
        if self.mode in ("plr_only", "llm_acg", "open_loop_replay", "rule_scheduler"):
            reverts = self._audit(t_env)
        if self.mode == "plr_only":
            proposals = self._random_proposals(t_env, self.config.proposals_per_update)
            self._add_entries(self.plr_pool, proposals)
        elif self.mode in (*_LLM_MODES, "open_loop_replay", "rule_scheduler"):
            if self.mode == "open_loop_replay":
                proposals, clips = self._replay_proposals(t_env, max(1, self.config.proposals_per_update))
            elif self.mode == "rule_scheduler":
                proposals, clips = self._rule_proposals(t_env, max(1, self.config.proposals_per_update))
                self._rule_round_idx += 1
            else:
                proposals, clips, call = self._llm_proposals(t_env, opponent_styles or {})
            if self.mode == "llm_raw":
                self._windows = {key: window for key, window in self._windows.items()
                                 if key[0] not in self.llm_frontier}
                self.llm_frontier.clear()
                self._add_entries(self.llm_frontier, proposals)
            elif call and call["fallback_used"]:
                self._add_entries(self.plr_pool, proposals)
            else:
                prev = list(self.llm_frontier.values())
                self.llm_frontier.clear()
                if prev:
                    self._add_entries(self.plr_pool, prev)
                self._add_entries(self.llm_frontier, proposals)
        summary = {
            "t_env": t_env, "mode": self.mode, "anchor_winrate": self.anchor_winrate(),
            "test_source_winrate": test_source_winrate,
            "frontier_lo": dict(self.frontier_lo), "frontier_hi": dict(self.frontier_hi),
            "proposals": [entry.to_dict() for entry in proposals], "clipped_dims": clips,
            "reverts": [entry.to_dict() for entry in reverts],
            "revert_diagnostics": self.reverts_history[previous_revert_count:],
            "pool_size": len(self.plr_pool) + len(self.llm_frontier),
            "fallback_used": bool(call and call["fallback_used"]), "error": call["error"] if call else "",
            "call_id": call["call_id"] if call else None,
        }
        self._append_jsonl("curriculum_history.jsonl", summary)
        return summary

    def get_telemetry(self, t_env: int) -> dict[str, float]:
        recent = self._recent_sampled or [ScenarioSpec("source", **self._profile["source"])]
        return {
            "curr/active": float(self.is_active(t_env, test_source_winrate=self._test_source_winrate)),
            "curr/pool_size": float(len(self.plr_pool) + len(self.llm_frontier)),
            "curr/anchor_wr": float(self.anchor_winrate()),
            "curr/mean_size_x": float(mean(spec.size_x for spec in recent)),
            "curr/mean_size_y": float(mean(spec.size_y for spec in recent)),
            "curr/random_pos_rate": float(mean(int(spec.random_pos) for spec in recent)),
            "curr/reverts": float(self.reverts_count),
            "curr/llm_calls": float(self.llm_calls),
            "curr/llm_fallbacks": float(self.llm_fallbacks),
        }
