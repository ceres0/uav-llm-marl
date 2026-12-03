import os
import random
from types import SimpleNamespace

import numpy as np
import torch as th
import torch.nn as nn
import torch.nn.functional as F

_STATE_DICT_CACHE = {}


def parse_opponent_spec(spec):
    """
    Parse an opponent specification string into a structured dict.

    Supported forms:
      - "attack" / "random_attack" / "explore" / "random" / "still" -> rule opponent
      - "rule:<rule_name>" -> rule opponent
      - "policy:<path>[@<step>|@latest|@best]" -> neural policy checkpoint
        Optional query suffix "?eps=0.05" sets execution epsilon.
    """
    raw = str(spec or "rule:attack").strip()
    epsilon = None
    if "?" in raw:
        raw, query = raw.split("?", 1)
        for kv in query.split("&"):
            if "=" in kv:
                k, v = kv.split("=", 1)
                if k.strip() in ("eps", "epsilon"):
                    epsilon = float(v.strip())

    if raw.startswith("policy:"):
        body = raw[len("policy:") :].strip()
        step = None
        if "@" in body:
            path_part, step_part = body.rsplit("@", 1)
            step_str = step_part.strip().lower()
            if step_str == "best":
                step = "best"
            elif step_str and step_str != "latest":
                step = int(step_str)
            body = path_part.strip()
        return {
            "kind": "policy",
            "path": body,
            "step": step,
            "epsilon": epsilon,
            "raw": str(spec),
        }

    if raw.startswith("rule:"):
        rule_name = raw[len("rule:") :].strip()
    else:
        rule_name = raw
    return {
        "kind": "rule",
        "rule_set": rule_name or "attack",
        "epsilon": epsilon,
        "raw": f"rule:{rule_name or 'attack'}",
    }


def resolve_agent_checkpoint_file(path, step=None):
    """Resolve a run directory, step directory, or direct agent.th file."""
    path = os.path.abspath(os.path.expanduser(str(path)))
    if step == "best":
        best = os.path.join(path, "best", "agent.th")
        if not os.path.isfile(best):
            raise FileNotFoundError(f"Best policy checkpoint does not exist: {best}")
        return best
    if os.path.isfile(path):
        return path

    direct = os.path.join(path, "agent.th")
    if os.path.isfile(direct) and step is None:
        return direct

    if not os.path.isdir(path):
        raise FileNotFoundError(f"Policy checkpoint path does not exist: {path}")

    timesteps = []
    for name in os.listdir(path):
        full = os.path.join(path, name)
        if os.path.isdir(full) and name.isdigit():
            if os.path.isfile(os.path.join(full, "agent.th")):
                timesteps.append(int(name))

    if not timesteps:
        if os.path.isfile(direct):
            return direct
        raise FileNotFoundError(
            f"No agent.th checkpoint found under directory: {path}"
        )

    if step is None or int(step) <= 0:
        chosen = max(timesteps)
    else:
        chosen = min(timesteps, key=lambda x: abs(x - int(step)))
    return os.path.join(path, str(chosen), "agent.th")


def _load_state_dict_cached(agent_file):
    abs_file = os.path.abspath(agent_file)
    mtime = os.path.getmtime(abs_file)
    cached = _STATE_DICT_CACHE.get(abs_file)
    if cached is not None and cached[0] == mtime:
        return cached[1]
    try:
        sd = th.load(abs_file, map_location="cpu", weights_only=True)
    except TypeError:
        sd = th.load(abs_file, map_location="cpu")
    _STATE_DICT_CACHE[abs_file] = (mtime, sd)
    return sd


class _DecentralizedActorNet(nn.Module):
    """
    Compatible loader for EPyMARL RNNAgent and PyMARL2 NRNNAgent checkpoints.
    Both share the exact state_dict keys (fc1, rnn [GRUCell or Linear], optional layer_norm, fc2).
    """

    def __init__(self, input_shape, hidden_dim, n_actions, use_rnn, use_layer_norm):
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.use_rnn = bool(use_rnn)
        self.use_layer_norm = bool(use_layer_norm)

        self.fc1 = nn.Linear(int(input_shape), self.hidden_dim)
        if self.use_rnn:
            self.rnn = nn.GRUCell(self.hidden_dim, self.hidden_dim)
        else:
            self.rnn = nn.Linear(self.hidden_dim, self.hidden_dim)
        if self.use_layer_norm:
            self.layer_norm = nn.LayerNorm(self.hidden_dim)
        self.fc2 = nn.Linear(self.hidden_dim, int(n_actions))

    def init_hidden(self, n_agents):
        return self.fc1.weight.new_zeros(int(n_agents), self.hidden_dim)

    def forward(self, inputs, hidden_state):
        x = F.relu(self.fc1(inputs))
        h_in = hidden_state.reshape(-1, self.hidden_dim)
        if self.use_rnn:
            h = self.rnn(x, h_in)
        else:
            h = F.relu(self.rnn(x))
        out = self.fc2(self.layer_norm(h) if self.use_layer_norm else h)
        return out, h


class PolicyOpponent:
    """
    Decentralized neural policy executor loaded from an EPyMARL/PyMARL2 `agent.th`.

    Auto-detects RNN vs MLP, hidden_dim, LayerNorm, obs_last_action, and obs_agent_id
    from the saved state_dict unless overridden by `alg_cfg`. Maintains its own
    per-episode RNN hidden state and canonical last-action one-hot vector.
    """

    def __init__(
        self,
        ckpt_path,
        *,
        obs_size,
        n_agents,
        n_actions,
        step=None,
        alg_cfg=None,
        epsilon=0.0,
        seed=0,
    ):
        self.agent_file = resolve_agent_checkpoint_file(ckpt_path, step=step)
        self.obs_size = int(obs_size)
        self.n_agents = int(n_agents)
        self.n_actions = int(n_actions)
        self.epsilon = float(epsilon or 0.0)
        self.rng = random.Random(int(seed))

        sd = _load_state_dict_cached(self.agent_file)
        fc1_w = sd["fc1.weight"]
        fc2_w = sd["fc2.weight"]
        self.hidden_dim = int(fc1_w.shape[0])
        self.input_shape = int(fc1_w.shape[1])
        ckpt_actions = int(fc2_w.shape[0])
        if ckpt_actions != self.n_actions:
            raise ValueError(
                f"Checkpoint {self.agent_file} has n_actions={ckpt_actions}, "
                f"expected {self.n_actions}."
            )

        self.use_rnn = "rnn.weight_ih" in sd
        self.use_layer_norm = "layer_norm.weight" in sd

        cfg = alg_cfg or {}
        if isinstance(cfg, SimpleNamespace):
            cfg = vars(cfg)
        if "obs_last_action" in cfg and "obs_agent_id" in cfg:
            self.obs_last_action = bool(cfg["obs_last_action"])
            self.obs_agent_id = bool(cfg["obs_agent_id"])
            expected_in = (
                self.obs_size
                + (self.n_actions if self.obs_last_action else 0)
                + (self.n_agents if self.obs_agent_id else 0)
            )
            if expected_in != self.input_shape:
                raise ValueError(
                    f"alg_cfg implies input_shape={expected_in}, but checkpoint "
                    f"{self.agent_file} expects {self.input_shape}."
                )
        else:
            extra = self.input_shape - self.obs_size
            if extra == 0:
                self.obs_last_action, self.obs_agent_id = False, False
            elif extra == self.n_agents:
                self.obs_last_action, self.obs_agent_id = False, True
            elif extra == self.n_actions:
                self.obs_last_action, self.obs_agent_id = True, False
            elif extra == self.n_actions + self.n_agents:
                self.obs_last_action, self.obs_agent_id = True, True
            else:
                raise ValueError(
                    f"Cannot infer obs_last_action/obs_agent_id for {self.agent_file}: "
                    f"input_shape={self.input_shape}, obs_size={self.obs_size}, "
                    f"n_agents={self.n_agents}, n_actions={self.n_actions}."
                )

        self.net = _DecentralizedActorNet(
            input_shape=self.input_shape,
            hidden_dim=self.hidden_dim,
            n_actions=self.n_actions,
            use_rnn=self.use_rnn,
            use_layer_norm=self.use_layer_norm,
        )
        self.net.load_state_dict(sd, strict=True)
        self.net.eval()

        self._agent_id_eye = th.eye(self.n_agents, dtype=th.float32)
        self.hidden_states = None
        self.last_actions_onehot = None
        self.reset()

    def seed(self, seed):
        self.rng = random.Random(int(seed))

    def reset(self):
        self.hidden_states = self.net.init_hidden(self.n_agents)
        self.last_actions_onehot = th.zeros(
            self.n_agents, self.n_actions, dtype=th.float32
        )

    @th.no_grad()
    def select_actions(self, obs_list, avail_actions_list, epsilon=None):
        """
        Choose discrete actions in canonical frame given canonical observations
        and canonical availability masks.
        """
        obs_arr = np.asarray(obs_list, dtype=np.float32)
        obs_t = th.from_numpy(obs_arr)
        parts = [obs_t]
        if self.obs_last_action:
            parts.append(self.last_actions_onehot)
        if self.obs_agent_id:
            parts.append(self._agent_id_eye)
        inputs = th.cat(parts, dim=-1)

        q_vals, self.hidden_states = self.net(inputs, self.hidden_states)

        avail_arr = np.asarray(avail_actions_list, dtype=np.int64)
        avail_t = th.from_numpy(avail_arr)
        masked_q = q_vals.clone()
        masked_q[avail_t == 0] = -1e9
        greedy_actions = masked_q.argmax(dim=-1).tolist()

        eps = self.epsilon if epsilon is None else float(epsilon)
        chosen = []
        for i, g_act in enumerate(greedy_actions):
            if eps > 0.0 and self.rng.random() < eps:
                valid_idxs = [j for j, ok in enumerate(avail_arr[i]) if ok]
                act = self.rng.choice(valid_idxs) if valid_idxs else int(g_act)
            else:
                act = int(g_act)
            chosen.append(act)

        # Update canonical last_action one-hot for next step
        self.last_actions_onehot.zero_()
        for i, act in enumerate(chosen):
            if 0 <= act < self.n_actions:
                self.last_actions_onehot[i, act] = 1.0

        return chosen
