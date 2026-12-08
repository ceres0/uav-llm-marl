"""Training-only opponent modelling for the MaCA benchmark."""

import torch as th
from torch import nn


ENEMY_STATE_TARGET_DIM_PER_UNIT = 7
ENEMY_ACTION_TARGET_DIM_PER_UNIT = 4


def extract_maca_enemy_targets(
    states: th.Tensor, n_agents: int, n_enemies: int, unit_dim: int = 10
) -> dict[str, th.Tensor]:
    """Convert [B, T, state_dim] into flattened per-enemy targets at T-1 steps."""
    expected_dim = (n_agents + n_enemies) * unit_dim + 1
    if states.ndim != 3 or states.shape[1] < 2 or states.shape[-1] != expected_dim:
        raise ValueError(
            f"Expected MaCA states of shape [B, T >= 2, {expected_dim}], "
            f"got {tuple(states.shape)}"
        )
    if unit_dim < 9:
        raise ValueError("MaCA unit features must include missile counts at indices 7 and 8")

    enemies = states[..., n_agents * unit_dim : -1].unflatten(-1, (n_enemies, unit_dim))
    current, following = enemies[:, :-1], enemies[:, 1:]
    state_target = current[..., [0, 1, 2, 3, 4, 7, 8]]
    alive_both = ((current[..., :1] > 0.5) & (following[..., :1] > 0.5)).to(states.dtype)
    # A unit's entire state is zeroed on death, so its inventory delta is invalid.
    fired = (current[..., 7:9] - following[..., 7:9] > 1e-4).to(states.dtype)
    action_target = th.cat((following[..., 3:5], fired), dim=-1) * alive_both
    return {
        "state_target": state_target.flatten(start_dim=2),
        "action_target": action_target.flatten(start_dim=2),
        "action_mask": alive_both.expand_as(action_target).flatten(start_dim=2),
    }


def _masked_mse(pred: th.Tensor, target: th.Tensor, mask: th.Tensor) -> th.Tensor:
    mask = mask.expand_as(pred)
    count = mask.sum()
    # Empty masks contribute a differentiable zero.
    return ((pred - target).square() * mask).sum() / count.masked_fill(count == 0, 1)


class LIAMEncoder(nn.Module):
    """Pool shared per-agent recurrent streams into one causal embedding per step."""

    def __init__(self, obs_dim: int, n_actions: int, hidden_dim: int = 64, embed_dim: int = 8):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.fc = nn.Linear(obs_dim + n_actions, hidden_dim)
        self.rnn = nn.GRUCell(hidden_dim, hidden_dim)
        self.project = nn.Linear(hidden_dim, embed_dim)

    def forward(self, obs: th.Tensor, actions_onehot: th.Tensor) -> th.Tensor:
        batch_size, _, n_agents, _ = obs.shape
        last_actions = th.cat(
            (th.zeros_like(actions_onehot[:, :1]), actions_onehot[:, :-1]), dim=1
        )
        inputs = self.fc(th.cat((obs, last_actions), dim=-1)).relu()
        hidden = inputs.new_zeros(batch_size * n_agents, self.hidden_dim)
        pooled = []
        for x_t in inputs.unbind(dim=1):
            hidden = self.rnn(x_t.reshape_as(hidden), hidden)
            pooled.append(hidden.reshape(batch_size, n_agents, self.hidden_dim).mean(dim=1))
        return self.project(th.stack(pooled, dim=1)).sigmoid()


class LIAMOpponentModel(nn.Module):
    """Reconstruct privileged state and action targets from the causal embedding."""

    def __init__(
        self, obs_dim: int, n_actions: int, n_enemies: int, hidden_dim: int = 64, embed_dim: int = 8
    ):
        super().__init__()
        self.encoder = LIAMEncoder(obs_dim, n_actions, hidden_dim, embed_dim)
        self.decoder = nn.Sequential(nn.Linear(embed_dim, hidden_dim), nn.ReLU())
        self.state_head = nn.Linear(hidden_dim, n_enemies * ENEMY_STATE_TARGET_DIM_PER_UNIT)
        self.action_head = nn.Linear(hidden_dim, n_enemies * ENEMY_ACTION_TARGET_DIM_PER_UNIT)

    def encode(self, obs: th.Tensor, actions_onehot: th.Tensor) -> th.Tensor:
        return self.encoder(obs, actions_onehot)

    def decode(self, z: th.Tensor) -> tuple[th.Tensor, th.Tensor]:
        features = self.decoder(z)
        return self.state_head(features), self.action_head(features)

    def compute_recon_loss(
        self, z_t: th.Tensor, targets: dict[str, th.Tensor], step_mask: th.Tensor
    ) -> tuple[th.Tensor, dict[str, float]]:
        pred_state, pred_action = self.decode(z_t)
        state_loss = _masked_mse(pred_state, targets["state_target"], step_mask)
        action_loss = _masked_mse(
            pred_action, targets["action_target"], step_mask * targets["action_mask"]
        )
        loss = state_loss + action_loss
        return loss, {
            "liam_recon_loss": loss.item(),
            "liam_state_loss": state_loss.item(),
            "liam_action_loss": action_loss.item(),
        }


class DPIQNPolicyInferenceHead(nn.Module):
    """Apply the same action predictor to each individual agent's hidden state."""

    def __init__(self, input_dim: int, hidden_dim: int, action_target_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, action_target_dim)
        )

    def forward(self, agent_hidden: th.Tensor) -> th.Tensor:
        return self.net(agent_hidden)

    def compute_aux_loss(
        self,
        agent_hidden: th.Tensor,
        targets: dict[str, th.Tensor],
        step_mask: th.Tensor,
        avail_actions: th.Tensor | None = None,
    ) -> tuple[th.Tensor, dict[str, float]]:
        mask = step_mask.unsqueeze(2) * targets["action_mask"].unsqueeze(2)
        if avail_actions is not None:
            alive_agents = avail_actions[:, :-1, :, 1:].sum(dim=-1, keepdim=True) > 0
            # Some callers do not encode liveness in availability at all.
            mask = mask * (alive_agents | ~alive_agents.any())
        loss = _masked_mse(self(agent_hidden), targets["action_target"].unsqueeze(2), mask)
        return loss, {"dpiqn_aux_loss": loss.item()}
