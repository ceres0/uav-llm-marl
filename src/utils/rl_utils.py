import torch as th


def build_td_lambda_targets(rewards, terminated, mask, target_qs, n_agents, gamma, td_lambda):
    return _build_lambda_targets(rewards, terminated, mask, target_qs, gamma, td_lambda)


def build_q_lambda_targets(rewards, terminated, mask, exp_qvals, qvals, gamma, td_lambda):
    steps = exp_qvals.size(1) - 1
    corrected_rewards = rewards + exp_qvals[:, :steps] - qvals[:, :steps]
    return _build_lambda_targets(corrected_rewards, terminated, mask, exp_qvals, gamma, td_lambda)


def _build_lambda_targets(rewards, terminated, mask, target_qs, gamma, td_lambda):
    # Q-values include each episode's bootstrap state. The mask covers transitions.
    ret = th.zeros_like(target_qs[:, :-1])
    valid = mask > 0
    for t in reversed(range(ret.size(1))):
        bootstrap = target_qs[:, t + 1] * (1 - terminated[:, t])
        value = rewards[:, t] + gamma * bootstrap
        if t + 1 < ret.size(1):
            mixed = td_lambda * gamma * ret[:, t + 1] + (
                rewards[:, t] + (1 - td_lambda) * gamma * bootstrap
            )
            value = th.where(valid[:, t + 1], mixed, value)
        ret[:, t] = th.where(valid[:, t], value, 0.0)
    return ret


def build_gae_targets(rewards, masks, values, gamma, lambd):
    B, T, A, _ = values.size()
    T -= 1
    advantages = th.zeros(B, T, A, 1, device=values.device)
    advantage_t = th.zeros(B, A, 1, device=values.device)

    for t in reversed(range(T)):
        delta = rewards[:, t] + values[:, t + 1] * gamma * masks[:, t] - values[:, t]
        advantage_t = delta + advantage_t * gamma * lambd * masks[:, t]
        advantages[:, t] = advantage_t

    returns = values[:, :T] + advantages
    return advantages, returns
