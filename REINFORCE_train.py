import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Categorical

from zhengsanxiansimple import ZhengSanXianSimpleEnv
from evaluate import evaluate_agent, greedy_action_fn


# ---------------------------------------------------------------------------
# Policy network
# ---------------------------------------------------------------------------

class PolicyNetwork(nn.Module):
    """Stochastic policy: obs → logits over the global action space."""

    def __init__(self, obs_dim=191, hidden_dim=128, action_dim=92):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, action_dim),
        )

    def forward(self, x):
        return self.net(x)  # raw logits, shape (action_dim,)


# ---------------------------------------------------------------------------
# Action selection
# ---------------------------------------------------------------------------

def select_action(logits, legal_action_indices):
    """Sample an action from the policy masked to legal moves.

    Illegal actions are masked to -inf before the softmax so they get
    zero probability.  Returns the sampled action index and its log-prob
    (needed for the REINFORCE gradient).

    Args:
        logits: raw network output tensor, shape (action_dim,)
        legal_action_indices: list of valid global action indices

    Returns:
        (int, Tensor): action index, scalar log-probability tensor
    """
    mask = torch.full(logits.shape, float("-inf"))
    mask[legal_action_indices] = 0.0
    dist = Categorical(logits=logits + mask)
    action = dist.sample()
    return action.item(), dist.log_prob(action)


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def train_reinforce(
    epochs=1000,
    gamma=0.99,
    lr=1e-3,
    baseline_alpha=0.05,   # EMA learning rate for the return baseline
):
    """Train a policy via REINFORCE with self-plasy.

    Both players share the same policy network and update together after
    each complete game.  No Bellman backup, no replay buffer, no target
    network — just actual Monte-Carlo returns.

    Args:
        epochs (int): number of complete games to play.
        gamma (float): discount factor.
        lr (float): Adam learning rate.
        baseline_alpha (float): EMA weight for the running return baseline
            used to reduce gradient variance.

    Returns:
        PolicyNetwork: trained policy.
    """
    env = ZhengSanXianSimpleEnv(verbose=False)
    policy = PolicyNetwork(
        obs_dim=env.observation_space.shape[0],
        action_dim=env.action_space.n,
    )
    optimizer = optim.Adam(policy.parameters(), lr=lr)

    # Running baseline: exponential moving average of observed returns.
    # Subtracting it from G reduces variance without biasing the gradient.
    # Initialised at 0 — sensible because in symmetric self-play E[G] ≈ 0.
    baseline = 0.0

    for ep in range(1, epochs + 1):
        obs, _ = env.reset()
        done = False

        # --- collect one full episode -----------------------------------
        # trajectory: list of (current_player, log_prob)
        # We also record the time-step index so we can discount from the end.
        trajectory = []
        step = 0

        while not done:
            current_player = env.current_player
            legal_action_indices = env.get_legal_action_indices()

            obs_tensor = torch.from_numpy(obs.astype(np.float32))
            logits = policy(obs_tensor)
            action_idx, log_prob = select_action(logits, legal_action_indices)

            obs, reward, done, _, info = env.step(action_idx)
            trajectory.append((current_player, log_prob, step))
            step += 1

        winner = info.get("winner")
        T = len(trajectory)

        # --- compute discounted returns ----------------------------------
        # Each step t receives G_t = γ^(T-1-t) * (+1 if winner, -1 if loser).
        # Discounting from the terminal step means moves closer to the win/loss
        # carry more weight, providing a soft form of temporal credit assignment.
        returns = torch.zeros(T)
        for t, (player, _log_prob, _step) in enumerate(trajectory):
            outcome = 1.0 if player == winner else -1.0
            returns[t] = outcome * (gamma ** (T - 1 - t))

        # Update baseline with the mean return seen this episode
        ep_mean_return = returns.mean().item()
        baseline = (1 - baseline_alpha) * baseline + baseline_alpha * ep_mean_return

        # Advantage = return - baseline  (reduces variance, keeps direction)
        advantages = returns - baseline

        # --- policy gradient update -------------------------------------
        # loss = -E[log π(a|s) * A]  (negative because we maximise reward)
        log_probs = torch.stack([lp for (_p, lp, _s) in trajectory])
        loss = -(log_probs * advantages).sum()

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if ep % 20 == 0 or ep == 1:
            print(
                f"ep={ep:4d}, winner=player {winner}, "
                f"loss={loss.item():.4f}, baseline={baseline:.4f}, info={info}"
            )

    return policy


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    policy = train_reinforce()
    policy.eval()
    action_fn = greedy_action_fn(policy)
    evaluate_agent(action_fn, rounds=50, opponent="random")
    evaluate_agent(action_fn, rounds=50, opponent="rule_based")
