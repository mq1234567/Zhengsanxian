"""evaluate.py — agent evaluation utilities for Zheng San Xian.

Usage
-----
Wrap your trained model with `greedy_action_fn`, then pass it to
`evaluate_agent` together with the desired opponent type:

    from evaluate import evaluate_agent, greedy_action_fn

    action_fn = greedy_action_fn(policy)          # or your DQN agent
    evaluate_agent(action_fn, rounds=100, opponent="random")
    evaluate_agent(action_fn, rounds=100, opponent="rule_based")
"""

import numpy as np
import torch

from zhengsanxiansimple import ZhengSanXianSimpleEnv


# ---------------------------------------------------------------------------
# Opponent strategies
# ---------------------------------------------------------------------------

def _random_action(legal_indices):
    """Pick a uniformly random legal action."""
    return int(np.random.choice(legal_indices))


def _rule_based_action(env):
    """Always play the legal move whose leading (lowest) card rank is smallest.

    'Leading rank' is the index of the first non-zero entry in a move's cards
    array (0 = rank 3, 1 = rank 4, …, 12 = rank 2, 13 = SJ, 14 = BJ).
    Pass is only chosen when it is the sole legal option.
    """
    legal_indices = env.get_legal_action_indices()
    moves = [(idx, env.all_actions[idx]) for idx in legal_indices]

    # Separate pass from playable moves
    non_pass = [(idx, mv) for idx, mv in moves if mv.type != "pass"]

    if not non_pass:
        # Forced pass — only legal option
        return legal_indices[0]

    def leading_rank(move):
        nonzero = np.nonzero(move.cards)[0]
        return int(nonzero[0]) if len(nonzero) > 0 else 999

    best_idx, _ = min(non_pass, key=lambda x: leading_rank(x[1]))
    return best_idx


# ---------------------------------------------------------------------------
# Model wrapper
# ---------------------------------------------------------------------------

def greedy_action_fn(model):
    """Return a greedy action function for any model that outputs logits or Q-values.

    Works for both PolicyNetwork (logits) and DQNSimpleAgent (Q-values) because
    both use argmax over legal outputs at evaluation time.

    Args:
        model: a trained nn.Module

    Returns:
        callable: (obs_tensor, legal_indices) -> action_idx
    """
    def fn(obs_tensor, legal_indices):
        with torch.no_grad():
            out = model(obs_tensor)
        return legal_indices[int(torch.argmax(out[legal_indices]).item())]
    return fn


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

OPPONENT_TYPES = ("random", "rule_based")


def evaluate_agent(action_fn, rounds=50, opponent="random"):
    """Evaluate a trained agent (player 0) against a fixed opponent (player 1).

    Args:
        action_fn: callable(obs_tensor, legal_indices) -> action_idx.
                   Wrap your model with greedy_action_fn() to get this.
        rounds (int): number of games to play.
        opponent (str): "random" or "rule_based".

    Returns:
        float: win rate of player 0 over the evaluated rounds.
    """
    if opponent not in OPPONENT_TYPES:
        raise ValueError(f"opponent must be one of {OPPONENT_TYPES}, got {opponent!r}")

    env = ZhengSanXianSimpleEnv(verbose=False)
    wins = 0

    for r in range(1, rounds + 1):
        obs, _ = env.reset()
        done = False

        while not done:
            legal_indices = env.get_legal_action_indices()

            if env.current_player == 0:
                obs_tensor = torch.tensor(obs, dtype=torch.float32)
                action_idx = action_fn(obs_tensor, legal_indices)
            elif opponent == "random":
                action_idx = _random_action(legal_indices)
            else:  # rule_based
                action_idx = _rule_based_action(env)

            obs, _, done, _, info = env.step(action_idx)

        winner = info.get("winner")
        if winner == 0:
            wins += 1
        print(f"Round {r:2d}: winner=player {winner}")

    win_rate = wins / rounds
    print(f"\nAgent win rate vs {opponent}: {wins}/{rounds} = {win_rate:.1%}")
    return win_rate
