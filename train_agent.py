import torch
import torch.optim as optim
import torch.nn as nn
import numpy as np
from pathlib import Path
from zhengsanxiansimple import ZhengSanXianSimpleEnv


class DQNSimpleAgent(torch.nn.Module):
    def __init__(self, obs_dim=191, hidden_dim=128, action_dim=50):
        super().__init__()
        self.net = torch.nn.Sequential(
            torch.nn.Linear(obs_dim, hidden_dim),
            torch.nn.ReLU(),
            torch.nn.Linear(hidden_dim, hidden_dim),
            torch.nn.ReLU(),
            torch.nn.Linear(hidden_dim, action_dim),
        )

    def forward(self, x):
        return self.net(x)


def train_agent(epochs=100, agent_name="dqn_agent"):
    """Train a self-play DQN agent and save it to trained_agents folder."""
    agent = DQNSimpleAgent()
    env = ZhengSanXianSimpleEnv(verbose=False)
    optimizer = optim.Adam(agent.parameters(), lr=1e-3)
    criterion = nn.MSELoss()

    epsilon = 1.0
    gamma = 0.99
    min_epsilon = 0.05
    decay = 0.995

    for ep in range(1, epochs + 1):
        obs, _ = env.reset()
        done = False

        while not done:
            current_player = env.current_player
            legal_action_indices = env.get_legal_action_indices()
            if len(legal_action_indices) == 0:
                raise RuntimeError("No legal actions available")

            obs_tensor = torch.from_numpy(obs.astype(np.float32))
            q_values = agent(obs_tensor)

            # epsilon-greedy exploration for both players
            if np.random.rand() < epsilon:
                action_idx = int(np.random.choice(legal_action_indices))
            else:
                legal_q_values = q_values[legal_action_indices]
                legal_choice = int(torch.argmax(legal_q_values).item())
                action_idx = legal_action_indices[legal_choice]

            next_obs, reward, done, _, info = env.step(action_idx)

            # reward perspective: +1 for the acting player win, -1 for loss
            perspective_reward = reward if current_player == 0 else -reward

            with torch.no_grad():
                if done:
                    target_value = torch.tensor(perspective_reward, dtype=torch.float32)
                else:
                    next_obs_tensor = torch.from_numpy(next_obs.astype(np.float32))
                    next_q_values = agent(next_obs_tensor)
                    next_legal_indices = env.get_legal_action_indices()
                    if len(next_legal_indices) > 0:
                        next_q_max = next_q_values[next_legal_indices].max()
                    else:
                        next_q_max = torch.tensor(0.0)
                    target_value = perspective_reward + gamma * next_q_max

            predicted_value = q_values[action_idx]
            loss = criterion(predicted_value.unsqueeze(0), target_value.unsqueeze(0))

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            obs = next_obs

        epsilon = max(min_epsilon, epsilon * decay)

        if ep % 20 == 0:
            print(f"Training ep={ep}, epsilon={epsilon:.3f}, loss={loss.item():.4f}")

        epsilon = max(0.05, epsilon * 0.995)

        if ep % 20 == 0:
            print(f"Training ep={ep}, epsilon={epsilon:.3f}, loss={loss.item():.4f}")

    # Save the trained agent
    trained_agents_dir = Path(__file__).parent / "trained_agents"
    trained_agents_dir.mkdir(exist_ok=True)
    
    agent_path = trained_agents_dir / f"{agent_name}.pth"
    torch.save(agent.state_dict(), agent_path)
    print(f"Agent saved to {agent_path}")
    
    return agent


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Train a DQN agent for Zhengsanxian")
    parser.add_argument("--epochs", type=int, default=10000, help="Number of training epochs")
    parser.add_argument("--name", type=str, default="dqn_agent_epochs10000", help="Agent name for saving")
    
    args = parser.parse_args()
    
    print(f"Training agent with {args.epochs} epochs...")
    train_agent(epochs=args.epochs, agent_name=args.name)
    print("Training complete!")
