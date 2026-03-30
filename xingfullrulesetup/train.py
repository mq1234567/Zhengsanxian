import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from environment import Move, ZhengSanXianFullEnv, generate_all_possible_moves

class DQNAgent(nn.Module):
    def __init__(self, obs_dim, hidden_dim=128):
        super(DQNAgent, self).__init__()
        self.fc1 = nn.Linear(obs_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        # 15 indices output for simplicty of action representations
        self.fc3 = nn.Linear(hidden_dim, 15)
        
    def forward(self, x):
        x = torch.relu(self.fc1(x))
        x = torch.relu(self.fc2(x))
        return self.fc3(x)

def train(epochs=1000):
    env = ZhengSanXianFullEnv()
    obs_dim = env.observation_space.shape[0]
    
    agent0 = DQNAgent(obs_dim)
    agent1 = DQNAgent(obs_dim)
    
    optimizer0 = optim.Adam(agent0.parameters(), lr=1e-3)
    optimizer1 = optim.Adam(agent1.parameters(), lr=1e-3)
    
    criterion = nn.MSELoss()
    
    for epoch in range(epochs):
        obs, _ = env.reset()
        done = False
        
        while not done:
            curr_hand = int(obs[-1])
            curr_agent = curr_hand % 2
            
            # Get valid moves
            moves = generate_all_possible_moves(env.hands[curr_hand])
            valid_moves = [m for m in moves if m.is_valid_after(env.last_move)]
            
            if not valid_moves:
                valid_moves = [Move(np.zeros(15, dtype=int))] # Pass
                
            model = agent0 if curr_agent == 0 else agent1
            
            # Simple epsilon greedy
            if np.random.rand() < 0.1:
                action = np.random.choice(valid_moves)
            else:
                # To simulate taking action outputs into consideration in a simple DQN
                # we just take the network output and 'score' each valid move
                q_vals = model(torch.tensor(obs, dtype=torch.float32))
                # Pick the valid move that aligns with the highest predicted indices
                best_score = -float('inf')
                best_move = valid_moves[0]
                
                for m in valid_moves:
                    # simplistic proxy score to make it compile for now
                    score = torch.sum(q_vals * torch.tensor(m.cards, dtype=torch.float32)).item()
                    if score > best_score:
                        best_score = score
                        best_move = m
                        
                action = best_move
                
            next_obs, reward, done, _, _ = env.step(action)
            obs = next_obs
            
        if epoch % 100 == 0:
            print(f"Epoch {epoch} finished with reward: {reward}")

if __name__ == "__main__":
    train(100)
