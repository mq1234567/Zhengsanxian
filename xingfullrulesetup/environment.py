import gymnasium as gym
from gymnasium import spaces
import numpy as np

# Ranks: 3, 4, 5, 6, 7, 8, 9, 10, J, Q, K, A, 2, SJ, BJ
# Indices: 0 to 14

class Move:
    def __init__(self, action_dict, last_move=None):
        """
        action_dict: {rank: count} or simple array of shape (15,)
        """
        if isinstance(action_dict, list) or isinstance(action_dict, np.ndarray):
            self.cards = np.array(action_dict, dtype=int)
        else:
            self.cards = np.zeros(15, dtype=int)
            for k, v in action_dict.items():
                self.cards[k] = v

        self.type, self.rank, self.length = self._analyze_move()
        self.face_value = self._get_face_value()

    def _analyze_move(self):
        total = np.sum(self.cards)
        if total == 0:
            return "pass", -1, 0

        # Find non-zero indices
        non_zeros = np.nonzero(self.cards)[0]
        
        if len(non_zeros) == 1:
            rank = non_zeros[0]
            count = self.cards[rank]
            if count == 1:
                return "single", rank, 1
            elif count == 2:
                # 2 joker doesn't count
                if rank >= 13:
                    return "invalid", -1, 0
                return "double", rank, 2
            elif count == 3:
                return "triple", rank, 3
            elif count == 4:
                return "quad", rank, 4
        
        # Check for straights
        # Must be consecutive, length >= 3, no jokers (rank < 13)
        # All counts must be exactly 1
        if len(non_zeros) >= 3 and np.all(self.cards[non_zeros] == 1) and np.max(non_zeros) < 13:
            # We use a wrap-around array of indices that precisely limits valid sequences.
            # Allowed loops: A-2, 2-3, 3-4 ... Q-K, K-A.
            # Sequence: A=11, 2=12, 3=0, 4=1 ... K=10, A=11
            # Note: This naturally disallows K(10) - A(11) - 2(12) because there is no 12 after the final 11.
            straight_order = [11, 12, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]
            non_zeros_set = set(non_zeros)
            
            for i in range(len(straight_order) - len(non_zeros) + 1):
                subseg = straight_order[i:i+len(non_zeros)]
                # If the chosen cards exactly match a valid subsegment of our straight chain
                if set(subseg) == non_zeros_set:
                    return "straight", i, len(non_zeros)

        return "invalid", -1, 0

    def _get_face_value(self):
        face_value_map = {0: "3", 1: "4", 2: "5", 3: "6", 4: "7", 5: "8", 6: "9", 7: "10",
                          8: "J", 9: "Q", 10: "K", 11: "A", 12: "2", 13: "SJ", 14: "BJ"}
        if self.type == "pass":
            return "pass"
        if self.type != "invalid":
            return face_value_map[self.rank]
        return "invalid"
    
    def is_valid_after(self, last_move):
        if self.type == "invalid":
            return False
        if last_move is None or last_move.type == "pass":
            return self.type != "pass" # First move cannot be pass
        if self.type == "pass":
            return True
        if self.type == last_move.type and self.length == last_move.length:
            return self.rank > last_move.rank
        return False

def generate_all_possible_moves(hand):
    moves = []
    # singles, doubles, triples, quads
    for i in range(15):
        if hand[i] >= 1:
            v = np.zeros(15, dtype=int); v[i] = 1; moves.append(v)
        if hand[i] >= 2 and i < 13: # No joker doubles
            v = np.zeros(15, dtype=int); v[i] = 2; moves.append(v)
        if hand[i] >= 3:
            v = np.zeros(15, dtype=int); v[i] = 3; moves.append(v)
        if hand[i] >= 4:
            v = np.zeros(15, dtype=int); v[i] = 4; moves.append(v)
            
    # straights (length >= 3)
    straight_order = [11, 12, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]
    for length in range(3, 14): # Max length is 13 cards without playing multiple Aces
        for start in range(len(straight_order) - length + 1):
            valid = True
            v = np.zeros(15, dtype=int)
            subseg = straight_order[start:start+length]
            for card in subseg:
                if hand[card] >= 1:
                    v[card] = 1
                else:
                    valid = False
                    break
            if valid:
                moves.append(v)
                
    # pass move
    moves.append(np.zeros(15, dtype=int))
    
    return [Move(m) for m in moves]

class ZhengSanXianFullEnv(gym.Env):
    def __init__(self):
        super().__init__()
        # Simplified action space indexing
        self.action_space = spaces.Discrete(1000) 
        
        # State space expansion:
        # 1. 6 hands * 15 ranks = 90
        # 2. current_turn = 1
        # 3. discard_pile (cards played so far) * 15 ranks = 15
        # 4. last_move representation (the cards to beat) * 15 ranks = 15
        # total = 90 + 1 + 15 + 15 = 121
        self.observation_space = spaces.Box(low=0, high=4, shape=(121,), dtype=np.float32)

    def reset(self, seed=None, options=None):
        # 54 cards total
        deck = [i for i in range(13) for _ in range(4)] + [13, 14]
        np.random.shuffle(deck)
        
        self.hands = np.zeros((6, 15), dtype=int)
        for i, card in enumerate(deck):
            hand_idx = i % 6
            self.hands[hand_idx][card] += 1
            
        self.agent_scores = {0: 0, 1: 0}
        self.finish_order = []
        
        # Track history
        self.discard_pile = np.zeros(15, dtype=int)
        
        self.current_turn = 0 # 0 to 5
        self.last_move = None
        self.last_play_turn = None
        
        self.done = False
        return self._get_obs(), {}
        
    def _get_obs(self):
        last_move_array = self.last_move.cards if self.last_move else np.zeros(15, dtype=int)
        obs = np.concatenate([
            self.hands.flatten(), 
            [self.current_turn],
            self.discard_pile,
            last_move_array
        ])
        return obs.astype(np.float32)
        
    def _next_active_turn(self, turn):
        next_t = (turn + 1) % 6
        while next_t in self.finish_order:
            next_t = (next_t + 1) % 6
            if len(self.finish_order) == 5:
                # Game over
                break
        return next_t

    def step(self, action_vec):
        """action_vec is expected to be a valid Move object here to simplify integration"""
        move = action_vec
        
        if move.type != "pass":
            self.hands[self.current_turn] -= move.cards
            self.discard_pile += move.cards  # Update discard history
            self.last_move = move
            self.last_play_turn = self.current_turn
            
            if np.sum(self.hands[self.current_turn]) == 0:
                self.finish_order.append(self.current_turn)
                agent = self.current_turn % 2
                
                if len(self.finish_order) == 1:
                    self.agent_scores[agent] += 3
                elif len(self.finish_order) == 2:
                    self.agent_scores[agent] += 2
        
        # Advance turn
        next_turn = self._next_active_turn(self.current_turn)
        
        if move.type == "pass":
            # If everybody passed, turn goes to last_play_turn or next active if they finished
            if next_turn == self.last_play_turn or (self.last_play_turn in self.finish_order and next_turn == self._next_active_turn(self.last_play_turn)):
                self.last_move = None # New trick starts
                self.last_play_turn = None
                
        self.current_turn = next_turn
        
        reward = 0
        if len(self.finish_order) >= 5:
            self.done = True
            # Penalize the last remaining player
            last_hand = [h for h in range(6) if h not in self.finish_order][0]
            last_agent = last_hand % 2
            opponent = 1 - last_agent
            self.agent_scores[opponent] += 1 # Reward opponent
            self.agent_scores[last_agent] -= 1 # Penalize
            
            # For simplicity, returning the score of agent 0 as reward
            reward = self.agent_scores[0] - self.agent_scores[1]
            
        return self._get_obs(), reward, self.done, False, {"scores": self.agent_scores}

