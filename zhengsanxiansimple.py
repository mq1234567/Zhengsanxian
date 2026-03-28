# action space
# observation space
# reward function


import gymnasium as gym
from gymnasium import spaces
import numpy as np


"""
Representation of the game state:
state = {
    "hand": np.array(15),
    "last_move": np.array(15),   # same format
    "current_player": 0 or 1
}

"""

class Move:
    def __init__(self, cards):
        self.cards = cards  # an array of shape (15,)

        self.type = self._get_type()  # e.g. "single", "pair", "triple", "straight", etc.
        self.rank = self._get_rank()  # e.g. 0-12 for card rank, or special rank for combos
        self.face_value = self._get_face_value()  # e.g. 3, 4, ..., A, 2, Joker

    def _get_type(self):
        total = sum(self.cards)
        if total == 0:
            return "pass"
        elif total == 1:
            return "single"
        elif total == 2 and max(self.cards) == 2:
            return "pair"
        elif total == 3 and max(self.cards) == 3:
            return "triple"
        # add more combo types as needed

        return "invalid"
    
    def _get_rank(self):
        if self.type == "pass":
            return -1
        elif self.type in ["single", "pair", "triple"]:
            return np.argmax(self.cards)  # rank of the card

        return -1  # invalid moves have no rank
    
    def _get_face_value(self):
        face_value_map = {0: "3", 1: "4", 2: "5", 3: "6", 4: "7", 5: "8", 6: "9", 7: "10",
                          8: "J", 9: "Q", 10: "K", 11: "A", 12: "2", 13: "Black Joker", 14: "Red Joker"}
        if self.type == "pass":
            return "pass"
        elif self.type in ["single", "pair", "triple"]:
            rank = self._get_rank()
            face_value = face_value_map[rank]
            return face_value
        
        return "invalid"
    

def generate_all_moves(hand):
    moves = []

    for i in range(15):
        if hand[i] >= 1:
            v = np.zeros(15)
            v[i] = 1
            moves.append(Move(v))

        if hand[i] >= 2:
            v = np.zeros(15)
            v[i] = 2
            moves.append(Move(v))

        if hand[i] >= 3:
            v = np.zeros(15)
            v[i] = 3
            moves.append(Move(v))
    
    moves.append(Move(np.zeros(15)))  # always add pass move
    return moves

def filter_moves(moves, last_move):
    if last_move is None:
        return moves
    elif last_move.type == "pass":
        return moves  # any move is valid after a pass

    valid_moves = []

    for m in moves:
        if m.type == last_move.type and m.rank > last_move.rank:
            valid_moves.append(m)

    # add pass move if not already present
    pass_move = Move(np.zeros(15))
    if not any(m.type == "pass" for m in valid_moves):
        valid_moves.append(pass_move)
    return valid_moves




class ZhengSanXianSimpleEnv(gym.Env):

    def __init__(self):
        super().__init__()

        self.action_space = spaces.Discrete(50)   # max ~45 actions (15 singles + 15 pairs + 15 triples + pass)
        self.observation_space = spaces.Box(
            low=0, high=4, shape=(15,), dtype=int
        ) # lower bound 4 because max 4 of each card
 
    def reset(self, seed=None, options=None):
        self.hand_player_0 = np.zeros(15, dtype=int)
        self.hand_player_1 = np.zeros(15, dtype=int)

        # one deck: 54 cards (4 copies of ranks 0-12, plus 1 black joker and 1 red joker)
        deck = [i for i in range(13) for _ in range(4)] + [13, 14]
        np.random.shuffle(deck)

        # deal 10 cards each (remaining cards are unused in this simple version)
        for c in deck[:10]:
            self.hand_player_0[c] += 1
        for c in deck[10:20]:
            self.hand_player_1[c] += 1

        self.last_move = None
        self.last_player = None
        self.current_player = 0 # two players: 0 and 1, start with player 0
        self.done = False
        self.move_history = []

        return self._obs(), {}
    
    def _obs(self):
        return self.hand_player_0.copy()
    
    def _get_legal_moves(self):
        hand = self.hand_player_0 if self.current_player == 0 else self.hand_player_1
        all_moves = generate_all_moves(hand)
        return filter_moves(all_moves, self.last_move)

    def get_legal_move_text(self, legal_moves):
        lines = []
        for idx, mv in enumerate(legal_moves):
            lines.append(f"  {idx}: {mv.type} (rank={mv.rank}, face_value={mv.face_value})")
        return "\n".join(lines)

    def step(self, action=None):
        # step returns: obs, reward, done, truncated, info
        if self.done:
            raise Exception("Game over")

        reward = 0.0

        # ------------ player 0 (agent) --------------
        if self.current_player == 0:
            legal_moves = self._get_legal_moves()
            if len(legal_moves) == 0:
                raise RuntimeError("No legal moves available for player 0")

            # sample from action space; if provided, use it (with clamping)
            if action is None or action < 0 or action >= len(legal_moves):
                action_index = self.action_space.sample() % len(legal_moves)
            else:
                action_index = action

            move = legal_moves[action_index]

            # apply the move
            for i in range(15):
                self.hand_player_0[i] -= move.cards[i]

            self.last_move = move
            self.last_player = 0
            self.move_history.append((0, move))

            # win check
            if np.sum(self.hand_player_0) == 0:
                self.done = True
                reward = 1.0
                return self._obs(), reward, True, False, {"winner": 0}

            # switch to player 1
            self.current_player = 1

        # ------------ player 1 (user) --------------
        if self.current_player == 1 and not self.done:
            legal_moves = self._get_legal_moves()
            if len(legal_moves) == 0:
                raise RuntimeError("No legal moves available for player 1")

            print("\n--- Opponent (user) turn ---")
            print(f"Opponent hand: {self.hand_player_1}")
            print(f"Last move: {self.last_move.type if self.last_move else 'None'} "
                  f"(face_value={self.last_move.face_value if self.last_move else 'N/A'})")
            print("Legal moves:")
            print(self.get_legal_move_text(legal_moves))

            user_choice = input("Choose opponent move by index: ")
            try:
                user_index = int(user_choice)
            except ValueError:
                user_index = len(legal_moves) - 1

            if user_index < 0 or user_index >= len(legal_moves):
                print("Invalid index: pass move selected")
                user_index = len(legal_moves) - 1

            move = legal_moves[user_index]

            for i in range(15):
                self.hand_player_1[i] -= move.cards[i]

            self.last_move = move
            self.last_player = 1
            self.move_history.append((1, move))

            # win check
            if np.sum(self.hand_player_1) == 0:
                self.done = True
                reward = -1.0
                return self._obs(), reward, True, False, {"winner": 1}

            self.current_player = 0

        return self._obs(), reward, self.done, False, {}






    


