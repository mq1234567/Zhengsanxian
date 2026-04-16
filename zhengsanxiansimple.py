import gymnasium as gym
from gymnasium import spaces
import numpy as np
from game_classes import Move, Hand


"""
Representation of the game state:
state = {
    "hand": np.array(15),
    "last_move": np.array(15),   # same format
    "current_player": 0 or 1
}

Ranks: 3, 4, 5, 6, 7, 8, 9, 10, J, Q, K, A, 2, SJ, BJ
Indices: 0 to 14
"""


class ZhengSanXianSimpleEnv(gym.Env):
    """
    Gym environment for the simplified Zheng San Xian (Dou Dizhu) card game.

    This is a two-player game with standard rules:
    - Player 0 is typically controlled by an agent
    - Player 1 is an opponent (human or random)
    - The game ends when one player plays all their cards

    Attributes:
        action_space: Discrete space with 200 possible actions
        observation_space: Box space with 191 dimensions
    """

    def __init__(
        self,
        verbose: bool = False,
    ):
        """
        Initialize the Zheng San Xian game environment.

        Args:
            verbose (bool): Whether to print turn-by-turn actions.
        """
        super().__init__()

        # This environment is designed as a neutral two-player stepper.
        # Action selection for each player is performed externally (training script / human input).

        # Build a global deterministic action universe (all possible move templates)
        self.all_actions = self._build_action_space()
        self.action_space = spaces.Discrete(len(self.all_actions))
        self.action_index_map = {move: i for i, move in enumerate(self.all_actions)}

        self.observation_space = spaces.Box(
            low=0, high=4, shape=(191,), dtype=int
        )

        # Private attributes
        self._verbose = verbose
        self._hand_player_0 = None
        self._hand_player_1 = None
        self._last_move = None
        self._last_player = None
        self._current_player = None
        self._done = False
        self._move_history = []

 
    def reset(self, seed=None):
        """
        Reset the environment to start a new game.

        Returns:
            tuple: (observation, info_dict)
        """
        self._hand_player_0 = Hand()
        self._hand_player_1 = Hand()

        # Deck: 54 cards (4 copies of ranks 0-12, plus 1 black joker and 1 red joker)
        deck = [int(i) for i in range(13) for _ in range(4)] + [13, 14]
        np.random.shuffle(deck)

        # Deal 27 cards each (remaining cards unused)
        for c in deck[:27]:
            self._hand_player_0.add_card(c)
        for c in deck[27:54]:
            self._hand_player_1.add_card(c)

        self._last_move = None
        self._last_player = None
        self._current_player = 0
        self._done = False
        self._move_history = []

        return self._get_obs(), {}

    @property
    def current_player(self):
        """Current player index (0 or 1)."""
        return self._current_player

    @property
    def last_move(self):
        """Last move object (can be None)."""
        return self._last_move
    
    def _get_obs(self):
        """
        Get the observation for the current state.

        Returns:
            np.ndarray: Observation containing active player's hand, last move,
                        current player, and move history of the last 10 moves.
        """
        hand = self._hand_player_0.cards.copy() if self._current_player == 0 else self._hand_player_1.cards.copy()
        last_move = self._last_move.cards.copy() if self._last_move else np.zeros(15, dtype=int)
        current_player = np.array([self._current_player], dtype=int)
        move_history = self.__get_move_history_obs().flatten()
        return np.concatenate([hand, last_move, current_player, move_history])

    def __get_move_history_obs(self):
        """
        Get the move history as an observation tensor.

        Returns:
            np.ndarray: Shape (10, 16) containing last 10 moves with player info.
        """
        history = np.zeros((10, 16), dtype=int)
        for i, (player, move) in enumerate(self._move_history[-10:]):
            history[i] = np.concatenate([move.cards, [player]])
        return history

    def _get_active_hand(self, player_id):
        """
        Get the hand object for the specified player.

        Args:
            player_id (int): 0 or 1

        Returns:
            Hand: The player's hand object.
        """
        return self._hand_player_0 if player_id == 0 else self._hand_player_1

    def _build_action_space(self):
        """Build a deterministic global action list for all possible legal move types."""
        actions = []

        # Pass
        actions.append(Move(np.zeros(15, dtype=int)))

        # Single, pair, triple, bomb (for rank indices 0..14)
        for i in range(15):
            if i < 13:  # regular ranks: can be 1-4 counts
                for count in (1, 2, 3, 4):
                    arr = np.zeros(15, dtype=int)
                    arr[i] = count
                    actions.append(Move(arr))
            else:
                # jokers only summable as single (13=SJ, 14=BJ)
                arr = np.zeros(15, dtype=int)
                arr[i] = 1
                actions.append(Move(arr))

        # Straights: consecutive singles of length 5..12 on 3..A only
        for start in range(0, 8):
            for length in range(5, 13 - start):
                arr = np.zeros(15, dtype=int)
                arr[start : start + length] = 1
                actions.append(Move(arr))

        # Rocket (SJ + BJ)
        rocket = np.zeros(15, dtype=int)
        rocket[13] = 1
        rocket[14] = 1
        actions.append(Move(rocket))

        # Remove duplicates while preserving order
        unique = []
        seen = set()
        for m in actions:
            key = tuple(m.cards.tolist())
            if key not in seen:
                seen.add(key)
                unique.append(m)

        return unique

    def get_legal_moves(self):
        """
        Get legal moves for the current player.

        Returns:
            list[Move]: Legal move list.
        """
        current_hand = self._get_active_hand(self._current_player)
        return current_hand.get_legal_next_moves(self._last_move)

    def get_legal_action_indices(self):
        """
        Get valid action indices from the global action universe for current state.

        Returns:
            list[int]: Global action indices that are legal this turn.
        """
        legal_moves = self.get_legal_moves()
        return [self.action_index_map[move] for move in legal_moves if move in self.action_index_map]

    def action_from_index(self, action):
        """Return Move object for action index in global action space."""
        return self.all_actions[action]

    def __choose_action_index(self, action=None):
        """
        Validate explicit global action index.

        Args:
            action (int): Requested global action index.

        Returns:
            int: Validated action index.
        """
        if action is None:
            raise ValueError("Action index must be provided externally")
        if action < 0 or action >= len(self.all_actions):
            raise ValueError(f"Invalid action index {action}, must be in [0, {len(self.all_actions)-1}]")
        return action

    def __play_turn(self, action=None):
        """
        Execute a single turn for the current player.

        Args:
            action (int or None): The action index to execute.

        Returns:
            tuple: (reward, info_dict)
        """
        current_hand = self._get_active_hand(self._current_player)
        legal_moves = current_hand.get_legal_next_moves(self._last_move)
        if len(legal_moves) == 0:
            raise RuntimeError(f"No legal moves available for player {self._current_player}")

        action_index = self.__choose_action_index(action)
        move = self.action_from_index(action_index)

        if move not in legal_moves:
            raise ValueError(f"Action {action_index} ({move}) is not legal for current state")

        if self._verbose:
            print(f"Player {self._current_player} played: {move.face_value} ({move.type})")

        # Apply move
        if move.type != "pass":
            current_hand.remove_move(move)

        self._last_move = move
        self._last_player = self._current_player
        self._move_history.append((self._current_player, move))

        if current_hand.total_cards() == 0:
            self._done = True
            reward = 1.0 if self._current_player == 0 else -1.0
            return reward, {"winner": self._current_player}

        self._current_player = 1 - self._current_player
        return 0.0, {}

    def step(self, action):
        """
        Execute a single step of the environment (one player's move).

        Action selection must be handled outside the environment (e.g., training loop or human input).

        Args:
            action (int): Global action index in environment action space.

        Returns:
            tuple: (observation, reward, done, truncated, info_dict)
                   Standard gym.Env format.

        Raises:
            Exception: If the game is already over.
        """
        if self._done:
            raise Exception("Game over")

        reward, info = self.__play_turn(action)
        if self._done:
            return self._get_obs(), reward, True, False, info

        return self._get_obs(), reward, self._done, False, info






    


