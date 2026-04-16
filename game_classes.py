import numpy as np


class Move:
    """
    Represents a move in the Zheng San Xian card game.

    A move consists of a set of cards played, with determined type, rank, and face value.
    """

    def __init__(self, cards):
        """
        Initialize a Move with the given cards.

        Args:
            cards (array-like): Array of 15 integers representing card counts (0-14 indices).
        """
        self._cards = np.array(cards, dtype=int)  # Private: array of shape (15,)
        self._type = self._get_type()  # Private: e.g., "single", "pair", etc.
        self._rank = self._get_rank()  # Private: numerical rank for comparison
        self._face_value = self._get_face_value()  # Private: human-readable value

    @property
    def cards(self):
        """Public property to access the cards array."""
        return self._cards

    @property
    def type(self):
        """Public property for the move type."""
        return self._type

    @property
    def rank(self):
        """Public property for the move rank."""
        return self._rank

    @property
    def face_value(self):
        """Public property for the face value."""
        return self._face_value

    def _get_type(self):
        """
        Determine the type of the move based on the cards.

        Returns:
            str: The move type ("pass", "single", "pair", "triple", "bomb", "straight", "rocket", or "invalid").
        """
        total = int(np.sum(self._cards))
        if total == 0:
            return "pass"

        # Rocket: little joker + big joker
        if total == 2 and self._cards[13] == 1 and self._cards[14] == 1:
            return "rocket"

        # Bomb: four cards of same rank
        if total == 4 and np.max(self._cards) == 4:
            return "bomb"

        # Straight: at least 5 consecutive single cards, no 2 or jokers
        if (total >= 5 and np.all(self._cards[:13] <= 1) and
            self._cards[12] == 0 and self._cards[13] == 0 and self._cards[14] == 0):
            vals = self._cards[:13]
            runs = []
            current = 0
            for i in range(13):
                if vals[i] == 1:
                    current += 1
                else:
                    if current >= 5:
                        runs.append(True)
                    current = 0
            if current >= 5:
                runs.append(True)
            if any(runs):
                return "straight"

        if total == 1:
            return "single"

        if total == 2 and np.max(self._cards) == 2:
            return "pair"

        if total == 3 and np.max(self._cards) == 3:
            return "triple"

        return "invalid"

    def _get_rank(self):
        """
        Get the numerical rank of the move for comparison.

        Returns:
            int: The rank value (-1 for pass, 100 for rocket, else the highest card index).
        """
        if self._type == "pass":
            return -1

        # Rank order: 3..2, SJ, BJ
        if self._type in ["single", "pair", "triple", "bomb", "straight"]:
            return int(np.argmax(self._cards))

        if self._type == "rocket":
            return 100

        return -1

    def _get_face_value(self):
        """
        Get the human-readable face value of the move.

        Returns:
            str: The face value ("pass", "rocket", or card name like "3", "A", etc.).
        """
        face_value_map = {0: "3", 1: "4", 2: "5", 3: "6", 4: "7", 5: "8", 6: "9", 7: "10",
                          8: "J", 9: "Q", 10: "K", 11: "A", 12: "2", 13: "SJ", 14: "BJ"}
        if self._type == "pass":
            return "pass"

        if self._type in ["single", "pair", "triple", "bomb", "straight"]:
            rank = self._get_rank()
            if rank in face_value_map:
                return face_value_map[rank]
            return str(rank)

        if self._type == "rocket":
            return "rocket"

        return "invalid"

    def __eq__(self, other):
        if not isinstance(other, Move):
            return False
        return np.array_equal(self.cards, other.cards)

    def __hash__(self):
        return hash(tuple(self.cards.tolist()))


class Hand:
    """
    Represents a player's hand of cards in the Zheng San Xian game.

    Manages card counts and generates possible moves.
    """

    def __init__(self, cards=None):
        """
        Initialize a Hand with optional initial cards.

        Args:
            cards (array-like, optional): Initial card counts (15 integers).
        """
        if cards is None:
            self._cards = np.zeros(15, dtype=int)
        else:
            self._cards = np.array(cards, dtype=int).copy()

    @property
    def cards(self):
        """Public property to access the cards array."""
        return self._cards

    def add_card(self, rank):
        """
        Add a card of the given rank to the hand.

        Args:
            rank (int): The rank index (0-14) to add.
        """
        self._cards[rank] += 1

    def remove_move(self, move):
        """
        Remove the cards of the given move from the hand.

        Args:
            move (Move): The move to remove.

        Raises:
            ValueError: If the hand doesn't have enough cards for the move.
        """
        if np.any(self._cards < move.cards):
            raise ValueError(f"Cannot play move {move.face_value}; cards not available in hand")
        self._cards -= move.cards

    def total_cards(self):
        """
        Get the total number of cards in the hand.

        Returns:
            int: Total card count.
        """
        return int(np.sum(self._cards))

    def _get_all_moves(self):
        """
        Generate all possible moves from the current hand.

        Returns:
            list[Move]: List of all possible moves.
        """
        moves = []

        # Singles, pairs, triples, bombs
        for i in range(15):
            if self._cards[i] >= 1:
                v = np.zeros(15, dtype=int)
                v[i] = 1
                moves.append(Move(v))

            if self._cards[i] >= 2:
                v = np.zeros(15, dtype=int)
                v[i] = 2
                moves.append(Move(v))

            if self._cards[i] >= 3:
                v = np.zeros(15, dtype=int)
                v[i] = 3
                moves.append(Move(v))

            if self._cards[i] >= 4:
                v = np.zeros(15, dtype=int)
                v[i] = 4
                moves.append(Move(v))

        # Straights: at least 5 consecutive single cards (ranks 3-A only, no 2 or jokers)
        for start_rank in range(8):  # Can start at indices 0-7 (ranks 3-10)
            for num_cards in range(5, 13 - start_rank):  # Lengths 5 to 12
                end_rank = start_rank + num_cards

                # Check all cards in this range are available
                if np.all(self._cards[start_rank:end_rank] >= 1):
                    straight = np.zeros(15, dtype=int)
                    straight[start_rank:end_rank] = 1
                    moves.append(Move(straight))

        # Rocket (little joker + big joker)
        if self._cards[13] >= 1 and self._cards[14] >= 1:
            v = np.zeros(15, dtype=int)
            v[13] = 1
            v[14] = 1
            moves.append(Move(v))

        return moves

    def get_legal_next_moves(self, last_move):
        """
        Get all legal moves that can follow the last move.

        Args:
            last_move (Move or None): The previous move, or None for first move.

        Returns:
            list[Move]: List of legal moves, including pass if applicable.
        """
        all_moves = self._get_all_moves()

        if last_move is None or last_move.type == "pass":
            return all_moves

        valid_moves = []
        for m in all_moves:
            if m.type == "pass":
                continue

            # Rocket beats everything
            if m.type == "rocket":
                valid_moves.append(m)
                continue

            # Bombs beat non-bomb moves also
            if m.type == "bomb" and last_move.type != "bomb" and last_move.type != "rocket":
                valid_moves.append(m)
                continue

            if m.type == last_move.type and m.rank > last_move.rank:
                valid_moves.append(m)

        # Always include pass if no other moves
        if not any(m.type == "pass" for m in valid_moves):
            valid_moves.append(Move(np.zeros(15, dtype=int)))

        return valid_moves

    def get_legal_move_text(self, last_move=None, legal_moves=None):
        """
        Get a text representation of legal moves for display.

        Args:
            last_move (Move or None): The last move.
            legal_moves (list[Move], optional): Precomputed legal moves.

        Returns:
            str: Formatted text of legal moves.
        """
        if legal_moves is None:
            legal_moves = self.get_legal_next_moves(last_move)

        lines = []
        for idx, mv in enumerate(legal_moves):
            lines.append(f"  {idx}: {mv.type}, face_value={mv.face_value}")
        return "\n".join(lines)

    def __repr__(self):
        """
        String representation of the hand.

        Returns:
            str: Representation of the cards array.
        """
        return repr(self._cards)