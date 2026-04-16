import tkinter as tk
from tkinter import messagebox
import numpy as np
import torch
from pathlib import Path
from zhengsanxiansimple import ZhengSanXianSimpleEnv, Move
from train_agent import DQNSimpleAgent


def load_agent(agent_name="dqn_agent"):
    """Load a trained agent from the trained_agents folder.
    
    Args:
        agent_name: Name of the agent file (without .pth extension)
        
    Returns:
        Loaded agent or None if not found
    """
    trained_agents_dir = Path(__file__).parent / "trained_agents"
    agent_path = trained_agents_dir / f"{agent_name}.pth"
    
    if not agent_path.exists():
        return None
    
    agent = DQNSimpleAgent()
    agent.load_state_dict(torch.load(agent_path, weights_only=True))
    agent.eval()
    return agent

def cards_to_string(cards):
    ranks = ['3', '4', '5', '6', '7', '8', '9', '10', 'J', 'Q', 'K', 'A', '2', 'SJ', 'BJ']
    result = []
    for i, count in enumerate(cards):
        if count > 0:
            result.extend([ranks[i]] * count)
    return ' '.join(result) if result else 'None'

def move_to_string(move):
    if move.type == 'pass':
        return 'Pass'
    cards_str = cards_to_string(move.cards)
    return f"{move.type.capitalize()}: {cards_str}"

class GameUI:
    def __init__(self, root, agent):
        self.root = root
        self.agent = agent
        self.env = ZhengSanXianSimpleEnv()
        self.obs, _ = self.env.reset()
        self.done = False

        # Root frame
        self.root.title("Zhengsanxian Interactive Agent")
        self.root.geometry("920x520")

        header = tk.Label(root, text="Zhengsanxian - Interactive UI", font=('Arial', 16, 'bold'))
        header.pack(pady=8)

        control_frame = tk.Frame(root)
        control_frame.pack(pady=8, fill=tk.X, padx=12)

        self.status_label = tk.Label(control_frame, text="Initializing...", font=('Arial', 12))
        self.status_label.pack(side=tk.LEFT)

        self.restart_button = tk.Button(control_frame, text="Restart", command=self.restart_game)
        self.restart_button.pack(side=tk.RIGHT, padx=4)

        self.agent_info_label = tk.Label(control_frame, text="Agent cards: 0", font=('Arial', 11))
        self.agent_info_label.pack(side=tk.RIGHT, padx=16)

        body_frame = tk.Frame(root)
        body_frame.pack(fill=tk.BOTH, expand=True, padx=12, pady=8)

        left_frame = tk.Frame(body_frame)
        left_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        self.hand_label = tk.Label(left_frame, text="Your Hand:", font=('Arial', 13, 'underline'))
        self.hand_label.pack(anchor='w')

        self.hand_display = tk.Label(left_frame, text="", font=('Consolas', 12), justify=tk.LEFT, wraplength=420)
        self.hand_display.pack(anchor='w', pady=2)

        self.rank_map_label = tk.Label(left_frame, text="Rank mapping: 0=3,1=4,2=5,3=6,4=7,5=8,6=9,7=10,8=J,9=Q,10=K,11=A,12=2,13=SJ,14=BJ", font=('Arial', 10))
        self.rank_map_label.pack(anchor='w', pady=(2, 8))

        self.last_move_label = tk.Label(left_frame, text="Last Move:", font=('Arial', 13, 'underline'))
        self.last_move_label.pack(anchor='w', pady=(12, 0))

        self.last_move_display = tk.Label(left_frame, text="", font=('Consolas', 12), justify=tk.LEFT)
        self.last_move_display.pack(anchor='w')

        self.move_buttons_label = tk.Label(left_frame, text="Your Legal Moves:", font=('Arial', 13, 'underline'))
        self.move_buttons_label.pack(anchor='w', pady=(12, 0))

        # Create scrollable frame for moves
        moves_container = tk.Frame(left_frame)
        moves_container.pack(anchor='w', pady=4, fill=tk.BOTH, expand=True)

        moves_scrollbar = tk.Scrollbar(moves_container)
        moves_scrollbar.pack(side=tk.RIGHT, fill=tk.Y)

        self.moves_canvas = tk.Canvas(moves_container, yscrollcommand=moves_scrollbar.set, 
                                       highlightthickness=0, height=150)
        self.moves_canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        moves_scrollbar.config(command=self.moves_canvas.yview)

        self.moves_frame = tk.Frame(self.moves_canvas)
        self.moves_window = self.moves_canvas.create_window((0, 0), window=self.moves_frame, anchor='nw')
        
        # Bind mousewheel scrolling to canvas
        self.moves_canvas.bind_all("<MouseWheel>", self._on_mousewheel)
        self.moves_canvas.bind_all("<Button-4>", self._on_mousewheel)
        self.moves_canvas.bind_all("<Button-5>", self._on_mousewheel)

        right_frame = tk.Frame(body_frame)
        right_frame.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)

        hist_label = tk.Label(right_frame, text="Move History:", font=('Arial', 13, 'underline'))
        hist_label.pack(anchor='nw')

        self.history_text = tk.Text(right_frame, width=36, height=22, state=tk.DISABLED, font=('Consolas', 11))
        self.history_text.pack(fill=tk.BOTH, expand=True, pady=2)

        self.update_display()

    def restart_game(self):
        self.env = ZhengSanXianSimpleEnv(opponent_mode="user")
        self.obs, _ = self.env.reset()
        self.done = False
        self.history_text.configure(state=tk.NORMAL)
        self.history_text.delete('1.0', tk.END)
        self.history_text.configure(state=tk.DISABLED)
        self.status_label.config(text="New game started.")
        self.update_display()

    def append_history(self, text):
        self.history_text.configure(state=tk.NORMAL)
        self.history_text.insert(tk.END, text + "\n")
        self.history_text.see(tk.END)
        self.history_text.configure(state=tk.DISABLED)

    def _on_mousewheel(self, event):
        """Handle mousewheel scrolling for the moves canvas."""
        if self.moves_canvas.winfo_containing(event.x_root, event.y_root) != self.moves_canvas:
            return
        
        if event.num == 5 or event.delta < 0:
            self.moves_canvas.yview_scroll(3, "units")
        elif event.num == 4 or event.delta > 0:
            self.moves_canvas.yview_scroll(-3, "units")

    def update_display(self):
        user_hand = self.env._get_active_hand(1)
        agent_hand = self.env._get_active_hand(0)

        self.agent_info_label.config(text=f"Agent cards: {agent_hand.total_cards()}")
        self.hand_display.config(text=cards_to_string(user_hand.cards))

        last_move_str = move_to_string(self.env.last_move) if self.env.last_move else "None"
        self.last_move_display.config(text=last_move_str)

        for widget in self.moves_frame.winfo_children():
            widget.destroy()

        if self.done:
            self.status_label.config(text="Game over. Click Restart to play again.")
            return

        if self.env.current_player == 1:
            legal_moves = user_hand.get_legal_next_moves(self.env.last_move)
            if not legal_moves:
                legal_moves = [Move(np.zeros(15, dtype=int))]

            for idx, move in enumerate(legal_moves):
                move_str = move_to_string(move)
                btn = tk.Button(self.moves_frame, text=move_str, width=20,
                                command=lambda i=idx: self.make_move(i))
                btn.pack(side=tk.TOP, pady=3, anchor='w')

            # Configure scroll region
            self.moves_frame.update_idletasks()
            self.moves_canvas.configure(scrollregion=self.moves_canvas.bbox('all'))
            
            self.status_label.config(text="Your turn: select a move")
        else:
            self.status_label.config(text="Agent is thinking...")
            self.root.after(600, self.agent_move)

    def make_move(self, action_idx):
        if self.done or self.env.current_player != 1:
            return

        legal_moves = self.env.get_legal_moves()
        legal_indices = self.env.get_legal_action_indices()
        if not legal_moves:
            legal_moves = [Move(np.zeros(15, dtype=int))]
            legal_indices = [self.env.action_index_map[legal_moves[0]]]

        if action_idx < 0 or action_idx >= len(legal_moves):
            action_idx = len(legal_moves) - 1

        global_action_idx = legal_indices[action_idx]
        move = legal_moves[action_idx]
        self.append_history(f"You: {move_to_string(move)}")

        self.obs, reward, self.done, _, info = self.env.step(global_action_idx)

        if self.done:
            self.append_history(f"Game Over: {info}")
            messagebox.showinfo("Game Over", f"Game finished: {info}")
            self.status_label.config(text=f"Game Over: {info}")
        self.update_display()

    def agent_move(self):
        if self.done or self.env.current_player != 0:
            return

        legal_moves = self.env.get_legal_moves()
        legal_indices = self.env.get_legal_action_indices()

        if not legal_moves:
            legal_moves = [Move(np.zeros(15, dtype=int))]
            legal_indices = [self.env.action_index_map[legal_moves[0]]]

        best_action = legal_indices[0]
        if legal_indices:
            obs_tensor = torch.tensor(self.obs, dtype=torch.float32)
            q_vals = self.agent(obs_tensor)
            legal_q_vals = q_vals[legal_indices]
            best_in_legal = int(torch.argmax(legal_q_vals).item())
            best_action = legal_indices[best_in_legal]

        move = self.env.action_from_index(best_action)
        self.append_history(f"Agent: {move_to_string(move)}")

        self.obs, reward, self.done, _, info = self.env.step(best_action)

        if self.done:
            self.append_history(f"Game Over: {info}")
            messagebox.showinfo("Game Over", f"Game finished: {info}")
            self.status_label.config(text=f"Game Over: {info}")
        self.update_display()

if __name__ == "__main__":
    agent = load_agent("dqn_agent_epochs10000")
    if agent is None:
        print("Error: No trained agent found at trained_agents/dqn_agent_epochs1000.pth")
        print("Please run 'python train_agent.py' first to train an agent.")
        exit(1)
    
    root = tk.Tk()
    root.title("Zhengsanxian Card Game")
    ui = GameUI(root, agent)
    root.mainloop()