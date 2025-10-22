"""
Self-play training system for Mahjong AI.
GPU-accelerated training with checkpoints and progress visualization.
"""

import sys
import os
import time
import json
import pickle
from datetime import datetime
from typing import List, Dict, Optional
from pathlib import Path

# Add parent directory to path for imports
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from core.game_state import GameState
from core.tile import Tile
from .hybrid_ai import HybridAI
from .ml_ai import MLAI, TORCH_AVAILABLE
from .rule_based_ai import RuleBasedAI

try:
    from tqdm import tqdm
    TQDM_AVAILABLE = True
except ImportError:
    TQDM_AVAILABLE = False
    print("Warning: tqdm not available. Progress bars disabled.")

try:
    import matplotlib
    matplotlib.use('Agg')  # Non-interactive backend
    import matplotlib.pyplot as plt
    import numpy as np
    MATPLOTLIB_AVAILABLE = True
except ImportError:
    MATPLOTLIB_AVAILABLE = False
    print("Warning: matplotlib not available. Plotting disabled.")


class TrainingStats:
    """Tracks training statistics."""
    
    def __init__(self):
        """Initialize stats."""
        self.episodes = []
        self.losses = []
        self.win_rates = []
        self.avg_points = []
        self.epsilons = []
        self.timestamps = []
    
    def record(self, episode: int, loss: float, win_rate: float, avg_points: float, epsilon: float):
        """Record stats for an episode."""
        self.episodes.append(episode)
        self.losses.append(loss)
        self.win_rates.append(win_rate)
        self.avg_points.append(avg_points)
        self.epsilons.append(epsilon)
        self.timestamps.append(time.time())
    
    def save(self, path: str):
        """Save stats to file."""
        data = {
            'episodes': self.episodes,
            'losses': self.losses,
            'win_rates': self.win_rates,
            'avg_points': self.avg_points,
            'epsilons': self.epsilons,
            'timestamps': self.timestamps,
        }
        with open(path, 'w') as f:
            json.dump(data, f, indent=2)
    
    def load(self, path: str):
        """Load stats from file."""
        with open(path, 'r') as f:
            data = json.load(f)
        
        self.episodes = data['episodes']
        self.losses = data['losses']
        self.win_rates = data['win_rates']
        self.avg_points = data['avg_points']
        self.epsilons = data['epsilons']
        self.timestamps = data['timestamps']


class MahjongTrainer:
    """
    Self-play training system for Mahjong AI.
    
    Features:
    - Self-play against rule-based and other ML agents
    - GPU-accelerated training (RTX3060+)
    - Checkpoint saving (every N episodes)
    - Progress visualization with tqdm
    - Learning curve plotting
    - Crash recovery
    """
    
    def __init__(
        self,
        save_dir: str = "checkpoints",
        device: str = "auto",
        checkpoint_interval: int = 100,
        eval_interval: int = 50
    ):
        """
        Initialize trainer.
        
        Args:
            save_dir: Directory for checkpoints
            device: Device for training
            checkpoint_interval: Save checkpoint every N episodes
            eval_interval: Evaluate every N episodes
        """
        self.save_dir = Path(save_dir)
        self.save_dir.mkdir(parents=True, exist_ok=True)
        
        self.device = device
        self.checkpoint_interval = checkpoint_interval
        self.eval_interval = eval_interval
        
        # Create training AI (learner)
        if TORCH_AVAILABLE:
            self.learner = HybridAI(
                player_id=0,
                name="Learner",
                base_alpha=0.3,
                device=device
            )
            self.learner.set_training_mode(True)
        else:
            raise ImportError("PyTorch required for training")
        
        # Create opponent AIs
        self.opponents = [
            RuleBasedAI(player_id=1, name="RuleAI1", aggressiveness=0.5),
            RuleBasedAI(player_id=2, name="RuleAI2", aggressiveness=0.7),
        ]
        
        # Stats
        self.stats = TrainingStats()
        self.total_episodes = 0
        self.recent_losses = []
        
        # Session ID for recovery
        self.session_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    def train_episode(self, game_state: GameState) -> Dict:
        """
        Train one episode (one complete game).
        
        Args:
            game_state: Game state
        
        Returns:
            Episode results
        """
        episode_losses = []
        episode_rewards = []
        
        # Play until game over
        max_turns = 200  # Safety limit
        turn = 0
        
        while not game_state.is_game_over and turn < max_turns:
            current_player = game_state.get_current_player()
            player_id = game_state.current_player
            
            # Get AI for current player
            if player_id == 0:
                ai = self.learner
            else:
                ai = self.opponents[player_id - 1]
            
            # Draw tile
            drawn_tile = game_state.draw_tile()
            if drawn_tile is None:
                # Wall empty - draw
                game_state.end_round(is_draw=True)
                break
            
            current_player.add_tile(drawn_tile)
            
            # AI chooses discard
            discard_tile = ai.choose_discard(current_player, game_state)
            
            # Discard
            current_player.discard_tile(discard_tile)
            
            # Train learner
            if player_id == 0 and self.learner.has_ml:
                loss = self.learner.train_step()
                if loss is not None:
                    episode_losses.append(loss)
            
            # Next turn
            game_state.next_turn()
            turn += 1
        
        # Calculate rewards
        learner_player = game_state.players[0]
        final_points = learner_player.points
        
        # Episode results
        results = {
            'turns': turn,
            'final_points': final_points,
            'avg_loss': sum(episode_losses) / len(episode_losses) if episode_losses else 0.0,
            'is_winner': final_points == max(p.points for p in game_state.players),
        }
        
        return results
    
    def train(
        self,
        num_episodes: int = 1000,
        resume_from: Optional[str] = None
    ):
        """
        Train the AI for multiple episodes.
        
        Args:
            num_episodes: Number of episodes to train
            resume_from: Path to checkpoint to resume from
        """
        print("=" * 60)
        print("🀄 麻雀AI トレーニング開始 🀄")
        print("=" * 60)
        print(f"Session ID: {self.session_id}")
        print(f"Device: {self.device}")
        print(f"Episodes: {num_episodes}")
        print(f"Checkpoint interval: {self.checkpoint_interval}")
        print("=" * 60)
        
        # Resume if checkpoint provided
        start_episode = 0
        if resume_from:
            self._load_checkpoint(resume_from)
            start_episode = self.total_episodes
            print(f"Resumed from episode {start_episode}")
        
        # Progress bar
        if TQDM_AVAILABLE:
            pbar = tqdm(total=num_episodes, initial=start_episode, desc="Training")
        
        # Training loop
        recent_wins = []
        recent_points = []
        
        for episode in range(start_episode, start_episode + num_episodes):
            # Create new game
            game = GameState.new_game([
                self.learner.name,
                self.opponents[0].name,
                self.opponents[1].name,
            ])
            
            # Train episode
            results = self.train_episode(game)
            
            # Update stats
            recent_wins.append(1 if results['is_winner'] else 0)
            recent_points.append(results['final_points'])
            
            if len(recent_wins) > 100:
                recent_wins.pop(0)
                recent_points.pop(0)
            
            win_rate = sum(recent_wins) / len(recent_wins)
            avg_points = sum(recent_points) / len(recent_points)
            epsilon = self.learner.ml_ai.epsilon if self.learner.has_ml else 0.0
            
            # Record stats
            self.stats.record(
                episode=episode,
                loss=results['avg_loss'],
                win_rate=win_rate,
                avg_points=avg_points,
                epsilon=epsilon
            )
            
            # Update progress
            if TQDM_AVAILABLE:
                pbar.update(1)
                pbar.set_postfix({
                    'WinRate': f"{win_rate:.2%}",
                    'AvgPts': f"{avg_points:.0f}",
                    'Loss': f"{results['avg_loss']:.4f}",
                    'ε': f"{epsilon:.3f}"
                })
            
            # Checkpoint
            if (episode + 1) % self.checkpoint_interval == 0:
                self._save_checkpoint(episode + 1)
                if TQDM_AVAILABLE:
                    tqdm.write(f"✅ Checkpoint saved at episode {episode + 1}")
            
            # Evaluation
            if (episode + 1) % self.eval_interval == 0:
                self._evaluate(episode + 1)
            
            self.total_episodes = episode + 1
        
        if TQDM_AVAILABLE:
            pbar.close()
        
        # Final save
        self._save_checkpoint(self.total_episodes, final=True)
        self._plot_learning_curve()
        
        print("\n" + "=" * 60)
        print("🎉 トレーニング完了! 🎉")
        print("=" * 60)
        print(f"Total episodes: {self.total_episodes}")
        print(f"Final win rate: {win_rate:.2%}")
        print(f"Final avg points: {avg_points:.0f}")
        print("=" * 60)
    
    def _save_checkpoint(self, episode: int, final: bool = False):
        """Save training checkpoint."""
        suffix = "final" if final else f"ep{episode}"
        
        # Save model
        model_path = self.save_dir / f"model_{self.session_id}_{suffix}.pt"
        self.learner.save_model(str(model_path))
        
        # Save stats
        stats_path = self.save_dir / f"stats_{self.session_id}_{suffix}.json"
        self.stats.save(str(stats_path))
        
        # Save full state (pickle)
        state_path = self.save_dir / f"state_{self.session_id}_{suffix}.pkl"
        with open(state_path, 'wb') as f:
            pickle.dump({
                'episode': episode,
                'session_id': self.session_id,
                'total_episodes': self.total_episodes,
            }, f)
    
    def _load_checkpoint(self, path: str):
        """Load training checkpoint."""
        # Load model
        self.learner.load_model(path)
        
        # Try to load stats
        stats_path = path.replace('model_', 'stats_').replace('.pt', '.json')
        if os.path.exists(stats_path):
            self.stats.load(stats_path)
        
        # Try to load state
        state_path = path.replace('model_', 'state_').replace('.pt', '.pkl')
        if os.path.exists(state_path):
            with open(state_path, 'rb') as f:
                state = pickle.load(f)
                self.total_episodes = state.get('total_episodes', 0)
                self.session_id = state.get('session_id', self.session_id)
    
    def _evaluate(self, episode: int):
        """Evaluate current model."""
        # TODO: Implement proper evaluation against benchmark opponents
        pass
    
    def _plot_learning_curve(self):
        """Plot learning curves."""
        if not MATPLOTLIB_AVAILABLE:
            return
        
        fig, axes = plt.subplots(2, 2, figsize=(12, 10))
        fig.suptitle('Mahjong AI Training Progress', fontsize=16)
        
        # Win rate
        axes[0, 0].plot(self.stats.episodes, self.stats.win_rates)
        axes[0, 0].set_title('Win Rate')
        axes[0, 0].set_xlabel('Episode')
        axes[0, 0].set_ylabel('Win Rate')
        axes[0, 0].grid(True)
        
        # Average points
        axes[0, 1].plot(self.stats.episodes, self.stats.avg_points)
        axes[0, 1].set_title('Average Points')
        axes[0, 1].set_xlabel('Episode')
        axes[0, 1].set_ylabel('Points')
        axes[0, 1].grid(True)
        
        # Loss
        axes[1, 0].plot(self.stats.episodes, self.stats.losses)
        axes[1, 0].set_title('Training Loss')
        axes[1, 0].set_xlabel('Episode')
        axes[1, 0].set_ylabel('Loss')
        axes[1, 0].grid(True)
        axes[1, 0].set_yscale('log')
        
        # Epsilon
        axes[1, 1].plot(self.stats.episodes, self.stats.epsilons)
        axes[1, 1].set_title('Epsilon (Exploration Rate)')
        axes[1, 1].set_xlabel('Episode')
        axes[1, 1].set_ylabel('Epsilon')
        axes[1, 1].grid(True)
        
        plt.tight_layout()
        
        plot_path = self.save_dir / f"learning_curve_{self.session_id}.png"
        plt.savefig(plot_path, dpi=150)
        plt.close()
        
        print(f"📊 Learning curve saved to {plot_path}")


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Train Mahjong AI")
    parser.add_argument("--episodes", type=int, default=1000, help="Number of episodes")
    parser.add_argument("--device", type=str, default="auto", help="Device (cuda/cpu/auto)")
    parser.add_argument("--checkpoint-interval", type=int, default=100, help="Checkpoint interval")
    parser.add_argument("--resume", type=str, default=None, help="Resume from checkpoint")
    
    args = parser.parse_args()
    
    # Create trainer
    trainer = MahjongTrainer(
        save_dir="checkpoints",
        device=args.device,
        checkpoint_interval=args.checkpoint_interval
    )
    
    # Train
    trainer.train(
        num_episodes=args.episodes,
        resume_from=args.resume
    )

