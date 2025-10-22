"""
Transformer AI Trainer for self-play learning.
AI同士の対戦で学習するシステム。
"""

import sys
import os
import time
from pathlib import Path
from typing import List, Tuple

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from core.game_state import GameState
from core.rules import SanmaRules
from .transformer_ai import TransformerAI, TORCH_AVAILABLE

if TORCH_AVAILABLE:
    import torch
    from tqdm import tqdm
    import matplotlib.pyplot as plt


class TransformerTrainer:
    """
    Transformer AI のトレーナー。
    自己対戦による強化学習を実行。
    """
    
    def __init__(
        self,
        save_dir: str = "checkpoints/transformer",
        device: str = "auto",
        checkpoint_interval: int = 100,
        log_interval: int = 10
    ):
        """
        Initialize trainer.
        
        Args:
            save_dir: チェックポイント保存ディレクトリ
            device: 使用デバイス
            checkpoint_interval: チェックポイント保存間隔
            log_interval: ログ出力間隔
        """
        if not TORCH_AVAILABLE:
            raise ImportError("PyTorch is required for training")
        
        self.save_dir = Path(save_dir)
        self.save_dir.mkdir(parents=True, exist_ok=True)
        
        self.device_name = device
        self.checkpoint_interval = checkpoint_interval
        self.log_interval = log_interval
        
        # Training metrics
        self.episode_rewards = []
        self.episode_lengths = []
        self.losses = []
        
        print("🤖 Transformer Trainer initialized")
        print(f"   Save directory: {self.save_dir}")
        print(f"   Device: {device}")
    
    def train(
        self,
        num_episodes: int = 1000,
        max_turns_per_episode: int = 200
    ):
        """
        自己対戦による学習を実行。
        
        Args:
            num_episodes: エピソード数
            max_turns_per_episode: 1エピソード当たりの最大ターン数
        """
        print(f"\n🚀 Starting Transformer AI training: {num_episodes} episodes")
        print(f"   Max turns per episode: {max_turns_per_episode}")
        
        # Create 3 AI players
        ai_players = [
            TransformerAI(player_id=i, name=f"TransformerAI_{i}", device=self.device_name)
            for i in range(3)
        ]
        
        print(f"\n✅ Created {len(ai_players)} AI players")
        
        # Training loop with tqdm
        with tqdm(total=num_episodes, desc="Training", unit="episode") as pbar:
            for episode in range(num_episodes):
                # Play one episode
                episode_reward, episode_length, episode_losses = self._play_episode(
                    ai_players,
                    max_turns_per_episode
                )
                
                # Record metrics
                self.episode_rewards.append(episode_reward)
                self.episode_lengths.append(episode_length)
                if episode_losses:
                    self.losses.extend(episode_losses)
                
                # Update progress bar
                pbar.update(1)
                pbar.set_postfix({
                    'reward': f'{episode_reward:.2f}',
                    'length': episode_length,
                    'epsilon': f'{ai_players[0].epsilon:.3f}',
                    'loss': f'{episode_losses[-1]:.4f}' if episode_losses else 'N/A'
                })
                
                # Log
                if (episode + 1) % self.log_interval == 0:
                    avg_reward = sum(self.episode_rewards[-self.log_interval:]) / self.log_interval
                    print(f"\n📊 Episode {episode + 1}/{num_episodes}")
                    print(f"   Avg reward (last {self.log_interval}): {avg_reward:.2f}")
                    print(f"   Epsilon: {ai_players[0].epsilon:.3f}")
                
                # Save checkpoint
                if (episode + 1) % self.checkpoint_interval == 0:
                    self._save_checkpoint(ai_players[0], episode + 1)
        
        print("\n✅ Training complete!")
        
        # Plot learning curves
        self._plot_learning_curves()
        
        # Final save
        self._save_checkpoint(ai_players[0], num_episodes, final=True)
    
    def _play_episode(
        self,
        ai_players: List[TransformerAI],
        max_turns: int
    ) -> Tuple[float, int, List[float]]:
        """
        1エピソードをプレイ。
        
        Returns:
            (total_reward, episode_length, losses)
        """
        # Create new game
        player_names = [ai.name for ai in ai_players]
        game = GameState.new_game(player_names)
        
        episode_reward = 0.0
        episode_length = 0
        episode_losses = []
        
        # Store experiences for each player
        experiences = [[] for _ in range(3)]
        
        # Game loop
        for turn in range(max_turns):
            if game.is_game_over or len(game.wall) == 0:
                break
            
            current_player_id = game.current_player
            current_player = game.get_current_player()
            ai = ai_players[current_player_id]
            
            # Encode current state
            state = ai._encode_state(current_player, game)
            
            # Draw tile
            drawn_tile = game.draw_tile()
            if drawn_tile is None:
                game.end_round(is_draw=True)
                break
            
            current_player.add_tile(drawn_tile)
            
            # Check tsumo
            if SanmaRules.can_tsumo(current_player):
                # Win!
                reward = 100.0 * (1 + current_player.points / 25000.0)
                experiences[current_player_id].append((state, 0, reward, state, True))
                game.end_round(winner_id=current_player_id)
                episode_reward += reward
                break
            
            # Choose discard
            discard = ai.choose_discard(current_player, game)
            action_idx = discard.to_34_format()
            
            # Discard
            current_player.discard_tile(discard)
            
            # Encode next state
            next_state = ai._encode_state(current_player, game)
            
            # Small negative reward for each turn (encourage efficiency)
            reward = -0.1
            
            # Store experience
            experiences[current_player_id].append((state, action_idx, reward, next_state, False))
            
            # Next turn
            game.next_turn()
            episode_length += 1
        
        # Add final rewards based on game result
        if not game.is_game_over and len(game.wall) > 0:
            # Game ended normally - add final rewards
            rankings = game.get_rankings()
            for rank, player in rankings:
                player_id = player.player_id
                final_reward = (4 - rank) * 10.0  # 1位:30, 2位:20, 3位:10
                
                # Update last experience's reward
                if experiences[player_id]:
                    last_exp = experiences[player_id][-1]
                    experiences[player_id][-1] = (
                        last_exp[0], last_exp[1],
                        last_exp[2] + final_reward,
                        last_exp[3], last_exp[4]
                    )
        
        # Store all experiences in replay buffers
        for player_id, ai in enumerate(ai_players):
            for exp in experiences[player_id]:
                ai.store_experience(*exp)
        
        # Train each AI
        for ai in ai_players:
            if len(ai.replay_buffer) >= ai.batch_size:
                loss = ai.train_step()
                if loss is not None:
                    episode_losses.append(loss)
        
        return episode_reward, episode_length, episode_losses
    
    def _save_checkpoint(self, ai: TransformerAI, episode: int, final: bool = False):
        """Save checkpoint."""
        suffix = "final" if final else f"ep{episode}"
        path = self.save_dir / f"transformer_ai_{suffix}.pth"
        
        ai.save_model(str(path))
        
        # Also save metrics
        metrics_path = self.save_dir / f"metrics_{suffix}.pth"
        torch.save({
            'episode_rewards': self.episode_rewards,
            'episode_lengths': self.episode_lengths,
            'losses': self.losses,
        }, metrics_path)
    
    def _plot_learning_curves(self):
        """Plot learning curves."""
        try:
            plt.style.use('seaborn-v0_8-darkgrid')
        except:
            pass
        
        fig, axes = plt.subplots(2, 2, figsize=(12, 8))
        
        # Episode rewards
        axes[0, 0].plot(self.episode_rewards, alpha=0.6)
        if len(self.episode_rewards) > 10:
            # Moving average
            window = 10
            moving_avg = [
                sum(self.episode_rewards[max(0, i-window):i+1]) / min(i+1, window)
                for i in range(len(self.episode_rewards))
            ]
            axes[0, 0].plot(moving_avg, 'r-', linewidth=2, label='Moving Avg')
            axes[0, 0].legend()
        axes[0, 0].set_title('Episode Rewards')
        axes[0, 0].set_xlabel('Episode')
        axes[0, 0].set_ylabel('Total Reward')
        
        # Episode lengths
        axes[0, 1].plot(self.episode_lengths, alpha=0.6, color='green')
        axes[0, 1].set_title('Episode Lengths')
        axes[0, 1].set_xlabel('Episode')
        axes[0, 1].set_ylabel('Turns')
        
        # Loss
        if self.losses:
            axes[1, 0].plot(self.losses, alpha=0.6, color='orange')
            axes[1, 0].set_title('Training Loss')
            axes[1, 0].set_xlabel('Training Step')
            axes[1, 0].set_ylabel('Loss')
        
        # Win distribution (if available)
        axes[1, 1].text(
            0.5, 0.5,
            f'Total Episodes: {len(self.episode_rewards)}\n'
            f'Avg Reward: {sum(self.episode_rewards)/len(self.episode_rewards):.2f}\n'
            f'Max Reward: {max(self.episode_rewards):.2f}',
            ha='center', va='center',
            fontsize=12
        )
        axes[1, 1].set_title('Training Summary')
        axes[1, 1].axis('off')
        
        plt.tight_layout()
        
        # Save figure
        save_path = self.save_dir / "learning_curves.png"
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"\n📊 Learning curves saved to {save_path}")
        
        plt.close()


if __name__ == "__main__":
    # Training example
    print("=== Transformer AI Training Test ===\n")
    
    if TORCH_AVAILABLE:
        trainer = TransformerTrainer(
            save_dir="checkpoints/transformer",
            device="auto",
            checkpoint_interval=50
        )
        
        # Short training run for testing
        trainer.train(num_episodes=100, max_turns_per_episode=100)
    else:
        print("PyTorch not available")

