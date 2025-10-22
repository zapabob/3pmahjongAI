"""
Machine Learning AI for 3-player Mahjong using Deep Q-Network (DQN).
GPU-accelerated with PyTorch and CUDA12.
"""

import sys
import os
import random
import numpy as np
from typing import List, Optional, Tuple
from collections import deque

# Add parent directory to path for imports
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from core.tile import Tile, TileType
from core.game_state import GameState, Player
from .base_ai import BaseAI
from .evaluator import HandEvaluator

try:
    import torch
    import torch.nn as nn
    import torch.optim as optim
    import torch.nn.functional as F
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False
    print("Warning: PyTorch not available. ML AI will not function.")


class MahjongDQN(nn.Module):
    """
    Deep Q-Network for Mahjong.
    
    Architecture:
    - Input: State encoding (hand, discards, dora, game info)
    - Hidden layers with BatchNorm and Dropout
    - Output: Q-values for each possible action
    """
    
    def __init__(self, state_dim: int, action_dim: int, hidden_dims: List[int] = None):
        """
        Initialize DQN.
        
        Args:
            state_dim: Dimension of state encoding
            action_dim: Number of possible actions
            hidden_dims: Hidden layer dimensions
        """
        super(MahjongDQN, self).__init__()
        
        if hidden_dims is None:
            hidden_dims = [512, 256, 128]
        
        layers = []
        prev_dim = state_dim
        
        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(prev_dim, hidden_dim))
            layers.append(nn.ReLU())
            layers.append(nn.BatchNorm1d(hidden_dim))
            layers.append(nn.Dropout(0.2))
            prev_dim = hidden_dim
        
        # Output layer
        layers.append(nn.Linear(prev_dim, action_dim))
        
        self.network = nn.Sequential(*layers)
    
    def forward(self, state):
        """Forward pass."""
        return self.network(state)


class ReplayBuffer:
    """Experience replay buffer for DQN training."""
    
    def __init__(self, capacity: int = 100000):
        """
        Initialize replay buffer.
        
        Args:
            capacity: Maximum buffer size
        """
        self.buffer = deque(maxlen=capacity)
    
    def push(self, state, action, reward, next_state, done):
        """Add experience to buffer."""
        self.buffer.append((state, action, reward, next_state, done))
    
    def sample(self, batch_size: int) -> Tuple:
        """Sample a batch of experiences."""
        batch = random.sample(self.buffer, batch_size)
        
        states, actions, rewards, next_states, dones = zip(*batch)
        
        return (
            np.array(states),
            np.array(actions),
            np.array(rewards),
            np.array(next_states),
            np.array(dones)
        )
    
    def __len__(self):
        """Get buffer size."""
        return len(self.buffer)


class MLAI(BaseAI):
    """
    Machine Learning AI using Deep Q-Network.
    
    Features:
    - PyTorch DQN with GPU support
    - Experience replay
    - Target network
    - Epsilon-greedy exploration
    - CUDA12 acceleration (RTX3060+)
    """
    
    def __init__(
        self,
        player_id: int,
        name: str = "MLAI",
        device: str = "auto",
        learning_rate: float = 0.0001,
        gamma: float = 0.99,
        epsilon_start: float = 1.0,
        epsilon_end: float = 0.01,
        epsilon_decay: float = 0.995
    ):
        """
        Initialize ML AI.
        
        Args:
            player_id: Player ID
            name: AI name
            device: Device to use ("cuda", "cpu", or "auto")
            learning_rate: Learning rate
            gamma: Discount factor
            epsilon_start: Initial exploration rate
            epsilon_end: Final exploration rate
            epsilon_decay: Exploration decay rate
        """
        super().__init__(player_id, name)
        
        if not TORCH_AVAILABLE:
            raise ImportError("PyTorch is required for ML AI")
        
        # Device setup
        if device == "auto":
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)
        
        print(f"ML AI using device: {self.device}")
        if self.device.type == "cuda":
            print(f"GPU: {torch.cuda.get_device_name(0)}")
            print(f"CUDA Version: {torch.version.cuda}")
        
        # State and action dimensions
        self.state_dim = self._get_state_dim()
        self.action_dim = 34  # Max 34 different tiles to discard
        
        # Neural networks
        self.policy_net = MahjongDQN(self.state_dim, self.action_dim).to(self.device)
        self.target_net = MahjongDQN(self.state_dim, self.action_dim).to(self.device)
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.target_net.eval()
        
        # Optimizer
        self.optimizer = optim.Adam(self.policy_net.parameters(), lr=learning_rate)
        
        # Replay buffer
        self.replay_buffer = ReplayBuffer(capacity=100000)
        
        # Hyperparameters
        self.gamma = gamma
        self.epsilon = epsilon_start
        self.epsilon_end = epsilon_end
        self.epsilon_decay = epsilon_decay
        self.batch_size = 64
        self.target_update_freq = 1000
        self.training_steps = 0
        
        # Evaluator for fallback
        self.evaluator = HandEvaluator()
        
        # Training mode
        self.is_training = True
        
        # State encoding cache (for performance)
        self._state_cache = {}
        self._cache_size_limit = 500  # Smaller cache for state encoding
    
    def _get_state_dim(self) -> int:
        """
        Calculate state dimension.
        
        State encoding:
        - Hand tiles: 34 (tile counts)
        - Discards (3 players): 34 * 3 = 102
        - Dora indicators: 34
        - Melds: 34
        - Game info: 10 (round, points, etc.)
        
        Total: 34 + 102 + 34 + 34 + 10 = 214
        """
        return 214
    
    def _encode_state(self, player: Player, game_state: GameState) -> np.ndarray:
        """
        Encode game state into neural network input.
        
        Args:
            player: Current player
            game_state: Game state
        
        Returns:
            State encoding array
        """
        state = np.zeros(self.state_dim, dtype=np.float32)
        offset = 0
        
        # Hand tiles (34)
        for tile in player.hand:
            idx = tile.to_34_format()
            state[offset + idx] += 1
        offset += 34
        
        # Discards for each player (34 * 3 = 102)
        for p in game_state.players:
            for tile in p.discards:
                idx = tile.to_34_format()
                state[offset + idx] += 1
            offset += 34
        
        # Dora indicators (34)
        for dora in game_state.get_dora_tiles():
            idx = dora.to_34_format()
            state[offset + idx] += 1
        offset += 34
        
        # Melds (34)
        for meld in player.melds:
            for tile in meld:
                idx = tile.to_34_format()
                state[offset + idx] += 1
        offset += 34
        
        # Game info (10)
        state[offset] = game_state.round_wind / 2.0  # Normalize
        state[offset + 1] = game_state.round_number / 4.0
        state[offset + 2] = len(game_state.wall) / 70.0
        state[offset + 3] = player.points / 50000.0
        state[offset + 4] = 1.0 if player.is_riichi else 0.0
        state[offset + 5] = 1.0 if player.is_dealer else 0.0
        state[offset + 6] = len(player.kita_tiles) / 4.0
        state[offset + 7] = game_state.honba / 10.0
        state[offset + 8] = len(player.melds) / 4.0
        state[offset + 9] = sum(1 for t in player.hand if t.is_red) / 3.0
        
        return state
    
    def choose_discard(self, player: Player, game_state: GameState) -> Tile:
        """
        Choose which tile to discard using DQN.
        
        Args:
            player: Current player
            game_state: Game state
        
        Returns:
            Tile to discard
        """
        # Epsilon-greedy exploration
        if self.is_training and random.random() < self.epsilon:
            # Random action
            return random.choice(player.hand)
        
        # Get state encoding
        state = self._encode_state(player, game_state)
        state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
        
        # Get Q-values
        with torch.no_grad():
            q_values = self.policy_net(state_tensor).cpu().numpy()[0]
        
        # Get valid actions (tiles in hand)
        valid_actions = []
        for tile in player.hand:
            idx = tile.to_34_format()
            valid_actions.append((idx, tile))
        
        # Choose action with highest Q-value among valid actions
        best_action = None
        best_q = float('-inf')
        
        for idx, tile in valid_actions:
            if q_values[idx] > best_q:
                best_q = q_values[idx]
                best_action = tile
        
        if best_action is None:
            # Fallback to random
            return random.choice(player.hand)
        
        return best_action
    
    def should_riichi(self, player: Player, game_state: GameState, discard_tile: Tile) -> bool:
        """
        Decide whether to declare riichi.
        Uses rule-based logic for now.
        
        TODO: Integrate into DQN action space
        """
        # For now, use simple heuristic
        remaining_hand = [t for t in player.hand if t != discard_tile]
        shanten = self.evaluator.calculate_shanten(remaining_hand)
        
        if shanten == 0 and player.points >= 1000:
            # Tenpai and can afford riichi
            waiting = self.evaluator.get_waiting_tiles(remaining_hand)
            return len(waiting) >= 2  # Good wait
        
        return False
    
    def should_pon(self, player: Player, game_state: GameState, discard: Tile) -> bool:
        """Decide whether to call pon. Conservative for now."""
        return False
    
    def should_chii(self, player: Player, game_state: GameState, discard: Tile) -> Optional[List[Tile]]:
        """Decide whether to call chii. Not implemented."""
        return None
    
    def should_kan(self, player: Player, game_state: GameState, tile: Optional[Tile] = None) -> bool:
        """Decide whether to call kan. Conservative for now."""
        return False
    
    def train_step(self):
        """
        Perform one training step.
        
        Returns:
            Loss value
        """
        if len(self.replay_buffer) < self.batch_size:
            return None
        
        try:
            # Sample batch
            states, actions, rewards, next_states, dones = self.replay_buffer.sample(self.batch_size)
            
            # Convert to tensors
            states = torch.FloatTensor(states).to(self.device)
            actions = torch.LongTensor(actions).to(self.device)
            rewards = torch.FloatTensor(rewards).to(self.device)
            next_states = torch.FloatTensor(next_states).to(self.device)
            dones = torch.FloatTensor(dones).to(self.device)
            
            # Current Q-values
            current_q = self.policy_net(states).gather(1, actions.unsqueeze(1))
            
            # Next Q-values from target network
            with torch.no_grad():
                next_q = self.target_net(next_states).max(1)[0]
                target_q = rewards + (1 - dones) * self.gamma * next_q
            
            # Compute loss
            loss = F.smooth_l1_loss(current_q.squeeze(), target_q)
            
            # Optimize
            self.optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.policy_net.parameters(), 1.0)
            self.optimizer.step()
            
            # Update training steps
            self.training_steps += 1
            
            # Update target network
            if self.training_steps % self.target_update_freq == 0:
                self.target_net.load_state_dict(self.policy_net.state_dict())
            
            # Decay epsilon
            self.epsilon = max(self.epsilon_end, self.epsilon * self.epsilon_decay)
            
            return loss.item()
        
        except RuntimeError as e:
            if "out of memory" in str(e).lower() or "oom" in str(e).lower():
                print("❌ GPU Out of Memory (OOM) detected!")
                print("   Attempting to free GPU memory...")
                
                # Clear GPU cache
                if self.device.type == "cuda":
                    torch.cuda.empty_cache()
                
                # Reduce batch size automatically
                if self.batch_size > 16:
                    self.batch_size = max(16, self.batch_size // 2)
                    print(f"   Reduced batch size to {self.batch_size}")
                else:
                    print("   Batch size already at minimum, consider using CPU")
                    print("   Falling back to CPU...")
                    self._fallback_to_cpu()
                
                return None
            else:
                print(f"❌ RuntimeError during training: {e}")
                raise
        
        except Exception as e:
            print(f"❌ Unexpected error during training: {type(e).__name__}: {e}")
            return None
    
    def _fallback_to_cpu(self):
        """Fallback to CPU when GPU fails."""
        try:
            print("🔄 Moving models to CPU...")
            self.device = torch.device("cpu")
            self.policy_net = self.policy_net.to(self.device)
            self.target_net = self.target_net.to(self.device)
            print("✅ Successfully moved to CPU")
        except Exception as e:
            print(f"❌ Failed to move to CPU: {e}")
    
    def save_model(self, path: str):
        """Save model weights."""
        torch.save({
            'policy_net': self.policy_net.state_dict(),
            'target_net': self.target_net.state_dict(),
            'optimizer': self.optimizer.state_dict(),
            'epsilon': self.epsilon,
            'training_steps': self.training_steps,
        }, path)
        print(f"Model saved to {path}")
    
    def load_model(self, path: str):
        """Load model weights."""
        checkpoint = torch.load(path, map_location=self.device)
        self.policy_net.load_state_dict(checkpoint['policy_net'])
        self.target_net.load_state_dict(checkpoint['target_net'])
        self.optimizer.load_state_dict(checkpoint['optimizer'])
        self.epsilon = checkpoint['epsilon']
        self.training_steps = checkpoint['training_steps']
        print(f"Model loaded from {path}")


if __name__ == "__main__":
    # テスト
    print("=== 機械学習AIテスト ===")
    
    if TORCH_AVAILABLE:
        # GPU情報表示
        print(f"PyTorch version: {torch.__version__}")
        print(f"CUDA available: {torch.cuda.is_available()}")
        
        if torch.cuda.is_available():
            print(f"CUDA version: {torch.version.cuda}")
            print(f"GPU: {torch.cuda.get_device_name(0)}")
            print(f"GPU memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")
        
        # AI作成
        ai = MLAI(player_id=0, name="TestMLAI", device="auto")
        
        print(f"\nModel: {ai.policy_net}")
        print(f"State dim: {ai.state_dim}")
        print(f"Action dim: {ai.action_dim}")
        print(f"Parameters: {sum(p.numel() for p in ai.policy_net.parameters()):,}")
    else:
        print("PyTorch not available")

