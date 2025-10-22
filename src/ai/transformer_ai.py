"""
Transformer-based AI for 3-player Mahjong.
Uses attention mechanism for better decision making.
"""

import sys
import os
import random
import numpy as np
from typing import List, Optional, Tuple
from collections import deque

# Add parent directory to path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from core.tile import Tile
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
    print("Warning: PyTorch not available. Transformer AI will not function.")


class MultiHeadAttention(nn.Module):
    """Multi-head attention mechanism for Mahjong state."""
    
    def __init__(self, d_model: int, num_heads: int, dropout: float = 0.1):
        """
        Initialize multi-head attention.
        
        Args:
            d_model: Model dimension
            num_heads: Number of attention heads
            dropout: Dropout rate
        """
        super(MultiHeadAttention, self).__init__()
        
        assert d_model % num_heads == 0, "d_model must be divisible by num_heads"
        
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads
        
        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, d_model)
        self.W_v = nn.Linear(d_model, d_model)
        self.W_o = nn.Linear(d_model, d_model)
        
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, query, key, value, mask=None):
        """Forward pass."""
        batch_size = query.size(0)
        
        # Linear projections
        Q = self.W_q(query).view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)
        K = self.W_k(key).view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)
        V = self.W_v(value).view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)
        
        # Attention
        scores = torch.matmul(Q, K.transpose(-2, -1)) / np.sqrt(self.d_k)
        
        if mask is not None:
            scores = scores.masked_fill(mask == 0, -1e9)
        
        attention = F.softmax(scores, dim=-1)
        attention = self.dropout(attention)
        
        # Apply attention to values
        context = torch.matmul(attention, V)
        
        # Concatenate heads
        context = context.transpose(1, 2).contiguous().view(batch_size, -1, self.d_model)
        
        # Output projection
        output = self.W_o(context)
        
        return output, attention


class TransformerBlock(nn.Module):
    """Transformer encoder block."""
    
    def __init__(self, d_model: int, num_heads: int, d_ff: int, dropout: float = 0.1):
        """
        Initialize transformer block.
        
        Args:
            d_model: Model dimension
            num_heads: Number of attention heads
            d_ff: Feed-forward dimension
            dropout: Dropout rate
        """
        super(TransformerBlock, self).__init__()
        
        self.attention = MultiHeadAttention(d_model, num_heads, dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        
        self.feed_forward = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout)
        )
    
    def forward(self, x, mask=None):
        """Forward pass with residual connections."""
        # Self-attention with residual
        attn_output, _ = self.attention(x, x, x, mask)
        x = self.norm1(x + attn_output)
        
        # Feed-forward with residual
        ff_output = self.feed_forward(x)
        x = self.norm2(x + ff_output)
        
        return x


class MahjongTransformer(nn.Module):
    """
    Transformer-based Mahjong AI model.
    
    Architecture:
    - Embedding layer for tiles
    - Multiple transformer blocks
    - Action prediction head
    - Value estimation head
    """
    
    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        d_model: int = 256,
        num_heads: int = 8,
        num_layers: int = 4,
        d_ff: int = 1024,
        dropout: float = 0.1
    ):
        """
        Initialize Transformer model.
        
        Args:
            state_dim: State encoding dimension
            action_dim: Number of possible actions
            d_model: Model dimension
            num_heads: Number of attention heads
            num_layers: Number of transformer layers
            d_ff: Feed-forward dimension
            dropout: Dropout rate
        """
        super(MahjongTransformer, self).__init__()
        
        self.d_model = d_model
        
        # Input projection
        self.input_proj = nn.Sequential(
            nn.Linear(state_dim, d_model),
            nn.LayerNorm(d_model),
            nn.Dropout(dropout)
        )
        
        # Positional encoding (for sequence modeling)
        self.pos_encoding = nn.Parameter(torch.randn(1, 100, d_model))
        
        # Transformer blocks
        self.transformer_blocks = nn.ModuleList([
            TransformerBlock(d_model, num_heads, d_ff, dropout)
            for _ in range(num_layers)
        ])
        
        # Policy head (action distribution)
        self.policy_head = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model // 2, action_dim)
        )
        
        # Value head (state value estimation)
        self.value_head = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model // 2, 1)
        )
    
    def forward(self, state, mask=None):
        """
        Forward pass.
        
        Args:
            state: State encoding (batch_size, state_dim)
            mask: Attention mask
        
        Returns:
            (policy_logits, value)
        """
        # Project input
        x = self.input_proj(state)
        
        # Add positional encoding
        if len(x.shape) == 2:
            x = x.unsqueeze(1)  # (batch, 1, d_model)
        
        seq_len = x.size(1)
        x = x + self.pos_encoding[:, :seq_len, :]
        
        # Transformer blocks
        for block in self.transformer_blocks:
            x = block(x, mask)
        
        # Pool sequence (use first token or mean)
        pooled = x.mean(dim=1)  # (batch, d_model)
        
        # Policy and value heads
        policy_logits = self.policy_head(pooled)
        value = self.value_head(pooled)
        
        return policy_logits, value


class TransformerAI(BaseAI):
    """
    Transformer-based AI for Mahjong.
    
    Features:
    - Attention mechanism for better tile relationships
    - Policy gradient learning
    - Self-play training
    - Experience replay with priority
    """
    
    def __init__(
        self,
        player_id: int,
        name: str = "TransformerAI",
        device: str = "auto",
        learning_rate: float = 0.0001,
        gamma: float = 0.99
    ):
        """
        Initialize Transformer AI.
        
        Args:
            player_id: Player ID
            name: AI name
            device: Device to use
            learning_rate: Learning rate
            gamma: Discount factor
        """
        super().__init__(player_id, name)
        
        if not TORCH_AVAILABLE:
            raise ImportError("PyTorch is required for Transformer AI")
        
        # Device setup
        if device == "auto":
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)
        
        print(f"Transformer AI using device: {self.device}")
        if self.device.type == "cuda":
            print(f"GPU: {torch.cuda.get_device_name(0)}")
        
        # Model dimensions
        self.state_dim = 214  # Same as DQN
        self.action_dim = 34
        
        # Transformer model
        self.model = MahjongTransformer(
            state_dim=self.state_dim,
            action_dim=self.action_dim,
            d_model=256,
            num_heads=8,
            num_layers=4,
            d_ff=1024,
            dropout=0.1
        ).to(self.device)
        
        # Optimizer
        self.optimizer = optim.AdamW(
            self.model.parameters(),
            lr=learning_rate,
            weight_decay=0.01
        )
        
        # Learning parameters
        self.gamma = gamma
        self.epsilon = 1.0
        self.epsilon_min = 0.01
        self.epsilon_decay = 0.995
        
        # Experience replay
        self.replay_buffer = deque(maxlen=50000)
        self.batch_size = 32
        
        # Training metrics
        self.training_steps = 0
        self.episode_rewards = []
        
        # Evaluator for fallback
        self.evaluator = HandEvaluator()
        
        # Training mode
        self.is_training = True
        
        print(f"Transformer AI initialized:")
        print(f"  Parameters: {sum(p.numel() for p in self.model.parameters()):,}")
        print(f"  d_model: {self.model.d_model}")
    
    def _encode_state(self, player: Player, game_state: GameState) -> np.ndarray:
        """
        Encode game state (same as DQN for compatibility).
        
        Returns:
            State encoding array (214 dimensions)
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
            for tile in meld.tiles:
                idx = tile.to_34_format()
                state[offset + idx] += 1
        offset += 34
        
        # Game info (10)
        state[offset] = game_state.round_wind / 2.0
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
        Choose which tile to discard using Transformer.
        
        Args:
            player: Current player
            game_state: Game state
        
        Returns:
            Tile to discard
        """
        # Epsilon-greedy exploration
        if self.is_training and random.random() < self.epsilon:
            return random.choice(player.hand)
        
        # Encode state
        state = self._encode_state(player, game_state)
        state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
        
        # Get policy and value
        with torch.no_grad():
            policy_logits, value = self.model(state_tensor)
            policy_logits = policy_logits.cpu().numpy()[0]
        
        # Get valid actions (tiles in hand)
        valid_actions = []
        for tile in player.hand:
            idx = tile.to_34_format()
            valid_actions.append((idx, tile, policy_logits[idx]))
        
        # Sort by policy score
        valid_actions.sort(key=lambda x: x[2], reverse=True)
        
        # Choose best action
        if valid_actions:
            return valid_actions[0][1]
        
        return random.choice(player.hand)
    
    def should_riichi(self, player: Player, game_state: GameState, discard_tile: Tile) -> bool:
        """Decide whether to declare riichi."""
        remaining_hand = [t for t in player.hand if t != discard_tile]
        shanten = self.evaluator.calculate_shanten(remaining_hand)
        
        if shanten == 0 and player.points >= 1000:
            waiting = self.evaluator.get_waiting_tiles(remaining_hand)
            return len(waiting) >= 2
        
        return False
    
    def should_pon(self, player: Player, game_state: GameState, discard: Tile) -> bool:
        """Decide whether to call pon (conservative for now)."""
        # Use simple heuristic for now
        if discard.is_dragon() or discard.is_red:
            return True
        return False
    
    def should_chii(self, player: Player, game_state: GameState, discard: Tile) -> Optional[List[Tile]]:
        """Decide whether to call chii (conservative)."""
        return None
    
    def should_kan(self, player: Player, game_state: GameState, tile: Optional[Tile] = None) -> bool:
        """Decide whether to call kan (conservative)."""
        return False
    
    def store_experience(self, state, action, reward, next_state, done):
        """Store experience in replay buffer."""
        self.replay_buffer.append((state, action, reward, next_state, done))
    
    def train_step(self):
        """
        Perform one training step using policy gradient.
        
        Returns:
            Loss value
        """
        if len(self.replay_buffer) < self.batch_size:
            return None
        
        try:
            # Sample batch
            batch = random.sample(self.replay_buffer, self.batch_size)
            states, actions, rewards, next_states, dones = zip(*batch)
            
            # Convert to tensors
            states = torch.FloatTensor(np.array(states)).to(self.device)
            actions = torch.LongTensor(actions).to(self.device)
            rewards = torch.FloatTensor(rewards).to(self.device)
            next_states = torch.FloatTensor(np.array(next_states)).to(self.device)
            dones = torch.FloatTensor(dones).to(self.device)
            
            # Forward pass
            policy_logits, values = self.model(states)
            
            # Get action probabilities
            policy = F.softmax(policy_logits, dim=-1)
            log_policy = F.log_softmax(policy_logits, dim=-1)
            
            # Selected action log probabilities
            log_probs = log_policy.gather(1, actions.unsqueeze(1)).squeeze()
            
            # Next state values
            with torch.no_grad():
                _, next_values = self.model(next_states)
                next_values = next_values.squeeze()
            
            # Advantage estimation
            advantages = rewards + self.gamma * next_values * (1 - dones) - values.squeeze()
            
            # Policy loss (reinforce with advantage)
            policy_loss = -(log_probs * advantages.detach()).mean()
            
            # Value loss
            value_loss = F.mse_loss(values.squeeze(), rewards + self.gamma * next_values * (1 - dones))
            
            # Total loss
            total_loss = policy_loss + 0.5 * value_loss
            
            # Optimize
            self.optimizer.zero_grad()
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            self.optimizer.step()
            
            # Update training steps
            self.training_steps += 1
            
            # Decay epsilon
            self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)
            
            return total_loss.item()
        
        except RuntimeError as e:
            if "out of memory" in str(e).lower():
                print("❌ GPU OOM in Transformer! Clearing cache...")
                if self.device.type == "cuda":
                    torch.cuda.empty_cache()
                
                # Reduce batch size
                if self.batch_size > 8:
                    self.batch_size = max(8, self.batch_size // 2)
                    print(f"   Reduced batch size to {self.batch_size}")
                
                return None
            else:
                raise
        
        except Exception as e:
            print(f"❌ Training error: {type(e).__name__}: {e}")
            return None
    
    def save_model(self, path: str):
        """Save model weights."""
        torch.save({
            'model': self.model.state_dict(),
            'optimizer': self.optimizer.state_dict(),
            'epsilon': self.epsilon,
            'training_steps': self.training_steps,
        }, path)
        print(f"💾 Transformer model saved to {path}")
    
    def load_model(self, path: str):
        """Load model weights."""
        checkpoint = torch.load(path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model'])
        self.optimizer.load_state_dict(checkpoint['optimizer'])
        self.epsilon = checkpoint['epsilon']
        self.training_steps = checkpoint['training_steps']
        print(f"✅ Transformer model loaded from {path}")


if __name__ == "__main__":
    # テスト
    print("=== Transformer AI テスト ===")
    
    if TORCH_AVAILABLE:
        print(f"PyTorch version: {torch.__version__}")
        print(f"CUDA available: {torch.cuda.is_available()}")
        
        # Create AI
        ai = TransformerAI(player_id=0, name="TransformerTest", device="auto")
        
        print(f"\nModel architecture:")
        print(f"  d_model: {ai.model.d_model}")
        print(f"  Total parameters: {sum(p.numel() for p in ai.model.parameters()):,}")
        
        # Test forward pass
        dummy_state = torch.randn(1, ai.state_dim).to(ai.device)
        policy, value = ai.model(dummy_state)
        
        print(f"\nForward pass test:")
        print(f"  Policy shape: {policy.shape}")
        print(f"  Value shape: {value.shape}")
    else:
        print("PyTorch not available")

