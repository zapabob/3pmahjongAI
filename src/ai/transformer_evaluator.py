"""
Transformer-based hand evaluator for Mahjong AI.

Uses pre-trained Transformer model as evaluation function.
"""

import sys
import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import List, Dict, Optional, Tuple

# Add parent directory to path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from core.tile import Tile, TileType
from core.game_state import GameState, Player


class TransformerEvaluator:
    """
    Transformer-based evaluator for Mahjong hands.
    
    Uses a pre-trained Transformer model to evaluate:
    - Hand strength
    - Tile values
    - Discard recommendations
    """
    
    def __init__(
        self,
        model_path: Optional[str] = None,
        device: str = "auto"
    ):
        """
        Initialize Transformer evaluator.
        
        Args:
            model_path: Path to pre-trained model (None = use latest)
            device: Device to use ("cuda", "cpu", or "auto")
        """
        # Device selection
        if device == "auto":
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)
        
        print(f"Transformer Evaluator using device: {self.device}")
        
        # Load model
        self.model = self._load_model(model_path)
        self.model.eval()  # Set to evaluation mode
        
        # Cache for state encoding
        self._state_cache = {}
        self._cache_hits = 0
        self._cache_misses = 0
    
    def _load_model(self, model_path: Optional[str] = None):
        """Load pre-trained Transformer model."""
        try:
            from .transformer_ai import MahjongTransformer
        except ImportError:
            from transformer_ai import MahjongTransformer
        
        # Model parameters (same as TransformerAI)
        state_dim = 214  # Same as DQN/TransformerAI
        action_dim = 34
        d_model = 256
        num_heads = 8
        num_layers = 4
        d_ff = 1024
        dropout = 0.1
        
        model = MahjongTransformer(
            state_dim=state_dim,
            action_dim=action_dim,
            d_model=d_model,
            num_heads=num_heads,
            num_layers=num_layers,
            d_ff=d_ff,
            dropout=dropout
        ).to(self.device)
        
        # Load weights if provided
        if model_path and os.path.exists(model_path):
            print(f"Loading Transformer model from: {model_path}")
            checkpoint = torch.load(model_path, map_location=self.device, weights_only=False)
            model.load_state_dict(checkpoint['model'])
            print(f"✅ Model loaded (training steps: {checkpoint.get('training_steps', 'unknown')})")
        else:
            # Try to load latest model
            latest_model = self._find_latest_model()
            if latest_model:
                print(f"Loading latest Transformer model: {latest_model}")
                checkpoint = torch.load(latest_model, map_location=self.device, weights_only=False)
                model.load_state_dict(checkpoint['model'])
                print(f"✅ Latest model loaded (training steps: {checkpoint.get('training_steps', 'unknown')})")
            else:
                print("⚠️ No pre-trained model found, using untrained model")
        
        return model
    
    def _find_latest_model(self) -> Optional[str]:
        """Find latest checkpoint file."""
        checkpoint_dir = "checkpoints/transformer"
        
        if not os.path.exists(checkpoint_dir):
            return None
        
        # Find all checkpoint files
        checkpoints = [
            f for f in os.listdir(checkpoint_dir)
            if f.startswith("transformer_ai_ep") and f.endswith(".pth")
        ]
        
        if not checkpoints:
            return None
        
        # Sort by episode number
        checkpoints.sort(key=lambda x: int(x.split("_ep")[1].split(".")[0]))
        
        return os.path.join(checkpoint_dir, checkpoints[-1])
    
    def _encode_state(self, player: Player, game_state: GameState) -> torch.Tensor:
        """
        Encode game state for Transformer (same as TransformerAI).
        
        Args:
            player: Current player
            game_state: Game state
        
        Returns:
            Encoded state tensor (214 dimensions)
        """
        # Create cache key
        hand_key = tuple(sorted([t.to_34_format() for t in player.hand]))
        discard_key = tuple([t.to_34_format() for t in player.discards[-5:]])
        cache_key = (hand_key, discard_key, game_state.turn_count)
        
        # Check cache
        if cache_key in self._state_cache:
            self._cache_hits += 1
            return self._state_cache[cache_key]
        
        self._cache_misses += 1
        
        # Build state array (214 dimensions, same as TransformerAI)
        state = np.zeros(214, dtype=np.float32)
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
        
        # Game state features (10)
        state[offset + 0] = game_state.turn_count / 100.0
        state[offset + 1] = len(game_state.wall) / 70.0
        state[offset + 2] = 1.0 if player.is_riichi else 0.0
        state[offset + 3] = 1.0 if player.is_dealer else 0.0
        state[offset + 4] = game_state.round_wind / 2.0
        state[offset + 5] = game_state.round_number / 4.0
        state[offset + 6] = game_state.honba / 10.0
        state[offset + 7] = len(player.melds) / 4.0
        state[offset + 8] = player.points / 50000.0
        state[offset + 9] = len(player.discards) / 30.0
        
        # Convert to tensor
        state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
        
        # Cache
        if len(self._state_cache) < 1000:
            self._state_cache[cache_key] = state_tensor
        
        return state_tensor
    
    def evaluate_hand(self, player: Player, game_state: GameState) -> float:
        """
        Evaluate overall hand strength.
        
        Args:
            player: Player to evaluate
            game_state: Game state
        
        Returns:
            Hand strength score (0.0 to 1.0)
        """
        with torch.no_grad():
            state = self._encode_state(player, game_state)
            policy_logits, value = self.model(state)
            
            # Use value estimation as hand strength
            # Normalize to 0-1 range
            strength = torch.sigmoid(value).item()
            
            return strength
    
    def evaluate_tile_values(
        self,
        player: Player,
        game_state: GameState
    ) -> Dict[Tile, float]:
        """
        Evaluate value of each tile in hand.
        
        Args:
            player: Player to evaluate
            game_state: Game state
        
        Returns:
            Dictionary mapping tiles to value scores
        """
        with torch.no_grad():
            state = self._encode_state(player, game_state)
            policy_logits, _ = self.model(state)
            
            # Convert to probabilities
            action_probs = torch.softmax(policy_logits, dim=-1).squeeze(0)
            
            # Map action probabilities to tile values
            tile_values = {}
            for tile in player.hand:
                tile_int = tile.to_34_format()
                # Invert probability (low prob = good to keep, high prob = good to discard)
                value = 1.0 - action_probs[tile_int].item()
                tile_values[tile] = value
            
            return tile_values
    
    def recommend_discard(
        self,
        player: Player,
        game_state: GameState
    ) -> Tuple[Tile, float]:
        """
        Recommend best tile to discard.
        
        Args:
            player: Player
            game_state: Game state
        
        Returns:
            (recommended_tile, confidence)
        """
        with torch.no_grad():
            state = self._encode_state(player, game_state)
            policy_logits, _ = self.model(state)
            
            # Convert to probabilities
            action_probs = torch.softmax(policy_logits, dim=-1).squeeze(0)
            
            # Find best discard from hand
            best_tile = None
            best_prob = 0.0
            
            for tile in player.hand:
                tile_int = tile.to_34_format()
                prob = action_probs[tile_int].item()
                
                if prob > best_prob:
                    best_prob = prob
                    best_tile = tile
            
            return best_tile, best_prob
    
    def compare_discards(
        self,
        player: Player,
        game_state: GameState,
        tiles: List[Tile]
    ) -> List[Tuple[Tile, float]]:
        """
        Compare multiple discard options.
        
        Args:
            player: Player
            game_state: Game state
            tiles: List of tiles to compare
        
        Returns:
            List of (tile, score) sorted by score (descending)
        """
        with torch.no_grad():
            state = self._encode_state(player, game_state)
            policy_logits, _ = self.model(state)
            
            # Convert to probabilities
            action_probs = torch.softmax(policy_logits, dim=-1).squeeze(0)
            
            # Get scores for each tile
            tile_scores = []
            for tile in tiles:
                tile_int = tile.to_34_format()
                score = action_probs[tile_int].item()
                tile_scores.append((tile, score))
            
            # Sort by score (descending)
            tile_scores.sort(key=lambda x: x[1], reverse=True)
            
            return tile_scores
    
    def get_cache_stats(self) -> Dict[str, int]:
        """Get cache statistics."""
        total = self._cache_hits + self._cache_misses
        hit_rate = self._cache_hits / total if total > 0 else 0.0
        
        return {
            'cache_size': len(self._state_cache),
            'cache_hits': self._cache_hits,
            'cache_misses': self._cache_misses,
            'hit_rate': hit_rate
        }


# Test is in separate file (tests/test_transformer_evaluator.py)

