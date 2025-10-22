"""
Hybrid AI combining rule-based evaluation and neural network.
Uses weighted combination of both approaches.
"""

import sys
import os
from typing import List, Optional

# Add parent directory to path for imports
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from core.tile import Tile
from core.game_state import GameState, Player
from .base_ai import BaseAI
from .evaluator import HandEvaluator
from .rule_based_ai import RuleBasedAI
from .ml_ai import MLAI, TORCH_AVAILABLE


class HybridAI(BaseAI):
    """
    Hybrid AI that combines rule-based and machine learning approaches.
    
    Strategy:
    - Uses neural network for action selection
    - Falls back to rule-based logic when NN is uncertain
    - Adapts weight (alpha) based on situation
    
    Score formula:
    final_score = alpha * rule_score + (1 - alpha) * nn_score
    
    Alpha adjustment:
    - Early game: Higher rule weight (more conservative)
    - Late game: Higher NN weight (more aggressive/learned)
    - Tenpai: Higher rule weight (safety)
    """
    
    def __init__(
        self,
        player_id: int,
        name: str = "HybridAI",
        base_alpha: float = 0.5,
        use_adaptive_alpha: bool = True,
        device: str = "auto"
    ):
        """
        Initialize hybrid AI.
        
        Args:
            player_id: Player ID
            name: AI name
            base_alpha: Base weight for rule-based (0-1)
            use_adaptive_alpha: Whether to adapt alpha based on situation
            device: Device for ML component
        """
        super().__init__(player_id, name)
        
        # Components
        self.evaluator = HandEvaluator()
        self.rule_ai = RuleBasedAI(player_id, name=f"{name}_Rule")
        
        # Try to initialize ML component
        self.ml_ai = None
        self.has_ml = False
        
        if TORCH_AVAILABLE:
            try:
                self.ml_ai = MLAI(player_id, name=f"{name}_ML", device=device)
                self.has_ml = True
                print(f"Hybrid AI initialized with ML component")
            except Exception as e:
                print(f"Failed to initialize ML component: {e}")
                print("Falling back to rule-based only")
        
        # Hyperparameters
        self.base_alpha = base_alpha
        self.use_adaptive_alpha = use_adaptive_alpha
    
    def _calculate_alpha(self, player: Player, game_state: GameState) -> float:
        """
        Calculate dynamic alpha based on game situation.
        
        Factors:
        - Game progress (early/late)
        - Hand state (tenpai/not tenpai)
        - Points situation
        - Uncertainty
        
        Args:
            player: Current player
            game_state: Game state
        
        Returns:
            Alpha value (0-1, higher = more rule-based)
        """
        if not self.use_adaptive_alpha:
            return self.base_alpha
        
        alpha = self.base_alpha
        
        # Game progress factor
        # Early game: more rule-based (safer)
        # Late game: more ML (learned patterns)
        wall_ratio = len(game_state.wall) / 70.0
        alpha += (wall_ratio - 0.5) * 0.2
        
        # Hand state factor
        # Tenpai: more rule-based (safety critical)
        shanten = self.evaluator.calculate_shanten(player.hand)
        if shanten == 0:
            alpha += 0.2  # More conservative at tenpai
        elif shanten >= 3:
            alpha -= 0.1  # More exploratory when far from winning
        
        # Points factor
        # Low points: more ML (need to catch up)
        # High points: more rule-based (protect lead)
        avg_points = sum(p.points for p in game_state.players) / 3
        if player.points < avg_points * 0.8:
            alpha -= 0.1  # Aggressive when behind
        elif player.points > avg_points * 1.2:
            alpha += 0.1  # Conservative when ahead
        
        # Clamp to [0, 1]
        alpha = max(0.0, min(1.0, alpha))
        
        return alpha
    
    def choose_discard(self, player: Player, game_state: GameState) -> Tile:
        """
        Choose which tile to discard using hybrid approach.
        
        Args:
            player: Current player
            game_state: Game state
        
        Returns:
            Tile to discard
        """
        # Calculate adaptive alpha
        alpha = self._calculate_alpha(player, game_state)
        
        # Get rule-based candidates
        rule_candidates = self.evaluator.get_best_discards(
            player.hand,
            game_state,
            player,
            top_n=5
        )
        
        # If no ML or alpha is very high, use rule-based
        if not self.has_ml or alpha >= 0.9:
            if rule_candidates:
                return rule_candidates[0][0]
            return self.rule_ai.choose_discard(player, game_state)
        
        # Get ML prediction
        ml_choice = self.ml_ai.choose_discard(player, game_state)
        
        # If alpha is very low, use ML
        if alpha <= 0.1:
            return ml_choice
        
        # Hybrid decision: check if ML choice is in top rule candidates
        rule_tiles = {tile for tile, _ in rule_candidates[:3]}
        
        if ml_choice in rule_tiles:
            # ML agrees with rule-based, use ML
            return ml_choice
        else:
            # Conflict: weighted decision
            # If alpha > 0.5, prefer rule-based
            if alpha > 0.5:
                return rule_candidates[0][0]
            else:
                return ml_choice
    
    def should_riichi(self, player: Player, game_state: GameState, discard_tile: Tile) -> bool:
        """
        Decide whether to declare riichi.
        Uses rule-based logic (more reliable).
        
        Args:
            player: Current player
            game_state: Game state
            discard_tile: Tile being discarded
        
        Returns:
            True if should riichi
        """
        # For critical decisions like riichi, prefer rule-based
        alpha = self._calculate_alpha(player, game_state)
        
        if alpha > 0.5 or not self.has_ml:
            return self.rule_ai.should_riichi(player, game_state, discard_tile)
        else:
            # Combine both opinions
            rule_decision = self.rule_ai.should_riichi(player, game_state, discard_tile)
            ml_decision = self.ml_ai.should_riichi(player, game_state, discard_tile)
            
            # Both agree: follow
            if rule_decision == ml_decision:
                return rule_decision
            
            # Conflict: weighted by alpha
            return rule_decision if alpha > 0.5 else ml_decision
    
    def should_pon(self, player: Player, game_state: GameState, discard: Tile) -> bool:
        """
        Decide whether to call pon.
        Uses rule-based logic primarily.
        """
        return self.rule_ai.should_pon(player, game_state, discard)
    
    def should_chii(self, player: Player, game_state: GameState, discard: Tile) -> Optional[List[Tile]]:
        """
        Decide whether to call chii.
        Uses rule-based logic.
        """
        return self.rule_ai.should_chii(player, game_state, discard)
    
    def should_kan(self, player: Player, game_state: GameState, tile: Optional[Tile] = None) -> bool:
        """
        Decide whether to call kan.
        Uses rule-based logic.
        """
        return self.rule_ai.should_kan(player, game_state, tile)
    
    def train_step(self):
        """Train the ML component if available."""
        if self.has_ml and self.ml_ai:
            return self.ml_ai.train_step()
        return None
    
    def save_model(self, path: str):
        """Save ML model if available."""
        if self.has_ml and self.ml_ai:
            self.ml_ai.save_model(path)
    
    def load_model(self, path: str):
        """Load ML model if available."""
        if self.has_ml and self.ml_ai:
            self.ml_ai.load_model(path)
    
    def set_training_mode(self, is_training: bool):
        """Set training mode for ML component."""
        if self.has_ml and self.ml_ai:
            self.ml_ai.is_training = is_training


if __name__ == "__main__":
    # テスト
    print("=== ハイブリッドAIテスト ===")
    
    from core.game_state import GameState
    
    # ゲーム作成
    game = GameState.new_game(["Player", "HybridAI1", "RuleAI1"])
    
    # AI作成
    ai = HybridAI(player_id=1, name="TestHybrid", base_alpha=0.5)
    
    player = game.players[1]
    
    print(f"AI: {ai.name}")
    print(f"Has ML: {ai.has_ml}")
    print(f"Base alpha: {ai.base_alpha}")
    print(f"手牌: {[t.to_string() for t in player.hand]}")
    
    # Alpha計算
    alpha = ai._calculate_alpha(player, game)
    print(f"Dynamic alpha: {alpha:.2f}")
    
    # 打牌選択
    discard = ai.choose_discard(player, game)
    print(f"打牌: {discard.to_string()}")

