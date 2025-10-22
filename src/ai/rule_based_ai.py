"""
Rule-based AI for 3-player Mahjong.
Uses hand evaluation and simple heuristics.
"""

import sys
import os
import random
from typing import List, Optional

# Add parent directory to path for imports
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from core.tile import Tile
from core.game_state import GameState, Player
from core.rules import SanmaRules
from core.meld import get_possible_chii_patterns, create_chii_meld, create_pon_meld
from .base_ai import BaseAI
from .evaluator import HandEvaluator


class RuleBasedAI(BaseAI):
    """
    Rule-based AI that uses hand evaluation and simple logic.
    
    Strategy:
    1. Always try to reduce shanten
    2. Declare riichi when in tenpai with good waits
    3. Avoid risky discards
    4. Generally don't call (prefer closed hand)
    """
    
    def __init__(self, player_id: int, name: str = "RuleAI", aggressiveness: float = 0.5):
        """
        Initialize rule-based AI.
        
        Args:
            player_id: Player ID
            name: AI name
            aggressiveness: How aggressive (0.0 = defensive, 1.0 = aggressive)
        """
        super().__init__(player_id, name)
        self.evaluator = HandEvaluator()
        self.aggressiveness = aggressiveness
    
    def choose_discard(self, player: Player, game_state: GameState) -> Tile:
        """
        Choose which tile to discard.
        
        Strategy:
        1. Get best discard candidates from evaluator
        2. Consider safety vs efficiency
        3. Choose tile that maintains best hand structure
        
        Args:
            player: Current player
            game_state: Game state
        
        Returns:
            Tile to discard
        """
        if len(player.hand) == 0:
            raise ValueError("Hand is empty")
        
        # If in riichi, must discard the drawn tile (tsumogiri)
        if player.is_riichi:
            return player.hand[-1]  # Last tile is the drawn tile
        
        # Get best discard candidates
        candidates = self.evaluator.get_best_discards(
            player.hand,
            game_state,
            player,
            top_n=5
        )
        
        if not candidates:
            # Fallback: random discard
            return random.choice(player.hand)
        
        # Choose based on aggressiveness
        if self.aggressiveness > 0.7:
            # Aggressive: always take best move
            return candidates[0][0]
        elif self.aggressiveness < 0.3:
            # Defensive: consider safety more
            # TODO: Implement proper safety analysis
            # For now, prefer terminals/honors
            for tile, score in candidates:
                if tile.is_yaochuhai():
                    return tile
        
        # Balanced: take best move with some randomness
        if len(candidates) > 1 and random.random() < 0.2:
            return candidates[1][0]
        return candidates[0][0]
    
    def should_riichi(self, player: Player, game_state: GameState, discard_tile: Tile) -> bool:
        """
        Decide whether to declare riichi.
        
        Strategy:
        - Check if hand is tenpai
        - Consider hand value
        - Consider game situation
        - More aggressive = more riichi
        
        Args:
            player: Current player
            game_state: Game state
            discard_tile: Tile being discarded
        
        Returns:
            True if should riichi
        """
        # Basic checks
        if not SanmaRules.can_declare_riichi(player, discard_tile):
            return False
        
        # Check if tenpai
        remaining_hand = [t for t in player.hand if t != discard_tile]
        shanten = self.evaluator.calculate_shanten(remaining_hand)
        
        if shanten != 0:
            return False  # Not tenpai
        
        # Get waiting tiles
        waiting_tiles = self.evaluator.get_waiting_tiles(remaining_hand)
        
        if len(waiting_tiles) == 0:
            return False  # No waits (shouldn't happen if tenpai)
        
        # Consider number of waits (more waits = better)
        wait_quality = len(waiting_tiles) / 10.0  # Normalize
        
        # Consider dora
        dora_count = sum(
            1 for tile in remaining_hand
            for dora in game_state.get_dora_tiles()
            if tile == dora
        )
        has_dora = dora_count > 0 or any(t.is_red for t in remaining_hand)
        
        # Consider wall tiles remaining
        wall_ratio = len(game_state.wall) / 70.0  # Normalized (70 is approximate starting wall)
        
        # Decision factors
        riichi_score = 0.0
        riichi_score += wait_quality * 0.3
        riichi_score += (1.0 if has_dora else 0.0) * 0.3
        riichi_score += self.aggressiveness * 0.2
        riichi_score += wall_ratio * 0.2  # More likely to riichi early
        
        # More aggressive players riichi more often
        threshold = 0.5 - (self.aggressiveness * 0.2)
        
        return riichi_score > threshold
    
    def should_pon(self, player: Player, game_state: GameState, discard: Tile) -> bool:
        """
        Decide whether to call pon.
        
        Strategy:
        - Simulate pon and check if shanten improves
        - Prefer pon for valuable tiles (dragons, dora)
        - Consider aggressiveness parameter
        - Avoid pon if 1-shanten and can riichi
        
        Args:
            player: Current player
            game_state: Game state
            discard: Discarded tile
        
        Returns:
            True if should pon
        """
        if not SanmaRules.can_pon(player, discard):
            return False
        
        # Current shanten
        current_shanten = self.evaluator.calculate_shanten(player.hand)
        
        # Don't pon if close to riichi (prefer closed hand)
        if current_shanten <= 1 and self.aggressiveness < 0.7:
            return False
        
        # Simulate pon: remove 2 matching tiles
        test_hand = [t for t in player.hand]
        removed = 0
        for i in range(len(test_hand) - 1, -1, -1):
            if test_hand[i] == discard and removed < 2:
                test_hand.pop(i)
                removed += 1
        
        if removed < 2:
            return False
        
        # Calculate new shanten after pon
        new_shanten = self.evaluator.calculate_shanten(test_hand)
        
        # Pon if shanten improves significantly
        if new_shanten < current_shanten - 1:
            return True
        
        # Consider tile value
        is_valuable = False
        
        # Dragons are valuable (役牌)
        if discard.is_dragon():
            is_valuable = True
        
        # Dora is valuable
        dora_tiles = game_state.get_dora_tiles()
        if any(discard == dora for dora in dora_tiles):
            is_valuable = True
        
        # Pon if valuable and aggressive enough
        if is_valuable:
            if self.aggressiveness > 0.4:
                return True
            elif self.aggressiveness > 0.3 and new_shanten <= current_shanten:
                return True
        
        # Very aggressive players pon more
        if self.aggressiveness > 0.8 and new_shanten <= current_shanten:
            return random.random() < 0.3
        
        return False
    
    def should_chii(self, player: Player, game_state: GameState, discard: Tile) -> Optional[List[Tile]]:
        """
        Decide whether to call chii.
        
        Strategy:
        - Generally avoid chii (prefer closed hand)
        - Only chii if shanten improves significantly
        - More aggressive players chii more
        
        Args:
            player: Current player
            game_state: Game state
            discard: Discarded tile
        
        Returns:
            List of tiles for sequence (if should chii), or None
        """
        # チーは基本的に控えめ
        if self.aggressiveness < 0.6:
            return None
        
        # 可能なチーパターンを取得
        patterns = get_possible_chii_patterns(discard, player.hand)
        
        if not patterns:
            return None
        
        # 現在の向聴数
        current_shanten = self.evaluator.calculate_shanten(player.hand)
        
        # 各パターンをシミュレーション
        best_improvement = 0
        best_tiles = None
        
        for pattern in patterns:
            # テスト用の手牌を作成
            meld = create_chii_meld(discard, player.hand, pattern, from_player=0)
            if meld is None:
                continue
            
            # チー後の手牌をシミュレート
            test_hand = [t for t in player.hand]
            for tile in meld.tiles:
                if tile != discard:
                    try:
                        test_hand.remove(tile)
                    except ValueError:
                        pass
            
            # 新しい向聴数
            new_shanten = self.evaluator.calculate_shanten(test_hand)
            improvement = current_shanten - new_shanten
            
            if improvement > best_improvement:
                best_improvement = improvement
                best_tiles = meld.tiles
        
        # 向聴数が2以上改善する場合のみチー
        threshold = 2 if self.aggressiveness < 0.8 else 1
        
        if best_improvement >= threshold:
            return best_tiles
        
        return None
    
    def should_kan(self, player: Player, game_state: GameState, tile: Optional[Tile] = None) -> bool:
        """
        Decide whether to call kan.
        
        Strategy:
        - Kan for more dora reveals (especially if hand has dora potential)
        - Be cautious when tenpai (kan can change wait)
        - Consider if tile being kan'd is valuable
        
        Args:
            player: Current player
            game_state: Game state
            tile: Tile for daiminkan (None for ankan)
        
        Returns:
            True if should kan
        """
        if not SanmaRules.can_kan(player, tile):
            return False
        
        # Don't kan if tenpai (can change wait)
        shanten = self.evaluator.calculate_shanten(player.hand)
        if shanten == 0:
            return False
        
        # Don't kan if winning hand
        if shanten == -1:
            return False
        
        # 暗槓の場合
        if tile is None:
            # More aggressive players kan more
            if self.aggressiveness > 0.7:
                return random.random() < 0.4
            return False
        
        # 大明槓の場合
        # ドラを槓する場合は積極的
        dora_tiles = game_state.get_dora_tiles()
        if any(tile == dora for dora in dora_tiles):
            if self.aggressiveness > 0.5:
                return True
        
        # 役牌（三元牌）を槓する場合
        if tile.is_dragon():
            if self.aggressiveness > 0.6:
                return True
        
        # 攻撃的なプレイヤーはカンしやすい
        if self.aggressiveness > 0.75:
            return random.random() < 0.3
        
        return False


if __name__ == "__main__":
    # テスト
    print("=== ルールベースAIテスト ===")
    
    from core.game_state import GameState
    from core.tile import Tile
    
    # ゲーム作成
    game = GameState.new_game(["Player", "RuleAI1", "RuleAI2"])
    
    # AI作成
    ai = RuleBasedAI(player_id=1, name="TestAI", aggressiveness=0.5)
    
    player = game.players[1]
    
    print(f"AI: {ai.name}")
    print(f"手牌: {[t.to_string() for t in player.hand]}")
    
    # 打牌選択
    discard = ai.choose_discard(player, game)
    print(f"打牌: {discard.to_string()}")
    
    # リーチ判断
    should_riichi = ai.should_riichi(player, game, discard)
    print(f"リーチ: {should_riichi}")

