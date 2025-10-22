"""
Hand evaluator with mahjong library integration.
Calculates shanten, waits, and hand value.
"""

import sys
import os
from typing import Dict, List, Optional, Tuple, TYPE_CHECKING

# Add current package root to the import path when executed directly
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from core.game_state import GameState, Player
from core.mahjong_adapter import estimate_hand_value, tiles_to_34_array
from core.tile import Tile, TileType

if TYPE_CHECKING:
    from mahjong.hand_calculating.hand_response import HandResponse


class HandEvaluator:
    """
    Evaluates Mahjong hands using both rule-based logic and mahjong library.
    """
    
    def __init__(self):
        """Initialize hand evaluator."""
        self.use_mahjong_lib = True
        self.shanten_calculator = None
        self.hand_calculator = None
        
        # Cache for performance optimization
        self._waiting_tiles_cache = {}  # {hand_hash: List[Tile]}
        self._shanten_cache = {}  # {hand_hash: int}
        self._cache_size_limit = 1000  # Max cache entries
        
        try:
            # Try to import mahjong library
            from mahjong.shanten import Shanten
            from mahjong.hand_calculating.hand import HandCalculator
            self.shanten_calculator = Shanten()
            self.hand_calculator = HandCalculator()
            print("mahjong library loaded successfully")
        except ImportError:
            self.use_mahjong_lib = False
            self.shanten_calculator = None
            self.hand_calculator = None
            print("Warning: mahjong library not installed. Using fallback evaluation.")
    
    def _get_hand_hash(self, hand: List[Tile]) -> str:
        """
        Get a hash string for a hand (for caching).
        
        Args:
            hand: Hand tiles
        
        Returns:
            Hash string
        """
        sorted_hand = sorted(hand, key=lambda t: (t.tile_type.value, t.number))
        return ''.join(t.to_string() for t in sorted_hand)
    
    def _clean_cache_if_needed(self):
        """Clean cache if it exceeds size limit."""
        if len(self._waiting_tiles_cache) > self._cache_size_limit:
            # Remove oldest half of entries
            keys_to_remove = list(self._waiting_tiles_cache.keys())[:self._cache_size_limit // 2]
            for key in keys_to_remove:
                del self._waiting_tiles_cache[key]
        
        if len(self._shanten_cache) > self._cache_size_limit:
            keys_to_remove = list(self._shanten_cache.keys())[:self._cache_size_limit // 2]
            for key in keys_to_remove:
                del self._shanten_cache[key]
    
    def calculate_shanten(self, hand: List[Tile], melds: Optional[List[List[Tile]]] = None) -> int:
        """
        Calculate shanten (向聴数) - distance from tenpai.
        
        Shanten values:
        - -1: Winning hand (和了形)
        - 0: Tenpai (聴牌)
        - 1: 1-shanten (一向聴)
        - etc.
        
        Args:
            hand: Current hand tiles
            melds: Open melds (pon/chii/kan)
        
        Returns:
            Shanten number
        """
        # Check cache first
        hand_hash = self._get_hand_hash(hand)
        if hand_hash in self._shanten_cache:
            return self._shanten_cache[hand_hash]
        
        # Calculate shanten
        if self.use_mahjong_lib and self.shanten_calculator:
            try:
                tiles_34 = tiles_to_34_array(hand)
                shanten = self.shanten_calculator.calculate_shanten(tiles_34)
            except Exception as exc:
                print(f"mahjong lib error: {exc}, using fallback")
                shanten = self._calculate_shanten_fallback(hand)
        else:
            shanten = self._calculate_shanten_fallback(hand)
        
        # Cache result
        self._shanten_cache[hand_hash] = shanten
        self._clean_cache_if_needed()
        
        return shanten
    
    def _calculate_shanten_fallback(self, hand: List[Tile]) -> int:
        """
        Fallback shanten calculation (simplified).
        
        This is a simplified version that may not be 100% accurate.
        For production use, the mahjong library should be installed.
        
        Args:
            hand: Hand tiles
        
        Returns:
            Estimated shanten
        """
        if len(hand) % 3 != 1:
            return 8  # Invalid hand size
        
        # Count pairs, triplets, and potential sequences
        tiles_34 = tiles_to_34_array(hand)
        
        pairs = 0
        groups = 0
        
        # Simple counting heuristic
        for count in tiles_34:
            if count >= 3:
                groups += 1
            elif count == 2:
                pairs += 1
        
        # Very rough estimate
        total_groups = groups + pairs
        target_groups = 5  # 4 groups + 1 pair
        
        shanten = target_groups - total_groups
        return max(0, shanten)
    
    def get_waiting_tiles(self, hand: List[Tile]) -> List[Tile]:
        """
        Get tiles that would complete the hand (待ち牌).
        Only valid when shanten = 0 (tenpai).
        
        Args:
            hand: Current hand
        
        Returns:
            List of waiting tiles
        """
        if len(hand) % 3 != 1:
            return []
        
        # Check cache first
        hand_hash = self._get_hand_hash(hand)
        if hand_hash in self._waiting_tiles_cache:
            return self._waiting_tiles_cache[hand_hash]
        
        shanten = self.calculate_shanten(hand)
        if shanten != 0:
            return []
        
        waiting: Dict[Tuple[str, int], Tile] = {}
        
        # Try adding each possible tile
        for tile_type in [TileType.MANZU, TileType.PINZU, TileType.SOUZU, TileType.JIHAI]:
            if tile_type == TileType.MANZU:
                # Sanma: Manzu 2-8 only
                numbers = range(2, 9)
            elif tile_type == TileType.JIHAI:
                numbers = range(1, 8)
            else:
                numbers = range(1, 10)
            
            for num in numbers:
                candidate = Tile(tile_type, num)
                candidate_key = (tile_type.value, num)
                if candidate_key in waiting:
                    continue

                test_hand = hand + [candidate]
                if self.calculate_shanten(test_hand) == -1:
                    waiting[candidate_key] = candidate
        
        result = sorted(waiting.values())
        
        # Cache result
        self._waiting_tiles_cache[hand_hash] = result
        self._clean_cache_if_needed()
        
        return result
    
    def analyze_winning_hand(
        self,
        hand: List[Tile],
        winning_tile: Tile,
        game_state: GameState,
        player: Player,
        *,
        is_tsumo: bool = False,
        is_riichi: bool = False,
        is_ippatsu: bool = False,
    ) -> Optional[Dict[str, object]]:
        """
        Evaluate a completed hand using the mahjong library.
        
        Returns:
            Dictionary with `response`, `tiles_136`, `dora_ids`, and `ura_ids`
            when the mahjong library is available; otherwise None.
        """
        if not self.use_mahjong_lib or self.hand_calculator is None:
            print("⚠️ mahjong library not available, skipping hand analysis")
            return None
        
        try:
            response, tiles_136, dora_ids, ura_ids = estimate_hand_value(
                hand=hand,
                winning_tile=winning_tile,
                melds=player.melds,
                kita_tiles=player.kita_tiles,
                dora_indicators=game_state.dora_indicators,
                ura_dora_indicators=game_state.ura_dora_indicators if is_riichi else [],
                player_id=player.player_id,
                dealer_id=game_state.dealer,
                round_wind=game_state.round_wind,
                honba=game_state.honba,
                riichi_deposits=game_state.riichi_deposits,
                is_tsumo=is_tsumo,
                is_riichi=is_riichi,
                is_ippatsu=is_ippatsu,
                calculator=self.hand_calculator,
            )
        except ImportError as exc:
            print(f"❌ ImportError in mahjong library: {exc}")
            print("   Please install: pip install mahjong")
            return None
        except ValueError as exc:
            print(f"❌ ValueError during hand analysis: {exc}")
            print(f"   Hand: {[t.to_string() for t in hand]}")
            print(f"   Winning tile: {winning_tile.to_string()}")
            return None
        except Exception as exc:
            print(f"❌ Unexpected error during hand analysis: {type(exc).__name__}: {exc}")
            print(f"   Hand size: {len(hand)}, Player: {player.name}")
            return None
        
        return {
            "response": response,
            "tiles_136": tiles_136,
            "dora_ids": dora_ids,
            "ura_ids": ura_ids,
        }
    
    def evaluate_hand_value(
        self,
        hand: List[Tile],
        game_state: GameState,
        player: Player
    ) -> float:
        """
        Evaluate hand value for AI decision making.
        
        Factors:
        - Shanten (lower is better)
        - Dora count
        - Potential yaku
        - Hand speed
        
        Args:
            hand: Current hand
            game_state: Game state
            player: Player
        
        Returns:
            Hand value score (higher is better)
        """
        score = 0.0
        
        # Shanten penalty (closer to tenpai is better)
        shanten = self.calculate_shanten(hand)
        score += (8 - shanten) * 100  # Max bonus for winning hand
        
        # Dora count bonus
        dora_tiles = game_state.get_dora_tiles()
        dora_count = sum(
            1 for tile in hand
            for dora in dora_tiles
            if tile == dora
        )
        score += dora_count * 50
        
        # Red dora bonus
        red_count = sum(1 for t in hand if t.is_red)
        score += red_count * 50
        
        # Tanyao potential (all simples)
        if all(not t.is_yaochuhai() for t in hand):
            score += 30
        
        # Flush potential
        suits = set(t.tile_type for t in hand if not t.is_honor())
        if len(suits) == 1:
            # Moving towards honitsu/chinitsu
            honor_count = sum(1 for t in hand if t.is_honor())
            if honor_count == 0:
                score += 100  # Chinitsu potential
            else:
                score += 50  # Honitsu potential
        
        return score
    
    def evaluate_discard(
        self,
        hand: List[Tile],
        tile_to_discard: Tile,
        game_state: GameState,
        player: Player
    ) -> float:
        """
        Evaluate the value of discarding a specific tile.
        
        Args:
            hand: Current hand
            tile_to_discard: Tile to evaluate discarding
            game_state: Game state
            player: Player
        
        Returns:
            Discard value (higher means better to discard)
        """
        # Create hand after discarding
        remaining_hand = list(hand)
        try:
            remaining_hand.remove(tile_to_discard)
        except ValueError:
            remaining_hand = [t for t in hand if t is not tile_to_discard]
            if len(remaining_hand) == len(hand):
                return float("-inf")
        
        # Calculate shanten before and after
        current_shanten = self.calculate_shanten(hand)
        new_shanten = self.calculate_shanten(remaining_hand)
        
        score = 0.0
        
        # Prefer discards that don't increase shanten
        if new_shanten > current_shanten:
            score -= 1000  # Penalty for worsening hand
        elif new_shanten < current_shanten:
            score += 500  # Bonus for improving hand
        
        # Prefer discarding terminals and honors if not collecting them
        if tile_to_discard.is_yaochuhai():
            score += 10
        
        # Avoid discarding dora
        dora_tiles = game_state.get_dora_tiles()
        if any(tile_to_discard == dora for dora in dora_tiles):
            score -= 200
        
        # Avoid discarding red dora
        if tile_to_discard.is_red:
            score -= 150
        
        # Consider safety (avoid feeding opponents)
        # TODO: Implement discard safety analysis
        
        return score
    
    def get_best_discards(
        self,
        hand: List[Tile],
        game_state: GameState,
        player: Player,
        top_n: int = 3
    ) -> List[Tuple[Tile, float]]:
        """
        Get the best tiles to discard, ranked by value.
        
        Args:
            hand: Current hand
            game_state: Game state
            player: Player
            top_n: Number of top candidates to return
        
        Returns:
            List of (tile, score) tuples
        """
        # Evaluate all possible discards
        candidates = []
        evaluated = set()
        
        for tile in hand:
            # Skip if we've already evaluated this tile type
            tile_key = (tile.tile_type, tile.number)
            if tile_key in evaluated:
                continue
            evaluated.add(tile_key)
            
            score = self.evaluate_discard(hand, tile, game_state, player)
            candidates.append((tile, score))
        
        # Sort by score (descending)
        candidates.sort(key=lambda x: x[1], reverse=True)
        
        return candidates[:top_n]


if __name__ == "__main__":
    # テスト
    print("=== 手牌評価テスト ===")
    
    evaluator = HandEvaluator()
    
    # テスト手牌
    from core.tile import Tile
    hand = [
        Tile.from_string(s) for s in 
        ["2m", "3m", "4m", "5m", "6m", "7m", "2p", "3p", "4p", "5s", "6s", "7s", "8s"]
    ]
    
    print(f"手牌: {[t.to_string() for t in hand]}")
    
    shanten = evaluator.calculate_shanten(hand)
    print(f"向聴数: {shanten}")
    
    if shanten == 0:
        waiting = evaluator.get_waiting_tiles(hand)
        print(f"待ち: {[t.to_string() for t in waiting]}")
    
    # 打牌候補
    from core.game_state import GameState
    game = GameState.new_game(["テスト", "AI1", "AI2"])
    player = game.players[0]
    player.hand = hand
    
    best_discards = evaluator.get_best_discards(hand, game, player)
    print(f"\n推奨打牌:")
    for tile, score in best_discards:
        print(f"  {tile.to_string()}: {score:.1f}点")

