"""
Base AI class for Mahjong agents.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from enum import Enum
from typing import List, Optional
import sys
import os

# Add parent directory to path for imports
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from core.tile import Tile
from core.game_state import GameState, Player


class ActionType(Enum):
    """Types of actions an AI can take."""
    DISCARD = "discard"
    RIICHI = "riichi"
    PON = "pon"
    CHII = "chii"
    KAN = "kan"
    RON = "ron"
    TSUMO = "tsumo"
    KITA = "kita"  # Extract Kita in Sanma
    PASS = "pass"


@dataclass
class AIAction:
    """Represents an AI action."""
    action_type: ActionType
    tile: Optional[Tile] = None
    tiles: Optional[List[Tile]] = None  # For sequences in chii
    confidence: float = 1.0  # Confidence score (0-1)
    
    def __repr__(self):
        if self.tile:
            return f"{self.action_type.value}({self.tile.to_string()})"
        return self.action_type.value


class BaseAI(ABC):
    """
    Base class for all Mahjong AI agents.
    """
    
    def __init__(self, player_id: int, name: str = "AI"):
        """
        Initialize AI agent.
        
        Args:
            player_id: ID of the player this AI controls
            name: Name of the AI
        """
        self.player_id = player_id
        self.name = name
        self.games_played = 0
        self.wins = 0
        self.total_points = 0
    
    @abstractmethod
    def choose_discard(self, player: Player, game_state: GameState) -> Tile:
        """
        Choose which tile to discard.
        
        Args:
            player: Current player
            game_state: Current game state
        
        Returns:
            Tile to discard
        """
        pass
    
    @abstractmethod
    def should_riichi(self, player: Player, game_state: GameState, discard_tile: Tile) -> bool:
        """
        Decide whether to declare Riichi.
        
        Args:
            player: Current player
            game_state: Current game state
            discard_tile: Tile to be discarded
        
        Returns:
            True if should declare Riichi
        """
        pass
    
    @abstractmethod
    def should_pon(self, player: Player, game_state: GameState, discard: Tile) -> bool:
        """
        Decide whether to call Pon.
        
        Args:
            player: Current player
            game_state: Current game state
            discard: Discarded tile
        
        Returns:
            True if should call Pon
        """
        pass
    
    @abstractmethod
    def should_chii(self, player: Player, game_state: GameState, discard: Tile) -> Optional[List[Tile]]:
        """
        Decide whether to call Chii.
        
        Args:
            player: Current player
            game_state: Current game state
            discard: Discarded tile
        
        Returns:
            List of tiles to use for Chii, or None if not calling
        """
        pass
    
    @abstractmethod
    def should_kan(self, player: Player, game_state: GameState, tile: Optional[Tile] = None) -> bool:
        """
        Decide whether to call Kan.
        
        Args:
            player: Current player
            game_state: Current game state
            tile: Discarded tile (for daiminkan), None for ankan
        
        Returns:
            True if should call Kan
        """
        pass
    
    def should_kita(self, player: Player, game_state: GameState) -> bool:
        """
        Decide whether to extract Kita (北).
        
        Args:
            player: Current player
            game_state: Current game state
        
        Returns:
            True if should extract Kita
        """
        # Default: always extract Kita if available
        return any(t.is_kita() for t in player.hand)
    
    def update_stats(self, won: bool, points_delta: int):
        """
        Update AI statistics after a game.
        
        Args:
            won: Whether the AI won
            points_delta: Change in points
        """
        self.games_played += 1
        if won:
            self.wins += 1
        self.total_points += points_delta
    
    def get_win_rate(self) -> float:
        """Get win rate."""
        if self.games_played == 0:
            return 0.0
        return self.wins / self.games_played
    
    def get_average_points(self) -> float:
        """Get average points per game."""
        if self.games_played == 0:
            return 0.0
        return self.total_points / self.games_played
    
    def __repr__(self):
        return f"{self.name} (P{self.player_id})"


if __name__ == "__main__":
    # テスト
    print("=== ベースAIテスト ===")
    
    # BaseAIは抽象クラスなのでインスタンス化できない
    print("BaseAIは抽象クラス - サブクラスで実装必要")
    print(f"アクション種類: {[a.value for a in ActionType]}")

