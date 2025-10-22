"""
Game state management for 3-player Mahjong.
Manages wall, hands, discards, dora, and game flow.
"""

import random
from typing import List, Optional, Tuple, TYPE_CHECKING
from dataclasses import dataclass, field
from .tile import Tile, create_sanma_deck

if TYPE_CHECKING:
    from .meld import Meld


@dataclass
class Player:
    """Represents a player in the game."""
    player_id: int
    name: str
    hand: List[Tile] = field(default_factory=list)  # 手牌
    discards: List[Tile] = field(default_factory=list)  # 捨て牌
    melds: List[List[Tile]] = field(default_factory=list)  # 鳴き（ポン・チー・カン）
    kita_tiles: List[Tile] = field(default_factory=list)  # 抜き北
    points: int = 25000  # 持ち点
    is_riichi: bool = False
    riichi_turn: Optional[int] = None
    is_dealer: bool = False
    
    def sort_hand(self):
        """Sort hand tiles."""
        self.hand.sort()
    
    def add_tile(self, tile: Tile):
        """Add a tile to hand."""
        self.hand.append(tile)
        self.sort_hand()
    
    def remove_tile(self, tile: Tile) -> bool:
        """
        Remove a tile from hand.
        
        Returns:
            True if successful, False if tile not found
        """
        try:
            # Find and remove tile (considering red dora)
            for i, t in enumerate(self.hand):
                if t.tile_type == tile.tile_type and t.number == tile.number:
                    if tile.is_red == t.is_red or not tile.is_red:
                        self.hand.pop(i)
                        return True
            return False
        except ValueError:
            return False
    
    def discard_tile(self, tile: Tile):
        """Discard a tile."""
        if self.remove_tile(tile):
            self.discards.append(tile)
    
    def extract_kita(self, tile: Tile) -> bool:
        """
        Extract Kita (北) tile.
        
        Returns:
            True if successful
        """
        if tile.is_kita() and self.remove_tile(tile):
            self.kita_tiles.append(tile)
            return True
        return False
    
    def declare_riichi(self, turn: int):
        """Declare Riichi."""
        self.is_riichi = True
        self.riichi_turn = turn
        self.points -= 1000  # Riichi deposit
    
    def call_pon(self, discard: Tile, from_player: int) -> 'Meld':
        """
        ポンを実行。
        
        Args:
            discard: 捨て牌
            from_player: 捨てたプレイヤーID
        
        Returns:
            作成されたMeld
        
        Raises:
            ValueError: ポンできない場合
        """
        from .meld import create_pon_meld
        
        meld = create_pon_meld(discard, self.hand, from_player)
        if meld is None:
            raise ValueError(f"ポンできません: {discard.to_string()}")
        
        # 手牌から該当牌を削除
        removed_count = 0
        for tile in list(self.hand):
            if tile == discard and removed_count < 2:
                self.hand.remove(tile)
                removed_count += 1
        
        # Meldを追加
        self.melds.append(meld)
        
        return meld
    
    def call_chii(self, discard: Tile, pattern, from_player: int):
        """
        チーを実行。
        
        Args:
            discard: 捨て牌
            pattern: チーパターン (ChiiPattern)
            from_player: 捨てたプレイヤーID
        
        Returns:
            作成されたMeld
        
        Raises:
            ValueError: チーできない場合
        """
        from .meld import create_chii_meld
        
        meld = create_chii_meld(discard, self.hand, pattern, from_player)
        if meld is None:
            raise ValueError(f"チーできません: {discard.to_string()}")
        
        # 手牌から該当牌を削除
        for tile in meld.tiles:
            if tile != discard:  # 捨て牌以外
                try:
                    self.hand.remove(tile)
                except ValueError:
                    pass
        
        # Meldを追加
        self.melds.append(meld)
        
        return meld
    
    def call_ankan(self, tile: Tile) -> 'Meld':
        """
        暗槓を実行。
        
        Args:
            tile: 槓する牌（手牌に4枚ある）
        
        Returns:
            作成されたMeld
        
        Raises:
            ValueError: 暗槓できない場合
        """
        from .meld import create_ankan_meld
        
        meld = create_ankan_meld(tile, self.hand)
        if meld is None:
            raise ValueError(f"暗槓できません: {tile.to_string()}")
        
        # 手牌から4枚削除
        removed_count = 0
        for t in list(self.hand):
            if t == tile and removed_count < 4:
                self.hand.remove(t)
                removed_count += 1
        
        # Meldを追加
        self.melds.append(meld)
        
        return meld
    
    def call_daiminkan(self, discard: Tile, from_player: int) -> 'Meld':
        """
        大明槓を実行。
        
        Args:
            discard: 捨て牌
            from_player: 捨てたプレイヤーID
        
        Returns:
            作成されたMeld
        
        Raises:
            ValueError: 大明槓できない場合
        """
        from .meld import create_daiminkan_meld
        
        meld = create_daiminkan_meld(discard, self.hand, from_player)
        if meld is None:
            raise ValueError(f"大明槓できません: {discard.to_string()}")
        
        # 手牌から3枚削除
        removed_count = 0
        for t in list(self.hand):
            if t == discard and removed_count < 3:
                self.hand.remove(t)
                removed_count += 1
        
        # Meldを追加
        self.melds.append(meld)
        
        return meld
    
    def call_kakan(self, tile: Tile) -> Optional['Meld']:
        """
        加槓を実行（既存のポンに1枚追加）。
        
        Args:
            tile: 追加する牌
        
        Returns:
            作成されたMeld、できない場合はNone
        
        Raises:
            ValueError: 加槓できない場合
        """
        from .meld import create_kakan_meld, MeldType
        
        # 既存のポンを探す
        existing_pon = None
        for i, meld in enumerate(self.melds):
            if meld.meld_type == MeldType.PON and meld.contains_tile(tile):
                existing_pon = (i, meld)
                break
        
        if existing_pon is None:
            raise ValueError(f"加槓できません: {tile.to_string()}")
        
        pon_index, pon_meld = existing_pon
        kakan = create_kakan_meld(tile, pon_meld)
        
        if kakan is None:
            raise ValueError(f"加槓できません: {tile.to_string()}")
        
        # 手牌から1枚削除
        try:
            self.hand.remove(tile)
        except ValueError:
            raise ValueError(f"手牌に{tile.to_string()}がありません")
        
        # 既存のポンを加槓に置き換え
        self.melds[pon_index] = kakan
        
        return kakan


@dataclass
class GameState:
    """
    Manages the complete game state for 3-player Mahjong.
    """
    players: List[Player]
    wall: List[Tile] = field(default_factory=list)  # 山牌
    dora_indicators: List[Tile] = field(default_factory=list)  # ドラ表示牌
    ura_dora_indicators: List[Tile] = field(default_factory=list)  # 裏ドラ表示牌
    dead_wall: List[Tile] = field(default_factory=list)  # 王牌
    current_player: int = 0
    dealer: int = 0  # 親
    round_wind: int = 1  # 場風 (1=東, 2=南)
    round_number: int = 1  # 局数
    honba: int = 0  # 本場
    riichi_deposits: int = 0  # 供託
    turn_count: int = 0
    is_game_over: bool = False
    
    @classmethod
    def new_game(cls, player_names: List[str], random_dealer: bool = True) -> 'GameState':
        """
        Create a new game.
        
        Args:
            player_names: List of player names (must be 3)
            random_dealer: If True, determine dealer by dice roll
        
        Returns:
            New GameState instance
        """
        if len(player_names) != 3:
            raise ValueError("3-player Mahjong requires exactly 3 players")
        
        # Determine initial dealer by dice roll
        if random_dealer:
            dice1 = random.randint(1, 6)
            dice2 = random.randint(1, 6)
            dice_total = dice1 + dice2
            dealer_id = (dice_total - 1) % 3  # Map 2-12 to 0-2
            print(f"🎲 サイコロ: {dice1} + {dice2} = {dice_total}")
            print(f"   親: {player_names[dealer_id]}")
        else:
            dealer_id = 0
        
        # Create players
        players = [
            Player(
                player_id=i,
                name=name,
                is_dealer=(i == dealer_id)
            )
            for i, name in enumerate(player_names)
        ]
        
        game = cls(players=players)
        game.dealer = dealer_id
        game.start_round()
        return game
    
    def start_round(self):
        """Start a new round."""
        # Reset player states
        for player in self.players:
            player.hand = []
            player.discards = []
            player.melds = []
            player.kita_tiles = []
            player.is_riichi = False
            player.riichi_turn = None
        
        # Create and shuffle deck
        deck = create_sanma_deck()
        random.shuffle(deck)
        
        # Setup dead wall (王牌 14枚)
        # Dead wall contains: dora indicators (5), ura-dora (5), kan draws (4)
        self.dead_wall = deck[-14:]
        self.wall = deck[:-14]
        
        # Setup dora indicators (initially 1)
        self.dora_indicators = [self.dead_wall[4]]  # 5th tile from end
        self.ura_dora_indicators = [self.dead_wall[9]]  # Ura-dora
        
        # Deal initial hands (13 tiles each for 3 players)
        for player in self.players:
            player.hand = []
        
        # Deal 13 tiles to each player
        for _ in range(13):
            for player in self.players:
                if self.wall:
                    player.add_tile(self.wall.pop(0))
        
        # Set current player to dealer
        self.current_player = self.dealer
        self.turn_count = 0
    
    def draw_tile(self) -> Optional[Tile]:
        """
        Draw a tile from the wall.
        
        Returns:
            Drawn tile, or None if wall is empty
        """
        if not self.wall:
            return None
        return self.wall.pop(0)
    
    def draw_kan_tile(self) -> Optional[Tile]:
        """
        Draw a replacement tile for Kan from dead wall.
        
        Returns:
            Drawn tile, or None if no tiles available
        """
        # Draw from the end of dead wall (rinshan area)
        if len(self.dead_wall) > 10:  # Keep dora indicators intact
            return self.dead_wall.pop(-1)
        return None
    
    def reveal_dora(self):
        """Reveal an additional dora indicator (for Kan)."""
        # Reveal next dora from dead wall
        dora_positions = [4, 3, 2, 1, 0]  # Positions in dead wall
        if len(self.dora_indicators) < 5:
            idx = dora_positions[len(self.dora_indicators)]
            self.dora_indicators.append(self.dead_wall[idx])
    
    def get_dora_tiles(self) -> List[Tile]:
        """
        Get actual dora tiles based on dora indicators.
        Dora is the next tile in sequence.
        """
        dora_tiles = []
        for indicator in self.dora_indicators:
            dora_tiles.append(self._get_next_tile(indicator))
        return dora_tiles
    
    def get_ura_dora_tiles(self) -> List[Tile]:
        """Get ura-dora tiles (only for Riichi winners)."""
        ura_dora_tiles = []
        for indicator in self.ura_dora_indicators:
            ura_dora_tiles.append(self._get_next_tile(indicator))
        return ura_dora_tiles
    
    def _get_next_tile(self, indicator: Tile) -> Tile:
        """
        Get the next tile in sequence (for dora calculation).
        
        Args:
            indicator: Dora indicator tile
        
        Returns:
            Actual dora tile
        """
        from .tile import TileType
        
        if indicator.is_honor():
            # Honor tiles wrap around
            if indicator.is_wind():
                # 東→南→西→北→東
                next_num = (indicator.number % 4) + 1
            else:  # Dragon
                # 白→發→中→白
                next_num = ((indicator.number - 5) % 3) + 5
            return Tile(TileType.JIHAI, next_num)
        else:
            # Number tiles wrap around 1-9
            next_num = (indicator.number % 9) + 1
            return Tile(indicator.tile_type, next_num)
    
    def next_turn(self):
        """Move to next player's turn."""
        self.current_player = (self.current_player + 1) % 3
        self.turn_count += 1
    
    def get_current_player(self) -> Player:
        """Get the current player."""
        return self.players[self.current_player]
    
    def is_wall_empty(self) -> bool:
        """Check if wall is empty (ryuukyoku - 流局)."""
        return len(self.wall) == 0
    
    def add_riichi_deposit(self):
        """Add riichi deposit to the pot."""
        self.riichi_deposits += 1000
    
    def handle_kan(self, player_id: int) -> Optional[Tile]:
        """
        カン後の処理を実行。
        
        1. 嶺上牌をドロー
        2. ドラを1枚めくる
        
        Args:
            player_id: カンしたプレイヤーID
        
        Returns:
            ドローした嶺上牌、できない場合はNone
        """
        # 嶺上牌をドロー
        rinshan_tile = self.draw_kan_tile()
        if rinshan_tile is None:
            print("⚠️ 嶺上牌がありません")
            return None
        
        # プレイヤーに追加
        player = self.players[player_id]
        player.add_tile(rinshan_tile)
        
        # ドラを1枚めくる
        self.reveal_dora()
        
        print("🎴 カン！ドラが増えました")
        print(f"   嶺上牌: {rinshan_tile.to_string()}")
        print(f"   ドラ表示牌: {[d.to_string() for d in self.dora_indicators]}")
        
        return rinshan_tile
    
    def end_round(self, winner_id: Optional[int] = None, is_draw: bool = False):
        """
        End the current round.
        
        Args:
            winner_id: ID of winning player (None for draw)
            is_draw: Whether the round ended in a draw
        """
        if is_draw:
            # 流局 (Draw)
            self.honba += 1
            # Dealer continues if no winner
        elif winner_id is not None:
            # Someone won
            winner = self.players[winner_id]
            
            # Award riichi deposits
            winner.points += self.riichi_deposits
            self.riichi_deposits = 0
            
            # Check if dealer won
            if winner_id == self.dealer:
                # Dealer continues (連荘)
                self.honba += 1
                
                # 連荘の上限チェック（8本場で強制的に次の局へ）
                if self.honba >= 8:
                    print(f"⚠️ 連荘上限（{self.honba}本場）に達しました - 次の局へ")
                    self.dealer = (self.dealer + 1) % 3
                    self.honba = 0
                    
                    # Update round if dealer rotation completes
                    if self.dealer == 0:
                        self.round_number += 1
                        
                        # Check if we move to South round
                        if self.round_number > 3:
                            self.round_wind = 2  # 南場
                            self.round_number = 1
            else:
                # Rotate dealer
                self.dealer = (self.dealer + 1) % 3
                self.honba = 0
                
                # Update round if dealer rotation completes
                if self.dealer == 0:
                    self.round_number += 1
                    
                    # Check if we move to South round
                    if self.round_number > 3:
                        self.round_wind = 2  # 南場
                        self.round_number = 1
        
        # Check game over conditions
        self._check_game_over()
        
        if not self.is_game_over:
            self.start_round()
    
    def _check_game_over(self):
        """Check if game is over."""
        # Game ends after South-3 (南3局)
        if self.round_wind == 2 and self.round_number > 3:
            self.is_game_over = True
            return
        
        # Game ends if any player has negative points
        for player in self.players:
            if player.points < 0:
                self.is_game_over = True
                return
    
    def get_round_name(self) -> str:
        """Get the current round name (e.g., '東1局')."""
        wind_names = {1: "東", 2: "南"}
        return f"{wind_names[self.round_wind]}{self.round_number}局"
    
    def get_rankings(self) -> List[Tuple[int, Player]]:
        """
        Get player rankings sorted by points.
        
        Returns:
            List of (rank, player) tuples
        """
        sorted_players = sorted(
            enumerate(self.players),
            key=lambda x: x[1].points,
            reverse=True
        )
        return [(i + 1, player) for i, (_, player) in enumerate(sorted_players)]


if __name__ == "__main__":
    # テスト
    print("=== ゲーム状態テスト ===")
    
    # ゲーム作成
    game = GameState.new_game(["プレイヤー1", "プレイヤー2", "プレイヤー3"])
    
    print(f"局: {game.get_round_name()}")
    print(f"本場: {game.honba}")
    print(f"親: {game.players[game.dealer].name}")
    print(f"山牌残り: {len(game.wall)}枚")
    print(f"王牌: {len(game.dead_wall)}枚")
    
    for i, player in enumerate(game.players):
        print(f"\n{player.name}:")
        print(f"  手牌({len(player.hand)}枚): {[t.to_string() for t in player.hand]}")
        print(f"  点数: {player.points}点")
    
    print(f"\nドラ表示牌: {[t.to_string() for t in game.dora_indicators]}")
    print(f"ドラ: {[t.to_string() for t in game.get_dora_tiles()]}")

