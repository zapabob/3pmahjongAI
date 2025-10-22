"""
Tile module for 3-player Mahjong.
Represents individual tiles with s/m/p notation.
"""

from enum import Enum
from typing import Optional


class TileType(Enum):
    """Tile types in Mahjong."""
    MANZU = "m"  # 萬子 (Characters)
    PINZU = "p"  # 筒子 (Dots)
    SOUZU = "s"  # 索子 (Bamboos)
    JIHAI = "z"  # 字牌 (Honors)


class Tile:
    """
    Represents a single Mahjong tile.
    
    Notation:
    - 1-9m: 萬子 (Characters)
    - 1-9p: 筒子 (Dots)
    - 1-9s: 索子 (Bamboos)
    - 1-7z: 字牌 (1=東, 2=南, 3=西, 4=北, 5=白, 6=發, 7=中)
    
    For 3-player Mahjong (Sanma):
    - Manzu uses only 2-8 (萬子2-8)
    - Kita (北, 4z) can be extracted
    """
    
    # Jihai (Honor tiles) mapping
    JIHAI_NAMES = {
        1: "東",  # Ton (East)
        2: "南",  # Nan (South)
        3: "西",  # Sha (West)
        4: "北",  # Pei (North) - Can be extracted in Sanma
        5: "白",  # Haku (White)
        6: "發",  # Hatsu (Green)
        7: "中",  # Chun (Red)
    }
    
    def __init__(self, tile_type: TileType, number: int, is_red: bool = False):
        """
        Initialize a tile.
        
        Args:
            tile_type: Type of tile (MANZU, PINZU, SOUZU, JIHAI)
            number: Number (1-9 for suited, 1-7 for honors)
            is_red: Whether this is a red dora tile (5m, 5p, 5s only)
        """
        self.tile_type = tile_type
        self.number = number
        self.is_red = is_red
        
        # Validation
        if tile_type in [TileType.MANZU, TileType.PINZU, TileType.SOUZU]:
            if not 1 <= number <= 9:
                raise ValueError(f"Invalid number {number} for {tile_type}")
            if is_red and number != 5:
                raise ValueError("Red dora can only be 5")
        elif tile_type == TileType.JIHAI:
            if not 1 <= number <= 7:
                raise ValueError(f"Invalid honor tile number {number}")
            if is_red:
                raise ValueError("Honor tiles cannot be red")
    
    def to_string(self) -> str:
        """
        Convert tile to string notation.
        - Number tiles: "3m", "5p", "1s"
        - Honor tiles: "東", "南", "西", "北", "白", "發", "中"
        - Red dora: "0m", "0p", "0s"
        """
        # 字牌は漢字で表記
        if self.tile_type == TileType.JIHAI:
            return self.JIHAI_NAMES[self.number]
        
        if self.is_red:
            return f"0{self.tile_type.value}"
        
        return f"{self.number}{self.tile_type.value}"
    
    def to_display_string(self) -> str:
        """
        Convert tile to display string (e.g., "3萬", "5筒", "東").
        """
        if self.tile_type == TileType.MANZU:
            suffix = "萬"
        elif self.tile_type == TileType.PINZU:
            suffix = "筒"
        elif self.tile_type == TileType.SOUZU:
            suffix = "索"
        else:  # JIHAI
            return self.JIHAI_NAMES[self.number]
        
        if self.is_red:
            return f"赤{self.number}{suffix}"
        return f"{self.number}{suffix}"
    
    def is_terminal(self) -> bool:
        """Check if this is a terminal tile (1 or 9)."""
        if self.tile_type == TileType.JIHAI:
            return False
        return self.number in [1, 9]
    
    def is_honor(self) -> bool:
        """Check if this is an honor tile."""
        return self.tile_type == TileType.JIHAI
    
    def is_yaochuhai(self) -> bool:
        """Check if this is a terminal or honor tile (么九牌)."""
        return self.is_terminal() or self.is_honor()
    
    def is_wind(self) -> bool:
        """Check if this is a wind tile (東南西北)."""
        return self.tile_type == TileType.JIHAI and 1 <= self.number <= 4
    
    def is_dragon(self) -> bool:
        """Check if this is a dragon tile (白發中)."""
        return self.tile_type == TileType.JIHAI and 5 <= self.number <= 7
    
    def is_kita(self) -> bool:
        """Check if this is Kita (北, 4z) - can be extracted in Sanma."""
        return self.tile_type == TileType.JIHAI and self.number == 4
    
    def is_valid_for_sanma(self) -> bool:
        """
        Check if this tile is valid for 3-player Mahjong.
        In Sanma, Manzu (萬子) uses only 2-8.
        """
        if self.tile_type == TileType.MANZU:
            return 2 <= self.number <= 8
        return True
    
    def to_34_format(self) -> int:
        """
        Convert to 34-tile format (0-33).
        0-8: 1-9m, 9-17: 1-9p, 18-26: 1-9s, 27-33: 1-7z
        """
        if self.tile_type == TileType.MANZU:
            return self.number - 1
        elif self.tile_type == TileType.PINZU:
            return 9 + self.number - 1
        elif self.tile_type == TileType.SOUZU:
            return 18 + self.number - 1
        else:  # JIHAI
            return 27 + self.number - 1
    
    @staticmethod
    def from_string(s: str) -> 'Tile':
        """
        Create a Tile from string notation.
        
        Supports:
        - Number tiles: "3m", "5p", "1s"
        - Red dora: "0m", "0p", "0s"
        - Honor tiles (old format): "1z", "2z", ..., "7z"
        - Honor tiles (new format): "東", "南", "西", "北", "白", "發", "中"
        
        Args:
            s: String in one of the above formats
        
        Returns:
            Tile object
        """
        # Check for honor tile kanji (single character)
        jihai_reverse_map = {v: k for k, v in Tile.JIHAI_NAMES.items()}
        if s in jihai_reverse_map:
            return Tile(TileType.JIHAI, jihai_reverse_map[s], is_red=False)
        
        if len(s) != 2:
            raise ValueError(f"Invalid tile string: {s}")
        
        num_char, type_char = s[0], s[1]
        
        # Determine tile type
        type_map = {
            'm': TileType.MANZU,
            'p': TileType.PINZU,
            's': TileType.SOUZU,
            'z': TileType.JIHAI,
        }
        
        if type_char not in type_map:
            raise ValueError(f"Invalid tile type: {type_char}")
        
        tile_type = type_map[type_char]
        
        # Handle red dora (0 means red 5)
        if num_char == '0':
            return Tile(tile_type, 5, is_red=True)
        
        try:
            number = int(num_char)
        except ValueError:
            raise ValueError(f"Invalid tile number: {num_char}")
        
        return Tile(tile_type, number, is_red=False)
    
    @staticmethod
    def from_34_format(index: int, is_red: bool = False) -> 'Tile':
        """
        Create a Tile from 34-tile format index (0-33).
        
        Args:
            index: Index (0-8: 1-9m, 9-17: 1-9p, 18-26: 1-9s, 27-33: 1-7z)
            is_red: Whether this is a red dora
        
        Returns:
            Tile object
        """
        if not 0 <= index <= 33:
            raise ValueError(f"Invalid 34-format index: {index}")
        
        if index < 9:
            return Tile(TileType.MANZU, index + 1, is_red)
        elif index < 18:
            return Tile(TileType.PINZU, index - 9 + 1, is_red)
        elif index < 27:
            return Tile(TileType.SOUZU, index - 18 + 1, is_red)
        else:
            return Tile(TileType.JIHAI, index - 27 + 1, is_red)
    
    def __eq__(self, other) -> bool:
        """Check equality (ignores red dora for game logic)."""
        if not isinstance(other, Tile):
            return False
        return (self.tile_type == other.tile_type and 
                self.number == other.number)
    
    def __hash__(self) -> int:
        """Hash function (ignores red dora)."""
        return hash((self.tile_type, self.number))
    
    def __lt__(self, other) -> bool:
        """Compare for sorting."""
        if not isinstance(other, Tile):
            return NotImplemented
        
        # Sort by type first, then by number
        type_order = [TileType.MANZU, TileType.PINZU, TileType.SOUZU, TileType.JIHAI]
        if self.tile_type != other.tile_type:
            return type_order.index(self.tile_type) < type_order.index(other.tile_type)
        return self.number < other.number
    
    def __repr__(self) -> str:
        """String representation."""
        return f"Tile({self.to_string()})"
    
    def __str__(self) -> str:
        """String representation."""
        return self.to_display_string()


def create_sanma_deck() -> list[Tile]:
    """
    Create a complete deck for 3-player Mahjong (Sanma).
    
    Returns:
        List of 108 tiles:
        - Manzu 2-8: 7 tiles x 4 = 28
        - Pinzu 1-9: 9 tiles x 4 = 36
        - Souzu 1-9: 9 tiles x 4 = 36
        - Jihai 1-7: 7 tiles x 4 = 28
        Total: 108 tiles (with 3 red dora: 5m, 5p, 5s)
    """
    deck = []
    
    # Manzu 2-8 (萬子2-8) - Sanma特有
    for num in range(2, 9):
        for i in range(4):
            # Add one red 5m
            is_red = (num == 5 and i == 0)
            deck.append(Tile(TileType.MANZU, num, is_red))
    
    # Pinzu 1-9 (筒子1-9)
    for num in range(1, 10):
        for i in range(4):
            # Add one red 5p
            is_red = (num == 5 and i == 0)
            deck.append(Tile(TileType.PINZU, num, is_red))
    
    # Souzu 1-9 (索子1-9)
    for num in range(1, 10):
        for i in range(4):
            # Add one red 5s
            is_red = (num == 5 and i == 0)
            deck.append(Tile(TileType.SOUZU, num, is_red))
    
    # Jihai 1-7 (字牌1-7)
    for num in range(1, 8):
        for _ in range(4):
            deck.append(Tile(TileType.JIHAI, num, is_red=False))
    
    return deck


if __name__ == "__main__":
    # テスト
    print("=== 牌クラステスト ===")
    
    # 各種牌の作成
    tile1 = Tile.from_string("3m")
    tile2 = Tile.from_string("0p")  # 赤5p
    tile3 = Tile.from_string("7s")
    tile4 = Tile.from_string("1z")  # 東
    tile5 = Tile.from_string("4z")  # 北
    
    print(f"3m: {tile1}, Display: {tile1.to_display_string()}")
    print(f"0p: {tile2}, Display: {tile2.to_display_string()}")
    print(f"7s: {tile3}, Display: {tile3.to_display_string()}")
    print(f"1z: {tile4}, Display: {tile4.to_display_string()}")
    print(f"4z: {tile5}, Display: {tile5.to_display_string()}, Is Kita: {tile5.is_kita()}")
    
    # デッキ作成
    deck = create_sanma_deck()
    print(f"\n三麻デッキ: {len(deck)}枚")
    print(f"赤ドラ数: {sum(1 for t in deck if t.is_red)}枚")
    print(f"萬子数: {sum(1 for t in deck if t.tile_type == TileType.MANZU)}枚")
    print(f"筒子数: {sum(1 for t in deck if t.tile_type == TileType.PINZU)}枚")
    print(f"索子数: {sum(1 for t in deck if t.tile_type == TileType.SOUZU)}枚")
    print(f"字牌数: {sum(1 for t in deck if t.tile_type == TileType.JIHAI)}枚")

