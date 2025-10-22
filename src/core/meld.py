"""
Meld (鳴き) module for 3-player Mahjong.
Represents pon, chii, kan, and kita operations.
"""

from enum import Enum
from dataclasses import dataclass
from typing import List, Optional

from .tile import Tile, TileType


class MeldType(Enum):
    """鳴きの種類"""
    PON = "pon"              # ポン（刻子）
    CHII = "chii"            # チー（順子）
    ANKAN = "ankan"          # 暗槓（手牌4枚）
    DAIMINKAN = "daiminkan"  # 大明槓（他家の捨て牌+手牌3枚）
    KAKAN = "kakan"          # 加槓（既存ポンに1枚追加）
    KITA = "kita"            # 北抜き（三麻特有）


@dataclass
class Meld:
    """
    鳴き情報を表すデータクラス。
    
    Attributes:
        meld_type: 鳴きの種類
        tiles: 鳴いた牌のリスト（3-4枚）
        from_player: 鳴いた相手のプレイヤーID（-1は自分、北抜き・暗槓など）
        called_tile: 鳴いた牌（他家から取った牌）
        opened: オープンな鳴きか（暗槓はFalse）
    """
    meld_type: MeldType
    tiles: List[Tile]
    from_player: int
    called_tile: Optional[Tile] = None
    opened: bool = True
    
    def is_open(self) -> bool:
        """オープンな鳴きか（手牌が見える状態）"""
        return self.opened
    
    def is_closed(self) -> bool:
        """クローズな鳴きか（暗槓のみ）"""
        return not self.opened
    
    def contains_tile(self, tile: Tile) -> bool:
        """指定した牌を含むか"""
        return any(t == tile for t in self.tiles)
    
    def is_kan(self) -> bool:
        """カン（槓）か"""
        return self.meld_type in [MeldType.ANKAN, MeldType.DAIMINKAN, MeldType.KAKAN]
    
    def to_string(self) -> str:
        """文字列表現"""
        type_names = {
            MeldType.PON: "ポン",
            MeldType.CHII: "チー",
            MeldType.ANKAN: "暗槓",
            MeldType.DAIMINKAN: "大明槓",
            MeldType.KAKAN: "加槓",
            MeldType.KITA: "北抜き",
        }
        
        tiles_str = ' '.join(t.to_string() for t in self.tiles)
        return f"{type_names[self.meld_type]}({tiles_str})"


class ChiiPattern(Enum):
    """チーのパターン（どの位置で鳴くか）"""
    LOWER = "lower"    # 下位（12_3の形）
    MIDDLE = "middle"  # 中位（1_23の形）
    UPPER = "upper"    # 上位（_123の形）


def create_pon_meld(discard: Tile, hand_tiles: List[Tile], from_player: int) -> Optional[Meld]:
    """
    ポンのMeldを作成する。
    
    Args:
        discard: 捨て牌
        hand_tiles: 手牌（ここから2枚取る）
        from_player: 捨てたプレイヤーID
    
    Returns:
        Meldオブジェクト、作成できない場合はNone
    """
    # 手牌から同じ牌2枚を探す
    matching = [t for t in hand_tiles if t == discard]
    if len(matching) < 2:
        return None
    
    # 2枚取得（赤ドラ優先）
    pon_tiles = sorted(matching[:2], key=lambda t: t.is_red, reverse=True)
    
    return Meld(
        meld_type=MeldType.PON,
        tiles=[discard] + pon_tiles,
        from_player=from_player,
        called_tile=discard,
        opened=True
    )


def create_chii_meld(
    discard: Tile,
    hand_tiles: List[Tile],
    pattern: ChiiPattern,
    from_player: int
) -> Optional[Meld]:
    """
    チーのMeldを作成する。
    
    Args:
        discard: 捨て牌
        hand_tiles: 手牌
        pattern: チーのパターン
        from_player: 捨てたプレイヤーID
    
    Returns:
        Meldオブジェクト、作成できない場合はNone
    """
    if discard.is_honor():
        return None  # 字牌はチーできない
    
    discard_num = discard.number
    tile_type = discard.tile_type
    
    # パターンに応じて必要な牌を決定
    if pattern == ChiiPattern.LOWER:
        # 12_3: discard-2, discard-1が必要
        needed = [discard_num - 2, discard_num - 1]
    elif pattern == ChiiPattern.MIDDLE:
        # 1_23: discard-1, discard+1が必要
        needed = [discard_num - 1, discard_num + 1]
    else:  # UPPER
        # _123: discard+1, discard+2が必要
        needed = [discard_num + 1, discard_num + 2]
    
    # 三麻の萬子チェック（2-8のみ）
    if tile_type == TileType.MANZU:
        for num in needed + [discard_num]:
            if not (2 <= num <= 8):
                return None
    else:
        for num in needed:
            if not (1 <= num <= 9):
                return None
    
    # 手牌から必要な牌を探す
    required_tiles = []
    remaining_hand = hand_tiles[:]
    
    for num in needed:
        target = Tile(tile_type, num)
        found = False
        for i, tile in enumerate(remaining_hand):
            if tile == target:
                required_tiles.append(tile)
                remaining_hand.pop(i)
                found = True
                break
        
        if not found:
            return None
    
    # チー成立
    all_tiles = sorted(required_tiles + [discard], key=lambda t: t.number)
    
    return Meld(
        meld_type=MeldType.CHII,
        tiles=all_tiles,
        from_player=from_player,
        called_tile=discard,
        opened=True
    )


def create_ankan_meld(tile: Tile, hand_tiles: List[Tile]) -> Optional[Meld]:
    """
    暗槓のMeldを作成する。
    
    Args:
        tile: 槓する牌（手牌に4枚ある牌）
        hand_tiles: 手牌
    
    Returns:
        Meldオブジェクト、作成できない場合はNone
    """
    # 手牌から同じ牌4枚を探す
    matching = [t for t in hand_tiles if t == tile]
    if len(matching) < 4:
        return None
    
    return Meld(
        meld_type=MeldType.ANKAN,
        tiles=matching[:4],
        from_player=-1,  # 自分
        called_tile=None,
        opened=False  # 暗槓は非公開
    )


def create_daiminkan_meld(discard: Tile, hand_tiles: List[Tile], from_player: int) -> Optional[Meld]:
    """
    大明槓のMeldを作成する。
    
    Args:
        discard: 捨て牌
        hand_tiles: 手牌（ここから3枚取る）
        from_player: 捨てたプレイヤーID
    
    Returns:
        Meldオブジェクト、作成できない場合はNone
    """
    # 手牌から同じ牌3枚を探す
    matching = [t for t in hand_tiles if t == discard]
    if len(matching) < 3:
        return None
    
    return Meld(
        meld_type=MeldType.DAIMINKAN,
        tiles=[discard] + matching[:3],
        from_player=from_player,
        called_tile=discard,
        opened=True
    )


def create_kakan_meld(tile: Tile, existing_pon: Meld) -> Optional[Meld]:
    """
    加槓のMeldを作成する（既存のポンに1枚追加）。
    
    Args:
        tile: 追加する牌
        existing_pon: 既存のポン
    
    Returns:
        Meldオブジェクト、作成できない場合はNone
    """
    if existing_pon.meld_type != MeldType.PON:
        return None
    
    if tile not in existing_pon.tiles:
        return None
    
    return Meld(
        meld_type=MeldType.KAKAN,
        tiles=existing_pon.tiles + [tile],
        from_player=existing_pon.from_player,
        called_tile=existing_pon.called_tile,
        opened=True
    )


def get_possible_chii_patterns(discard: Tile, hand_tiles: List[Tile]) -> List[ChiiPattern]:
    """
    可能なチーパターンを取得する。
    
    Args:
        discard: 捨て牌
        hand_tiles: 手牌
    
    Returns:
        可能なパターンのリスト
    """
    if discard.is_honor():
        return []
    
    patterns = []
    
    # 各パターンを試す
    for pattern in ChiiPattern:
        meld = create_chii_meld(discard, hand_tiles, pattern, 0)
        if meld:
            patterns.append(pattern)
    
    return patterns


if __name__ == "__main__":
    # テスト
    print("=== 鳴きモジュールテスト ===")
    
    from .tile import Tile, TileType
    
    # ポンテスト
    print("\n--- ポンテスト ---")
    hand = [
        Tile.from_string("3m"),
        Tile.from_string("3m"),
        Tile.from_string("5p"),
    ]
    discard = Tile.from_string("3m")
    
    pon_meld = create_pon_meld(discard, hand, from_player=1)
    if pon_meld:
        print(f"ポン成功: {pon_meld.to_string()}")
    
    # チーテスト
    print("\n--- チーテスト ---")
    hand2 = [
        Tile.from_string("3m"),
        Tile.from_string("4m"),
        Tile.from_string("7p"),
    ]
    discard2 = Tile.from_string("5m")
    
    patterns = get_possible_chii_patterns(discard2, hand2)
    print(f"可能なチーパターン: {[p.value for p in patterns]}")
    
    for pattern in patterns:
        chii_meld = create_chii_meld(discard2, hand2, pattern, from_player=2)
        if chii_meld:
            print(f"{pattern.value}: {chii_meld.to_string()}")
    
    # 暗槓テスト
    print("\n--- 暗槓テスト ---")
    hand3 = [Tile.from_string("2p")] * 4
    tile = Tile.from_string("2p")
    
    ankan_meld = create_ankan_meld(tile, hand3)
    if ankan_meld:
        print(f"暗槓成功: {ankan_meld.to_string()}")

