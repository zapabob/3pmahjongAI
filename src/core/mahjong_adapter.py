"""Utilities bridging local tile objects with the `mahjong` library structures."""

from __future__ import annotations

from collections import deque
from typing import Dict, List, Optional, Sequence, Tuple

try:
    from mahjong.constants import (
        EAST,
        FIVE_RED_MAN,
        FIVE_RED_PIN,
        FIVE_RED_SOU,
        SOUTH,
        WEST,
    )
    from mahjong.hand_calculating.hand import HandCalculator
    from mahjong.hand_calculating.hand_config import HandConfig, OptionalRules
    from mahjong.meld import Meld
    from mahjong.utils import is_aka_dora, plus_dora

    MAHJONG_AVAILABLE = True
except ImportError:  # pragma: no cover - optional dependency
    MAHJONG_AVAILABLE = False
    EAST = FIVE_RED_MAN = FIVE_RED_PIN = FIVE_RED_SOU = SOUTH = WEST = 0  # type: ignore
    HandCalculator = None  # type: ignore
    HandConfig = OptionalRules = None  # type: ignore
    Meld = object  # type: ignore

    def is_aka_dora(*args, **kwargs):  # type: ignore
        raise ImportError("mahjong library is required for this operation.")

    def plus_dora(*args, **kwargs):  # type: ignore
        raise ImportError("mahjong library is required for this operation.")

from .tile import Tile, TileType

# Wind order for three-player mahjong (East -> South -> West)
SEAT_WIND_ORDER = [EAST, SOUTH, WEST]

RED_TILE_ID = {
    TileType.MANZU: FIVE_RED_MAN,
    TileType.PINZU: FIVE_RED_PIN,
    TileType.SOUZU: FIVE_RED_SOU,
}

SUIT_ORDER = (
    TileType.MANZU,
    TileType.PINZU,
    TileType.SOUZU,
    TileType.JIHAI,
)


def tiles_to_34_array(tiles: Sequence[Tile]) -> List[int]:
    """Convert a sequence of tiles to a 34-length count array."""
    counts = [0] * 34
    for tile in tiles:
        counts[tile.to_34_format()] += 1
    return counts


def _decompose_index(index: int) -> Tuple[TileType, int]:
    """Return (tile_type, number) for a 34-array index."""
    if index < 9:
        return TileType.MANZU, index + 1
    if index < 18:
        return TileType.PINZU, index - 9 + 1
    if index < 27:
        return TileType.SOUZU, index - 18 + 1
    return TileType.JIHAI, index - 27 + 1


def _build_pool_for_index(index: int) -> deque[int]:
    """
    Build the pool of 136 tile identifiers for a given 34-array index.

    Red fives are handled separately and excluded from the non-red pool.
    """
    base_id = index * 4
    tile_type, number = _decompose_index(index)

    if tile_type in (TileType.MANZU, TileType.PINZU, TileType.SOUZU) and number == 5:
        # Exclude aka-dora id from non-red pool.
        return deque([base_id + 1, base_id + 2, base_id + 3])

    return deque([base_id + offset for offset in range(4)])


def tiles_to_136_array(tiles: Sequence[Tile]) -> Tuple[List[int], Dict[int, int]]:
    """
    Convert tiles to a list of 136-format identifiers.

    Returns:
        tuple:
            - List of tile IDs in the same order as the input sequence.
            - Mapping of Python object id(tile) -> tile ID, useful to locate specific tiles.
    """
    pools: Dict[int, deque[int]] = {}
    red_available = {TileType.MANZU: True, TileType.PINZU: True, TileType.SOUZU: True}
    encoded: List[int] = []
    id_map: Dict[int, int] = {}

    for tile in tiles:
        index34 = tile.to_34_format()
        if tile.is_red:
            tile_id = RED_TILE_ID.get(tile.tile_type)
            if tile_id is None:
                raise ValueError("Red tile is only valid for suited tiles.")
            if not red_available[tile.tile_type]:
                raise ValueError(f"Red tile for {tile.tile_type} already used.")
            red_available[tile.tile_type] = False
        else:
            pool = pools.setdefault(index34, _build_pool_for_index(index34))
            if not pool:
                raise ValueError(f"No tile IDs left to encode {tile.to_string()}.")
            tile_id = pool.popleft()

        encoded.append(tile_id)
        id_map[id(tile)] = tile_id

    return encoded, id_map


def single_tile_to_136(tile: Tile) -> int:
    """Helper that encodes a single tile to 136-format."""
    encoded, _ = tiles_to_136_array([tile])
    return encoded[0]


def dora_indicators_to_136(indicators: Sequence[Tile]) -> List[int]:
    """Encode dora indicator tiles to 136-format identifiers."""
    encoded, _ = tiles_to_136_array(indicators)
    return encoded


def player_seat_wind(player_id: int, dealer_id: int) -> int:
    """Compute the seat wind constant for the given player."""
    offset = (player_id - dealer_id) % 3
    return SEAT_WIND_ORDER[offset]


ROUND_WIND_MAP = {
    1: EAST,  # East round
    2: SOUTH,  # South round
    3: WEST,  # (Optional) West round if ever used
}


def build_hand_config(
    *,
    player_id: int,
    dealer_id: int,
    round_wind: int,
    honba: int,
    riichi_deposits: int,
    is_tsumo: bool,
    is_riichi: bool,
    is_ippatsu: bool,
) -> HandConfig:
    """Create a HandConfig instance aligned with the current table state."""
    optional_rules = OptionalRules(
        has_open_tanyao=True,
        has_aka_dora=True,
        has_double_yakuman=True,
        fu_for_open_pinfu=True,
        fu_for_pinfu_tsumo=False,
    )

    config = HandConfig(
        is_tsumo=is_tsumo,
        is_riichi=is_riichi,
        is_ippatsu=is_ippatsu,
        player_wind=player_seat_wind(player_id, dealer_id),
        round_wind=ROUND_WIND_MAP.get(round_wind, EAST),
        kyoutaku_number=max(0, riichi_deposits // 1000),
        tsumi_number=max(0, honba),
        options=optional_rules,
    )

    return config


def calculate_dora_counts(
    tiles_136: Sequence[int],
    dora_indicators: Sequence[int],
    ura_dora_indicators: Sequence[int],
    aka_enabled: bool = True,
) -> Tuple[int, int, int]:
    """
    Count visible, ura, and aka dora tiles present in the given hand.

    Returns:
        tuple of (dora_count, ura_dora_count, aka_dora_count).
    """
    dora_total = 0
    ura_total = 0
    aka_total = 0

    for tile_id in tiles_136:
        dora_total += plus_dora(tile_id, dora_indicators)
        ura_total += plus_dora(tile_id, ura_dora_indicators)
        if is_aka_dora(tile_id, aka_enabled=aka_enabled):
            aka_total += 1

    return dora_total, ura_total, aka_total


def build_nuki_melds(kita_tiles: Sequence[Tile]) -> List[Meld]:
    """
    Convert extracted north tiles (nuki) to Meld objects.

    Returns:
        List of Meld instances with type Meld.NUKI. The mahjong library currently
        ignores them for scoring, but we keep them for future compatibility.
    """
    melds: List[Meld] = []
    if not MAHJONG_AVAILABLE:
        raise ImportError("mahjong library is required for nuki meld conversion.")

    for tile in kita_tiles:
        melds.append(Meld(Meld.NUKI, tiles=[single_tile_to_136(tile)], opened=True))
    return melds


def build_melds_from_tiles(meld_tiles: Sequence[Sequence[Tile]], opened: bool = True) -> List[Meld]:
    """Convert local meld representations to mahjong library `Meld` objects."""
    if not MAHJONG_AVAILABLE:
        raise ImportError("mahjong library is required for meld conversion.")

    meld_objects: List[Meld] = []
    for tiles in meld_tiles:
        if not tiles:
            continue

        encoded, _ = tiles_to_136_array(tiles)
        length = len(encoded)

        # Detect meld type
        meld_type: Optional[str]
        if length == 4 and len({t.tile_type for t in tiles}) == 1:
            meld_type = Meld.KAN
        elif length == 3:
            same_tile = all(
                t.tile_type == tiles[0].tile_type and t.number == tiles[0].number for t in tiles
            )
            if same_tile:
                meld_type = Meld.PON
            else:
                suit = {t.tile_type for t in tiles}
                if len(suit) == 1:
                    numbers = sorted(t.number for t in tiles)
                    if numbers[2] - numbers[0] == 2 and numbers == list(range(numbers[0], numbers[0] + 3)):
                        meld_type = Meld.CHI
                    else:
                        meld_type = Meld.PON
                else:
                    meld_type = Meld.PON
        else:
            raise ValueError(f"Unsupported meld length: {length}")

        meld_objects.append(Meld(meld_type, tiles=encoded, opened=opened))

    return meld_objects


def estimate_hand_value(
    hand: Sequence[Tile],
    winning_tile: Tile,
    *,
    melds: Sequence[Sequence[Tile]],
    kita_tiles: Sequence[Tile],
    dora_indicators: Sequence[Tile],
    ura_dora_indicators: Sequence[Tile],
    player_id: int,
    dealer_id: int,
    round_wind: int,
    honba: int,
    riichi_deposits: int,
    is_tsumo: bool,
    is_riichi: bool,
    is_ippatsu: bool,
    calculator: Optional[HandCalculator] = None,
) -> Tuple["HandResponse", List[int], List[int], List[int]]:
    """
    Evaluate hand value using the mahjong library HandCalculator.

    Returns:
        Tuple containing:
            HandResponse: Result from mahjong library.
            list[int]: Encoded hand tiles in 136-format.
            list[int]: Dora indicators in 136-format.
            list[int]: Ura-dora indicators in 136-format.
    """
    if not MAHJONG_AVAILABLE:
        raise ImportError("mahjong library is required for scoring.")

    if len(hand) != 14:
        raise ValueError("Winning hand must contain 14 tiles (including the winning tile).")

    calc = calculator or HandCalculator()

    tiles_136, id_map = tiles_to_136_array(hand)
    win_tile_id = id_map.get(id(winning_tile))
    if win_tile_id is None:
        win_tile_id = single_tile_to_136(winning_tile)

    meld_objects: List[Meld] = []
    if melds:
        meld_objects.extend(build_melds_from_tiles(melds, opened=True))
    if kita_tiles:
        meld_objects.extend(build_nuki_melds(kita_tiles))

    config = build_hand_config(
        player_id=player_id,
        dealer_id=dealer_id,
        round_wind=round_wind,
        honba=honba,
        riichi_deposits=riichi_deposits,
        is_tsumo=is_tsumo,
        is_riichi=is_riichi,
        is_ippatsu=is_ippatsu,
    )

    from mahjong.hand_calculating.hand_response import HandResponse  # local import to avoid optional dependency issues

    dora_ids = dora_indicators_to_136(dora_indicators)
    ura_ids = dora_indicators_to_136(ura_dora_indicators)

    response: HandResponse = calc.estimate_hand_value(
        tiles=tiles_136,
        win_tile=win_tile_id,
        melds=meld_objects,
        dora_indicators=dora_ids,
        config=config,
    )
    return response, tiles_136, dora_ids, ura_ids
