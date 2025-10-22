"""
Yaku (役) evaluation system for 3-player Mahjong.
Integrates with the mahjong library for accurate han/fu calculation.
"""

from typing import List, Tuple, Optional, Dict
from dataclasses import dataclass
from enum import Enum

from .tile import Tile, TileType
from .game_state import Player, GameState
from .mahjong_adapter import calculate_dora_counts, estimate_hand_value


class WaitType(Enum):
    """待ち形の種類"""
    RYANMEN = "ryanmen"      # 両面待ち
    KANCHAN = "kanchan"      # 嵌張待ち
    PENCHAN = "penchan"      # 辺張待ち
    SHANPON = "shanpon"      # 双碰待ち
    TANKI = "tanki"          # 単騎待ち
    UNKNOWN = "unknown"      # 不明


@dataclass
class HandStructure:
    """手牌の構造を表すデータクラス"""
    shuntsu: List[List[Tile]]  # 順子リスト
    koutsu: List[List[Tile]]   # 刻子リスト
    jantou: List[Tile]         # 雀頭（ペア）
    is_closed: bool            # 門前か
    wait_type: WaitType        # 待ち形
    winning_tile: Optional[Tile] = None  # 和了牌
    
    def get_all_groups(self) -> List[List[Tile]]:
        """全ての面子を取得"""
        return self.shuntsu + self.koutsu
    
    def is_all_shuntsu(self) -> bool:
        """全て順子か"""
        return len(self.koutsu) == 0 and len(self.shuntsu) == 4
    
    def is_all_koutsu(self) -> bool:
        """全て刻子か"""
        return len(self.shuntsu) == 0 and len(self.koutsu) == 4
    
    def count_ankou(self, is_tsumo: bool) -> int:
        """暗刻の数をカウント"""
        if not self.is_closed:
            return 0
        
        ankou_count = len(self.koutsu)
        
        # ロンの場合、和了牌を含む刻子は明刻扱い
        if not is_tsumo and self.winning_tile:
            for koutsu in self.koutsu:
                if self.winning_tile in koutsu:
                    ankou_count -= 1
                    break
        
        return ankou_count


class HandAnalyzer:
    """
    手牌を解析して面子構成を特定するユーティリティ。
    4面子1雀頭、七対子、国士無双の判定を行う。
    """
    
    def __init__(self):
        """Initialize hand analyzer."""
        self._structure_cache: Dict[str, List[HandStructure]] = {}
    
    def _get_hand_hash(self, tiles: List[Tile]) -> str:
        """手牌のハッシュを生成（キャッシュ用）"""
        sorted_tiles = sorted(tiles, key=lambda t: (t.tile_type.value, t.number))
        return ''.join(t.to_string() for t in sorted_tiles)
    
    def analyze_hand_structure(
        self,
        tiles: List[Tile],
        winning_tile: Optional[Tile] = None,
        melds: Optional[List] = None,
        is_tsumo: bool = False
    ) -> List[HandStructure]:
        """
        手牌の構造を解析し、可能な全ての面子構成を返す。
        
        Args:
            tiles: 手牌（14枚）
            winning_tile: 和了牌
            melds: 鳴きリスト
            is_tsumo: ツモ和了か
        
        Returns:
            可能な全てのHandStructure
        """
        if len(tiles) != 14:
            return []
        
        # キャッシュチェック
        hand_hash = self._get_hand_hash(tiles)
        if hand_hash in self._structure_cache:
            return self._structure_cache[hand_hash]
        
        is_closed = melds is None or len(melds) == 0
        structures = []
        
        # 七対子チェック
        if is_closed and self._check_chiitoitsu(tiles):
            # 七対子の場合、特殊な構造
            pairs = self._extract_pairs(tiles)
            structure = HandStructure(
                shuntsu=[],
                koutsu=[],
                jantou=pairs[0] if pairs else [],
                is_closed=True,
                wait_type=WaitType.TANKI,  # 七対子は単騎待ち
                winning_tile=winning_tile
            )
            structures.append(structure)
        
        # 国士無双チェック
        if is_closed and self._check_kokushi(tiles):
            structure = HandStructure(
                shuntsu=[],
                koutsu=[],
                jantou=[],  # 国士は特殊
                is_closed=True,
                wait_type=WaitType.UNKNOWN,
                winning_tile=winning_tile
            )
            structures.append(structure)
        
        # 4面子1雀頭の全パターンを探索
        standard_structures = self._find_standard_structures(
            tiles, winning_tile, is_closed, is_tsumo
        )
        structures.extend(standard_structures)
        
        # キャッシュに保存
        self._structure_cache[hand_hash] = structures
        
        return structures
    
    def _check_chiitoitsu(self, tiles: List[Tile]) -> bool:
        """七対子判定"""
        if len(tiles) != 14:
            return False
        
        sorted_tiles = sorted(tiles)
        for i in range(0, 14, 2):
            if sorted_tiles[i] != sorted_tiles[i + 1]:
                return False
        return True
    
    def _check_kokushi(self, tiles: List[Tile]) -> bool:
        """国士無双判定"""
        yaochuhai = [
            # 萬子: 三麻では2, 8が么九牌
            Tile(TileType.MANZU, 2), Tile(TileType.MANZU, 8),
            # 筒子: 1, 9
            Tile(TileType.PINZU, 1), Tile(TileType.PINZU, 9),
            # 索子: 1, 9
            Tile(TileType.SOUZU, 1), Tile(TileType.SOUZU, 9),
            # 字牌: 1-7
            Tile(TileType.JIHAI, 1), Tile(TileType.JIHAI, 2),
            Tile(TileType.JIHAI, 3), Tile(TileType.JIHAI, 4),
            Tile(TileType.JIHAI, 5), Tile(TileType.JIHAI, 6),
            Tile(TileType.JIHAI, 7),
        ]
        
        # 13種の么九牌を全て持っているかチェック
        tile_counts = {}
        for tile in tiles:
            key = (tile.tile_type, tile.number)
            tile_counts[key] = tile_counts.get(key, 0) + 1
        
        # 13種類の么九牌があるかチェック
        yaochuhai_count = 0
        pair_count = 0
        
        for yaotile in yaochuhai:
            key = (yaotile.tile_type, yaotile.number)
            count = tile_counts.get(key, 0)
            if count == 1:
                yaochuhai_count += 1
            elif count == 2:
                yaochuhai_count += 1
                pair_count += 1
        
        return yaochuhai_count == 13 and pair_count == 1
    
    def _extract_pairs(self, tiles: List[Tile]) -> List[List[Tile]]:
        """七対子用のペアを抽出"""
        sorted_tiles = sorted(tiles)
        pairs = []
        for i in range(0, len(sorted_tiles), 2):
            if i + 1 < len(sorted_tiles):
                pairs.append([sorted_tiles[i], sorted_tiles[i + 1]])
        return pairs
    
    def _find_standard_structures(
        self,
        tiles: List[Tile],
        winning_tile: Optional[Tile],
        is_closed: bool,
        is_tsumo: bool
    ) -> List[HandStructure]:
        """4面子1雀頭の構造を全探索"""
        structures = []
        
        # 34形式に変換
        from .mahjong_adapter import tiles_to_34_array
        tiles_34 = tiles_to_34_array(tiles)
        
        # 全ての雀頭候補を試す
        for jantou_idx in range(34):
            if tiles_34[jantou_idx] < 2:
                continue
            
            # 雀頭を除外
            test_34 = tiles_34[:]
            test_34[jantou_idx] -= 2
            
            # 4面子を探索
            mentsu_patterns = []
            self._find_mentsu_recursive(test_34, 0, [], mentsu_patterns)
            
            # 各パターンをHandStructure化
            for pattern in mentsu_patterns:
                structure = self._build_hand_structure(
                    pattern, jantou_idx, tiles, winning_tile, is_closed, is_tsumo
                )
                if structure:
                    structures.append(structure)
        
        return structures
    
    def _find_mentsu_recursive(
        self,
        tiles_34: List[int],
        start_idx: int,
        current_pattern: List[Tuple[str, int]],
        results: List
    ):
        """再帰的に面子を探索"""
        # 4面子揃った
        if len(current_pattern) == 4:
            # 全て使い切ったかチェック
            if all(c == 0 for c in tiles_34):
                results.append(current_pattern[:])
            return
        
        # 最初の非ゼロ牌を探す
        first_idx = None
        for i in range(start_idx, 34):
            if tiles_34[i] > 0:
                first_idx = i
                break
        
        if first_idx is None:
            return
        
        # 刻子を試す
        if tiles_34[first_idx] >= 3:
            tiles_34[first_idx] -= 3
            current_pattern.append(('koutsu', first_idx))
            self._find_mentsu_recursive(tiles_34, first_idx, current_pattern, results)
            current_pattern.pop()
            tiles_34[first_idx] += 3
        
        # 順子を試す（数牌のみ）
        if first_idx < 27:  # 数牌
            suit_base = (first_idx // 9) * 9
            num_in_suit = first_idx % 9
            
            # 萬子の場合、2-8のみ（三麻）
            if suit_base == 0:  # 萬子
                if 1 <= num_in_suit <= 5:  # 2-6m が先頭なら順子可能
                    idx1, idx2, idx3 = first_idx, first_idx + 1, first_idx + 2
                    if (tiles_34[idx1] >= 1 and tiles_34[idx2] >= 1 and 
                        tiles_34[idx3] >= 1 and num_in_suit + 2 <= 7):
                        tiles_34[idx1] -= 1
                        tiles_34[idx2] -= 1
                        tiles_34[idx3] -= 1
                        current_pattern.append(('shuntsu', first_idx))
                        self._find_mentsu_recursive(tiles_34, first_idx, current_pattern, results)
                        current_pattern.pop()
                        tiles_34[idx1] += 1
                        tiles_34[idx2] += 1
                        tiles_34[idx3] += 1
            else:
                # 筒子・索子
                if num_in_suit <= 6:  # 順子が作れる範囲
                    idx1, idx2, idx3 = first_idx, first_idx + 1, first_idx + 2
                    if tiles_34[idx1] >= 1 and tiles_34[idx2] >= 1 and tiles_34[idx3] >= 1:
                        tiles_34[idx1] -= 1
                        tiles_34[idx2] -= 1
                        tiles_34[idx3] -= 1
                        current_pattern.append(('shuntsu', first_idx))
                        self._find_mentsu_recursive(tiles_34, first_idx, current_pattern, results)
                        current_pattern.pop()
                        tiles_34[idx1] += 1
                        tiles_34[idx2] += 1
                        tiles_34[idx3] += 1
    
    def _build_hand_structure(
        self,
        pattern: List[Tuple[str, int]],
        jantou_idx: int,
        tiles: List[Tile],
        winning_tile: Optional[Tile],
        is_closed: bool,
        is_tsumo: bool
    ) -> Optional[HandStructure]:
        """パターンからHandStructureを構築"""
        shuntsu = []
        koutsu = []
        
        for mentsu_type, start_idx in pattern:
            if mentsu_type == 'koutsu':
                # 刻子
                tile_type, number = self._idx_to_tile_type_number(start_idx)
                koutsu.append([Tile(tile_type, number)] * 3)
            elif mentsu_type == 'shuntsu':
                # 順子
                tile_type, number = self._idx_to_tile_type_number(start_idx)
                shuntsu.append([
                    Tile(tile_type, number),
                    Tile(tile_type, number + 1),
                    Tile(tile_type, number + 2),
                ])
        
        # 雀頭
        jantou_type, jantou_number = self._idx_to_tile_type_number(jantou_idx)
        jantou = [Tile(jantou_type, jantou_number)] * 2
        
        # 待ち形を推定
        wait_type = self._estimate_wait_type(shuntsu, koutsu, jantou, winning_tile)
        
        return HandStructure(
            shuntsu=shuntsu,
            koutsu=koutsu,
            jantou=jantou,
            is_closed=is_closed,
            wait_type=wait_type,
            winning_tile=winning_tile
        )
    
    def _idx_to_tile_type_number(self, idx: int) -> Tuple[TileType, int]:
        """34形式のインデックスをTileTypeと数字に変換"""
        if idx < 9:
            return (TileType.MANZU, idx + 1)
        elif idx < 18:
            return (TileType.PINZU, idx - 9 + 1)
        elif idx < 27:
            return (TileType.SOUZU, idx - 18 + 1)
        else:
            return (TileType.JIHAI, idx - 27 + 1)
    
    def _estimate_wait_type(
        self,
        shuntsu: List[List[Tile]],
        koutsu: List[List[Tile]],
        jantou: List[Tile],
        winning_tile: Optional[Tile]
    ) -> WaitType:
        """待ち形を推定"""
        if not winning_tile:
            return WaitType.UNKNOWN
        
        # 雀頭待ち（単騎）
        if jantou and winning_tile in jantou:
            return WaitType.TANKI
        
        # 刻子待ち（双碰）
        for kotsu in koutsu:
            if winning_tile in kotsu:
                return WaitType.SHANPON
        
        # 順子待ち
        for shun in shuntsu:
            if winning_tile in shun:
                # 両面・嵌張・辺張を判定
                sorted_shun = sorted(shun, key=lambda t: t.number)
                winning_pos = None
                for i, tile in enumerate(sorted_shun):
                    if tile == winning_tile:
                        winning_pos = i
                        break
                
                if winning_pos == 1:
                    return WaitType.KANCHAN  # 嵌張
                elif winning_pos == 0 or winning_pos == 2:
                    # 辺張か両面
                    if sorted_shun[0].number == 1 or sorted_shun[2].number == 9:
                        return WaitType.PENCHAN  # 辺張
                    # 三麻の萬子チェック
                    if sorted_shun[0].tile_type == TileType.MANZU:
                        if sorted_shun[0].number == 2 or sorted_shun[2].number == 8:
                            return WaitType.PENCHAN
                    return WaitType.RYANMEN  # 両面
        
        return WaitType.UNKNOWN


@dataclass
class YakuResult:
    """Result of yaku evaluation."""
    yaku_list: List[Tuple[str, int]]  # List of (yaku_name, han) tuples
    total_han: int
    fu: int
    is_yakuman: bool
    dora_count: int
    ura_dora_count: int = 0
    red_dora_count: int = 0
    
    def get_total_han_with_dora(self) -> int:
        """Get total han including dora."""
        return self.total_han + self.dora_count + self.ura_dora_count + self.red_dora_count
    
    def to_string(self) -> str:
        """Convert to readable string."""
        lines = []
        lines.append("=== 役 ===")
        for yaku_name, han in self.yaku_list:
            lines.append(f"  {yaku_name}: {han}翻")
        
        if self.dora_count > 0:
            lines.append(f"  ドラ: {self.dora_count}翻")
        if self.ura_dora_count > 0:
            lines.append(f"  裏ドラ: {self.ura_dora_count}翻")
        if self.red_dora_count > 0:
            lines.append(f"  赤ドラ: {self.red_dora_count}翻")
        
        total = self.get_total_han_with_dora()
        lines.append(f"\n合計: {total}翻{self.fu}符")
        
        return "\n".join(lines)


class YakuEvaluator:
    """
    Evaluates yaku (役) for winning hands.
    Uses the mahjong library for standard yaku detection.
    """
    
    # Yaku han values
    YAKU_HAN = {
        # 1翻役
        "立直": 1,
        "一発": 1,
        "門前清自摸和": 1,
        "平和": 1,
        "断么九": 1,
        "一盃口": 1,
        "役牌_白": 1,
        "役牌_發": 1,
        "役牌_中": 1,
        "役牌_自風": 1,
        "役牌_場風": 1,
        "嶺上開花": 1,
        "槍槓": 1,
        "海底摸月": 1,
        "河底撈魚": 1,
        
        # 2翻役
        "七対子": 2,
        "対々和": 2,
        "三暗刻": 2,
        "三色同順": 2,
        "三色同刻": 2,
        "一気通貫": 2,
        "混全帯么九": 2,
        "純全帯么九": 3,
        "混老頭": 2,
        "小三元": 2,
        "三槓子": 2,
        
        # 3翻役
        "二盃口": 3,
        "混一色": 3,
        
        # 6翻役
        "清一色": 6,
        
        # 役満
        "天和": 13,
        "地和": 13,
        "大三元": 13,
        "四暗刻": 13,
        "字一色": 13,
        "緑一色": 13,
        "清老頭": 13,
        "国士無双": 13,
        "四槓子": 13,
        "九蓮宝燈": 13,
    }
    
    def __init__(self):
        """Initialize yaku evaluator."""
        self.use_mahjong_lib = True
        self.hand_calculator = None
        self.hand_analyzer = HandAnalyzer()  # 面子解析ツール
        
        try:
            # Try to import mahjong library
            from mahjong.hand_calculating.hand import HandCalculator
            self.hand_calculator = HandCalculator()
        except ImportError:
            self.use_mahjong_lib = False
            print("Warning: mahjong library not found. Using basic yaku detection.")
    
    def _evaluate_with_library(
        self,
        hand: List[Tile],
        winning_tile: Tile,
        player: Player,
        game_state: GameState,
        is_tsumo: bool,
        is_riichi: bool,
        is_ippatsu: bool,
    ) -> Optional[YakuResult]:
        if not self.use_mahjong_lib or self.hand_calculator is None:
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
        except ImportError:
            self.use_mahjong_lib = False
            return None
        except Exception as exc:
            print(f"mahjong lib evaluation failed: {exc}")
            return None
        
        if getattr(response, "error", None):
            return None
        
        try:
            dora_count, ura_count, red_count = calculate_dora_counts(
                tiles_136,
                dora_ids,
                ura_ids,
            )
        except ImportError:
            dora_count = ura_count = red_count = 0
        
        if not is_riichi:
            ura_count = 0
        
        yaku_entries: List[Tuple[str, int]] = []
        total_han = 0
        is_open_hand = getattr(response, "is_open_hand", False)
        
        yaku_objects = getattr(response, "yaku", None) or []
        for yaku in yaku_objects:
            name = getattr(yaku, "name", None) or "Unknown"
            if name in {"Dora", "Ura Dora", "Aka Dora"}:
                continue
            
            han_open = getattr(yaku, "han_open", None)
            han_closed = getattr(yaku, "han_closed", None)
            han_value = han_open if is_open_hand and han_open is not None else han_closed
            if han_value is None:
                continue
            
            yaku_entries.append((name, int(han_value)))
            total_han += int(han_value)
        
        yaku_entries.sort(key=lambda item: (-item[1], item[0]))
        
        fu_value = getattr(response, "fu", None) or 0
        is_yakuman = any(getattr(y, "is_yakuman", False) for y in yaku_objects)
        
        return YakuResult(
            yaku_list=yaku_entries,
            total_han=total_han,
            fu=fu_value,
            is_yakuman=is_yakuman,
            dora_count=dora_count,
            ura_dora_count=ura_count,
            red_dora_count=red_count,
        )
    
    def evaluate(
        self,
        hand: List[Tile],
        winning_tile: Tile,
        player: Player,
        game_state: GameState,
        is_tsumo: bool = False,
        is_riichi: bool = False,
        is_ippatsu: bool = False
    ) -> Optional[YakuResult]:
        """
        Evaluate yaku for a winning hand.
        
        Args:
            hand: Player's hand tiles (14 tiles including winning tile)
            winning_tile: The winning tile
            player: Player object
            game_state: Current game state
            is_tsumo: Whether it's a tsumo win
            is_riichi: Whether player declared riichi
            is_ippatsu: Whether it's ippatsu (一発)
        
        Returns:
            YakuResult if hand has yaku, None otherwise
        """
        if len(hand) != 14:
            return None
        
        library_result = self._evaluate_with_library(
            hand=hand,
            winning_tile=winning_tile,
            player=player,
            game_state=game_state,
            is_tsumo=is_tsumo,
            is_riichi=is_riichi,
            is_ippatsu=is_ippatsu,
        )
        if library_result:
            return library_result
        
        yaku_list = []
        
        # 手牌構造を解析
        structures = self.hand_analyzer.analyze_hand_structure(
            tiles=hand,
            winning_tile=winning_tile,
            melds=player.melds,
            is_tsumo=is_tsumo
        )
        
        # 最良の構造を選択（最も多くの役がつく構造）
        best_structure = None
        best_yaku_count = 0
        
        for structure in structures:
            temp_yaku = self._evaluate_structure(structure, player, game_state, is_tsumo, is_riichi)
            if len(temp_yaku) > best_yaku_count:
                best_yaku_count = len(temp_yaku)
                best_structure = structure
        
        # Check basic yaku
        if is_riichi:
            yaku_list.append(("立直", 1))
        
        if is_ippatsu and is_riichi:
            yaku_list.append(("一発", 1))
        
        if is_tsumo and len(player.melds) == 0:
            yaku_list.append(("門前清自摸和", 1))
        
        # 構造ベースの役判定
        if best_structure:
            structure_yaku = self._evaluate_structure(best_structure, player, game_state, is_tsumo, is_riichi)
            yaku_list.extend(structure_yaku)
        else:
            # フォールバック: 基本役のみ
            # Check for tanyao (all simples)
            if self._check_tanyao(hand):
                yaku_list.append(("断么九", 1))
            
            # Check for yakuhai (honor tiles)
            yakuhai_count = self._check_yakuhai(hand, player, game_state)
            for _ in range(yakuhai_count):
                yaku_list.append(("役牌", 1))
            
            # Check for chiitoitsu (7 pairs)
            if self._check_chiitoitsu(hand):
                yaku_list.append(("七対子", 2))
            
            # Check for honitsu (half flush)
            if self._check_honitsu(hand):
                han = 3 if len(player.melds) == 0 else 2
                yaku_list.append(("混一色", han))
            
            # Check for chinitsu (full flush)
            if self._check_chinitsu(hand):
                han = 6 if len(player.melds) == 0 else 5
                yaku_list.append(("清一色", han))
        
        # Count dora
        dora_count = self._count_dora(hand, game_state.get_dora_tiles())
        red_dora_count = sum(1 for t in hand if t.is_red)
        
        # Count ura-dora (only for riichi)
        ura_dora_count = 0
        if is_riichi:
            ura_dora_count = self._count_dora(hand, game_state.get_ura_dora_tiles())
        
        # Calculate total han
        total_han = sum(han for _, han in yaku_list)
        
        # Check for yakuman
        is_yakuman = total_han >= 13
        
        # Calculate fu (default 30 for now)
        fu = self._calculate_fu(hand, winning_tile, is_tsumo, len(player.melds) == 0)
        
        # Must have at least 1 han (excluding dora)
        if total_han == 0 and not is_yakuman:
            return None
        
        return YakuResult(
            yaku_list=yaku_list,
            total_han=total_han,
            fu=fu,
            is_yakuman=is_yakuman,
            dora_count=dora_count,
            ura_dora_count=ura_dora_count,
            red_dora_count=red_dora_count
        )
    
    def _check_tanyao(self, hand: List[Tile]) -> bool:
        """
        Check for Tanyao (断么九) - All simples.
        No terminals (1,9) or honors.
        """
        return all(not t.is_yaochuhai() for t in hand)
    
    def _check_yakuhai(self, hand: List[Tile], player: Player, game_state: GameState) -> int:
        """
        Check for Yakuhai (役牌) - Honor tiles.
        Returns count of yakuhai groups.
        """
        count = 0
        
        # Count triplets of dragons (白發中)
        for dragon_num in [5, 6, 7]:
            dragon_count = sum(
                1 for t in hand 
                if t.tile_type == TileType.JIHAI and t.number == dragon_num
            )
            if dragon_count >= 3:
                count += 1
        
        # Count triplets of player's wind
        # TODO: Implement wind detection based on seat
        
        # Count triplets of round wind
        # TODO: Implement round wind detection
        
        return count
    
    def _check_chiitoitsu(self, hand: List[Tile]) -> bool:
        """
        Check for Chiitoitsu (七対子) - Seven pairs.
        """
        if len(hand) != 14:
            return False
        
        sorted_hand = sorted(hand)
        pairs = 0
        
        i = 0
        while i < len(sorted_hand):
            if i + 1 < len(sorted_hand) and sorted_hand[i] == sorted_hand[i + 1]:
                pairs += 1
                i += 2
            else:
                return False
        
        return pairs == 7
    
    def _check_honitsu(self, hand: List[Tile]) -> bool:
        """
        Check for Honitsu (混一色) - Half flush.
        One suit + honors only.
        """
        suits = set()
        has_honors = False
        
        for tile in hand:
            if tile.is_honor():
                has_honors = True
            else:
                suits.add(tile.tile_type)
        
        # Must have exactly one suit and at least one honor
        return len(suits) == 1 and has_honors
    
    def _check_chinitsu(self, hand: List[Tile]) -> bool:
        """
        Check for Chinitsu (清一色) - Full flush.
        One suit only, no honors.
        """
        suits = set()
        
        for tile in hand:
            if tile.is_honor():
                return False
            suits.add(tile.tile_type)
        
        return len(suits) == 1
    
    def _count_dora(self, hand: List[Tile], dora_tiles: List[Tile]) -> int:
        """
        Count dora tiles in hand.
        
        Args:
            hand: Hand tiles
            dora_tiles: List of dora tiles
        
        Returns:
            Number of dora in hand
        """
        count = 0
        for tile in hand:
            for dora in dora_tiles:
                if tile == dora:
                    count += 1
        return count
    
    def _calculate_fu(
        self,
        hand: List[Tile],
        winning_tile: Tile,
        is_tsumo: bool,
        is_closed: bool
    ) -> int:
        """
        Calculate fu (符) for the hand.
        
        Basic fu calculation:
        - Base: 20 fu
        - Closed ron: +10 fu
        - Tsumo: +2 fu
        - Pair wait (tanki/kanchan/penchan): +2 fu
        - Triplets: 2/4/8/16 fu (simples/terminals open/terminals closed/honors closed)
        
        Args:
            hand: Hand tiles
            winning_tile: Winning tile
            is_tsumo: Whether it's tsumo
            is_closed: Whether hand is closed
        
        Returns:
            Fu value (rounded up to nearest 10)
        """
        fu = 20  # Base fu
        
        if is_closed and not is_tsumo:
            fu += 10  # Closed ron
        
        if is_tsumo:
            fu += 2  # Tsumo
        
        # Round up to nearest 10
        fu = ((fu + 9) // 10) * 10
        
        # Minimum 30 fu (except for pinfu tsumo which is 20)
        if fu < 30:
            fu = 30
        
        return fu
    
    def _evaluate_structure(
        self,
        structure: HandStructure,
        player: Player,
        game_state: GameState,
        is_tsumo: bool,
        is_riichi: bool
    ) -> List[Tuple[str, int]]:
        """
        手牌構造から役を判定する。
        
        Returns:
            役のリスト [(役名, 翻数)]
        """
        yaku_list = []
        hand = structure.shuntsu + structure.koutsu
        flat_hand = [tile for group in hand for tile in group] + structure.jantou
        
        # 役満チェック（優先）
        yakuman_yaku = self._check_yakuman_yaku(structure, flat_hand, is_tsumo, is_riichi)
        if yakuman_yaku:
            return yakuman_yaku
        
        # 順子系の役
        if structure.shuntsu:
            # ピンフ
            if self._check_pinfu_structure(structure, player, game_state):
                yaku_list.append(("平和", 1))
            
            # 一盃口
            if self._check_ippeikou_structure(structure):
                yaku_list.append(("一盃口", 1))
            
            # 二盃口
            if self._check_ryanpeikou_structure(structure):
                yaku_list.append(("二盃口", 3))
                # 二盃口は一盃口を含まないので削除
                yaku_list = [(y, h) for y, h in yaku_list if y != "一盃口"]
            
            # 三色同順
            if self._check_sanshoku_structure(structure):
                han = 2 if structure.is_closed else 1
                yaku_list.append(("三色同順", han))
            
            # 一気通貫
            if self._check_ittsu_structure(structure):
                han = 2 if structure.is_closed else 1
                yaku_list.append(("一気通貫", han))
        
        # 刻子系の役
        if structure.koutsu:
            # 対々和
            if self._check_toitoi_structure(structure):
                yaku_list.append(("対々和", 2))
            
            # 三暗刻
            ankou_count = structure.count_ankou(is_tsumo)
            if ankou_count >= 3:
                yaku_list.append(("三暗刻", 2))
            
            # 三色同刻
            if self._check_sanshoku_doukou_structure(structure):
                yaku_list.append(("三色同刻", 2))
        
        # 么九牌系の役
        if self._check_chanta_structure(structure):
            han = 2 if structure.is_closed else 1
            yaku_list.append(("混全帯么九", han))
        
        if self._check_junchan_structure(structure):
            han = 3 if structure.is_closed else 2
            yaku_list.append(("純全帯么九", han))
            # 純チャンは混チャンを含まない
            yaku_list = [(y, h) for y, h in yaku_list if y != "混全帯么九"]
        
        if self._check_honroutou_structure(structure):
            yaku_list.append(("混老頭", 2))
        
        # 基本役
        if self._check_tanyao(flat_hand):
            yaku_list.append(("断么九", 1))
        
        # 役牌
        yakuhai_count = self._check_yakuhai(flat_hand, player, game_state)
        for _ in range(yakuhai_count):
            yaku_list.append(("役牌", 1))
        
        # 混一色・清一色
        if self._check_honitsu(flat_hand):
            han = 3 if structure.is_closed else 2
            yaku_list.append(("混一色", han))
        
        if self._check_chinitsu(flat_hand):
            han = 6 if structure.is_closed else 5
            yaku_list.append(("清一色", han))
            # 清一色は混一色を含まない
            yaku_list = [(y, h) for y, h in yaku_list if y != "混一色"]
        
        return yaku_list
    
    # === 順子系の役判定 ===
    
    def _check_pinfu_structure(
        self,
        structure: HandStructure,
        player: Player,
        game_state: GameState
    ) -> bool:
        """
        ピンフ判定:
        1. 門前
        2. 全て順子
        3. 雀頭が役牌でない
        4. 両面待ち
        """
        if not structure.is_closed:
            return False
        
        if not structure.is_all_shuntsu():
            return False
        
        # 雀頭が役牌でないこと
        if structure.jantou:
            jantou_tile = structure.jantou[0]
            if jantou_tile.is_dragon():
                return False
            # 自風牌・場風牌でないこと（簡略化: 全風牌を除外）
            if jantou_tile.is_wind():
                return False
        
        # 両面待ち
        if structure.wait_type != WaitType.RYANMEN:
            return False
        
        return True
    
    def _check_ippeikou_structure(self, structure: HandStructure) -> bool:
        """
        一盃口判定: 同じ順子が2組
        """
        if not structure.is_closed or len(structure.shuntsu) < 2:
            return False
        
        # 順子をソート可能な形式に変換
        shuntsu_patterns = []
        for shun in structure.shuntsu:
            sorted_shun = sorted(shun, key=lambda t: t.number)
            pattern = (sorted_shun[0].tile_type, sorted_shun[0].number)
            shuntsu_patterns.append(pattern)
        
        # 同じパターンが2つ以上あるかチェック
        from collections import Counter
        pattern_counts = Counter(shuntsu_patterns)
        
        return any(count >= 2 for count in pattern_counts.values())
    
    def _check_ryanpeikou_structure(self, structure: HandStructure) -> bool:
        """
        二盃口判定: 同じ順子が2組 x 2セット = 4順子
        """
        if not structure.is_closed or len(structure.shuntsu) != 4:
            return False
        
        # 順子をパターン化
        shuntsu_patterns = []
        for shun in structure.shuntsu:
            sorted_shun = sorted(shun, key=lambda t: t.number)
            pattern = (sorted_shun[0].tile_type, sorted_shun[0].number)
            shuntsu_patterns.append(pattern)
        
        from collections import Counter
        pattern_counts = Counter(shuntsu_patterns)
        
        # 2組が2セットあるか
        pairs = [count for count in pattern_counts.values() if count == 2]
        return len(pairs) == 2
    
    def _check_sanshoku_structure(self, structure: HandStructure) -> bool:
        """
        三色同順判定: 3スートで同じ数字の順子
        """
        if len(structure.shuntsu) < 3:
            return False
        
        # 各順子の開始数字を取得
        shuntsu_by_number = {}
        for shun in structure.shuntsu:
            sorted_shun = sorted(shun, key=lambda t: t.number)
            start_num = sorted_shun[0].number
            tile_type = sorted_shun[0].tile_type
            
            if tile_type != TileType.JIHAI:  # 数牌のみ
                if start_num not in shuntsu_by_number:
                    shuntsu_by_number[start_num] = set()
                shuntsu_by_number[start_num].add(tile_type)
        
        # 3スート揃っているかチェック
        for suits in shuntsu_by_number.values():
            if len(suits) >= 3:
                return True
        
        return False
    
    def _check_ittsu_structure(self, structure: HandStructure) -> bool:
        """
        一気通貫判定: 同じスートで123, 456, 789
        """
        if len(structure.shuntsu) < 3:
            return False
        
        # スート別に順子を分類
        shuntsu_by_suit = {
            TileType.MANZU: set(),
            TileType.PINZU: set(),
            TileType.SOUZU: set(),
        }
        
        for shun in structure.shuntsu:
            sorted_shun = sorted(shun, key=lambda t: t.number)
            tile_type = sorted_shun[0].tile_type
            start_num = sorted_shun[0].number
            
            if tile_type in shuntsu_by_suit:
                shuntsu_by_suit[tile_type].add(start_num)
        
        # 各スートで123, 456, 789があるかチェック
        for tile_type, start_numbers in shuntsu_by_suit.items():
            if tile_type == TileType.MANZU:
                # 三麻では2-8のみなので、234, 567が一通
                if {2, 5} <= start_numbers:  # 234 and 567 (実質的に2-8)
                    return True
            else:
                if {1, 4, 7} <= start_numbers:  # 123, 456, 789
                    return True
        
        return False
    
    # === 刻子系の役判定 ===
    
    def _check_toitoi_structure(self, structure: HandStructure) -> bool:
        """対々和判定: 全て刻子"""
        return structure.is_all_koutsu()
    
    def _check_sanankou_structure(self, structure: HandStructure) -> bool:
        """三暗刻判定: 暗刻3つ以上"""
        # HandStructure.count_ankouで既に実装済み
        return False  # ここでは判定せず、count_ankouの結果を使う
    
    def _check_sanshoku_doukou_structure(self, structure: HandStructure) -> bool:
        """三色同刻判定: 3スートで同じ数字の刻子"""
        if len(structure.koutsu) < 3:
            return False
        
        # 各刻子の数字を取得
        koutsu_by_number = {}
        for koutsu in structure.koutsu:
            tile = koutsu[0]
            number = tile.number
            tile_type = tile.tile_type
            
            if tile_type != TileType.JIHAI:  # 数牌のみ
                if number not in koutsu_by_number:
                    koutsu_by_number[number] = set()
                koutsu_by_number[number].add(tile_type)
        
        # 3スート揃っているかチェック
        for suits in koutsu_by_number.values():
            if len(suits) >= 3:
                return True
        
        return False
    
    # === 么九牌系の役判定 ===
    
    def _check_chanta_structure(self, structure: HandStructure) -> bool:
        """混全帯么九判定: 全面子・雀頭に么九牌を含む"""
        # 雀頭に么九牌
        if structure.jantou:
            if not structure.jantou[0].is_yaochuhai():
                return False
        
        # 全面子に么九牌
        for group in structure.get_all_groups():
            has_yaochuhai = any(t.is_yaochuhai() for t in group)
            if not has_yaochuhai:
                return False
        
        # 順子も刻子もある（么九牌のみではない）
        has_shuntsu = len(structure.shuntsu) > 0
        
        return has_shuntsu
    
    def _check_junchan_structure(self, structure: HandStructure) -> bool:
        """純全帯么九判定: チャンタで字牌なし"""
        if not self._check_chanta_structure(structure):
            return False
        
        # 字牌がないこと
        for group in structure.get_all_groups():
            if any(t.is_honor() for t in group):
                return False
        
        if structure.jantou and structure.jantou[0].is_honor():
            return False
        
        return True
    
    def _check_honroutou_structure(self, structure: HandStructure) -> bool:
        """混老頭判定: 么九牌のみ"""
        flat_hand = [tile for group in structure.get_all_groups() for tile in group] + structure.jantou
        
        # 全て么九牌
        if not all(t.is_yaochuhai() for t in flat_hand):
            return False
        
        # 刻子のみ（順子があると不可能）
        return structure.is_all_koutsu()
    
    # === 役満判定 ===
    
    def _check_yakuman_yaku(
        self,
        structure: HandStructure,
        flat_hand: List[Tile],
        is_tsumo: bool,
        is_riichi: bool
    ) -> Optional[List[Tuple[str, int]]]:
        """
        役満を判定する。役満があれば他の役は無視。
        
        Returns:
            役満のリスト、なければNone
        """
        yakuman_list = []
        
        # 四暗刻
        if self._check_suuankou_structure(structure, is_tsumo):
            yakuman_list.append(("四暗刻", 13))
        
        # 大三元
        if self._check_daisangen_structure(structure):
            yakuman_list.append(("大三元", 13))
        
        # 字一色
        if self._check_tsuuiisou_structure(flat_hand):
            yakuman_list.append(("字一色", 13))
        
        # 清老頭
        if self._check_chinroutou_structure(structure):
            yakuman_list.append(("清老頭", 13))
        
        # 国士無双（特殊形）
        if self.hand_analyzer._check_kokushi(flat_hand):
            yakuman_list.append(("国士無双", 13))
        
        # 緑一色
        if self._check_ryuuiisou_structure(flat_hand):
            yakuman_list.append(("緑一色", 13))
        
        # 九蓮宝燈
        if self._check_chuuren_structure(flat_hand, structure):
            yakuman_list.append(("九蓮宝燈", 13))
        
        # 小三元（役満ではないが特殊）
        if not yakuman_list and self._check_shousangen_structure(structure):
            return [("小三元", 2)]
        
        return yakuman_list if yakuman_list else None
    
    def _check_suuankou_structure(self, structure: HandStructure, is_tsumo: bool) -> bool:
        """四暗刻: 暗刻4つ（ツモのみ）"""
        if not is_tsumo:
            return False
        
        ankou_count = structure.count_ankou(is_tsumo=True)
        return ankou_count >= 4
    
    def _check_daisangen_structure(self, structure: HandStructure) -> bool:
        """大三元: 白發中の刻子"""
        dragon_koutsu_count = 0
        
        for koutsu in structure.koutsu:
            tile = koutsu[0]
            if tile.is_dragon():
                dragon_koutsu_count += 1
        
        return dragon_koutsu_count == 3
    
    def _check_shousangen_structure(self, structure: HandStructure) -> bool:
        """小三元: 白發中のうち2刻子+1雀頭"""
        dragon_koutsu = 0
        dragon_jantou = False
        
        for koutsu in structure.koutsu:
            if koutsu[0].is_dragon():
                dragon_koutsu += 1
        
        if structure.jantou and structure.jantou[0].is_dragon():
            dragon_jantou = True
        
        return dragon_koutsu == 2 and dragon_jantou
    
    def _check_tsuuiisou_structure(self, flat_hand: List[Tile]) -> bool:
        """字一色: 字牌のみ"""
        return all(t.is_honor() for t in flat_hand)
    
    def _check_chinroutou_structure(self, structure: HandStructure) -> bool:
        """清老頭: 数牌の1・9のみ、刻子のみ"""
        if not structure.is_all_koutsu():
            return False
        
        for koutsu in structure.koutsu:
            tile = koutsu[0]
            if tile.is_honor() or not tile.is_terminal():
                return False
        
        # 雀頭もチェック
        if structure.jantou:
            jantou_tile = structure.jantou[0]
            if jantou_tile.is_honor() or not jantou_tile.is_terminal():
                return False
        
        return True
    
    def _check_ryuuiisou_structure(self, flat_hand: List[Tile]) -> bool:
        """緑一色: 索子の23468と發のみ"""
        green_tiles = {
            (TileType.SOUZU, 2),
            (TileType.SOUZU, 3),
            (TileType.SOUZU, 4),
            (TileType.SOUZU, 6),
            (TileType.SOUZU, 8),
            (TileType.JIHAI, 6),  # 發
        }
        
        for tile in flat_hand:
            if (tile.tile_type, tile.number) not in green_tiles:
                return False
        
        return True
    
    def _check_chuuren_structure(self, flat_hand: List[Tile], structure: HandStructure) -> bool:
        """九蓮宝燈: 清一色で1112345678999+1枚"""
        if not structure.is_closed:
            return False
        
        # 清一色チェック
        if not self._check_chinitsu(flat_hand):
            return False
        
        # スート取得
        suit = flat_hand[0].tile_type
        if suit == TileType.JIHAI:
            return False
        
        # 1112345678999のパターンチェック
        tile_counts = [0] * 9
        for tile in flat_hand:
            if tile.tile_type == suit:
                tile_counts[tile.number - 1] += 1
        
        # 三麻の場合、萬子は2-8
        if suit == TileType.MANZU:
            expected = [0, 3, 1, 1, 1, 1, 1, 3, 0]  # 2と8が3枚、他が1枚
            # 実際には2が3枚で8が3枚、3-7が1枚ずつ、+1枚追加
            # 簡易判定: とりあえずfalse
            return False
        else:
            # 筒子・索子: 1が3枚、9が3枚、2-8が1枚ずつ、+1枚追加
            expected = [3, 1, 1, 1, 1, 1, 1, 1, 3]
            # 14枚なので、どこかに+1
            total = sum(tile_counts)
            if total != 14:
                return False
            
            # 基本パターンからの差分が1枚のみ
            diffs = [tile_counts[i] - expected[i] for i in range(9)]
            return diffs.count(1) == 1 and diffs.count(0) == 8


if __name__ == "__main__":
    # テスト
    print("=== 役判定テスト ===")
    
    evaluator = YakuEvaluator()
    
    # タンヤオ手
    from .tile import Tile
    hand = [
        Tile.from_string(s) for s in 
        ["2m", "3m", "4m", "5m", "6m", "7m", "2p", "3p", "4p", "5s", "6s", "7s", "8s", "8s"]
    ]
    
    print("手牌:", [t.to_string() for t in hand])
    
    from .game_state import GameState, Player
    game = GameState.new_game(["テスト", "AI1", "AI2"])
    player = game.players[0]
    
    result = evaluator.evaluate(
        hand=hand,
        winning_tile=hand[-1],
        player=player,
        game_state=game,
        is_tsumo=True,
        is_riichi=False
    )
    
    if result:
        print(result.to_string())
    else:
        print("役なし")

