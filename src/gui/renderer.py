"""
Pygame rendering engine for 3-player Mahjong.
"""

import sys
import os
from typing import Tuple, Optional

# Add parent directory to path for imports
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from core.tile import Tile
from core.game_state import GameState, Player

try:
    import pygame
    pygame.init()
    PYGAME_AVAILABLE = True
except ImportError:
    PYGAME_AVAILABLE = False
    print("Warning: pygame not available. GUI disabled.")


class Colors:
    """Color palette for the game."""
    BACKGROUND = (34, 139, 34)  # Dark green (mahjong table)
    TILE_FACE = (240, 240, 220)  # Off-white
    TILE_BACK = (100, 150, 100)  # Dark green
    TILE_BORDER = (50, 50, 50)  # Dark gray
    TEXT_BLACK = (0, 0, 0)
    TEXT_RED = (200, 50, 50)
    TEXT_WHITE = (255, 255, 255)
    TEXT_GOLD = (255, 215, 0)
    BUTTON_BG = (100, 100, 100)
    BUTTON_HOVER = (150, 150, 150)
    BUTTON_ACTIVE = (80, 180, 80)
    HIGHLIGHT = (255, 255, 100)
    DORA_HIGHLIGHT = (255, 200, 100)


class MahjongRenderer:
    """
    Renders the Mahjong game using Pygame.
    
    Layout:
    - Top: Opponent 1
    - Left: Opponent 2
    - Bottom: Player (human/AI being controlled)
    - Center: Discards, dora, game info
    - Right: Buttons and info panel
    """
    
    def __init__(self, width: int = 1280, height: int = 720):
        """
        Initialize renderer.
        
        Args:
            width: Window width
            height: Window height
        """
        if not PYGAME_AVAILABLE:
            raise ImportError("pygame is required for GUI")
        
        self.width = width
        self.height = height
        
        # Create window
        self.screen = pygame.display.set_mode((width, height))
        pygame.display.set_caption("🀄 3人麻雀 (Sanma Mahjong)")
        
        # Fonts - 日本語対応フォント
        # WindowsのシステムフォントからUTF-8対応のものを選択
        japanese_fonts = ['msgothic', 'meiryo', 'yugothic', 'notosansjp', 'notosanscjkjp']
        font_name = None
        
        # 利用可能な日本語フォントを探す
        available_fonts = pygame.font.get_fonts()
        for jp_font in japanese_fonts:
            if jp_font in available_fonts:
                font_name = jp_font
                break
        
        # フォント作成（日本語対応）
        if font_name:
            print(f"Using font: {font_name}")
            self.font_large = pygame.font.SysFont(font_name, 48)
            self.font_medium = pygame.font.SysFont(font_name, 36)
            self.font_small = pygame.font.SysFont(font_name, 24)
        else:
            # フォールバック: システムデフォルト
            print("Using default system font")
            self.font_large = pygame.font.SysFont(None, 48)
            self.font_medium = pygame.font.SysFont(None, 36)
            self.font_small = pygame.font.SysFont(None, 24)
        
        # Tile dimensions
        self.tile_width = 40
        self.tile_height = 55
        self.tile_small_width = 30
        self.tile_small_height = 40
        
        # Selected tile
        self.selected_tile_index = None
        
        # Clock for FPS
        self.clock = pygame.time.Clock()
        
        # Call window state
        self.call_buttons = []  # List of (rect, action) for click detection
        
        # Round notification
        self.round_notification = None  # (round_name, timestamp)
        self.round_notification_duration = 3000  # 3 seconds
        self.previous_round = None  # Track round changes
    
    def render(self, game_state: GameState, controlled_player_id: int = 0):
        """
        Render the complete game state.
        
        Args:
            game_state: Current game state
            controlled_player_id: ID of player being controlled (human/focused AI)
        """
        # Check for round change
        current_round = game_state.get_round_name()
        if self.previous_round and current_round != self.previous_round:
            # New round started!
            self.round_notification = (current_round, pygame.time.get_ticks())
        self.previous_round = current_round
        
        # Clear screen
        self.screen.fill(Colors.BACKGROUND)
        
        # Render components
        self._render_players(game_state, controlled_player_id)
        self._render_center_area(game_state)
        self._render_info_panel(game_state, controlled_player_id)
        self._render_buttons(game_state, controlled_player_id)
        
        # Render round notification if active
        self._render_round_notification()
        
        # Update display
        pygame.display.flip()
        self.clock.tick(60)  # 60 FPS
    
    def _render_players(self, game_state: GameState, controlled_player_id: int):
        """Render all players' hands and discards."""
        # Bottom: Controlled player (detailed view)
        player = game_state.players[controlled_player_id]
        self._render_player_hand(player, self.width // 2, self.height - 100, large=True)
        self._render_player_discards(player, self.width // 2, self.height - 200, small=True)
        
        # Top: Opponent 1
        opp1_id = (controlled_player_id + 1) % 3
        opp1 = game_state.players[opp1_id]
        self._render_opponent_hand(opp1, self.width // 2, 80)
        self._render_player_discards(opp1, self.width // 2, 150, small=True)
        
        # Left: Opponent 2
        opp2_id = (controlled_player_id + 2) % 3
        opp2 = game_state.players[opp2_id]
        self._render_opponent_hand_vertical(opp2, 80, self.height // 2)
        self._render_player_discards_vertical(opp2, 150, self.height // 2, small=True)
    
    def _render_player_hand(self, player: Player, center_x: int, center_y: int, large: bool = True):
        """Render player's hand (detailed, face-up)."""
        hand = sorted(player.hand)
        num_tiles = len(hand)
        
        width = self.tile_width if large else self.tile_small_width
        height = self.tile_height if large else self.tile_small_height
        
        # メルド（鳴き牌）を先に描画
        melds_width = 0
        if player.melds:
            melds_width = self._render_melds(player, center_x - 300, center_y, large)
        
        if num_tiles == 0:
            return
        
        # Calculate starting position (メルド分を考慮)
        total_width = num_tiles * width + (num_tiles - 1) * 2
        start_x = center_x - total_width // 2 + melds_width
        
        # Draw tiles
        for i, tile in enumerate(hand):
            x = start_x + i * (width + 2)
            y = center_y
            
            # Highlight if selected
            if self.selected_tile_index == i:
                y -= 10
            
            self._draw_tile(tile, x, y, width, height, face_up=True)
        
        # Draw player name and info
        name_text = self.font_small.render(player.name, True, Colors.TEXT_WHITE)
        name_rect = name_text.get_rect(center=(center_x, center_y + height + 20))
        self.screen.blit(name_text, name_rect)
        
        # Points
        points_text = self.font_small.render(f"{player.points}点", True, Colors.TEXT_GOLD)
        points_rect = points_text.get_rect(center=(center_x, center_y + height + 40))
        self.screen.blit(points_text, points_rect)
        
        # Riichi indicator
        if player.is_riichi:
            riichi_text = self.font_small.render("リーチ", True, Colors.TEXT_RED)
            riichi_rect = riichi_text.get_rect(center=(center_x, center_y + height + 60))
            self.screen.blit(riichi_text, riichi_rect)
    
    def _render_opponent_hand(self, player: Player, center_x: int, center_y: int):
        """Render opponent's hand (face-down)."""
        num_tiles = len(player.hand)
        
        if num_tiles == 0:
            return
        
        width = self.tile_small_width
        height = self.tile_small_height
        
        # Calculate starting position
        total_width = num_tiles * width + (num_tiles - 1) * 2
        start_x = center_x - total_width // 2
        
        # Draw tiles (face-down)
        for i in range(num_tiles):
            x = start_x + i * (width + 2)
            y = center_y
            self._draw_tile_back(x, y, width, height)
        
        # Draw player name and info
        name_text = self.font_small.render(player.name, True, Colors.TEXT_WHITE)
        name_rect = name_text.get_rect(center=(center_x, center_y - 30))
        self.screen.blit(name_text, name_rect)
        
        points_text = self.font_small.render(f"{player.points}点", True, Colors.TEXT_GOLD)
        points_rect = points_text.get_rect(center=(center_x, center_y - 15))
        self.screen.blit(points_text, points_rect)
        
        # Riichi indicator
        if player.is_riichi:
            riichi_text = self.font_small.render("リーチ", True, Colors.TEXT_RED)
            riichi_rect = riichi_text.get_rect(center=(center_x, center_y))
            self.screen.blit(riichi_text, riichi_rect)
    
    def _render_opponent_hand_vertical(self, player: Player, center_x: int, center_y: int):
        """Render opponent's hand vertically (for side player)."""
        num_tiles = len(player.hand)
        
        if num_tiles == 0:
            return
        
        width = self.tile_small_height  # Rotated
        height = self.tile_small_width
        
        # Calculate starting position
        total_height = num_tiles * height + (num_tiles - 1) * 2
        start_y = center_y - total_height // 2
        
        # Draw tiles (face-down, rotated)
        for i in range(num_tiles):
            x = center_x
            y = start_y + i * (height + 2)
            self._draw_tile_back(x, y, width, height)
        
        # Draw player name
        name_text = self.font_small.render(player.name, True, Colors.TEXT_WHITE)
        name_text = pygame.transform.rotate(name_text, 90)
        name_rect = name_text.get_rect(center=(center_x - 40, center_y))
        self.screen.blit(name_text, name_rect)
        
        # Riichi indicator
        if player.is_riichi:
            riichi_text = self.font_small.render("リーチ", True, Colors.TEXT_RED)
            riichi_text = pygame.transform.rotate(riichi_text, 90)
            riichi_rect = riichi_text.get_rect(center=(center_x - 60, center_y))
            self.screen.blit(riichi_text, riichi_rect)
    
    def _render_player_discards(self, player: Player, center_x: int, center_y: int, small: bool = True):
        """Render player's discards."""
        if not player.discards:
            return
        
        width = self.tile_small_width if small else self.tile_width
        height = self.tile_small_height if small else self.tile_height
        
        # Arrange in rows
        max_per_row = 10
        
        for i, tile in enumerate(player.discards):
            row = i // max_per_row
            col = i % max_per_row
            
            x = center_x - (max_per_row * width) // 2 + col * width
            y = center_y + row * height
            
            self._draw_tile(tile, x, y, width - 2, height - 2, face_up=True)
    
    def _render_player_discards_vertical(self, player: Player, center_x: int, center_y: int, small: bool = True):
        """Render player's discards vertically (for side player)."""
        if not player.discards:
            return
        
        width = self.tile_small_width if small else self.tile_width
        height = self.tile_small_height if small else self.tile_height
        
        # Arrange in columns (vertical layout)
        max_per_col = 8
        
        for i, tile in enumerate(player.discards):
            col = i // max_per_col
            row = i % max_per_col
            
            x = center_x + col * width
            y = center_y - (max_per_col * height) // 2 + row * height
            
            self._draw_tile(tile, x, y, width - 2, height - 2, face_up=True)
    
    def _render_center_area(self, game_state: GameState):
        """Render center area (dora, game info)."""
        center_x = self.width // 2
        center_y = self.height // 2
        
        # Game round info
        round_text = self.font_large.render(
            game_state.get_round_name(),
            True,
            Colors.TEXT_WHITE
        )
        round_rect = round_text.get_rect(center=(center_x, center_y - 100))
        self.screen.blit(round_text, round_rect)
        
        # Honba
        if game_state.honba > 0:
            honba_text = self.font_medium.render(
                f"{game_state.honba}本場",
                True,
                Colors.TEXT_WHITE
            )
            honba_rect = honba_text.get_rect(center=(center_x, center_y - 60))
            self.screen.blit(honba_text, honba_rect)
        
        # Dora indicator
        if game_state.dora_indicators:
            dora_label = self.font_small.render("ドラ:", True, Colors.TEXT_WHITE)
            self.screen.blit(dora_label, (center_x - 80, center_y - 20))
            
            for i, dora_indicator in enumerate(game_state.dora_indicators):
                x = center_x - 40 + i * 45
                y = center_y - 20
                self._draw_tile(
                    dora_indicator,
                    x, y,
                    self.tile_small_width,
                    self.tile_small_height,
                    face_up=True,
                    highlight=True
                )
        
        # Wall remaining
        wall_text = self.font_small.render(
            f"山牌: {len(game_state.wall)}枚",
            True,
            Colors.TEXT_WHITE
        )
        wall_rect = wall_text.get_rect(center=(center_x, center_y + 40))
        self.screen.blit(wall_text, wall_rect)
    
    def _render_info_panel(self, game_state: GameState, controlled_player_id: int):
        """Render info panel on the right."""
        panel_x = self.width - 220
        panel_y = 20
        
        # Player rankings
        rankings = game_state.get_rankings()
        
        y_offset = panel_y
        title = self.font_medium.render("順位", True, Colors.TEXT_WHITE)
        self.screen.blit(title, (panel_x, y_offset))
        y_offset += 40
        
        for rank, player in rankings:
            color = Colors.TEXT_GOLD if player.player_id == controlled_player_id else Colors.TEXT_WHITE
            rank_text = self.font_small.render(
                f"{rank}位: {player.name}",
                True,
                color
            )
            self.screen.blit(rank_text, (panel_x, y_offset))
            y_offset += 25
            
            points_text = self.font_small.render(
                f"   {player.points}点",
                True,
                color
            )
            self.screen.blit(points_text, (panel_x, y_offset))
            y_offset += 30
    
    def _render_buttons(self, game_state: GameState, controlled_player_id: int):
        """Render action buttons."""
        button_x = self.width - 220
        button_y = self.height - 300
        button_width = 200
        button_height = 40
        button_spacing = 10
        
        buttons = [
            "ツモ",
            "リーチ",
            "北抜き",
            "ポン",
            "チー",
            "カン",
            "パス",
        ]
        
        for i, button_text in enumerate(buttons):
            y = button_y + i * (button_height + button_spacing)
            
            # Draw button background
            button_rect = pygame.Rect(button_x, y, button_width, button_height)
            pygame.draw.rect(self.screen, Colors.BUTTON_BG, button_rect)
            pygame.draw.rect(self.screen, Colors.TEXT_WHITE, button_rect, 2)
            
            # Draw button text
            text = self.font_small.render(button_text, True, Colors.TEXT_WHITE)
            text_rect = text.get_rect(center=button_rect.center)
            self.screen.blit(text, text_rect)
    
    def _draw_tile(
        self,
        tile: Tile,
        x: int,
        y: int,
        width: int,
        height: int,
        face_up: bool = True,
        highlight: bool = False
    ):
        """Draw a single tile."""
        # Tile background
        bg_color = Colors.TILE_FACE if face_up else Colors.TILE_BACK
        if highlight:
            bg_color = Colors.DORA_HIGHLIGHT
        
        # Red dora gets a special pink background
        if face_up and tile.is_red:
            bg_color = (255, 240, 240)  # Light pink background for red dora
        
        tile_rect = pygame.Rect(x, y, width, height)
        pygame.draw.rect(self.screen, bg_color, tile_rect)
        
        # Red dora gets a red border
        border_color = Colors.TEXT_RED if (face_up and tile.is_red) else Colors.TILE_BORDER
        pygame.draw.rect(self.screen, border_color, tile_rect, 3 if tile.is_red else 2)
        
        if face_up:
            # Draw tile notation (e.g., "3m", "5p")
            tile_str = tile.to_string()
            
            # Color for red dora - use bold red
            text_color = Colors.TEXT_RED if tile.is_red else Colors.TEXT_BLACK
            
            text = self.font_small.render(tile_str, True, text_color)
            text_rect = text.get_rect(center=tile_rect.center)
            self.screen.blit(text, text_rect)
            
            # Add "赤" label for red dora
            if tile.is_red:
                aka_text = self.font_small.render("赤", True, Colors.TEXT_RED)
                aka_rect = aka_text.get_rect(center=(tile_rect.centerx, tile_rect.top + 8))
                self.screen.blit(aka_text, aka_rect)
    
    def _draw_tile_back(self, x: int, y: int, width: int, height: int):
        """Draw tile back (face-down)."""
        tile_rect = pygame.Rect(x, y, width, height)
        pygame.draw.rect(self.screen, Colors.TILE_BACK, tile_rect)
        pygame.draw.rect(self.screen, Colors.TILE_BORDER, tile_rect, 2)
        
        # Draw pattern
        for i in range(3):
            for j in range(4):
                px = x + 5 + i * (width - 10) // 3
                py = y + 5 + j * (height - 10) // 4
                pygame.draw.circle(self.screen, Colors.TILE_BORDER, (px, py), 2)
    
    def _render_melds(self, player: Player, x: int, y: int, large: bool = True) -> int:
        """
        鳴き牌（メルド）を描画。
        
        Args:
            player: プレイヤー
            x: 開始X座標
            y: Y座標
            large: 大きい牌サイズか
        
        Returns:
            描画した合計幅
        """
        if not player.melds:
            return 0
        
        try:
            from core.meld import MeldType
        except ImportError:
            return 0
        
        width = self.tile_width if large else self.tile_small_width
        height = self.tile_height if large else self.tile_small_height
        
        current_x = x
        total_width = 0
        
        for meld in player.melds:
            meld_width = 0
            
            # メルドタイプに応じて描画
            if meld.meld_type == MeldType.PON:
                # ポン: 3枚横並び、鳴いた牌を90度回転
                for i, tile in enumerate(meld.tiles):
                    tile_x = current_x + i * (width + 2)
                    # 鳴いた牌（called_tile）を横向きに
                    is_called = (meld.called_tile and tile == meld.called_tile and i == 0)
                    self._draw_tile(tile, tile_x, y, width, height, face_up=True)
                    if is_called:
                        # 簡易的に色で区別
                        pygame.draw.rect(
                            self.screen, 
                            Colors.HIGHLIGHT, 
                            pygame.Rect(tile_x, y, width, height), 
                            3
                        )
                meld_width = 3 * width + 2 * 2
            
            elif meld.meld_type == MeldType.CHII:
                # チー: 3枚横並び
                sorted_tiles = sorted(meld.tiles, key=lambda t: t.number)
                for i, tile in enumerate(sorted_tiles):
                    tile_x = current_x + i * (width + 2)
                    self._draw_tile(tile, tile_x, y, width, height, face_up=True)
                    # 鳴いた牌をハイライト
                    if meld.called_tile and tile == meld.called_tile:
                        pygame.draw.rect(
                            self.screen,
                            Colors.HIGHLIGHT,
                            pygame.Rect(tile_x, y, width, height),
                            3
                        )
                meld_width = 3 * width + 2 * 2
            
            elif meld.meld_type in [MeldType.ANKAN, MeldType.DAIMINKAN, MeldType.KAKAN]:
                # カン: 4枚（暗槓は両端を伏せる）
                for i, tile in enumerate(meld.tiles):
                    tile_x = current_x + i * (width + 2)
                    # 暗槓は1枚目と4枚目を伏せる
                    face_up = meld.meld_type != MeldType.ANKAN or i in [1, 2]
                    if face_up:
                        self._draw_tile(tile, tile_x, y, width, height, face_up=True)
                    else:
                        self._draw_tile_back(tile_x, y, width, height)
                meld_width = 4 * width + 3 * 2
            
            current_x += meld_width + 10
            total_width += meld_width + 10
        
        return total_width
    
    def get_tile_at_position(self, pos: Tuple[int, int], player: Player) -> Optional[int]:
        """
        Get tile index at mouse position.
        
        Args:
            pos: Mouse position (x, y)
            player: Player whose hand to check
        
        Returns:
            Tile index if found, None otherwise
        """
        mx, my = pos
        
        # Calculate hand position (same as render logic)
        center_x = self.width // 2
        center_y = self.height - 100
        
        num_tiles = len(player.hand)
        if num_tiles == 0:
            return None
        
        total_width = num_tiles * self.tile_width + (num_tiles - 1) * 2
        start_x = center_x - total_width // 2
        
        # Check each tile
        for i in range(num_tiles):
            x = start_x + i * (self.tile_width + 2)
            y = center_y
            
            # Adjust for selected tile
            if self.selected_tile_index == i:
                y -= 10
            
            tile_rect = pygame.Rect(x, y, self.tile_width, self.tile_height)
            if tile_rect.collidepoint(mx, my):
                return i
        
        return None
    
    def render_call_window(
        self,
        game_state: GameState,
        player_id: int,
        last_discard: Tuple[int, 'Tile'],
        timeout_remaining: float
    ):
        """
        鳴き受付ウィンドウを描画。
        
        Args:
            game_state: ゲーム状態
            player_id: 判断するプレイヤーID
            last_discard: (discarding_player_id, discard_tile)
            timeout_remaining: 残り時間（秒）
        """
        from core.rules import SanmaRules
        from gui.input_handler import InputAction
        
        discarding_player_id, discard = last_discard
        player = game_state.players[player_id]
        
        # ウィンドウ背景（半透明）
        window_width = 400
        window_height = 350
        window_x = self.width // 2 - window_width // 2
        window_y = self.height // 2 - window_height // 2
        
        # 背景の半透明矩形
        s = pygame.Surface((window_width, window_height))
        s.set_alpha(240)
        s.fill((40, 40, 40))
        self.screen.blit(s, (window_x, window_y))
        
        # 枠線
        window_rect = pygame.Rect(window_x, window_y, window_width, window_height)
        pygame.draw.rect(self.screen, Colors.TEXT_GOLD, window_rect, 4)
        
        # タイトル
        title = self.font_large.render("鳴きますか？", True, Colors.TEXT_GOLD)
        title_rect = title.get_rect(center=(self.width // 2, window_y + 40))
        self.screen.blit(title, title_rect)
        
        # 捨て牌表示
        discard_text = self.font_medium.render(
            f"捨て牌: {discard.to_display_string()}",
            True, Colors.TEXT_WHITE
        )
        discard_rect = discard_text.get_rect(center=(self.width // 2, window_y + 80))
        self.screen.blit(discard_text, discard_rect)
        
        # タイムアウト表示
        timeout_text = self.font_small.render(
            f"残り時間: {timeout_remaining:.1f}秒",
            True, Colors.TEXT_RED if timeout_remaining < 1.0 else Colors.TEXT_WHITE
        )
        timeout_rect = timeout_text.get_rect(center=(self.width // 2, window_y + 110))
        self.screen.blit(timeout_text, timeout_rect)
        
        # ボタン配置
        button_y = window_y + 150
        button_width = 300
        button_height = 45
        button_spacing = 10
        button_x = self.width // 2 - button_width // 2
        
        # クリアボタンリスト
        self.call_buttons = []
        
        buttons_to_show = []
        
        # ロン判定
        if SanmaRules.can_ron(player, discard):
            buttons_to_show.append(('ロン', InputAction.RON, Colors.BUTTON_ACTIVE))
        
        # ポン判定
        if SanmaRules.can_pon(player, discard):
            buttons_to_show.append(('ポン', InputAction.PON, Colors.BUTTON_ACTIVE))
        
        # チー判定（下家のみ）
        if (discarding_player_id + 1) % 3 == player_id:
            if SanmaRules.can_chii(player, discard, discarding_player_id, player_id):
                buttons_to_show.append(('チー', InputAction.CHII, Colors.BUTTON_ACTIVE))
        
        # カン判定
        if SanmaRules.can_kan(player, discard):
            buttons_to_show.append(('カン', InputAction.KAN, Colors.BUTTON_ACTIVE))
        
        # パスは常に表示
        buttons_to_show.append(('パス', InputAction.PASS, Colors.BUTTON_BG))
        
        # ボタン描画
        for i, (label, action, color) in enumerate(buttons_to_show):
            btn_y = button_y + i * (button_height + button_spacing)
            btn_rect = pygame.Rect(button_x, btn_y, button_width, button_height)
            
            # マウスホバー検出
            mouse_pos = pygame.mouse.get_pos()
            is_hover = btn_rect.collidepoint(mouse_pos)
            
            # ボタン背景（ホバー時は明るく）
            bg_color = Colors.BUTTON_HOVER if is_hover else color
            pygame.draw.rect(self.screen, bg_color, btn_rect)
            pygame.draw.rect(self.screen, Colors.TEXT_WHITE, btn_rect, 3)
            
            # ボタンテキスト
            text_color = Colors.TEXT_BLACK if color == Colors.BUTTON_ACTIVE else Colors.TEXT_WHITE
            text = self.font_medium.render(label, True, text_color)
            text_rect = text.get_rect(center=btn_rect.center)
            self.screen.blit(text, text_rect)
            
            # ショートカットキー表示
            shortcut_map = {
                InputAction.RON: 'R',
                InputAction.PON: 'P',
                InputAction.CHII: 'C',
                InputAction.KAN: 'K',
                InputAction.PASS: 'X'
            }
            if action in shortcut_map:
                shortcut = self.font_small.render(
                    f"[{shortcut_map[action]}]",
                    True, Colors.TEXT_WHITE
                )
                shortcut_rect = shortcut.get_rect(right=btn_rect.right - 10, centery=btn_rect.centery)
                self.screen.blit(shortcut, shortcut_rect)
            
            # クリック検出用に保存
            self.call_buttons.append((btn_rect, action))
    
    def _render_round_notification(self):
        """Render round change notification."""
        if not self.round_notification:
            return
        
        round_name, start_time = self.round_notification
        current_time = pygame.time.get_ticks()
        elapsed = current_time - start_time
        
        # Check if notification should still be displayed
        if elapsed > self.round_notification_duration:
            self.round_notification = None
            return
        
        # Calculate fade effect
        fade_progress = elapsed / self.round_notification_duration
        alpha = int(255 * (1.0 - fade_progress))
        
        # Create semi-transparent overlay
        overlay = pygame.Surface((self.width, self.height))
        overlay.set_alpha(min(alpha, 180))
        overlay.fill((0, 0, 0))
        self.screen.blit(overlay, (0, 0))
        
        # Draw notification text
        notification_text = f"【 {round_name} 】"
        text = self.font_large.render(notification_text, True, Colors.TEXT_GOLD)
        text_rect = text.get_rect(center=(self.width // 2, self.height // 2 - 50))
        self.screen.blit(text, text_rect)
        
        # Additional info
        info_text = "開始"
        info = self.font_medium.render(info_text, True, Colors.TEXT_WHITE)
        info_rect = info.get_rect(center=(self.width // 2, self.height // 2 + 20))
        self.screen.blit(info, info_rect)
    
    def close(self):
        """Close the renderer."""
        pygame.quit()


if __name__ == "__main__":
    # テスト
    print("=== レンダラーテスト ===")
    
    if PYGAME_AVAILABLE:
        from core.game_state import GameState
        
        # ゲーム作成
        game = GameState.new_game(["プレイヤー", "AI1", "AI2"])
        
        # レンダラー作成
        renderer = MahjongRenderer()
        
        # 描画ループ
        running = True
        while running:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False
                elif event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_ESCAPE:
                        running = False
            
            renderer.render(game, controlled_player_id=0)
        
        renderer.close()
    else:
        print("pygame not available")

