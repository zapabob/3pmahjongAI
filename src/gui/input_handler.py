"""
Input handler for Pygame GUI.
Handles mouse and keyboard input for Mahjong game.
"""

import sys
import os
from typing import Optional, Tuple, List
from enum import Enum

# Add parent directory to path for imports
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from core.tile import Tile
from core.game_state import GameState, Player

try:
    import pygame
    PYGAME_AVAILABLE = True
except ImportError:
    PYGAME_AVAILABLE = False


class InputAction(Enum):
    """Types of input actions."""
    NONE = 0
    SELECT_TILE = 1
    DISCARD = 2
    RIICHI = 3
    PON = 4
    CHII = 5
    KAN = 6
    RON = 7
    TSUMO = 8
    PASS = 9
    UNDO = 10
    QUIT = 11
    KITA_EXTRACT = 12  # 北抜き


class InputHandler:
    """
    Handles user input for the Mahjong game.
    
    Features:
    - Mouse tile selection
    - Button clicks
    - Keyboard shortcuts
    - Undo support
    """
    
    def __init__(self, renderer):
        """
        Initialize input handler.
        
        Args:
            renderer: MahjongRenderer instance
        """
        if not PYGAME_AVAILABLE:
            raise ImportError("pygame is required for input handling")
        
        self.renderer = renderer
        self.selected_tile_index = None
        self.last_action = InputAction.NONE
        
        # Button definitions (position, size, action)
        self.buttons = self._create_buttons()
        
        # Keyboard shortcuts
        self.shortcuts = {
            pygame.K_SPACE: InputAction.DISCARD,
            pygame.K_r: InputAction.RIICHI,
            pygame.K_p: InputAction.PON,
            pygame.K_c: InputAction.CHII,
            pygame.K_k: InputAction.KAN,
            pygame.K_t: InputAction.TSUMO,
            pygame.K_n: InputAction.RON,
            pygame.K_x: InputAction.PASS,
            pygame.K_z: InputAction.UNDO,
            pygame.K_ESCAPE: InputAction.QUIT,
            pygame.K_b: InputAction.KITA_EXTRACT,  # B for 北抜き
        }
    
    def _create_buttons(self) -> List[dict]:
        """Create button definitions."""
        button_x = self.renderer.width - 220
        button_y = self.renderer.height - 300
        button_width = 200
        button_height = 40
        button_spacing = 10
        
        button_actions = [
            ("ツモ", InputAction.TSUMO),
            ("リーチ", InputAction.RIICHI),
            ("北抜き", InputAction.KITA_EXTRACT),
            ("ポン", InputAction.PON),
            ("チー", InputAction.CHII),
            ("カン", InputAction.KAN),
            ("パス", InputAction.PASS),
        ]
        
        buttons = []
        for i, (label, action) in enumerate(button_actions):
            y = button_y + i * (button_height + button_spacing)
            buttons.append({
                'rect': pygame.Rect(button_x, y, button_width, button_height),
                'label': label,
                'action': action,
            })
        
        return buttons
    
    def handle_events(self, player: Player, game_state: GameState) -> Tuple[InputAction, Optional[any]]:
        """
        Handle all pygame events.
        
        Args:
            player: Current player
            game_state: Game state
        
        Returns:
            (InputAction, data) tuple
            data can be tile index, tile object, etc.
        """
        for event in pygame.event.get():
            # Window close
            if event.type == pygame.QUIT:
                return (InputAction.QUIT, None)
            
            # Mouse button
            elif event.type == pygame.MOUSEBUTTONDOWN:
                if event.button == 1:  # Left click
                    action, data = self._handle_mouse_click(event.pos, player, game_state)
                    if action != InputAction.NONE:
                        return (action, data)
            
            # Keyboard
            elif event.type == pygame.KEYDOWN:
                action = self._handle_keyboard(event.key)
                if action != InputAction.NONE:
                    return (action, None)
        
        return (InputAction.NONE, None)
    
    def _handle_mouse_click(
        self,
        pos: Tuple[int, int],
        player: Player,
        game_state: GameState
    ) -> Tuple[InputAction, Optional[any]]:
        """
        Handle mouse click.
        
        Args:
            pos: Mouse position
            player: Current player
            game_state: Game state
        
        Returns:
            (InputAction, data) tuple
        """
        # Check button clicks
        for button in self.buttons:
            if button['rect'].collidepoint(pos):
                return (button['action'], None)
        
        # Check tile clicks
        tile_index = self.renderer.get_tile_at_position(pos, player)
        if tile_index is not None:
            # Toggle selection
            if self.selected_tile_index == tile_index:
                # Double click or confirm discard
                tile = player.hand[tile_index]
                self.selected_tile_index = None
                return (InputAction.DISCARD, tile)
            else:
                # Select tile
                self.selected_tile_index = tile_index
                self.renderer.selected_tile_index = tile_index
                return (InputAction.SELECT_TILE, tile_index)
        
        return (InputAction.NONE, None)
    
    def _handle_keyboard(self, key: int) -> InputAction:
        """
        Handle keyboard input.
        
        Args:
            key: Pygame key code
        
        Returns:
            InputAction
        """
        return self.shortcuts.get(key, InputAction.NONE)
    
    def get_selected_tile(self, player: Player) -> Optional[Tile]:
        """
        Get currently selected tile.
        
        Args:
            player: Current player
        
        Returns:
            Selected tile or None
        """
        if self.selected_tile_index is not None and 0 <= self.selected_tile_index < len(player.hand):
            return player.hand[self.selected_tile_index]
        return None
    
    def clear_selection(self):
        """Clear tile selection."""
        self.selected_tile_index = None
        self.renderer.selected_tile_index = None
    
    def get_mouse_hover(self) -> Tuple[int, int]:
        """Get current mouse position."""
        return pygame.mouse.get_pos()
    
    def handle_call_window_events(self, renderer) -> Tuple[InputAction, Optional[any]]:
        """
        鳴き受付ウィンドウのイベント処理。
        
        Args:
            renderer: MahjongRenderer（call_buttonsを持つ）
        
        Returns:
            (InputAction, data) tuple
        """
        for event in pygame.event.get():
            # Window close
            if event.type == pygame.QUIT:
                return (InputAction.QUIT, None)
            
            # Mouse button
            elif event.type == pygame.MOUSEBUTTONDOWN:
                if event.button == 1:  # Left click
                    # Check call window buttons
                    for btn_rect, action in renderer.call_buttons:
                        if btn_rect.collidepoint(event.pos):
                            return (action, None)
            
            # Keyboard shortcuts
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_r:
                    return (InputAction.RON, None)
                elif event.key == pygame.K_p:
                    return (InputAction.PON, None)
                elif event.key == pygame.K_c:
                    return (InputAction.CHII, None)
                elif event.key == pygame.K_k:
                    return (InputAction.KAN, None)
                elif event.key == pygame.K_x or event.key == pygame.K_ESCAPE:
                    return (InputAction.PASS, None)
        
        return (InputAction.NONE, None)


if __name__ == "__main__":
    # テスト
    print("=== 入力ハンドラーテスト ===")
    
    if PYGAME_AVAILABLE:
        from core.game_state import GameState
        from .renderer import MahjongRenderer
        
        # ゲーム作成
        game = GameState.new_game(["プレイヤー", "AI1", "AI2"])
        
        # レンダラーと入力ハンドラー作成
        renderer = MahjongRenderer()
        input_handler = InputHandler(renderer)
        
        # テストループ
        running = True
        while running:
            player = game.players[0]
            
            # Handle input
            action, data = input_handler.handle_events(player, game)
            
            if action == InputAction.QUIT:
                running = False
            elif action == InputAction.SELECT_TILE:
                print(f"Tile {data} selected")
            elif action == InputAction.DISCARD:
                print(f"Discard: {data.to_string()}")
            elif action == InputAction.RIICHI:
                print("Riichi!")
            elif action != InputAction.NONE:
                print(f"Action: {action.name}")
            
            # Render
            renderer.render(game, controlled_player_id=0)
        
        renderer.close()
    else:
        print("pygame not available")

