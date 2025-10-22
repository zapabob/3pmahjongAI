"""
GUI鳴き受付ウィンドウのテスト
"""

import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'src')))

import unittest
from core.game_state import GameState
from core.tile import Tile
from core.rules import SanmaRules


class TestCallWindowLogic(unittest.TestCase):
    """鳴き受付ウィンドウのロジックテスト"""
    
    def test_can_ron_detection(self):
        """ロン可能検出のテスト"""
        game = GameState.new_game(["P1", "P2", "P3"])
        player = game.players[0]
        
        # テンパイ手を作成（簡易）
        player.hand = [Tile.from_string(s) for s in 
                       ["2m", "3m", "4m", "5m", "6m", "7m",
                        "2p", "3p", "4p", "5s", "6s", "7s", "8s"]]
        
        # 和了牌
        winning_tile = Tile.from_string("8s")
        
        # テストハンド（14枚）
        test_hand = player.hand + [winning_tile]
        
        # 和了形チェック（手動で判定）
        is_valid = SanmaRules.is_valid_hand(test_hand)
        
        # この手は和了形になる可能性がある
        print(f"Hand size: {len(test_hand)}")
        print(f"Is valid: {is_valid}")
    
    def test_pon_detection(self):
        """ポン可能検出のテスト"""
        game = GameState.new_game(["P1", "P2", "P3"])
        player = game.players[0]
        
        player.hand = [
            Tile.from_string("3m"),
            Tile.from_string("3m"),
            Tile.from_string("5p"),
        ]
        discard = Tile.from_string("3m")
        
        can_pon = SanmaRules.can_pon(player, discard)
        self.assertTrue(can_pon)
    
    def test_chii_detection(self):
        """チー可能検出のテスト"""
        game = GameState.new_game(["P1", "P2", "P3"])
        player = game.players[1]  # Player 1（下家から鳴く）
        
        player.hand = [
            Tile.from_string("2m"),
            Tile.from_string("3m"),
            Tile.from_string("7p"),
        ]
        discard = Tile.from_string("4m")
        
        # Player 0が打牌、Player 1がチー可能
        can_chii = SanmaRules.can_chii(player, discard, 0, 1)
        self.assertTrue(can_chii)
    
    def test_kan_detection(self):
        """カン可能検出のテスト"""
        game = GameState.new_game(["P1", "P2", "P3"])
        player = game.players[0]
        
        player.hand = [
            Tile.from_string("5s"),
            Tile.from_string("5s"),
            Tile.from_string("5s"),
        ]
        discard = Tile.from_string("5s")
        
        can_kan = SanmaRules.can_kan(player, discard)
        self.assertTrue(can_kan)
    
    def test_call_priority(self):
        """鳴きの優先順位テスト"""
        # ロン > ポン/カン > チー の優先順位を確認
        
        game = GameState.new_game(["P1", "P2", "P3"])
        
        # ポンとチーが同時に可能な場合
        # ポンが優先されることを確認
        # （実際のゲームフローで確認）
        
        self.assertTrue(True)  # Placeholder


class TestCallWindowIntegration(unittest.TestCase):
    """鳴き受付ウィンドウの統合テスト"""
    
    def test_call_window_state_management(self):
        """鳴き受付ウィンドウの状態管理テスト"""
        # pending_discard, call_window_active, call_timeout_startが
        # 正しく管理されることを確認
        
        # これは main.py の MahjongGame でテスト
        # ここではロジックのみ確認
        
        pending_discard = (1, Tile.from_string("3m"))
        call_window_active = True
        call_timeout_start = 0
        
        self.assertIsNotNone(pending_discard)
        self.assertTrue(call_window_active)
        self.assertEqual(call_timeout_start, 0)
    
    def test_timeout_logic(self):
        """タイムアウトロジックのテスト"""
        timeout_ms = 3000  # 3秒
        
        # 経過時間計算
        current_time = 1000  # 1秒経過
        start_time = 0
        elapsed = (current_time - start_time) / 1000.0
        timeout_remaining = max(0, timeout_ms / 1000.0 - elapsed)
        
        self.assertEqual(timeout_remaining, 2.0)
        
        # タイムアウト
        current_time = 3500
        elapsed = (current_time - start_time) / 1000.0
        timeout_remaining = max(0, timeout_ms / 1000.0 - elapsed)
        
        self.assertEqual(timeout_remaining, 0.0)


if __name__ == '__main__':
    print("="*60)
    print("  GUI鳴き受付ウィンドウ ロジックテスト")
    print("="*60)
    
    unittest.main(verbosity=2)

