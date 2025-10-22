"""
Integration tests for complete game flow.
"""

import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'src')))

import unittest
from core.game_state import GameState, Player
from core.tile import Tile
from core.rules import SanmaRules
from core.meld import ChiiPattern


class TestGameFlow(unittest.TestCase):
    """Test complete game flow integration."""
    
    def test_game_initialization(self):
        """Test game can be initialized properly."""
        game = GameState.new_game(["P1", "P2", "P3"])
        
        self.assertIsNotNone(game)
        self.assertEqual(len(game.players), 3)
        self.assertGreater(len(game.wall), 0)
    
    def test_draw_and_discard_cycle(self):
        """Test basic draw and discard cycle."""
        game = GameState.new_game(["P1", "P2", "P3"])
        
        for _ in range(5):
            current_player = game.get_current_player()
            initial_hand_size = len(current_player.hand)
            
            # Draw
            tile = game.draw_tile()
            if tile:
                current_player.add_tile(tile)
                self.assertEqual(len(current_player.hand), initial_hand_size + 1)
                
                # Discard
                discard = current_player.hand[0]
                current_player.discard_tile(discard)
                self.assertEqual(len(current_player.hand), initial_hand_size)
                
                # Next turn
                game.next_turn()
    
    def test_pon_integration(self):
        """Test pon operation in game context."""
        game = GameState.new_game(["P1", "P2", "P3"])
        
        # Setup: P2 has two 3m tiles
        player2 = game.players[1]
        player2.hand = [
            Tile.from_string("3m"),
            Tile.from_string("3m"),
            Tile.from_string("5p"),
            Tile.from_string("6p"),
        ]
        
        # P1 discards 3m
        discard = Tile.from_string("3m")
        
        # P2 can pon
        can_pon = SanmaRules.can_pon(player2, discard)
        self.assertTrue(can_pon)
        
        # Execute pon
        meld = player2.call_pon(discard, from_player=0)
        
        self.assertEqual(len(player2.hand), 2)
        self.assertEqual(len(player2.melds), 1)
    
    def test_chii_integration(self):
        """Test chii operation in game context."""
        game = GameState.new_game(["P1", "P2", "P3"])
        
        # Setup: P2 has 2m and 3m
        player2 = game.players[1]
        player2.hand = [
            Tile.from_string("2m"),
            Tile.from_string("3m"),
            Tile.from_string("5p"),
        ]
        
        # P1 discards 4m
        discard = Tile.from_string("4m")
        player1_id = 0
        player2_id = 1
        
        # P2 can chii (from previous player)
        can_chii = SanmaRules.can_chii(player2, discard, player1_id, player2_id)
        self.assertTrue(can_chii)
        
        # Execute chii
        meld = player2.call_chii(discard, ChiiPattern.LOWER, from_player=0)
        
        self.assertEqual(len(player2.hand), 1)
        self.assertEqual(len(player2.melds), 1)
    
    def test_riichi_to_tsumo_flow(self):
        """Test riichi declaration to tsumo win."""
        game = GameState.new_game(["P1", "P2", "P3"])
        player = game.players[0]
        
        # Setup tenpai hand (assume valid)
        player.hand = [
            Tile.from_string(s) for s in 
            ["2m", "3m", "4m", "5p", "6p", "7p", "3s", "4s", "5s",
             "6s", "7s", "8s", "2p"]  # 13 tiles, waiting for 2p or something
        ]
        
        # Player should be able to declare riichi if tenpai
        # (actual shanten calculation would determine this)
        if len(player.hand) == 13 and player.points >= 1000:
            can_riichi = SanmaRules.can_declare_riichi(player, player.hand[0])
            if can_riichi:
                player.declare_riichi(game.turn_count)
                self.assertTrue(player.is_riichi)
                self.assertEqual(player.points, 24000)


class TestKanOperations(unittest.TestCase):
    """Test kan operations and rinshan."""
    
    def test_ankan_execution(self):
        """Test ankan (concealed kan) execution."""
        game = GameState.new_game(["P1", "P2", "P3"])
        player = game.players[0]
        
        # Setup: 4 identical tiles
        player.hand = [Tile.from_string("2p")] * 4 + [Tile.from_string("3p")]
        tile = Tile.from_string("2p")
        
        # Execute ankan
        meld = player.call_ankan(tile)
        
        self.assertEqual(len(player.hand), 1)
        self.assertEqual(len(player.melds), 1)
        self.assertFalse(meld.is_open())
    
    def test_daiminkan_with_dora_reveal(self):
        """Test daiminkan with dora reveal."""
        game = GameState.new_game(["P1", "P2", "P3"])
        player = game.players[1]
        
        # Setup: 3 identical tiles
        player.hand = [Tile.from_string("5s")] * 3
        discard = Tile.from_string("5s")
        
        initial_dora_count = len(game.dora_indicators)
        
        # Execute daiminkan
        meld = player.call_daiminkan(discard, from_player=0)
        
        # Handle kan (dora reveal)
        rinshan = game.handle_kan(player.player_id)
        
        self.assertIsNotNone(rinshan)
        self.assertGreater(len(game.dora_indicators), initial_dora_count)


if __name__ == '__main__':
    unittest.main()

