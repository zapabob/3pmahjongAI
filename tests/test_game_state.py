"""
Unit tests for GameState module.
"""

import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'src')))

import unittest
from core.game_state import GameState, Player
from core.tile import Tile, TileType


class TestPlayer(unittest.TestCase):
    """Test cases for Player class."""
    
    def test_player_creation(self):
        """Test player creation."""
        player = Player(player_id=0, name="Test Player")
        self.assertEqual(player.player_id, 0)
        self.assertEqual(player.name, "Test Player")
        self.assertEqual(player.points, 25000)
        self.assertFalse(player.is_riichi)
        self.assertFalse(player.is_dealer)
    
    def test_player_add_tile(self):
        """Test adding tile to hand."""
        player = Player(player_id=0, name="Test")
        tile = Tile(TileType.MANZU, 3)
        
        player.add_tile(tile)
        self.assertEqual(len(player.hand), 1)
        self.assertIn(tile, player.hand)
    
    def test_player_remove_tile(self):
        """Test removing tile from hand."""
        player = Player(player_id=0, name="Test")
        tile = Tile(TileType.MANZU, 3)
        player.hand.append(tile)
        
        result = player.remove_tile(tile)
        self.assertTrue(result)
        self.assertEqual(len(player.hand), 0)
        
        # Try removing non-existent tile
        result2 = player.remove_tile(tile)
        self.assertFalse(result2)
    
    def test_player_discard_tile(self):
        """Test discarding tile."""
        player = Player(player_id=0, name="Test")
        tile = Tile(TileType.PINZU, 5)
        player.hand.append(tile)
        
        player.discard_tile(tile)
        self.assertEqual(len(player.hand), 0)
        self.assertEqual(len(player.discards), 1)
        self.assertIn(tile, player.discards)
    
    def test_player_declare_riichi(self):
        """Test riichi declaration."""
        player = Player(player_id=0, name="Test")
        player.points = 25000
        
        player.declare_riichi(turn=5)
        self.assertTrue(player.is_riichi)
        self.assertEqual(player.riichi_turn, 5)
        self.assertEqual(player.points, 24000)  # -1000 for riichi deposit


class TestGameState(unittest.TestCase):
    """Test cases for GameState class."""
    
    def test_game_creation(self):
        """Test game creation."""
        # Test with fixed dealer
        game = GameState.new_game(["Player1", "Player2", "Player3"], random_dealer=False)
        
        self.assertEqual(len(game.players), 3)
        self.assertEqual(game.players[0].name, "Player1")
        self.assertEqual(game.dealer, 0)
        self.assertEqual(game.round_wind, 1)  # East round
        self.assertEqual(game.round_number, 1)
        
        # Test with random dealer
        game_random = GameState.new_game(["Player1", "Player2", "Player3"], random_dealer=True)
        self.assertIn(game_random.dealer, [0, 1, 2])
    
    def test_initial_hand_distribution(self):
        """Test initial hand distribution."""
        game = GameState.new_game(["P1", "P2", "P3"])
        
        # Each player should have 13 tiles
        for player in game.players:
            self.assertEqual(len(player.hand), 13)
        
        # Wall should have remaining tiles
        # Total: 128 tiles (Sanma deck)
        # Dead wall: 14 tiles
        # Hands: 3 players x 13 tiles = 39 tiles
        # Remaining: 128 - 14 - 39 = 75 tiles
        expected_wall = 128 - 14 - (13 * 3)
        self.assertEqual(len(game.wall), expected_wall)
    
    def test_draw_tile(self):
        """Test drawing tile from wall."""
        game = GameState.new_game(["P1", "P2", "P3"])
        initial_wall_size = len(game.wall)
        
        tile = game.draw_tile()
        self.assertIsNotNone(tile)
        self.assertEqual(len(game.wall), initial_wall_size - 1)
    
    def test_draw_tile_empty_wall(self):
        """Test drawing from empty wall."""
        game = GameState.new_game(["P1", "P2", "P3"])
        game.wall = []
        
        tile = game.draw_tile()
        self.assertIsNone(tile)
    
    def test_get_dora_tiles(self):
        """Test getting dora tiles."""
        game = GameState.new_game(["P1", "P2", "P3"])
        
        dora_tiles = game.get_dora_tiles()
        self.assertGreater(len(dora_tiles), 0)
        self.assertLessEqual(len(dora_tiles), 5)
    
    def test_next_turn(self):
        """Test turn advancement."""
        game = GameState.new_game(["P1", "P2", "P3"])
        
        initial_player = game.current_player
        initial_turn = game.turn_count
        
        game.next_turn()
        
        self.assertEqual(game.current_player, (initial_player + 1) % 3)
        self.assertEqual(game.turn_count, initial_turn + 1)
    
    def test_get_current_player(self):
        """Test getting current player."""
        game = GameState.new_game(["P1", "P2", "P3"])
        
        player = game.get_current_player()
        self.assertEqual(player.player_id, game.current_player)
    
    def test_get_round_name(self):
        """Test getting round name."""
        game = GameState.new_game(["P1", "P2", "P3"])
        
        # Initial round should be East 1
        self.assertEqual(game.get_round_name(), "東1局")
        
        # Change to South 2
        game.round_wind = 2
        game.round_number = 2
        self.assertEqual(game.get_round_name(), "南2局")
    
    def test_get_rankings(self):
        """Test getting player rankings."""
        game = GameState.new_game(["P1", "P2", "P3"])
        
        # Set different points
        game.players[0].points = 30000
        game.players[1].points = 20000
        game.players[2].points = 25000
        
        rankings = game.get_rankings()
        
        self.assertEqual(len(rankings), 3)
        self.assertEqual(rankings[0][0], 1)  # First place
        self.assertEqual(rankings[0][1].name, "P1")
        self.assertEqual(rankings[1][0], 2)  # Second place
        self.assertEqual(rankings[1][1].name, "P3")
        self.assertEqual(rankings[2][0], 3)  # Third place
        self.assertEqual(rankings[2][1].name, "P2")
    
    def test_add_riichi_deposit(self):
        """Test adding riichi deposit."""
        game = GameState.new_game(["P1", "P2", "P3"])
        
        initial_deposits = game.riichi_deposits
        game.add_riichi_deposit()
        
        self.assertEqual(game.riichi_deposits, initial_deposits + 1000)


if __name__ == '__main__':
    unittest.main()

