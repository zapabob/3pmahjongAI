"""
Unit tests for Meld operations.
"""

import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'src')))

import unittest
from core.tile import Tile, TileType
from core.meld import (
    Meld, MeldType, ChiiPattern,
    create_pon_meld, create_chii_meld, create_ankan_meld,
    create_daiminkan_meld, create_kakan_meld, get_possible_chii_patterns
)
from core.game_state import Player


class TestMeldCreation(unittest.TestCase):
    """Test cases for meld creation functions."""
    
    def test_create_pon_meld(self):
        """Test pon meld creation."""
        hand = [
            Tile.from_string("3m"),
            Tile.from_string("3m"),
            Tile.from_string("5p"),
        ]
        discard = Tile.from_string("3m")
        
        meld = create_pon_meld(discard, hand, from_player=1)
        
        self.assertIsNotNone(meld)
        self.assertEqual(meld.meld_type, MeldType.PON)
        self.assertEqual(len(meld.tiles), 3)
        self.assertTrue(meld.is_open())
    
    def test_create_pon_meld_insufficient_tiles(self):
        """Test pon creation with insufficient tiles."""
        hand = [
            Tile.from_string("3m"),  # Only 1 tile
            Tile.from_string("5p"),
        ]
        discard = Tile.from_string("3m")
        
        meld = create_pon_meld(discard, hand, from_player=1)
        
        self.assertIsNone(meld)
    
    def test_create_chii_meld_lower(self):
        """Test chii meld creation - lower pattern."""
        hand = [
            Tile.from_string("3m"),
            Tile.from_string("4m"),
            Tile.from_string("7p"),
        ]
        discard = Tile.from_string("5m")
        
        meld = create_chii_meld(discard, hand, ChiiPattern.LOWER, from_player=2)
        
        self.assertIsNotNone(meld)
        self.assertEqual(meld.meld_type, MeldType.CHII)
        self.assertEqual(len(meld.tiles), 3)
        self.assertTrue(meld.is_open())
    
    def test_create_chii_meld_middle(self):
        """Test chii meld creation - middle pattern."""
        hand = [
            Tile.from_string("3m"),
            Tile.from_string("5m"),
            Tile.from_string("7p"),
        ]
        discard = Tile.from_string("4m")
        
        meld = create_chii_meld(discard, hand, ChiiPattern.MIDDLE, from_player=2)
        
        self.assertIsNotNone(meld)
        self.assertEqual(meld.meld_type, MeldType.CHII)
        # 3, 4, 5 の順子
        numbers = sorted([t.number for t in meld.tiles])
        self.assertEqual(numbers, [3, 4, 5])
    
    def test_create_chii_meld_upper(self):
        """Test chii meld creation - upper pattern."""
        hand = [
            Tile.from_string("5m"),
            Tile.from_string("6m"),
            Tile.from_string("7p"),
        ]
        discard = Tile.from_string("4m")
        
        meld = create_chii_meld(discard, hand, ChiiPattern.UPPER, from_player=2)
        
        self.assertIsNotNone(meld)
        self.assertEqual(meld.meld_type, MeldType.CHII)
    
    def test_create_chii_meld_honor_tile(self):
        """Test chii with honor tile (should fail)."""
        hand = [Tile.from_string("1z"), Tile.from_string("2z")]
        discard = Tile.from_string("3z")
        
        meld = create_chii_meld(discard, hand, ChiiPattern.LOWER, from_player=2)
        
        self.assertIsNone(meld)
    
    def test_create_ankan_meld(self):
        """Test ankan (concealed kan) creation."""
        hand = [Tile.from_string("2p")] * 4 + [Tile.from_string("3p")]
        tile = Tile.from_string("2p")
        
        meld = create_ankan_meld(tile, hand)
        
        self.assertIsNotNone(meld)
        self.assertEqual(meld.meld_type, MeldType.ANKAN)
        self.assertEqual(len(meld.tiles), 4)
        self.assertFalse(meld.is_open())  # 暗槓は非公開
    
    def test_create_daiminkan_meld(self):
        """Test daiminkan (open kan) creation."""
        hand = [Tile.from_string("5s")] * 3 + [Tile.from_string("6s")]
        discard = Tile.from_string("5s")
        
        meld = create_daiminkan_meld(discard, hand, from_player=1)
        
        self.assertIsNotNone(meld)
        self.assertEqual(meld.meld_type, MeldType.DAIMINKAN)
        self.assertEqual(len(meld.tiles), 4)
        self.assertTrue(meld.is_open())
    
    def test_get_possible_chii_patterns(self):
        """Test getting possible chii patterns."""
        hand = [
            Tile.from_string("2m"),
            Tile.from_string("3m"),
            Tile.from_string("5m"),
            Tile.from_string("6m"),
        ]
        discard = Tile.from_string("4m")
        
        patterns = get_possible_chii_patterns(discard, hand)
        
        # 234, 345, 456 のうち可能なもの
        self.assertGreater(len(patterns), 0)
        self.assertIn(ChiiPattern.LOWER, patterns)  # 234
        self.assertIn(ChiiPattern.MIDDLE, patterns)  # 345
        self.assertIn(ChiiPattern.UPPER, patterns)  # 456


class TestPlayerMeldOperations(unittest.TestCase):
    """Test cases for Player meld operations."""
    
    def test_player_call_pon(self):
        """Test player calling pon."""
        player = Player(player_id=0, name="Test")
        player.hand = [
            Tile.from_string("3m"),
            Tile.from_string("3m"),
            Tile.from_string("5p"),
            Tile.from_string("6p"),
        ]
        discard = Tile.from_string("3m")
        
        meld = player.call_pon(discard, from_player=1)
        
        self.assertIsNotNone(meld)
        self.assertEqual(len(player.hand), 2)  # 4 - 2 = 2
        self.assertEqual(len(player.melds), 1)
        self.assertEqual(meld.meld_type, MeldType.PON)
    
    def test_player_call_chii(self):
        """Test player calling chii."""
        player = Player(player_id=0, name="Test")
        player.hand = [
            Tile.from_string("2m"),
            Tile.from_string("3m"),
            Tile.from_string("7p"),
        ]
        discard = Tile.from_string("4m")
        
        meld = player.call_chii(discard, ChiiPattern.LOWER, from_player=2)
        
        self.assertIsNotNone(meld)
        self.assertEqual(len(player.hand), 1)  # 3 - 2 = 1
        self.assertEqual(len(player.melds), 1)
        self.assertEqual(meld.meld_type, MeldType.CHII)
    
    def test_player_call_ankan(self):
        """Test player calling ankan."""
        player = Player(player_id=0, name="Test")
        player.hand = [Tile.from_string("2p")] * 4 + [Tile.from_string("3p")]
        tile = Tile.from_string("2p")
        
        meld = player.call_ankan(tile)
        
        self.assertIsNotNone(meld)
        self.assertEqual(len(player.hand), 1)  # 5 - 4 = 1
        self.assertEqual(len(player.melds), 1)
        self.assertEqual(meld.meld_type, MeldType.ANKAN)
    
    def test_player_call_daiminkan(self):
        """Test player calling daiminkan."""
        player = Player(player_id=0, name="Test")
        player.hand = [Tile.from_string("5s")] * 3 + [Tile.from_string("6s")]
        discard = Tile.from_string("5s")
        
        meld = player.call_daiminkan(discard, from_player=1)
        
        self.assertIsNotNone(meld)
        self.assertEqual(len(player.hand), 1)  # 4 - 3 = 1
        self.assertEqual(len(player.melds), 1)
        self.assertEqual(meld.meld_type, MeldType.DAIMINKAN)


if __name__ == '__main__':
    unittest.main()

