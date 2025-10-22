"""
Unit tests for Tile module.
"""

import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'src')))

import unittest
from core.tile import Tile, TileType, create_sanma_deck


class TestTile(unittest.TestCase):
    """Test cases for Tile class."""
    
    def test_tile_creation(self):
        """Test basic tile creation."""
        tile = Tile(TileType.MANZU, 3)
        self.assertEqual(tile.tile_type, TileType.MANZU)
        self.assertEqual(tile.number, 3)
        self.assertFalse(tile.is_red)
    
    def test_red_dora_creation(self):
        """Test red dora tile creation."""
        red_tile = Tile(TileType.PINZU, 5, is_red=True)
        self.assertTrue(red_tile.is_red)
        self.assertEqual(red_tile.number, 5)
    
    def test_tile_to_string(self):
        """Test tile string representation."""
        tile1 = Tile(TileType.MANZU, 3)
        self.assertEqual(tile1.to_string(), "3m")
        
        tile2 = Tile(TileType.PINZU, 5, is_red=True)
        self.assertEqual(tile2.to_string(), "0p")  # Red 5 is represented as 0
        
        # 字牌は漢字で表記
        tile3 = Tile(TileType.JIHAI, 1)
        self.assertEqual(tile3.to_string(), "東")
        
        tile4 = Tile(TileType.JIHAI, 7)
        self.assertEqual(tile4.to_string(), "中")
    
    def test_tile_from_string(self):
        """Test creating tile from string."""
        tile1 = Tile.from_string("3m")
        self.assertEqual(tile1.tile_type, TileType.MANZU)
        self.assertEqual(tile1.number, 3)
        
        tile2 = Tile.from_string("0s")  # Red 5s
        self.assertTrue(tile2.is_red)
        self.assertEqual(tile2.number, 5)
        
        # 字牌の漢字表記もサポート
        tile3 = Tile.from_string("東")
        self.assertEqual(tile3.tile_type, TileType.JIHAI)
        self.assertEqual(tile3.number, 1)
        
        tile4 = Tile.from_string("中")
        self.assertEqual(tile4.tile_type, TileType.JIHAI)
        self.assertEqual(tile4.number, 7)
        
        # 古い形式（1z）も引き続きサポート
        tile5 = Tile.from_string("1z")
        self.assertEqual(tile5.tile_type, TileType.JIHAI)
        self.assertEqual(tile5.number, 1)
    
    def test_tile_is_terminal(self):
        """Test terminal tile detection."""
        terminal1 = Tile(TileType.PINZU, 1)
        self.assertTrue(terminal1.is_terminal())
        
        terminal2 = Tile(TileType.SOUZU, 9)
        self.assertTrue(terminal2.is_terminal())
        
        non_terminal = Tile(TileType.MANZU, 5)
        self.assertFalse(non_terminal.is_terminal())
    
    def test_tile_is_honor(self):
        """Test honor tile detection."""
        honor = Tile(TileType.JIHAI, 1)
        self.assertTrue(honor.is_honor())
        
        non_honor = Tile(TileType.MANZU, 3)
        self.assertFalse(non_honor.is_honor())
    
    def test_tile_is_yaochuhai(self):
        """Test terminal/honor (yaochuhai) detection."""
        yaochuhai1 = Tile(TileType.PINZU, 1)
        self.assertTrue(yaochuhai1.is_yaochuhai())
        
        yaochuhai2 = Tile(TileType.JIHAI, 5)
        self.assertTrue(yaochuhai2.is_yaochuhai())
        
        non_yaochuhai = Tile(TileType.SOUZU, 5)
        self.assertFalse(non_yaochuhai.is_yaochuhai())
    
    def test_tile_is_kita(self):
        """Test kita (north) detection for Sanma."""
        kita = Tile(TileType.JIHAI, 4)
        self.assertTrue(kita.is_kita())
        
        non_kita = Tile(TileType.JIHAI, 1)
        self.assertFalse(non_kita.is_kita())
    
    def test_tile_is_valid_for_sanma(self):
        """Test Sanma validity (manzu 2-8 only)."""
        valid1 = Tile(TileType.MANZU, 5)
        self.assertTrue(valid1.is_valid_for_sanma())
        
        valid2 = Tile(TileType.PINZU, 1)
        self.assertTrue(valid2.is_valid_for_sanma())
        
        invalid1 = Tile(TileType.MANZU, 1)
        self.assertFalse(invalid1.is_valid_for_sanma())
        
        invalid2 = Tile(TileType.MANZU, 9)
        self.assertFalse(invalid2.is_valid_for_sanma())
    
    def test_tile_34_format(self):
        """Test 34-format conversion."""
        tile1 = Tile(TileType.MANZU, 1)
        self.assertEqual(tile1.to_34_format(), 0)
        
        tile2 = Tile(TileType.PINZU, 1)
        self.assertEqual(tile2.to_34_format(), 9)
        
        tile3 = Tile(TileType.SOUZU, 1)
        self.assertEqual(tile3.to_34_format(), 18)
        
        tile4 = Tile(TileType.JIHAI, 1)
        self.assertEqual(tile4.to_34_format(), 27)
    
    def test_tile_from_34_format(self):
        """Test creating tile from 34-format index."""
        tile1 = Tile.from_34_format(0)
        self.assertEqual(tile1.tile_type, TileType.MANZU)
        self.assertEqual(tile1.number, 1)
        
        tile2 = Tile.from_34_format(9)
        self.assertEqual(tile2.tile_type, TileType.PINZU)
        self.assertEqual(tile2.number, 1)
        
        tile3 = Tile.from_34_format(27)
        self.assertEqual(tile3.tile_type, TileType.JIHAI)
        self.assertEqual(tile3.number, 1)
    
    def test_tile_equality(self):
        """Test tile equality (ignores red dora)."""
        tile1 = Tile(TileType.PINZU, 5)
        tile2 = Tile(TileType.PINZU, 5, is_red=True)
        tile3 = Tile(TileType.PINZU, 6)
        
        self.assertEqual(tile1, tile2)  # Same tile, red ignored for equality
        self.assertNotEqual(tile1, tile3)
    
    def test_tile_sorting(self):
        """Test tile sorting."""
        tiles = [
            Tile(TileType.JIHAI, 1),
            Tile(TileType.PINZU, 3),
            Tile(TileType.MANZU, 5),
            Tile(TileType.SOUZU, 2),
        ]
        
        sorted_tiles = sorted(tiles)
        
        # Should be sorted by type (m, p, s, z) then by number
        self.assertEqual(sorted_tiles[0].tile_type, TileType.MANZU)
        self.assertEqual(sorted_tiles[1].tile_type, TileType.PINZU)
        self.assertEqual(sorted_tiles[2].tile_type, TileType.SOUZU)
        self.assertEqual(sorted_tiles[3].tile_type, TileType.JIHAI)
    
    def test_create_sanma_deck(self):
        """Test Sanma deck creation."""
        deck = create_sanma_deck()
        
        # Should have 128 tiles (not 108)
        # Manzu 2-8: 7 x 4 = 28
        # Pinzu 1-9: 9 x 4 = 36
        # Souzu 1-9: 9 x 4 = 36
        # Jihai 1-7: 7 x 4 = 28
        # Total: 128
        self.assertEqual(len(deck), 128)
        
        # Count red dora
        red_count = sum(1 for t in deck if t.is_red)
        self.assertEqual(red_count, 3)  # One each of 5m, 5p, 5s
        
        # Count manzu (should be 7 types * 4 = 28)
        manzu_count = sum(1 for t in deck if t.tile_type == TileType.MANZU)
        self.assertEqual(manzu_count, 28)
        
        # Verify manzu only has 2-8
        for tile in deck:
            if tile.tile_type == TileType.MANZU:
                self.assertTrue(2 <= tile.number <= 8)
        
        # Count pinzu (should be 9 types * 4 = 36)
        pinzu_count = sum(1 for t in deck if t.tile_type == TileType.PINZU)
        self.assertEqual(pinzu_count, 36)
        
        # Count souzu (should be 9 types * 4 = 36)
        souzu_count = sum(1 for t in deck if t.tile_type == TileType.SOUZU)
        self.assertEqual(souzu_count, 36)
        
        # Count jihai (should be 7 types * 4 = 28)
        jihai_count = sum(1 for t in deck if t.tile_type == TileType.JIHAI)
        self.assertEqual(jihai_count, 28)


if __name__ == '__main__':
    unittest.main()

