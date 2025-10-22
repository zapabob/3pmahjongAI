"""
3-player Mahjong (Sanma) rules implementation.
"""

from typing import List, Optional, Tuple
from .tile import Tile, TileType
from .game_state import GameState, Player


class SanmaRules:
    """
    3-player Mahjong (三麻) rules.
    
    Key differences from 4-player:
    - Only 3 players
    - Manzu (萬子) uses 2-8 only (no 1 and 9)
    - Kita (北) can be extracted as bonus
    - No tsumo loss (ツモ損なし)
    - Initial hand: 13 tiles
    - Initial points: 25000
    """
    
    @staticmethod
    def can_declare_riichi(player: Player, tile_to_discard: Tile) -> bool:
        """
        Check if player can declare Riichi.
        
        Requirements:
        - Hand must be closed (no melds)
        - Hand must be tenpai (1-shanten)
        - Must have at least 1000 points
        - Cannot have declared Riichi already
        
        Args:
            player: Player to check
            tile_to_discard: Tile player wants to discard
        
        Returns:
            True if Riichi can be declared
        """
        if player.is_riichi:
            return False
        
        if player.points < 1000:
            return False
        
        if len(player.melds) > 0:
            return False
        
        # TODO: Check if hand is tenpai (requires shanten calculation)
        # For now, just check basic requirements
        return True
    
    @staticmethod
    def can_pon(player: Player, discard: Tile) -> bool:
        """
        Check if player can call Pon on a discarded tile.
        
        Requirements:
        - Must have 2 identical tiles in hand
        - Cannot be in Riichi
        
        Args:
            player: Player wanting to pon
            discard: Discarded tile
        
        Returns:
            True if Pon is possible
        """
        if player.is_riichi:
            return False
        
        # Count matching tiles in hand
        count = sum(1 for t in player.hand if t == discard)
        return count >= 2
    
    @staticmethod
    def can_chii(player: Player, discard: Tile, current_player_id: int, player_id: int) -> bool:
        """
        Check if player can call Chii on a discarded tile.
        
        Requirements:
        - Can only chii from the previous player (left player)
        - Must have sequence tiles
        - Cannot be in Riichi
        - Cannot chii honor tiles
        
        Args:
            player: Player wanting to chii
            discard: Discarded tile
            current_player_id: ID of player who discarded
            player_id: ID of player wanting to chii
        
        Returns:
            True if Chii is possible
        """
        if player.is_riichi:
            return False
        
        # Can only chii from previous player (left)
        if (current_player_id + 1) % 3 != player_id:
            return False
        
        # Cannot chii honor tiles
        if discard.is_honor():
            return False
        
        # Check for possible sequences
        from .meld import get_possible_chii_patterns
        patterns = get_possible_chii_patterns(discard, player.hand)
        
        return len(patterns) > 0
    
    @staticmethod
    def can_kan(player: Player, tile: Optional[Tile] = None) -> bool:
        """
        Check if player can call Kan.
        
        Two types:
        - Ankan (暗槓): 4 identical tiles in closed hand
        - Daiminkan (大明槓): 3 tiles in hand + 1 discarded
        - Shouminkan (小明槓): Add to existing pon
        
        Args:
            player: Player wanting to kan
            tile: Discarded tile (for daiminkan), None for ankan
        
        Returns:
            True if Kan is possible
        """
        if tile is None:
            # Check for Ankan (4 identical tiles)
            tile_counts = {}
            for t in player.hand:
                key = (t.tile_type, t.number)
                tile_counts[key] = tile_counts.get(key, 0) + 1
            
            return any(count >= 4 for count in tile_counts.values())
        else:
            # Check for Daiminkan (3 in hand + 1 discard)
            count = sum(1 for t in player.hand if t == tile)
            return count >= 3
    
    @staticmethod
    def can_ron(player: Player, discard: Tile) -> bool:
        """
        Check if player can call Ron on a discarded tile.
        
        Args:
            player: Player wanting to ron
            discard: Discarded tile
        
        Returns:
            True if Ron is possible
        """
        # Check if player is in furiten
        if SanmaRules.is_furiten(player, discard):
            return False
        
        # Check if hand + discard forms a winning hand
        test_hand = player.hand + [discard]
        if len(test_hand) != 14:
            return False
        
        return SanmaRules.is_valid_hand(test_hand)
    
    @staticmethod
    def can_tsumo(player: Player) -> bool:
        """
        Check if player can declare Tsumo (self-draw win).
        
        Args:
            player: Player to check
        
        Returns:
            True if Tsumo is possible
        """
        # Check if hand forms a winning hand
        if len(player.hand) != 14:
            return False
        
        return SanmaRules.is_valid_hand(player.hand)
    
    @staticmethod
    def is_furiten(player: Player, winning_tile: Tile) -> bool:
        """
        Check if player is in Furiten (cannot ron).
        
        Furiten occurs when:
        - Player has discarded a tile that completes their hand
        - Player passed on a ron opportunity
        
        Args:
            player: Player to check
            winning_tile: Tile that would complete the hand
        
        Returns:
            True if player is in furiten
        """
        # Check if winning tile is in player's discards
        return any(t == winning_tile for t in player.discards)
    
    @staticmethod
    def calculate_basic_points(han: int, fu: int) -> int:
        """
        Calculate basic points from han and fu.
        
        Args:
            han: Number of han
            fu: Number of fu
        
        Returns:
            Basic points
        """
        # Mangan and above
        if han >= 5:
            if han >= 13:  # Kazoe yakuman
                return 8000
            elif han >= 11:  # Sanbaiman
                return 6000
            elif han >= 8:  # Baiman
                return 4000
            elif han >= 6:  # Haneman
                return 3000
            else:  # Mangan (5 han)
                return 2000
        
        # Regular calculation
        basic_points = fu * (2 ** (2 + han))
        
        # Round up to nearest 100
        basic_points = ((basic_points + 99) // 100) * 100
        
        # Cap at mangan
        if basic_points > 2000:
            basic_points = 2000
        
        return basic_points
    
    @staticmethod
    def calculate_payment(basic_points: int, is_dealer: bool, is_tsumo: bool) -> Tuple[int, int]:
        """
        Calculate payment amounts for 3-player Mahjong.
        
        In Sanma:
        - Tsumo: Both non-winners pay
        - Ron: Discarder pays
        - Dealer wins: 1.5x points
        
        Args:
            basic_points: Basic points from han/fu
            is_dealer: Whether winner is dealer
            is_tsumo: Whether it's tsumo (vs ron)
        
        Returns:
            (winner_receives, each_player_pays) for tsumo
            (winner_receives, loser_pays) for ron
        """
        if is_tsumo:
            if is_dealer:
                # Dealer tsumo: each pays 2x basic
                each_pays = basic_points * 2
                winner_receives = each_pays * 2
            else:
                # Non-dealer tsumo
                dealer_pays = basic_points * 2
                non_dealer_pays = basic_points
                winner_receives = dealer_pays + non_dealer_pays
                each_pays = (dealer_pays + non_dealer_pays) // 2  # Average
        else:  # Ron
            if is_dealer:
                # Dealer ron: 6x basic
                loser_pays = basic_points * 6
            else:
                # Non-dealer ron: 4x basic
                loser_pays = basic_points * 4
            winner_receives = loser_pays
            each_pays = loser_pays
        
        return (winner_receives, each_pays)
    
    @staticmethod
    def is_valid_hand(tiles: List[Tile]) -> bool:
        """
        Check if tiles form a valid winning hand.
        
        Standard form: 4 groups + 1 pair
        Special forms: Chiitoitsu (7 pairs), Kokushi (13 orphans)
        
        Args:
            tiles: List of tiles to check
        
        Returns:
            True if valid winning hand
        """
        if len(tiles) != 14:
            return False
        
        # TODO: Implement complete hand validation
        # This requires complex pattern matching
        return SanmaRules._check_standard_form(tiles) or \
               SanmaRules._check_chiitoitsu(tiles)
    
    @staticmethod
    def _check_standard_form(tiles: List[Tile]) -> bool:
        """
        Check if tiles form standard 4 groups + 1 pair.
        
        Args:
            tiles: Tiles to check
        
        Returns:
            True if standard form
        """
        if len(tiles) != 14:
            return False
        
        # Convert tiles to 34-format counts
        counts = [0] * 34
        for tile in tiles:
            counts[tile.to_34_format()] += 1
        
        # Try each possible pair position
        for pair_idx in range(34):
            if counts[pair_idx] < 2:
                continue
            
            # Remove pair
            test_counts = counts[:]
            test_counts[pair_idx] -= 2
            
            # Check if remaining tiles form 4 groups
            if SanmaRules._check_groups(test_counts, 4):
                return True
        
        return False
    
    @staticmethod
    def _check_groups(counts: List[int], num_groups: int) -> bool:
        """
        Recursively check if tiles can form the specified number of groups.
        
        Args:
            counts: 34-array of tile counts
            num_groups: Number of groups needed
        
        Returns:
            True if can form groups
        """
        if num_groups == 0:
            # All groups formed - check if no tiles left
            return all(c == 0 for c in counts)
        
        # Find first non-zero tile
        first_idx = None
        for i in range(34):
            if counts[i] > 0:
                first_idx = i
                break
        
        if first_idx is None:
            # No tiles left but still need groups
            return False
        
        test_counts = counts[:]
        
        # Try forming a triplet (刻子)
        if test_counts[first_idx] >= 3:
            test_counts[first_idx] -= 3
            if SanmaRules._check_groups(test_counts, num_groups - 1):
                return True
            test_counts[first_idx] += 3
        
        # Try forming a sequence (順子)
        # Only for suited tiles (not honors)
        if first_idx < 27:  # Suited tiles (manzu, pinzu, souzu)
            # Get suit and number
            suit_base = (first_idx // 9) * 9
            number = first_idx % 9
            
            # Check if sequence is possible (need n, n+1, n+2)
            if number <= 6:  # Can form sequence
                idx1, idx2, idx3 = first_idx, first_idx + 1, first_idx + 2
                
                # For Sanma, manzu 1 and 9 don't exist, so check validity
                if suit_base == 0:  # Manzu
                    # In Sanma, only 2-8 exist (index 1-7 within manzu)
                    if number < 1 or number > 5:  # Can't form valid sequence
                        pass  # Skip sequence attempt
                    elif test_counts[idx1] >= 1 and test_counts[idx2] >= 1 and test_counts[idx3] >= 1:
                        test_counts[idx1] -= 1
                        test_counts[idx2] -= 1
                        test_counts[idx3] -= 1
                        if SanmaRules._check_groups(test_counts, num_groups - 1):
                            return True
                        test_counts[idx1] += 1
                        test_counts[idx2] += 1
                        test_counts[idx3] += 1
                else:
                    # Pinzu and Souzu - all tiles exist
                    if test_counts[idx1] >= 1 and test_counts[idx2] >= 1 and test_counts[idx3] >= 1:
                        test_counts[idx1] -= 1
                        test_counts[idx2] -= 1
                        test_counts[idx3] -= 1
                        if SanmaRules._check_groups(test_counts, num_groups - 1):
                            return True
                        test_counts[idx1] += 1
                        test_counts[idx2] += 1
                        test_counts[idx3] += 1
        
        # No valid group formation found
        return False
    
    @staticmethod
    def _check_chiitoitsu(tiles: List[Tile]) -> bool:
        """
        Check if tiles form Chiitoitsu (7 pairs).
        
        Args:
            tiles: Tiles to check
        
        Returns:
            True if 7 pairs
        """
        if len(tiles) != 14:
            return False
        
        sorted_tiles = sorted(tiles)
        
        # Check if every pair of tiles matches
        for i in range(0, 14, 2):
            if sorted_tiles[i] != sorted_tiles[i + 1]:
                return False
        
        return True


if __name__ == "__main__":
    # テスト
    print("=== 三麻ルールテスト ===")
    
    from .game_state import GameState
    
    game = GameState.new_game(["親", "子1", "子2"])
    player = game.players[0]
    
    print("基本点計算テスト:")
    for han in range(1, 6):
        basic = SanmaRules.calculate_basic_points(han, 30)
        win, pay = SanmaRules.calculate_payment(basic, False, True)
        print(f"  {han}翻30符: 基本{basic}点, ツモ={win}点受取")
    
    print("\n役満テスト:")
    basic = SanmaRules.calculate_basic_points(13, 0)
    win, pay = SanmaRules.calculate_payment(basic, False, False)
    print(f"  役満ロン: {win}点")

