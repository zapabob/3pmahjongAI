"""
Main entry point for 3-player Mahjong game.
Integrates all modules: core, AI, GUI, utils.
"""

import sys
import os
import argparse

# Add current directory to path
sys.path.insert(0, os.path.dirname(__file__))


def _configure_console_encoding() -> None:
    """Best-effort console encoding setup for Windows terminals."""
    try:
        for stream_name in ("stdout", "stderr"):
            stream = getattr(sys, stream_name, None)
            if stream is None:
                continue
            reconfigure = getattr(stream, "reconfigure", None)
            if callable(reconfigure):
                reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        # Fall back silently; the CLI will continue with default settings.
        pass


_configure_console_encoding()

from core.game_state import GameState
from core.rules import SanmaRules
from core.yaku import YakuEvaluator
from ai.rule_based_ai import RuleBasedAI
from ai.hybrid_ai import HybridAI
from ai.ml_ai import MLAI, TORCH_AVAILABLE
from ai.transformer_ai import TransformerAI
from utils.checkpoint import CheckpointManager
from utils.logger import ImplementationLogger, create_implementation_log

try:
    from gui.renderer import MahjongRenderer
    from gui.input_handler import InputHandler, InputAction
    GUI_AVAILABLE = True
except ImportError:
    GUI_AVAILABLE = False
    print("Warning: GUI not available. Running in CLI mode.")


class MahjongGame:
    """
    Main game controller for 3-player Mahjong.
    
    Modes:
    - GUI: Interactive play with Pygame
    - CLI: Text-based play
    - Training: AI self-play training
    """
    
    def __init__(
        self,
        mode: str = "gui",
        player_type: str = "hybrid",
        ai_types: list = None,
        checkpoint_enabled: bool = True
    ):
        """
        Initialize game.
        
        Args:
            mode: Game mode ("gui", "cli", "training")
            player_type: AI type for computer players (if ai_types not specified)
            ai_types: List of AI types for each AI player [AI1, AI2] (overrides player_type)
            checkpoint_enabled: Enable checkpoint system
        """
        self.mode = mode
        self.player_type = player_type
        self.ai_types = ai_types  # [AI1_type, AI2_type]
        
        # Create game state
        self.game_state = None
        
        # AI players
        self.ai_players = []
        
        # GUI components
        self.renderer = None
        self.input_handler = None
        
        # Checkpoint system
        self.checkpoint = None
        if checkpoint_enabled:
            self.checkpoint = CheckpointManager(
                checkpoint_dir="checkpoints",
                auto_save_interval=300,  # 5 minutes
                max_backups=10
            )
        
        # Yaku evaluator
        self.yaku_evaluator = YakuEvaluator()
        
        # Call (鳴き) management
        self.pending_discard = None  # (player_id, Tile)
        self.call_window_active = False
        self.call_timeout_start = 0
        self.CALL_TIMEOUT = 3000  # 3 seconds in milliseconds
        self.call_checked_this_turn = False  # 今ターンで鳴き判定済みフラグ
        
        print("🀄" * 20)
        print("   3人麻雀 (Sanma Mahjong)")
        print("🀄" * 20)
    
    def setup_players(self, player_names: list = None):
        """
        Setup players and AI.
        
        Args:
            player_names: List of player names (default: auto-generate)
        """
        if player_names is None:
            player_names = ["プレイヤー", "AI_1", "AI_2"]

        # Reset AI list so repeated setups don't duplicate instances
        self.ai_players = []

        # Create game state
        self.game_state = GameState.new_game(player_names)
        
        # Create AI for computer players
        for i in range(1, 3):  # Players 1 and 2 are AI
            # Determine AI type for this player
            if self.ai_types and len(self.ai_types) >= i:
                ai_type = self.ai_types[i-1]
            else:
                ai_type = self.player_type
            
            # Create AI based on type
            if ai_type == "rule":
                ai = RuleBasedAI(
                    player_id=i,
                    name=f"RuleAI_{i}",
                    aggressiveness=0.5 + i * 0.1
                )
            elif ai_type == "hybrid":
                ai = HybridAI(
                    player_id=i,
                    name=f"HybridAI_{i}",
                    base_alpha=0.5
                )
            elif ai_type == "ml":
                if TORCH_AVAILABLE:
                    ai = MLAI(
                        player_id=i,
                        name=f"MLAI_{i}"
                    )
                else:
                    print(f"Warning: PyTorch not available for Player {i}, using RuleAI")
                    ai = RuleBasedAI(player_id=i, name=f"RuleAI_{i}")
            elif ai_type == "transformer":
                if TORCH_AVAILABLE:
                    ai = TransformerAI(
                        player_id=i,
                        name=f"TransformerAI_{i}"
                    )
                else:
                    print(f"Warning: PyTorch not available for Player {i}, using RuleAI")
                    ai = RuleBasedAI(player_id=i, name=f"RuleAI_{i}")
            else:
                ai = RuleBasedAI(player_id=i, name=f"AI_{i}")
            
            self.ai_players.append(ai)
        
        print(f"\n✅ Players setup complete")
        for i, player in enumerate(self.game_state.players):
            ai_type = "Human" if i == 0 else self.ai_players[i-1].__class__.__name__
            print(f"   {i}: {player.name} ({ai_type})")
    
    def setup_gui(self):
        """Setup GUI components."""
        if not GUI_AVAILABLE:
            print("GUI not available, switching to CLI mode")
            self.mode = "cli"
            return
        
        self.renderer = MahjongRenderer(width=1280, height=720)
        self.input_handler = InputHandler(self.renderer)
        
        print("\n✅ GUI initialized")
    
    def check_and_handle_calls(self, discarding_player_id: int, discard: 'Tile') -> bool:
        """
        打牌後の鳴き判定と処理。
        
        Args:
            discarding_player_id: 打牌したプレイヤーID
            discard: 捨て牌
        
        Returns:
            True if someone called (ロン/ポン/チー/カン), False otherwise
        """
        # 既に鳴き判定済みの場合はスキップ（ちらつき防止）
        if self.call_checked_this_turn:
            return False
        
        # 鳴き判定済みフラグを設定
        self.call_checked_this_turn = True
        
        # ロンチェック（最優先）
        for player_id, player in enumerate(self.game_state.players):
            if player_id == discarding_player_id:
                continue
            
            if SanmaRules.can_ron(player, discard):
                # AI判断
                if player_id > 0:
                    ai = self.ai_players[player_id - 1]
                    # AIは自動的にロン（簡略化）
                    if hasattr(ai, 'should_ron'):
                        should_ron = ai.should_ron(player, self.game_state, discard)
                    else:
                        should_ron = True  # デフォルトでロン
                    
                    if should_ron:
                        self.handle_ron(player_id, discard, discarding_player_id)
                        return True
                else:
                    # 人間プレイヤー - GUI で確認
                    import pygame
                    self.pending_discard = (discarding_player_id, discard)
                    self.call_window_active = True
                    self.call_timeout_start = pygame.time.get_ticks()
                    return False  # GUIで待つ
        
        # 鳴き判定（ポン・チー・カン）
        call_candidates = []
        human_can_call = False
        
        for player_id, player in enumerate(self.game_state.players):
            if player_id == discarding_player_id:
                continue
            
            # 人間プレイヤーの場合
            if player_id == 0:
                # 鳴き可能かチェック
                can_pon = SanmaRules.can_pon(player, discard)
                can_chii = (discarding_player_id + 1) % 3 == 0 and SanmaRules.can_chii(player, discard, discarding_player_id, 0)
                can_kan = SanmaRules.can_kan(player, discard)
                
                if can_pon or can_chii or can_kan:
                    # 鳴き受付ウィンドウを表示
                    import pygame
                    self.pending_discard = (discarding_player_id, discard)
                    self.call_window_active = True
                    self.call_timeout_start = pygame.time.get_ticks()
                    human_can_call = True
                    return False  # GUIで待つ
            
            # AIの場合
            elif player_id > 0:
                ai = self.ai_players[player_id - 1]
                
                # ポン判定
                if ai.should_pon(player, self.game_state, discard):
                    call_candidates.append(('pon', player_id, None))
                    continue  # ポンが優先
                
                # カン判定
                if ai.should_kan(player, self.game_state, discard):
                    call_candidates.append(('kan', player_id, None))
                    continue
                
                # チー判定（下家のみ）
                if (discarding_player_id + 1) % 3 == player_id:
                    chii_result = ai.should_chii(player, self.game_state, discard)
                    if chii_result:
                        call_candidates.append(('chii', player_id, chii_result))
        
        # 誰かが鳴く場合
        if call_candidates:
            # 優先順位: ポン/カン > チー
            pon_kan = [c for c in call_candidates if c[0] in ['pon', 'kan']]
            if pon_kan:
                self.execute_call(pon_kan[0], discard, discarding_player_id)
            else:
                self.execute_call(call_candidates[0], discard, discarding_player_id)
            return True
        
        return False or human_can_call
    
    def execute_call(self, call_action: tuple, discard: 'Tile', from_player: int):
        """
        鳴きを実行。
        
        Args:
            call_action: (call_type, player_id, data)
            discard: 捨て牌
            from_player: 打牌したプレイヤーID
        """
        call_type, player_id, data = call_action
        player = self.game_state.players[player_id]
        
        try:
            if call_type == 'pon':
                player.call_pon(discard, from_player)
                print(f"🀄 {player.name} がポン！ {discard.to_display_string()}")
            
            elif call_type == 'chii':
                from core.meld import get_possible_chii_patterns
                patterns = get_possible_chii_patterns(discard, player.hand)
                if patterns:
                    player.call_chii(discard, patterns[0], from_player)
                    print(f"🀄 {player.name} がチー！ {discard.to_display_string()}")
            
            elif call_type == 'kan':
                player.call_daiminkan(discard, from_player)
                self.game_state.handle_kan(player_id)
                print(f"🎴 {player.name} がカン！ {discard.to_display_string()}")
            
            # 鳴いたプレイヤーのターンに変更
            self.game_state.current_player = player_id
            
        except ValueError as e:
            print(f"❌ 鳴き失敗: {e}")
            # 失敗したら次のターンへ
            self.game_state.next_turn()
    
    def handle_ron(self, winner_id: int, winning_tile: 'Tile', loser_id: int, is_chankan: bool = False):
        """
        ロン和了の処理。
        
        Args:
            winner_id: 和了したプレイヤーID
            winning_tile: 和了牌
            loser_id: 振り込んだプレイヤーID
            is_chankan: 槍槓かどうか
        """
        winner = self.game_state.players[winner_id]
        loser = self.game_state.players[loser_id]
        
        # 手牌に和了牌を追加
        test_hand = winner.hand + [winning_tile]
        
        honba_info = f" ({self.game_state.honba}本場)" if self.game_state.honba > 0 else ""
        print(f"\n🎊 ロン！ {winner.name} の和了！{honba_info}")
        if is_chankan:
            print("   槍槓！")
        
        # 役判定
        yaku_result = self.yaku_evaluator.evaluate(
            test_hand,
            winning_tile,
            winner,
            self.game_state,
            is_tsumo=False,
            is_riichi=winner.is_riichi
        )
        
        if yaku_result:
            print(yaku_result.to_string())
            
            # 点数計算
            basic_points = SanmaRules.calculate_basic_points(
                yaku_result.get_total_han_with_dora(),
                yaku_result.fu
            )
            winner_receives, loser_pays = SanmaRules.calculate_payment(
                basic_points,
                winner.is_dealer,
                False  # is_tsumo=False
            )
            
            # 点数移動
            winner.points += winner_receives
            loser.points -= loser_pays
            
            print(f"\n💰 点数移動:")
            print(f"   {winner.name}: +{winner_receives}点 → {winner.points}点")
            print(f"   {loser.name}: -{loser_pays}点 → {loser.points}点")
        
        # 局終了
        self.game_state.end_round(winner_id=winner_id, is_draw=False)
    
    def run_gui_mode(self):
        """Run game in GUI mode."""
        if not GUI_AVAILABLE:
            print("GUI not available")
            return
        
        self.setup_gui()
        
        import pygame
        
        running = True
        game_over = False
        
        print("\n🎮 Starting GUI mode...")
        print("   Controls:")
        print("   - Click tiles to select")
        print("   - Double-click to discard")
        print("   - Press R for Riichi")
        print("   - Press B for 北抜き (Kita Extract)")
        print("   - Call window: R/P/C/K/X (Ron/Pon/Chii/Kan/Pass)")
        print("   - Press ESC to quit")
        
        while running:
            # Auto-save checkpoint
            if self.checkpoint:
                self.checkpoint.auto_save_if_needed(
                    self.game_state,
                    {'mode': 'gui', 'turn': self.game_state.turn_count}
                )
            
            # Get current player
            current_player = self.game_state.get_current_player()
            player_id = self.game_state.current_player
            
            # デバッグ: 全プレイヤーのターンをログ
            print(f"[ターン {self.game_state.turn_count}] player_id={player_id} ({current_player.name}) call_window_active={self.call_window_active}")
            
            # 鳴き受付ウィンドウが表示中で、かつ現在のプレイヤーが鳴き対象でない場合、スキップ
            if self.call_window_active and player_id != 0:
                # 人間プレイヤーの鳴き受付ウィンドウが表示中なので、処理をスキップ
                print(f"   ⏸️  鳴き受付中につきスキップ (pending_discard={self.pending_discard})")
                self.renderer.render(self.game_state, controlled_player_id=0)
                
                # タイムアウトチェック（AIターン時も必要）
                import pygame
                if self.pending_discard and self.call_timeout_start:
                    current_time = pygame.time.get_ticks()
                    elapsed = (current_time - self.call_timeout_start) / 1000.0
                    timeout_remaining = max(0, self.CALL_TIMEOUT / 1000.0 - elapsed)
                    
                    if timeout_remaining <= 0:
                        print("   ⏱️  タイムアウト - 鳴きウィンドウを閉じる")
                        self.call_window_active = False
                        self.pending_discard = None
                        self.call_checked_this_turn = False
                        self.game_state.next_turn()
                
                continue
            
            # デバッグ: プレイヤーIDを確認
            if player_id == 0:
                num_melds = len(current_player.melds)
                expected_hand_size = 13 - (num_melds * 3)
                current_hand_size = len(current_player.hand)
                print(f"\n🎮🎮🎮 プレイヤーのターン！ 🎮🎮🎮")
                print(f"   手牌: {current_hand_size}枚（期待: {expected_hand_size}枚 or {expected_hand_size+1}枚）")
                print(f"   鳴き: {num_melds}個")
                print(f"   リーチ: {'はい' if current_player.is_riichi else 'いいえ'}")
                if current_hand_size == expected_hand_size:
                    print(f"   → ドロー必要")
            
            # 鳴き受付ウィンドウが表示中の場合
            if self.call_window_active and player_id == 0 and self.pending_discard:
                # タイムアウトチェック
                current_time = pygame.time.get_ticks()
                elapsed = (current_time - self.call_timeout_start) / 1000.0
                timeout_remaining = max(0, self.CALL_TIMEOUT / 1000.0 - elapsed)
                
                # 描画（鳴き受付ウィンドウ付き）
                self.renderer.render(self.game_state, controlled_player_id=0)
                self.renderer.render_call_window(
                    self.game_state,
                    player_id,
                    self.pending_discard,
                    timeout_remaining
                )
                pygame.display.flip()
                
                # タイムアウト
                if timeout_remaining <= 0:
                    print("⏱️ タイムアウト - パス")
                    self.call_window_active = False
                    self.pending_discard = None
                    self.call_checked_this_turn = False  # フラグリセット
                    self.game_state.next_turn()
                    continue
                
                # イベント処理
                action, data = self.input_handler.handle_call_window_events(self.renderer)
                
                if action == InputAction.QUIT:
                    running = False
                    continue
                
                elif action == InputAction.RON:
                    # ロン！
                    discarding_player_id, discard = self.pending_discard
                    self.handle_ron(player_id, discard, discarding_player_id)
                    self.call_window_active = False
                    self.pending_discard = None
                    self.call_checked_this_turn = False  # フラグリセット
                    
                    # ゲーム終了判定（次の局があれば継続）
                    if self.game_state.is_game_over:
                        game_over = True
                    else:
                        game_over = False  # 次の局に進む
                        honba_text = f" {self.game_state.honba}本場" if self.game_state.honba > 0 else ""
                        print(f"\n📍 {self.game_state.get_round_name()}{honba_text} 開始")
                    continue
                
                elif action == InputAction.PON:
                    # ポン！
                    discarding_player_id, discard = self.pending_discard
                    try:
                        current_player.call_pon(discard, discarding_player_id)
                        print(f"🀄 {current_player.name} がポン！ {discard.to_display_string()}")
                        self.call_window_active = False
                        self.pending_discard = None
                        self.call_checked_this_turn = False  # フラグリセット
                        # プレイヤーのターン継続（打牌が必要）
                    except ValueError as e:
                        print(f"❌ ポン失敗: {e}")
                        self.call_window_active = False
                        self.pending_discard = None
                        self.call_checked_this_turn = False  # フラグリセット
                        self.game_state.next_turn()
                    continue
                
                elif action == InputAction.CHII:
                    # チー！
                    discarding_player_id, discard = self.pending_discard
                    try:
                        from core.meld import get_possible_chii_patterns
                        patterns = get_possible_chii_patterns(discard, current_player.hand)
                        if patterns:
                            # 最初のパターンを使用（TODO: 選択UIを実装）
                            current_player.call_chii(discard, patterns[0], discarding_player_id)
                            print(f"🀄 {current_player.name} がチー！ {discard.to_display_string()}")
                            if len(patterns) > 1:
                                print(f"   （{len(patterns)}パターン中、最初を選択）")
                        self.call_window_active = False
                        self.pending_discard = None
                        self.call_checked_this_turn = False  # フラグリセット
                        # プレイヤーのターン継続（打牌が必要）
                    except ValueError as e:
                        print(f"❌ チー失敗: {e}")
                        self.call_window_active = False
                        self.pending_discard = None
                        self.call_checked_this_turn = False  # フラグリセット
                        self.game_state.next_turn()
                    continue
                
                elif action == InputAction.KAN:
                    # カン！
                    discarding_player_id, discard = self.pending_discard
                    try:
                        current_player.call_daiminkan(discard, discarding_player_id)
                        self.game_state.handle_kan(player_id)
                        print(f"🎴 {current_player.name} がカン！ {discard.to_display_string()}")
                        self.call_window_active = False
                        self.pending_discard = None
                        self.call_checked_this_turn = False  # フラグリセット
                        # カン後は嶺上牌を打牌（プレイヤーターン継続）
                    except ValueError as e:
                        print(f"❌ カン失敗: {e}")
                        self.call_window_active = False
                        self.pending_discard = None
                        self.call_checked_this_turn = False  # フラグリセット
                        self.game_state.next_turn()
                    continue
                
                elif action == InputAction.PASS:
                    # パス
                    print("👋 パス - 鳴きません")
                    self.call_window_active = False
                    self.pending_discard = None
                    self.call_checked_this_turn = False  # フラグリセット
                    self.game_state.next_turn()
                    continue
                
                # まだ選択されていない - 続行
                continue
            
            # Handle events (for human player)
            elif player_id == 0 and not game_over:
                # Check if player needs to draw
                current_hand_size = len(current_player.hand)
                
                # 鳴きの数に応じて期待される手牌枚数が変わる
                # 通常: 13枚（ツモ前）、鳴き1回: 10枚（ツモ前）、鳴き2回: 7枚（ツモ前）
                num_melds = len(current_player.melds)
                expected_hand_size_before_draw = 13 - (num_melds * 3)
                
                # Player should draw if they have the expected number of tiles before drawing
                if current_hand_size == expected_hand_size_before_draw:
                    # Player needs to draw
                    drawn_tile = self.game_state.draw_tile()
                    if drawn_tile is None:
                        # Wall empty - draw
                        print("山牌が空になりました - 流局")
                        self.game_state.end_round(is_draw=True)
                        
                        # ゲーム終了判定（次の局があれば継続）
                        if self.game_state.is_game_over:
                            game_over = True
                        else:
                            game_over = False  # 次の局に進む
                            honba_text = f" {self.game_state.honba}本場" if self.game_state.honba > 0 else ""
                        print(f"\n📍 {self.game_state.get_round_name()}{honba_text} 開始")
                        continue
                    
                    current_player.add_tile(drawn_tile)
                    print(f"ツモ: {drawn_tile.to_string()}")
                
                # Check for tsumo
                can_tsumo = SanmaRules.can_tsumo(current_player)
                if can_tsumo:
                    honba_info = f" ({self.game_state.honba}本場)" if self.game_state.honba > 0 else ""
                    print(f"🎉 {current_player.name} がツモ！{honba_info}")
                    # Calculate and display yaku
                    yaku_result = self.yaku_evaluator.evaluate(
                        current_player.hand,
                        current_player.hand[-1],  # Last tile is winning tile
                        current_player,
                        self.game_state,
                        is_tsumo=True,
                        is_riichi=current_player.is_riichi
                    )
                    if yaku_result:
                        print(yaku_result.to_string())
                        # Calculate points
                        basic_points = SanmaRules.calculate_basic_points(
                            yaku_result.get_total_han_with_dora(),
                            yaku_result.fu
                        )
                        winner_receives, _ = SanmaRules.calculate_payment(
                            basic_points,
                            current_player.is_dealer,
                            True  # is_tsumo
                        )
                        
                        # 三人麻雀のツモ点数移動
                        print(f"\n💰 点数移動:")
                        if current_player.is_dealer:
                            # 親のツモ：子2人が均等に支払う
                            payment_per_child = winner_receives // 2
                            for p in self.game_state.players:
                                if p != current_player:
                                    p.points -= payment_per_child
                                    print(f"   {p.name}: -{payment_per_child}点 → {p.points}点")
                        else:
                            # 子のツモ：親が2倍、子が1倍
                            payment_from_parent = winner_receives * 2 // 3
                            payment_from_child = winner_receives // 3
                            for p in self.game_state.players:
                                if p != current_player:
                                    if p.is_dealer:
                                        p.points -= payment_from_parent
                                        print(f"   {p.name} (親): -{payment_from_parent}点 → {p.points}点")
                                    else:
                                        p.points -= payment_from_child
                                        print(f"   {p.name}: -{payment_from_child}点 → {p.points}点")
                        
                        current_player.points += winner_receives
                        print(f"   {current_player.name}: +{winner_receives}点 → {current_player.points}点")
                    
                    # End round
                    self.game_state.end_round(winner_id=player_id, is_draw=False)
                    
                    # ゲーム終了判定（次の局があれば継続）
                    if self.game_state.is_game_over:
                        game_over = True
                    else:
                        game_over = False  # 次の局に進む
                        honba_text = f" {self.game_state.honba}本場" if self.game_state.honba > 0 else ""
                        print(f"\n📍 {self.game_state.get_round_name()}{honba_text} 開始")
                    continue
                
                # リーチ後は自動ツモ切り
                if current_player.is_riichi:
                    # ツモった牌をそのまま捨てる（ツモ切り）
                    discard = drawn_tile
                    print(f"🎯 リーチ中 - ツモ切り: {discard.to_string()}")
                    current_player.discard_tile(discard)
                    
                    # 鳴き判定
                    someone_called = self.check_and_handle_calls(player_id, discard)
                    # call_window_activeの時はフラグリセット＆ターン進行しない
                    if not someone_called and not self.call_window_active:
                        self.call_checked_this_turn = False  # フラグリセット
                        self.game_state.next_turn()
                    elif self.call_window_active:
                        # 鳴き受付ウィンドウ表示中なので、次のループへ
                        continue
                    
                    # Small delay for visibility
                    import pygame
                    pygame.time.delay(500)
                    continue
                
                # Now handle player input
                action, data = self.input_handler.handle_events(
                    current_player,
                    self.game_state
                )
                
                if action == InputAction.QUIT:
                    running = False
                    continue
                
                elif action == InputAction.DISCARD and data:
                    # Check if player wants to riichi
                    can_riichi = SanmaRules.can_declare_riichi(current_player, data)
                    
                    if can_riichi and not current_player.is_riichi:
                        # Ask if player wants to riichi
                        # For now, auto-riichi if conditions are met
                        # TODO: Add GUI confirmation dialog
                        remaining_hand = [t for t in current_player.hand if t != data]
                        from ai.evaluator import HandEvaluator
                        evaluator = HandEvaluator()
                        shanten = evaluator.calculate_shanten(remaining_hand)
                        
                        if shanten == 0:  # Tenpai
                            # 門前チェック（念のため再確認）
                            if len(current_player.melds) > 0:
                                print("❌ 鳴いているのでリーチできません")
                            else:
                                # Declare riichi
                                current_player.declare_riichi(self.game_state.turn_count)
                                self.game_state.add_riichi_deposit()
                                print(f"🎯 {current_player.name} がリーチ宣言！")
                    
                    # Human discards
                    current_player.discard_tile(data)
                    self.input_handler.clear_selection()
                    
                    # 鳴き判定
                    someone_called = self.check_and_handle_calls(player_id, data)
                    # call_window_activeの時はフラグリセット＆ターン進行しない
                    if not someone_called and not self.call_window_active:
                        self.call_checked_this_turn = False  # フラグリセット
                        self.game_state.next_turn()
                    elif self.call_window_active:
                        # 鳴き受付ウィンドウ表示中なので、次のループへ
                        continue
                
                elif action == InputAction.RIICHI:
                    # Manual riichi declaration (mark for next discard)
                    if not current_player.is_riichi:
                        # 鳴いている場合はリーチできない
                        if len(current_player.melds) > 0:
                            print("❌ 鳴いているのでリーチできません（門前のみ）")
                        elif current_player.points < 1000:
                            print("❌ 点数が足りません（1000点必要）")
                        else:
                            print("次の打牌でリーチします")
                
                elif action == InputAction.KITA_EXTRACT:
                    # 北抜き
                    from core.tile import Tile, TileType
                    kita = Tile(TileType.JIHAI, 4)  # 北
                    
                    if kita in current_player.hand:
                        # 北を抜く
                        if current_player.extract_kita(kita):
                            print(f"🎴 {current_player.name} が北抜き！")
                            
                            # 嶺上牌をドロー（カンと同じ処理）
                            rinshan_tile = self.game_state.draw_kan_tile()
                            if rinshan_tile:
                                current_player.add_tile(rinshan_tile)
                                print(f"   嶺上牌: {rinshan_tile.to_string()}")
                            
                            # ドラを1枚めくる（オプション）
                            self.game_state.reveal_dora()
                            dora_tiles = [d.to_string() for d in self.game_state.dora_indicators]
                            print(f"   ドラ表示牌: {dora_tiles}")
                        else:
                            print("❌ 北抜き失敗")
                    else:
                        print("❌ 北を持っていません")
            
            # AI turn
            elif not game_over:
                print(f"🤖 AI_{player_id} のターン")
                ai = self.ai_players[player_id - 1]
                
                # Draw tile
                drawn_tile = self.game_state.draw_tile()
                if drawn_tile is None:
                    # Wall empty - draw
                    print("山牌が空になりました - 流局")
                    self.game_state.end_round(is_draw=True)
                    
                    # ゲーム終了判定（次の局があれば継続）
                    if self.game_state.is_game_over:
                        game_over = True
                    else:
                        game_over = False  # 次の局に進む
                        honba_text = f" {self.game_state.honba}本場" if self.game_state.honba > 0 else ""
                        print(f"\n📍 {self.game_state.get_round_name()}{honba_text} 開始")
                    continue
                
                current_player.add_tile(drawn_tile)
                
                # Check for tsumo (moved here for AI)
                if SanmaRules.can_tsumo(current_player):
                    honba_info = f" ({self.game_state.honba}本場)" if self.game_state.honba > 0 else ""
                    print(f"🎉 {current_player.name} がツモ！{honba_info}")
                    yaku_result = self.yaku_evaluator.evaluate(
                        current_player.hand,
                        current_player.hand[-1],
                        current_player,
                        self.game_state,
                        is_tsumo=True,
                        is_riichi=current_player.is_riichi
                    )
                    if yaku_result:
                        print(yaku_result.to_string())
                        basic_points = SanmaRules.calculate_basic_points(
                            yaku_result.get_total_han_with_dora(),
                            yaku_result.fu
                        )
                        winner_receives, _ = SanmaRules.calculate_payment(
                            basic_points,
                            current_player.is_dealer,
                            True
                        )
                        
                        # 三人麻雀のツモ点数移動
                        print(f"\n💰 点数移動:")
                        if current_player.is_dealer:
                            # 親のツモ：子2人が均等に支払う
                            payment_per_child = winner_receives // 2
                            for p in self.game_state.players:
                                if p != current_player:
                                    p.points -= payment_per_child
                                    print(f"   {p.name}: -{payment_per_child}点 → {p.points}点")
                        else:
                            # 子のツモ：親が2倍、子が1倍
                            payment_from_parent = winner_receives * 2 // 3
                            payment_from_child = winner_receives // 3
                            for p in self.game_state.players:
                                if p != current_player:
                                    if p.is_dealer:
                                        p.points -= payment_from_parent
                                        print(f"   {p.name} (親): -{payment_from_parent}点 → {p.points}点")
                                    else:
                                        p.points -= payment_from_child
                                        print(f"   {p.name}: -{payment_from_child}点 → {p.points}点")
                        
                        current_player.points += winner_receives
                        print(f"   {current_player.name}: +{winner_receives}点 → {current_player.points}点")
                    
                    self.game_state.end_round(winner_id=player_id, is_draw=False)
                    
                    # ゲーム終了判定（次の局があれば継続）
                    if self.game_state.is_game_over:
                        game_over = True
                    else:
                        game_over = False  # 次の局に進む
                        honba_text = f" {self.game_state.honba}本場" if self.game_state.honba > 0 else ""
                        print(f"\n📍 {self.game_state.get_round_name()}{honba_text} 開始")
                    continue
                
                # AI chooses discard
                discard = ai.choose_discard(current_player, self.game_state)
                
                # Discard
                current_player.discard_tile(discard)
                
                # 鳴き判定
                someone_called = self.check_and_handle_calls(player_id, discard)
                # call_window_activeの時はフラグリセット＆ターン進行しない
                if not someone_called and not self.call_window_active:
                    self.call_checked_this_turn = False  # フラグリセット
                    self.game_state.next_turn()
                elif self.call_window_active:
                    # 鳴き受付ウィンドウ表示中なので、次のループへ
                    continue
                
                # Small delay for visibility
                pygame.time.delay(300)
            
            # Render
            self.renderer.render(self.game_state, controlled_player_id=0)
        
        # Cleanup
        self.renderer.close()
        print("\n👋 Game ended")
    
    def run_cli_mode(self):
        """Run game in CLI mode."""
        print("\n📝 Starting CLI mode...")
        
        game_over = False
        
        while not game_over:
            # Display game state
            print(f"\n{'='*60}")
            print(f"局: {self.game_state.get_round_name()}")
            print(f"ターン: {self.game_state.turn_count}")
            print(f"山牌: {len(self.game_state.wall)}枚")
            print(f"{'='*60}")
            
            # Get current player
            current_player = self.game_state.get_current_player()
            player_id = self.game_state.current_player
            
            print(f"\n現在のプレイヤー: {current_player.name}")
            
            # Draw tile
            drawn_tile = self.game_state.draw_tile()
            if drawn_tile is None:
                print("山牌が空になりました - 流局")
                self.game_state.end_round(is_draw=True)
                
                # ゲーム終了判定（次の局があれば継続）
                if self.game_state.is_game_over:
                    game_over = True
                else:
                    game_over = False  # 次の局に進む
                    honba_text = f" {self.game_state.honba}本場" if self.game_state.honba > 0 else ""
                    print(f"\n📍 {self.game_state.get_round_name()}{honba_text} 開始")
                continue
            
            current_player.add_tile(drawn_tile)
            print(f"ツモ: {drawn_tile.to_string()}")
            
            # Display hand
            print(f"\n手牌: {' '.join(t.to_string() for t in sorted(current_player.hand))}")
            
            # Choose discard
            if player_id == 0:
                # Human player
                
                # リーチ後は自動ツモ切り
                if current_player.is_riichi:
                    discard = drawn_tile
                    print(f"🎯 リーチ中 - ツモ切り: {discard.to_string()}")
                else:
                    # 通常の打牌選択
                    print("打牌を選択してください (番号入力):")
                    for i, tile in enumerate(sorted(current_player.hand)):
                        print(f"  {i}: {tile.to_display_string()}")
                    
                    try:
                        choice = int(input("> "))
                        if 0 <= choice < len(current_player.hand):
                            discard = sorted(current_player.hand)[choice]
                        else:
                            discard = current_player.hand[0]
                    except:
                        discard = current_player.hand[0]
            else:
                # AI player
                ai = self.ai_players[player_id - 1]
                discard = ai.choose_discard(current_player, self.game_state)
            
            # Discard
            print(f"打牌: {discard.to_display_string()}")
            current_player.discard_tile(discard)
            
            # 鳴き判定
            someone_called = self.check_and_handle_calls(player_id, discard)
            # call_window_activeの時はフラグリセット＆ターン進行しない（CLIでは常にFalse）
            if not someone_called and not self.call_window_active:
                self.call_checked_this_turn = False  # フラグリセット
                self.game_state.next_turn()
            
            # Auto-save
            if self.checkpoint:
                self.checkpoint.auto_save_if_needed(
                    self.game_state,
                    {'mode': 'cli', 'turn': self.game_state.turn_count}
                )
        
        # Game over
        print("\n🏁 ゲーム終了!")
        rankings = self.game_state.get_rankings()
        print("\n最終順位:")
        for rank, player in rankings:
            print(f"  {rank}位: {player.name} - {player.points}点")
    
    def run_training_mode(self, episodes: int = 1000):
        """Run AI training mode."""
        print(f"\n🤖 Starting training mode: {episodes} episodes")
        print(f"   AI type: {self.player_type}")
        
        if self.player_type == "transformer":
            # Transformer training
            from ai.transformer_trainer import TransformerTrainer
            
            trainer = TransformerTrainer(
                save_dir="checkpoints/transformer",
                device="auto",
                checkpoint_interval=100
            )
            
            trainer.train(num_episodes=episodes)
        else:
            # DQN training
            from ai.trainer import MahjongTrainer
            
            trainer = MahjongTrainer(
                save_dir="checkpoints",
                device="auto",
                checkpoint_interval=100
            )
            
            trainer.train(num_episodes=episodes)
        
        print("\n✅ Training complete!")


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(description="3人麻雀 (Sanma Mahjong)")
    parser.add_argument(
        "--mode",
        type=str,
        default="gui",
        choices=["gui", "cli", "training"],
        help="Game mode"
    )
    parser.add_argument(
        "--ai",
        type=str,
        default="hybrid",
        choices=["rule", "ml", "hybrid", "transformer"],
        help="AI type (for all AI players if --ai1/--ai2 not specified)"
    )
    parser.add_argument(
        "--ai1",
        type=str,
        default=None,
        choices=["rule", "ml", "hybrid", "transformer"],
        help="AI type for AI Player 1"
    )
    parser.add_argument(
        "--ai2",
        type=str,
        default=None,
        choices=["rule", "ml", "hybrid", "transformer"],
        help="AI type for AI Player 2"
    )
    parser.add_argument(
        "--episodes",
        type=int,
        default=1000,
        help="Training episodes (for training mode)"
    )
    parser.add_argument(
        "--create-log",
        action="store_true",
        help="Create implementation log"
    )
    
    args = parser.parse_args()
    
    # Create implementation log if requested
    if args.create_log:
        create_implementation_log()
        return
    
    # Determine AI types
    ai_types = None
    if args.ai1 or args.ai2:
        ai_types = [
            args.ai1 if args.ai1 else args.ai,
            args.ai2 if args.ai2 else args.ai
        ]
    
    # Create and run game
    game = MahjongGame(
        mode=args.mode,
        player_type=args.ai,
        ai_types=ai_types,
        checkpoint_enabled=True
    )
    
    if args.mode == "training":
        game.run_training_mode(episodes=args.episodes)
    else:
        game.setup_players()
        
        if args.mode == "gui":
            game.run_gui_mode()
        else:
            game.run_cli_mode()


if __name__ == "__main__":
    main()

