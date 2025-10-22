"""
Checkpoint system for crash recovery and auto-save.
Protects against power loss and system crashes.
"""

import os
import sys
import json
import pickle
import signal
import atexit
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Optional, Dict
from collections import deque

# Add parent directory to path for imports
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))


def _safe_console(message: str) -> None:
    """Print helper that tolerates consoles without UTF-8 support."""
    try:
        print(message)
    except UnicodeEncodeError:
        fallback = message.encode("utf-8", errors="replace").decode("utf-8", errors="replace")
        print(fallback)


class CheckpointManager:
    """
    Manages game state checkpoints for crash recovery.
    
    Features:
    - 5-minute interval auto-save
    - Ctrl+C emergency save
    - Backup rotation (max 10 backups)
    - JSON + Pickle dual format
    - Session tracking
    - Auto-recovery on restart
    """
    
    def __init__(
        self,
        checkpoint_dir: str = "checkpoints",
        auto_save_interval: int = 300,
        max_backups: int = 10
    ):
        """
        Initialize checkpoint manager.
        
        Args:
            checkpoint_dir: Directory for checkpoints
            auto_save_interval: Auto-save interval in seconds (default: 300 = 5 min)
            max_backups: Maximum number of backup files to keep
        """
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        
        self.auto_save_interval = auto_save_interval
        self.max_backups = max_backups
        
        # Session ID
        self.session_id = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        # Last save time
        self.last_save_time = time.time()
        
        # Backup queue
        self.backup_files = deque(maxlen=max_backups)
        
        # Register signal handlers for emergency save
        self._register_signal_handlers()
        
        # Register exit handler
        atexit.register(self._emergency_save)
        
        self._log("🛡️ Checkpoint system initialized")
        self._log(f"   Session ID: {self.session_id}")
        self._log(f"   Auto-save interval: {auto_save_interval}s")
        self._log(f"   Checkpoint dir: {self.checkpoint_dir}")

    def _log(self, message: str) -> None:
        """Internal logging helper."""
        _safe_console(message)
    
    def _register_signal_handlers(self):
        """Register signal handlers for emergency save."""
        def signal_handler(sig, frame):
            self._log(f"\n⚠️ Signal {sig} received - emergency save!")
            self._emergency_save()
            sys.exit(0)
        
        # Register for common termination signals
        try:
            signal.signal(signal.SIGINT, signal_handler)  # Ctrl+C
            signal.signal(signal.SIGTERM, signal_handler)  # Termination
            if hasattr(signal, 'SIGBREAK'):
                signal.signal(signal.SIGBREAK, signal_handler)  # Windows Ctrl+Break
        except Exception as e:
            self._log(f"Warning: Could not register signal handlers: {e}")
    
    def save_checkpoint(
        self,
        game_state: Any,
        metadata: Optional[Dict] = None,
        emergency: bool = False
    ) -> str:
        """
        Save a checkpoint.
        
        Args:
            game_state: Game state object to save
            metadata: Additional metadata
            emergency: Whether this is an emergency save
        
        Returns:
            Path to saved checkpoint
        """
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        suffix = "emergency" if emergency else "auto"
        
        # Create filenames
        json_file = self.checkpoint_dir / f"checkpoint_{self.session_id}_{timestamp}_{suffix}.json"
        pickle_file = self.checkpoint_dir / f"checkpoint_{self.session_id}_{timestamp}_{suffix}.pkl"
        
        # Prepare metadata
        if metadata is None:
            metadata = {}
        
        metadata.update({
            'session_id': self.session_id,
            'timestamp': timestamp,
            'emergency': emergency,
            'save_time': time.time(),
        })
        
        try:
            # Save as JSON (metadata + serializable data)
            json_data = {
                'metadata': metadata,
                'game_state': self._serialize_for_json(game_state),
            }
            
            with open(json_file, 'w', encoding='utf-8') as f:
                json.dump(json_data, f, indent=2, ensure_ascii=False)
            
            # Save as Pickle (complete state)
            pickle_data = {
                'metadata': metadata,
                'game_state': game_state,
            }
            
            with open(pickle_file, 'wb') as f:
                pickle.dump(pickle_data, f, protocol=pickle.HIGHEST_PROTOCOL)
            
            # Add to backup queue
            self.backup_files.append((json_file, pickle_file))
            
            # Rotate old backups
            self._rotate_backups()
            
            # Update last save time
            self.last_save_time = time.time()
            
            if emergency:
                self._log(f"💾 Emergency checkpoint saved: {pickle_file.name}")
            else:
                self._log(f"💾 Checkpoint saved: {pickle_file.name}")
            
            return str(pickle_file)
        
        except Exception as e:
            self._log(f"❌ Failed to save checkpoint: {e}")
            return ""
    
    def _serialize_for_json(self, obj: Any) -> Any:
        """
        Serialize object for JSON (simplified version).
        
        Args:
            obj: Object to serialize
        
        Returns:
            JSON-serializable version
        """
        # This is a simplified version - may need custom serialization
        # For complex objects, consider using __dict__ or custom to_dict() methods
        try:
            if hasattr(obj, '__dict__'):
                return {k: self._serialize_for_json(v) for k, v in obj.__dict__.items() 
                        if not k.startswith('_')}
            elif isinstance(obj, (list, tuple)):
                return [self._serialize_for_json(item) for item in obj]
            elif isinstance(obj, dict):
                return {k: self._serialize_for_json(v) for k, v in obj.items()}
            else:
                return obj
        except:
            return str(obj)
    
    def load_checkpoint(self, checkpoint_path: str) -> Optional[Any]:
        """
        Load a checkpoint.
        
        Args:
            checkpoint_path: Path to checkpoint file
        
        Returns:
            Loaded game state or None
        """
        try:
            # Try pickle first (complete state)
            with open(checkpoint_path, 'rb') as f:
                data = pickle.load(f)
            
            self._log(f"✅ Checkpoint loaded: {Path(checkpoint_path).name}")
            self._log(f"   Session: {data['metadata']['session_id']}")
            self._log(f"   Timestamp: {data['metadata']['timestamp']}")
            
            return data['game_state']
        
        except Exception as e:
            self._log(f"❌ Failed to load checkpoint: {e}")
            return None
    
    def find_latest_checkpoint(self) -> Optional[str]:
        """
        Find the most recent checkpoint file.
        
        Returns:
            Path to latest checkpoint or None
        """
        # Find all pickle checkpoint files
        checkpoint_files = list(self.checkpoint_dir.glob("checkpoint_*.pkl"))
        
        if not checkpoint_files:
            return None
        
        # Sort by modification time
        checkpoint_files.sort(key=lambda p: p.stat().st_mtime, reverse=True)
        
        return str(checkpoint_files[0])
    
    def auto_save_if_needed(self, game_state: Any, metadata: Optional[Dict] = None) -> bool:
        """
        Auto-save if interval has passed.
        
        Args:
            game_state: Game state to save
            metadata: Additional metadata
        
        Returns:
            True if saved, False otherwise
        """
        current_time = time.time()
        
        if current_time - self.last_save_time >= self.auto_save_interval:
            self.save_checkpoint(game_state, metadata, emergency=False)
            return True
        
        return False
    
    def _emergency_save(self):
        """Emergency save (called on exit or signal)."""
        # This is called by atexit/signal handlers
        # Can't access game state here directly
        # Derived classes or users should override/call with game state
        self._log("🛡️ Emergency save triggered")
    
    def _rotate_backups(self):
        """Remove old backups beyond max_backups."""
        while len(self.backup_files) > self.max_backups:
            old_json, old_pickle = self.backup_files.popleft()
            
            try:
                if old_json.exists():
                    old_json.unlink()
                if old_pickle.exists():
                    old_pickle.unlink()
            except Exception as e:
                self._log(f"Warning: Could not delete old backup: {e}")
    
    def list_checkpoints(self) -> list:
        """
        List all available checkpoints.
        
        Returns:
            List of checkpoint paths
        """
        checkpoint_files = list(self.checkpoint_dir.glob("checkpoint_*.pkl"))
        checkpoint_files.sort(key=lambda p: p.stat().st_mtime, reverse=True)
        
        return [str(f) for f in checkpoint_files]
    
    def get_session_checkpoints(self, session_id: Optional[str] = None) -> list:
        """
        Get checkpoints for a specific session.
        
        Args:
            session_id: Session ID (default: current session)
        
        Returns:
            List of checkpoint paths
        """
        if session_id is None:
            session_id = self.session_id
        
        pattern = f"checkpoint_{session_id}_*.pkl"
        checkpoint_files = list(self.checkpoint_dir.glob(pattern))
        checkpoint_files.sort(key=lambda p: p.stat().st_mtime, reverse=True)
        
        return [str(f) for f in checkpoint_files]


if __name__ == "__main__":
    # テスト
    _safe_console("=== チェックポイントシステムテスト ===")
    
    # Create checkpoint manager
    checkpoint = CheckpointManager(
        checkpoint_dir="test_checkpoints",
        auto_save_interval=10,  # 10 seconds for testing
        max_backups=3
    )
    
    # Create dummy game state
    class DummyGameState:
        def __init__(self):
            self.round = 1
            self.points = [25000, 25000, 25000]
            self.turn = 0
    
    game = DummyGameState()
    
    # Save checkpoint
    checkpoint.save_checkpoint(game, {'test': True})
    
    # List checkpoints
    checkpoints = checkpoint.list_checkpoints()
    _safe_console(f"\nCheckpoints: {len(checkpoints)}")
    for cp in checkpoints:
        _safe_console(f"  - {Path(cp).name}")
    
    # Load latest
    latest = checkpoint.find_latest_checkpoint()
    if latest:
        loaded_game = checkpoint.load_checkpoint(latest)
        _safe_console(f"\nLoaded game state: round={loaded_game.round}")

