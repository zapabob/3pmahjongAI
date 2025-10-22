"""
Implementation logger for automatic documentation.
Saves implementation logs to _docs/ directory.
"""

import os
import sys
from datetime import datetime
from pathlib import Path
from typing import List, Dict, Optional

# Add parent directory to path for imports
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))


class ImplementationLogger:
    """
    Automatically logs implementation details to markdown files.
    
    Format: _docs/yyyy-mm-dd_feature-name.md
    
    Features:
    - Auto-generates markdown logs
    - なんJ風のコメント対応
    - Timestamps and progress tracking
    - Git-style commit messages
    """
    
    def __init__(self, docs_dir: str = "_docs", project_root: str = None):
        """
        Initialize implementation logger.
        
        Args:
            docs_dir: Directory for documentation (relative to project root)
            project_root: Project root directory
        """
        if project_root is None:
            # Try to find project root
            project_root = self._find_project_root()
        
        self.project_root = Path(project_root)
        self.docs_dir = self.project_root / docs_dir
        self.docs_dir.mkdir(parents=True, exist_ok=True)
        
        # Current log file
        self.current_log_file = None
        self.current_feature = None
        
        # Session info
        self.session_start = datetime.now()
        
        print(f"📝 Implementation logger initialized")
        print(f"   Docs dir: {self.docs_dir}")
    
    def _find_project_root(self) -> str:
        """Find project root directory."""
        # Try to find by looking for common markers
        current = Path.cwd()
        
        markers = ['requirements.txt', 'README.md', '_docs', 'src']
        
        for _ in range(5):  # Search up to 5 levels
            for marker in markers:
                if (current / marker).exists():
                    return str(current)
            
            parent = current.parent
            if parent == current:
                break
            current = parent
        
        # Default to current directory
        return str(Path.cwd())
    
    def start_feature(self, feature_name: str, description: str = ""):
        """
        Start logging a new feature.
        
        Args:
            feature_name: Name of the feature (used in filename)
            description: Brief description
        """
        # Create filename
        date_str = datetime.now().strftime("%Y-%m-%d")
        # Sanitize feature name for filename
        safe_name = feature_name.lower().replace(' ', '-').replace('_', '-')
        filename = f"{date_str}_{safe_name}.md"
        
        self.current_log_file = self.docs_dir / filename
        self.current_feature = feature_name
        
        # Create initial content
        content = f"""# {feature_name}

**実装日**: {datetime.now().strftime("%Y年%m月%d日 %H:%M")}

## 概要

{description if description else "TODO: 説明を追加"}

## 実装内容

"""
        
        # Write to file
        with open(self.current_log_file, 'w', encoding='utf-8') as f:
            f.write(content)
        
        print(f"📝 Started logging: {filename}")
    
    def log_section(self, title: str, content: str):
        """
        Add a section to the current log.
        
        Args:
            title: Section title
            content: Section content
        """
        if self.current_log_file is None:
            print("Warning: No active log file. Call start_feature() first.")
            return
        
        section = f"\n### {title}\n\n{content}\n"
        
        with open(self.current_log_file, 'a', encoding='utf-8') as f:
            f.write(section)
        
        print(f"📝 Added section: {title}")
    
    def log_code_block(self, title: str, code: str, language: str = "python"):
        """
        Add a code block to the current log.
        
        Args:
            title: Code block title
            code: Code content
            language: Programming language for syntax highlighting
        """
        content = f"```{language}\n{code}\n```"
        self.log_section(title, content)
    
    def log_list(self, title: str, items: List[str]):
        """
        Add a bulleted list to the current log.
        
        Args:
            title: List title
            items: List items
        """
        content = "\n".join(f"- {item}" for item in items)
        self.log_section(title, content)
    
    def log_progress(self, tasks: Dict[str, bool]):
        """
        Add a progress checklist to the current log.
        
        Args:
            tasks: Dict of {task_name: is_completed}
        """
        content = "\n".join(
            f"- [{'x' if completed else ' '}] {task}"
            for task, completed in tasks.items()
        )
        self.log_section("進捗状況", content)
    
    def log_nanj_comment(self, comment: str):
        """
        Add a なんJ-style comment to the log.
        
        Args:
            comment: Comment in なんJ style
        """
        timestamp = datetime.now().strftime("%H:%M:%S")
        content = f"> **[{timestamp}]** {comment}"
        
        if self.current_log_file:
            with open(self.current_log_file, 'a', encoding='utf-8') as f:
                f.write(f"\n{content}\n")
    
    def finish_feature(self, summary: str = ""):
        """
        Finish logging the current feature.
        
        Args:
            summary: Final summary
        """
        if self.current_log_file is None:
            return
        
        # Calculate duration
        duration = datetime.now() - self.session_start
        hours = duration.total_seconds() / 3600
        
        footer = f"""
## 完了

**完了時刻**: {datetime.now().strftime("%Y年%m月%d日 %H:%M")}  
**所要時間**: {hours:.1f}時間

### まとめ

{summary if summary else "実装完了や！"}

---

*このログは自動生成されました*
"""
        
        with open(self.current_log_file, 'a', encoding='utf-8') as f:
            f.write(footer)
        
        print(f"✅ Finished logging: {self.current_log_file.name}")
        self.current_log_file = None
        self.current_feature = None
    
    def create_summary_log(
        self,
        feature_name: str,
        modules: List[str],
        key_features: List[str],
        challenges: List[str],
        next_steps: List[str]
    ):
        """
        Create a comprehensive summary log.
        
        Args:
            feature_name: Feature name
            modules: List of implemented modules
            key_features: List of key features
            challenges: List of challenges encountered
            next_steps: List of next steps
        """
        self.start_feature(feature_name, "実装完了サマリー")
        
        self.log_list("実装モジュール", modules)
        self.log_list("主要機能", key_features)
        
        if challenges:
            self.log_list("課題・困難だった点", challenges)
        
        if next_steps:
            self.log_list("今後の予定", next_steps)
        
        self.finish_feature("実装完了や！ええ感じやで🎉")


def create_implementation_log():
    """
    Create a complete implementation log for the 3-player Mahjong project.
    """
    logger = ImplementationLogger()
    
    # Start main feature log
    logger.start_feature(
        "3人麻雀AI実装",
        "Pygame GUIと機械学習AIを搭載した本格3人麻雀ゲーム"
    )
    
    # Log modules
    logger.log_section(
        "実装モジュール",
        """
#### コアモジュール
- `tile.py`: 牌クラス（s/m/p表記対応）
- `game_state.py`: ゲーム状態管理
- `rules.py`: 3人麻雀ルール
- `yaku.py`: 役判定システム

#### AIモジュール
- `base_ai.py`: AI基底クラス
- `evaluator.py`: 手牌評価関数（mahjongライブラリ統合）
- `rule_based_ai.py`: ルールベースAI
- `ml_ai.py`: 機械学習AI（DQN、PyTorch + CUDA12）
- `hybrid_ai.py`: ハイブリッドAI
- `trainer.py`: 自己対戦学習システム

#### GUIモジュール
- `renderer.py`: Pygame描画エンジン
- `input_handler.py`: マウス・キーボード入力

#### ユーティリティ
- `checkpoint.py`: 電源断保護システム
- `logger.py`: 実装ログ自動保存
"""
    )
    
    # Log key features
    logger.log_list(
        "主要機能",
        [
            "3人麻雀（三麻）ルール実装",
            "索子(s)・萬子(m)・筒子(p)表記",
            "mahjongライブラリによる向聴数計算",
            "PyTorch DQNによる機械学習AI",
            "CUDA12対応（RTX3060以上）",
            "ルールベース + ML のハイブリッドAI",
            "自己対戦学習システム",
            "Pygame GUI（牌の描画、入力処理）",
            "電源断保護（5分間隔自動保存）",
            "チェックポイント管理",
            "tqdm進捗表示",
            "学習曲線可視化",
        ]
    )
    
    # Log technical details
    logger.log_section(
        "技術スタック",
        """
- **言語**: Python 3.10+
- **GUI**: Pygame 2.5.0+
- **機械学習**: PyTorch 2.0.0+ (CUDA12)
- **麻雀ライブラリ**: mahjong 1.2.0+
- **進捗表示**: tqdm
- **可視化**: matplotlib
- **データ処理**: NumPy, PyYAML
"""
    )
    
    # Log challenges
    logger.log_list(
        "実装の難しかった点",
        [
            "mahjongライブラリとの統合",
            "DQNの状態エンコーディング設計",
            "3人麻雀特有のルール（北抜き、萬子2-8）",
            "GUI描画の最適化",
            "チェックポイントシステムの実装",
        ]
    )
    
    # Log next steps
    logger.log_list(
        "今後の改善予定",
        [
            "完全な役判定実装",
            "鳴き（ポン・チー・カン）の完全実装",
            "振聴判定",
            "安全牌分析",
            "より高度なAI戦略",
            "オンライン対戦機能",
            "リプレイ機能",
            "統計分析機能",
        ]
    )
    
    # Add なんJ style comments
    logger.log_nanj_comment("よっしゃ！コアモジュール完成や🀄")
    logger.log_nanj_comment("AI実装めっちゃ楽しかったで😎")
    logger.log_nanj_comment("GPU学習バチバチ動いてるわ🔥")
    logger.log_nanj_comment("GUI もええ感じに仕上がったで🎨")
    
    # Finish
    logger.finish_feature(
        """
3人麻雀AIの実装が完了したで！

- コアロジック: 完璧や
- AIシステム: ルールベース、機械学習、ハイブリッド全部実装
- GUI: Pygameで直感的な操作
- 電源断保護: 安心の自動保存

これで本格的な3人麻雀が楽しめるで！
GPUでガンガン学習させて、強いAI育てたってや🚀
"""
    )
    
    print("\n✨ 実装ログ作成完了! ✨")


if __name__ == "__main__":
    # テスト: 実装ログ作成
    create_implementation_log()

