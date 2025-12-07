"""BIRD dataset loader.

Loads and parses the BIRD benchmark dataset for text-to-SQL evaluation.

BIRD Dataset Structure:
- question: Natural language question
- SQL: Ground truth SQL query
- db_id: Database identifier
- difficulty: simple, moderate, challenging
- evidence: Additional context/hints (optional)
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterator, List, Literal, Optional
import json

from src.config import config

DifficultyLevel = Literal["simple", "moderate", "challenging"]


@dataclass
class BirdExample:
    """Single BIRD benchmark example."""

    question_id: int
    question: str
    sql: str
    db_id: str
    difficulty: DifficultyLevel
    evidence: str = ""

    @classmethod
    def from_dict(cls, data: dict, idx: int) -> "BirdExample":
        """Create BirdExample from raw dict."""
        return cls(
            question_id=data.get("question_id", idx),
            question=data["question"],
            sql=data["SQL"],
            db_id=data["db_id"],
            difficulty=data.get("difficulty", "simple"),
            evidence=data.get("evidence", ""),
        )


class BirdDataLoader:
    """Loader for BIRD benchmark dataset."""

    def __init__(self, data_path: Path | None = None):
        """Initialize loader.

        Args:
            data_path: Path to BIRD data directory. Defaults to config path.
        """
        self.data_path = data_path or config.paths.bird_data
        self._dev_data: list[BirdExample] | None = None
        self._train_data: list[BirdExample] | None = None

    @property
    def dev_json_path(self) -> Path:
        """Path to dev.json file."""
        return self.data_path / "dev" / "dev.json"

    @property
    def train_json_path(self) -> Path:
        """Path to train.json file."""
        return self.data_path / "train" / "train.json"

    @property
    def dev_databases_path(self) -> Path:
        """Path to dev databases directory."""
        return self.data_path / "dev" / "dev_databases"

    @property
    def train_databases_path(self) -> Path:
        """Path to train databases directory."""
        return self.data_path / "train" / "train_databases"

    def load_dev(self, force_reload: bool = False) -> list[BirdExample]:
        """Load development set examples.

        Args:
            force_reload: If True, reload from disk even if cached.

        Returns:
            List of BirdExample objects.
        """
        if self._dev_data is None or force_reload:
            self._dev_data = self._load_json(self.dev_json_path)
        return self._dev_data

    def load_train(self, force_reload: bool = False) -> list[BirdExample]:
        """Load training set examples.

        Args:
            force_reload: If True, reload from disk even if cached.

        Returns:
            List of BirdExample objects.
        """
        if self._train_data is None or force_reload:
            self._train_data = self._load_json(self.train_json_path)
        return self._train_data

    def _load_json(self, path: Path) -> list[BirdExample]:
        """Load examples from JSON file.

        Args:
            path: Path to JSON file.

        Returns:
            List of BirdExample objects.

        Raises:
            FileNotFoundError: If JSON file doesn't exist.
        """
        if not path.exists():
            raise FileNotFoundError(f"BIRD data file not found: {path}")

        with open(path, "r", encoding="utf-8") as f:
            raw_data = json.load(f)

        return [BirdExample.from_dict(item, idx) for idx, item in enumerate(raw_data)]

    def filter_by_database(
        self, examples: list[BirdExample], db_id: str
    ) -> list[BirdExample]:
        """Filter examples by database ID.

        Args:
            examples: List of examples to filter.
            db_id: Database identifier to filter by.

        Returns:
            Filtered list of examples.
        """
        return [ex for ex in examples if ex.db_id == db_id]

    def filter_by_difficulty(
        self, examples: list[BirdExample], difficulty: DifficultyLevel
    ) -> list[BirdExample]:
        """Filter examples by difficulty level.

        Args:
            examples: List of examples to filter.
            difficulty: Difficulty level to filter by.

        Returns:
            Filtered list of examples.
        """
        return [ex for ex in examples if ex.difficulty == difficulty]

    def get_database_ids(self, split: Literal["dev", "train"] = "dev") -> list[str]:
        """Get unique database IDs in a split.

        Args:
            split: Which split to query ('dev' or 'train').

        Returns:
            Sorted list of unique database IDs.
        """
        examples = self.load_dev() if split == "dev" else self.load_train()
        return sorted(set(ex.db_id for ex in examples))

    def get_database_path(
        self, db_id: str, split: Literal["dev", "train"] = "dev"
    ) -> Path:
        """Get path to SQLite database file.

        Args:
            db_id: Database identifier.
            split: Which split the database belongs to.

        Returns:
            Path to the .sqlite file.

        Raises:
            FileNotFoundError: If database doesn't exist.
        """
        base_path = self.dev_databases_path if split == "dev" else self.train_databases_path
        db_path = base_path / db_id / f"{db_id}.sqlite"

        if not db_path.exists():
            raise FileNotFoundError(f"Database not found: {db_path}")

        return db_path

    def iterate_examples(
        self,
        split: Literal["dev", "train"] = "dev",
        db_id: str | None = None,
        difficulty: DifficultyLevel | None = None,
    ) -> Iterator[BirdExample]:
        """Iterate over examples with optional filtering.

        Args:
            split: Which split to iterate ('dev' or 'train').
            db_id: Optional database filter.
            difficulty: Optional difficulty filter.

        Yields:
            BirdExample objects matching filters.
        """
        examples = self.load_dev() if split == "dev" else self.load_train()

        for ex in examples:
            if db_id is not None and ex.db_id != db_id:
                continue
            if difficulty is not None and ex.difficulty != difficulty:
                continue
            yield ex

    def get_statistics(self, split: Literal["dev", "train"] = "dev") -> dict:
        """Get dataset statistics.

        Args:
            split: Which split to analyze.

        Returns:
            Dictionary with statistics.
        """
        examples = self.load_dev() if split == "dev" else self.load_train()

        stats = {
            "total_examples": len(examples),
            "by_database": {},
            "by_difficulty": {"simple": 0, "moderate": 0, "challenging": 0},
        }

        for ex in examples:
            # Count by database
            if ex.db_id not in stats["by_database"]:
                stats["by_database"][ex.db_id] = 0
            stats["by_database"][ex.db_id] += 1

            # Count by difficulty
            if ex.difficulty in stats["by_difficulty"]:
                stats["by_difficulty"][ex.difficulty] += 1

        return stats


# Convenience function
def load_bird_dev() -> list[BirdExample]:
    """Load BIRD dev set with default config."""
    loader = BirdDataLoader()
    return loader.load_dev()


if __name__ == "__main__":
    # Quick test
    from rich.console import Console
    from rich.table import Table

    console = Console()

    loader = BirdDataLoader()

    try:
        examples = loader.load_dev()
        stats = loader.get_statistics("dev")

        console.print(f"\n[bold green]Loaded {stats['total_examples']} examples[/bold green]\n")

        # Difficulty breakdown
        table = Table(title="Difficulty Distribution")
        table.add_column("Difficulty", style="cyan")
        table.add_column("Count", style="magenta")
        table.add_column("Percentage", style="green")

        for diff, count in stats["by_difficulty"].items():
            pct = count / stats["total_examples"] * 100
            table.add_row(diff, str(count), f"{pct:.1f}%")

        console.print(table)

        # Database breakdown (top 5)
        table2 = Table(title="Top 5 Databases by Example Count")
        table2.add_column("Database", style="cyan")
        table2.add_column("Count", style="magenta")

        sorted_dbs = sorted(stats["by_database"].items(), key=lambda x: -x[1])[:5]
        for db, count in sorted_dbs:
            table2.add_row(db, str(count))

        console.print(table2)

        # Sample example
        console.print("\n[bold]Sample Example:[/bold]")
        sample = examples[0]
        console.print(f"  [cyan]Question:[/cyan] {sample.question}")
        console.print(f"  [cyan]DB:[/cyan] {sample.db_id}")
        console.print(f"  [cyan]SQL:[/cyan] {sample.sql}")
        console.print(f"  [cyan]Difficulty:[/cyan] {sample.difficulty}")

        # Check banking databases
        banking_dbs = [db for db in stats["by_database"].keys()
                      if "financ" in db.lower() or "debit" in db.lower()]
        if banking_dbs:
            console.print(f"\n[bold yellow]Banking-related databases:[/bold yellow]")
            for db in banking_dbs:
                console.print(f"  - {db}: {stats['by_database'][db]} examples")

    except FileNotFoundError as e:
        console.print(f"[red]Error: {e}[/red]")
        console.print("[yellow]Run scripts/01_download_bird.py first[/yellow]")
