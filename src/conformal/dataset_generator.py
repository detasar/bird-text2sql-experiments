"""Dataset generator for conformal prediction training.

Generates train/calibration/test splits with balanced positive/negative examples.
"""

from __future__ import annotations

import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from src.conformal.negative_templates import NegativeExampleGenerator, TransformResult


@dataclass
class ConformalExample:
    """A single example for conformal prediction training."""

    question: str
    original_question: str
    db_id: str
    evidence: str
    sql: str
    label: int  # 1 = answerable, 0 = needs clarification
    category: Optional[str] = None  # For negative examples
    category_id: Optional[int] = None
    followup_question: Optional[str] = None
    difficulty: Optional[str] = None
    source_idx: Optional[int] = None  # Index in original dataset


@dataclass
class DatasetSplit:
    """A dataset split with examples."""

    examples: List[ConformalExample]
    positive_count: int
    negative_count: int

    def to_dict(self) -> dict:
        return {
            "examples": [asdict(e) for e in self.examples],
            "positive_count": self.positive_count,
            "negative_count": self.negative_count,
            "total": len(self.examples),
        }

    @classmethod
    def from_dict(cls, data: dict) -> "DatasetSplit":
        examples = [ConformalExample(**e) for e in data["examples"]]
        return cls(
            examples=examples,
            positive_count=data["positive_count"],
            negative_count=data["negative_count"],
        )


class ConformalDatasetGenerator:
    """Generate conformal prediction dataset from BIRD train examples."""

    def __init__(
        self,
        train_data_path: Path,
        output_dir: Path,
        random_seed: int = 42,
    ):
        """Initialize generator.

        Args:
            train_data_path: Path to BIRD train.json
            output_dir: Directory to save generated datasets
            random_seed: Random seed for reproducibility
        """
        self.train_data_path = train_data_path
        self.output_dir = output_dir
        self.random_seed = random_seed
        self.generator = NegativeExampleGenerator()

        random.seed(random_seed)

        # Load train data
        with open(train_data_path, "r") as f:
            self.train_data = json.load(f)

        print(f"Loaded {len(self.train_data)} train examples")

    def generate_all_splits(
        self,
        train_size: Tuple[int, int] = (600, 600),  # (positive, negative)
        cal_size: Tuple[int, int] = (300, 300),
        test_size: Tuple[int, int] = (150, 150),
    ) -> Dict[str, DatasetSplit]:
        """Generate all dataset splits.

        Args:
            train_size: (positive, negative) counts for training
            cal_size: (positive, negative) counts for calibration
            test_size: (positive, negative) counts for test

        Returns:
            Dictionary with 'train', 'calibration', 'test' splits
        """
        # Calculate total needed
        total_pos = train_size[0] + cal_size[0] + test_size[0]
        total_neg = train_size[1] + cal_size[1] + test_size[1]

        print(f"\nGenerating dataset splits:")
        print(f"  Train: {train_size[0]} pos + {train_size[1]} neg = {sum(train_size)}")
        print(f"  Calibration: {cal_size[0]} pos + {cal_size[1]} neg = {sum(cal_size)}")
        print(f"  Test: {test_size[0]} pos + {test_size[1]} neg = {sum(test_size)}")
        print(f"  Total: {total_pos} pos + {total_neg} neg = {total_pos + total_neg}")

        # Shuffle and prepare data
        all_examples = list(enumerate(self.train_data))
        random.shuffle(all_examples)

        # Separate by evidence quality for positive examples
        with_evidence = [
            (idx, ex) for idx, ex in all_examples
            if ex.get("evidence") and ex["evidence"].strip()
        ]
        without_evidence = [
            (idx, ex) for idx, ex in all_examples
            if not ex.get("evidence") or not ex["evidence"].strip()
        ]

        print(f"\n  With evidence: {len(with_evidence)}")
        print(f"  Without evidence: {len(without_evidence)}")

        # Use examples with evidence for positive (clearer questions)
        # Generate negative examples from all data using transformations

        # Allocate positive examples (prioritize those with evidence)
        positive_pool = with_evidence[:total_pos]
        if len(positive_pool) < total_pos:
            # Add some without evidence if needed
            positive_pool.extend(without_evidence[:total_pos - len(positive_pool)])

        # Create positive examples
        positive_examples = []
        for idx, ex in positive_pool:
            positive_examples.append(ConformalExample(
                question=ex["question"],
                original_question=ex["question"],
                db_id=ex["db_id"],
                evidence=ex.get("evidence", ""),
                sql=ex.get("SQL", ""),
                label=1,
                difficulty=ex.get("difficulty", "unknown"),
                source_idx=idx,
            ))

        print(f"\n  Created {len(positive_examples)} positive examples")

        # Generate negative examples with diverse categories
        negative_examples = self._generate_negative_examples(
            all_examples[len(positive_pool):],  # Use remaining examples
            total_neg,
        )

        print(f"  Created {len(negative_examples)} negative examples")

        # Shuffle both pools
        random.shuffle(positive_examples)
        random.shuffle(negative_examples)

        # Split into train/cal/test
        splits = {}

        # Training split
        train_pos = positive_examples[:train_size[0]]
        train_neg = negative_examples[:train_size[1]]
        splits["train"] = DatasetSplit(
            examples=train_pos + train_neg,
            positive_count=len(train_pos),
            negative_count=len(train_neg),
        )
        random.shuffle(splits["train"].examples)

        # Calibration split
        cal_pos = positive_examples[train_size[0]:train_size[0] + cal_size[0]]
        cal_neg = negative_examples[train_size[1]:train_size[1] + cal_size[1]]
        splits["calibration"] = DatasetSplit(
            examples=cal_pos + cal_neg,
            positive_count=len(cal_pos),
            negative_count=len(cal_neg),
        )
        random.shuffle(splits["calibration"].examples)

        # Test split - stratify by difficulty
        test_pos_start = train_size[0] + cal_size[0]
        test_neg_start = train_size[1] + cal_size[1]
        test_pos = positive_examples[test_pos_start:test_pos_start + test_size[0]]
        test_neg = negative_examples[test_neg_start:test_neg_start + test_size[1]]
        splits["test"] = DatasetSplit(
            examples=test_pos + test_neg,
            positive_count=len(test_pos),
            negative_count=len(test_neg),
        )
        random.shuffle(splits["test"].examples)

        return splits

    def _generate_negative_examples(
        self,
        source_examples: List[Tuple[int, dict]],
        count: int,
    ) -> List[ConformalExample]:
        """Generate negative examples using diverse transformation categories.

        Args:
            source_examples: Pool of (idx, example) tuples
            count: Number of negative examples to generate

        Returns:
            List of negative ConformalExample instances
        """
        negative_examples = []
        category_counts = {i: 0 for i in range(1, self.generator.num_categories + 1)}
        target_per_category = count // self.generator.num_categories
        used_questions = set()  # Track used questions to avoid duplicates

        # Round-robin through categories
        category_cycle = list(range(1, self.generator.num_categories + 1))
        random.shuffle(category_cycle)
        cat_idx = 0

        attempts = 0
        max_attempts = len(source_examples) * 4  # Increased attempts

        source_list = list(source_examples)
        source_idx = 0

        while len(negative_examples) < count and attempts < max_attempts:
            attempts += 1
            source_idx = (source_idx + 1) % len(source_list)
            idx, ex = source_list[source_idx]

            # Get current target category
            current_cat = category_cycle[cat_idx]

            # Try to generate negative example
            result = self.generator.generate_with_category(
                ex["question"],
                ex.get("evidence", ""),
                ex.get("SQL", ""),
                current_cat,
            )

            if result is not None and result.modified_question not in used_questions:
                used_questions.add(result.modified_question)
                negative_examples.append(ConformalExample(
                    question=result.modified_question,
                    original_question=result.original_question,
                    db_id=ex["db_id"],
                    evidence=ex.get("evidence", ""),
                    sql=ex.get("SQL", ""),
                    label=0,
                    category=result.category,
                    category_id=result.category_id,
                    followup_question=result.followup_question,
                    difficulty=ex.get("difficulty", "unknown"),
                    source_idx=idx,
                ))
                category_counts[current_cat] += 1

            # Move to next category for diversity
            cat_idx = (cat_idx + 1) % len(category_cycle)

        # Print category distribution
        print("\n  Negative example category distribution:")
        for cat_id, cat_count in sorted(category_counts.items()):
            cat_name = self.generator.get_category_name(cat_id)
            print(f"    {cat_id}. {cat_name}: {cat_count}")

        return negative_examples

    def save_splits(self, splits: Dict[str, DatasetSplit]) -> None:
        """Save dataset splits to disk.

        Args:
            splits: Dictionary of split name to DatasetSplit
        """
        self.output_dir.mkdir(parents=True, exist_ok=True)

        for name, split in splits.items():
            output_path = self.output_dir / f"{name}.json"
            with open(output_path, "w") as f:
                json.dump(split.to_dict(), f, indent=2)
            print(f"Saved {name} split to {output_path}")

    def load_splits(self) -> Dict[str, DatasetSplit]:
        """Load dataset splits from disk.

        Returns:
            Dictionary of split name to DatasetSplit
        """
        splits = {}
        for name in ["train", "calibration", "test"]:
            path = self.output_dir / f"{name}.json"
            if path.exists():
                with open(path, "r") as f:
                    data = json.load(f)
                splits[name] = DatasetSplit.from_dict(data)
                print(f"Loaded {name} split: {len(splits[name].examples)} examples")
        return splits


def main():
    """Generate conformal prediction dataset."""
    from pathlib import Path

    train_path = Path("data/bird/train/train.json")
    output_dir = Path("data/conformal")

    generator = ConformalDatasetGenerator(train_path, output_dir)

    # Generate splits according to requirements:
    # Train: 1200 (600+600), Cal: 600 (300+300), Test: 300 (150+150)
    splits = generator.generate_all_splits(
        train_size=(600, 600),
        cal_size=(300, 300),
        test_size=(150, 150),
    )

    # Save to disk
    generator.save_splits(splits)

    # Print summary
    print("\n" + "=" * 60)
    print("Dataset Generation Summary")
    print("=" * 60)

    for name, split in splits.items():
        print(f"\n{name.upper()}:")
        print(f"  Total: {len(split.examples)}")
        print(f"  Positive (answerable): {split.positive_count}")
        print(f"  Negative (needs clarification): {split.negative_count}")

        # Sample examples
        print("\n  Sample positive:")
        pos_examples = [e for e in split.examples if e.label == 1]
        if pos_examples:
            ex = pos_examples[0]
            print(f"    Q: {ex.question[:80]}...")

        print("\n  Sample negative:")
        neg_examples = [e for e in split.examples if e.label == 0]
        if neg_examples:
            ex = neg_examples[0]
            print(f"    Q: {ex.question[:80]}...")
            print(f"    Category: {ex.category}")
            print(f"    Follow-up: {ex.followup_question}")


if __name__ == "__main__":
    main()
