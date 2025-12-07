"""Negative example generation templates for conformal prediction training.

Each transformer takes a clear question and makes it ambiguous in a specific way.
These 12 distinct categories ensure diverse ambiguity patterns for robust training.
"""

from __future__ import annotations

import random
import re
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple


@dataclass
class TransformResult:
    """Result of a negative transformation."""

    original_question: str
    modified_question: str
    category: str
    category_id: int
    followup_question: str
    transformation_description: str


class BaseTransformer(ABC):
    """Base class for question transformers."""

    category_id: int
    category_name: str

    @abstractmethod
    def transform(self, question: str, evidence: str, sql: str) -> Optional[TransformResult]:
        """Transform a clear question into an ambiguous one.

        Args:
            question: Original question
            evidence: Evidence/hints for the question
            sql: Ground truth SQL

        Returns:
            TransformResult if transformation succeeded, None otherwise
        """
        pass

    @abstractmethod
    def get_followup_question(self, question: str) -> str:
        """Generate appropriate follow-up question for this ambiguity type."""
        pass


class DomainJargonTransformer(BaseTransformer):
    """Category 1: Inject undefined domain jargon/acronyms."""

    category_id = 1
    category_name = "domain_jargon"

    # Common jargon replacements
    JARGON_MAP = {
        "account": ["ACC", "ACCT", "account unit"],
        "transaction": ["TXN", "TX", "movement"],
        "customer": ["CX", "client unit", "patron"],
        "balance": ["BAL", "position", "holding"],
        "loan": ["LN", "credit facility", "financing"],
        "payment": ["PMT", "remittance", "settlement"],
        "amount": ["AMT", "value", "figure"],
        "status": ["STS", "state indicator", "condition code"],
        "date": ["DT", "timestamp", "period marker"],
        "type": ["TYP", "category code", "class indicator"],
    }

    def transform(self, question: str, evidence: str, sql: str) -> Optional[TransformResult]:
        q_lower = question.lower()

        for term, replacements in self.JARGON_MAP.items():
            if term in q_lower:
                jargon = random.choice(replacements)
                # Replace with jargon (case-insensitive)
                pattern = re.compile(re.escape(term), re.IGNORECASE)
                modified = pattern.sub(jargon, question, count=1)

                if modified != question:
                    return TransformResult(
                        original_question=question,
                        modified_question=modified,
                        category=self.category_name,
                        category_id=self.category_id,
                        followup_question=self.get_followup_question(jargon),
                        transformation_description=f"Replaced '{term}' with jargon '{jargon}'"
                    )
        return None

    def get_followup_question(self, jargon: str) -> str:
        return f"What does '{jargon}' refer to in this context?"


class TemporalAmbiguityTransformer(BaseTransformer):
    """Category 2: Make temporal references vague."""

    category_id = 2
    category_name = "temporal_ambiguity"

    TEMPORAL_REPLACEMENTS = [
        (r'\b(in |during )?\d{4}\b', 'recently'),
        (r'\b(in |during )?\d{4}\b', 'in the past'),
        (r'\b(in |during )?\d{4}\b', 'last period'),
        (r'\bjanuary|february|march|april|may|june|july|august|september|october|november|december\b', 'that month', re.IGNORECASE),
        (r'\bq[1-4]\b', 'that quarter', re.IGNORECASE),
        (r'\blast (year|month|week|quarter)\b', 'the previous period', re.IGNORECASE),
        (r'\bthis (year|month|week|quarter)\b', 'the current period', re.IGNORECASE),
    ]

    def transform(self, question: str, evidence: str, sql: str) -> Optional[TransformResult]:
        for pattern, replacement, *flags in self.TEMPORAL_REPLACEMENTS:
            flag = flags[0] if flags else 0
            if re.search(pattern, question, flag):
                modified = re.sub(pattern, replacement, question, count=1, flags=flag)
                if modified != question:
                    return TransformResult(
                        original_question=question,
                        modified_question=modified,
                        category=self.category_name,
                        category_id=self.category_id,
                        followup_question=self.get_followup_question(question),
                        transformation_description=f"Made temporal reference vague with '{replacement}'"
                    )
        return None

    def get_followup_question(self, question: str) -> str:
        return "What specific time period are you referring to?"


class AggregationScopeTransformer(BaseTransformer):
    """Category 3: Make aggregation scope unclear."""

    category_id = 3
    category_name = "aggregation_scope"

    def transform(self, question: str, evidence: str, sql: str) -> Optional[TransformResult]:
        q_lower = question.lower()

        # Look for questions with explicit grouping/filtering
        scope_patterns = [
            (r'\bfor (each|every|all) (\w+)\b', 'overall'),
            (r'\bper (\w+)\b', ''),
            (r'\bby (\w+)\b', ''),
            (r'\bin (\w+) region\b', ''),
            (r'\bfrom (\w+) branch\b', ''),
            (r'\bof (\w+) customers?\b', 'of customers'),
            (r'\bwith (\w+) status\b', ''),
        ]

        for pattern, replacement in scope_patterns:
            match = re.search(pattern, question, re.IGNORECASE)
            if match:
                modified = re.sub(pattern, replacement, question, count=1, flags=re.IGNORECASE)
                modified = re.sub(r'\s+', ' ', modified).strip()
                if modified != question and len(modified) > 10:
                    return TransformResult(
                        original_question=question,
                        modified_question=modified,
                        category=self.category_name,
                        category_id=self.category_id,
                        followup_question=self.get_followup_question(question),
                        transformation_description=f"Removed scope specification"
                    )
        return None

    def get_followup_question(self, question: str) -> str:
        agg_type = "count" if "how many" in question.lower() else "calculation"
        return f"Should this {agg_type} be calculated per group or overall?"


class EntityReferenceTransformer(BaseTransformer):
    """Category 4: Make entity references ambiguous."""

    category_id = 4
    category_name = "entity_reference"

    ENTITY_PATTERNS = [
        (r'\b(id|ID)\s*=?\s*\d+\b', 'the record'),
        (r'\buser\s*\d+\b', 'the user', re.IGNORECASE),
        (r'\bcustomer\s*\d+\b', 'the customer', re.IGNORECASE),
        (r'\baccount\s*\d+\b', 'the account', re.IGNORECASE),
        (r'"[^"]+"\s*(movie|film|title)', 'that movie'),
        (r"'[^']+'\s*(movie|film|title)", 'that movie'),
        (r'\bnamed\s+"[^"]+"\b', 'with that name'),
        (r"\bnamed\s+'[^']+'\b", 'with that name'),
    ]

    def transform(self, question: str, evidence: str, sql: str) -> Optional[TransformResult]:
        for pattern, replacement, *flags in self.ENTITY_PATTERNS:
            flag = flags[0] if flags else 0
            if re.search(pattern, question, flag):
                modified = re.sub(pattern, replacement, question, count=1, flags=flag)
                if modified != question:
                    return TransformResult(
                        original_question=question,
                        modified_question=modified,
                        category=self.category_name,
                        category_id=self.category_id,
                        followup_question=self.get_followup_question(question),
                        transformation_description=f"Made entity reference generic"
                    )
        return None

    def get_followup_question(self, question: str) -> str:
        return "Which specific entity are you referring to? Please provide an ID or name."


class ComparisonBaselineTransformer(BaseTransformer):
    """Category 5: Remove comparison thresholds."""

    category_id = 5
    category_name = "comparison_baseline"

    COMPARISON_PATTERNS = [
        (r'\b(greater|more|higher|larger|bigger)\s+than\s+\d+', 'high'),
        (r'\b(less|lower|smaller|fewer)\s+than\s+\d+', 'low'),
        (r'\babove\s+\d+', 'above average'),
        (r'\bbelow\s+\d+', 'below average'),
        (r'\bat least\s+\d+', 'many'),
        (r'\bat most\s+\d+', 'few'),
        (r'\bbetween\s+\d+\s+and\s+\d+', 'in a range'),
        (r'\b>\s*\d+', 'high'),
        (r'\b<\s*\d+', 'low'),
        (r'\b>=\s*\d+', 'at least some'),
        (r'\b<=\s*\d+', 'at most some'),
    ]

    def transform(self, question: str, evidence: str, sql: str) -> Optional[TransformResult]:
        for pattern, replacement in self.COMPARISON_PATTERNS:
            if re.search(pattern, question, re.IGNORECASE):
                modified = re.sub(pattern, replacement, question, count=1, flags=re.IGNORECASE)
                if modified != question:
                    return TransformResult(
                        original_question=question,
                        modified_question=modified,
                        category=self.category_name,
                        category_id=self.category_id,
                        followup_question=self.get_followup_question(question),
                        transformation_description=f"Replaced numeric threshold with qualitative term"
                    )
        return None

    def get_followup_question(self, question: str) -> str:
        return "What numeric threshold would you consider appropriate?"


class ColumnMappingTransformer(BaseTransformer):
    """Category 6: Use synonyms that could map to multiple columns."""

    category_id = 6
    category_name = "column_mapping"

    COLUMN_SYNONYMS = {
        "creation date": "when it started",
        "open date": "when it opened",
        "start date": "the beginning",
        "end date": "when it finished",
        "the balance": "the amount",
        "the amount": "the value",
        "the total": "the sum",
        "the count": "the number",
        "the name": "the identifier",
        "the title": "what it's called",
        "description": "the details",
        "the status": "the current state",
        "the type": "the category",
    }

    def transform(self, question: str, evidence: str, sql: str) -> Optional[TransformResult]:
        q_lower = question.lower()

        for original, replacement in self.COLUMN_SYNONYMS.items():
            # Use word boundary to avoid partial matches
            pattern = re.compile(r'\b' + re.escape(original) + r'\b', re.IGNORECASE)
            if pattern.search(question):
                modified = pattern.sub(replacement, question, count=1)
                if modified != question:
                    return TransformResult(
                        original_question=question,
                        modified_question=modified,
                        category=self.category_name,
                        category_id=self.category_id,
                        followup_question=self.get_followup_question(original),
                        transformation_description=f"Replaced '{original}' with vague '{replacement}'"
                    )
        return None

    def get_followup_question(self, term: str) -> str:
        return f"Which specific field are you asking about - could you clarify what '{term}' means?"


class BooleanLogicTransformer(BaseTransformer):
    """Category 7: Make AND/OR logic ambiguous."""

    category_id = 7
    category_name = "boolean_logic"

    def transform(self, question: str, evidence: str, sql: str) -> Optional[TransformResult]:
        # Look for explicit AND/OR patterns
        if ' and ' in question.lower():
            # Add ambiguity by restructuring
            modified = question.replace(' and ', ', as well as ')
            if modified != question:
                return TransformResult(
                    original_question=question,
                    modified_question=modified + " or either one",
                    category=self.category_name,
                    category_id=self.category_id,
                    followup_question=self.get_followup_question(question),
                    transformation_description="Made AND/OR logic unclear"
                )

        # Check for multiple conditions
        if ' with ' in question.lower() and (' who ' in question.lower() or ' that ' in question.lower()):
            modified = question + " (or partially matching)"
            return TransformResult(
                original_question=question,
                modified_question=modified,
                category=self.category_name,
                category_id=self.category_id,
                followup_question=self.get_followup_question(question),
                transformation_description="Added ambiguous matching criteria"
            )

        return None

    def get_followup_question(self, question: str) -> str:
        return "Should all conditions be met (AND) or just any of them (OR)?"


class NullHandlingTransformer(BaseTransformer):
    """Category 8: Add NULL/missing value ambiguity."""

    category_id = 8
    category_name = "null_handling"

    def transform(self, question: str, evidence: str, sql: str) -> Optional[TransformResult]:
        agg_words = ['average', 'sum', 'count', 'total', 'how many', 'percentage']
        q_lower = question.lower()

        if any(agg in q_lower for agg in agg_words):
            modified = question + " (including incomplete records?)"
            return TransformResult(
                original_question=question,
                modified_question=modified,
                category=self.category_name,
                category_id=self.category_id,
                followup_question=self.get_followup_question(question),
                transformation_description="Added NULL handling ambiguity"
            )
        return None

    def get_followup_question(self, question: str) -> str:
        return "Should records with missing/unknown values be included or excluded?"


class ImplicitFilterTransformer(BaseTransformer):
    """Category 9: Remove explicit filters."""

    category_id = 9
    category_name = "implicit_filter"

    FILTER_PATTERNS = [
        (r'\bwhere\s+\w+\s*=\s*["\']?[\w\s]+["\']?\b', ''),
        (r'\bwith status\s+["\']?\w+["\']?\b', ''),
        (r'\bfrom\s+the\s+\w+\s+department\b', ''),
        (r'\bin\s+the\s+\w+\s+region\b', ''),
        (r'\bactive\s+', ''),
        (r'\bvalid\s+', ''),
        (r'\bcurrent\s+', ''),
    ]

    def transform(self, question: str, evidence: str, sql: str) -> Optional[TransformResult]:
        for pattern, replacement in self.FILTER_PATTERNS:
            if re.search(pattern, question, re.IGNORECASE):
                modified = re.sub(pattern, replacement, question, count=1, flags=re.IGNORECASE)
                modified = re.sub(r'\s+', ' ', modified).strip()
                if modified != question and len(modified) > 15:
                    return TransformResult(
                        original_question=question,
                        modified_question=modified,
                        category=self.category_name,
                        category_id=self.category_id,
                        followup_question=self.get_followup_question(question),
                        transformation_description="Removed explicit filter"
                    )
        return None

    def get_followup_question(self, question: str) -> str:
        return "Should any specific filtering criteria be applied (status, region, type)?"


class MultiTableJoinTransformer(BaseTransformer):
    """Category 10: Make join relationships unclear."""

    category_id = 10
    category_name = "multi_table_join"

    def transform(self, question: str, evidence: str, sql: str) -> Optional[TransformResult]:
        # Check if SQL has JOINs
        if 'JOIN' in sql.upper() or 'join' in sql.lower():
            relationship_words = ['their', 'its', 'associated', 'related', 'corresponding']

            for word in relationship_words:
                if word in question.lower():
                    modified = re.sub(
                        rf'\b{word}\b',
                        'the linked',
                        question,
                        count=1,
                        flags=re.IGNORECASE
                    )
                    if modified != question:
                        return TransformResult(
                            original_question=question,
                            modified_question=modified + " (through which relationship?)",
                            category=self.category_name,
                            category_id=self.category_id,
                            followup_question=self.get_followup_question(question),
                            transformation_description="Made table relationship unclear"
                        )
        return None

    def get_followup_question(self, question: str) -> str:
        return "Which relationship/table should be used to connect these entities?"


class OutputFormatTransformer(BaseTransformer):
    """Category 11: Make expected output format unclear."""

    category_id = 11
    category_name = "output_format"

    FORMAT_REPLACEMENTS = {
        'the percentage': 'how common',
        'percentage of': 'proportion of',
        'the ratio': 'the proportion',
        'the count': 'the amount',
        'how many': 'what about',
        'list all': 'show',
        'number of': 'amount of',
    }

    def transform(self, question: str, evidence: str, sql: str) -> Optional[TransformResult]:
        q_lower = question.lower()

        for original, replacement in self.FORMAT_REPLACEMENTS.items():
            # Use word boundary pattern
            pattern = re.compile(r'\b' + re.escape(original) + r'\b', re.IGNORECASE)
            if pattern.search(question):
                modified = pattern.sub(replacement, question, count=1)
                if modified != question:
                    return TransformResult(
                        original_question=question,
                        modified_question=modified,
                        category=self.category_name,
                        category_id=self.category_id,
                        followup_question=self.get_followup_question(original),
                        transformation_description=f"Made output format unclear by replacing '{original}'"
                    )
        return None

    def get_followup_question(self, term: str) -> str:
        return "What format would you like the result in - count, percentage, list, or detailed breakdown?"


class CaseSensitivityTransformer(BaseTransformer):
    """Category 12: Make value matching criteria unclear."""

    category_id = 12
    category_name = "case_sensitivity"

    def transform(self, question: str, evidence: str, sql: str) -> Optional[TransformResult]:
        # Look for quoted values
        quoted_pattern = r'["\']([^"\']+)["\']'
        match = re.search(quoted_pattern, question)

        if match:
            value = match.group(1)
            # Replace with vague reference - use string replace to avoid regex issues
            full_match = match.group(0)
            modified = question.replace(full_match, f'matching "{value}" or similar', 1)
            return TransformResult(
                original_question=question,
                modified_question=modified,
                category=self.category_name,
                category_id=self.category_id,
                followup_question=self.get_followup_question(value),
                transformation_description="Made value matching criteria vague"
            )
        return None

    def get_followup_question(self, value: str) -> str:
        # Escape any potentially problematic characters in the value
        safe_value = value.replace("'", "").replace('"', '')[:30]
        return f"Should the match be exact or include variations of '{safe_value}'?"


class NegativeExampleGenerator:
    """Generate negative examples using 12 distinct transformation categories."""

    def __init__(self):
        self.transformers: List[BaseTransformer] = [
            DomainJargonTransformer(),
            TemporalAmbiguityTransformer(),
            AggregationScopeTransformer(),
            EntityReferenceTransformer(),
            ComparisonBaselineTransformer(),
            ColumnMappingTransformer(),
            BooleanLogicTransformer(),
            NullHandlingTransformer(),
            ImplicitFilterTransformer(),
            MultiTableJoinTransformer(),
            OutputFormatTransformer(),
            CaseSensitivityTransformer(),
        ]

    @property
    def num_categories(self) -> int:
        return len(self.transformers)

    def generate(
        self,
        question: str,
        evidence: str,
        sql: str,
        category_idx: Optional[int] = None
    ) -> Optional[TransformResult]:
        """Transform a positive example into a negative one.

        Args:
            question: Original clear question
            evidence: Evidence/hints
            sql: Ground truth SQL
            category_idx: Specific category to use (cycles through if None)

        Returns:
            TransformResult if successful, None otherwise
        """
        if category_idx is not None:
            transformer = self.transformers[category_idx % len(self.transformers)]
            return transformer.transform(question, evidence, sql)

        # Try all transformers until one succeeds
        random.shuffle(self.transformers)
        for transformer in self.transformers:
            result = transformer.transform(question, evidence, sql)
            if result is not None:
                return result

        return None

    def generate_with_category(
        self,
        question: str,
        evidence: str,
        sql: str,
        category_id: int
    ) -> Optional[TransformResult]:
        """Generate negative example using specific category."""
        for transformer in self.transformers:
            if transformer.category_id == category_id:
                return transformer.transform(question, evidence, sql)
        return None

    def get_category_name(self, category_id: int) -> str:
        """Get category name by ID."""
        for transformer in self.transformers:
            if transformer.category_id == category_id:
                return transformer.category_name
        return "unknown"


if __name__ == "__main__":
    # Test the transformers
    generator = NegativeExampleGenerator()

    test_cases = [
        {
            "question": "How many accounts were created in 2020?",
            "evidence": "created refers to open_date",
            "sql": "SELECT COUNT(*) FROM accounts WHERE strftime('%Y', open_date) = '2020'"
        },
        {
            "question": "What is the average balance for accounts with balance greater than 1000?",
            "evidence": "",
            "sql": "SELECT AVG(balance) FROM accounts WHERE balance > 1000"
        },
        {
            "question": "List all customers with their account balances",
            "evidence": "",
            "sql": "SELECT c.name, a.balance FROM customers c JOIN accounts a ON c.id = a.customer_id"
        },
    ]

    print("Testing Negative Example Generator")
    print("=" * 60)

    for i, case in enumerate(test_cases):
        print(f"\n[Test Case {i+1}]")
        print(f"Original: {case['question']}")

        for cat_id in range(1, generator.num_categories + 1):
            result = generator.generate_with_category(
                case['question'],
                case['evidence'],
                case['sql'],
                cat_id
            )
            if result:
                print(f"\n  Category {cat_id} ({result.category}):")
                print(f"    Modified: {result.modified_question}")
                print(f"    Follow-up: {result.followup_question}")
