"""
Tokenizer Agent

Tokenizes natural language questions for text-to-SQL processing.
Handles:
- Word tokenization
- Compound term preservation
- Number and date token identification
- Punctuation handling
"""

import re
import logging
from typing import Dict, Any, List, Tuple

from src.agents.base import StatelessAgent, AgentResponse
from src.config import Config


class Tokenizer(StatelessAgent):
    """
    Agent for tokenizing natural language questions.

    This is a stateless agent that uses rule-based tokenization
    with support for compound terms from domain context.
    """

    # Common compound terms for SQL queries
    DEFAULT_COMPOUNDS = [
        "how many",
        "how much",
        "what is",
        "what are",
        "which one",
        "which ones",
        "at least",
        "at most",
        "more than",
        "less than",
        "greater than",
        "equal to",
        "not equal",
        "group by",
        "order by",
        "sort by",
        "per year",
        "per month",
        "per day",
        "year over year",
        "month over month",
        "on average",
        "in total",
        "the most",
        "the least",
        "top 10",
        "top 5",
        "last year",
        "this year",
        "current year",
        "previous year",
        "last month",
        "first name",
        "last name",
        "full name",
        "credit card",
        "bank account",
        "account number",
        "transaction type",
        "transaction date",
        "account balance"
    ]

    def __init__(
        self,
        config: Config = None,
        logger: logging.Logger = None,
        additional_compounds: List[str] = None
    ):
        """
        Initialize the tokenizer.

        Args:
            config: Pipeline configuration
            logger: Optional logger instance
            additional_compounds: Additional compound terms to preserve
        """
        super().__init__(config=config, task_type="tokenizer", logger=logger)
        self.compounds = set(self.DEFAULT_COMPOUNDS)
        if additional_compounds:
            self.compounds.update(c.lower() for c in additional_compounds)

        # Sort by length (longest first) for greedy matching
        self._sorted_compounds = sorted(self.compounds, key=len, reverse=True)

        # Compile regex patterns
        self._compile_patterns()

    def _compile_patterns(self):
        """Compile regex patterns for tokenization."""
        self.patterns = {
            # Numbers (including decimals and negative)
            "number": re.compile(r'-?\d+\.?\d*'),
            # Dates in various formats
            "date": re.compile(
                r'\d{4}[-/]\d{1,2}[-/]\d{1,2}|'  # YYYY-MM-DD
                r'\d{1,2}[-/]\d{1,2}[-/]\d{2,4}|'  # MM/DD/YYYY
                r'(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\.?\s+\d{1,2},?\s+\d{4}|'  # Month DD, YYYY
                r'\d{1,2}\s+(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\.?\s+\d{4}',  # DD Month YYYY
                re.IGNORECASE
            ),
            # Words (including underscores for column names)
            "word": re.compile(r"[a-zA-Z_][a-zA-Z0-9_]*'?[a-zA-Z]*"),
            # Quoted strings
            "quoted": re.compile(r'"[^"]*"|\'[^\']*\''),
            # Punctuation
            "punctuation": re.compile(r'[.,;:!?()[\]{}]'),
            # Operators
            "operator": re.compile(r'[<>=!]+|/|\*|\+|-'),
        }

    def process(self, state: Dict[str, Any]) -> AgentResponse:
        """
        Tokenize the question.

        Expected state keys:
            - question: Natural language question
            - DOMAIN_CONTEXT (optional): For additional compound terms

        Returns:
            AgentResponse with tokens data
        """
        # Validate required state
        error = self.validate_state_requirements(state, ["question"])
        if error:
            return AgentResponse(success=False, data={}, error=error)

        question = state["question"]

        # Get compound terms from domain context if available
        domain_context = state.get("DOMAIN_CONTEXT", {})
        context_compounds = domain_context.get("compound_terms", [])

        try:
            result = self._tokenize(question, context_compounds)
            return AgentResponse(
                success=True,
                data={"tokens": result}
            )
        except Exception as e:
            self.logger.exception(f"Failed to tokenize: {question[:50]}...")
            return AgentResponse(
                success=False,
                data={},
                error=f"Tokenization failed: {str(e)}"
            )

    def get_state_updates(self, response: AgentResponse) -> Dict[str, Any]:
        """Convert response to state updates."""
        if response.success:
            return {"tokens": response.data.get("tokens", {})}
        return {}

    def _tokenize(
        self,
        question: str,
        additional_compounds: List[str] = None
    ) -> Dict[str, Any]:
        """
        Tokenize a question string.

        Args:
            question: Question to tokenize
            additional_compounds: Additional compound terms

        Returns:
            Tokenization result dictionary
        """
        # Merge compounds
        all_compounds = list(self.compounds)
        if additional_compounds:
            all_compounds.extend(c.lower() for c in additional_compounds)
        sorted_compounds = sorted(set(all_compounds), key=len, reverse=True)

        # First pass: identify and protect compound terms
        protected = question
        compound_markers = {}

        for i, compound in enumerate(sorted_compounds):
            marker = f"__COMPOUND_{i}__"
            pattern = re.compile(re.escape(compound), re.IGNORECASE)

            if pattern.search(protected):
                # Find actual text
                match = pattern.search(protected)
                if match:
                    original = match.group()
                    compound_markers[marker] = {
                        "text": original,
                        "compound": compound
                    }
                    protected = pattern.sub(marker, protected, count=1)

        # Second pass: tokenize the protected string
        tokens = []
        position = 0

        # Extract quoted strings first
        quoted_matches = list(self.patterns["quoted"].finditer(protected))
        for match in quoted_matches:
            tokens.append({
                "text": match.group().strip("'\""),
                "token_type": "QUOTED",
                "original": match.group(),
                "position": match.start()
            })

        # Remove quoted strings for further processing
        for match in reversed(quoted_matches):
            protected = protected[:match.start()] + " " + protected[match.end():]

        # Extract dates
        date_matches = list(self.patterns["date"].finditer(protected))
        for match in date_matches:
            tokens.append({
                "text": match.group(),
                "token_type": "DATE",
                "original": match.group(),
                "position": match.start()
            })

        # Remove dates for further processing
        for match in reversed(date_matches):
            protected = protected[:match.start()] + " " + protected[match.end():]

        # Extract numbers
        number_matches = list(self.patterns["number"].finditer(protected))
        for match in number_matches:
            # Don't match if it's part of a compound marker
            if "__COMPOUND_" not in protected[max(0, match.start()-10):match.end()+10]:
                tokens.append({
                    "text": match.group(),
                    "token_type": "NUMBER",
                    "original": match.group(),
                    "position": match.start()
                })

        # Tokenize remaining text
        words = self.patterns["word"].findall(protected)
        for word in words:
            # Check if it's a compound marker
            if word.startswith("__COMPOUND_") and word in compound_markers:
                info = compound_markers[word]
                tokens.append({
                    "text": info["text"],
                    "token_type": "COMPOUND",
                    "original": info["text"],
                    "position": -1
                })
            else:
                tokens.append({
                    "text": word,
                    "token_type": "WORD",
                    "original": word,
                    "position": -1
                })

        # Extract punctuation
        punct_matches = list(self.patterns["punctuation"].finditer(question))
        for match in punct_matches:
            tokens.append({
                "text": match.group(),
                "token_type": "PUNCTUATION",
                "original": match.group(),
                "position": match.start()
            })

        # Sort by position (approximately - compounds don't have exact position)
        tokens.sort(key=lambda t: t["position"] if t["position"] >= 0 else float('inf'))

        # Extract identified compounds
        compounds_found = [
            compound_markers[m]["compound"]
            for m in compound_markers
        ]

        # Create normalized question
        normalized_words = [t["text"].lower() for t in tokens if t["token_type"] in ["WORD", "COMPOUND", "QUOTED"]]
        normalized_question = " ".join(normalized_words)

        return {
            "tokens": tokens,
            "compounds": compounds_found,
            "normalized_question": normalized_question,
            "token_count": len(tokens),
            "word_count": len([t for t in tokens if t["token_type"] in ["WORD", "COMPOUND"]])
        }

    def format_tokens_for_prompt(self, tokens_result: Dict[str, Any]) -> str:
        """
        Format tokenization results for LLM prompts.

        Args:
            tokens_result: Tokenization result dictionary

        Returns:
            Formatted string
        """
        lines = ["TOKENIZATION:"]

        tokens = tokens_result.get("tokens", [])
        compounds = tokens_result.get("compounds", [])

        # Show tokens
        token_strs = []
        for t in tokens:
            if t["token_type"] in ["WORD", "COMPOUND", "NUMBER", "DATE", "QUOTED"]:
                token_strs.append(f"{t['text']}[{t['token_type'][:3]}]")
        lines.append(f"  Tokens: {' '.join(token_strs)}")

        # Show compounds
        if compounds:
            lines.append(f"  Compounds: {', '.join(compounds)}")

        # Show normalized
        lines.append(f"  Normalized: {tokens_result.get('normalized_question', '')}")

        return "\n".join(lines)
