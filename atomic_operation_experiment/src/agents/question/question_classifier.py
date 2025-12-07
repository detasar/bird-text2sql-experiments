"""
Question Classifier Agent

Classifies natural language questions into SQL query types.
Determines:
- Question type (COUNT, SUM, AVG, LIST, etc.)
- Result cardinality (scalar, single row, multi row)
- Aggregation scope (global, grouped, none)
- SQL template hints
"""

import re
import logging
from typing import Dict, Any, List, Tuple, Optional

from src.agents.base import LLMAgent, AgentResponse
from src.config import Config
from src.state import QuestionType, ResultCardinality


class QuestionClassifier(LLMAgent):
    """
    Agent for classifying question types for SQL generation.

    Uses both rule-based patterns and LLM for classification.
    """

    SYSTEM_PROMPT = """You are a question classifier for text-to-SQL systems.
Your task is to analyze a natural language question and determine:

1. QUESTION_TYPE: The primary type of SQL query needed
   - COUNT_QUERY: Questions asking "how many" or counting entities
   - SUM_QUERY: Questions asking for totals or sums
   - AVG_QUERY: Questions asking for averages
   - MAX_QUERY: Questions asking for maximum values or "most"
   - MIN_QUERY: Questions asking for minimum values or "least"
   - LIST_QUERY: Questions asking to list or show multiple items
   - SINGLE_QUERY: Questions asking for a specific single value
   - BOOLEAN_QUERY: Questions asking yes/no or existence
   - COMPARE_QUERY: Questions comparing values across groups
   - RATIO_QUERY: Questions asking for percentages or ratios

2. RESULT_CARDINALITY: What the result should look like
   - SCALAR: Single numeric value
   - SINGLE_ROW: One row with multiple columns
   - MULTI_ROW: Multiple rows
   - BOOLEAN: Yes/No or True/False

3. AGGREGATION_SCOPE: How aggregation should be applied
   - GLOBAL: Aggregate over entire dataset
   - GROUPED: Aggregate per group (GROUP BY needed)
   - NONE: No aggregation

4. Expected output and SQL template hint

Respond in JSON format."""

    OUTPUT_FORMAT = """{
  "question_type": "COUNT_QUERY|SUM_QUERY|...",
  "secondary_types": ["optional secondary types"],
  "result_cardinality": "SCALAR|SINGLE_ROW|MULTI_ROW|BOOLEAN",
  "aggregation_scope": "GLOBAL|GROUPED|NONE",
  "expected_output_description": "description of expected result",
  "sql_template_hint": "SELECT COUNT(*) FROM... or similar",
  "confidence": 0.0-1.0
}"""

    # Rule-based patterns for quick classification
    PATTERNS = {
        QuestionType.COUNT_QUERY: [
            r"\bhow many\b",
            r"\bcount\b",
            r"\bnumber of\b",
            r"\btotal\s+(?:number|count)\b",
        ],
        QuestionType.SUM_QUERY: [
            r"\btotal\s+(?:amount|value|sum)\b",
            r"\bsum\s+of\b",
            r"\bhow much\b.*\btotal\b",
            r"\bwhat\s+is\s+the\s+total\b",
        ],
        QuestionType.AVG_QUERY: [
            r"\baverage\b",
            r"\bmean\b",
            r"\bon\s+average\b",
        ],
        QuestionType.MAX_QUERY: [
            r"\bmaximum\b",
            r"\bhighest\b",
            r"\bmost\b",
            r"\btop\s+\d+\b",
            r"\bgreatest\b",
            r"\blargest\b",
        ],
        QuestionType.MIN_QUERY: [
            r"\bminimum\b",
            r"\blowest\b",
            r"\bleast\b",
            r"\bsmallest\b",
            r"\bbottom\s+\d+\b",
        ],
        QuestionType.LIST_QUERY: [
            r"\blist\b",
            r"\bshow\b",
            r"\bwhat\s+are\b",
            r"\bwhich\b.*\bnames?\b",
            r"\ball\s+the\b",
            r"\bfind\s+all\b",
        ],
        QuestionType.SINGLE_QUERY: [
            r"\bwhat\s+is\s+the\s+name\b",
            r"\bwho\s+is\b",
            r"\bwhich\s+one\b",
            r"\bfind\s+the\b",
        ],
        QuestionType.BOOLEAN_QUERY: [
            r"\bis\s+there\b",
            r"\bare\s+there\b",
            r"\bdoes\b.*\bexist\b",
            r"\bdid\b.*\bhave\b",
            r"\bhas\b.*\bever\b",
        ],
        QuestionType.COMPARE_QUERY: [
            r"\bcompare\b",
            r"\bdifference\s+between\b",
            r"\bvs\b",
            r"\bversus\b",
            r"\bmore\s+than\b.*\bor\b",
        ],
        QuestionType.RATIO_QUERY: [
            r"\bpercentage\b",
            r"\bpercent\b",
            r"\bratio\b",
            r"\bproportion\b",
            r"\bfraction\b",
            r"\b%\b",
        ],
    }

    def __init__(
        self,
        config: Config = None,
        logger: logging.Logger = None
    ):
        """
        Initialize the question classifier.

        Args:
            config: Pipeline configuration
            logger: Optional logger instance
        """
        super().__init__(
            config=config,
            task_type="question_classifier",
            logger=logger,
            system_prompt=self.SYSTEM_PROMPT
        )

        # Compile patterns
        self._compiled_patterns = {
            qtype: [re.compile(p, re.IGNORECASE) for p in patterns]
            for qtype, patterns in self.PATTERNS.items()
        }

    def process(self, state: Dict[str, Any]) -> AgentResponse:
        """
        Classify the question.

        Expected state keys:
            - question: Natural language question
            - tokens (optional): Tokenization result

        Returns:
            AgentResponse with question_type data
        """
        # Validate required state
        error = self.validate_state_requirements(state, ["question"])
        if error:
            return AgentResponse(success=False, data={}, error=error)

        question = state["question"]

        try:
            # Try rule-based first
            rule_result = self._rule_based_classify(question)

            # If confident, use rule-based result
            if rule_result and rule_result.get("confidence", 0) >= 0.8:
                return AgentResponse(
                    success=True,
                    data={"question_type": rule_result}
                )

            # Otherwise, use LLM
            llm_result = self._llm_classify(question, state)

            # Merge results
            if rule_result:
                final_result = self._merge_classifications(rule_result, llm_result)
            else:
                final_result = llm_result

            return AgentResponse(
                success=True,
                data={"question_type": final_result}
            )

        except Exception as e:
            self.logger.exception(f"Failed to classify: {question[:50]}...")
            return AgentResponse(
                success=False,
                data={},
                error=f"Classification failed: {str(e)}"
            )

    def get_state_updates(self, response: AgentResponse) -> Dict[str, Any]:
        """Convert response to state updates."""
        if response.success:
            return {"question_type": response.data.get("question_type", {})}
        return {}

    def _rule_based_classify(self, question: str) -> Optional[Dict[str, Any]]:
        """
        Classify using rule-based patterns.

        Args:
            question: Question string

        Returns:
            Classification result or None
        """
        matches = {}

        for qtype, patterns in self._compiled_patterns.items():
            match_count = sum(1 for p in patterns if p.search(question))
            if match_count > 0:
                matches[qtype] = match_count

        if not matches:
            return None

        # Get primary type (most matches)
        primary_type = max(matches, key=matches.get)
        match_count = matches[primary_type]

        # Calculate confidence based on match count and uniqueness
        total_matches = sum(matches.values())
        confidence = min(0.5 + (match_count / max(total_matches, 1)) * 0.4, 0.9)

        # Determine secondary types
        secondary = [qtype for qtype in matches if qtype != primary_type]

        # Infer cardinality and aggregation
        cardinality = self._infer_cardinality(primary_type, question)
        aggregation = self._infer_aggregation(primary_type, question)

        return {
            "question_type": primary_type.value,
            "secondary_types": [s.value for s in secondary],
            "result_cardinality": cardinality.value,
            "aggregation_scope": aggregation,
            "expected_output_description": self._describe_output(primary_type, cardinality),
            "sql_template_hint": self._get_template_hint(primary_type),
            "confidence": confidence
        }

    def _infer_cardinality(
        self,
        question_type: QuestionType,
        question: str
    ) -> ResultCardinality:
        """Infer result cardinality from question type."""
        # Scalar types
        if question_type in [
            QuestionType.COUNT_QUERY,
            QuestionType.SUM_QUERY,
            QuestionType.AVG_QUERY,
        ]:
            # Check for grouping indicators
            if re.search(r'\bper\b|\beach\b|\bby\b|\bfor\s+each\b', question, re.IGNORECASE):
                return ResultCardinality.MULTI_ROW
            return ResultCardinality.SCALAR

        if question_type in [QuestionType.MAX_QUERY, QuestionType.MIN_QUERY]:
            # "top N" indicates multiple rows
            if re.search(r'\btop\s+\d+\b|\bbottom\s+\d+\b', question, re.IGNORECASE):
                return ResultCardinality.MULTI_ROW
            return ResultCardinality.SINGLE_ROW

        if question_type == QuestionType.BOOLEAN_QUERY:
            return ResultCardinality.BOOLEAN

        if question_type == QuestionType.LIST_QUERY:
            return ResultCardinality.MULTI_ROW

        if question_type == QuestionType.SINGLE_QUERY:
            return ResultCardinality.SINGLE_ROW

        if question_type in [QuestionType.COMPARE_QUERY, QuestionType.RATIO_QUERY]:
            return ResultCardinality.MULTI_ROW

        return ResultCardinality.MULTI_ROW

    def _infer_aggregation(self, question_type: QuestionType, question: str) -> str:
        """Infer aggregation scope from question type."""
        # Check for grouping indicators
        has_grouping = bool(re.search(
            r'\bper\b|\beach\b|\bby\b|\bfor\s+each\b|\bgroup\b',
            question,
            re.IGNORECASE
        ))

        if question_type in [
            QuestionType.COUNT_QUERY,
            QuestionType.SUM_QUERY,
            QuestionType.AVG_QUERY,
            QuestionType.MAX_QUERY,
            QuestionType.MIN_QUERY,
        ]:
            return "GROUPED" if has_grouping else "GLOBAL"

        if question_type == QuestionType.RATIO_QUERY:
            return "GLOBAL"

        return "NONE"

    def _describe_output(
        self,
        question_type: QuestionType,
        cardinality: ResultCardinality
    ) -> str:
        """Describe expected output."""
        descriptions = {
            (QuestionType.COUNT_QUERY, ResultCardinality.SCALAR): "A single count number",
            (QuestionType.COUNT_QUERY, ResultCardinality.MULTI_ROW): "Counts grouped by category",
            (QuestionType.SUM_QUERY, ResultCardinality.SCALAR): "A single sum value",
            (QuestionType.AVG_QUERY, ResultCardinality.SCALAR): "A single average value",
            (QuestionType.MAX_QUERY, ResultCardinality.SINGLE_ROW): "Row with maximum value",
            (QuestionType.MIN_QUERY, ResultCardinality.SINGLE_ROW): "Row with minimum value",
            (QuestionType.LIST_QUERY, ResultCardinality.MULTI_ROW): "List of matching items",
            (QuestionType.SINGLE_QUERY, ResultCardinality.SINGLE_ROW): "Single matching row",
            (QuestionType.BOOLEAN_QUERY, ResultCardinality.BOOLEAN): "Yes/No or count > 0",
        }
        return descriptions.get(
            (question_type, cardinality),
            f"{question_type.value} returning {cardinality.value}"
        )

    def _get_template_hint(self, question_type: QuestionType) -> str:
        """Get SQL template hint for question type."""
        templates = {
            QuestionType.COUNT_QUERY: "SELECT COUNT(*) FROM table WHERE ...",
            QuestionType.SUM_QUERY: "SELECT SUM(column) FROM table WHERE ...",
            QuestionType.AVG_QUERY: "SELECT AVG(column) FROM table WHERE ...",
            QuestionType.MAX_QUERY: "SELECT * FROM table ORDER BY column DESC LIMIT 1",
            QuestionType.MIN_QUERY: "SELECT * FROM table ORDER BY column ASC LIMIT 1",
            QuestionType.LIST_QUERY: "SELECT columns FROM table WHERE ...",
            QuestionType.SINGLE_QUERY: "SELECT columns FROM table WHERE ... LIMIT 1",
            QuestionType.BOOLEAN_QUERY: "SELECT COUNT(*) > 0 FROM table WHERE ...",
            QuestionType.COMPARE_QUERY: "SELECT group, AGG(column) FROM table GROUP BY group",
            QuestionType.RATIO_QUERY: "SELECT (COUNT with condition) * 100.0 / (total COUNT) FROM ...",
        }
        return templates.get(question_type, "SELECT ... FROM table WHERE ...")

    def _llm_classify(self, question: str, state: Dict[str, Any]) -> Dict[str, Any]:
        """
        Classify using LLM.

        Args:
            question: Question string
            state: Current state

        Returns:
            Classification result
        """
        # Build context from state
        context_parts = [f"Question: {question}"]

        # Add tokens if available
        tokens = state.get("tokens", {})
        if tokens:
            normalized = tokens.get("normalized_question", "")
            if normalized:
                context_parts.append(f"Normalized: {normalized}")

            compounds = tokens.get("compounds", [])
            if compounds:
                context_parts.append(f"Compound terms: {', '.join(compounds)}")

        user_prompt = f"""{chr(10).join(context_parts)}

Classify this question for SQL generation.
Output JSON in this format:
{self.OUTPUT_FORMAT}"""

        response = self.call_llm_json(
            messages=self.create_messages(user_prompt),
            model=self.default_model
        )

        return response.get("parsed", {})

    def _merge_classifications(
        self,
        rule_based: Dict[str, Any],
        llm_based: Dict[str, Any]
    ) -> Dict[str, Any]:
        """
        Merge rule-based and LLM classifications.

        Args:
            rule_based: Rule-based result
            llm_based: LLM result

        Returns:
            Merged result
        """
        # If they agree on type, high confidence
        if rule_based.get("question_type") == llm_based.get("question_type"):
            return {
                **llm_based,
                "confidence": max(
                    rule_based.get("confidence", 0.5),
                    llm_based.get("confidence", 0.5)
                ) + 0.1
            }

        # If LLM has higher confidence, prefer LLM
        if llm_based.get("confidence", 0.5) > rule_based.get("confidence", 0.5):
            # But add rule-based as secondary
            secondary = llm_based.get("secondary_types", [])
            if rule_based.get("question_type") not in secondary:
                secondary.append(rule_based["question_type"])
            return {**llm_based, "secondary_types": secondary}

        return rule_based

    def format_classification_for_prompt(self, classification: Dict[str, Any]) -> str:
        """
        Format classification for LLM prompts.

        Args:
            classification: Classification result

        Returns:
            Formatted string
        """
        lines = [
            "QUESTION CLASSIFICATION:",
            f"  Type: {classification.get('question_type', 'UNKNOWN')}",
            f"  Cardinality: {classification.get('result_cardinality', 'UNKNOWN')}",
            f"  Aggregation: {classification.get('aggregation_scope', 'NONE')}",
            f"  Expected: {classification.get('expected_output_description', '')}",
            f"  Template: {classification.get('sql_template_hint', '')}",
            f"  Confidence: {classification.get('confidence', 0.0):.2f}",
        ]
        secondary = classification.get("secondary_types", [])
        if secondary:
            lines.append(f"  Secondary: {', '.join(secondary)}")

        return "\n".join(lines)
