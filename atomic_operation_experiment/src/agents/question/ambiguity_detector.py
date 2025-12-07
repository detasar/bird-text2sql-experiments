"""
Ambiguity Detector Agent

Analyzes questions to detect semantic ambiguities that could lead to incorrect SQL.
When ambiguity is detected, generates a clarification question.

This agent focuses on detecting ambiguities that matter for SQL generation:
- Conjunction ambiguity: "A and B" - both must be true, or either?
- Superlative scope: "youngest with highest salary" - intersection or separate?
- Temporal ambiguity: Time scope unclear
- Aggregation scope: Global vs per-group
- Entity reference ambiguity: Which entity is meant?
"""

import logging
from typing import Dict, Any, List, Optional

from src.agents.base import LLMAgent, AgentResponse
from src.config import Config


class AmbiguityDetector(LLMAgent):
    """
    Agent for detecting query-critical ambiguities in questions.

    Unlike IntentDisambiguator which tries to resolve ambiguities,
    this agent specifically identifies cases where human clarification
    would significantly improve SQL accuracy.
    """

    SYSTEM_PROMPT = """You are an expert ambiguity detector for text-to-SQL conversion.

Your task is to analyze questions and identify ambiguities that could lead to DIFFERENT SQL queries.
Focus on ambiguities that MATTER for SQL generation - not minor linguistic issues.

CRITICAL AMBIGUITY TYPES TO DETECT:

1. CONJUNCTION SCOPE AMBIGUITY
   - "clients who are youngest AND have highest salary"
   - Could mean: (youngest clients) INTERSECT (highest salary clients)
   - Could mean: youngest clients, ordered by salary
   - Could mean: THE youngest client who also has highest salary (single person)

2. SUPERLATIVE SCOPE AMBIGUITY
   - "list accounts with lowest amount"
   - Could mean: THE account with lowest amount (LIMIT 1)
   - Could mean: ALL accounts with the minimum amount (could be multiple)
   - Could mean: accounts ordered by amount ascending (no limit)

3. AGGREGATION SCOPE AMBIGUITY
   - "average salary for female clients"
   - Could mean: Overall average across all female clients
   - Could mean: Average per district/region for female clients

4. IMPLICIT FILTER AMBIGUITY
   - "highest average salary" when question also mentions a filter
   - Does the filter apply to the MAX selection or to the result?

5. REFERENCE AMBIGUITY
   - "their accounts" - whose accounts?
   - "the customer" - which one from context?

IMPORTANT: Only flag ambiguities that would result in DIFFERENT SQL queries.
Do NOT flag:
- Clear questions where context makes meaning obvious
- Stylistic variations that produce same SQL
- Edge cases that are unlikely in the data

For each detected ambiguity, you MUST provide a CLARIFYING QUESTION that a human could answer.

Respond in JSON format."""

    OUTPUT_FORMAT = """{
  "has_critical_ambiguity": true|false,
  "confidence": 0.0-1.0,
  "ambiguities": [
    {
      "type": "CONJUNCTION_SCOPE|SUPERLATIVE_SCOPE|AGGREGATION_SCOPE|IMPLICIT_FILTER|REFERENCE",
      "ambiguous_phrase": "the exact phrase that is ambiguous",
      "interpretation_a": {
        "meaning": "first possible interpretation",
        "sql_implication": "what this means for SQL (e.g., 'single result with LIMIT 1')"
      },
      "interpretation_b": {
        "meaning": "second possible interpretation",
        "sql_implication": "what this means for SQL (e.g., 'multiple results, all matching minimum')"
      },
      "clarifying_question": "A clear question to ask the user to resolve this",
      "severity": "HIGH|MEDIUM|LOW"
    }
  ],
  "needs_guidance": true|false,
  "primary_clarifying_question": "The single most important question to ask for clarification"
}"""

    def __init__(
        self,
        config: Config = None,
        logger: logging.Logger = None
    ):
        """
        Initialize the ambiguity detector.

        Args:
            config: Pipeline configuration
            logger: Optional logger instance
        """
        super().__init__(
            config=config,
            task_type="ambiguity_detector",
            logger=logger,
            system_prompt=self.SYSTEM_PROMPT
        )

    def process(self, state: Dict[str, Any]) -> AgentResponse:
        """
        Detect critical ambiguities in the question.

        Expected state keys:
            - question: Natural language question
            - evidence: Optional evidence/hints
            - disambiguated_intent: From IntentDisambiguator
            - extracted_entities: From EntityExtractor
            - question_type: From QuestionClassifier

        Returns:
            AgentResponse with ambiguity_analysis data
        """
        error = self.validate_state_requirements(state, ["question"])
        if error:
            return AgentResponse(success=False, data={}, error=error)

        question = state["question"]
        evidence = state.get("evidence", "")

        try:
            # First do quick heuristic check for potential ambiguities
            potential_issues = self._heuristic_check(question, state)

            # If no potential issues, skip LLM call
            if not potential_issues:
                return AgentResponse(
                    success=True,
                    data={"ambiguity_analysis": {
                        "has_critical_ambiguity": False,
                        "confidence": 0.95,
                        "ambiguities": [],
                        "needs_guidance": False,
                        "primary_clarifying_question": None
                    }}
                )

            # Use LLM for detailed analysis
            analysis = self._llm_analyze(question, evidence, state, potential_issues)

            return AgentResponse(
                success=True,
                data={"ambiguity_analysis": analysis}
            )

        except Exception as e:
            self.logger.exception(f"Ambiguity detection failed for: {question[:50]}...")
            return AgentResponse(
                success=False,
                data={},
                error=f"Ambiguity detection failed: {str(e)}"
            )

    def get_state_updates(self, response: AgentResponse) -> Dict[str, Any]:
        """Convert response to state updates."""
        if response.success:
            analysis = response.data.get("ambiguity_analysis", {})
            updates = {"ambiguity_analysis": analysis}

            # Set flag if guidance is needed
            if analysis.get("needs_guidance", False):
                updates["needs_clarification"] = True

            return updates
        return {}

    def _heuristic_check(
        self,
        question: str,
        state: Dict[str, Any]
    ) -> List[Dict[str, str]]:
        """
        Quick heuristic check for potential ambiguity patterns.

        Args:
            question: Question string
            state: Current state

        Returns:
            List of potential issues to investigate
        """
        issues = []
        q_lower = question.lower()

        # Check for age-related terms that need semantic clarification
        # "youngest" = most recent birth_date (MAX), NOT MIN
        # "oldest" = earliest birth_date (MIN), NOT MAX
        age_terms = {
            "youngest": "most recent birth_date (ORDER BY birth_date DESC or MAX)",
            "oldest": "earliest birth_date (ORDER BY birth_date ASC or MIN)",
            "newer": "more recent date (larger date value)",
            "older": "earlier date (smaller date value)"
        }

        for term, meaning in age_terms.items():
            if term in q_lower:
                issues.append({
                    "type": "SEMANTIC_CLARIFICATION",
                    "reason": f"'{term}' means {meaning} - ensure correct date ordering"
                })

        # Check for conjunction with superlatives (HIGH priority)
        superlatives = ["youngest", "oldest", "highest", "lowest", "most", "least",
                       "best", "worst", "largest", "smallest", "maximum", "minimum"]

        has_superlative = any(s in q_lower for s in superlatives)
        has_conjunction = " and " in q_lower or " with " in q_lower

        if has_superlative and has_conjunction:
            # Count superlatives
            superlative_count = sum(1 for s in superlatives if s in q_lower)
            if superlative_count >= 2:
                issues.append({
                    "type": "CONJUNCTION_SCOPE",
                    "reason": "Multiple superlatives with conjunction - ambiguous scope"
                })
            elif has_conjunction:
                issues.append({
                    "type": "SUPERLATIVE_SCOPE",
                    "reason": "Superlative with additional constraint - unclear if intersection"
                })

        # Check for "list" with superlative (could be 1 or many)
        list_words = ["list", "show", "give", "display", "find"]
        if any(w in q_lower for w in list_words) and has_superlative:
            issues.append({
                "type": "SUPERLATIVE_SCOPE",
                "reason": "List request with superlative - unclear if one or many results"
            })

        # Check for aggregation without clear scope
        agg_words = ["average", "total", "sum", "count"]
        scope_words = ["overall", "total", "all", "each", "per", "by"]

        if any(a in q_lower for a in agg_words):
            if not any(s in q_lower for s in scope_words):
                # Check if there are multiple grouping candidates
                entities = state.get("extracted_entities", {}).get("entities", [])
                if len(entities) > 1:
                    issues.append({
                        "type": "AGGREGATION_SCOPE",
                        "reason": "Aggregation with multiple entities - unclear grouping"
                    })

        # Check for implicit filter scope
        filter_words = ["where", "with", "who", "that", "which"]
        if has_superlative and any(f in q_lower for f in filter_words):
            issues.append({
                "type": "IMPLICIT_FILTER",
                "reason": "Superlative with filter - unclear if filter applies before or after"
            })

        return issues

    def _llm_analyze(
        self,
        question: str,
        evidence: str,
        state: Dict[str, Any],
        potential_issues: List[Dict[str, str]]
    ) -> Dict[str, Any]:
        """
        Use LLM to analyze ambiguities in detail.

        Args:
            question: Question string
            evidence: Evidence hints
            state: Current state
            potential_issues: Issues from heuristic check

        Returns:
            Detailed ambiguity analysis
        """
        # Build context
        context_parts = [f"Question: {question}"]

        if evidence:
            context_parts.append(f"Evidence/Hints: {evidence}")

        # Add potential issues found
        context_parts.append("\nPotential ambiguity patterns detected:")
        for issue in potential_issues:
            context_parts.append(f"  - {issue['type']}: {issue['reason']}")

        # Add extracted entities for context
        extracted = state.get("extracted_entities", {})
        if extracted:
            entities = [e.get("text", "") for e in extracted.get("entities", [])]
            if entities:
                context_parts.append(f"\nEntities mentioned: {', '.join(entities)}")

            values = [v.get("text", "") for v in extracted.get("values", [])]
            if values:
                context_parts.append(f"Values mentioned: {', '.join(values)}")

        # Add question classification
        q_type = state.get("question_type", {})
        if q_type:
            context_parts.append(f"\nQuestion type: {q_type.get('question_type', 'unknown')}")
            context_parts.append(f"Expected result: {q_type.get('result_cardinality', 'unknown')}")

        user_prompt = f"""{chr(10).join(context_parts)}

Analyze this question for CRITICAL ambiguities that would result in different SQL queries.
For each ambiguity, provide a clear clarifying question that could resolve it.

Focus especially on:
1. Does "X and Y" mean intersection or separate conditions?
2. Does a superlative ("highest", "youngest") mean exactly ONE result or ALL matching?
3. Is there ambiguity about what the filter/constraint applies to?

Output JSON in this format:
{self.OUTPUT_FORMAT}"""

        response = self.call_llm_json(
            messages=self.create_messages(user_prompt),
            model=self.default_model
        )

        result = response.get("parsed", {
            "has_critical_ambiguity": False,
            "confidence": 0.5,
            "ambiguities": [],
            "needs_guidance": False,
            "primary_clarifying_question": None
        })

        # Post-process: only keep HIGH severity ambiguities for guidance
        if result.get("ambiguities"):
            high_severity = [a for a in result["ambiguities"] if a.get("severity") == "HIGH"]
            if high_severity:
                result["needs_guidance"] = True
                result["primary_clarifying_question"] = high_severity[0].get("clarifying_question")
            else:
                result["needs_guidance"] = False

        return result
