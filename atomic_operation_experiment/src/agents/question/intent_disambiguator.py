"""
Intent Disambiguator Agent

Resolves ambiguities in question interpretation.
Handles:
- Scope ambiguities (all vs filtered)
- Referent ambiguities (which entity is referenced)
- Aggregation ambiguities (per-item vs total)
- Implicit constraints
"""

import logging
from typing import Dict, Any, List, Optional

from src.agents.base import LLMAgent, AgentResponse
from src.config import Config


class IntentDisambiguator(LLMAgent):
    """
    Agent for disambiguating question intent.

    This agent runs when ambiguities are detected and produces
    a clear, unambiguous interpretation of the question.
    """

    SYSTEM_PROMPT = """You are an intent disambiguator for text-to-SQL conversion.
Your task is to analyze potentially ambiguous questions and produce clear, unambiguous interpretations.

Common ambiguities to resolve:

1. SCOPE AMBIGUITY
   - "What is the balance?" → All accounts or a specific one?
   - "Show transactions" → All transactions or filtered by something?

2. REFERENT AMBIGUITY
   - "their account" → Whose account?
   - "the customer" → Which customer?

3. AGGREGATION AMBIGUITY
   - "total amount" → Sum of all or per category?
   - "average price" → Overall average or per group?

4. IMPLICIT CONSTRAINTS
   - "active accounts" → What defines "active"?
   - "recent transactions" → What time period is "recent"?

5. COLUMN SELECTION AMBIGUITY
   - "name" → Which table's name column?
   - "amount" → Which amount (transaction amount, loan amount)?

For each ambiguity, provide:
- The ambiguous element
- Possible interpretations
- The most likely interpretation with reasoning
- Any assumptions made

Respond in JSON format."""

    OUTPUT_FORMAT = """{
  "has_ambiguity": true|false,
  "ambiguities": [
    {
      "element": "ambiguous text",
      "type": "SCOPE|REFERENT|AGGREGATION|CONSTRAINT|COLUMN",
      "interpretations": ["interpretation 1", "interpretation 2"],
      "chosen_interpretation": "most likely interpretation",
      "reasoning": "why this interpretation",
      "confidence": 0.0-1.0
    }
  ],
  "resolved_intent": {
    "core_question": "what the user really wants",
    "scope": "what data to consider",
    "constraints": ["explicit and implicit constraints"],
    "output_format": "what result format is expected",
    "assumptions": ["assumptions made"]
  },
  "needs_clarification": false,
  "clarification_questions": []
}"""

    def __init__(
        self,
        config: Config = None,
        logger: logging.Logger = None
    ):
        """
        Initialize the intent disambiguator.

        Args:
            config: Pipeline configuration
            logger: Optional logger instance
        """
        super().__init__(
            config=config,
            task_type="intent_disambiguator",
            logger=logger,
            system_prompt=self.SYSTEM_PROMPT
        )

    def process(self, state: Dict[str, Any]) -> AgentResponse:
        """
        Disambiguate question intent.

        Expected state keys:
            - question: Natural language question
            - extracted_entities: From EntityExtractor
            - question_type: From QuestionClassifier
            - DOMAIN_CONTEXT: Domain knowledge

        Returns:
            AgentResponse with disambiguated_intent data
        """
        # Validate required state
        error = self.validate_state_requirements(state, ["question"])
        if error:
            return AgentResponse(success=False, data={}, error=error)

        question = state["question"]

        try:
            # Check for obvious ambiguities
            potential_ambiguities = self._detect_potential_ambiguities(question, state)

            # If no potential ambiguities, return simple resolved intent
            if not potential_ambiguities:
                simple_intent = self._create_simple_intent(question, state)
                return AgentResponse(
                    success=True,
                    data={"disambiguated_intent": simple_intent}
                )

            # Use LLM for disambiguation
            disambiguated = self._llm_disambiguate(question, state, potential_ambiguities)

            return AgentResponse(
                success=True,
                data={"disambiguated_intent": disambiguated}
            )

        except Exception as e:
            self.logger.exception(f"Failed to disambiguate: {question[:50]}...")
            return AgentResponse(
                success=False,
                data={},
                error=f"Disambiguation failed: {str(e)}"
            )

    def get_state_updates(self, response: AgentResponse) -> Dict[str, Any]:
        """Convert response to state updates."""
        if response.success:
            result = response.data.get("disambiguated_intent", {})
            updates = {"disambiguated_intent": result}

            # Set needs_disambiguation flag
            if result.get("needs_clarification", False):
                updates["needs_disambiguation"] = True

            return updates
        return {}

    def _detect_potential_ambiguities(
        self,
        question: str,
        state: Dict[str, Any]
    ) -> List[Dict[str, Any]]:
        """
        Detect potential ambiguities in the question.

        Args:
            question: Question string
            state: Current state

        Returns:
            List of potential ambiguity dictionaries
        """
        ambiguities = []
        question_lower = question.lower()

        # Get context
        extracted_entities = state.get("extracted_entities", {})
        domain_context = state.get("DOMAIN_CONTEXT", {})

        # Check for scope ambiguity
        scope_indicators = ["the", "all", "each", "every", "any", "some"]
        if not any(f" {s} " in f" {question_lower} " for s in scope_indicators):
            # No explicit scope - potential ambiguity
            entities = extracted_entities.get("entities", [])
            if entities:
                ambiguities.append({
                    "type": "SCOPE",
                    "element": entities[0].get("text", ""),
                    "reason": "No explicit scope indicator (all/the/each)"
                })

        # Check for pronoun references
        pronouns = ["their", "its", "his", "her", "their", "them", "it"]
        for pronoun in pronouns:
            if f" {pronoun} " in f" {question_lower} ":
                ambiguities.append({
                    "type": "REFERENT",
                    "element": pronoun,
                    "reason": "Pronoun without clear antecedent"
                })

        # Check for aggregation ambiguity
        agg_words = ["total", "average", "sum", "count", "mean"]
        for agg in agg_words:
            if agg in question_lower:
                # Check if there's a group indicator
                group_indicators = ["per", "by", "each", "for each", "grouped"]
                has_group = any(g in question_lower for g in group_indicators)
                if not has_group:
                    ambiguities.append({
                        "type": "AGGREGATION",
                        "element": agg,
                        "reason": "Aggregation without explicit scope (global vs grouped)"
                    })

        # Check for implicit constraints
        implicit_terms = ["active", "recent", "current", "valid", "open", "closed"]
        for term in implicit_terms:
            if term in question_lower:
                ambiguities.append({
                    "type": "CONSTRAINT",
                    "element": term,
                    "reason": f"Implicit constraint '{term}' needs definition"
                })

        # Check for column ambiguity
        common_ambiguous_cols = ["name", "id", "date", "type", "status", "amount", "balance"]
        tables = domain_context.get("tables", {})

        for col in common_ambiguous_cols:
            if col in question_lower:
                # Count how many tables have this column
                tables_with_col = []
                for table_name, table_info in tables.items():
                    if col in [c.lower() for c in table_info.get("columns", [])]:
                        tables_with_col.append(table_name)

                if len(tables_with_col) > 1:
                    ambiguities.append({
                        "type": "COLUMN",
                        "element": col,
                        "reason": f"Column '{col}' exists in multiple tables: {tables_with_col}"
                    })

        return ambiguities

    def _create_simple_intent(
        self,
        question: str,
        state: Dict[str, Any]
    ) -> Dict[str, Any]:
        """
        Create simple resolved intent for unambiguous questions.

        Args:
            question: Question string
            state: Current state

        Returns:
            Simple intent dictionary
        """
        extracted = state.get("extracted_entities", {})
        question_type = state.get("question_type", {})

        # Get constraints from values
        values = extracted.get("values", [])
        constraints = []
        for v in values:
            if v.get("mapped_column"):
                constraints.append(f"{v['mapped_column']} = '{v.get('mapped_value', v['text'])}'")
            elif v.get("attribute_hint"):
                constraints.append(f"{v['attribute_hint']} filter on '{v['text']}'")

        return {
            "has_ambiguity": False,
            "ambiguities": [],
            "resolved_intent": {
                "core_question": question,
                "scope": "all matching records",
                "constraints": constraints,
                "output_format": question_type.get("expected_output_description", "result"),
                "assumptions": []
            },
            "needs_clarification": False,
            "clarification_questions": []
        }

    def _llm_disambiguate(
        self,
        question: str,
        state: Dict[str, Any],
        potential_ambiguities: List[Dict[str, Any]]
    ) -> Dict[str, Any]:
        """
        Use LLM to disambiguate the question.

        Args:
            question: Question string
            state: Current state
            potential_ambiguities: Detected potential ambiguities

        Returns:
            Disambiguation result
        """
        # Build context
        context_parts = [f"Question: {question}"]

        # Add detected ambiguities
        if potential_ambiguities:
            context_parts.append("\nDetected potential ambiguities:")
            for amb in potential_ambiguities:
                context_parts.append(f"  - {amb['type']}: '{amb['element']}' - {amb['reason']}")

        # Add extracted entities
        extracted = state.get("extracted_entities", {})
        if extracted:
            entities = extracted.get("entities", [])
            if entities:
                entity_str = ", ".join(e.get("text", "") for e in entities)
                context_parts.append(f"\nExtracted entities: {entity_str}")

            values = extracted.get("values", [])
            if values:
                value_str = ", ".join(v.get("text", "") for v in values)
                context_parts.append(f"Extracted values: {value_str}")

        # Add question classification
        question_type = state.get("question_type", {})
        if question_type:
            context_parts.append(f"\nQuestion type: {question_type.get('question_type', 'unknown')}")
            context_parts.append(f"Expected cardinality: {question_type.get('result_cardinality', 'unknown')}")

        # Add domain context summary
        domain_context = state.get("DOMAIN_CONTEXT", {})
        if domain_context:
            tables = list(domain_context.get("tables", {}).keys())
            if tables:
                context_parts.append(f"\nAvailable tables: {', '.join(tables)}")

            # Add value mappings that might help
            value_dict = domain_context.get("value_dictionary", {})
            relevant_mappings = []
            for natural, info in value_dict.items():
                if natural in question.lower():
                    relevant_mappings.append(f"'{natural}' → '{info.get('value')}'")
            if relevant_mappings:
                context_parts.append(f"Relevant value mappings: {', '.join(relevant_mappings)}")

        user_prompt = f"""{chr(10).join(context_parts)}

Analyze this question for ambiguities and provide a clear, unambiguous interpretation.
If there are true ambiguities that cannot be resolved, indicate what clarification would be needed.

Output JSON in this format:
{self.OUTPUT_FORMAT}"""

        response = self.call_llm_json(
            messages=self.create_messages(user_prompt),
            model=self.default_model
        )

        return response.get("parsed", self._create_simple_intent(question, state))

    def format_intent_for_prompt(self, disambiguated: Dict[str, Any]) -> str:
        """
        Format disambiguation for LLM prompts.

        Args:
            disambiguated: Disambiguation result

        Returns:
            Formatted string
        """
        lines = ["RESOLVED INTENT:"]

        resolved = disambiguated.get("resolved_intent", {})

        lines.append(f"  Core question: {resolved.get('core_question', '')}")
        lines.append(f"  Scope: {resolved.get('scope', 'all')}")

        constraints = resolved.get("constraints", [])
        if constraints:
            lines.append(f"  Constraints: {', '.join(constraints)}")

        lines.append(f"  Output format: {resolved.get('output_format', 'result')}")

        assumptions = resolved.get("assumptions", [])
        if assumptions:
            lines.append(f"  Assumptions: {', '.join(assumptions)}")

        # Show resolved ambiguities
        ambiguities = disambiguated.get("ambiguities", [])
        if ambiguities:
            lines.append("\nResolved ambiguities:")
            for amb in ambiguities:
                lines.append(f"  - {amb['element']}: {amb.get('chosen_interpretation', '')}")
                lines.append(f"    Reasoning: {amb.get('reasoning', '')}")

        return "\n".join(lines)
