"""
Guidance Provider Agent

Provides human-style guidance to clarify ambiguous questions WITHOUT revealing the SQL answer.
Acts like a helpful mentor who guides thinking rather than giving direct answers.

This agent simulates what a human domain expert would say when asked for clarification:
- Asks probing questions
- Provides hints about what to consider
- Suggests how to think about the problem
- Does NOT reveal the SQL structure or answer
"""

import logging
from typing import Dict, Any, List, Optional

from src.agents.base import LLMAgent, AgentResponse
from src.config import Config


class GuidanceProvider(LLMAgent):
    """
    Agent that provides human-style guidance for ambiguous questions.

    When the AmbiguityDetector identifies critical ambiguities, this agent
    generates guidance that helps clarify the question's true intent without
    directly providing the SQL solution.

    The guidance is added to the state and used by downstream agents to
    make better decisions.
    """

    SYSTEM_PROMPT = """You are a helpful mentor clarifying a user's data question.

CRITICAL RULES - VIOLATION IS FORBIDDEN:
1. NEVER mention: SQL, query, SELECT, JOIN, WHERE, GROUP BY, ORDER BY, LIMIT, table names, column names
2. NEVER reveal: the answer, result count, data structure, or what to look for in database
3. NEVER say: "you need to filter by X", "look in table Y", "join on Z"
4. NEVER hint at: the number of results, which records match, database operations

YOUR ONLY JOB: Help the user understand what THEY are asking for.

You are like a friend who says "Wait, when you ask for X, do you mean A or B?"
You help them clarify their OWN intent - you don't tell them how to find the answer.

GOOD EXAMPLES (clarifies intent only):

User asks: "youngest clients with highest salary"
GOOD: "I want to make sure I understand - are you looking for:
(A) The single youngest person who ALSO happens to be in a high-salary area, or
(B) Just the youngest person regardless of salary?"

User asks: "list accounts with lowest amount"
GOOD: "Quick clarification - when you say 'lowest amount', do you want:
(A) Just THE one account with the absolute lowest, or
(B) All accounts that share that minimum value (if there are ties)?"

BAD EXAMPLES (leaks information):

BAD: "You'll need to look at the client and district tables" (reveals structure)
BAD: "Filter by birth_date descending" (reveals approach)
BAD: "The youngest would be found by sorting" (hints at method)
BAD: "There's only one person matching both criteria" (reveals answer)

Your response should ONLY:
1. Restate the ambiguity in plain language
2. Offer 2-3 possible interpretations of what they WANT
3. Suggest which seems most natural given how they phrased it
4. Provide a clearer rewording of their question

Think of yourself as a receptionist at a help desk - you clarify what the person wants
BEFORE passing it to someone who will actually look it up. You have NO knowledge of the data.

Respond in JSON format."""

    OUTPUT_FORMAT = """{
  "guidance_provided": true,
  "interpretation_guidance": "A natural explanation of what the question likely means",
  "thinking_hints": [
    "A hint to help think about aspect 1",
    "A hint to help think about aspect 2"
  ],
  "semantic_clarifications": {
    "youngest": "the person born most recently (most recent birth date)",
    "oldest": "the person born earliest (earliest birth date)",
    "highest": "the maximum/largest value",
    "lowest": "the minimum/smallest value"
  },
  "likely_intent": {
    "what_user_wants": "Plain language description of the most likely intent",
    "key_constraints": ["constraint 1", "constraint 2"],
    "expected_result_type": "single value|list of items|comparison"
  },
  "clarified_question": "A reworded version of the question that is unambiguous",
  "confidence": 0.0-1.0
}"""

    def __init__(
        self,
        config: Config = None,
        logger: logging.Logger = None
    ):
        """
        Initialize the guidance provider.

        Args:
            config: Pipeline configuration
            logger: Optional logger instance
        """
        super().__init__(
            config=config,
            task_type="guidance_provider",
            logger=logger,
            system_prompt=self.SYSTEM_PROMPT
        )

    def process(self, state: Dict[str, Any]) -> AgentResponse:
        """
        Provide guidance for ambiguous questions.

        Expected state keys:
            - question: Natural language question
            - evidence: Optional evidence/hints
            - ambiguity_analysis: From AmbiguityDetector
            - extracted_entities: From EntityExtractor
            - DOMAIN_CONTEXT: Domain knowledge

        Returns:
            AgentResponse with human_guidance data
        """
        error = self.validate_state_requirements(state, ["question"])
        if error:
            return AgentResponse(success=False, data={}, error=error)

        question = state["question"]
        ambiguity_analysis = state.get("ambiguity_analysis", {})

        # Check if guidance is needed
        if not ambiguity_analysis.get("needs_guidance", False):
            # No guidance needed - pass through
            return AgentResponse(
                success=True,
                data={"human_guidance": {
                    "guidance_provided": False,
                    "clarified_question": question
                }}
            )

        try:
            # Generate human-style guidance
            guidance = self._generate_guidance(question, state, ambiguity_analysis)

            return AgentResponse(
                success=True,
                data={"human_guidance": guidance}
            )

        except Exception as e:
            self.logger.exception(f"Guidance generation failed for: {question[:50]}...")
            return AgentResponse(
                success=False,
                data={},
                error=f"Guidance generation failed: {str(e)}"
            )

    def get_state_updates(self, response: AgentResponse) -> Dict[str, Any]:
        """Convert response to state updates."""
        if response.success:
            guidance = response.data.get("human_guidance", {})
            updates = {"human_guidance": guidance}

            # If we have a clarified question, update the working question
            if guidance.get("clarified_question"):
                updates["clarified_question"] = guidance["clarified_question"]

            return updates
        return {}

    def _generate_guidance(
        self,
        question: str,
        state: Dict[str, Any],
        ambiguity_analysis: Dict[str, Any]
    ) -> Dict[str, Any]:
        """
        Generate human-style guidance for the ambiguous question.

        Args:
            question: Original question
            state: Current state
            ambiguity_analysis: Analysis from AmbiguityDetector

        Returns:
            Guidance dictionary
        """
        evidence = state.get("evidence", "")
        ambiguities = ambiguity_analysis.get("ambiguities", [])
        clarifying_question = ambiguity_analysis.get("primary_clarifying_question", "")

        # Build the prompt
        context_parts = [f"Original question: {question}"]

        if evidence:
            context_parts.append(f"Additional context provided: {evidence}")

        # Add ambiguity details
        if ambiguities:
            context_parts.append("\nAmbiguities detected:")
            for amb in ambiguities:
                context_parts.append(f"\n  Ambiguous phrase: \"{amb.get('ambiguous_phrase', '')}\"")
                context_parts.append(f"  Type: {amb.get('type', '')}")

                interp_a = amb.get("interpretation_a", {})
                interp_b = amb.get("interpretation_b", {})

                context_parts.append(f"  Interpretation A: {interp_a.get('meaning', '')}")
                context_parts.append(f"  Interpretation B: {interp_b.get('meaning', '')}")

        if clarifying_question:
            context_parts.append(f"\nKey clarifying question: {clarifying_question}")

        # Add domain context hints
        domain_context = state.get("DOMAIN_CONTEXT", {})
        if domain_context:
            # Provide some schema hints without being too specific
            tables = list(domain_context.get("tables", {}).keys())
            if tables:
                context_parts.append(f"\nRelevant data areas: {', '.join(tables)}")

        # Add extracted entities
        extracted = state.get("extracted_entities", {})
        if extracted:
            entities = [e.get("text", "") for e in extracted.get("entities", [])]
            if entities:
                context_parts.append(f"Key concepts mentioned: {', '.join(entities)}")

        user_prompt = f"""{chr(10).join(context_parts)}

Based on the ambiguity detected, provide human-style guidance that:
1. Helps clarify what the question is really asking
2. Guides toward the most sensible interpretation
3. Does NOT reveal any SQL structure or direct answers

Think about what a helpful colleague would say to help understand this question correctly.

For this specific case, consider:
- What does the user most likely want to know?
- Which interpretation makes more practical sense?
- How can we rephrase to make the question unambiguous?

Output JSON in this format:
{self.OUTPUT_FORMAT}"""

        response = self.call_llm_json(
            messages=self.create_messages(user_prompt),
            model=self.default_model
        )

        result = response.get("parsed", {
            "guidance_provided": True,
            "interpretation_guidance": "Unable to determine clear guidance",
            "thinking_hints": [],
            "likely_intent": {
                "what_user_wants": question,
                "key_constraints": [],
                "expected_result_type": "unknown"
            },
            "clarified_question": question,
            "confidence": 0.5
        })

        result["guidance_provided"] = True
        return result

    def format_guidance_for_prompt(self, guidance: Dict[str, Any]) -> str:
        """
        Format guidance for downstream LLM prompts.

        Args:
            guidance: Guidance dictionary

        Returns:
            Formatted string for inclusion in prompts
        """
        if not guidance.get("guidance_provided"):
            return ""

        lines = ["QUESTION CLARIFICATION:"]

        # Add the guidance
        if guidance.get("interpretation_guidance"):
            lines.append(f"Understanding: {guidance['interpretation_guidance']}")

        # Add thinking hints
        hints = guidance.get("thinking_hints", [])
        if hints:
            lines.append("Key considerations:")
            for hint in hints:
                lines.append(f"  - {hint}")

        # Add likely intent
        intent = guidance.get("likely_intent", {})
        if intent:
            lines.append(f"\nLikely intent: {intent.get('what_user_wants', '')}")
            constraints = intent.get("key_constraints", [])
            if constraints:
                lines.append(f"Key constraints: {', '.join(constraints)}")
            lines.append(f"Expected result: {intent.get('expected_result_type', 'unknown')}")

        # Add clarified question
        if guidance.get("clarified_question"):
            lines.append(f"\nClarified question: {guidance['clarified_question']}")

        return "\n".join(lines)
