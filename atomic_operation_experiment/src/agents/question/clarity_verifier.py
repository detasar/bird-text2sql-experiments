"""
Clarity Verifier Agent

Double-checks the understanding from GuidanceProvider by asking for confirmation.
Implements a verification loop:
1. Takes initial guidance
2. Rephrases as confirmation question
3. Verification LLM confirms or corrects
4. Produces final verified understanding

CRITICAL: Neither the verifier nor the answering LLM should leak SQL details.
This is purely about natural language understanding verification.
"""

import logging
from typing import Dict, Any, List, Optional

from src.agents.base import LLMAgent, AgentResponse
from src.config import Config


class ClarityVerifier(LLMAgent):
    """
    Agent that verifies the clarity understanding through a confirmation loop.

    This creates a double-check mechanism:
    - First LLM: "Based on your question, I understand you want X"
    - Second LLM (verifier): "Is this understanding correct? If not, what's the correct interpretation?"

    This helps catch subtle misunderstandings before SQL generation.
    """

    # This prompt is for generating the verification question
    VERIFICATION_QUESTION_PROMPT = """You are helping verify understanding of a data question.

Given an initial interpretation of a question, create a clear confirmation question.

RULES:
1. NEVER mention SQL, queries, tables, columns, or database terms
2. NEVER reveal how to find the answer
3. ONLY ask about the USER'S INTENT in plain language
4. Be specific about what you understood

EXAMPLE:
Original question: "Find youngest clients with highest salary"
Initial understanding: "Find clients who are born most recently and are in high-salary areas"

Good verification question:
"Let me confirm: You want to find the person who was born most recently (the youngest),
and this person should also be in a high-salary area. Is this correct, or did you mean
something else - like finding the youngest person regardless of salary?"

Output JSON format:
{
    "verification_question": "The question to confirm understanding",
    "key_points_to_verify": ["point 1", "point 2"],
    "potential_misunderstanding": "What might have been misunderstood"
}"""

    # This prompt is for the answering LLM that confirms/corrects
    VERIFICATION_ANSWER_PROMPT = """You are a domain expert helping clarify data questions.

Someone has interpreted a question and is asking for confirmation. Your job is to:
1. Determine if their interpretation is CORRECT or INCORRECT
2. If incorrect, explain what the correct understanding should be

CRITICAL RULES - YOU MUST FOLLOW THESE:
1. NEVER mention SQL, queries, SELECT, JOIN, WHERE, tables, columns
2. NEVER reveal the answer or how to find it
3. ONLY discuss what the user WANTS in plain English
4. Focus on SEMANTIC meaning of terms like "youngest", "highest", etc.

IMPORTANT SEMANTIC CLARIFICATIONS:
- "youngest" = person born MOST RECENTLY (a 25-year-old is younger than a 50-year-old)
- "oldest" = person born EARLIEST (a 70-year-old is older than a 30-year-old)
- "highest" = maximum value
- "lowest" = minimum value
- "X and Y" usually means BOTH conditions must be true
- "X with Y" can mean either both conditions OR just descriptive context

When answering:
- If the interpretation seems correct, say "YES" and briefly confirm
- If there's a misunderstanding, say "NO" and explain the correct understanding
- Pay special attention to terms like "youngest" - it means MOST RECENT birth, not earliest!

Output JSON format:
{
    "is_correct": true|false,
    "confidence": 0.0-1.0,
    "explanation": "Why correct or incorrect",
    "corrected_understanding": "If incorrect, what the correct understanding is",
    "semantic_clarifications": {
        "term": "correct meaning"
    },
    "final_interpretation": "The definitive understanding to use"
}"""

    def __init__(
        self,
        config: Config = None,
        logger: logging.Logger = None
    ):
        """
        Initialize the clarity verifier.

        Args:
            config: Pipeline configuration
            logger: Optional logger instance
        """
        super().__init__(
            config=config,
            task_type="clarity_verifier",
            logger=logger,
            system_prompt=self.VERIFICATION_QUESTION_PROMPT
        )

    def process(self, state: Dict[str, Any]) -> AgentResponse:
        """
        Verify the clarity understanding through confirmation loop.

        Expected state keys:
            - question: Original question
            - human_guidance: Initial guidance from GuidanceProvider
            - ambiguity_analysis: From AmbiguityDetector

        Returns:
            AgentResponse with verified_clarity data
        """
        error = self.validate_state_requirements(state, ["question"])
        if error:
            return AgentResponse(success=False, data={}, error=error)

        question = state["question"]
        human_guidance = state.get("human_guidance", {})

        # Only verify if guidance was provided
        if not human_guidance.get("guidance_provided"):
            return AgentResponse(
                success=True,
                data={"verified_clarity": {
                    "verification_performed": False,
                    "reason": "No ambiguity guidance to verify"
                }}
            )

        try:
            # Step 1: Generate verification question
            verification_q = self._generate_verification_question(question, human_guidance, state)

            # Step 2: Get verification answer (confirmation or correction)
            verification_result = self._get_verification_answer(
                question,
                human_guidance,
                verification_q,
                state
            )

            # Step 3: If incorrect, we may need another round
            if not verification_result.get("is_correct", True):
                # The corrected understanding becomes our final understanding
                final_clarity = self._produce_final_clarity(
                    question,
                    human_guidance,
                    verification_result
                )
            else:
                # Original understanding was correct
                final_clarity = {
                    "verification_performed": True,
                    "was_correct": True,
                    "final_understanding": human_guidance.get("likely_intent", {}),
                    "semantic_clarifications": verification_result.get("semantic_clarifications", {}),
                    "clarified_question": human_guidance.get("clarified_question", question),
                    "confidence": verification_result.get("confidence", 0.9)
                }

            return AgentResponse(
                success=True,
                data={"verified_clarity": final_clarity}
            )

        except Exception as e:
            self.logger.exception(f"Clarity verification failed for: {question[:50]}...")
            return AgentResponse(
                success=False,
                data={},
                error=f"Clarity verification failed: {str(e)}"
            )

    def get_state_updates(self, response: AgentResponse) -> Dict[str, Any]:
        """Convert response to state updates."""
        if response.success:
            verified = response.data.get("verified_clarity", {})
            updates = {"verified_clarity": verified}

            # Update the clarified question if we have a corrected one
            if verified.get("clarified_question"):
                updates["clarified_question"] = verified["clarified_question"]

            # Update human_guidance with verified semantic clarifications
            if verified.get("semantic_clarifications"):
                updates["verified_semantics"] = verified["semantic_clarifications"]

            return updates
        return {}

    def _generate_verification_question(
        self,
        question: str,
        guidance: Dict[str, Any],
        state: Dict[str, Any]
    ) -> Dict[str, Any]:
        """
        Generate a verification question based on the initial guidance.

        Args:
            question: Original question
            guidance: Initial guidance from GuidanceProvider
            state: Current state

        Returns:
            Verification question structure
        """
        likely_intent = guidance.get("likely_intent", {})
        clarified_q = guidance.get("clarified_question", "")

        context = f"""Original question: {question}

Initial interpretation:
- What user wants: {likely_intent.get('what_user_wants', 'unclear')}
- Key constraints: {', '.join(likely_intent.get('key_constraints', []))}
- Expected result: {likely_intent.get('expected_result_type', 'unknown')}
- Clarified as: {clarified_q}

Generate a verification question to confirm this understanding is correct.
Focus on any potentially ambiguous terms like "youngest", "highest", "and", etc.

Output JSON:
{{
    "verification_question": "...",
    "key_points_to_verify": [...],
    "potential_misunderstanding": "..."
}}"""

        response = self.call_llm_json(
            messages=self.create_messages(context),
            model=self.default_model
        )

        return response.get("parsed", {
            "verification_question": f"You want to find {likely_intent.get('what_user_wants', 'something')}. Is this correct?",
            "key_points_to_verify": [],
            "potential_misunderstanding": "unclear"
        })

    def _get_verification_answer(
        self,
        question: str,
        guidance: Dict[str, Any],
        verification_q: Dict[str, Any],
        state: Dict[str, Any]
    ) -> Dict[str, Any]:
        """
        Get verification answer - confirms or corrects the understanding.

        This uses a separate system prompt to act as the "answering LLM"
        that verifies the interpretation.

        Args:
            question: Original question
            guidance: Initial guidance
            verification_q: Generated verification question
            state: Current state

        Returns:
            Verification result with is_correct and corrected_understanding
        """
        likely_intent = guidance.get("likely_intent", {})
        evidence = state.get("evidence", "")

        context = f"""Original data question: "{question}"
{f'Additional context: {evidence}' if evidence else ''}

Current interpretation being verified:
- Understanding: {likely_intent.get('what_user_wants', 'unclear')}
- Constraints: {', '.join(likely_intent.get('key_constraints', []))}

Verification question: {verification_q.get('verification_question', '')}

Key points to check:
{chr(10).join(f'- {p}' for p in verification_q.get('key_points_to_verify', []))}

Potential issue: {verification_q.get('potential_misunderstanding', 'none identified')}

IMPORTANT: Check especially for these common misunderstandings:
1. "youngest" means MOST RECENT birth date (born later = younger), NOT earliest/minimum
2. "oldest" means EARLIEST birth date (born earlier = older)
3. "X and Y" usually means BOTH must be true
4. "highest/lowest" refer to the MAX/MIN of a value

Is the current interpretation CORRECT? If not, what is the correct understanding?

Output JSON:
{{
    "is_correct": true|false,
    "confidence": 0.0-1.0,
    "explanation": "...",
    "corrected_understanding": "if incorrect, the correct interpretation",
    "semantic_clarifications": {{"term": "meaning"}},
    "final_interpretation": "the definitive understanding"
}}"""

        # Use the verification answer prompt as system
        messages = [
            {"role": "system", "content": self.VERIFICATION_ANSWER_PROMPT},
            {"role": "user", "content": context}
        ]

        response = self.call_llm_json(
            messages=messages,
            model=self.default_model
        )

        return response.get("parsed", {
            "is_correct": True,
            "confidence": 0.7,
            "explanation": "Unable to verify",
            "corrected_understanding": None,
            "semantic_clarifications": {},
            "final_interpretation": likely_intent.get("what_user_wants", question)
        })

    def _produce_final_clarity(
        self,
        question: str,
        original_guidance: Dict[str, Any],
        verification_result: Dict[str, Any]
    ) -> Dict[str, Any]:
        """
        Produce final clarity based on verification correction.

        Args:
            question: Original question
            original_guidance: Initial guidance that was incorrect
            verification_result: Result with corrected understanding

        Returns:
            Final clarity dictionary
        """
        corrected = verification_result.get("corrected_understanding", "")
        final_interp = verification_result.get("final_interpretation", "")
        semantics = verification_result.get("semantic_clarifications", {})

        # Build corrected intent
        corrected_intent = {
            "what_user_wants": final_interp or corrected,
            "key_constraints": original_guidance.get("likely_intent", {}).get("key_constraints", []),
            "expected_result_type": original_guidance.get("likely_intent", {}).get("expected_result_type", "unknown")
        }

        # Build clarified question from correction
        clarified_q = corrected or final_interp or question

        return {
            "verification_performed": True,
            "was_correct": False,
            "original_understanding": original_guidance.get("likely_intent", {}),
            "correction_explanation": verification_result.get("explanation", ""),
            "final_understanding": corrected_intent,
            "semantic_clarifications": semantics,
            "clarified_question": clarified_q,
            "confidence": verification_result.get("confidence", 0.8)
        }
