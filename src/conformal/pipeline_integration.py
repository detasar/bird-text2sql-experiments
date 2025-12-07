"""Pipeline integration for conformal prediction.

Wraps the agentic pipeline with conformal prediction-based uncertainty handling.
Implements a two-shot clarification dialogue that verifies understanding before generating SQL.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple, List

from src.conformal.calibrator import ConformalCalibrator, ConformalPrediction
from src.conformal.classifier import ConformalClassifier
from src.conformal.dataset_generator import ConformalExample
from src.methods.agentic_pipeline import AgenticPipeline
from src.utils.llm_client import BaseLLMClient
from src.data_loader import BirdExample


@dataclass
class ClarificationDialogue:
    """Represents a two-shot clarification dialogue."""

    # Step 1: Initial clarifying question
    clarifying_question: str
    user_response: str

    # Step 2: Verification of understanding
    understanding_summary: str
    user_confirmation: str

    # Final refined question
    refined_question: str


class ConformalAgenticPipeline:
    """Agentic pipeline with conformal prediction uncertainty handling.

    Implements two-shot clarification dialogue:
    1. Ask clarifying question to identify ambiguity
    2. Verify understanding with user before generating SQL

    Philosophy: It's never a problem to ask for clarity, but it IS a problem
    to not ask for clarity when needed. The model errs on the side of asking.
    """

    def __init__(
        self,
        base_pipeline: AgenticPipeline,
        classifier: ConformalClassifier,
        calibrator: ConformalCalibrator,
        clarifier_llm: Optional[BaseLLMClient] = None,
        # Bias towards asking for clarity - lower threshold means more questions
        clarity_threshold: float = 0.6,
    ):
        """Initialize conformal pipeline wrapper.

        Args:
            base_pipeline: The underlying agentic pipeline
            classifier: Trained conformal classifier
            calibrator: Calibrated conformal predictor
            clarifier_llm: LLM for generating follow-up questions
            clarity_threshold: Probability threshold below which to ask for clarity.
                              Lower values = more conservative (more questions asked).
                              Default 0.6 means if P(answerable) < 0.6, ask for clarity.
        """
        self.pipeline = base_pipeline
        self.classifier = classifier
        self.calibrator = calibrator
        self.clarifier_llm = clarifier_llm or base_pipeline.llm_client
        self.clarity_threshold = clarity_threshold

        # Statistics
        self.stats = {
            "total_queries": 0,
            "confident_answerable": 0,
            "needs_clarification": 0,
            "clarifications_provided": 0,
            "two_shot_dialogues": 0,
        }

    def generate_sql(
        self,
        question: str,
        evidence: str = "",
        provide_clarification: bool = True,
    ) -> Tuple[str, dict]:
        """Generate SQL with conformal prediction-based uncertainty handling.

        Uses two-shot clarification dialogue when uncertainty is detected.

        Args:
            question: Natural language question
            evidence: Optional evidence/hints
            provide_clarification: Whether to auto-generate clarification

        Returns:
            Tuple of (SQL query, metadata dict)
        """
        self.stats["total_queries"] += 1

        # Get conformal prediction
        prediction = self.calibrator.predict_single(
            question=question,
            evidence=evidence,
            db_id=self.pipeline.db_id,
        )

        metadata = {
            "conformal_prediction": prediction.prediction,
            "prediction_set": prediction.prediction_set,
            "probabilities": prediction.probabilities,
            "is_certain": prediction.is_certain,
            "clarification_triggered": False,
            "dialogue": None,
            "original_question": question,
            "final_question": question,
        }

        # Bias towards asking for clarity:
        # If probability of being answerable is below threshold, ask for clarity
        # Even if conformal prediction says 1 (answerable), we may still want to verify
        # probabilities is a Tuple[float, float] where index 1 is P(answerable)
        prob_answerable = prediction.probabilities[1]
        needs_clarity = (
            prediction.prediction == 0 or  # Conformal says needs clarification
            prob_answerable < self.clarity_threshold  # Below confidence threshold
        )

        if not needs_clarity:
            # High confidence: proceed with normal flow
            self.stats["confident_answerable"] += 1
            example = BirdExample(
                question_id=0,
                question=question,
                sql="",
                db_id=self.pipeline.db_id,
                difficulty="simple",
                evidence=evidence,
            )
            result = self.pipeline.generate(example)
            return result.predicted_sql, metadata

        # Needs clarification - use two-shot dialogue
        self.stats["needs_clarification"] += 1

        if provide_clarification:
            # Execute two-shot clarification dialogue
            dialogue = self._two_shot_clarification(question, evidence)
            metadata["clarification_triggered"] = True
            metadata["dialogue"] = {
                "clarifying_question": dialogue.clarifying_question,
                "user_response": dialogue.user_response,
                "understanding_summary": dialogue.understanding_summary,
                "user_confirmation": dialogue.user_confirmation,
                "refined_question": dialogue.refined_question,
            }
            metadata["final_question"] = dialogue.refined_question
            self.stats["clarifications_provided"] += 1
            self.stats["two_shot_dialogues"] += 1

            # Generate SQL with the refined, verified question
            example = BirdExample(
                question_id=0,
                question=dialogue.refined_question,
                sql="",
                db_id=self.pipeline.db_id,
                difficulty="simple",
                evidence=evidence,
            )
            result = self.pipeline.generate(example)
            sql = result.predicted_sql
        else:
            # Proceed without clarification (for comparison/baseline)
            example = BirdExample(
                question_id=0,
                question=question,
                sql="",
                db_id=self.pipeline.db_id,
                difficulty="simple",
                evidence=evidence,
            )
            result = self.pipeline.generate(example)
            sql = result.predicted_sql

        return sql, metadata

    def _two_shot_clarification(
        self,
        question: str,
        evidence: str,
    ) -> ClarificationDialogue:
        """Execute two-shot clarification dialogue.

        Shot 1: Ask clarifying question, get user response
        Shot 2: Summarize understanding, get user confirmation

        This ensures we truly understand before generating SQL.

        Args:
            question: Original question
            evidence: Available evidence

        Returns:
            ClarificationDialogue with all dialogue steps
        """
        # === SHOT 1: Ask clarifying question ===
        clarifying_question = self._generate_clarifying_question(question, evidence)
        user_response = self._simulate_user_response(question, clarifying_question, evidence)

        # === SHOT 2: Verify understanding ===
        understanding_summary = self._generate_understanding_summary(
            question, clarifying_question, user_response, evidence
        )
        user_confirmation = self._simulate_user_confirmation(
            question, understanding_summary, evidence
        )

        # Generate refined question incorporating clarifications
        refined_question = self._generate_refined_question(
            question, clarifying_question, user_response,
            understanding_summary, user_confirmation, evidence
        )

        return ClarificationDialogue(
            clarifying_question=clarifying_question,
            user_response=user_response,
            understanding_summary=understanding_summary,
            user_confirmation=user_confirmation,
            refined_question=refined_question,
        )

    def _generate_clarifying_question(self, question: str, evidence: str) -> str:
        """Generate a clarifying question to identify ambiguity.

        Args:
            question: Original question
            evidence: Available evidence

        Returns:
            Clarifying question string
        """
        prompt = f"""You are helping a user formulate a database query. The following question may be ambiguous or unclear:

Question: "{question}"
{f'Context/Evidence: {evidence}' if evidence else ''}

Your task is to ask ONE clarifying question to resolve the most critical ambiguity. Focus on:
- Undefined terms, acronyms, or domain-specific jargon
- Unclear scope (which records to include/exclude)
- Ambiguous aggregation (count vs sum vs average vs list)
- Missing thresholds, time periods, or numeric criteria
- Unclear entity references or relationships
- Whether the user wants specific values or all matching records

IMPORTANT:
- Do NOT guess or assume what the user means
- Do NOT provide any SQL or database-specific information
- Ask only about the user's INTENT, not technical implementation
- Be specific and concise

Return ONLY the clarifying question, nothing else."""

        response = self.clarifier_llm.generate(prompt)
        return response.content.strip()

    def _simulate_user_response(
        self,
        original_question: str,
        clarifying_question: str,
        evidence: str,
    ) -> str:
        """Simulate user response to clarifying question.

        In evaluation mode, this uses an LLM that has access to the evidence
        to provide a helpful response (simulating a knowledgeable user).

        IMPORTANT: This does NOT leak the SQL answer - it only clarifies intent.

        Args:
            original_question: Original question
            clarifying_question: Clarifying question asked
            evidence: Evidence available

        Returns:
            Simulated user response
        """
        prompt = f"""You are a business user asking a database question. A helpful assistant asked you a clarifying question.

Your original question: "{original_question}"
Clarifying question from assistant: "{clarifying_question}"
{f'Your domain knowledge: {evidence}' if evidence else ''}

Provide a helpful, specific response that clarifies your intent. Guidelines:
- Answer based on the domain knowledge/evidence you have
- Be specific about what you're looking for
- Use natural business language (not SQL or technical terms)
- Do NOT provide the SQL query - you're a business user
- Keep your response concise (1-3 sentences)

Return ONLY your response, nothing else."""

        response = self.clarifier_llm.generate(prompt)
        return response.content.strip()

    def _generate_understanding_summary(
        self,
        original_question: str,
        clarifying_question: str,
        user_response: str,
        evidence: str,
    ) -> str:
        """Generate a summary of understanding to verify with user.

        This is the verification step - we summarize what we think the user wants
        before generating the SQL query.

        Args:
            original_question: Original question
            clarifying_question: Question we asked
            user_response: User's response to our question
            evidence: Available evidence

        Returns:
            Understanding summary for user to confirm
        """
        prompt = f"""You are helping verify understanding before generating a database query.

Original question: "{original_question}"
Clarifying question asked: "{clarifying_question}"
User's response: "{user_response}"
{f'Context: {evidence}' if evidence else ''}

Summarize your understanding of what the user wants. Your summary should:
- Describe the data/information being requested in business terms
- Specify any filters, criteria, or constraints mentioned
- Clarify the desired output format (count, list, total, average, etc.)
- Be in plain language (no SQL or technical terms)
- Be concise (2-4 sentences max)

Format your response as: "Let me confirm: you want to [summary of request]..."

IMPORTANT: Do NOT include any SQL, table names, or column names. Focus only on the business intent.

Return ONLY the summary, nothing else."""

        response = self.clarifier_llm.generate(prompt)
        return response.content.strip()

    def _simulate_user_confirmation(
        self,
        original_question: str,
        understanding_summary: str,
        evidence: str,
    ) -> str:
        """Simulate user confirmation of understanding.

        Args:
            original_question: Original question
            understanding_summary: Our summary of understanding
            evidence: Available evidence

        Returns:
            Simulated user confirmation (or correction)
        """
        prompt = f"""You are a business user verifying that the assistant correctly understands your question.

Your original question: "{original_question}"
Assistant's understanding: "{understanding_summary}"
{f'Your domain knowledge: {evidence}' if evidence else ''}

Review the assistant's understanding and:
- Confirm if it's correct: "Yes, that's correct" or "Yes, exactly"
- OR provide a correction if something is wrong or missing

Guidelines:
- Be brief (1-2 sentences)
- Use natural business language
- Do NOT provide SQL or technical terms
- If mostly correct but needs minor clarification, add it

Return ONLY your response, nothing else."""

        response = self.clarifier_llm.generate(prompt)
        return response.content.strip()

    def _generate_refined_question(
        self,
        original_question: str,
        clarifying_question: str,
        user_response: str,
        understanding_summary: str,
        user_confirmation: str,
        evidence: str,
    ) -> str:
        """Generate a refined, unambiguous question incorporating all clarifications.

        Args:
            original_question: Original question
            clarifying_question: Question asked
            user_response: User's response
            understanding_summary: Our understanding summary
            user_confirmation: User's confirmation/correction
            evidence: Available evidence

        Returns:
            Refined question string ready for SQL generation
        """
        prompt = f"""Based on a clarification dialogue, generate a refined, unambiguous question for SQL generation.

Original question: "{original_question}"
Clarifying question: "{clarifying_question}"
User's clarification: "{user_response}"
Understanding summary: "{understanding_summary}"
User confirmation: "{user_confirmation}"
{f'Evidence: {evidence}' if evidence else ''}

Generate a refined question that:
- Incorporates ALL clarifications from the dialogue
- Is specific and unambiguous
- Can be directly translated to SQL
- Includes any filters, criteria, or constraints mentioned
- Specifies the exact output expected

Return ONLY the refined question, nothing else."""

        response = self.clarifier_llm.generate(prompt)
        return response.content.strip()

    def get_stats(self) -> dict:
        """Get pipeline statistics."""
        stats = dict(self.stats)
        if stats["total_queries"] > 0:
            stats["clarification_rate"] = (
                stats["needs_clarification"] / stats["total_queries"]
            )
            stats["confidence_rate"] = (
                stats["confident_answerable"] / stats["total_queries"]
            )
        return stats

    def reset_stats(self) -> None:
        """Reset statistics."""
        for key in self.stats:
            self.stats[key] = 0


def load_conformal_pipeline(
    base_pipeline: AgenticPipeline,
    model_dir: Path = Path("data/conformal/model"),
    calibrator_dir: Path = Path("data/conformal/calibrator"),
    alpha: float = 0.1,
    clarity_threshold: float = 0.6,
) -> ConformalAgenticPipeline:
    """Load a trained conformal pipeline.

    Args:
        base_pipeline: The underlying agentic pipeline
        model_dir: Directory containing trained classifier
        calibrator_dir: Directory containing calibrator state
        alpha: Desired error rate for conformal prediction
        clarity_threshold: Probability threshold for asking clarification.
                          Lower = more conservative (ask more questions).

    Returns:
        ConformalAgenticPipeline instance
    """
    # Load classifier
    classifier = ConformalClassifier()
    classifier.load(model_dir)

    # Load calibrator
    calibrator = ConformalCalibrator(classifier, alpha=alpha)
    calibrator.load(calibrator_dir)

    return ConformalAgenticPipeline(
        base_pipeline=base_pipeline,
        classifier=classifier,
        calibrator=calibrator,
        clarity_threshold=clarity_threshold,
    )


if __name__ == "__main__":
    from pathlib import Path
    from src.data_loader import BirdDataLoader
    from src.methods.agentic_pipeline import create_agentic_pipeline
    from src.utils.llm_client import OpenAIClient

    # Load a sample pipeline
    loader = BirdDataLoader()
    db_path = loader.get_database_path("financial")
    train_examples = loader.load_train_examples()

    llm = OpenAIClient(model="gpt-4o")
    base_pipeline = create_agentic_pipeline(
        llm_client=llm,
        db_path=db_path,
        db_id="financial",
        train_examples=train_examples,
    )

    # Load conformal wrapper with lower clarity threshold (more conservative)
    try:
        conformal_pipeline = load_conformal_pipeline(
            base_pipeline,
            clarity_threshold=0.6,  # Ask for clarity if P(answerable) < 60%
        )
        print("Conformal pipeline loaded successfully!")
        print("Using two-shot clarification dialogue")
        print(f"Clarity threshold: {conformal_pipeline.clarity_threshold}")

        # Test query
        test_question = "What is the average transaction amount for high-value customers?"
        sql, metadata = conformal_pipeline.generate_sql(test_question)

        print(f"\nQuestion: {test_question}")
        print(f"Conformal prediction: {metadata['conformal_prediction']}")
        print(f"Prediction set: {metadata['prediction_set']}")
        print(f"Is certain: {metadata['is_certain']}")

        if metadata["clarification_triggered"]:
            print("\n=== TWO-SHOT CLARIFICATION DIALOGUE ===")
            dialogue = metadata["dialogue"]
            print(f"\n[Shot 1 - Clarification]")
            print(f"  Q: {dialogue['clarifying_question']}")
            print(f"  A: {dialogue['user_response']}")
            print(f"\n[Shot 2 - Verification]")
            print(f"  Summary: {dialogue['understanding_summary']}")
            print(f"  Confirmation: {dialogue['user_confirmation']}")
            print(f"\n[Refined Question]")
            print(f"  {dialogue['refined_question']}")

        print(f"\nGenerated SQL: {sql}")

    except FileNotFoundError as e:
        print(f"Model not found: {e}")
        print("Train the model first using scripts/12_generate_conformal_dataset.py")
