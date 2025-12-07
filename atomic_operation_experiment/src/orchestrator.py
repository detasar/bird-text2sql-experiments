"""
Main Orchestrator for the Text-to-SQL Pipeline

Uses LangGraph to orchestrate all agents in a state graph.
Implements the full pipeline from question to SQL.
"""

import logging
from typing import Dict, Any, Optional, List
from pathlib import Path

from langgraph.graph import StateGraph, END

from src.config import Config, DEFAULT_CONFIG
from src.state import Text2SQLState, create_initial_state

# Import all agents
from src.agents import (
    # Knowledge
    SchemaRetriever,
    OntologyLoader,
    EvidenceParser,
    RAGRetriever,
    ContextCompiler,
    # SemanticRetriever,  # DISABLED: Made results worse (64% vs 74.5%)
    # Question
    Tokenizer,
    QuestionClassifier,
    EntityExtractor,
    IntentDisambiguator,
    # Clarification (new layer)
    AmbiguityDetector,
    GuidanceProvider,
    ClarityVerifier,
    # Schema
    TableIdentifier,
    ColumnIdentifier,
    JoinPathFinder,
    # JoinPathAdvisor,  # DISABLED: Made results worse
    # Bridging
    ValueResolver,
    CalculationInferencer,
    # Synthesis
    BlueprintGenerator,
    SQLGenerator,
    # Validation
    SQLExecutor,
    ErrorHandler,
)


logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class Text2SQLOrchestrator:
    """
    Main orchestrator for the text-to-SQL pipeline.

    Orchestrates all agents in a LangGraph state graph with
    conditional routing and error handling.
    """

    def __init__(
        self,
        config: Config = None,
        ontology_dir: str = None,
        vector_store_dir: str = None
    ):
        """
        Initialize the orchestrator.

        Args:
            config: Pipeline configuration
            ontology_dir: Directory containing ontology files
            vector_store_dir: Directory containing vector stores
        """
        self.config = config or DEFAULT_CONFIG
        self.ontology_dir = ontology_dir or self.config.pipeline.ontology_dir
        self.vector_store_dir = vector_store_dir or self.config.pipeline.vector_store_dir

        # Initialize agents
        self._init_agents()

        # Build the graph
        self.graph = self._build_graph()
        self.compiled_graph = self.graph.compile()

    def _init_agents(self):
        """Initialize all agents."""
        # Knowledge agents
        self.schema_retriever = SchemaRetriever(config=self.config)
        self.ontology_loader = OntologyLoader(
            config=self.config,
            ontology_dir=self.ontology_dir
        )
        self.evidence_parser = EvidenceParser(config=self.config)
        self.rag_retriever = RAGRetriever(
            config=self.config,
            vector_store_dir=self.vector_store_dir
        )
        self.context_compiler = ContextCompiler(config=self.config)

        # DISABLED: Semantic retriever (made results worse - 64% vs 74.5%)
        # self.semantic_retriever = SemanticRetriever(...)

        # Question agents
        self.tokenizer = Tokenizer(config=self.config)
        self.question_classifier = QuestionClassifier(config=self.config)
        self.entity_extractor = EntityExtractor(config=self.config)
        self.intent_disambiguator = IntentDisambiguator(config=self.config)

        # Clarification agents (new layer)
        self.ambiguity_detector = AmbiguityDetector(config=self.config)
        self.guidance_provider = GuidanceProvider(config=self.config)
        self.clarity_verifier = ClarityVerifier(config=self.config)

        # Schema agents
        self.table_identifier = TableIdentifier(config=self.config)
        self.column_identifier = ColumnIdentifier(config=self.config)
        self.join_path_finder = JoinPathFinder(config=self.config)

        # DISABLED: Join path advisor (made results worse)
        # self.join_path_advisor = JoinPathAdvisor(...)

        # Bridging agents
        self.value_resolver = ValueResolver(config=self.config)
        self.calculation_inferencer = CalculationInferencer(config=self.config)

        # Synthesis agents
        self.blueprint_generator = BlueprintGenerator(config=self.config)
        self.sql_generator = SQLGenerator(config=self.config)

        # Validation agents
        self.sql_executor = SQLExecutor(config=self.config)
        self.error_handler = ErrorHandler(config=self.config)

    def _build_graph(self) -> StateGraph:
        """
        Build the LangGraph state graph.

        Returns:
            StateGraph for the pipeline
        """
        # Create state graph
        graph = StateGraph(Text2SQLState)

        # ============== KNOWLEDGE PHASE ==============
        graph.add_node("retrieve_schema", self.schema_retriever)
        graph.add_node("load_ontology", self.ontology_loader)
        graph.add_node("parse_evidence", self.evidence_parser)
        graph.add_node("retrieve_rag", self.rag_retriever)
        # DISABLED: graph.add_node("retrieve_semantic", self.semantic_retriever)
        graph.add_node("compile_context", self.context_compiler)

        # ============== QUESTION PHASE ==============
        graph.add_node("tokenize", self.tokenizer)
        graph.add_node("classify_question", self.question_classifier)
        graph.add_node("extract_entities", self.entity_extractor)
        graph.add_node("disambiguate_intent", self.intent_disambiguator)

        # ============== CLARIFICATION PHASE (NEW) ==============
        graph.add_node("detect_ambiguity", self.ambiguity_detector)
        graph.add_node("provide_guidance", self.guidance_provider)
        graph.add_node("verify_clarity", self.clarity_verifier)

        # ============== SCHEMA PHASE ==============
        graph.add_node("identify_tables", self.table_identifier)
        # DISABLED: graph.add_node("advise_join_path", self.join_path_advisor)
        graph.add_node("identify_columns", self.column_identifier)
        graph.add_node("find_join_path", self.join_path_finder)

        # ============== BRIDGING PHASE ==============
        graph.add_node("resolve_values", self.value_resolver)
        graph.add_node("infer_calculations", self.calculation_inferencer)

        # ============== SYNTHESIS PHASE ==============
        graph.add_node("generate_blueprint", self.blueprint_generator)
        graph.add_node("generate_sql", self.sql_generator)

        # ============== VALIDATION PHASE ==============
        graph.add_node("execute_sql", self.sql_executor)
        graph.add_node("handle_error", self.error_handler)
        graph.add_node("finalize", self._finalize_result)

        # ============== EDGES ==============

        # Entry point
        graph.set_entry_point("retrieve_schema")

        # Knowledge phase - parallel where possible, but some dependencies
        graph.add_edge("retrieve_schema", "load_ontology")
        graph.add_edge("load_ontology", "parse_evidence")
        graph.add_edge("parse_evidence", "retrieve_rag")
        # DISABLED: Semantic retrieval made results worse (64% vs 74.5%)
        # graph.add_edge("retrieve_rag", "retrieve_semantic")
        # graph.add_edge("retrieve_semantic", "compile_context")
        graph.add_edge("retrieve_rag", "compile_context")

        # Question phase - sequential
        graph.add_edge("compile_context", "tokenize")
        graph.add_edge("tokenize", "classify_question")
        graph.add_edge("classify_question", "extract_entities")
        graph.add_edge("extract_entities", "disambiguate_intent")

        # Clarification phase - detects ambiguity, provides guidance, verifies understanding
        graph.add_edge("disambiguate_intent", "detect_ambiguity")
        graph.add_edge("detect_ambiguity", "provide_guidance")
        graph.add_edge("provide_guidance", "verify_clarity")  # Double-check loop

        # Schema phase - sequential with dependencies (now uses verified clarified question)
        graph.add_edge("verify_clarity", "identify_tables")
        # DISABLED: Join path advisor made results worse (64% vs 74.5%)
        # graph.add_edge("identify_tables", "advise_join_path")
        # graph.add_edge("advise_join_path", "identify_columns")
        graph.add_edge("identify_tables", "identify_columns")
        graph.add_edge("identify_columns", "find_join_path")

        # Bridging phase
        graph.add_edge("find_join_path", "resolve_values")
        graph.add_edge("resolve_values", "infer_calculations")

        # Synthesis phase
        graph.add_edge("infer_calculations", "generate_blueprint")
        graph.add_edge("generate_blueprint", "generate_sql")

        # Validation phase with conditional routing
        graph.add_edge("generate_sql", "execute_sql")

        # Conditional: if execution failed, try to fix
        graph.add_conditional_edges(
            "execute_sql",
            self._should_retry,
            {
                "retry": "handle_error",
                "success": "finalize",
                "give_up": "finalize"
            }
        )

        # Error handler loops back to execute
        graph.add_conditional_edges(
            "handle_error",
            self._has_fix,
            {
                "has_fix": "execute_sql",
                "no_fix": "finalize"
            }
        )

        # End
        graph.add_edge("finalize", END)

        return graph

    def _should_retry(self, state: Dict[str, Any]) -> str:
        """Determine if we should retry after execution failure."""
        execution = state.get("execution_result", {})
        iteration = state.get("refinement_iteration", 0)

        if execution.get("success"):
            return "success"

        if iteration >= self.config.pipeline.max_refinement_iterations:
            return "give_up"

        return "retry"

    def _has_fix(self, state: Dict[str, Any]) -> str:
        """Check if error handler produced a fix."""
        refined = state.get("refined_sql", {})
        if refined.get("sql"):
            return "has_fix"
        return "no_fix"

    def _finalize_result(self, state: Dict[str, Any]) -> Dict[str, Any]:
        """Finalize the pipeline result."""
        execution = state.get("execution_result", {})
        primary_sql = state.get("primary_sql", {})
        refined_sql = state.get("refined_sql", {})

        # Use refined SQL if available
        final_sql = refined_sql.get("sql") if refined_sql.get("sql") else primary_sql.get("sql", "")

        return {
            "final_sql": final_sql,
            "final_result": execution.get("result"),
            "metadata": {
                "success": execution.get("success", False),
                "row_count": execution.get("row_count"),
                "refinement_iterations": state.get("refinement_iteration", 0),
                "model_used": primary_sql.get("model_used"),
                "confidence": primary_sql.get("confidence"),
                "errors": state.get("errors", [])
            }
        }

    def run(
        self,
        question: str,
        db_id: str,
        db_path: str,
        evidence: str = ""
    ) -> Dict[str, Any]:
        """
        Run the full pipeline on a question.

        Args:
            question: Natural language question
            db_id: Database identifier
            db_path: Path to SQLite database
            evidence: Optional evidence/hints

        Returns:
            Pipeline result with final_sql and metadata
        """
        # Create initial state
        initial_state = create_initial_state(
            question=question,
            db_id=db_id,
            db_path=db_path,
            evidence=evidence,
            ontology_dir=self.ontology_dir
        )

        logger.info(f"Running pipeline for: {question[:50]}...")

        # Run the graph
        try:
            final_state = self.compiled_graph.invoke(initial_state)

            return {
                "question": question,
                "final_sql": final_state.get("final_sql", ""),
                "result": final_state.get("final_result"),
                "metadata": final_state.get("metadata", {}),
                "success": final_state.get("metadata", {}).get("success", False)
            }

        except Exception as e:
            logger.exception(f"Pipeline failed for: {question[:50]}...")
            return {
                "question": question,
                "final_sql": "",
                "result": None,
                "metadata": {"error": str(e), "success": False},
                "success": False
            }

    def run_batch(
        self,
        examples: List[Dict[str, Any]],
        db_path: str
    ) -> List[Dict[str, Any]]:
        """
        Run pipeline on multiple examples.

        Args:
            examples: List of dicts with question, db_id, evidence
            db_path: Path to SQLite database

        Returns:
            List of pipeline results
        """
        results = []

        for i, example in enumerate(examples):
            logger.info(f"Processing example {i+1}/{len(examples)}")

            result = self.run(
                question=example.get("question", ""),
                db_id=example.get("db_id", ""),
                db_path=db_path,
                evidence=example.get("evidence", "")
            )

            # Add ground truth if available
            if "SQL" in example:
                result["ground_truth"] = example["SQL"]

            results.append(result)

        return results


def create_orchestrator(
    config: Config = None,
    ontology_dir: str = None,
    vector_store_dir: str = None
) -> Text2SQLOrchestrator:
    """
    Factory function to create an orchestrator.

    Args:
        config: Pipeline configuration
        ontology_dir: Directory containing ontology files
        vector_store_dir: Directory containing vector stores

    Returns:
        Configured Text2SQLOrchestrator instance
    """
    return Text2SQLOrchestrator(
        config=config,
        ontology_dir=ontology_dir,
        vector_store_dir=vector_store_dir
    )


if __name__ == "__main__":
    import json

    # Example usage
    orchestrator = create_orchestrator(
        ontology_dir="data/ontologies",
        vector_store_dir="data/vector_stores"
    )

    # Test question
    result = orchestrator.run(
        question="How many accounts have transactions with type 'PRIJEM'?",
        db_id="financial",
        db_path="data/bird/dev/dev_databases/financial/financial.sqlite",
        evidence="PRIJEM means credit/income"
    )

    print(json.dumps(result, indent=2, default=str))
