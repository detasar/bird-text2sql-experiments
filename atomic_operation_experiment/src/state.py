"""
State definitions for the Text-to-SQL pipeline.
Uses TypedDict for LangGraph compatibility.
"""

from typing import TypedDict, Optional, List, Dict, Any, Annotated
from dataclasses import dataclass, field
from enum import Enum
import operator


class QuestionType(str, Enum):
    """Types of SQL questions."""
    COUNT_QUERY = "COUNT_QUERY"
    SUM_QUERY = "SUM_QUERY"
    AVG_QUERY = "AVG_QUERY"
    MAX_QUERY = "MAX_QUERY"
    MIN_QUERY = "MIN_QUERY"
    LIST_QUERY = "LIST_QUERY"
    SINGLE_QUERY = "SINGLE_QUERY"
    BOOLEAN_QUERY = "BOOLEAN_QUERY"
    COMPARE_QUERY = "COMPARE_QUERY"
    RATIO_QUERY = "RATIO_QUERY"


class ResultCardinality(str, Enum):
    """Expected result cardinality."""
    SCALAR = "SCALAR"
    SINGLE_ROW = "SINGLE_ROW"
    MULTI_ROW = "MULTI_ROW"
    BOOLEAN = "BOOLEAN"


class Difficulty(str, Enum):
    """Query difficulty levels."""
    SIMPLE = "SIMPLE"
    MODERATE = "MODERATE"
    CHALLENGING = "CHALLENGING"


# ============================================================================
# KNOWLEDGE LAYER STATE
# ============================================================================

@dataclass
class TableSchema:
    """Schema information for a single table."""
    name: str
    columns: List[Dict[str, Any]]
    primary_key: Optional[str] = None
    foreign_keys: List[Dict[str, str]] = field(default_factory=list)
    sample_values: Dict[str, List[Any]] = field(default_factory=dict)


@dataclass
class RawSchema:
    """Complete database schema."""
    tables: List[TableSchema]
    foreign_keys: List[Dict[str, str]]


@dataclass
class Ontology:
    """Domain ontology loaded from file."""
    status: str  # LOADED | NOT_FOUND
    value_mappings: Dict[str, Dict[str, str]]  # column -> {natural: db_value}
    column_meanings: Dict[str, str]  # table.column -> meaning
    join_patterns: List[Dict[str, Any]]
    business_rules: List[str]
    compound_terms: List[str]


@dataclass
class ParsedEvidence:
    """Parsed evidence from question hints."""
    value_mappings: List[Dict[str, Any]]
    calculations: List[Dict[str, str]]
    column_hints: List[Dict[str, str]]
    business_rules: List[Dict[str, str]]


@dataclass
class RAGExample:
    """A retrieved similar example."""
    question: str
    sql: str
    db_id: str
    similarity_score: float
    same_domain: bool


@dataclass
class RAGResult:
    """Results from RAG retrieval."""
    examples: List[RAGExample]
    patterns_identified: List[str]


@dataclass
class DomainContext:
    """Compiled domain knowledge for query processing."""
    tables: Dict[str, Dict[str, Any]]  # table_name -> {description, key_columns, role}
    columns: Dict[str, Dict[str, Any]]  # table.column -> {meaning, value_mapping, type, samples}
    relationships: List[Dict[str, Any]]
    value_dictionary: Dict[str, Dict[str, Any]]  # natural_term -> {column, value, source}
    compound_terms: List[str]
    sql_patterns: List[Dict[str, str]]


# ============================================================================
# QUESTION COMPREHENSION STATE
# ============================================================================

@dataclass
class Token:
    """A single token from tokenization."""
    text: str
    token_type: str  # WORD, NUMBER, DATE, PUNCTUATION, COMPOUND
    original: str
    position: int


@dataclass
class TokenizationResult:
    """Result of tokenization."""
    tokens: List[Token]
    compounds: List[str]
    normalized_question: str


@dataclass
class NumberDateResult:
    """Result of number/date recognition."""
    numbers: List[Dict[str, Any]]
    dates: List[Dict[str, Any]]
    ranges: List[Dict[str, Any]]


@dataclass
class TaggedToken:
    """A POS-tagged token."""
    token: str
    pos: str
    lemma: str
    sql_relevance: str  # SELECT, WHERE, JOIN, GROUP, ORDER, AGG, NONE


@dataclass
class DependencyResult:
    """Result of dependency parsing."""
    dependencies: List[Dict[str, Any]]
    root: str
    sql_mapping_hints: Dict[str, Any]


@dataclass
class QuestionClassification:
    """Result of question type classification."""
    question_type: QuestionType
    secondary_types: List[QuestionType]
    result_cardinality: ResultCardinality
    aggregation_scope: str  # GLOBAL, GROUPED, NONE
    expected_output_description: str
    sql_template_hint: str
    confidence: float


@dataclass
class Entity:
    """An extracted entity."""
    text: str
    entity_type: str  # primary, secondary, filter
    confidence: float


@dataclass
class Attribute:
    """An extracted attribute."""
    text: str
    entity_ref: Optional[str]
    attr_type: str  # filter, select, group


@dataclass
class ExtractedEntities:
    """Result of entity extraction."""
    entities: List[Entity]
    attributes: List[Attribute]
    values: List[Dict[str, Any]]
    relationships: List[Dict[str, Any]]


# ============================================================================
# SCHEMA COMPREHENSION STATE
# ============================================================================

@dataclass
class TableMapping:
    """Mapping from entity to table."""
    entity: str
    table: str
    confidence: float
    match_type: str  # exact, semantic, plural
    reason: str


@dataclass
class ColumnMapping:
    """Mapping from attribute to column."""
    attribute: str
    column: str
    table: str
    confidence: float
    mapping_source: str


@dataclass
class ValueMapping:
    """Mapping from natural value to database value."""
    natural_value: str
    database_value: str
    column: str
    confidence: float
    source: str


@dataclass
class Relationship:
    """A relationship between tables."""
    from_table: str
    to_table: str
    join_condition: str
    relationship_type: str  # one-to-many, many-to-many


@dataclass
class JoinPath:
    """A join in the join path."""
    table: str
    join_type: str  # BASE, INNER JOIN, LEFT JOIN
    condition: Optional[str]


# ============================================================================
# PLANNING STATE
# ============================================================================

@dataclass
class SelectElement:
    """An element in the SELECT clause."""
    element_type: str  # column, aggregation, expression
    expression: str
    alias: Optional[str]


@dataclass
class WhereCondition:
    """A condition in the WHERE clause."""
    column: str
    operator: str
    value: str


@dataclass
class QueryBlueprint:
    """Complete query blueprint."""
    select: Dict[str, Any]
    from_clause: Dict[str, Any]
    joins: List[Dict[str, Any]]
    where: Optional[Dict[str, Any]]
    group_by: Optional[List[str]]
    having: Optional[Dict[str, Any]]
    order_by: Optional[List[Dict[str, Any]]]
    limit: Optional[int]


@dataclass
class DifficultyClassification:
    """Result of difficulty classification."""
    difficulty: Difficulty
    complexity_factors: List[str]
    recommended_model: str
    confidence: float


# ============================================================================
# SYNTHESIS STATE
# ============================================================================

@dataclass
class SQLResult:
    """Result of SQL generation."""
    sql: str
    explanation: str
    confidence: float
    model_used: str


@dataclass
class SQLCandidate:
    """A SQL candidate for voting."""
    sql: str
    approach_description: str
    confidence: float
    execution_result: Optional[Any] = None
    execution_success: bool = False
    error: Optional[str] = None


@dataclass
class VotingResult:
    """Result of candidate voting."""
    winning_sql: str
    result_value: Any
    vote_count: int
    total_candidates: int
    agreement_ratio: float
    all_results: List[Dict[str, Any]]


# ============================================================================
# VALIDATION STATE
# ============================================================================

@dataclass
class ExecutionResult:
    """Result of SQL execution."""
    success: bool
    result: Optional[Any]
    row_count: Optional[int]
    columns: Optional[List[str]]
    error: Optional[str]


@dataclass
class ReasonablenessCheck:
    """Result of reasonableness checking."""
    is_reasonable: bool
    checks_passed: List[str]
    concerns: List[str]
    recommendation: str  # ACCEPT, REFINE, REJECT


@dataclass
class ErrorDiagnosis:
    """Result of error diagnosis."""
    error_type: str
    root_cause: str
    suggested_fix: str
    corrected_sql: Optional[str]


# ============================================================================
# MAIN PIPELINE STATE (TypedDict for LangGraph)
# ============================================================================

class Text2SQLState(TypedDict, total=False):
    """
    Complete state for the text-to-SQL pipeline.
    Uses TypedDict for LangGraph compatibility.
    """

    # ============== INPUT ==============
    question: str
    evidence: str
    db_id: str
    db_path: str
    ontology_dir: str

    # ============== KNOWLEDGE LAYER ==============
    raw_schema: Dict[str, Any]
    ontology: Dict[str, Any]
    parsed_evidence: Dict[str, Any]
    rag_examples: Dict[str, Any]
    DOMAIN_CONTEXT: Dict[str, Any]

    # ============== PHASE 1: QUESTION COMPREHENSION ==============
    tokens: Dict[str, Any]
    numbers_dates: Dict[str, Any]
    tagged_tokens: Dict[str, Any]
    dependencies: Dict[str, Any]
    question_type: Dict[str, Any]
    extracted_entities: Dict[str, Any]
    disambiguated_intent: Dict[str, Any]

    # ============== PHASE 1.5: CLARIFICATION LAYER ==============
    ambiguity_analysis: Dict[str, Any]  # From AmbiguityDetector
    human_guidance: Dict[str, Any]      # From GuidanceProvider
    verified_clarity: Dict[str, Any]    # From ClarityVerifier (double-check)
    verified_semantics: Dict[str, Any]  # Verified semantic meanings
    clarified_question: str             # Reworded unambiguous question
    needs_clarification: bool           # Flag for ambiguity detection

    # ============== PHASE 2: SCHEMA COMPREHENSION ==============
    table_mappings: Dict[str, Any]
    column_mappings: Dict[str, Any]
    relationships: Dict[str, Any]
    schema_completeness: Dict[str, Any]

    # ============== PHASE 3: SEMANTIC BRIDGING ==============
    resolved_values: Dict[str, Any]
    calculations: Dict[str, Any]
    join_path: Dict[str, Any]

    # ============== PHASE 4: QUERY PLANNING ==============
    query_blueprint: Dict[str, Any]
    difficulty_classification: Dict[str, Any]

    # ============== PHASE 5: SQL SYNTHESIS ==============
    primary_sql: Dict[str, Any]
    sql_candidates: List[Dict[str, Any]]
    voting_result: Dict[str, Any]

    # ============== PHASE 6: VALIDATION ==============
    syntax_validation: Dict[str, Any]
    execution_result: Dict[str, Any]
    reasonableness_check: Dict[str, Any]
    error_diagnosis: Dict[str, Any]
    refined_sql: Dict[str, Any]
    refinement_iteration: int

    # ============== OUTPUT ==============
    final_sql: str
    final_result: Any
    metadata: Dict[str, Any]

    # ============== CONTROL FLAGS ==============
    needs_disambiguation: bool
    has_calculation_hints: bool
    needs_candidates: bool
    execution_failed: bool
    needs_refinement: bool

    # ============== ERROR TRACKING ==============
    errors: List[Dict[str, Any]]


def create_initial_state(
    question: str,
    db_id: str,
    db_path: str,
    evidence: str = "",
    ontology_dir: str = "data/ontologies"
) -> Text2SQLState:
    """Create initial state for a new query."""
    return Text2SQLState(
        question=question,
        evidence=evidence,
        db_id=db_id,
        db_path=db_path,
        ontology_dir=ontology_dir,
        refinement_iteration=0,
        needs_disambiguation=False,
        needs_clarification=False,
        has_calculation_hints=False,
        needs_candidates=False,
        execution_failed=False,
        needs_refinement=False,
        errors=[]
    )
