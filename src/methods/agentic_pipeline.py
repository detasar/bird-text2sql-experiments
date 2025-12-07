"""Multi-Step Agentic Pipeline for Text-to-SQL.

Architecture:
    Phase 1: Schema Understanding Agent - Identify relevant tables/columns
    Phase 2: Disambiguation Agent (NEW) - Resolve ambiguous terms using ontology
    Phase 3: Domain Knowledge Agent - Apply ontology/value mappings
    Phase 4: Few-Shot Retrieval Agent - Find similar examples from TRAIN
    Phase 5: SQL Generation Agent - Generate multiple candidates with disambiguation hints
    Phase 6: Validation & Refinement Agent - Execute, validate, refine

Key Improvements:
    - Disambiguation rules to prevent wrong table selection (40% of errors)
    - Complex query pattern detection for subqueries/aggregations (30% of errors)
    - Enhanced date format handling (10% of errors)
    - Table selection validation before SQL generation

Data Strategy (NO LEAKAGE):
    - TRAIN (9,428 examples) → Few-shot index only
    - DEV (1,534 examples) → Test only, never in training

Target: 80%+ accuracy on financial database
"""

from __future__ import annotations

import json
import re
import sqlite3
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from collections import Counter
import numpy as np

from src.data_loader import BirdExample, BirdDataLoader
from src.schema_extractor import DatabaseSchema, SchemaExtractor
from src.utils.llm_client import BaseLLMClient, LLMResponse


# ============================================================================
# DATA CLASSES
# ============================================================================

@dataclass
class SchemaContext:
    """Extracted schema context for a question."""
    relevant_tables: List[str]
    relevant_columns: Dict[str, List[str]]  # table -> columns
    join_paths: List[str]
    reasoning: str


@dataclass
class DisambiguationResult:
    """Result from disambiguation agent."""
    table_selection: Dict[str, str]  # ambiguous term -> correct table
    date_formats: Dict[str, str]  # table.column -> format info
    complex_patterns: List[str]  # detected complex query patterns
    warnings: List[str]  # potential mistakes to avoid
    reasoning: str


@dataclass
class DomainKnowledge:
    """Domain-specific knowledge for SQL generation."""
    value_mappings: Dict[str, str]  # natural language -> DB value
    business_rules: List[str]
    hints: str
    disambiguation: Optional[DisambiguationResult] = None


@dataclass
class FewShotExample:
    """Retrieved few-shot example from training set."""
    question: str
    sql: str
    evidence: str
    db_id: str
    similarity: float
    embedding: Optional[np.ndarray] = None


@dataclass
class SQLCandidate:
    """SQL candidate with execution results."""
    sql: str
    source: str
    success: bool = False
    error: str = ""
    result: Any = None
    result_count: int = 0
    confidence: float = 0.0


@dataclass
class AgenticResult:
    """Final result from agentic pipeline."""
    question: str
    predicted_sql: str
    ground_truth_sql: str
    db_id: str
    tokens_used: int
    candidates_generated: int
    selected_source: str
    confidence: float
    schema_context: Optional[SchemaContext] = None
    domain_knowledge: Optional[DomainKnowledge] = None
    refinement_attempts: int = 0


# ============================================================================
# PROMPTS
# ============================================================================

SCHEMA_UNDERSTANDING_PROMPT = """You are a database schema analyst. Given a natural language question and database schema, identify which tables and columns are needed.

Question: {question}
Evidence: {evidence}

Database Schema:
{schema}

Analyze and output JSON with:
{{
    "relevant_tables": ["table1", "table2"],
    "relevant_columns": {{"table1": ["col1", "col2"], "table2": ["col3"]}},
    "join_paths": ["table1.fk = table2.pk"],
    "reasoning": "brief explanation"
}}

Output ONLY valid JSON."""


DOMAIN_KNOWLEDGE_PROMPT = """You are a domain expert for a Czech banking database. Extract domain-specific knowledge needed for SQL generation.

Question: {question}
Evidence: {evidence}

Known Value Mappings (CRITICAL - use exact DB values!):
{known_mappings}

Database values you should know:
- account.frequency: 'POPLATEK MESICNE' (monthly), 'POPLATEK PO OBRATU' (after transaction), 'POPLATEK TYDNE' (weekly)
- loan.status: 'A' (paid OK), 'B' (unpaid), 'C' (running OK), 'D' (in debt)
- trans.type: 'PRIJEM' (credit/income), 'VYDAJ' (debit/expense)
- trans.operation: 'VYBER KARTOU' (card withdrawal), 'VYBER' (cash withdrawal)
- card.type: 'gold', 'classic', 'junior' (lowercase)
- client.gender: 'M' (male), 'F' (female)
- disp.type: 'OWNER', 'DISPONENT'
- district.A3: region name (Prague, east Bohemia, etc.)

Join patterns:
- card->client: card.disp_id = disp.disp_id AND disp.client_id = client.client_id
- account->client: disp.account_id = account.account_id AND disp.client_id = client.client_id
- loan->client: loan.account_id = account.account_id, then account->client

Output JSON:
{{
    "value_mappings": {{"natural phrase": "DB_VALUE"}},
    "business_rules": ["rule1", "rule2"],
    "hints": "specific hints for this query"
}}

Output ONLY valid JSON."""


SQL_GENERATION_PROMPT = """Generate SQL for this database question.

DATABASE SCHEMA:
{schema}

DOMAIN KNOWLEDGE (CRITICAL - follow these hints!):
{domain_knowledge}

SIMILAR EXAMPLES FROM TRAINING:
{few_shots}

YOUR TASK:
Question: {question}
Evidence: {evidence}
Schema Context: {schema_context}

CRITICAL RULES:
1. **FOLLOW TABLE HINTS** - If domain knowledge says "use table X directly", do NOT add unnecessary JOINs!
2. **HEED WARNINGS** - Read warnings carefully. If warned about confusion, pick the simpler interpretation.
3. Use EXACT values from domain knowledge (case-sensitive!)
4. SQLite syntax (LIMIT not TOP, use strftime for dates)
5. **SIMPLER IS BETTER** - If a simple SELECT without JOINs can answer the question, prefer that.
6. Only JOIN tables when the question EXPLICITLY requires data from multiple tables.

Output ONLY the SQL query wrapped in ```sql blocks."""


DISAMBIGUATION_PROMPT = """You are an expert at identifying the CORRECT approach to database questions. Your job is to prevent common mistakes.

KNOWN PITFALLS - Watch for these:
{disambiguation_rules}

DATE FORMATS in this database:
{date_formats}

COMPLEX QUERY PATTERNS:
{complex_patterns}

Question: {question}
Evidence: {evidence}

Analyze carefully and output JSON with SPECIFIC guidance:
{{
    "table_selection": {{"term_in_question": "use_this_table_only"}},
    "date_format_notes": ["specific handling instructions"],
    "complex_pattern_detected": ["pattern_name if any"],
    "warnings": ["SPECIFIC mistake to avoid for THIS question"],
    "reasoning": "If asking about X, use table Y directly. Do NOT join with Z because..."
}}

IMPORTANT: Be specific! If the question can be answered with ONE table, say "use gasstations ONLY - no joins needed".

Output ONLY valid JSON."""


REFINEMENT_PROMPT = """The SQL query failed with an error. Fix it.

Original Question: {question}
Evidence: {evidence}

Failed SQL:
{failed_sql}

Error:
{error}

Database Schema (relevant tables):
{schema}

COMMON MISTAKES TO AVOID:
{common_mistakes}

Fix the SQL query. Common issues:
- Wrong table/column names
- Missing JOINs
- Syntax errors
- Wrong date format (use strftime('%Y', date) for year extraction)
- Using wrong table for the query type

Output ONLY the corrected SQL in ```sql blocks."""


# ============================================================================
# AGENTIC PIPELINE
# ============================================================================

class AgenticPipeline:
    """Multi-step agentic pipeline for text-to-SQL."""

    def __init__(
        self,
        llm_client: BaseLLMClient,
        db_path: Path,
        db_id: str,
        train_examples: List[BirdExample] = None,
        ontology_path: Optional[Path] = None,
        num_shots: int = 5,
        max_refinement_attempts: int = 2,
        index_cache_path: Optional[Path] = None,
    ):
        self.llm_client = llm_client
        self.db_path = db_path
        self.db_id = db_id
        self.num_shots = num_shots
        self.max_refinement_attempts = max_refinement_attempts
        self.index_cache_path = index_cache_path or Path("data/cache/few_shot_index.pkl")

        # Extract schema
        self.extractor = SchemaExtractor(sample_rows=3)
        self.schema = self.extractor.extract(db_path, db_id)
        self.schema_str = "\n\n".join(t.ddl for t in self.schema.tables.values())

        # Load ontology with all new features
        self.ontology = self._load_full_ontology(ontology_path)
        self.known_mappings = self.ontology.get("value_mappings_str", "(use default mappings above)")
        self.disambiguation_rules = self.ontology.get("disambiguation_rules", {})
        self.date_formats = self.ontology.get("date_formats", {})
        self.complex_patterns = self.ontology.get("complex_query_patterns", {})
        self.common_mistakes = self.ontology.get("common_mistakes_to_avoid", [])

        # Build few-shot index from TRAIN data (not dev!)
        self.few_shot_index: List[FewShotExample] = []
        if train_examples:
            self._build_few_shot_index(train_examples)

    def _load_full_ontology(self, path: Optional[Path]) -> Dict:
        """Load complete ontology with all features."""
        if not path or not path.exists():
            return {}

        with open(path) as f:
            ontology = json.load(f)

        # Extract value mappings as string
        lines = []
        for col, info in ontology.get("value_mappings", {}).items():
            if isinstance(info, dict) and "mappings" in info:
                for phrase, value in list(info.get("mappings", {}).items())[:5]:
                    lines.append(f"'{phrase}' -> '{value}'")
        ontology["value_mappings_str"] = "\n".join(lines) if lines else "(use default mappings)"

        return ontology

    def _format_disambiguation_rules(self) -> str:
        """Format disambiguation rules for prompt."""
        if not self.disambiguation_rules:
            return "(no specific disambiguation rules)"

        lines = []
        # Critical table selection rules
        critical = self.disambiguation_rules.get("CRITICAL_TABLE_SELECTION", {})
        for key, rule in critical.items():
            if isinstance(rule, dict):
                lines.append(f"- {key}: {rule.get('explanation', '')}")

        # Common confusions
        confusions = self.disambiguation_rules.get("COMMON_CONFUSIONS", [])
        for conf in confusions[:3]:
            if isinstance(conf, dict):
                lines.append(f"- '{conf.get('phrase', '')}': {conf.get('explanation', '')}")

        return "\n".join(lines) if lines else "(no specific rules)"

    def _format_date_formats(self) -> str:
        """Format date format info for prompt."""
        if not self.date_formats:
            return "(standard date formats)"

        lines = []
        for table_col, info in self.date_formats.items():
            if isinstance(info, dict):
                lines.append(f"- {table_col}: {info.get('format', '')} - {info.get('description', '')}")
                if "year_extraction" in info:
                    lines.append(f"  Year extraction: {info['year_extraction']}")

        return "\n".join(lines) if lines else "(standard date formats)"

    def _format_complex_patterns(self) -> str:
        """Format complex query patterns for prompt with SQL guidance."""
        if not self.complex_patterns:
            return "(no specific patterns)"

        lines = []
        for name, pattern in list(self.complex_patterns.items())[:5]:
            if isinstance(pattern, dict):
                triggers = pattern.get("trigger_phrases", [])
                lines.append(f"- {name}:")
                lines.append(f"  Triggers: {triggers[:4]}")
                # Include critical guidance
                if "critical_distinction" in pattern:
                    lines.append(f"  ⚠️ CRITICAL: {pattern['critical_distinction']}")
                if "critical_note" in pattern:
                    lines.append(f"  ⚠️ NOTE: {pattern['critical_note']}")
                # Wrong approaches (can be multiple)
                for key in ["wrong_approach", "wrong_approach_1", "wrong_approach_2"]:
                    if key in pattern:
                        lines.append(f"  ❌ WRONG: {pattern[key]}")
                if "correct_approach" in pattern:
                    lines.append(f"  ✅ CORRECT: {pattern['correct_approach']}")
                if "sql_structure" in pattern:
                    lines.append(f"  SQL: {pattern['sql_structure']}")
                if "output_format" in pattern:
                    lines.append(f"  OUTPUT: {pattern['output_format']}")
                if "column_mapping" in pattern:
                    cm = pattern["column_mapping"]
                    if isinstance(cm, dict):
                        lines.append(f"  COLUMNS: {', '.join(f'{k}={v}' for k,v in list(cm.items())[:3])}")
                if "pattern" in pattern and "sql_structure" not in pattern:
                    lines.append(f"  Pattern: {pattern['pattern'][:100]}")

        return "\n".join(lines) if lines else "(no specific patterns)"

    def _format_common_mistakes(self) -> str:
        """Format common mistakes for prompts."""
        if not self.common_mistakes:
            return "(be careful with table selection and joins)"

        lines = []
        for mistake in self.common_mistakes[:5]:
            if isinstance(mistake, dict):
                lines.append(f"- WRONG: {mistake.get('mistake', '')}")
                lines.append(f"  CORRECT: {mistake.get('correct', '')}")

        return "\n".join(lines) if lines else "(be careful)"

    def _build_few_shot_index(self, examples: List[BirdExample]) -> None:
        """Build few-shot index with embeddings from TRAIN examples.

        Uses caching to avoid re-computing embeddings on every run.
        """
        import pickle

        # Check if cached index exists
        if self.index_cache_path.exists():
            try:
                print(f"Loading cached few-shot index from {self.index_cache_path}...", flush=True)
                with open(self.index_cache_path, "rb") as f:
                    self.few_shot_index = pickle.load(f)
                print(f"  Loaded {len(self.few_shot_index)} examples from cache", flush=True)
                return
            except Exception as e:
                print(f"  Cache load failed ({e}), rebuilding...", flush=True)

        print(f"Building few-shot index from {len(examples)} TRAIN examples...", flush=True)

        try:
            from openai import OpenAI
            client = OpenAI()

            # Batch embed for efficiency
            batch_size = 100
            for i in range(0, len(examples), batch_size):
                batch = examples[i:i+batch_size]
                texts = [ex.question for ex in batch]

                response = client.embeddings.create(
                    model="text-embedding-3-small",
                    input=texts,
                )

                for j, ex in enumerate(batch):
                    embedding = np.array(response.data[j].embedding)
                    self.few_shot_index.append(FewShotExample(
                        question=ex.question,
                        sql=ex.sql,
                        evidence=ex.evidence or "",
                        db_id=ex.db_id,
                        similarity=0.0,
                        embedding=embedding,
                    ))

                # Print progress every 500 examples
                processed = i + batch_size
                if processed % 500 == 0 or processed >= len(examples):
                    print(f"  Indexed {min(processed, len(examples))}/{len(examples)} examples", flush=True)

            print(f"  Done! Index has {len(self.few_shot_index)} examples", flush=True)

            # Save to cache
            try:
                self.index_cache_path.parent.mkdir(parents=True, exist_ok=True)
                with open(self.index_cache_path, "wb") as f:
                    pickle.dump(self.few_shot_index, f)
                print(f"  Saved index cache to {self.index_cache_path}", flush=True)
            except Exception as e:
                print(f"  Warning: Could not save cache: {e}", flush=True)

        except Exception as e:
            print(f"Warning: Embedding failed: {e}")
            # Fallback without embeddings
            for ex in examples:
                self.few_shot_index.append(FewShotExample(
                    question=ex.question,
                    sql=ex.sql,
                    evidence=ex.evidence or "",
                    db_id=ex.db_id,
                    similarity=0.0,
                    embedding=None,
                ))

    def _get_similar_examples(self, question: str, n: int = 5) -> List[FewShotExample]:
        """Retrieve similar examples using embeddings."""
        if not self.few_shot_index:
            return []

        if self.few_shot_index[0].embedding is not None:
            try:
                from openai import OpenAI
                client = OpenAI()

                response = client.embeddings.create(
                    model="text-embedding-3-small",
                    input=question,
                )
                query_emb = np.array(response.data[0].embedding)

                # Compute similarities
                results = []
                for ex in self.few_shot_index:
                    sim = np.dot(query_emb, ex.embedding) / (
                        np.linalg.norm(query_emb) * np.linalg.norm(ex.embedding)
                    )
                    results.append((sim, ex))

                results.sort(key=lambda x: -x[0])

                # Return top-n with similarity scores
                top_n = []
                for sim, ex in results[:n]:
                    top_n.append(FewShotExample(
                        question=ex.question,
                        sql=ex.sql,
                        evidence=ex.evidence,
                        db_id=ex.db_id,
                        similarity=sim,
                        embedding=ex.embedding,
                    ))
                return top_n

            except Exception:
                pass

        # Fallback: keyword matching
        question_words = set(question.lower().split())
        scored = []
        for ex in self.few_shot_index:
            ex_words = set(ex.question.lower().split())
            overlap = len(question_words & ex_words)
            scored.append((overlap, ex))
        scored.sort(key=lambda x: -x[0])
        return [ex for _, ex in scored[:n]]

    def _execute_sql(self, sql: str) -> Tuple[bool, str, Any, int]:
        """Execute SQL and return (success, error, result, count)."""
        try:
            conn = sqlite3.connect(str(self.db_path))
            cursor = conn.cursor()
            cursor.execute(sql)
            results = cursor.fetchall()
            conn.close()
            return True, "", results, len(results)
        except Exception as e:
            return False, str(e), None, 0

    def _extract_sql(self, response: str) -> str:
        """Extract SQL from response."""
        match = re.search(r"```sql\s*(.*?)\s*```", response, re.DOTALL | re.IGNORECASE)
        if match:
            return match.group(1).strip()

        match = re.search(r"```\s*(.*?)\s*```", response, re.DOTALL)
        if match:
            return match.group(1).strip()

        match = re.search(r"(SELECT\s+.*?)(?:;|$)", response, re.DOTALL | re.IGNORECASE)
        if match:
            return match.group(1).strip()

        return response.strip()

    def _extract_json(self, response: str) -> dict:
        """Extract JSON from response."""
        try:
            # Try direct parse
            return json.loads(response)
        except:
            pass

        # Try to find JSON block
        match = re.search(r"\{.*\}", response, re.DOTALL)
        if match:
            try:
                return json.loads(match.group())
            except:
                pass

        return {}

    # =========================================================================
    # AGENTS
    # =========================================================================

    def schema_understanding_agent(
        self, question: str, evidence: str
    ) -> Tuple[SchemaContext, int]:
        """Phase 1: Understand schema context."""
        prompt = SCHEMA_UNDERSTANDING_PROMPT.format(
            question=question,
            evidence=evidence or "(none)",
            schema=self.schema_str[:4000],
        )

        response = self.llm_client.generate(prompt, temperature=0.0, max_tokens=1024)
        data = self._extract_json(response.content)

        return SchemaContext(
            relevant_tables=data.get("relevant_tables", []),
            relevant_columns=data.get("relevant_columns", {}),
            join_paths=data.get("join_paths", []),
            reasoning=data.get("reasoning", ""),
        ), response.total_tokens

    def disambiguation_agent(
        self, question: str, evidence: str
    ) -> Tuple[DisambiguationResult, int]:
        """Phase 2: Resolve ambiguities using ontology knowledge."""
        # Skip if no disambiguation rules defined
        if not self.disambiguation_rules and not self.date_formats:
            return DisambiguationResult(
                table_selection={},
                date_formats={},
                complex_patterns=[],
                warnings=[],
                reasoning="No disambiguation rules defined"
            ), 0

        prompt = DISAMBIGUATION_PROMPT.format(
            question=question,
            evidence=evidence or "(none)",
            disambiguation_rules=self._format_disambiguation_rules(),
            date_formats=self._format_date_formats(),
            complex_patterns=self._format_complex_patterns(),
        )

        response = self.llm_client.generate(prompt, temperature=0.0, max_tokens=1024)
        data = self._extract_json(response.content)

        return DisambiguationResult(
            table_selection=data.get("table_selection", {}),
            date_formats=data.get("date_format_notes", {}),
            complex_patterns=data.get("complex_pattern_detected", []),
            warnings=data.get("warnings", []),
            reasoning=data.get("reasoning", ""),
        ), response.total_tokens

    def domain_knowledge_agent(
        self, question: str, evidence: str
    ) -> Tuple[DomainKnowledge, int]:
        """Phase 2: Extract domain knowledge."""
        prompt = DOMAIN_KNOWLEDGE_PROMPT.format(
            question=question,
            evidence=evidence or "(none)",
            known_mappings=self.known_mappings,
        )

        response = self.llm_client.generate(prompt, temperature=0.0, max_tokens=1024)
        data = self._extract_json(response.content)

        return DomainKnowledge(
            value_mappings=data.get("value_mappings", {}),
            business_rules=data.get("business_rules", []),
            hints=data.get("hints", ""),
        ), response.total_tokens

    def sql_generation_agent(
        self,
        question: str,
        evidence: str,
        schema_context: SchemaContext,
        domain_knowledge: DomainKnowledge,
        similar_examples: List[FewShotExample],
        temperature: float = 0.0,
    ) -> Tuple[str, int]:
        """Phase 5: Generate SQL."""
        # Format few-shot examples
        few_shots = []
        for ex in similar_examples:
            few_shots.append(
                f"Question: {ex.question}\n"
                f"Evidence: {ex.evidence or '(none)'}\n"
                f"Database: {ex.db_id}\n"
                f"SQL: {ex.sql}"
            )
        few_shots_str = "\n\n---\n\n".join(few_shots) if few_shots else "(no similar examples)"

        # Format domain knowledge with disambiguation hints (CRITICAL for correct SQL)
        disambiguation_str = ""
        if domain_knowledge.disambiguation:
            d = domain_knowledge.disambiguation
            parts = ["", "╔══════════════════════════════════════════════╗"]
            parts.append("║  DISAMBIGUATION - YOU MUST FOLLOW THIS!      ║")
            parts.append("╚══════════════════════════════════════════════╝")
            if d.table_selection:
                parts.append(f"📋 REQUIRED TABLE: {json.dumps(d.table_selection)}")
            if d.date_formats:
                date_hints = d.date_formats if isinstance(d.date_formats, list) else [str(d.date_formats)]
                parts.append(f"📅 DATE FORMAT: {'; '.join(date_hints)}")
                parts.append("   ⚠️ DO NOT use strftime() on integer YYYYMM dates!")
            if d.warnings:
                parts.append(f"⛔ FORBIDDEN: {'; '.join(d.warnings)}")
            if d.complex_patterns:
                # Include the SQL pattern from ontology for detected patterns
                patterns_str = ', '.join(d.complex_patterns)
                parts.append(f"🔄 DETECTED PATTERN: {patterns_str}")
                # Look up the actual SQL structure for each detected pattern
                for pattern_name in d.complex_patterns:
                    if pattern_name in self.complex_patterns:
                        p = self.complex_patterns[pattern_name]
                        if isinstance(p, dict):
                            if "sql_structure" in p:
                                parts.append(f"   📝 REQUIRED SQL: {p['sql_structure']}")
                            elif "pattern" in p:
                                parts.append(f"   📝 SQL PATTERN: {p['pattern'][:150]}")
                            if "output_format" in p:
                                parts.append(f"   📤 OUTPUT FORMAT: {p['output_format']}")
            if d.reasoning:
                parts.append(f"💡 APPROACH: {d.reasoning}")
            parts.append("═" * 48)
            disambiguation_str = "\n".join(parts)

        domain_str = f"""Value Mappings: {json.dumps(domain_knowledge.value_mappings)}
Business Rules: {'; '.join(domain_knowledge.business_rules)}
Hints: {domain_knowledge.hints}
{disambiguation_str}"""

        # Format schema context
        context_str = f"""Relevant Tables: {', '.join(schema_context.relevant_tables)}
Join Paths: {'; '.join(schema_context.join_paths)}
Reasoning: {schema_context.reasoning}"""

        prompt = SQL_GENERATION_PROMPT.format(
            schema=self.schema_str[:3500],
            domain_knowledge=domain_str,
            few_shots=few_shots_str,
            question=question,
            evidence=evidence or "(none)",
            schema_context=context_str,
        )

        response = self.llm_client.generate(prompt, temperature=temperature, max_tokens=1024)
        sql = self._extract_sql(response.content)

        return sql, response.total_tokens

    def refinement_agent(
        self, question: str, evidence: str, failed_sql: str, error: str
    ) -> Tuple[str, int]:
        """Phase 6: Refine failed SQL."""
        prompt = REFINEMENT_PROMPT.format(
            question=question,
            evidence=evidence or "(none)",
            failed_sql=failed_sql,
            error=error,
            schema=self.schema_str[:3000],
            common_mistakes=self._format_common_mistakes(),
        )

        response = self.llm_client.generate(prompt, temperature=0.0, max_tokens=1024)
        sql = self._extract_sql(response.content)

        return sql, response.total_tokens

    # =========================================================================
    # MAIN PIPELINE
    # =========================================================================

    def generate(self, example: BirdExample) -> AgenticResult:
        """Run full agentic pipeline."""
        total_tokens = 0
        candidates = []

        # Phase 1: Schema Understanding
        schema_context, tokens = self.schema_understanding_agent(
            example.question, example.evidence
        )
        total_tokens += tokens

        # Phase 2: Disambiguation (NEW)
        disambiguation, tokens = self.disambiguation_agent(
            example.question, example.evidence
        )
        total_tokens += tokens

        # Phase 3: Domain Knowledge
        domain_knowledge, tokens = self.domain_knowledge_agent(
            example.question, example.evidence
        )
        total_tokens += tokens
        # Attach disambiguation result to domain knowledge
        domain_knowledge.disambiguation = disambiguation

        # Phase 4: Few-Shot Retrieval
        similar = self._get_similar_examples(example.question, self.num_shots)

        # Phase 5: SQL Generation (multiple candidates)
        for temp in [0.0, 0.3]:
            sql, tokens = self.sql_generation_agent(
                example.question,
                example.evidence,
                schema_context,
                domain_knowledge,
                similar,
                temperature=temp,
            )
            total_tokens += tokens

            if not any(c.sql == sql for c in candidates):
                candidates.append(SQLCandidate(sql=sql, source=f"gen_t{temp}"))

        # Execute candidates
        for c in candidates:
            success, error, result, count = self._execute_sql(c.sql)
            c.success = success
            c.error = error
            c.result = result
            c.result_count = count

        # Phase 6: Refinement for failed candidates
        refinement_attempts = 0
        for c in candidates:
            if not c.success and refinement_attempts < self.max_refinement_attempts:
                refined_sql, tokens = self.refinement_agent(
                    example.question, example.evidence, c.sql, c.error
                )
                total_tokens += tokens
                refinement_attempts += 1

                # Check if refinement worked
                success, error, result, count = self._execute_sql(refined_sql)
                if success:
                    candidates.append(SQLCandidate(
                        sql=refined_sql,
                        source=f"{c.source}_refined",
                        success=True,
                        result=result,
                        result_count=count,
                    ))

        # Select best candidate
        best = self._select_best(candidates)

        # Calculate confidence
        successful = [c for c in candidates if c.success]
        if successful:
            same_result = sum(1 for c in successful if c.result == best.result)
            confidence = same_result / len(successful)
        else:
            confidence = 0.0

        return AgenticResult(
            question=example.question,
            predicted_sql=best.sql,
            ground_truth_sql=example.sql,
            db_id=example.db_id,
            tokens_used=total_tokens,
            candidates_generated=len(candidates),
            selected_source=best.source,
            confidence=confidence,
            schema_context=schema_context,
            domain_knowledge=domain_knowledge,
            refinement_attempts=refinement_attempts,
        )

    def _select_best(self, candidates: List[SQLCandidate]) -> SQLCandidate:
        """Select best candidate using execution-based voting."""
        successful = [c for c in candidates if c.success]

        if not successful:
            return candidates[0] if candidates else SQLCandidate(
                sql="SELECT 1", source="fallback"
            )

        if len(successful) == 1:
            return successful[0]

        # Cluster by result
        clusters: Dict[str, List[SQLCandidate]] = {}
        for c in successful:
            key = str(c.result)[:1000]
            if key not in clusters:
                clusters[key] = []
            clusters[key].append(c)

        # Find largest cluster
        largest = max(clusters.values(), key=len)

        # Prefer lower temperature from largest cluster
        for c in largest:
            if "t0.0" in c.source:
                return c

        return largest[0]


# ============================================================================
# FACTORY FUNCTION
# ============================================================================

def create_agentic_pipeline(
    db_path: Path,
    db_id: str,
    llm_client: BaseLLMClient,
    train_examples: List[BirdExample] = None,
    ontology_path: Optional[Path] = None,
    num_shots: int = 5,
) -> AgenticPipeline:
    """Create agentic pipeline with proper configuration."""
    return AgenticPipeline(
        llm_client=llm_client,
        db_path=db_path,
        db_id=db_id,
        train_examples=train_examples,
        ontology_path=ontology_path,
        num_shots=num_shots,
        max_refinement_attempts=2,
    )
