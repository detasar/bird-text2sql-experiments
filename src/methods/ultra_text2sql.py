"""Ultra Text-to-SQL: 6-Phase Deep Agent System.

Target: >90% Execution Accuracy without data leakage.

Phases:
0. Deep Database Understanding (Mega-Ontology) - offline
1. Question Understanding
2. Multi-Path SQL Generation
3. Execution & Deep Verification
4. Iterative Refinement Loop
5. Intelligent Selection
6. Final Output
"""

from __future__ import annotations

import re
import sqlite3
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any
from collections import Counter
import json

from src.data_loader import BirdExample
from src.schema_extractor import DatabaseSchema, SchemaExtractor
from src.ontology.mega_ontology import MegaOntology, MegaOntologyBuilder
from src.utils.llm_client import BaseLLMClient


# ============================================================================
# PROMPTS
# ============================================================================

QUESTION_ANALYZER_PROMPT = """Analyze this question for SQL generation on a Czech banking database.

Question: {question}
Evidence: {evidence}

Database Tables: {tables}

Analyze and output JSON:
{{
  "intent": "count|list|average|max|min|compare|calculate",
  "entities": ["entity1", "entity2"],
  "tables_needed": ["table1", "table2"],
  "aggregations": ["COUNT", "AVG", etc.],
  "filters": ["condition1", "condition2"],
  "complexity": "simple|moderate|complex",
  "key_mappings_needed": ["phrase that needs mapping"]
}}

Be precise. Output only JSON."""


EVIDENCE_GENERATOR_PROMPT = """Generate SQL hints for this question on a Czech banking database.

Question: {question}
Given Evidence: {evidence}

Available Value Mappings:
{value_mappings}

Column Meanings:
{column_meanings}

Join Patterns:
{join_patterns}

Generate specific hints:
1. What exact DB values should be used (e.g., 'gold card' -> card.type = 'gold')
2. What joins are needed
3. What aggregations to use
4. Any special conditions

Output as bullet points, be specific with exact values."""


COT_GENERATOR_PROMPT = """Generate SQL for this question using step-by-step reasoning.

## Database Schema
{schema}

## Value Mappings (CRITICAL - use exact values!)
{value_mappings}

## Join Patterns
{join_patterns}

## Question
{question}

## Evidence
{evidence}

## Generated Hints
{hints}

Think step by step:
1. What tables do I need?
2. What joins connect them?
3. What columns to select?
4. What filters/conditions (use EXACT values from mappings)?
5. What aggregations?
6. Final SQL query

After reasoning, output the final SQL wrapped in ```sql blocks."""


DIRECT_GENERATOR_PROMPT = """Generate SQL for this Czech banking database question.

## Schema
{schema}

## Critical Value Mappings
{value_mappings}

## Question
{question}

## Evidence
{evidence}

Rules:
1. Use EXACT values from mappings (case-sensitive!)
2. SQLite syntax (LIMIT not TOP)
3. Czech values: POPLATEK MESICNE=monthly, status A=paid, M=male
4. Card→Client needs disp table

Output only SQL in ```sql blocks."""


SEMANTIC_VERIFIER_PROMPT = """Verify if this SQL correctly answers the question.

Question: {question}
Evidence: {evidence}

SQL: {sql}

Execution Result: {result}

Analyze:
1. Does the SQL semantically answer the question?
2. Are the correct tables joined?
3. Are value mappings correct?
4. Is the result reasonable?

Output JSON:
{{
  "semantic_match": 0.0-1.0,
  "issues": ["issue1", "issue2"],
  "sql_explains": "what the SQL actually does",
  "verdict": "correct|incorrect|uncertain"
}}"""


REFINEMENT_PROMPT = """Fix this SQL query.

Question: {question}
Evidence: {evidence}

Current SQL:
```sql
{sql}
```

Issue: {issue}

Available Values in DB:
{available_values}

Correct Join Patterns:
{join_patterns}

Fix the SQL. Output only corrected SQL in ```sql blocks."""


ARBITER_PROMPT = """Choose the best SQL for this question.

Question: {question}
Evidence: {evidence}

Candidates:
{candidates}

Execution Results:
{results}

Consider:
1. Semantic correctness (answers the question)
2. Value mapping correctness
3. Join correctness
4. Result reasonableness

Output only the number of the best candidate (1, 2, 3, etc.)."""


# ============================================================================
# DATA CLASSES
# ============================================================================

@dataclass
class QuestionAnalysis:
    """Result of question analysis."""
    intent: str
    entities: List[str]
    tables_needed: List[str]
    aggregations: List[str]
    filters: List[str]
    complexity: str
    key_mappings: List[str]


@dataclass
class SQLCandidate:
    """A SQL candidate with metadata."""
    sql: str
    source: str  # template, cot, direct_t0, etc.
    executed: bool = False
    success: bool = False
    error: str = ""
    result_count: int = 0
    result_sample: Any = None
    semantic_score: float = 0.0
    issues: List[str] = field(default_factory=list)


@dataclass
class UltraResult:
    """Result from Ultra Text-to-SQL."""
    question: str
    predicted_sql: str
    ground_truth_sql: str
    db_id: str
    tokens_used: int
    candidates_generated: int
    refinement_rounds: int
    confidence: float
    verification_details: Dict[str, Any]


# ============================================================================
# MAIN CLASS
# ============================================================================

class UltraTextToSQL:
    """Ultra Text-to-SQL system with 6-phase architecture."""

    def __init__(
        self,
        llm_client: BaseLLMClient,
        ontology: MegaOntology,
        db_path: Path,
        num_candidates: int = 8,
        max_refinements: int = 3,
    ):
        self.llm_client = llm_client
        self.ontology = ontology
        self.db_path = db_path
        self.num_candidates = num_candidates
        self.max_refinements = max_refinements
        self.extractor = SchemaExtractor(sample_rows=2)

    # ========================================================================
    # PHASE 1: Question Understanding
    # ========================================================================

    def analyze_question(self, question: str, evidence: str) -> Tuple[QuestionAnalysis, int]:
        """Analyze question to understand intent and requirements."""
        prompt = QUESTION_ANALYZER_PROMPT.format(
            question=question,
            evidence=evidence or "(none)",
            tables=", ".join(self.ontology.schema.table_names),
        )

        response = self.llm_client.generate(
            prompt=prompt,
            temperature=0.0,
            max_tokens=512,
        )

        # Parse JSON
        try:
            content = response.content.strip()
            if "```json" in content:
                content = re.search(r"```json\s*(.*?)\s*```", content, re.DOTALL).group(1)
            elif "```" in content:
                content = re.search(r"```\s*(.*?)\s*```", content, re.DOTALL).group(1)

            data = json.loads(content)
            analysis = QuestionAnalysis(
                intent=data.get("intent", "unknown"),
                entities=data.get("entities", []),
                tables_needed=data.get("tables_needed", []),
                aggregations=data.get("aggregations", []),
                filters=data.get("filters", []),
                complexity=data.get("complexity", "moderate"),
                key_mappings=data.get("key_mappings_needed", []),
            )
        except Exception:
            # Fallback analysis
            analysis = QuestionAnalysis(
                intent="unknown",
                entities=[],
                tables_needed=list(self.ontology.schema.table_names),
                aggregations=[],
                filters=[],
                complexity="moderate",
                key_mappings=[],
            )

        return analysis, response.total_tokens

    def generate_evidence(self, question: str, evidence: str, analysis: QuestionAnalysis) -> Tuple[str, int]:
        """Generate additional evidence/hints for SQL generation."""
        # Get relevant value mappings
        value_mappings = self._get_relevant_mappings(question, evidence)
        column_meanings = "\n".join(
            f"- {k}: {v}" for k, v in self.ontology.column_meanings.items()
        )
        join_patterns = "\n".join(
            f"- {jp.description}: {' AND '.join(jp.joins)}"
            for jp in self.ontology.join_paths[:10]
        )

        prompt = EVIDENCE_GENERATOR_PROMPT.format(
            question=question,
            evidence=evidence or "(none)",
            value_mappings=value_mappings,
            column_meanings=column_meanings,
            join_patterns=join_patterns,
        )

        response = self.llm_client.generate(
            prompt=prompt,
            temperature=0.0,
            max_tokens=512,
        )

        return response.content, response.total_tokens

    # ========================================================================
    # PHASE 2: Multi-Path SQL Generation
    # ========================================================================

    def generate_candidates(
        self,
        question: str,
        evidence: str,
        analysis: QuestionAnalysis,
        hints: str,
    ) -> Tuple[List[SQLCandidate], int]:
        """Generate multiple SQL candidates using different strategies."""
        candidates = []
        total_tokens = 0

        # Get schema and mappings
        schema_str = self._get_schema_string(analysis.tables_needed)
        value_mappings = self._get_relevant_mappings(question, evidence)
        join_patterns = self._get_join_patterns()

        # Strategy 1: Chain-of-Thought (most reliable)
        sql, tokens = self._generate_cot(
            question, evidence, schema_str, value_mappings, join_patterns, hints
        )
        candidates.append(SQLCandidate(sql=sql, source="cot"))
        total_tokens += tokens

        # Strategy 2: Direct generation at multiple temperatures
        for temp in [0.0, 0.3, 0.5, 0.7]:
            sql, tokens = self._generate_direct(
                question, evidence, schema_str, value_mappings, temp
            )
            # Avoid exact duplicates
            if not any(c.sql == sql for c in candidates):
                candidates.append(SQLCandidate(sql=sql, source=f"direct_t{temp}"))
            total_tokens += tokens

        # Strategy 3: Template matching (if available)
        template = self.ontology.match_template(question)
        if template:
            # Use template as inspiration
            sql, tokens = self._generate_from_template(
                question, evidence, template, schema_str, value_mappings
            )
            if sql and not any(c.sql == sql for c in candidates):
                candidates.append(SQLCandidate(sql=sql, source="template"))
            total_tokens += tokens

        return candidates, total_tokens

    def _generate_cot(
        self,
        question: str,
        evidence: str,
        schema: str,
        value_mappings: str,
        join_patterns: str,
        hints: str,
    ) -> Tuple[str, int]:
        """Generate SQL with Chain-of-Thought reasoning."""
        prompt = COT_GENERATOR_PROMPT.format(
            schema=schema,
            value_mappings=value_mappings,
            join_patterns=join_patterns,
            question=question,
            evidence=evidence or "(none)",
            hints=hints,
        )

        response = self.llm_client.generate(
            prompt=prompt,
            temperature=0.0,
            max_tokens=1024,
        )

        return self._extract_sql(response.content), response.total_tokens

    def _generate_direct(
        self,
        question: str,
        evidence: str,
        schema: str,
        value_mappings: str,
        temperature: float,
    ) -> Tuple[str, int]:
        """Generate SQL directly."""
        prompt = DIRECT_GENERATOR_PROMPT.format(
            schema=schema,
            value_mappings=value_mappings,
            question=question,
            evidence=evidence or "(none)",
        )

        response = self.llm_client.generate(
            prompt=prompt,
            temperature=temperature,
            max_tokens=1024,
        )

        return self._extract_sql(response.content), response.total_tokens

    def _generate_from_template(
        self,
        question: str,
        evidence: str,
        template: Any,
        schema: str,
        value_mappings: str,
    ) -> Tuple[str, int]:
        """Generate SQL using template as reference."""
        prompt = f"""Use this example as a reference to generate SQL for the new question.

Example Question: {template.example_question}
Example SQL: {template.example_sql}

New Question: {question}
Evidence: {evidence or "(none)"}

Schema:
{schema}

Value Mappings:
{value_mappings}

Generate SQL for the new question, following the pattern of the example.
Output only SQL in ```sql blocks."""

        response = self.llm_client.generate(
            prompt=prompt,
            temperature=0.0,
            max_tokens=1024,
        )

        return self._extract_sql(response.content), response.total_tokens

    # ========================================================================
    # PHASE 3: Execution & Deep Verification
    # ========================================================================

    def execute_and_verify(
        self,
        candidates: List[SQLCandidate],
        question: str,
        evidence: str,
    ) -> Tuple[List[SQLCandidate], int]:
        """Execute candidates and verify results."""
        total_tokens = 0

        for candidate in candidates:
            # Execute
            success, error, count, sample = self._execute_sql(candidate.sql)
            candidate.executed = True
            candidate.success = success
            candidate.error = error
            candidate.result_count = count
            candidate.result_sample = sample

            # Semantic verification (only for successful executions)
            if success:
                score, issues, tokens = self._verify_semantics(
                    candidate.sql, question, evidence, count, sample
                )
                candidate.semantic_score = score
                candidate.issues = issues
                total_tokens += tokens

        return candidates, total_tokens

    def _execute_sql(self, sql: str) -> Tuple[bool, str, int, Any]:
        """Execute SQL and return (success, error, count, sample)."""
        try:
            conn = sqlite3.connect(str(self.db_path))
            cursor = conn.cursor()
            cursor.execute(sql)
            results = cursor.fetchall()
            conn.close()

            sample = results[:5] if results else None
            return True, "", len(results), sample
        except Exception as e:
            return False, str(e), 0, None

    def _verify_semantics(
        self,
        sql: str,
        question: str,
        evidence: str,
        result_count: int,
        result_sample: Any,
    ) -> Tuple[float, List[str], int]:
        """Verify semantic correctness of SQL."""
        result_str = f"Count: {result_count}"
        if result_sample:
            result_str += f", Sample: {result_sample[:3]}"

        prompt = SEMANTIC_VERIFIER_PROMPT.format(
            question=question,
            evidence=evidence or "(none)",
            sql=sql,
            result=result_str,
        )

        response = self.llm_client.generate(
            prompt=prompt,
            temperature=0.0,
            max_tokens=512,
        )

        # Parse response
        try:
            content = response.content.strip()
            if "```json" in content:
                content = re.search(r"```json\s*(.*?)\s*```", content, re.DOTALL).group(1)
            elif "```" in content:
                content = re.search(r"```\s*(.*?)\s*```", content, re.DOTALL).group(1)

            data = json.loads(content)
            score = float(data.get("semantic_match", 0.5))
            issues = data.get("issues", [])
        except Exception:
            score = 0.5
            issues = []

        return score, issues, response.total_tokens

    # ========================================================================
    # PHASE 4: Iterative Refinement
    # ========================================================================

    def refine_candidates(
        self,
        candidates: List[SQLCandidate],
        question: str,
        evidence: str,
    ) -> Tuple[List[SQLCandidate], int]:
        """Refine candidates that have issues."""
        total_tokens = 0

        for candidate in candidates:
            if not candidate.success:
                # Syntax error - try to fix
                refined_sql, tokens = self._fix_sql(
                    candidate.sql, candidate.error, question, evidence
                )
                total_tokens += tokens

                # Re-execute
                success, error, count, sample = self._execute_sql(refined_sql)
                if success:
                    candidate.sql = refined_sql
                    candidate.success = True
                    candidate.error = ""
                    candidate.result_count = count
                    candidate.result_sample = sample

            elif candidate.semantic_score < 0.6 and candidate.issues:
                # Semantic issues - try to fix
                issue_str = "; ".join(candidate.issues)
                refined_sql, tokens = self._fix_sql(
                    candidate.sql, issue_str, question, evidence
                )
                total_tokens += tokens

                # Re-execute and verify
                success, error, count, sample = self._execute_sql(refined_sql)
                if success:
                    candidate.sql = refined_sql
                    candidate.success = True
                    candidate.result_count = count
                    candidate.result_sample = sample
                    candidate.semantic_score = 0.7  # Assume improvement

        return candidates, total_tokens

    def _fix_sql(
        self,
        sql: str,
        issue: str,
        question: str,
        evidence: str,
    ) -> Tuple[str, int]:
        """Fix SQL based on issue."""
        # Get available values for relevant columns
        available_values = {}
        for col in ["card.type", "loan.status", "account.frequency", "district.A3", "client.gender"]:
            if col in self.ontology.value_dictionary:
                values = list(self.ontology.value_dictionary[col])[:10]
                available_values[col] = values

        join_patterns = self._get_join_patterns()

        prompt = REFINEMENT_PROMPT.format(
            question=question,
            evidence=evidence or "(none)",
            sql=sql,
            issue=issue,
            available_values=json.dumps(available_values, indent=2),
            join_patterns=join_patterns,
        )

        response = self.llm_client.generate(
            prompt=prompt,
            temperature=0.0,
            max_tokens=1024,
        )

        return self._extract_sql(response.content), response.total_tokens

    # ========================================================================
    # PHASE 5: Intelligent Selection
    # ========================================================================

    def select_best(
        self,
        candidates: List[SQLCandidate],
        question: str,
        evidence: str,
    ) -> Tuple[SQLCandidate, int]:
        """Select best candidate using clustering and scoring."""
        total_tokens = 0

        # Filter to successful candidates
        successful = [c for c in candidates if c.success]
        if not successful:
            # Return first candidate if none successful
            return candidates[0] if candidates else SQLCandidate(sql="SELECT 1", source="fallback"), 0

        if len(successful) == 1:
            return successful[0], 0

        # Cluster by result
        clusters = {}
        for c in successful:
            key = (c.result_count, str(c.result_sample)[:100] if c.result_sample else "")
            if key not in clusters:
                clusters[key] = []
            clusters[key].append(c)

        # Score clusters
        scored_clusters = []
        for key, members in clusters.items():
            # Voting score (more members = higher confidence)
            vote_score = len(members) / len(successful)

            # Average semantic score
            avg_semantic = sum(m.semantic_score for m in members) / len(members)

            # Prefer CoT and low-temperature candidates
            source_bonus = 0
            for m in members:
                if m.source == "cot":
                    source_bonus += 0.2
                elif m.source == "direct_t0":
                    source_bonus += 0.1
            source_bonus /= len(members)

            total_score = vote_score * 0.4 + avg_semantic * 0.4 + source_bonus * 0.2

            scored_clusters.append((total_score, members))

        # Sort by score
        scored_clusters.sort(key=lambda x: x[0], reverse=True)

        # If clear winner
        if len(scored_clusters) == 1 or scored_clusters[0][0] > 0.7:
            # Return best from top cluster (prefer CoT)
            top_members = scored_clusters[0][1]
            for m in top_members:
                if m.source == "cot":
                    return m, 0
            return top_members[0], 0

        # LLM arbitration for close cases
        top_candidates = [cluster[1][0] for cluster in scored_clusters[:3]]

        candidates_str = "\n\n".join(
            f"Candidate {i+1} ({c.source}):\n```sql\n{c.sql}\n```"
            for i, c in enumerate(top_candidates)
        )
        results_str = "\n".join(
            f"Candidate {i+1}: {c.result_count} rows, sample: {str(c.result_sample)[:100]}"
            for i, c in enumerate(top_candidates)
        )

        prompt = ARBITER_PROMPT.format(
            question=question,
            evidence=evidence or "(none)",
            candidates=candidates_str,
            results=results_str,
        )

        response = self.llm_client.generate(
            prompt=prompt,
            temperature=0.0,
            max_tokens=50,
        )
        total_tokens += response.total_tokens

        # Parse selection
        try:
            selection = int(re.search(r"\d+", response.content).group()) - 1
            if 0 <= selection < len(top_candidates):
                return top_candidates[selection], total_tokens
        except Exception:
            pass

        return top_candidates[0], total_tokens

    # ========================================================================
    # MAIN GENERATION METHOD
    # ========================================================================

    def generate(self, example: BirdExample) -> UltraResult:
        """Generate SQL using full 6-phase pipeline."""
        total_tokens = 0
        refinement_rounds = 0

        # Phase 1: Question Understanding
        analysis, tokens = self.analyze_question(example.question, example.evidence)
        total_tokens += tokens

        hints, tokens = self.generate_evidence(example.question, example.evidence, analysis)
        total_tokens += tokens

        # Phase 2: Multi-Path Generation
        candidates, tokens = self.generate_candidates(
            example.question, example.evidence, analysis, hints
        )
        total_tokens += tokens

        # Phase 3: Execution & Verification
        candidates, tokens = self.execute_and_verify(
            candidates, example.question, example.evidence
        )
        total_tokens += tokens

        # Phase 4: Iterative Refinement (up to max_refinements times)
        for _ in range(self.max_refinements):
            needs_refinement = any(
                not c.success or (c.success and c.semantic_score < 0.6)
                for c in candidates
            )
            if not needs_refinement:
                break

            refinement_rounds += 1
            candidates, tokens = self.refine_candidates(
                candidates, example.question, example.evidence
            )
            total_tokens += tokens

        # Phase 5: Intelligent Selection
        best, tokens = self.select_best(candidates, example.question, example.evidence)
        total_tokens += tokens

        # Calculate confidence
        successful = [c for c in candidates if c.success]
        if successful:
            same_result = sum(1 for c in successful if c.result_count == best.result_count)
            confidence = same_result / len(successful)
        else:
            confidence = 0.0

        return UltraResult(
            question=example.question,
            predicted_sql=best.sql,
            ground_truth_sql=example.sql,
            db_id=example.db_id,
            tokens_used=total_tokens,
            candidates_generated=len(candidates),
            refinement_rounds=refinement_rounds,
            confidence=confidence,
            verification_details={
                "semantic_score": best.semantic_score,
                "result_count": best.result_count,
                "source": best.source,
            }
        )

    # ========================================================================
    # HELPER METHODS
    # ========================================================================

    def _extract_sql(self, response: str) -> str:
        """Extract SQL from response."""
        match = re.search(r"```sql\s*(.*?)\s*```", response, re.DOTALL | re.IGNORECASE)
        if match:
            return match.group(1).strip()

        match = re.search(r"```\s*(.*?)\s*```", response, re.DOTALL)
        if match:
            return match.group(1).strip()

        # Try to find SELECT statement
        match = re.search(r"(SELECT\s+.*?)(?:;|$)", response, re.DOTALL | re.IGNORECASE)
        if match:
            return match.group(1).strip()

        return response.strip()

    def _get_schema_string(self, tables: List[str] = None) -> str:
        """Get schema DDL string for relevant tables."""
        if not tables:
            tables = self.ontology.schema.table_names

        ddl_parts = []
        for table_name in tables:
            if table_name in self.ontology.schema.tables:
                ddl_parts.append(self.ontology.schema.tables[table_name].ddl)

        # If no valid tables, include all
        if not ddl_parts:
            for table_info in self.ontology.schema.tables.values():
                ddl_parts.append(table_info.ddl)

        return "\n\n".join(ddl_parts)

    def _get_relevant_mappings(self, question: str, evidence: str) -> str:
        """Get value mappings relevant to question."""
        text = f"{question} {evidence or ''}".lower()
        relevant = []

        # Group mappings by column
        mappings_by_col = {}
        for m in self.ontology.semantic_mappings:
            if m.column not in mappings_by_col:
                mappings_by_col[m.column] = []
            mappings_by_col[m.column].append(m)

        # Find relevant mappings
        for col, mappings in mappings_by_col.items():
            matched = []
            for m in mappings:
                if m.phrase.lower() in text:
                    matched.append(m)

            if matched:
                meaning = self.ontology.column_meanings.get(col, "")
                relevant.append(f"**{col}** ({meaning}):")
                for m in matched:
                    relevant.append(f"  '{m.phrase}' -> '{m.value}'")

        # Always include key columns
        if not relevant:
            key_cols = ["account.frequency", "loan.status", "card.type", "client.gender", "district.A3"]
            for col in key_cols:
                if col in mappings_by_col:
                    meaning = self.ontology.column_meanings.get(col, "")
                    relevant.append(f"**{col}** ({meaning}):")
                    for m in mappings_by_col[col][:5]:
                        relevant.append(f"  '{m.phrase}' -> '{m.value}'")

        return "\n".join(relevant)

    def _get_join_patterns(self) -> str:
        """Get join patterns string."""
        lines = []
        for jp in self.ontology.join_paths[:10]:
            lines.append(f"- {jp.description}: {' AND '.join(jp.joins)}")
        return "\n".join(lines)


# ============================================================================
# CONVENIENCE FUNCTION
# ============================================================================

def create_ultra_system(
    db_path: Path,
    db_id: str,
    llm_client: BaseLLMClient,
    train_examples: List[Any] = None,
    base_ontology_path: Path = None,
) -> UltraTextToSQL:
    """Create complete Ultra Text-to-SQL system.

    Args:
        db_path: Path to SQLite database
        db_id: Database identifier
        llm_client: LLM client for generation
        train_examples: Training examples (ONLY train data!)
        base_ontology_path: Path to hand-crafted base ontology

    Returns:
        Configured UltraTextToSQL instance
    """
    # Build Mega-Ontology
    builder = MegaOntologyBuilder(db_path, db_id)
    ontology = builder.build(
        train_examples=train_examples,
        base_ontology_path=base_ontology_path,
    )

    # Create system
    return UltraTextToSQL(
        llm_client=llm_client,
        ontology=ontology,
        db_path=db_path,
        num_candidates=8,
        max_refinements=3,
    )


if __name__ == "__main__":
    from rich.console import Console
    from rich.panel import Panel
    from rich.syntax import Syntax

    from src.data_loader import BirdDataLoader
    from src.utils.llm_client import get_llm_client

    console = Console()

    # Setup
    loader = BirdDataLoader()
    db_path = loader.get_database_path("financial")
    base_ontology = Path("data/ontologies/financial_ontology.json")

    # Split data
    all_examples = list(loader.iterate_examples(db_id="financial"))
    train_examples = all_examples[:len(all_examples)//2]
    test_examples = all_examples[len(all_examples)//2:]

    console.print("\n[bold]Ultra Text-to-SQL System[/bold]")
    console.print(f"Train examples: {len(train_examples)}")
    console.print(f"Test examples: {len(test_examples)}\n")

    # Create system
    llm_client = get_llm_client("openai", model="gpt-4o-mini")
    system = create_ultra_system(
        db_path=db_path,
        db_id="financial",
        llm_client=llm_client,
        train_examples=train_examples,
        base_ontology_path=base_ontology,
    )

    # Test on first few examples
    for i, example in enumerate(test_examples[:3]):
        console.print(Panel(
            f"[cyan]Q:[/cyan] {example.question}\n"
            f"[cyan]Evidence:[/cyan] {example.evidence or '(none)'}\n"
            f"[cyan]Difficulty:[/cyan] {example.difficulty}",
            title=f"Test Example {i+1}"
        ))

        result = system.generate(example)

        console.print(f"[yellow]Confidence:[/yellow] {result.confidence:.2f}")
        console.print(f"[yellow]Candidates:[/yellow] {result.candidates_generated}")
        console.print(f"[yellow]Refinements:[/yellow] {result.refinement_rounds}")
        console.print(Panel(Syntax(result.predicted_sql, "sql", theme="monokai"), title="Predicted"))
        console.print(Panel(Syntax(result.ground_truth_sql, "sql", theme="monokai"), title="Ground Truth"))
        console.print(f"[dim]Tokens: {result.tokens_used}[/dim]\n")
