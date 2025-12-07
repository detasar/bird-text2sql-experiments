"""Advanced Ontology-grounded method with self-consistency and execution refinement.

Key improvements:
1. Self-consistency: Generate multiple candidates, select best
2. Execution-guided refinement: Fix errors iteratively
3. Dynamic evidence generation: LLM-generated hints
4. Fuzzy value matching: Better Czech term handling
"""

from __future__ import annotations

import json
import re
import sqlite3
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from collections import Counter

from src.data_loader import BirdExample
from src.schema_extractor import DatabaseSchema, SchemaExtractor
from src.utils.llm_client import BaseLLMClient


SYSTEM_PROMPT = """You are an expert SQL query generator for a Czech banking database. You have access to:
1. Database schema with exact column types
2. Semantic ontology with value mappings and business rules
3. Join patterns showing how tables connect

CRITICAL RULES:
1. Use EXACT values from value_mappings (case-sensitive!)
2. Czech banking terms: POPLATEK MESICNE=monthly, POPLATEK PO OBRATU=after transaction
3. Loan status: A=paid OK, B=unpaid, C=running OK, D=in debt
4. Use proper JOINs from join patterns
5. Output ONLY the SQL query wrapped in ```sql blocks
6. Use SQLite syntax (no TOP, use LIMIT)"""


USER_PROMPT_TEMPLATE = """## Database Schema
{schema}

## Value Mappings (CRITICAL - use exact DB values!)
{value_mappings}

## Column Meanings
{column_meanings}

## Join Patterns
{join_patterns}

## Business Rules
{business_rules}

## Question
{question}

## Evidence/Hint
{evidence}

## Dynamic Analysis
{dynamic_evidence}

Generate a SQL query. Use the value mappings to convert natural language to exact database values.
Output only the SQL query wrapped in ```sql code blocks."""


REFINEMENT_PROMPT = """The previous SQL query had an issue:

## Original Question
{question}

## Previous SQL
```sql
{previous_sql}
```

## Error/Issue
{error}

## Schema Context
{schema}

## Value Mappings
{value_mappings}

Fix the SQL query. Common issues:
1. Wrong column names (check schema carefully)
2. Wrong value mappings (use EXACT Czech values)
3. Missing JOINs (check join patterns)
4. SQLite syntax (use LIMIT not TOP)

Output only the corrected SQL wrapped in ```sql blocks."""


EVIDENCE_GENERATION_PROMPT = """Analyze this question for a Czech banking database and provide hints for SQL generation.

Question: {question}
Given Evidence: {evidence}

Identify:
1. What entities are mentioned (accounts, clients, loans, cards, transactions)?
2. What aggregations are needed (COUNT, SUM, AVG, MAX, MIN)?
3. What filters/conditions are implied?
4. What time periods or comparisons are mentioned?
5. What Czech banking terms might need mapping?

Provide a brief analysis (2-3 sentences) to help generate accurate SQL."""


CANDIDATE_SELECTION_PROMPT = """You have multiple SQL candidate queries for this question. Select the best one.

Question: {question}
Evidence: {evidence}

Candidates:
{candidates}

Execution Results:
{execution_results}

Select the best candidate based on:
1. Correct syntax (no errors)
2. Non-empty results (if query should return data)
3. Semantic correctness (answers the question)
4. Proper use of value mappings

Output only the number of the best candidate (1, 2, 3, etc.)."""


@dataclass
class SQLCandidate:
    """A SQL candidate with execution info."""
    sql: str
    executed: bool = False
    success: bool = False
    error: str = ""
    result_count: int = 0
    result_sample: str = ""


@dataclass
class AdvancedOntologyResult:
    """Result from advanced ontology method."""
    question: str
    predicted_sql: str
    ground_truth_sql: str
    db_id: str
    raw_response: str
    tokens_used: int
    candidates_generated: int
    refinement_rounds: int
    dynamic_evidence: str
    relevant_tables: List[str]


class AdvancedOntologyMethod:
    """Advanced ontology-grounded SQL generation with self-consistency and refinement."""

    def __init__(
        self,
        llm_client: BaseLLMClient,
        ontology_dir: Optional[Path] = None,
        num_candidates: int = 5,
        max_refinement_rounds: int = 3,
        use_dynamic_evidence: bool = True,
    ):
        """Initialize method.

        Args:
            llm_client: LLM client for generation.
            ontology_dir: Directory with ontology files.
            num_candidates: Number of SQL candidates to generate.
            max_refinement_rounds: Max iterations for error correction.
            use_dynamic_evidence: Whether to generate dynamic hints.
        """
        self.llm_client = llm_client
        self.ontology_dir = ontology_dir or Path("data/ontologies")
        self.num_candidates = num_candidates
        self.max_refinement_rounds = max_refinement_rounds
        self.use_dynamic_evidence = use_dynamic_evidence
        self.extractor = SchemaExtractor(sample_rows=3)

        self._schema_cache: Dict[str, DatabaseSchema] = {}
        self._ontology_cache: Dict[str, dict] = {}
        self._value_index: Dict[str, Dict[str, str]] = {}  # For fuzzy matching

    def get_schema(self, db_path: Path, db_id: str) -> DatabaseSchema:
        """Get schema with caching."""
        if db_id not in self._schema_cache:
            self._schema_cache[db_id] = self.extractor.extract(db_path, db_id)
        return self._schema_cache[db_id]

    def load_ontology(self, db_id: str) -> dict:
        """Load ontology from file."""
        if db_id not in self._ontology_cache:
            ontology_path = self.ontology_dir / f"{db_id}_ontology.json"
            if ontology_path.exists():
                with open(ontology_path) as f:
                    self._ontology_cache[db_id] = json.load(f)
                self._build_value_index(db_id)
            else:
                self._ontology_cache[db_id] = {}
        return self._ontology_cache[db_id]

    def _build_value_index(self, db_id: str) -> None:
        """Build index for fuzzy value matching."""
        ontology = self._ontology_cache.get(db_id, {})
        value_mappings = ontology.get("value_mappings", {})

        self._value_index[db_id] = {}
        for column, info in value_mappings.items():
            mappings = info.get("mappings", {})
            for phrase, value in mappings.items():
                # Index by lowercase normalized phrase
                normalized = phrase.lower().strip()
                self._value_index[db_id][normalized] = {
                    "column": column,
                    "value": value,
                    "original_phrase": phrase
                }

    def fuzzy_match_values(self, text: str, db_id: str) -> List[Dict]:
        """Find value mappings that match text (fuzzy)."""
        if db_id not in self._value_index:
            return []

        text_lower = text.lower()
        matches = []

        for phrase, info in self._value_index[db_id].items():
            # Exact substring match
            if phrase in text_lower:
                matches.append(info)
            # Partial word matching
            elif any(word in text_lower for word in phrase.split() if len(word) > 3):
                matches.append(info)

        return matches

    def generate_dynamic_evidence(
        self, question: str, evidence: str
    ) -> Tuple[str, int]:
        """Generate additional hints using LLM.

        Returns:
            Tuple of (dynamic evidence string, tokens used)
        """
        prompt = EVIDENCE_GENERATION_PROMPT.format(
            question=question,
            evidence=evidence or "(none provided)"
        )

        response = self.llm_client.generate(
            prompt=prompt,
            temperature=0.0,
            max_tokens=256,
        )

        return response.content.strip(), response.total_tokens

    def find_relevant_mappings(
        self, question: str, evidence: str, ontology: dict
    ) -> str:
        """Find value mappings relevant to the question."""
        text = f"{question} {evidence}".lower()
        value_mappings = ontology.get("value_mappings", {})

        relevant = []
        for column, info in value_mappings.items():
            mappings = info.get("mappings", {})
            column_meaning = info.get("column_meaning", "")

            matched_mappings = {}
            for phrase, value in mappings.items():
                if phrase.lower() in text:
                    matched_mappings[phrase] = value

            if matched_mappings:
                relevant.append(f"**{column}** ({column_meaning}):")
                for phrase, value in matched_mappings.items():
                    relevant.append(f"  '{phrase}' -> '{value}'")

        # Always include key columns if nothing matched
        if not relevant:
            key_cols = ["account.frequency", "card.type", "loan.status", "district.A3", "client.gender", "trans.type", "disp.type"]
            for column in key_cols:
                if column in value_mappings:
                    info = value_mappings[column]
                    relevant.append(f"**{column}** ({info.get('column_meaning', '')}):")
                    for phrase, value in list(info.get("mappings", {}).items())[:3]:
                        relevant.append(f"  '{phrase}' -> '{value}'")

        return "\n".join(relevant) if relevant else "(no specific mappings found)"

    def get_column_meanings(self, ontology: dict) -> str:
        """Format column meanings."""
        meanings = ontology.get("column_meanings", {})
        if not meanings:
            return "(no column meanings)"
        return "\n".join(f"- {col}: {meaning}" for col, meaning in meanings.items())

    def get_join_patterns(self, ontology: dict) -> str:
        """Format join patterns."""
        patterns = ontology.get("join_patterns", [])
        if not patterns:
            return "(no join patterns)"

        lines = []
        for p in patterns:
            desc = p.get("description", "")
            tables = ", ".join(p.get("tables", []))
            joins = " AND ".join(p.get("joins", []))
            lines.append(f"- {desc}: [{tables}] -> {joins}")
        return "\n".join(lines)

    def get_business_rules(self, ontology: dict) -> str:
        """Format business rules."""
        rules = ontology.get("business_rules", [])
        common = ontology.get("common_patterns", {})

        lines = [f"- {rule}" for rule in rules]
        if common:
            lines.append("\nCommon patterns:")
            for pattern, hint in common.items():
                lines.append(f"- '{pattern}': {hint}")

        return "\n".join(lines) if lines else "(no rules)"

    def detect_tables(
        self, question: str, evidence: str, ontology: dict, schema: DatabaseSchema
    ) -> List[str]:
        """Detect which tables are needed."""
        text = f"{question} {evidence}".lower()

        table_keywords = {
            "account": ["account", "accounts", "frequency", "issuance", "statement"],
            "client": ["client", "customer", "male", "female", "gender", "birth", "age"],
            "card": ["card", "cards", "gold", "classic", "junior"],
            "loan": ["loan", "loans", "debt", "paid", "unpaid", "status", "amount"],
            "trans": ["transaction", "transactions", "credit", "debit", "withdrawal", "balance", "transfer"],
            "order": ["order", "orders", "standing order", "permanent"],
            "district": ["district", "region", "bohemia", "moravia", "prague", "inhabitants", "unemployment", "salary", "average"],
            "disp": ["disposition", "owner", "disponent"]
        }

        detected = set()
        for table, keywords in table_keywords.items():
            for kw in keywords:
                if kw in text:
                    detected.add(table)
                    break

        # Expand with join patterns
        join_patterns = ontology.get("join_patterns", [])
        extended = set(detected)
        for pattern in join_patterns:
            tables = set(pattern.get("tables", []))
            if tables & detected:
                extended.update(tables)

        if not extended:
            extended = set(schema.table_names)

        return list(extended)

    def build_prompt(
        self,
        schema: DatabaseSchema,
        ontology: dict,
        question: str,
        evidence: str,
        relevant_tables: List[str],
        dynamic_evidence: str = "",
    ) -> str:
        """Build prompt with semantic context."""
        ddl_parts = []
        for table_name in relevant_tables:
            if table_name in schema.tables:
                table_info = schema.tables[table_name]
                ddl_parts.append(table_info.ddl)

        return USER_PROMPT_TEMPLATE.format(
            schema="\n\n".join(ddl_parts),
            value_mappings=self.find_relevant_mappings(question, evidence, ontology),
            column_meanings=self.get_column_meanings(ontology),
            join_patterns=self.get_join_patterns(ontology),
            business_rules=self.get_business_rules(ontology),
            question=question,
            evidence=evidence or "(none)",
            dynamic_evidence=dynamic_evidence or "(none)",
        )

    def extract_sql(self, response: str) -> str:
        """Extract SQL from response."""
        # Try to extract from code block
        match = re.search(r"```sql\s*(.*?)\s*```", response, re.DOTALL | re.IGNORECASE)
        if match:
            return match.group(1).strip()

        # Try generic code block
        match = re.search(r"```\s*(.*?)\s*```", response, re.DOTALL)
        if match:
            return match.group(1).strip()

        # Return as-is if no code block
        return response.strip()

    def execute_sql(self, db_path: Path, sql: str) -> Tuple[bool, str, int, str]:
        """Execute SQL and return (success, error, row_count, sample).

        Returns:
            Tuple of (success, error_message, result_count, result_sample)
        """
        try:
            conn = sqlite3.connect(str(db_path))
            cursor = conn.cursor()
            cursor.execute(sql)
            results = cursor.fetchall()
            conn.close()

            # Format sample results
            sample = ""
            if results:
                sample = str(results[:3])

            return True, "", len(results), sample
        except Exception as e:
            return False, str(e), 0, ""

    def generate_candidates(
        self,
        prompt: str,
        num_candidates: int,
    ) -> Tuple[List[str], int]:
        """Generate multiple SQL candidates.

        Returns:
            Tuple of (list of SQL strings, total tokens used)
        """
        candidates = []
        total_tokens = 0

        # First candidate with temperature 0 (deterministic)
        response = self.llm_client.generate(
            prompt=prompt,
            system_prompt=SYSTEM_PROMPT,
            temperature=0.0,
            max_tokens=1024,
        )
        candidates.append(self.extract_sql(response.content))
        total_tokens += response.total_tokens

        # Additional candidates with higher temperature
        for _ in range(num_candidates - 1):
            response = self.llm_client.generate(
                prompt=prompt,
                system_prompt=SYSTEM_PROMPT,
                temperature=0.7,
                max_tokens=1024,
            )
            sql = self.extract_sql(response.content)
            if sql not in candidates:  # Avoid duplicates
                candidates.append(sql)
            total_tokens += response.total_tokens

        return candidates, total_tokens

    def select_best_candidate(
        self,
        candidates: List[SQLCandidate],
        question: str,
        evidence: str,
    ) -> Tuple[str, int]:
        """Select best candidate using execution results and LLM.

        Returns:
            Tuple of (best SQL, tokens used)
        """
        # First, prefer candidates that executed successfully with results
        successful_with_results = [c for c in candidates if c.success and c.result_count > 0]
        if len(successful_with_results) == 1:
            return successful_with_results[0].sql, 0

        # If multiple successful, use voting (most common result count)
        if successful_with_results:
            # Group by result count
            count_groups = {}
            for c in successful_with_results:
                key = c.result_count
                if key not in count_groups:
                    count_groups[key] = []
                count_groups[key].append(c)

            # Return from largest group (most agreement)
            largest_group = max(count_groups.values(), key=len)
            if len(largest_group) > 1:
                # Multiple agreeing candidates - return first (temperature 0 one if available)
                return largest_group[0].sql, 0

            # Use LLM to select if no clear winner
            candidates_str = "\n\n".join(
                f"Candidate {i+1}:\n```sql\n{c.sql}\n```"
                for i, c in enumerate(successful_with_results)
            )
            exec_results = "\n".join(
                f"Candidate {i+1}: {c.result_count} rows, sample: {c.result_sample}"
                for i, c in enumerate(successful_with_results)
            )

            prompt = CANDIDATE_SELECTION_PROMPT.format(
                question=question,
                evidence=evidence or "(none)",
                candidates=candidates_str,
                execution_results=exec_results,
            )

            response = self.llm_client.generate(
                prompt=prompt,
                temperature=0.0,
                max_tokens=50,
            )

            # Parse selection
            try:
                selection = int(re.search(r"\d+", response.content).group()) - 1
                if 0 <= selection < len(successful_with_results):
                    return successful_with_results[selection].sql, response.total_tokens
            except (AttributeError, ValueError):
                pass

            return successful_with_results[0].sql, response.total_tokens

        # No successful candidates - return first syntactically valid one
        valid = [c for c in candidates if c.success]
        if valid:
            return valid[0].sql, 0

        # All failed - return first candidate
        return candidates[0].sql, 0

    def refine_sql(
        self,
        db_path: Path,
        sql: str,
        error: str,
        question: str,
        schema_str: str,
        value_mappings: str,
    ) -> Tuple[str, int]:
        """Refine SQL based on execution error.

        Returns:
            Tuple of (refined SQL, tokens used)
        """
        prompt = REFINEMENT_PROMPT.format(
            question=question,
            previous_sql=sql,
            error=error,
            schema=schema_str,
            value_mappings=value_mappings,
        )

        response = self.llm_client.generate(
            prompt=prompt,
            system_prompt=SYSTEM_PROMPT,
            temperature=0.0,
            max_tokens=1024,
        )

        return self.extract_sql(response.content), response.total_tokens

    def generate(
        self,
        example: BirdExample,
        db_path: Path,
    ) -> AdvancedOntologyResult:
        """Generate SQL using advanced ontology-grounded approach."""
        total_tokens = 0
        refinement_rounds = 0

        # Get schema and ontology
        schema = self.get_schema(db_path, example.db_id)
        ontology = self.load_ontology(example.db_id)

        # Detect relevant tables
        relevant_tables = self.detect_tables(
            example.question, example.evidence, ontology, schema
        )

        # Generate dynamic evidence
        dynamic_evidence = ""
        if self.use_dynamic_evidence:
            dynamic_evidence, tokens = self.generate_dynamic_evidence(
                example.question, example.evidence
            )
            total_tokens += tokens

        # Build prompt
        prompt = self.build_prompt(
            schema, ontology, example.question, example.evidence,
            relevant_tables, dynamic_evidence
        )

        # Generate candidates (self-consistency)
        candidates_sql, tokens = self.generate_candidates(prompt, self.num_candidates)
        total_tokens += tokens

        # Execute candidates
        candidates = []
        for sql in candidates_sql:
            success, error, count, sample = self.execute_sql(db_path, sql)
            candidates.append(SQLCandidate(
                sql=sql,
                executed=True,
                success=success,
                error=error,
                result_count=count,
                result_sample=sample,
            ))

        # Select best candidate
        best_sql, tokens = self.select_best_candidate(
            candidates, example.question, example.evidence
        )
        total_tokens += tokens

        # Execution-guided refinement
        schema_str = "\n\n".join(
            schema.tables[t].ddl for t in relevant_tables if t in schema.tables
        )
        value_mappings = self.find_relevant_mappings(
            example.question, example.evidence, ontology
        )

        for _ in range(self.max_refinement_rounds):
            success, error, count, _ = self.execute_sql(db_path, best_sql)

            if success and count > 0:
                # Success with results - done
                break
            elif not success:
                # Syntax error - refine
                refinement_rounds += 1
                best_sql, tokens = self.refine_sql(
                    db_path, best_sql, error, example.question,
                    schema_str, value_mappings
                )
                total_tokens += tokens
            else:
                # Empty result - might be correct (e.g., COUNT returns 0)
                # Try refinement once for potential issues
                if refinement_rounds == 0:
                    refinement_rounds += 1
                    best_sql, tokens = self.refine_sql(
                        db_path, best_sql,
                        "Query returned empty results. Check if value mappings are correct.",
                        example.question, schema_str, value_mappings
                    )
                    total_tokens += tokens
                else:
                    break

        return AdvancedOntologyResult(
            question=example.question,
            predicted_sql=best_sql,
            ground_truth_sql=example.sql,
            db_id=example.db_id,
            raw_response=best_sql,
            tokens_used=total_tokens,
            candidates_generated=len(candidates),
            refinement_rounds=refinement_rounds,
            dynamic_evidence=dynamic_evidence,
            relevant_tables=relevant_tables,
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
    llm_client = get_llm_client("openai", model="gpt-4o-mini")
    method = AdvancedOntologyMethod(
        llm_client,
        num_candidates=3,
        max_refinement_rounds=2,
        use_dynamic_evidence=True,
    )

    # Get examples
    examples = list(loader.iterate_examples(db_id="financial"))
    db_path = loader.get_database_path("financial")

    console.print("\n[bold]Testing Advanced Ontology Method[/bold]")
    console.print("Features: Self-consistency, Execution refinement, Dynamic evidence\n")

    # Test with first few examples
    for i, example in enumerate(examples[:3]):
        console.print(Panel(
            f"[cyan]Q:[/cyan] {example.question}\n"
            f"[cyan]Evidence:[/cyan] {example.evidence or '(none)'}\n"
            f"[cyan]Difficulty:[/cyan] {example.difficulty}",
            title=f"Example {i+1}"
        ))

        result = method.generate(example, db_path)

        console.print(f"[yellow]Tables:[/yellow] {', '.join(result.relevant_tables)}")
        console.print(f"[yellow]Candidates:[/yellow] {result.candidates_generated}")
        console.print(f"[yellow]Refinements:[/yellow] {result.refinement_rounds}")
        if result.dynamic_evidence:
            console.print(f"[yellow]Dynamic Evidence:[/yellow] {result.dynamic_evidence[:200]}...")
        console.print(Panel(Syntax(result.predicted_sql, "sql", theme="monokai"), title="Predicted"))
        console.print(Panel(Syntax(result.ground_truth_sql, "sql", theme="monokai"), title="Ground Truth"))
        console.print(f"[dim]Tokens: {result.tokens_used}[/dim]\n")
