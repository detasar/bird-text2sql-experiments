"""DAIL-SQL Style Method: Evidence + Few-Shot + Self-Consistency.

Based on research insights:
1. Evidence generation is the most important (+15-20% impact)
2. Few-shot retrieval with similar examples (+8-10% impact)
3. Self-consistency voting (+5% impact)

Simplified but effective approach targeting 80%+ accuracy.
"""

from __future__ import annotations

import json
import re
import sqlite3
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any
from collections import Counter
import numpy as np

from src.data_loader import BirdExample
from src.schema_extractor import DatabaseSchema, SchemaExtractor
from src.utils.llm_client import BaseLLMClient


# ============================================================================
# PROMPTS
# ============================================================================

EVIDENCE_GENERATION_PROMPT = """Analyze this question for SQL generation on a Czech banking database.

Question: {question}
Existing Evidence: {evidence}

Database Schema:
{schema}

Value Mappings (important Czech terms):
{value_mappings}

Generate SQL hints:
1. What tables are needed?
2. What exact DB values should be used? (e.g., "gold card" -> card.type = 'gold')
3. What JOINs are required? (e.g., card->disp->client for card holders)
4. What aggregation? (COUNT, AVG, SUM, MAX, MIN)
5. What filters/WHERE conditions?

Output as concise bullet points."""


FEW_SHOT_PROMPT = """Generate SQL for a Czech banking database.

{schema}

{value_mappings}

Here are similar examples:
{few_shots}

Now generate SQL for this question:
Question: {question}
Evidence: {evidence}

Rules:
1. Use EXACT values from examples (case-sensitive!)
2. SQLite syntax (use LIMIT, not TOP)
3. Czech values: POPLATEK MESICNE=monthly, loan status A=paid OK
4. Card->Client needs: card.disp_id = disp.disp_id AND disp.client_id = client.client_id

Output only the SQL wrapped in ```sql blocks."""


DIRECT_PROMPT = """Generate SQL for this Czech banking database question.

{schema}

Value Mappings (CRITICAL - use exact values!):
{value_mappings}

Question: {question}
Evidence: {evidence}
Generated Hints: {hints}

Rules:
1. Use EXACT values from mappings
2. SQLite syntax
3. Join paths:
   - card->client: card.disp_id=disp.disp_id, disp.client_id=client.client_id
   - account->client: account.account_id=disp.account_id, disp.client_id=client.client_id
   - loan->client: loan.account_id=account.account_id, then account->client

Output only SQL in ```sql blocks."""


# ============================================================================
# DATA CLASSES
# ============================================================================

@dataclass
class TrainExample:
    """Training example for few-shot."""
    question: str
    sql: str
    evidence: str
    embedding: np.ndarray = None


@dataclass
class SQLCandidate:
    """SQL candidate with execution info."""
    sql: str
    source: str
    success: bool = False
    error: str = ""
    result: Any = None
    result_count: int = 0


@dataclass
class DAILResult:
    """Result from DAIL-style method."""
    question: str
    predicted_sql: str
    ground_truth_sql: str
    db_id: str
    tokens_used: int
    candidates_generated: int
    selected_source: str
    confidence: float


# ============================================================================
# MAIN CLASS
# ============================================================================

class DAILStyleMethod:
    """DAIL-SQL style method with evidence + few-shot + self-consistency."""

    def __init__(
        self,
        llm_client: BaseLLMClient,
        db_path: Path,
        db_id: str,
        train_examples: List[BirdExample] = None,
        ontology_path: Path = None,
        num_shots: int = 3,
        num_candidates: int = 5,
    ):
        self.llm_client = llm_client
        self.db_path = db_path
        self.db_id = db_id
        self.num_shots = num_shots
        self.num_candidates = num_candidates

        # Extract schema
        self.extractor = SchemaExtractor(sample_rows=3)
        self.schema = self.extractor.extract(db_path, db_id)

        # Load value mappings from ontology
        self.value_mappings = self._load_value_mappings(ontology_path)

        # Build few-shot index from training examples
        self.train_index: List[TrainExample] = []
        if train_examples:
            self._build_train_index(train_examples)

    def _load_value_mappings(self, ontology_path: Path) -> str:
        """Load value mappings from ontology file."""
        if not ontology_path or not ontology_path.exists():
            # Default mappings for financial DB
            return """
**account.frequency**:
  'monthly issuance' -> 'POPLATEK MESICNE'
  'issuance after transaction' -> 'POPLATEK PO OBRATU'
  'weekly issuance' -> 'POPLATEK TYDNE'

**loan.status**:
  'finished paid' / 'paid OK' -> 'A'
  'finished unpaid' -> 'B'
  'running OK' -> 'C'
  'running in debt' -> 'D'

**card.type**: 'gold', 'classic', 'junior' (lowercase)

**client.gender**: 'male' -> 'M', 'female' -> 'F'

**disp.type**: 'owner' -> 'OWNER', 'disponent' -> 'DISPONENT'

**trans.type**: 'credit' -> 'PRIJEM', 'debit' -> 'VYDAJ'

**trans.operation**:
  'credit card withdrawal' -> 'VYBER KARTOU'
  'cash withdrawal' -> 'VYBER'

**district.A3**: region name (e.g., 'Prague', 'east Bohemia')
**district.A11**: average salary
**district.A12/A13**: unemployment rate 1995/1996
"""

        with open(ontology_path) as f:
            ontology = json.load(f)

        lines = []
        for col, info in ontology.get("value_mappings", {}).items():
            meaning = info.get("column_meaning", "")
            lines.append(f"**{col}** ({meaning}):")
            for phrase, value in list(info.get("mappings", {}).items())[:5]:
                lines.append(f"  '{phrase}' -> '{value}'")
            lines.append("")

        return "\n".join(lines)

    def _build_train_index(self, examples: List[BirdExample]) -> None:
        """Build training example index with embeddings."""
        try:
            from openai import OpenAI
            client = OpenAI()

            for ex in examples:
                # Get embedding for question
                response = client.embeddings.create(
                    model="text-embedding-3-small",
                    input=ex.question,
                )
                embedding = np.array(response.data[0].embedding)

                self.train_index.append(TrainExample(
                    question=ex.question,
                    sql=ex.sql,
                    evidence=ex.evidence or "",
                    embedding=embedding,
                ))

        except Exception as e:
            print(f"Warning: Could not build embeddings: {e}")
            # Fallback: store without embeddings
            for ex in examples:
                self.train_index.append(TrainExample(
                    question=ex.question,
                    sql=ex.sql,
                    evidence=ex.evidence or "",
                    embedding=None,
                ))

    def _get_similar_examples(self, question: str, n: int = 3) -> List[TrainExample]:
        """Retrieve similar examples using embeddings."""
        if not self.train_index:
            return []

        # If embeddings available, use them
        if self.train_index[0].embedding is not None:
            try:
                from openai import OpenAI
                client = OpenAI()

                response = client.embeddings.create(
                    model="text-embedding-3-small",
                    input=question,
                )
                query_embedding = np.array(response.data[0].embedding)

                # Compute similarities
                similarities = []
                for ex in self.train_index:
                    sim = np.dot(query_embedding, ex.embedding) / (
                        np.linalg.norm(query_embedding) * np.linalg.norm(ex.embedding)
                    )
                    similarities.append((sim, ex))

                # Sort by similarity
                similarities.sort(key=lambda x: -x[0])
                return [ex for _, ex in similarities[:n]]

            except Exception:
                pass

        # Fallback: simple keyword matching
        question_words = set(question.lower().split())
        scored = []
        for ex in self.train_index:
            ex_words = set(ex.question.lower().split())
            overlap = len(question_words & ex_words)
            scored.append((overlap, ex))
        scored.sort(key=lambda x: -x[0])
        return [ex for _, ex in scored[:n]]

    def _get_schema_string(self) -> str:
        """Get schema DDL string."""
        return "\n\n".join(t.ddl for t in self.schema.tables.values())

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

        # Try to find SELECT statement
        match = re.search(r"(SELECT\s+.*?)(?:;|$)", response, re.DOTALL | re.IGNORECASE)
        if match:
            return match.group(1).strip()

        return response.strip()

    def generate_evidence(self, question: str, evidence: str) -> Tuple[str, int]:
        """Generate enhanced evidence/hints."""
        prompt = EVIDENCE_GENERATION_PROMPT.format(
            question=question,
            evidence=evidence or "(none provided)",
            schema=self._get_schema_string()[:3000],  # Truncate if too long
            value_mappings=self.value_mappings,
        )

        response = self.llm_client.generate(
            prompt=prompt,
            temperature=0.0,
            max_tokens=512,
        )

        return response.content, response.total_tokens

    def generate_with_few_shot(
        self,
        question: str,
        evidence: str,
        similar_examples: List[TrainExample],
    ) -> Tuple[str, int]:
        """Generate SQL using few-shot examples."""
        # Format few-shot examples
        few_shots = []
        for ex in similar_examples:
            few_shots.append(
                f"Question: {ex.question}\n"
                f"Evidence: {ex.evidence or '(none)'}\n"
                f"SQL: {ex.sql}"
            )
        few_shots_str = "\n\n---\n\n".join(few_shots)

        prompt = FEW_SHOT_PROMPT.format(
            schema=self._get_schema_string()[:3000],
            value_mappings=self.value_mappings,
            few_shots=few_shots_str,
            question=question,
            evidence=evidence or "(none)",
        )

        response = self.llm_client.generate(
            prompt=prompt,
            temperature=0.0,
            max_tokens=1024,
        )

        return self._extract_sql(response.content), response.total_tokens

    def generate_direct(
        self,
        question: str,
        evidence: str,
        hints: str,
        temperature: float = 0.0,
    ) -> Tuple[str, int]:
        """Generate SQL directly with hints."""
        prompt = DIRECT_PROMPT.format(
            schema=self._get_schema_string()[:3000],
            value_mappings=self.value_mappings,
            question=question,
            evidence=evidence or "(none)",
            hints=hints,
        )

        response = self.llm_client.generate(
            prompt=prompt,
            temperature=temperature,
            max_tokens=1024,
        )

        return self._extract_sql(response.content), response.total_tokens

    def generate(self, example: BirdExample) -> DAILResult:
        """Generate SQL using DAIL-style approach."""
        total_tokens = 0
        candidates = []

        # Step 1: Generate enhanced evidence
        hints, tokens = self.generate_evidence(example.question, example.evidence)
        total_tokens += tokens

        # Step 2: Get similar examples
        similar = self._get_similar_examples(example.question, self.num_shots)

        # Step 3: Generate candidates

        # Candidate 1: Few-shot (if examples available)
        if similar:
            sql, tokens = self.generate_with_few_shot(
                example.question, example.evidence, similar
            )
            total_tokens += tokens
            candidates.append(SQLCandidate(sql=sql, source="few_shot"))

        # Candidate 2-4: Direct with different temperatures
        for temp in [0.0, 0.3, 0.5]:
            sql, tokens = self.generate_direct(
                example.question, example.evidence, hints, temperature=temp
            )
            total_tokens += tokens
            if not any(c.sql == sql for c in candidates):
                candidates.append(SQLCandidate(sql=sql, source=f"direct_t{temp}"))

        # Step 4: Execute all candidates
        for c in candidates:
            success, error, result, count = self._execute_sql(c.sql)
            c.success = success
            c.error = error
            c.result = result
            c.result_count = count

        # Step 5: Self-consistency voting
        best = self._select_best(candidates)

        # Calculate confidence
        successful = [c for c in candidates if c.success]
        if successful:
            same_result = sum(1 for c in successful if c.result == best.result)
            confidence = same_result / len(successful)
        else:
            confidence = 0.0

        return DAILResult(
            question=example.question,
            predicted_sql=best.sql,
            ground_truth_sql=example.sql,
            db_id=example.db_id,
            tokens_used=total_tokens,
            candidates_generated=len(candidates),
            selected_source=best.source,
            confidence=confidence,
        )

    def _select_best(self, candidates: List[SQLCandidate]) -> SQLCandidate:
        """Select best candidate using voting."""
        # Filter to successful
        successful = [c for c in candidates if c.success]

        if not successful:
            return candidates[0] if candidates else SQLCandidate(sql="SELECT 1", source="fallback")

        if len(successful) == 1:
            return successful[0]

        # Cluster by result
        clusters: Dict[str, List[SQLCandidate]] = {}
        for c in successful:
            key = str(c.result)[:1000]  # Truncate for comparison
            if key not in clusters:
                clusters[key] = []
            clusters[key].append(c)

        # Find largest cluster (majority voting)
        largest = max(clusters.values(), key=len)

        # Prefer few_shot or direct_t0 from largest cluster
        for c in largest:
            if c.source == "few_shot":
                return c
        for c in largest:
            if c.source == "direct_t0.0":
                return c

        return largest[0]


# ============================================================================
# CONVENIENCE FUNCTION
# ============================================================================

def create_dail_method(
    db_path: Path,
    db_id: str,
    llm_client: BaseLLMClient,
    train_examples: List[BirdExample] = None,
    ontology_path: Path = None,
) -> DAILStyleMethod:
    """Create DAIL-style method."""
    return DAILStyleMethod(
        llm_client=llm_client,
        db_path=db_path,
        db_id=db_id,
        train_examples=train_examples,
        ontology_path=ontology_path,
        num_shots=3,
        num_candidates=5,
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
    ontology_path = Path("data/ontologies/financial_ontology.json")

    # Split data
    all_examples = list(loader.iterate_examples(db_id="financial"))
    split = len(all_examples) // 2
    train_examples = all_examples[:split]
    test_examples = all_examples[split:]

    console.print("\n[bold]DAIL-Style Method Test[/bold]")
    console.print(f"Train examples (for few-shot): {len(train_examples)}")
    console.print(f"Test examples: {len(test_examples)}\n")

    # Create method
    console.print("[cyan]Building few-shot index...[/cyan]")
    llm_client = get_llm_client("openai", model="gpt-4o-mini")
    method = create_dail_method(
        db_path=db_path,
        db_id="financial",
        llm_client=llm_client,
        train_examples=train_examples,
        ontology_path=ontology_path,
    )
    console.print(f"[green]Index built with {len(method.train_index)} examples[/green]\n")

    # Test on first few
    for i, example in enumerate(test_examples[:3]):
        console.print(Panel(
            f"[cyan]Q:[/cyan] {example.question}\n"
            f"[cyan]Evidence:[/cyan] {example.evidence or '(none)'}\n"
            f"[cyan]Difficulty:[/cyan] {example.difficulty}",
            title=f"Test {i+1}"
        ))

        result = method.generate(example)

        console.print(f"[yellow]Source:[/yellow] {result.selected_source}")
        console.print(f"[yellow]Confidence:[/yellow] {result.confidence:.2f}")
        console.print(f"[yellow]Candidates:[/yellow] {result.candidates_generated}")
        console.print(Panel(Syntax(result.predicted_sql, "sql", theme="monokai"), title="Predicted"))
        console.print(Panel(Syntax(result.ground_truth_sql, "sql", theme="monokai"), title="Ground Truth"))
        console.print(f"[dim]Tokens: {result.tokens_used}[/dim]\n")
