# MULTI-AGENT TEXT-TO-SQL SYSTEM - COMPREHENSIVE IMPLEMENTATION PLAN

> **Version**: 1.0
> **Based on**: ATOMIC_TEXT2SQL_DECOMPOSITION.md v3.0 (Domain-Agnostic Architecture)
> **Framework**: LangChain / LangGraph
> **Target**: Perfect baseline implementation - no shortcuts

---

# TABLE OF CONTENTS

1. [System Architecture Overview](#system-architecture-overview)
2. [Agent Taxonomy](#agent-taxonomy)
3. [Knowledge Management Agents](#knowledge-management-agents)
4. [Phase 1 Agents: Question Comprehension](#phase-1-agents-question-comprehension)
5. [Phase 2 Agents: Schema Comprehension](#phase-2-agents-schema-comprehension)
6. [Phase 3 Agents: Semantic Bridging](#phase-3-agents-semantic-bridging)
7. [Phase 4 Agents: Query Planning](#phase-4-agents-query-planning)
8. [Phase 5 Agents: SQL Synthesis](#phase-5-agents-sql-synthesis)
9. [Phase 6 Agents: Validation & Refinement](#phase-6-agents-validation--refinement)
10. [Orchestrator Design](#orchestrator-design)
11. [State Management](#state-management)
12. [LangChain/LangGraph Implementation](#langchainlanggraph-implementation)
13. [Model Selection Strategy](#model-selection-strategy)
14. [Error Handling & Recovery](#error-handling--recovery)
15. [Performance Optimization](#performance-optimization)
16. [Testing Strategy](#testing-strategy)

---

# SYSTEM ARCHITECTURE OVERVIEW

## High-Level Architecture

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                           ORCHESTRATOR AGENT                                │
│                    (LangGraph StateGraph Controller)                        │
│                         Model: gpt-4o-mini                                  │
└─────────────────────────────────────────────────────────────────────────────┘
                                    │
        ┌───────────────────────────┼───────────────────────────┐
        │                           │                           │
        ▼                           ▼                           ▼
┌───────────────┐          ┌───────────────┐          ┌───────────────┐
│   KNOWLEDGE   │          │    PHASE      │          │   UTILITY     │
│    AGENTS     │          │    AGENTS     │          │    AGENTS     │
│               │          │               │          │               │
│ - Schema      │          │ - Question    │          │ - SQL         │
│ - Ontology    │          │ - Schema      │          │   Executor    │
│ - Evidence    │          │ - Bridging    │          │ - Validator   │
│ - RAG         │          │ - Planning    │          │ - Logger      │
│ - Compiler    │          │ - Synthesis   │          │               │
│               │          │ - Validation  │          │               │
└───────────────┘          └───────────────┘          └───────────────┘
        │                           │                           │
        └───────────────────────────┼───────────────────────────┘
                                    │
                                    ▼
                    ┌───────────────────────────────┐
                    │       SHARED STATE            │
                    │    (LangGraph State Dict)     │
                    │                               │
                    │ - DOMAIN_CONTEXT              │
                    │ - question_analysis           │
                    │ - schema_mappings             │
                    │ - sql_candidates              │
                    │ - execution_results           │
                    └───────────────────────────────┘
```

## Design Principles

1. **Single Responsibility**: Each agent handles ONE atomic operation
2. **Stateless Agents**: All state in shared LangGraph state
3. **Domain Agnostic**: No hardcoded domain knowledge in any agent
4. **Model Flexibility**: Easy to swap models per agent
5. **Parallel Execution**: Independent operations run concurrently
6. **Graceful Degradation**: System continues even if some agents fail

---

# AGENT TAXONOMY

## Agent Categories

| Category | Purpose | Count | Typical Model |
|----------|---------|-------|---------------|
| Knowledge | Retrieve external knowledge | 5 | gpt-4o-mini / None |
| Question | Analyze input question | 7 | gpt-4o-mini |
| Schema | Map to database schema | 4 | gpt-4o-mini |
| Bridging | Resolve semantics | 3 | gpt-4o-mini / gpt-4o |
| Planning | Plan SQL structure | 2 | gpt-4o |
| Synthesis | Generate SQL | 3 | Dynamic |
| Validation | Validate & refine | 5 | gpt-4o-mini / gpt-4o |
| Utility | Execute SQL, logging | 3 | None (code) |

**Total: 32 specialized agents**

## Agent Interface Standard

```python
from abc import ABC, abstractmethod
from typing import Any, Dict
from langchain_core.messages import BaseMessage

class BaseAgent(ABC):
    """Standard interface for all agents in the system."""

    agent_id: str           # Unique identifier
    agent_type: str         # Category (knowledge, question, etc.)
    model_id: str           # Default model to use
    depends_on: list[str]   # Agent IDs this depends on

    @abstractmethod
    async def execute(self, state: Dict[str, Any]) -> Dict[str, Any]:
        """
        Execute the agent's operation.

        Args:
            state: Current LangGraph state dictionary

        Returns:
            Updated state dictionary with agent's output
        """
        pass

    @abstractmethod
    def validate_input(self, state: Dict[str, Any]) -> bool:
        """Check if all required inputs are present in state."""
        pass

    @abstractmethod
    def get_output_key(self) -> str:
        """Return the state key where output will be stored."""
        pass
```

---

# KNOWLEDGE MANAGEMENT AGENTS

## K1: Schema Retrieval Agent

```python
AGENT_SPEC = {
    "agent_id": "schema_retriever",
    "agent_type": "knowledge",
    "model_id": None,  # Pure code execution
    "depends_on": [],
    "input_keys": ["db_id", "db_path"],
    "output_key": "raw_schema"
}
```

**Implementation:**

```python
class SchemaRetrievalAgent(BaseAgent):
    """Retrieves database schema via SQL introspection."""

    agent_id = "schema_retriever"
    agent_type = "knowledge"
    model_id = None  # No LLM needed
    depends_on = []

    async def execute(self, state: Dict[str, Any]) -> Dict[str, Any]:
        db_path = state["db_path"]

        import sqlite3
        conn = sqlite3.connect(db_path)
        cursor = conn.cursor()

        # Get all tables
        cursor.execute("SELECT name FROM sqlite_master WHERE type='table'")
        tables = [row[0] for row in cursor.fetchall()]

        schema = {"tables": []}

        for table in tables:
            # Get columns
            cursor.execute(f"PRAGMA table_info({table})")
            columns = []
            for col in cursor.fetchall():
                col_name = col[1]
                col_type = col[2]
                is_pk = col[5] == 1

                # Get sample values
                cursor.execute(f"SELECT DISTINCT {col_name} FROM {table} LIMIT 5")
                samples = [str(row[0]) for row in cursor.fetchall() if row[0] is not None]

                columns.append({
                    "name": col_name,
                    "type": col_type,
                    "primary_key": is_pk,
                    "sample_values": samples
                })

            # Get foreign keys
            cursor.execute(f"PRAGMA foreign_key_list({table})")
            fks = [{
                "column": fk[3],
                "references_table": fk[2],
                "references_column": fk[4]
            } for fk in cursor.fetchall()]

            schema["tables"].append({
                "name": table,
                "columns": columns,
                "foreign_keys": fks
            })

        conn.close()

        return {"raw_schema": schema}

    def validate_input(self, state: Dict[str, Any]) -> bool:
        return "db_path" in state and state["db_path"] is not None

    def get_output_key(self) -> str:
        return "raw_schema"
```

---

## K2: Ontology Loading Agent

```python
AGENT_SPEC = {
    "agent_id": "ontology_loader",
    "agent_type": "knowledge",
    "model_id": None,  # Pure file I/O
    "depends_on": [],
    "input_keys": ["db_id", "ontology_dir"],
    "output_key": "ontology"
}
```

**Implementation:**

```python
class OntologyLoadingAgent(BaseAgent):
    """Loads domain ontology from JSON file."""

    agent_id = "ontology_loader"
    agent_type = "knowledge"
    model_id = None
    depends_on = []

    async def execute(self, state: Dict[str, Any]) -> Dict[str, Any]:
        db_id = state["db_id"]
        ontology_dir = state.get("ontology_dir", "data/ontologies")

        import os
        import json

        ontology_path = os.path.join(ontology_dir, f"{db_id}_ontology.json")

        if os.path.exists(ontology_path):
            with open(ontology_path, 'r', encoding='utf-8') as f:
                ontology = json.load(f)
            ontology["status"] = "LOADED"
        else:
            ontology = {
                "status": "NOT_FOUND",
                "use_inference": True,
                "value_mappings": {},
                "column_meanings": {},
                "join_patterns": [],
                "business_rules": []
            }

        return {"ontology": ontology}

    def validate_input(self, state: Dict[str, Any]) -> bool:
        return "db_id" in state

    def get_output_key(self) -> str:
        return "ontology"
```

---

## K3: Evidence Parsing Agent

```python
AGENT_SPEC = {
    "agent_id": "evidence_parser",
    "agent_type": "knowledge",
    "model_id": "gpt-4o-mini",
    "depends_on": ["schema_retriever"],
    "input_keys": ["evidence", "raw_schema"],
    "output_key": "parsed_evidence"
}
```

**Implementation:**

```python
class EvidenceParsingAgent(BaseAgent):
    """Parses evidence/hints into structured knowledge."""

    agent_id = "evidence_parser"
    agent_type = "knowledge"
    model_id = "gpt-4o-mini"
    depends_on = ["schema_retriever"]

    SYSTEM_PROMPT = """You are an evidence parser for text-to-SQL. Extract structured knowledge from the provided hints.

Your task:
1. Identify explicit value mappings (e.g., "gold card refers to card.type = 'gold'")
2. Identify column references (e.g., "age refers to client.birth_date")
3. Identify calculation hints (e.g., "age = current_year - birth_year")
4. Identify business rules (e.g., "active accounts have status = 'A'")

Output structured JSON that can be used to guide SQL generation."""

    USER_PROMPT_TEMPLATE = """Parse the following evidence/hints:

Evidence: "{evidence}"

Available schema tables: {table_names}

Return JSON with:
1. value_mappings: array of {{natural_term, column, operator, value}}
2. calculations: array of {{description, formula}}
3. column_hints: array of {{term, likely_column}}
4. business_rules: array of {{rule, sql_implication}}"""

    async def execute(self, state: Dict[str, Any]) -> Dict[str, Any]:
        evidence = state.get("evidence", "")

        if not evidence or evidence.strip() == "":
            return {"parsed_evidence": {
                "value_mappings": [],
                "calculations": [],
                "column_hints": [],
                "business_rules": []
            }}

        raw_schema = state["raw_schema"]
        table_names = [t["name"] for t in raw_schema["tables"]]

        from langchain_openai import ChatOpenAI
        from langchain_core.messages import SystemMessage, HumanMessage

        llm = ChatOpenAI(model=self.model_id, temperature=0)

        messages = [
            SystemMessage(content=self.SYSTEM_PROMPT),
            HumanMessage(content=self.USER_PROMPT_TEMPLATE.format(
                evidence=evidence,
                table_names=table_names
            ))
        ]

        response = await llm.ainvoke(messages)

        import json
        parsed = json.loads(response.content)

        return {"parsed_evidence": parsed}

    def validate_input(self, state: Dict[str, Any]) -> bool:
        return "raw_schema" in state

    def get_output_key(self) -> str:
        return "parsed_evidence"
```

---

## K4: RAG Retrieval Agent

```python
AGENT_SPEC = {
    "agent_id": "rag_retriever",
    "agent_type": "knowledge",
    "model_id": "text-embedding-3-small",  # Embedding model
    "depends_on": [],
    "input_keys": ["question", "db_id"],
    "output_key": "rag_examples"
}
```

**Implementation:**

```python
class RAGRetrievalAgent(BaseAgent):
    """Retrieves similar question-SQL pairs via embedding search."""

    agent_id = "rag_retriever"
    agent_type = "knowledge"
    model_id = "text-embedding-3-small"
    depends_on = []

    def __init__(self, vector_store=None):
        self.vector_store = vector_store  # Injected dependency

    async def execute(self, state: Dict[str, Any]) -> Dict[str, Any]:
        question = state["question"]
        db_id = state["db_id"]
        top_k = state.get("rag_top_k", 5)

        if self.vector_store is None:
            # No vector store configured - return empty
            return {"rag_examples": {"examples": [], "patterns_identified": []}}

        from langchain_openai import OpenAIEmbeddings

        embeddings = OpenAIEmbeddings(model=self.model_id)
        question_embedding = await embeddings.aembed_query(question)

        # Search with db_id filter first
        results = await self.vector_store.asimilarity_search_with_score(
            question,
            k=top_k,
            filter={"db_id": db_id}
        )

        # If not enough results, get cross-database examples
        if len(results) < top_k:
            cross_db_results = await self.vector_store.asimilarity_search_with_score(
                question,
                k=top_k - len(results)
            )
            results.extend(cross_db_results)

        examples = []
        for doc, score in results:
            examples.append({
                "question": doc.metadata.get("question"),
                "sql": doc.metadata.get("sql"),
                "db_id": doc.metadata.get("db_id"),
                "similarity_score": score,
                "same_domain": doc.metadata.get("db_id") == db_id
            })

        # Identify patterns from examples
        patterns = self._identify_patterns(examples)

        return {"rag_examples": {
            "examples": examples,
            "patterns_identified": patterns
        }}

    def _identify_patterns(self, examples: list) -> list:
        """Identify SQL patterns from retrieved examples."""
        patterns = set()

        for ex in examples:
            sql = ex.get("sql", "").upper()
            if "COUNT(" in sql:
                patterns.add("COUNT aggregation")
            if "SUM(" in sql:
                patterns.add("SUM aggregation")
            if "AVG(" in sql:
                patterns.add("AVG aggregation")
            if "JOIN" in sql:
                patterns.add("JOIN pattern")
            if "GROUP BY" in sql:
                patterns.add("GROUP BY grouping")
            if "HAVING" in sql:
                patterns.add("HAVING filter")
            if "WHERE" in sql:
                patterns.add("WHERE filtering")
            if "ORDER BY" in sql:
                patterns.add("ORDER BY sorting")
            if "LIMIT" in sql:
                patterns.add("LIMIT restriction")

        return list(patterns)

    def validate_input(self, state: Dict[str, Any]) -> bool:
        return "question" in state and "db_id" in state

    def get_output_key(self) -> str:
        return "rag_examples"
```

---

## K5: Domain Context Compiler Agent

```python
AGENT_SPEC = {
    "agent_id": "context_compiler",
    "agent_type": "knowledge",
    "model_id": "gpt-4o-mini",
    "depends_on": ["schema_retriever", "ontology_loader", "evidence_parser", "rag_retriever"],
    "input_keys": ["raw_schema", "ontology", "parsed_evidence", "rag_examples"],
    "output_key": "DOMAIN_CONTEXT"
}
```

**Implementation:**

```python
class DomainContextCompilerAgent(BaseAgent):
    """Compiles all knowledge sources into unified DOMAIN_CONTEXT."""

    agent_id = "context_compiler"
    agent_type = "knowledge"
    model_id = "gpt-4o-mini"
    depends_on = ["schema_retriever", "ontology_loader", "evidence_parser", "rag_retriever"]

    SYSTEM_PROMPT = """You are a knowledge compiler. Merge multiple knowledge sources into a unified domain context.

Priority order (highest to lowest):
1. Evidence - direct hints from the question, always trust
2. Ontology - curated domain knowledge
3. RAG examples - patterns from similar queries
4. Schema inference - derived from database structure

Resolve conflicts by preferring higher priority sources.
Output a unified context object for query processing."""

    USER_PROMPT_TEMPLATE = """Compile domain knowledge from these sources:

Schema: {schema}
Ontology: {ontology}
Parsed Evidence: {evidence}
RAG Examples: {rag_examples}

Return unified DOMAIN_CONTEXT JSON with:
1. tables: dict of table_name -> {{description, key_columns, typical_role}}
2. columns: dict of "table.column" -> {{meaning, value_mapping, data_type, sample_values}}
3. relationships: array of {{from, to, type, description}}
4. value_dictionary: dict of natural_term -> {{column, value, source}}
5. compound_terms: array of multi-word terms to recognize
6. sql_patterns: array of {{pattern, template, when_to_use}}"""

    async def execute(self, state: Dict[str, Any]) -> Dict[str, Any]:
        from langchain_openai import ChatOpenAI
        from langchain_core.messages import SystemMessage, HumanMessage
        import json

        llm = ChatOpenAI(model=self.model_id, temperature=0)

        # Prepare inputs
        schema_summary = self._summarize_schema(state["raw_schema"])
        ontology = state.get("ontology", {})
        evidence = state.get("parsed_evidence", {})
        rag = state.get("rag_examples", {})

        messages = [
            SystemMessage(content=self.SYSTEM_PROMPT),
            HumanMessage(content=self.USER_PROMPT_TEMPLATE.format(
                schema=json.dumps(schema_summary, indent=2),
                ontology=json.dumps(ontology, indent=2),
                evidence=json.dumps(evidence, indent=2),
                rag_examples=json.dumps(rag.get("examples", [])[:3], indent=2)
            ))
        ]

        response = await llm.ainvoke(messages)

        try:
            domain_context = json.loads(response.content)
        except json.JSONDecodeError:
            # Fallback: construct from raw data
            domain_context = self._fallback_compile(state)

        # Ensure required fields exist
        domain_context.setdefault("tables", {})
        domain_context.setdefault("columns", {})
        domain_context.setdefault("relationships", [])
        domain_context.setdefault("value_dictionary", {})
        domain_context.setdefault("compound_terms", [])
        domain_context.setdefault("sql_patterns", [])

        # Merge evidence value_mappings with highest priority
        if evidence.get("value_mappings"):
            for mapping in evidence["value_mappings"]:
                key = mapping.get("natural_term", "")
                if key:
                    domain_context["value_dictionary"][key] = {
                        "column": mapping.get("column"),
                        "value": mapping.get("value"),
                        "source": "evidence"
                    }

        return {"DOMAIN_CONTEXT": domain_context}

    def _summarize_schema(self, raw_schema: dict) -> dict:
        """Create a concise schema summary."""
        summary = {"tables": []}
        for table in raw_schema.get("tables", []):
            summary["tables"].append({
                "name": table["name"],
                "columns": [c["name"] for c in table["columns"]],
                "foreign_keys": table.get("foreign_keys", [])
            })
        return summary

    def _fallback_compile(self, state: dict) -> dict:
        """Fallback compilation if LLM fails."""
        raw_schema = state["raw_schema"]
        ontology = state.get("ontology", {})

        tables = {}
        columns = {}
        relationships = []

        for table in raw_schema.get("tables", []):
            table_name = table["name"]
            tables[table_name] = {
                "description": ontology.get("column_meanings", {}).get(table_name, f"Table {table_name}"),
                "key_columns": [c["name"] for c in table["columns"] if c.get("primary_key")],
                "typical_role": "entity"
            }

            for col in table["columns"]:
                col_key = f"{table_name}.{col['name']}"
                columns[col_key] = {
                    "meaning": ontology.get("column_meanings", {}).get(col_key, ""),
                    "value_mapping": ontology.get("value_mappings", {}).get(col_key, {}),
                    "data_type": col["type"],
                    "sample_values": col.get("sample_values", [])
                }

            for fk in table.get("foreign_keys", []):
                relationships.append({
                    "from": f"{table_name}.{fk['column']}",
                    "to": f"{fk['references_table']}.{fk['references_column']}",
                    "type": "many-to-one",
                    "description": ""
                })

        return {
            "tables": tables,
            "columns": columns,
            "relationships": relationships,
            "value_dictionary": ontology.get("value_mappings", {}),
            "compound_terms": [],
            "sql_patterns": ontology.get("join_patterns", [])
        }

    def validate_input(self, state: Dict[str, Any]) -> bool:
        return "raw_schema" in state

    def get_output_key(self) -> str:
        return "DOMAIN_CONTEXT"
```

---

# PHASE 1 AGENTS: QUESTION COMPREHENSION

## Q1: Tokenization Agent

```python
AGENT_SPEC = {
    "agent_id": "tokenizer",
    "agent_type": "question",
    "model_id": "gpt-4o-mini",
    "depends_on": ["context_compiler"],
    "input_keys": ["question", "evidence", "DOMAIN_CONTEXT"],
    "output_key": "tokens"
}
```

**Implementation:**

```python
class TokenizationAgent(BaseAgent):
    """Tokenizes and normalizes the input question."""

    agent_id = "tokenizer"
    agent_type = "question"
    model_id = "gpt-4o-mini"
    depends_on = ["context_compiler"]

    SYSTEM_PROMPT = """You are a lexical analyzer for text-to-SQL conversion. Your task is to tokenize and normalize the input question.

Rules:
1. Split into individual tokens (words, numbers, punctuation)
2. Identify compound terms that should stay together
3. Preserve original case for proper nouns and values
4. Normalize whitespace
5. Tag each token with its type: WORD, NUMBER, DATE, PUNCTUATION, COMPOUND

IMPORTANT: Use the provided domain compound terms - do NOT assume any domain knowledge.

If a term matches a known compound from the domain context, tag it as COMPOUND.
If unsure whether something is a compound, keep it separate."""

    USER_PROMPT_TEMPLATE = """Tokenize and normalize this question:

Question: "{question}"
Evidence: "{evidence}"

Domain compound terms: {compound_terms}

Return JSON with:
1. tokens: array of {{text, type, original, position}}
2. compounds: array of identified compound terms (only from domain context)
3. normalized_question: cleaned question string"""

    async def execute(self, state: Dict[str, Any]) -> Dict[str, Any]:
        from langchain_openai import ChatOpenAI
        from langchain_core.messages import SystemMessage, HumanMessage
        import json

        question = state["question"]
        evidence = state.get("evidence", "")
        domain_context = state["DOMAIN_CONTEXT"]
        compound_terms = domain_context.get("compound_terms", [])

        llm = ChatOpenAI(model=self.model_id, temperature=0)

        messages = [
            SystemMessage(content=self.SYSTEM_PROMPT),
            HumanMessage(content=self.USER_PROMPT_TEMPLATE.format(
                question=question,
                evidence=evidence,
                compound_terms=compound_terms
            ))
        ]

        response = await llm.ainvoke(messages)
        result = json.loads(response.content)

        return {"tokens": result}

    def validate_input(self, state: Dict[str, Any]) -> bool:
        return "question" in state and "DOMAIN_CONTEXT" in state

    def get_output_key(self) -> str:
        return "tokens"
```

---

## Q2: Number/Date Recognition Agent

```python
AGENT_SPEC = {
    "agent_id": "number_date_recognizer",
    "agent_type": "question",
    "model_id": "gpt-4o-mini",
    "depends_on": ["tokenizer"],
    "input_keys": ["question", "tokens", "DOMAIN_CONTEXT"],
    "output_key": "numbers_dates"
}
```

---

## Q3: POS Tagging Agent

```python
AGENT_SPEC = {
    "agent_id": "pos_tagger",
    "agent_type": "question",
    "model_id": "gpt-4o-mini",
    "depends_on": ["tokenizer"],
    "input_keys": ["tokens", "question"],
    "output_key": "tagged_tokens"
}
```

---

## Q4: Dependency Parser Agent

```python
AGENT_SPEC = {
    "agent_id": "dependency_parser",
    "agent_type": "question",
    "model_id": "gpt-4o-mini",
    "depends_on": ["pos_tagger"],
    "input_keys": ["tagged_tokens", "question"],
    "output_key": "dependencies"
}
```

---

## Q5: Question Type Classifier Agent

```python
AGENT_SPEC = {
    "agent_id": "question_classifier",
    "agent_type": "question",
    "model_id": "gpt-4o-mini",
    "depends_on": ["dependency_parser"],
    "input_keys": ["question", "tagged_tokens", "dependencies"],
    "output_key": "question_type"
}
```

---

## Q6: Entity Extractor Agent

```python
AGENT_SPEC = {
    "agent_id": "entity_extractor",
    "agent_type": "question",
    "model_id": "gpt-4o-mini",
    "depends_on": ["question_classifier"],
    "input_keys": ["question", "tagged_tokens", "dependencies", "question_type"],
    "output_key": "extracted_entities"
}
```

---

## Q7: Intent Disambiguator Agent (Conditional)

```python
AGENT_SPEC = {
    "agent_id": "intent_disambiguator",
    "agent_type": "question",
    "model_id": "gpt-4o",  # Higher capability for ambiguity
    "depends_on": ["entity_extractor"],
    "input_keys": ["question", "evidence", "extracted_entities", "question_type", "DOMAIN_CONTEXT"],
    "output_key": "disambiguated_intent",
    "condition": "ambiguity_detected"  # Only runs if needed
}
```

---

# PHASE 2 AGENTS: SCHEMA COMPREHENSION

## S1: Table Identification Agent

```python
AGENT_SPEC = {
    "agent_id": "table_identifier",
    "agent_type": "schema",
    "model_id": "gpt-4o-mini",
    "depends_on": ["entity_extractor", "context_compiler"],
    "input_keys": ["extracted_entities", "DOMAIN_CONTEXT"],
    "output_key": "table_mappings"
}
```

---

## S2: Column Identification Agent

```python
AGENT_SPEC = {
    "agent_id": "column_identifier",
    "agent_type": "schema",
    "model_id": "gpt-4o-mini",
    "depends_on": ["table_identifier"],
    "input_keys": ["extracted_entities", "table_mappings", "DOMAIN_CONTEXT"],
    "output_key": "column_mappings"
}
```

---

## S3: Relationship Discovery Agent

```python
AGENT_SPEC = {
    "agent_id": "relationship_discoverer",
    "agent_type": "schema",
    "model_id": "gpt-4o-mini",
    "depends_on": ["column_identifier"],
    "input_keys": ["table_mappings", "DOMAIN_CONTEXT"],
    "output_key": "relationships"
}
```

---

## S4: Schema Completeness Checker Agent

```python
AGENT_SPEC = {
    "agent_id": "completeness_checker",
    "agent_type": "schema",
    "model_id": "gpt-4o-mini",
    "depends_on": ["relationship_discoverer"],
    "input_keys": ["question_type", "table_mappings", "column_mappings", "relationships"],
    "output_key": "schema_completeness"
}
```

---

# PHASE 3 AGENTS: SEMANTIC BRIDGING

## B1: Value Resolution Agent

```python
AGENT_SPEC = {
    "agent_id": "value_resolver",
    "agent_type": "bridging",
    "model_id": "gpt-4o-mini",
    "depends_on": ["completeness_checker"],
    "input_keys": ["extracted_entities", "column_mappings", "DOMAIN_CONTEXT"],
    "output_key": "resolved_values"
}
```

---

## B2: Calculation Inference Agent (Conditional)

```python
AGENT_SPEC = {
    "agent_id": "calculation_inferencer",
    "agent_type": "bridging",
    "model_id": "gpt-4o",  # Higher capability for calculations
    "depends_on": ["value_resolver"],
    "input_keys": ["question_type", "column_mappings", "parsed_evidence", "DOMAIN_CONTEXT"],
    "output_key": "calculations",
    "condition": "has_calculation_hints"
}
```

---

## B3: Join Path Optimizer Agent

```python
AGENT_SPEC = {
    "agent_id": "join_optimizer",
    "agent_type": "bridging",
    "model_id": "gpt-4o-mini",
    "depends_on": ["relationship_discoverer"],
    "input_keys": ["table_mappings", "relationships", "DOMAIN_CONTEXT"],
    "output_key": "join_path"
}
```

---

# PHASE 4 AGENTS: QUERY PLANNING

## P1: Query Blueprint Generator Agent

```python
AGENT_SPEC = {
    "agent_id": "blueprint_generator",
    "agent_type": "planning",
    "model_id": "gpt-4o",
    "depends_on": ["value_resolver", "join_optimizer", "calculation_inferencer"],
    "input_keys": [
        "question_type",
        "table_mappings",
        "column_mappings",
        "resolved_values",
        "join_path",
        "calculations"
    ],
    "output_key": "query_blueprint"
}
```

---

## P2: Difficulty Classifier Agent

```python
AGENT_SPEC = {
    "agent_id": "difficulty_classifier",
    "agent_type": "planning",
    "model_id": "gpt-4o-mini",
    "depends_on": ["blueprint_generator"],
    "input_keys": ["query_blueprint", "question_type"],
    "output_key": "difficulty_classification"
}
```

**Implementation (Critical for Model Selection):**

```python
class DifficultyClassifierAgent(BaseAgent):
    """Classifies query difficulty for dynamic model selection."""

    agent_id = "difficulty_classifier"
    agent_type = "planning"
    model_id = "gpt-4o-mini"
    depends_on = ["blueprint_generator"]

    SYSTEM_PROMPT = """You are a difficulty classifier. Assess SQL query complexity for model selection.

Difficulty levels:
1. SIMPLE:
   - 1-2 tables
   - Basic SELECT with optional WHERE
   - No aggregations or simple COUNT
   - No subqueries

2. MODERATE:
   - 2-4 tables with JOINs
   - Aggregations with GROUP BY
   - Multiple WHERE conditions
   - Basic calculations

3. CHALLENGING:
   - 4+ tables
   - Complex JOINs (multiple paths)
   - Nested subqueries
   - Window functions
   - Complex calculations
   - UNION/INTERSECT
   - CTEs

Model recommendation based on difficulty:
- SIMPLE: gpt-4o-mini
- MODERATE: gpt-4o
- CHALLENGING: gpt-4.1"""

    async def execute(self, state: Dict[str, Any]) -> Dict[str, Any]:
        from langchain_openai import ChatOpenAI
        from langchain_core.messages import SystemMessage, HumanMessage
        import json

        blueprint = state["query_blueprint"]
        question_type = state["question_type"]

        llm = ChatOpenAI(model=self.model_id, temperature=0)

        messages = [
            SystemMessage(content=self.SYSTEM_PROMPT),
            HumanMessage(content=f"""Classify query difficulty:

Blueprint: {json.dumps(blueprint, indent=2)}
Question type: {question_type}

Return JSON with:
1. difficulty: SIMPLE|MODERATE|CHALLENGING
2. complexity_factors: list of factors
3. recommended_model: model suggestion
4. confidence: 0.0-1.0""")
        ]

        response = await llm.ainvoke(messages)
        result = json.loads(response.content)

        return {"difficulty_classification": result}

    def validate_input(self, state: Dict[str, Any]) -> bool:
        return "query_blueprint" in state

    def get_output_key(self) -> str:
        return "difficulty_classification"
```

---

# PHASE 5 AGENTS: SQL SYNTHESIS

## G1: Primary SQL Generator Agent (Dynamic Model)

```python
AGENT_SPEC = {
    "agent_id": "sql_generator",
    "agent_type": "synthesis",
    "model_id": "DYNAMIC",  # Selected based on difficulty
    "depends_on": ["blueprint_generator", "difficulty_classifier"],
    "input_keys": ["query_blueprint", "DOMAIN_CONTEXT", "rag_examples", "difficulty_classification"],
    "output_key": "primary_sql"
}
```

**Implementation with Dynamic Model Selection:**

```python
class SQLGeneratorAgent(BaseAgent):
    """Generates SQL from blueprint with dynamic model selection."""

    agent_id = "sql_generator"
    agent_type = "synthesis"
    model_id = "DYNAMIC"
    depends_on = ["blueprint_generator", "difficulty_classifier"]

    MODEL_MAP = {
        "SIMPLE": "gpt-4o-mini",
        "MODERATE": "gpt-4o",
        "CHALLENGING": "gpt-4.1"
    }

    SYSTEM_PROMPT = """You are an expert SQL generator. Convert the query blueprint into executable SQL.

Rules:
1. Follow the blueprint structure exactly
2. Use correct SQL syntax for SQLite
3. Use exact table and column names from DOMAIN_CONTEXT
4. Use exact values as resolved (case-sensitive!)
5. Include appropriate aliases for readability
6. Handle NULL values appropriately

Critical reminders:
- String comparisons are case-sensitive in SQLite
- Use single quotes for string literals
- Use double quotes for identifiers with special characters"""

    async def execute(self, state: Dict[str, Any]) -> Dict[str, Any]:
        from langchain_openai import ChatOpenAI
        from langchain_core.messages import SystemMessage, HumanMessage
        import json

        blueprint = state["query_blueprint"]
        domain_context = state["DOMAIN_CONTEXT"]
        rag_examples = state.get("rag_examples", {}).get("examples", [])[:3]
        difficulty = state["difficulty_classification"]["difficulty"]

        # Dynamic model selection
        selected_model = self.MODEL_MAP.get(difficulty, "gpt-4o")

        llm = ChatOpenAI(model=selected_model, temperature=0)

        messages = [
            SystemMessage(content=self.SYSTEM_PROMPT),
            HumanMessage(content=f"""Generate SQL from blueprint:

Blueprint: {json.dumps(blueprint, indent=2)}

DOMAIN_CONTEXT tables: {list(domain_context.get('tables', {}).keys())}

Similar examples for reference:
{json.dumps(rag_examples, indent=2)}

Return JSON with:
1. sql: the generated SQL query
2. explanation: brief explanation
3. confidence: 0.0-1.0""")
        ]

        response = await llm.ainvoke(messages)
        result = json.loads(response.content)
        result["model_used"] = selected_model

        return {"primary_sql": result}

    def validate_input(self, state: Dict[str, Any]) -> bool:
        return "query_blueprint" in state and "difficulty_classification" in state

    def get_output_key(self) -> str:
        return "primary_sql"
```

---

## G2: Multi-Candidate Generator Agent (Conditional)

```python
AGENT_SPEC = {
    "agent_id": "candidate_generator",
    "agent_type": "synthesis",
    "model_id": "DYNAMIC",
    "depends_on": ["sql_generator"],
    "input_keys": ["query_blueprint", "primary_sql", "DOMAIN_CONTEXT", "difficulty_classification"],
    "output_key": "sql_candidates",
    "condition": "confidence < 0.9 or difficulty >= MODERATE"
}
```

---

## G3: Candidate Voting Agent

```python
AGENT_SPEC = {
    "agent_id": "candidate_voter",
    "agent_type": "synthesis",
    "model_id": None,  # Code-based voting
    "depends_on": ["candidate_generator"],
    "input_keys": ["sql_candidates", "db_path"],
    "output_key": "voting_result"
}
```

**Implementation:**

```python
class CandidateVotingAgent(BaseAgent):
    """Executes candidates and votes on results."""

    agent_id = "candidate_voter"
    agent_type = "synthesis"
    model_id = None  # Pure code
    depends_on = ["candidate_generator"]

    async def execute(self, state: Dict[str, Any]) -> Dict[str, Any]:
        candidates = state.get("sql_candidates", [])
        db_path = state["db_path"]

        if not candidates:
            # Use primary SQL only
            primary = state.get("primary_sql", {})
            candidates = [{"sql": primary.get("sql"), "confidence": primary.get("confidence", 0.5)}]

        import sqlite3
        from collections import defaultdict

        results = []
        result_groups = defaultdict(list)

        for i, candidate in enumerate(candidates):
            sql = candidate.get("sql", "")
            try:
                conn = sqlite3.connect(db_path)
                cursor = conn.cursor()
                cursor.execute(sql)
                result = cursor.fetchall()
                conn.close()

                # Convert result to hashable
                result_key = str(result)
                results.append({
                    "index": i,
                    "sql": sql,
                    "result": result,
                    "success": True
                })
                result_groups[result_key].append(i)

            except Exception as e:
                results.append({
                    "index": i,
                    "sql": sql,
                    "error": str(e),
                    "success": False
                })

        # Find winning result (majority)
        if result_groups:
            winning_key = max(result_groups.keys(), key=lambda k: len(result_groups[k]))
            winning_indices = result_groups[winning_key]
            winning_sql = results[winning_indices[0]]["sql"]
            winning_result = results[winning_indices[0]]["result"]
            vote_count = len(winning_indices)
        else:
            # All failed - return first candidate
            winning_sql = candidates[0].get("sql", "")
            winning_result = None
            vote_count = 0

        return {"voting_result": {
            "winning_sql": winning_sql,
            "result_value": winning_result,
            "vote_count": vote_count,
            "total_candidates": len(candidates),
            "agreement_ratio": vote_count / max(len(candidates), 1),
            "all_results": results
        }}

    def validate_input(self, state: Dict[str, Any]) -> bool:
        return "db_path" in state

    def get_output_key(self) -> str:
        return "voting_result"
```

---

# PHASE 6 AGENTS: VALIDATION & REFINEMENT

## V1: Syntax Validator Agent

```python
AGENT_SPEC = {
    "agent_id": "syntax_validator",
    "agent_type": "validation",
    "model_id": None,  # Code execution
    "depends_on": ["candidate_voter"],
    "input_keys": ["voting_result", "db_path"],
    "output_key": "syntax_validation"
}
```

---

## V2: Execution Tester Agent

```python
AGENT_SPEC = {
    "agent_id": "execution_tester",
    "agent_type": "validation",
    "model_id": None,  # Code execution
    "depends_on": ["syntax_validator"],
    "input_keys": ["voting_result", "db_path"],
    "output_key": "execution_result"
}
```

---

## V3: Reasonableness Checker Agent

```python
AGENT_SPEC = {
    "agent_id": "reasonableness_checker",
    "agent_type": "validation",
    "model_id": "gpt-4o-mini",
    "depends_on": ["execution_tester"],
    "input_keys": ["question", "voting_result", "execution_result", "question_type", "DOMAIN_CONTEXT"],
    "output_key": "reasonableness_check"
}
```

---

## V4: Error Diagnostician Agent

```python
AGENT_SPEC = {
    "agent_id": "error_diagnostician",
    "agent_type": "validation",
    "model_id": "gpt-4o",
    "depends_on": ["execution_tester"],
    "input_keys": ["voting_result", "execution_result", "query_blueprint", "DOMAIN_CONTEXT"],
    "output_key": "error_diagnosis",
    "condition": "execution_failed"
}
```

---

## V5: SQL Refiner Agent

```python
AGENT_SPEC = {
    "agent_id": "sql_refiner",
    "agent_type": "validation",
    "model_id": "gpt-4o",
    "depends_on": ["error_diagnostician"],
    "input_keys": ["voting_result", "error_diagnosis", "refinement_iteration"],
    "output_key": "refined_sql",
    "condition": "needs_refinement",
    "max_iterations": 3
}
```

---

# ORCHESTRATOR DESIGN

## Main Orchestrator with LangGraph

```python
from typing import TypedDict, Annotated, Sequence
from langgraph.graph import StateGraph, END
from langgraph.prebuilt import ToolNode

class Text2SQLState(TypedDict):
    """Complete state for text-to-SQL pipeline."""

    # Input
    question: str
    evidence: str
    db_id: str
    db_path: str
    ontology_dir: str

    # Knowledge layer
    raw_schema: dict
    ontology: dict
    parsed_evidence: dict
    rag_examples: dict
    DOMAIN_CONTEXT: dict

    # Phase 1: Question
    tokens: dict
    numbers_dates: dict
    tagged_tokens: dict
    dependencies: dict
    question_type: dict
    extracted_entities: dict
    disambiguated_intent: dict

    # Phase 2: Schema
    table_mappings: dict
    column_mappings: dict
    relationships: dict
    schema_completeness: dict

    # Phase 3: Bridging
    resolved_values: dict
    calculations: dict
    join_path: dict

    # Phase 4: Planning
    query_blueprint: dict
    difficulty_classification: dict

    # Phase 5: Synthesis
    primary_sql: dict
    sql_candidates: list
    voting_result: dict

    # Phase 6: Validation
    syntax_validation: dict
    execution_result: dict
    reasonableness_check: dict
    error_diagnosis: dict
    refined_sql: dict
    refinement_iteration: int

    # Output
    final_sql: str
    final_result: any
    metadata: dict


def create_text2sql_graph() -> StateGraph:
    """Create the complete LangGraph for text-to-SQL."""

    graph = StateGraph(Text2SQLState)

    # Instantiate all agents
    agents = {
        # Knowledge agents
        "schema_retriever": SchemaRetrievalAgent(),
        "ontology_loader": OntologyLoadingAgent(),
        "evidence_parser": EvidenceParsingAgent(),
        "rag_retriever": RAGRetrievalAgent(),
        "context_compiler": DomainContextCompilerAgent(),

        # Phase 1 agents
        "tokenizer": TokenizationAgent(),
        "number_date_recognizer": NumberDateRecognitionAgent(),
        "pos_tagger": POSTaggingAgent(),
        "dependency_parser": DependencyParserAgent(),
        "question_classifier": QuestionClassifierAgent(),
        "entity_extractor": EntityExtractorAgent(),
        "intent_disambiguator": IntentDisambiguatorAgent(),

        # Phase 2 agents
        "table_identifier": TableIdentificationAgent(),
        "column_identifier": ColumnIdentificationAgent(),
        "relationship_discoverer": RelationshipDiscoveryAgent(),
        "completeness_checker": CompletenessCheckerAgent(),

        # Phase 3 agents
        "value_resolver": ValueResolverAgent(),
        "calculation_inferencer": CalculationInferencerAgent(),
        "join_optimizer": JoinOptimizerAgent(),

        # Phase 4 agents
        "blueprint_generator": BlueprintGeneratorAgent(),
        "difficulty_classifier": DifficultyClassifierAgent(),

        # Phase 5 agents
        "sql_generator": SQLGeneratorAgent(),
        "candidate_generator": CandidateGeneratorAgent(),
        "candidate_voter": CandidateVotingAgent(),

        # Phase 6 agents
        "syntax_validator": SyntaxValidatorAgent(),
        "execution_tester": ExecutionTesterAgent(),
        "reasonableness_checker": ReasonablenessCheckerAgent(),
        "error_diagnostician": ErrorDiagnosticianAgent(),
        "sql_refiner": SQLRefinerAgent(),
    }

    # Add nodes for each agent
    for agent_id, agent in agents.items():
        graph.add_node(agent_id, agent.execute)

    # Add conditional edges
    graph.add_node("check_ambiguity", check_ambiguity)
    graph.add_node("check_calculations", check_calculations)
    graph.add_node("check_confidence", check_confidence)
    graph.add_node("check_execution", check_execution)
    graph.add_node("check_refinement", check_refinement)
    graph.add_node("finalize", finalize_output)

    # Define edges - Knowledge Layer (parallel)
    graph.set_entry_point("schema_retriever")

    # Parallel knowledge retrieval
    graph.add_edge("schema_retriever", "ontology_loader")
    graph.add_edge("schema_retriever", "evidence_parser")
    graph.add_edge("schema_retriever", "rag_retriever")

    # Context compilation waits for all
    graph.add_edge("ontology_loader", "context_compiler")
    graph.add_edge("evidence_parser", "context_compiler")
    graph.add_edge("rag_retriever", "context_compiler")

    # Phase 1: Question Comprehension
    graph.add_edge("context_compiler", "tokenizer")
    graph.add_edge("tokenizer", "number_date_recognizer")
    graph.add_edge("tokenizer", "pos_tagger")
    graph.add_edge("pos_tagger", "dependency_parser")
    graph.add_edge("dependency_parser", "question_classifier")
    graph.add_edge("question_classifier", "entity_extractor")
    graph.add_edge("entity_extractor", "check_ambiguity")

    graph.add_conditional_edges(
        "check_ambiguity",
        lambda s: "disambiguate" if s.get("needs_disambiguation") else "continue",
        {
            "disambiguate": "intent_disambiguator",
            "continue": "table_identifier"
        }
    )
    graph.add_edge("intent_disambiguator", "table_identifier")

    # Phase 2: Schema Comprehension
    graph.add_edge("table_identifier", "column_identifier")
    graph.add_edge("column_identifier", "relationship_discoverer")
    graph.add_edge("relationship_discoverer", "completeness_checker")

    # Phase 3: Semantic Bridging
    graph.add_edge("completeness_checker", "value_resolver")
    graph.add_edge("value_resolver", "check_calculations")

    graph.add_conditional_edges(
        "check_calculations",
        lambda s: "calculate" if s.get("has_calculation_hints") else "optimize",
        {
            "calculate": "calculation_inferencer",
            "optimize": "join_optimizer"
        }
    )
    graph.add_edge("calculation_inferencer", "join_optimizer")

    # Phase 4: Query Planning
    graph.add_edge("join_optimizer", "blueprint_generator")
    graph.add_edge("blueprint_generator", "difficulty_classifier")

    # Phase 5: SQL Synthesis
    graph.add_edge("difficulty_classifier", "sql_generator")
    graph.add_edge("sql_generator", "check_confidence")

    graph.add_conditional_edges(
        "check_confidence",
        lambda s: "multi_candidate" if needs_candidates(s) else "validate",
        {
            "multi_candidate": "candidate_generator",
            "validate": "syntax_validator"
        }
    )
    graph.add_edge("candidate_generator", "candidate_voter")
    graph.add_edge("candidate_voter", "syntax_validator")

    # Phase 6: Validation
    graph.add_edge("syntax_validator", "execution_tester")
    graph.add_edge("execution_tester", "check_execution")

    graph.add_conditional_edges(
        "check_execution",
        lambda s: "diagnose" if execution_failed(s) else "reasonableness",
        {
            "diagnose": "error_diagnostician",
            "reasonableness": "reasonableness_checker"
        }
    )
    graph.add_edge("error_diagnostician", "sql_refiner")
    graph.add_edge("sql_refiner", "check_refinement")

    graph.add_conditional_edges(
        "check_refinement",
        lambda s: "retry" if should_retry(s) else "finalize",
        {
            "retry": "syntax_validator",
            "finalize": "finalize"
        }
    )

    graph.add_edge("reasonableness_checker", "finalize")
    graph.add_edge("finalize", END)

    return graph.compile()


# Helper functions for conditional edges
def check_ambiguity(state: Text2SQLState) -> Text2SQLState:
    """Check if disambiguation is needed."""
    entities = state.get("extracted_entities", {})
    # Check for low confidence mappings
    needs_disambiguation = any(
        e.get("confidence", 1.0) < 0.7
        for e in entities.get("entities", [])
    )
    state["needs_disambiguation"] = needs_disambiguation
    return state


def needs_candidates(state: Text2SQLState) -> bool:
    """Check if multi-candidate generation is needed."""
    primary = state.get("primary_sql", {})
    difficulty = state.get("difficulty_classification", {})

    return (
        primary.get("confidence", 0) < 0.9 or
        difficulty.get("difficulty") in ["MODERATE", "CHALLENGING"]
    )


def execution_failed(state: Text2SQLState) -> bool:
    """Check if SQL execution failed."""
    result = state.get("execution_result", {})
    return not result.get("success", False)


def should_retry(state: Text2SQLState) -> bool:
    """Check if refinement should continue."""
    iteration = state.get("refinement_iteration", 0)
    max_iterations = 3

    if iteration >= max_iterations:
        return False

    refined = state.get("refined_sql", {})
    return refined.get("confidence", 0) > 0.5


def finalize_output(state: Text2SQLState) -> Text2SQLState:
    """Finalize the output."""
    # Get the best SQL
    if state.get("refined_sql"):
        final_sql = state["refined_sql"].get("sql")
    elif state.get("voting_result"):
        final_sql = state["voting_result"].get("winning_sql")
    else:
        final_sql = state.get("primary_sql", {}).get("sql", "")

    state["final_sql"] = final_sql
    state["final_result"] = state.get("execution_result", {}).get("result")
    state["metadata"] = {
        "difficulty": state.get("difficulty_classification", {}).get("difficulty"),
        "model_used": state.get("primary_sql", {}).get("model_used"),
        "refinement_iterations": state.get("refinement_iteration", 0),
        "confidence": state.get("primary_sql", {}).get("confidence")
    }

    return state
```

---

# STATE MANAGEMENT

## State Schema (Pydantic)

```python
from pydantic import BaseModel, Field
from typing import Optional, List, Dict, Any
from enum import Enum

class Difficulty(str, Enum):
    SIMPLE = "SIMPLE"
    MODERATE = "MODERATE"
    CHALLENGING = "CHALLENGING"

class QuestionType(str, Enum):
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

class Token(BaseModel):
    text: str
    type: str
    original: str
    position: int

class Entity(BaseModel):
    text: str
    type: str  # primary, secondary, filter
    confidence: float

class TableMapping(BaseModel):
    entity: str
    table: str
    confidence: float
    match_type: str

class ColumnMapping(BaseModel):
    attribute: str
    column: str
    table: str
    confidence: float

class ValueResolution(BaseModel):
    natural_value: str
    database_value: str
    column: str
    confidence: float
    source: str

class SQLCandidate(BaseModel):
    sql: str
    approach_description: str
    confidence: float

class ExecutionResult(BaseModel):
    success: bool
    result: Optional[Any] = None
    error: Optional[str] = None
    row_count: Optional[int] = None

class Text2SQLInput(BaseModel):
    question: str
    evidence: Optional[str] = ""
    db_id: str
    db_path: str
    ontology_dir: str = "data/ontologies"

class Text2SQLOutput(BaseModel):
    final_sql: str
    final_result: Optional[Any] = None
    confidence: float
    difficulty: Difficulty
    model_used: str
    refinement_iterations: int
    metadata: Dict[str, Any]
```

---

# LANGGRAPH IMPLEMENTATION

## Main Entry Point

```python
from langchain_openai import ChatOpenAI
from langgraph.graph import StateGraph
import asyncio

class Text2SQLPipeline:
    """Main pipeline class for text-to-SQL conversion."""

    def __init__(
        self,
        vector_store=None,
        default_model: str = "gpt-4o-mini"
    ):
        self.vector_store = vector_store
        self.default_model = default_model
        self.graph = self._build_graph()

    def _build_graph(self) -> StateGraph:
        """Build and compile the LangGraph."""
        return create_text2sql_graph()

    async def run(
        self,
        question: str,
        db_id: str,
        db_path: str,
        evidence: str = "",
        ontology_dir: str = "data/ontologies"
    ) -> Text2SQLOutput:
        """
        Run the text-to-SQL pipeline.

        Args:
            question: Natural language question
            db_id: Database identifier
            db_path: Path to SQLite database
            evidence: Optional hints/evidence
            ontology_dir: Directory containing ontology files

        Returns:
            Text2SQLOutput with final SQL and metadata
        """

        initial_state = {
            "question": question,
            "evidence": evidence,
            "db_id": db_id,
            "db_path": db_path,
            "ontology_dir": ontology_dir,
            "refinement_iteration": 0
        }

        # Run the graph
        final_state = await self.graph.ainvoke(initial_state)

        return Text2SQLOutput(
            final_sql=final_state.get("final_sql", ""),
            final_result=final_state.get("final_result"),
            confidence=final_state.get("metadata", {}).get("confidence", 0),
            difficulty=final_state.get("metadata", {}).get("difficulty", "SIMPLE"),
            model_used=final_state.get("metadata", {}).get("model_used", ""),
            refinement_iterations=final_state.get("metadata", {}).get("refinement_iterations", 0),
            metadata=final_state.get("metadata", {})
        )

    def run_sync(self, **kwargs) -> Text2SQLOutput:
        """Synchronous wrapper for run()."""
        return asyncio.run(self.run(**kwargs))


# Usage example
async def main():
    pipeline = Text2SQLPipeline()

    result = await pipeline.run(
        question="How many customers have gold credit cards?",
        db_id="financial",
        db_path="data/dev_databases/financial/financial.sqlite",
        evidence="gold credit card refers to card.type = 'gold'"
    )

    print(f"SQL: {result.final_sql}")
    print(f"Result: {result.final_result}")
    print(f"Confidence: {result.confidence}")
    print(f"Difficulty: {result.difficulty}")
    print(f"Model: {result.model_used}")

if __name__ == "__main__":
    asyncio.run(main())
```

---

# MODEL SELECTION STRATEGY

## Complete Model Selection Matrix

| Agent ID | Default Model | Simple | Moderate | Challenging |
|----------|---------------|--------|----------|-------------|
| schema_retriever | None | None | None | None |
| ontology_loader | None | None | None | None |
| evidence_parser | gpt-4o-mini | gpt-4o-mini | gpt-4o-mini | gpt-4o-mini |
| rag_retriever | text-embedding-3-small | - | - | - |
| context_compiler | gpt-4o-mini | gpt-4o-mini | gpt-4o-mini | gpt-4o |
| tokenizer | gpt-4o-mini | gpt-4o-mini | gpt-4o-mini | gpt-4o-mini |
| number_date_recognizer | gpt-4o-mini | gpt-4o-mini | gpt-4o-mini | gpt-4o-mini |
| pos_tagger | gpt-4o-mini | gpt-4o-mini | gpt-4o-mini | gpt-4o-mini |
| dependency_parser | gpt-4o-mini | gpt-4o-mini | gpt-4o-mini | gpt-4o-mini |
| question_classifier | gpt-4o-mini | gpt-4o-mini | gpt-4o-mini | gpt-4o-mini |
| entity_extractor | gpt-4o-mini | gpt-4o-mini | gpt-4o-mini | gpt-4o |
| intent_disambiguator | gpt-4o | gpt-4o | gpt-4o | gpt-4.1 |
| table_identifier | gpt-4o-mini | gpt-4o-mini | gpt-4o-mini | gpt-4o |
| column_identifier | gpt-4o-mini | gpt-4o-mini | gpt-4o-mini | gpt-4o |
| relationship_discoverer | gpt-4o-mini | gpt-4o-mini | gpt-4o-mini | gpt-4o |
| completeness_checker | gpt-4o-mini | gpt-4o-mini | gpt-4o-mini | gpt-4o-mini |
| value_resolver | gpt-4o-mini | gpt-4o-mini | gpt-4o-mini | gpt-4o |
| calculation_inferencer | gpt-4o | gpt-4o | gpt-4o | gpt-4.1 |
| join_optimizer | gpt-4o-mini | gpt-4o-mini | gpt-4o-mini | gpt-4o |
| blueprint_generator | gpt-4o | gpt-4o | gpt-4o | gpt-4.1 |
| difficulty_classifier | gpt-4o-mini | gpt-4o-mini | gpt-4o-mini | gpt-4o-mini |
| sql_generator | DYNAMIC | gpt-4o-mini | gpt-4o | gpt-4.1 |
| candidate_generator | DYNAMIC | gpt-4o-mini | gpt-4o | gpt-4.1 |
| candidate_voter | None | None | None | None |
| syntax_validator | None | None | None | None |
| execution_tester | None | None | None | None |
| reasonableness_checker | gpt-4o-mini | gpt-4o-mini | gpt-4o-mini | gpt-4o |
| error_diagnostician | gpt-4o | gpt-4o | gpt-4o | gpt-4.1 |
| sql_refiner | gpt-4o | gpt-4o | gpt-4o | gpt-4.1 |

## Model Cost Estimation (per query)

| Difficulty | Estimated Tokens | Estimated Cost |
|------------|------------------|----------------|
| SIMPLE | ~5,000 | ~$0.01 |
| MODERATE | ~15,000 | ~$0.05 |
| CHALLENGING | ~30,000 | ~$0.15 |

---

# ERROR HANDLING & RECOVERY

## Error Handling Strategy

```python
from enum import Enum
from typing import Optional

class ErrorType(str, Enum):
    SCHEMA_ERROR = "SCHEMA_ERROR"
    SYNTAX_ERROR = "SYNTAX_ERROR"
    EXECUTION_ERROR = "EXECUTION_ERROR"
    SEMANTIC_ERROR = "SEMANTIC_ERROR"
    TIMEOUT_ERROR = "TIMEOUT_ERROR"
    MODEL_ERROR = "MODEL_ERROR"

class ErrorHandler:
    """Centralized error handling for the pipeline."""

    MAX_RETRIES = 3

    @staticmethod
    async def handle_agent_error(
        agent_id: str,
        error: Exception,
        state: dict,
        retry_count: int = 0
    ) -> dict:
        """Handle errors from individual agents."""

        error_info = {
            "agent_id": agent_id,
            "error_type": ErrorHandler._classify_error(error),
            "error_message": str(error),
            "retry_count": retry_count
        }

        if retry_count < ErrorHandler.MAX_RETRIES:
            # Log and retry
            print(f"Agent {agent_id} failed (attempt {retry_count + 1}): {error}")
            return {"should_retry": True, "error_info": error_info}

        # Max retries exceeded - add to state and continue
        state.setdefault("errors", []).append(error_info)
        return {"should_retry": False, "error_info": error_info}

    @staticmethod
    def _classify_error(error: Exception) -> ErrorType:
        """Classify error type for handling."""
        error_str = str(error).lower()

        if "no such table" in error_str or "no such column" in error_str:
            return ErrorType.SCHEMA_ERROR
        if "syntax error" in error_str:
            return ErrorType.SYNTAX_ERROR
        if "timeout" in error_str:
            return ErrorType.TIMEOUT_ERROR
        if "rate limit" in error_str or "api" in error_str:
            return ErrorType.MODEL_ERROR

        return ErrorType.EXECUTION_ERROR
```

---

# PERFORMANCE OPTIMIZATION

## Parallelization Strategy

```python
import asyncio
from typing import List, Callable

class ParallelExecutor:
    """Execute independent agents in parallel."""

    @staticmethod
    async def execute_parallel(
        agents: List[Callable],
        state: dict
    ) -> List[dict]:
        """Execute multiple agents concurrently."""

        tasks = [agent(state) for agent in agents]
        results = await asyncio.gather(*tasks, return_exceptions=True)

        return results

    @staticmethod
    def identify_parallel_groups(agents: dict) -> List[List[str]]:
        """Identify agents that can run in parallel."""

        # Group by dependency level
        levels = {}

        for agent_id, agent in agents.items():
            deps = agent.depends_on
            if not deps:
                level = 0
            else:
                level = max(levels.get(d, 0) for d in deps) + 1
            levels[agent_id] = level

        # Group by level
        groups = {}
        for agent_id, level in levels.items():
            groups.setdefault(level, []).append(agent_id)

        return [groups[l] for l in sorted(groups.keys())]
```

## Caching Strategy

```python
from functools import lru_cache
import hashlib
import json

class ResultCache:
    """Cache expensive operations."""

    def __init__(self, max_size: int = 1000):
        self.cache = {}
        self.max_size = max_size

    def get_key(self, agent_id: str, inputs: dict) -> str:
        """Generate cache key from agent ID and inputs."""
        input_str = json.dumps(inputs, sort_keys=True)
        return hashlib.md5(f"{agent_id}:{input_str}".encode()).hexdigest()

    def get(self, key: str) -> Optional[dict]:
        """Get cached result."""
        return self.cache.get(key)

    def set(self, key: str, value: dict) -> None:
        """Cache a result."""
        if len(self.cache) >= self.max_size:
            # Simple LRU: remove oldest entry
            oldest = next(iter(self.cache))
            del self.cache[oldest]
        self.cache[key] = value
```

---

# TESTING STRATEGY

## Unit Tests for Agents

```python
import pytest
from unittest.mock import AsyncMock, patch

class TestSchemaRetrievalAgent:
    """Unit tests for schema retrieval agent."""

    @pytest.fixture
    def agent(self):
        return SchemaRetrievalAgent()

    @pytest.fixture
    def sample_state(self, tmp_path):
        # Create a test database
        import sqlite3
        db_path = tmp_path / "test.sqlite"
        conn = sqlite3.connect(db_path)
        conn.execute("CREATE TABLE users (id INTEGER PRIMARY KEY, name TEXT)")
        conn.execute("INSERT INTO users VALUES (1, 'Alice'), (2, 'Bob')")
        conn.close()

        return {"db_path": str(db_path), "db_id": "test"}

    @pytest.mark.asyncio
    async def test_schema_retrieval(self, agent, sample_state):
        result = await agent.execute(sample_state)

        assert "raw_schema" in result
        assert len(result["raw_schema"]["tables"]) == 1
        assert result["raw_schema"]["tables"][0]["name"] == "users"

    def test_validate_input(self, agent):
        assert agent.validate_input({"db_path": "/path"}) == True
        assert agent.validate_input({}) == False


class TestSQLGeneratorAgent:
    """Unit tests for SQL generator agent."""

    @pytest.fixture
    def agent(self):
        return SQLGeneratorAgent()

    @pytest.mark.asyncio
    async def test_model_selection(self, agent):
        # Test that correct model is selected based on difficulty
        assert agent.MODEL_MAP["SIMPLE"] == "gpt-4o-mini"
        assert agent.MODEL_MAP["MODERATE"] == "gpt-4o"
        assert agent.MODEL_MAP["CHALLENGING"] == "gpt-4.1"
```

## Integration Tests

```python
class TestText2SQLPipeline:
    """Integration tests for full pipeline."""

    @pytest.fixture
    def pipeline(self):
        return Text2SQLPipeline()

    @pytest.mark.asyncio
    async def test_simple_query(self, pipeline, financial_db_path):
        result = await pipeline.run(
            question="How many accounts are there?",
            db_id="financial",
            db_path=financial_db_path,
            evidence=""
        )

        assert result.final_sql is not None
        assert "COUNT" in result.final_sql.upper()
        assert result.difficulty == "SIMPLE"

    @pytest.mark.asyncio
    async def test_with_evidence(self, pipeline, financial_db_path):
        result = await pipeline.run(
            question="List gold card holders",
            db_id="financial",
            db_path=financial_db_path,
            evidence="gold card refers to card.type = 'gold'"
        )

        assert "card.type = 'gold'" in result.final_sql
```

---

# APPENDIX A: PROJECT STRUCTURE

```
atomic_operation_experiment/
├── ATOMIC_TEXT2SQL_DECOMPOSITION.md    # Atomic operations spec
├── MULTI_AGENT_SYSTEM_PLAN.md          # This file
├── src/
│   ├── __init__.py
│   ├── pipeline.py                     # Main pipeline class
│   ├── state.py                        # State definitions
│   ├── agents/
│   │   ├── __init__.py
│   │   ├── base.py                     # Base agent class
│   │   ├── knowledge/
│   │   │   ├── __init__.py
│   │   │   ├── schema_retriever.py
│   │   │   ├── ontology_loader.py
│   │   │   ├── evidence_parser.py
│   │   │   ├── rag_retriever.py
│   │   │   └── context_compiler.py
│   │   ├── question/
│   │   │   ├── __init__.py
│   │   │   ├── tokenizer.py
│   │   │   ├── number_date.py
│   │   │   ├── pos_tagger.py
│   │   │   ├── dependency_parser.py
│   │   │   ├── question_classifier.py
│   │   │   ├── entity_extractor.py
│   │   │   └── intent_disambiguator.py
│   │   ├── schema/
│   │   │   ├── __init__.py
│   │   │   ├── table_identifier.py
│   │   │   ├── column_identifier.py
│   │   │   ├── relationship_discoverer.py
│   │   │   └── completeness_checker.py
│   │   ├── bridging/
│   │   │   ├── __init__.py
│   │   │   ├── value_resolver.py
│   │   │   ├── calculation_inferencer.py
│   │   │   └── join_optimizer.py
│   │   ├── planning/
│   │   │   ├── __init__.py
│   │   │   ├── blueprint_generator.py
│   │   │   └── difficulty_classifier.py
│   │   ├── synthesis/
│   │   │   ├── __init__.py
│   │   │   ├── sql_generator.py
│   │   │   ├── candidate_generator.py
│   │   │   └── candidate_voter.py
│   │   └── validation/
│   │       ├── __init__.py
│   │       ├── syntax_validator.py
│   │       ├── execution_tester.py
│   │       ├── reasonableness_checker.py
│   │       ├── error_diagnostician.py
│   │       └── sql_refiner.py
│   ├── utils/
│   │   ├── __init__.py
│   │   ├── cache.py
│   │   ├── error_handler.py
│   │   └── parallel.py
│   └── prompts/
│       ├── __init__.py
│       └── templates.py
├── tests/
│   ├── __init__.py
│   ├── unit/
│   │   └── test_agents.py
│   ├── integration/
│   │   └── test_pipeline.py
│   └── fixtures/
│       └── test_data.py
├── data/
│   └── ontologies/
│       └── financial_ontology.json
├── requirements.txt
├── pyproject.toml
└── README.md
```

---

# APPENDIX B: DEPENDENCIES

```txt
# requirements.txt

# Core
langchain>=0.2.0
langchain-openai>=0.2.0
langgraph>=0.2.0
openai>=1.40.0

# Vector store (optional)
chromadb>=0.4.0
faiss-cpu>=1.7.0

# Data validation
pydantic>=2.0.0

# Database
sqlite3  # Built-in

# Testing
pytest>=8.0.0
pytest-asyncio>=0.23.0
pytest-cov>=4.0.0

# Utilities
python-dotenv>=1.0.0
tenacity>=8.0.0  # Retry logic
structlog>=24.0.0  # Logging
```

---

*This document provides a complete implementation blueprint for a domain-agnostic, multi-agent text-to-SQL system. Each agent is designed to be independently testable, with dynamic model selection for cost optimization.*
