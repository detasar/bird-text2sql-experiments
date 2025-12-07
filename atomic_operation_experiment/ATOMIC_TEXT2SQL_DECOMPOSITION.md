# ATOMIC TEXT-TO-SQL EXECUTION BLUEPRINT

> **Version**: 3.0 - DOMAIN-AGNOSTIC ARCHITECTURE
> **Purpose**: Universal text-to-SQL system that works on ANY domain via external knowledge retrieval
> **Critical Design Principle**: ZERO hardcoded domain knowledge - all domain-specific information retrieved at runtime

---

# ARCHITECTURAL PHILOSOPHY

## The Domain Leakage Problem

**WRONG Approach (Domain Injection/Test Data Leakage):**
```python
# NEVER DO THIS - hardcodes domain knowledge
SYSTEM_PROMPT = """
Domain-specific compounds to recognize:
- "credit card", "gold card", "classic card"  # LEAKED!
- "loan status", "account balance"             # LEAKED!
"""
```

**CORRECT Approach (Domain-Agnostic with Runtime Retrieval):**
```python
# Correct - retrieves knowledge dynamically
domain_knowledge = await retrieve_domain_knowledge(db_id, question)
SYSTEM_PROMPT = f"""
Domain-specific compounds to recognize:
{domain_knowledge.compound_terms}  # Retrieved at runtime
"""
```

## Core Principles

1. **ZERO Hardcoded Domain Knowledge**: No database values, table names, business rules in code
2. **Runtime Knowledge Retrieval**: All domain info fetched from external sources per-query
3. **Schema-First Discovery**: Learn structure from database schema introspection
4. **Ontology-Driven Semantics**: Understand meaning from loaded ontology files
5. **RAG-Enhanced Patterns**: Learn from similar examples via retrieval
6. **Evidence-Guided**: Use provided hints as primary domain guidance

---

# TABLE OF CONTENTS

1. [Knowledge Sources Architecture](#knowledge-sources-architecture)
2. [Runtime Knowledge Retrieval Pipeline](#runtime-knowledge-retrieval-pipeline)
3. [Phase 1: Question Comprehension](#phase-1-question-comprehension)
4. [Phase 2: Schema Comprehension](#phase-2-schema-comprehension)
5. [Phase 3: Semantic Bridging](#phase-3-semantic-bridging)
6. [Phase 4: Query Planning](#phase-4-query-planning)
7. [Phase 5: SQL Synthesis](#phase-5-sql-synthesis)
8. [Phase 6: Validation & Refinement](#phase-6-validation--refinement)
9. [Error Catalog & Mitigation](#error-catalog--mitigation)
10. [Model Selection Strategy](#model-selection-strategy)

---

# KNOWLEDGE SOURCES ARCHITECTURE

## External Knowledge Sources (Loaded at Runtime)

### 1. Schema Introspection (Per-Database)
```json
{
  "source": "DATABASE_SCHEMA",
  "retrieval_method": "SQL introspection queries",
  "provides": [
    "table_names",
    "column_names_and_types",
    "primary_keys",
    "foreign_key_relationships",
    "sample_values_per_column",
    "column_statistics"
  ],
  "when_loaded": "On first query to a database",
  "cache_duration": "Per session or until schema changes"
}
```

### 2. Ontology Files (Per-Domain)
```json
{
  "source": "ONTOLOGY_FILE",
  "location": "data/ontologies/{db_id}_ontology.json",
  "provides": [
    "value_mappings (natural language → database values)",
    "column_semantic_meanings",
    "business_rules",
    "common_join_patterns",
    "domain_terminology"
  ],
  "when_loaded": "On first query to a database",
  "fallback_if_missing": "Use schema introspection + LLM inference"
}
```

### 3. RAG Example Store (Cross-Domain)
```json
{
  "source": "VECTOR_DATABASE",
  "provides": [
    "similar_question_sql_pairs",
    "domain_specific_patterns",
    "error_correction_examples"
  ],
  "retrieval_method": "Embedding similarity search",
  "index_content": "question + schema_fingerprint + sql"
}
```

### 4. Evidence/Hints (Per-Query)
```json
{
  "source": "QUERY_INPUT",
  "field": "evidence",
  "provides": [
    "direct_value_mappings",
    "column_references",
    "business_rule_hints",
    "disambiguation_guidance"
  ],
  "priority": "HIGHEST - always trust over inferred knowledge"
}
```

### 5. Knowledge Graph (Optional)
```json
{
  "source": "KNOWLEDGE_GRAPH",
  "provides": [
    "entity_relationships",
    "semantic_hierarchies",
    "cross-table_entity_mappings"
  ],
  "retrieval_method": "Graph traversal queries"
}
```

---

# RUNTIME KNOWLEDGE RETRIEVAL PIPELINE

## Knowledge Retrieval Agent

**AGENT_ID**: `knowledge_retriever`
**MODEL**: `gpt-4o-mini` (cost-efficient, sufficient for retrieval)
**PURPOSE**: Gather all domain knowledge before main processing begins

### Retrieval Sequence

```
[1. SCHEMA INTROSPECTION]
     ↓
[2. ONTOLOGY LOADING]
     ↓
[3. EVIDENCE PARSING]
     ↓
[4. RAG RETRIEVAL]
     ↓
[5. KNOWLEDGE COMPILATION]
     ↓
[DOMAIN_CONTEXT object ready for injection]
```

### 1.1 Schema Introspection Operation

**OPERATION_ID**: `retrieve_schema`
**MODEL**: None (direct database query)

**INPUT_DATA:**
```json
{
  "db_id": "string - database identifier",
  "db_path": "string - path to SQLite database"
}
```

**EXECUTION:**
```sql
-- Get all tables
SELECT name FROM sqlite_master WHERE type='table';

-- Get columns for each table
PRAGMA table_info({table_name});

-- Get foreign keys
PRAGMA foreign_key_list({table_name});

-- Get sample values (limit 5 distinct per column)
SELECT DISTINCT {column} FROM {table} LIMIT 5;
```

**OUTPUT_DATA:**
```json
{
  "tables": [
    {
      "name": "string",
      "columns": [
        {
          "name": "string",
          "type": "string",
          "nullable": "boolean",
          "primary_key": "boolean",
          "sample_values": ["array of sample values"]
        }
      ]
    }
  ],
  "foreign_keys": [
    {
      "from_table": "string",
      "from_column": "string",
      "to_table": "string",
      "to_column": "string"
    }
  ]
}
```

---

### 1.2 Ontology Loading Operation

**OPERATION_ID**: `load_ontology`
**MODEL**: None (file I/O)

**INPUT_DATA:**
```json
{
  "db_id": "string",
  "ontology_dir": "data/ontologies/"
}
```

**EXECUTION:**
```python
ontology_path = f"{ontology_dir}/{db_id}_ontology.json"
if os.path.exists(ontology_path):
    ontology = json.load(open(ontology_path))
else:
    ontology = {"status": "NOT_FOUND", "use_inference": True}
```

**OUTPUT_DATA:**
```json
{
  "status": "LOADED | NOT_FOUND",
  "value_mappings": {
    "{column_reference}": {
      "{natural_language_term}": "{database_value}"
    }
  },
  "column_meanings": {
    "{table}.{column}": "semantic description"
  },
  "join_patterns": [
    {
      "description": "pattern description",
      "tables": ["table1", "table2"],
      "condition": "table1.col = table2.col"
    }
  ],
  "business_rules": [
    "rule description"
  ]
}
```

---

### 1.3 Evidence Parsing Operation

**OPERATION_ID**: `parse_evidence`
**MODEL**: `gpt-4o-mini`

**INPUT_DATA:**
```json
{
  "evidence": "string - hints provided with the question",
  "schema": "object - from schema introspection"
}
```

**SYSTEM_PROMPT:**
```
You are an evidence parser for text-to-SQL. Extract structured knowledge from the provided hints.

Your task:
1. Identify explicit value mappings (e.g., "gold card refers to card.type = 'gold'")
2. Identify column references (e.g., "age refers to client.birth_date")
3. Identify calculation hints (e.g., "age = current_year - birth_year")
4. Identify business rules (e.g., "active accounts have status = 'A'")

Output structured JSON that can be used to guide SQL generation.
```

**USER_PROMPT:**
```
Parse the following evidence/hints:

Evidence: "{evidence}"

Available schema:
{schema_summary}

Return JSON with:
1. value_mappings: array of {natural_term, column, operator, value}
2. calculations: array of {description, formula}
3. column_hints: array of {term, likely_column}
4. business_rules: array of {rule, sql_implication}
```

**OUTPUT_DATA:**
```json
{
  "value_mappings": [
    {
      "natural_term": "string from question",
      "column": "table.column",
      "operator": "= | > | < | LIKE | IN",
      "value": "database value"
    }
  ],
  "calculations": [
    {
      "description": "what to calculate",
      "formula": "SQL expression"
    }
  ],
  "column_hints": [
    {
      "term": "natural language term",
      "likely_column": "table.column"
    }
  ],
  "business_rules": [
    {
      "rule": "rule description",
      "sql_implication": "SQL condition or pattern"
    }
  ]
}
```

---

### 1.4 RAG Retrieval Operation

**OPERATION_ID**: `retrieve_similar_examples`
**MODEL**: Embedding model + Vector DB

**INPUT_DATA:**
```json
{
  "question": "string - the natural language question",
  "db_id": "string - database identifier",
  "schema_fingerprint": "string - hash of schema structure",
  "top_k": 5
}
```

**EXECUTION:**
```python
# Generate embedding for question
question_embedding = embed(question)

# Search vector store with filters
results = vector_store.search(
    embedding=question_embedding,
    filter={"db_id": db_id},  # Same database preferred
    top_k=top_k
)

# Fallback: cross-database similar patterns
if len(results) < top_k:
    cross_db_results = vector_store.search(
        embedding=question_embedding,
        top_k=top_k - len(results)
    )
    results.extend(cross_db_results)
```

**OUTPUT_DATA:**
```json
{
  "examples": [
    {
      "question": "similar question",
      "sql": "corresponding SQL",
      "db_id": "source database",
      "similarity_score": 0.95,
      "same_domain": true
    }
  ],
  "patterns_identified": [
    "COUNT with WHERE",
    "JOIN pattern",
    "Date filtering"
  ]
}
```

---

### 1.5 Knowledge Compilation Operation

**OPERATION_ID**: `compile_domain_context`
**MODEL**: `gpt-4o-mini`

**INPUT_DATA:**
```json
{
  "schema": "from schema introspection",
  "ontology": "from ontology loading",
  "evidence_parsed": "from evidence parsing",
  "rag_examples": "from RAG retrieval"
}
```

**SYSTEM_PROMPT:**
```
You are a knowledge compiler. Merge multiple knowledge sources into a unified domain context.

Priority order (highest to lowest):
1. Evidence - direct hints from the question, always trust
2. Ontology - curated domain knowledge
3. RAG examples - patterns from similar queries
4. Schema inference - derived from database structure

Resolve conflicts by preferring higher priority sources.
Output a unified context object for query processing.
```

**USER_PROMPT:**
```
Compile domain knowledge from these sources:

Schema: {schema}
Ontology: {ontology}
Parsed Evidence: {evidence_parsed}
RAG Examples: {rag_examples}

Return unified DOMAIN_CONTEXT with:
1. tables: relevant tables with semantic descriptions
2. columns: columns with meanings and value mappings
3. relationships: how tables connect
4. value_dictionary: natural language → database value mappings
5. compound_terms: multi-word domain terms to recognize
6. patterns: SQL patterns from similar examples
```

**OUTPUT_DATA:**
```json
{
  "DOMAIN_CONTEXT": {
    "tables": {
      "{table_name}": {
        "description": "semantic meaning",
        "key_columns": ["list"],
        "typical_role": "entity | junction | lookup"
      }
    },
    "columns": {
      "{table}.{column}": {
        "meaning": "semantic description",
        "value_mapping": {
          "{natural_term}": "{db_value}"
        },
        "data_type": "type",
        "sample_values": ["samples"]
      }
    },
    "relationships": [
      {
        "from": "table.column",
        "to": "table.column",
        "type": "one-to-many | many-to-many",
        "description": "semantic meaning"
      }
    ],
    "value_dictionary": {
      "{any_natural_term}": {
        "column": "table.column",
        "value": "db_value",
        "source": "evidence | ontology | rag | inferred"
      }
    },
    "compound_terms": [
      "multi word terms to keep together"
    ],
    "sql_patterns": [
      {
        "pattern": "description",
        "template": "SQL template",
        "when_to_use": "condition"
      }
    ]
  }
}
```

---

# PHASE 1: QUESTION COMPREHENSION

> **All operations in this phase are DOMAIN-AGNOSTIC**
> **Domain knowledge is INJECTED via {DOMAIN_CONTEXT}**

## 1.1 LEXICAL PROCESSING

### 1.1.1 Tokenization & Normalization

**OPERATION_ID**: `tokenize_question`
**MODEL**: `gpt-4o-mini`
**PHASE**: Question Comprehension
**DEPENDS_ON**: `compile_domain_context`

**INPUT_DATA:**
```json
{
  "question": "string - Natural language question",
  "evidence": "string - Optional hints",
  "DOMAIN_CONTEXT": "object - compiled domain knowledge"
}
```

**INPUT_FORMAT:** JSON with question, evidence, and DOMAIN_CONTEXT

**SYSTEM_PROMPT:**
```
You are a lexical analyzer for text-to-SQL conversion. Your task is to tokenize and normalize the input question.

Rules:
1. Split into individual tokens (words, numbers, punctuation)
2. Identify compound terms that should stay together
3. Preserve original case for proper nouns and values
4. Normalize whitespace
5. Tag each token with its type: WORD, NUMBER, DATE, PUNCTUATION, COMPOUND

IMPORTANT: Use the provided domain compound terms - do NOT assume any domain knowledge.

Domain compound terms to recognize (from DOMAIN_CONTEXT):
{DOMAIN_CONTEXT.compound_terms}

If a term matches a known compound from the domain context, tag it as COMPOUND.
If unsure whether something is a compound, keep it separate.
```

**USER_PROMPT:**
```
Tokenize and normalize this question:

Question: "{question}"
Evidence: "{evidence}"

Domain compound terms: {DOMAIN_CONTEXT.compound_terms}

Return JSON with:
1. tokens: array of {text, type, original, position}
2. compounds: array of identified compound terms (only from domain context)
3. normalized_question: cleaned question string
```

**EXPECTED_OUTPUT:**
```json
{
  "tokens": [
    {"text": "token_text", "type": "WORD|NUMBER|COMPOUND|...", "original": "Original", "position": 0}
  ],
  "compounds": ["identified compound terms"],
  "normalized_question": "cleaned question string"
}
```

**OUTPUT_FORMAT:** JSON object with tokens array, compounds array, normalized string

**ERROR_MITIGATION:**
- If DOMAIN_CONTEXT.compound_terms is empty, rely on basic linguistic patterns
- Always preserve original case for value matching later
- UTF-8 handling for international characters

---

### 1.1.2 Number & Date Recognition

**OPERATION_ID**: `recognize_numbers_dates`
**MODEL**: `gpt-4o-mini`
**PHASE**: Question Comprehension
**DEPENDS_ON**: `tokenize_question`

**INPUT_DATA:**
```json
{
  "tokens": "array - from tokenization",
  "question": "string - original question",
  "DOMAIN_CONTEXT": "object - for date format hints"
}
```

**SYSTEM_PROMPT:**
```
You are a numeric and temporal expression recognizer. Identify all numbers, dates, and quantities.

Recognition patterns (universal, not domain-specific):
1. Integers: 1, 42, 1000, 50000
2. Decimals: 3.14, 0.5, 100.00
3. Percentages: 50%, 0.5%
4. Currency: $100, 100EUR (but don't assume currency without symbol)
5. Dates - Absolute: 1995, January 1995, 1995-01-15
6. Dates - Relative: yesterday, last month, past year
7. Dates - Partial: in 1995, during March, before 2000
8. Ordinals: first, second, top 10, 1st
9. Ranges: between X and Y, from X to Y, over X, under X

Output standardized formats:
- Dates: ISO 8601 (YYYY-MM-DD) or partial (YYYY, YYYY-MM)
- Numbers: numeric type (integer/float)
- Ranges: {min, max, inclusive}

Use DOMAIN_CONTEXT for any date format conventions specific to the database.
```

**USER_PROMPT:**
```
Identify numeric and temporal expressions:

Question: "{question}"
Tokens: {tokens}

Domain date format hints: {DOMAIN_CONTEXT.date_format_hints}

Return JSON with:
1. numbers: array of {value, type, original_text, position, context}
2. dates: array of {value, format, original_text, position, is_partial, is_relative}
3. ranges: array of {type, min, max, inclusive, original_text}
```

**EXPECTED_OUTPUT:**
```json
{
  "numbers": [
    {
      "value": "numeric value",
      "type": "integer|float|percentage",
      "original_text": "original",
      "position": 0,
      "context": "contextual_hint"
    }
  ],
  "dates": [
    {
      "value": "ISO format",
      "format": "detected format",
      "original_text": "original",
      "is_partial": true,
      "is_relative": false
    }
  ],
  "ranges": [
    {
      "type": "numeric|temporal",
      "min": "value",
      "max": "value or null",
      "inclusive": true,
      "original_text": "original"
    }
  ]
}
```

**ERROR_MITIGATION:**
- "1995" alone could be year or ID - use column type from DOMAIN_CONTEXT
- "over X" means >, "at least X" means >=
- For ambiguous formats, check DOMAIN_CONTEXT.date_format_hints

---

## 1.2 SYNTACTIC ANALYSIS

### 1.2.1 Part-of-Speech Tagging

**OPERATION_ID**: `pos_tagging`
**MODEL**: `gpt-4o-mini`
**PHASE**: Question Comprehension
**DEPENDS_ON**: `tokenize_question`

**INPUT_DATA:**
```json
{
  "tokens": "array - from tokenization",
  "normalized_question": "string"
}
```

**SYSTEM_PROMPT:**
```
You are a part-of-speech tagger for database query questions. Tag each token with its grammatical role.

POS Tags (universal, domain-agnostic):
- NOUN: entities, objects
- VERB: actions (find, show, list, calculate, count, have, get)
- ADJ: attributes, properties (active, highest, average, total)
- ADV: modifiers (only, also, never, most, least)
- NUM: quantities (5, hundred, many, few)
- PREP: relationships (in, of, with, from, to, by, for)
- CONJ: connectors (and, or, but)
- DET: determiners (the, a, all, some, each, every)
- PRON: pronouns (who, which, that, what)
- WH: question words (what, where, when, how, why, which)
- AUX: auxiliaries (is, are, do, does, have, has)

SQL-relevant pattern indicators (universal):
- "how many" → COUNT indicator
- "how much" → SUM indicator
- "the highest" → MAX indicator
- "for each" → GROUP BY indicator
- "where/in which" → WHERE indicator
```

**USER_PROMPT:**
```
Tag parts of speech for:

Tokens: {tokens}
Question: "{normalized_question}"

Return JSON array of {token, pos, lemma, sql_relevance}
sql_relevance: SELECT|WHERE|JOIN|GROUP|ORDER|AGG|NONE
```

**EXPECTED_OUTPUT:**
```json
{
  "tagged_tokens": [
    {"token": "word", "pos": "NOUN", "lemma": "word", "sql_relevance": "SELECT"}
  ],
  "sql_pattern_hints": {
    "aggregation": "COUNT|SUM|AVG|MAX|MIN|NONE",
    "has_filter": true,
    "has_join_indicator": false,
    "has_grouping": false,
    "has_ordering": false
  }
}
```

---

### 1.2.2 Dependency Parsing

**OPERATION_ID**: `dependency_parse`
**MODEL**: `gpt-4o-mini`
**PHASE**: Question Comprehension
**DEPENDS_ON**: `pos_tagging`

**INPUT_DATA:**
```json
{
  "tagged_tokens": "array - from POS tagging",
  "normalized_question": "string"
}
```

**SYSTEM_PROMPT:**
```
You are a dependency parser for SQL-oriented questions. Build a dependency tree showing grammatical relationships.

Dependency relations (universal):
- nsubj: nominal subject (who/what does the action)
- dobj: direct object (what is acted upon)
- amod: adjectival modifier (adjective modifying noun)
- nmod: nominal modifier (noun modifying noun via preposition)
- prep: prepositional relation
- pobj: object of preposition
- det: determiner
- compound: compound word relation
- root: main verb/predicate

SQL-mapping heuristics (universal, not domain-specific):
- nsubj often → SELECT target or aggregation subject
- dobj often → related entity (may need JOIN)
- nmod/prep+pobj often → WHERE conditions
- amod often → column filters
```

**USER_PROMPT:**
```
Parse dependencies for:

Tagged tokens: {tagged_tokens}
Question: "{normalized_question}"

Return JSON with:
1. dependencies: array of {governor, dependent, relation}
2. root: the root word
3. sql_mapping_hints: suggested SQL clause mappings (without domain assumptions)
```

**EXPECTED_OUTPUT:**
```json
{
  "dependencies": [
    {"governor": "word1", "dependent": "word2", "relation": "nsubj"}
  ],
  "root": "main_verb",
  "sql_mapping_hints": {
    "subject_entity": "extracted subject",
    "object_entity": "extracted object or null",
    "relationship_verb": "verb connecting them",
    "modifiers": ["extracted modifiers"],
    "aggregation_hint": "COUNT|SUM|...|NONE"
  }
}
```

---

## 1.3 SEMANTIC ANALYSIS

### 1.3.1 Question Type Classification

**OPERATION_ID**: `classify_question_type`
**MODEL**: `gpt-4o-mini`
**PHASE**: Question Comprehension
**DEPENDS_ON**: `dependency_parse`

**INPUT_DATA:**
```json
{
  "normalized_question": "string",
  "tagged_tokens": "array",
  "dependencies": "object"
}
```

**SYSTEM_PROMPT:**
```
You are a question classifier for text-to-SQL. Classify the question type and expected result format.

Question Types (universal):
1. COUNT_QUERY: "how many", "count of", "number of" → integer
2. SUM_QUERY: "total", "sum of", "how much" → numeric sum
3. AVG_QUERY: "average", "mean" → numeric average
4. MAX_QUERY: "highest", "maximum", "most", "largest", "top" → max
5. MIN_QUERY: "lowest", "minimum", "least", "smallest" → min
6. LIST_QUERY: "list", "show", "find", "what are" → multiple rows
7. SINGLE_QUERY: "what is the", "who is" → single row
8. BOOLEAN_QUERY: "is there", "are there", "does" → yes/no
9. COMPARE_QUERY: "compare", "difference", "more than" → comparison
10. RATIO_QUERY: "percentage", "ratio", "proportion" → ratio

Result Cardinality:
- SCALAR: single value
- SINGLE_ROW: one row
- MULTI_ROW: multiple rows
- BOOLEAN: true/false
```

**USER_PROMPT:**
```
Classify this question:

Question: "{normalized_question}"
Tagged tokens: {tagged_tokens}
Dependencies: {dependencies}

Return JSON with:
1. question_type: primary type
2. result_cardinality: SCALAR|SINGLE_ROW|MULTI_ROW|BOOLEAN
3. aggregation_scope: GLOBAL|GROUPED|NONE
4. expected_output_description: what data should be returned
5. confidence: 0.0-1.0
```

**EXPECTED_OUTPUT:**
```json
{
  "question_type": "COUNT_QUERY",
  "secondary_types": [],
  "result_cardinality": "SCALAR",
  "aggregation_scope": "GLOBAL",
  "expected_output_description": "count of matching entities",
  "sql_template_hint": "SELECT COUNT(*) FROM ... WHERE ...",
  "confidence": 0.95
}
```

---

### 1.3.2 Entity & Attribute Extraction

**OPERATION_ID**: `extract_entities`
**MODEL**: `gpt-4o-mini`
**PHASE**: Question Comprehension
**DEPENDS_ON**: `classify_question_type`

**INPUT_DATA:**
```json
{
  "normalized_question": "string",
  "tagged_tokens": "array",
  "dependencies": "object",
  "question_type": "string"
}
```

**SYSTEM_PROMPT:**
```
You are an entity extractor for text-to-SQL. Extract entities and attributes mentioned.

Extract WITHOUT making domain assumptions:
1. Entities: nouns that likely map to tables (people, things, concepts)
2. Attributes: properties of entities (adjectives, descriptors)
3. Values: specific values mentioned (numbers, quoted strings, proper nouns)
4. Relationships: how entities relate to each other

DO NOT assume which tables or columns these map to.
That mapping happens later using DOMAIN_CONTEXT.
```

**USER_PROMPT:**
```
Extract entities and attributes:

Question: "{normalized_question}"
Tagged tokens: {tagged_tokens}
Dependencies: {dependencies}
Question type: {question_type}

Return JSON with:
1. entities: array of {text, type: primary|secondary|filter, confidence}
2. attributes: array of {text, entity_ref, type: filter|select|group}
3. values: array of {text, likely_type: string|number|date}
4. relationships: array of {entity1, entity2, relationship_type}
```

**EXPECTED_OUTPUT:**
```json
{
  "entities": [
    {"text": "customers", "type": "primary", "confidence": 0.9},
    {"text": "cards", "type": "secondary", "confidence": 0.8}
  ],
  "attributes": [
    {"text": "gold", "entity_ref": "cards", "type": "filter"},
    {"text": "prague region", "entity_ref": "location", "type": "filter"}
  ],
  "values": [
    {"text": "gold", "likely_type": "string"},
    {"text": "prague", "likely_type": "string"}
  ],
  "relationships": [
    {"entity1": "customers", "entity2": "cards", "relationship_type": "possession"}
  ]
}
```

---

### 1.3.3 Intent Disambiguation

**OPERATION_ID**: `disambiguate_intent`
**MODEL**: `gpt-4o` (higher capability for ambiguous cases)
**PHASE**: Question Comprehension
**DEPENDS_ON**: `extract_entities`
**CONDITION**: Only when ambiguity detected

**INPUT_DATA:**
```json
{
  "question": "string",
  "evidence": "string",
  "extracted_entities": "object",
  "question_type": "string",
  "DOMAIN_CONTEXT": "object"
}
```

**SYSTEM_PROMPT:**
```
You are an intent disambiguator for text-to-SQL. Resolve ambiguities in question interpretation.

Use DOMAIN_CONTEXT to resolve:
1. Ambiguous entity references (which table?)
2. Ambiguous attribute references (which column?)
3. Ambiguous value references (what value mapping?)
4. Ambiguous relationships (how do entities connect?)

Priority for disambiguation:
1. EVIDENCE - if provided, trust it completely
2. DOMAIN_CONTEXT.value_dictionary - explicit mappings
3. DOMAIN_CONTEXT.columns - semantic meanings
4. Inference from context
```

**USER_PROMPT:**
```
Disambiguate this question's intent:

Question: "{question}"
Evidence: "{evidence}"
Extracted entities: {extracted_entities}
Question type: {question_type}

DOMAIN_CONTEXT:
- Tables: {DOMAIN_CONTEXT.tables}
- Columns: {DOMAIN_CONTEXT.columns}
- Value dictionary: {DOMAIN_CONTEXT.value_dictionary}

Identify ambiguities and resolve them:
1. ambiguities: array of {type, text, options}
2. resolutions: array of {ambiguity_ref, chosen_option, confidence, source}
3. final_interpretation: clear, unambiguous interpretation
```

**EXPECTED_OUTPUT:**
```json
{
  "ambiguities_found": [
    {
      "type": "entity_mapping",
      "text": "customers",
      "options": ["client table", "account table"]
    }
  ],
  "resolutions": [
    {
      "ambiguity_ref": 0,
      "chosen_option": "client table",
      "confidence": 0.95,
      "source": "DOMAIN_CONTEXT.tables"
    }
  ],
  "final_interpretation": "Count clients who have cards with type='gold' in Prague region"
}
```

---

# PHASE 2: SCHEMA COMPREHENSION

## 2.1 SCHEMA ANALYSIS

### 2.1.1 Table Identification

**OPERATION_ID**: `identify_tables`
**MODEL**: `gpt-4o-mini`
**PHASE**: Schema Comprehension
**DEPENDS_ON**: `extract_entities`, `compile_domain_context`

**INPUT_DATA:**
```json
{
  "extracted_entities": "object - from entity extraction",
  "DOMAIN_CONTEXT": "object - compiled knowledge"
}
```

**SYSTEM_PROMPT:**
```
You are a schema mapper. Map extracted entities to actual database tables.

Use DOMAIN_CONTEXT.tables to find matches:
1. Exact name matches
2. Semantic matches (via table descriptions)
3. Plural/singular variations
4. Abbreviation expansions

For each entity, identify:
- Primary table: where the entity is directly stored
- Related tables: tables that might be needed for JOINs
- Junction tables: many-to-many relationship tables

DO NOT guess table names - only use tables from DOMAIN_CONTEXT.
```

**USER_PROMPT:**
```
Map entities to tables:

Extracted entities: {extracted_entities}

Available tables from DOMAIN_CONTEXT:
{DOMAIN_CONTEXT.tables}

Return JSON with:
1. mappings: array of {entity, table, confidence, match_type}
2. primary_tables: tables directly needed
3. related_tables: tables that might be needed for JOINs
4. unmapped_entities: entities that couldn't be mapped (need inference)
```

**EXPECTED_OUTPUT:**
```json
{
  "mappings": [
    {
      "entity": "customers",
      "table": "client",
      "confidence": 0.95,
      "match_type": "semantic",
      "reason": "DOMAIN_CONTEXT.tables.client.description matches"
    }
  ],
  "primary_tables": ["client"],
  "related_tables": ["account", "card"],
  "unmapped_entities": []
}
```

---

### 2.1.2 Column Identification

**OPERATION_ID**: `identify_columns`
**MODEL**: `gpt-4o-mini`
**PHASE**: Schema Comprehension
**DEPENDS_ON**: `identify_tables`

**INPUT_DATA:**
```json
{
  "extracted_attributes": "array - from entity extraction",
  "extracted_values": "array - from entity extraction",
  "mapped_tables": "array - from table identification",
  "DOMAIN_CONTEXT": "object"
}
```

**SYSTEM_PROMPT:**
```
You are a column mapper. Map extracted attributes and values to database columns.

Use DOMAIN_CONTEXT.columns for mapping:
1. Check column semantic meanings
2. Check value_mapping entries
3. Check sample_values for matches
4. Check column names for matches

For values, also check DOMAIN_CONTEXT.value_dictionary for mappings.

DO NOT assume column names - only use columns from DOMAIN_CONTEXT.
```

**USER_PROMPT:**
```
Map attributes and values to columns:

Attributes: {extracted_attributes}
Values: {extracted_values}
Tables identified: {mapped_tables}

DOMAIN_CONTEXT columns for these tables:
{DOMAIN_CONTEXT.columns filtered by mapped_tables}

DOMAIN_CONTEXT value dictionary:
{DOMAIN_CONTEXT.value_dictionary}

Return JSON with:
1. attribute_mappings: array of {attribute, column, table, confidence}
2. value_mappings: array of {value, column, mapped_value, mapping_source}
3. unmapped: items that couldn't be mapped
```

**EXPECTED_OUTPUT:**
```json
{
  "attribute_mappings": [
    {
      "attribute": "gold",
      "column": "type",
      "table": "card",
      "confidence": 0.98,
      "mapping_source": "DOMAIN_CONTEXT.value_dictionary"
    }
  ],
  "value_mappings": [
    {
      "natural_value": "gold",
      "column": "card.type",
      "database_value": "gold",
      "mapping_source": "evidence"
    }
  ],
  "unmapped": []
}
```

---

### 2.1.3 Relationship Discovery

**OPERATION_ID**: `discover_relationships`
**MODEL**: `gpt-4o-mini`
**PHASE**: Schema Comprehension
**DEPENDS_ON**: `identify_columns`

**INPUT_DATA:**
```json
{
  "mapped_tables": "array",
  "DOMAIN_CONTEXT": "object"
}
```

**SYSTEM_PROMPT:**
```
You are a relationship analyzer. Discover how tables connect.

Use multiple sources:
1. DOMAIN_CONTEXT.relationships - explicit relationships
2. DOMAIN_CONTEXT (from schema) foreign_keys - FK constraints
3. DOMAIN_CONTEXT.join_patterns - known patterns

For each pair of needed tables, identify:
- Direct relationship (FK exists)
- Indirect relationship (through junction table)
- No relationship (tables don't connect)

Output JOIN conditions needed.
```

**USER_PROMPT:**
```
Discover relationships between tables:

Tables needed: {mapped_tables}

DOMAIN_CONTEXT relationships:
{DOMAIN_CONTEXT.relationships}

DOMAIN_CONTEXT join_patterns:
{DOMAIN_CONTEXT.sql_patterns where type='join'}

Return JSON with:
1. direct_relationships: array of {from_table, to_table, join_condition}
2. indirect_relationships: array of {from_table, to_table, via_table, conditions}
3. join_path: ordered sequence of JOINs needed
```

**EXPECTED_OUTPUT:**
```json
{
  "direct_relationships": [
    {
      "from_table": "account",
      "to_table": "client",
      "join_condition": "account.district_id = client.district_id",
      "relationship_type": "many-to-one"
    }
  ],
  "indirect_relationships": [
    {
      "from_table": "client",
      "to_table": "card",
      "via_tables": ["disp", "card"],
      "join_conditions": [
        "client.client_id = disp.client_id",
        "disp.disp_id = card.disp_id"
      ]
    }
  ],
  "join_path": [
    {"type": "JOIN", "table": "disp", "on": "client.client_id = disp.client_id"},
    {"type": "JOIN", "table": "card", "on": "disp.disp_id = card.disp_id"}
  ]
}
```

---

## 2.2 SCHEMA VALIDATION

### 2.2.1 Schema Completeness Check

**OPERATION_ID**: `check_schema_completeness`
**MODEL**: `gpt-4o-mini`
**PHASE**: Schema Comprehension
**DEPENDS_ON**: `discover_relationships`

**INPUT_DATA:**
```json
{
  "question_analysis": "object - from Phase 1",
  "table_mappings": "object",
  "column_mappings": "object",
  "relationships": "object"
}
```

**SYSTEM_PROMPT:**
```
You are a completeness checker. Verify all question requirements are mapped to schema elements.

Check:
1. All entities mapped to tables
2. All attributes mapped to columns
3. All values have mappings or are literals
4. All relationships have join paths
5. All aggregations have target columns
6. All filters have column + value pairs

Report any gaps that would prevent SQL generation.
```

**USER_PROMPT:**
```
Check schema mapping completeness:

Question analysis: {question_analysis}
Table mappings: {table_mappings}
Column mappings: {column_mappings}
Relationships: {relationships}

Return JSON with:
1. is_complete: boolean
2. mapped_requirements: list of satisfied mappings
3. gaps: list of {requirement, type, suggestion}
4. confidence: overall mapping confidence
```

**EXPECTED_OUTPUT:**
```json
{
  "is_complete": true,
  "mapped_requirements": [
    {"requirement": "count customers", "mapping": "COUNT(*) FROM client"},
    {"requirement": "with gold cards", "mapping": "card.type = 'gold'"},
    {"requirement": "in Prague", "mapping": "district.A3 = 'Prague'"}
  ],
  "gaps": [],
  "confidence": 0.92
}
```

---

# PHASE 3: SEMANTIC BRIDGING

## 3.1 VALUE RESOLUTION

### 3.1.1 Value Lookup & Mapping

**OPERATION_ID**: `resolve_values`
**MODEL**: `gpt-4o-mini`
**PHASE**: Semantic Bridging
**DEPENDS_ON**: `check_schema_completeness`

**INPUT_DATA:**
```json
{
  "extracted_values": "array",
  "column_mappings": "object",
  "DOMAIN_CONTEXT": "object"
}
```

**SYSTEM_PROMPT:**
```
You are a value resolver. Convert natural language values to exact database values.

Resolution priority:
1. EVIDENCE - direct mappings provided with question
2. DOMAIN_CONTEXT.value_dictionary - curated mappings
3. DOMAIN_CONTEXT.columns.{col}.sample_values - exact matches
4. Case variations - try different cases
5. LIKE patterns - for partial matches

IMPORTANT:
- Database values may be in different language/format than question
- Database values are CASE-SENSITIVE in SQLite by default
- Use exact values from DOMAIN_CONTEXT, don't guess
```

**USER_PROMPT:**
```
Resolve values to database format:

Values to resolve: {extracted_values}
Column mappings: {column_mappings}

DOMAIN_CONTEXT.value_dictionary:
{DOMAIN_CONTEXT.value_dictionary}

DOMAIN_CONTEXT column sample values:
{relevant sample_values from DOMAIN_CONTEXT.columns}

Return JSON with:
1. resolved: array of {natural_value, database_value, column, confidence, source}
2. unresolved: array of {value, attempted_columns, reason}
3. case_sensitive_warnings: columns where case matters
```

**EXPECTED_OUTPUT:**
```json
{
  "resolved": [
    {
      "natural_value": "gold",
      "database_value": "gold",
      "column": "card.type",
      "confidence": 1.0,
      "source": "evidence"
    }
  ],
  "unresolved": [],
  "case_sensitive_warnings": []
}
```

---

### 3.1.2 Calculation Inference

**OPERATION_ID**: `infer_calculations`
**MODEL**: `gpt-4o`
**PHASE**: Semantic Bridging
**DEPENDS_ON**: `resolve_values`
**CONDITION**: When evidence contains calculation hints

**INPUT_DATA:**
```json
{
  "question_analysis": "object",
  "column_mappings": "object",
  "evidence_calculations": "array - from evidence parsing",
  "DOMAIN_CONTEXT": "object"
}
```

**SYSTEM_PROMPT:**
```
You are a calculation inferencer. Derive SQL expressions for requested calculations.

Handle:
1. Explicit calculations from evidence (e.g., "age = current_year - birth_year")
2. Implicit calculations (e.g., "percentage" implies division * 100)
3. Date calculations (e.g., "months since" implies DATEDIFF)
4. Aggregation expressions (e.g., "average per customer")

Use DOMAIN_CONTEXT for:
- Column data types (to choose appropriate functions)
- Date formats
- Business rules that affect calculations
```

**USER_PROMPT:**
```
Infer calculations needed:

Question analysis: {question_analysis}
Column mappings: {column_mappings}
Evidence calculations: {evidence_calculations}
DOMAIN_CONTEXT date formats: {DOMAIN_CONTEXT.date_formats}

Return JSON with:
1. calculations: array of {description, sql_expression, columns_used}
2. column_derivations: columns that need to be calculated
```

**EXPECTED_OUTPUT:**
```json
{
  "calculations": [
    {
      "description": "calculate age from birth date",
      "sql_expression": "strftime('%Y', 'now') - strftime('%Y', client.birth_date)",
      "columns_used": ["client.birth_date"],
      "result_type": "integer"
    }
  ],
  "column_derivations": [
    {
      "alias": "age",
      "expression": "strftime('%Y', 'now') - strftime('%Y', client.birth_date)"
    }
  ]
}
```

---

## 3.2 JOIN PATH OPTIMIZATION

### 3.2.1 Optimal Join Path Selection

**OPERATION_ID**: `optimize_join_path`
**MODEL**: `gpt-4o-mini`
**PHASE**: Semantic Bridging
**DEPENDS_ON**: `discover_relationships`

**INPUT_DATA:**
```json
{
  "required_tables": "array",
  "relationships": "object",
  "DOMAIN_CONTEXT": "object"
}
```

**SYSTEM_PROMPT:**
```
You are a join path optimizer. Find the most efficient path to connect required tables.

Optimization criteria:
1. Minimum number of joins
2. Use indexed columns when possible
3. Avoid Cartesian products
4. Prefer explicit foreign key relationships
5. Consider junction tables for many-to-many

Use DOMAIN_CONTEXT.join_patterns for known optimal patterns.
```

**USER_PROMPT:**
```
Optimize join path:

Required tables: {required_tables}
Available relationships: {relationships}
DOMAIN_CONTEXT join patterns: {DOMAIN_CONTEXT.sql_patterns where type='join'}

Return JSON with:
1. optimal_path: ordered array of {table, join_type, condition}
2. alternative_paths: other valid paths
3. warnings: potential issues (missing indexes, large tables)
```

**EXPECTED_OUTPUT:**
```json
{
  "optimal_path": [
    {"table": "client", "join_type": "BASE", "condition": null},
    {"table": "disp", "join_type": "INNER JOIN", "condition": "client.client_id = disp.client_id"},
    {"table": "card", "join_type": "INNER JOIN", "condition": "disp.disp_id = card.disp_id"}
  ],
  "alternative_paths": [],
  "warnings": []
}
```

---

# PHASE 4: QUERY PLANNING

## 4.1 SQL STRUCTURE PLANNING

### 4.1.1 Query Blueprint Generation

**OPERATION_ID**: `generate_query_blueprint`
**MODEL**: `gpt-4o`
**PHASE**: Query Planning
**DEPENDS_ON**: All Phase 3 operations

**INPUT_DATA:**
```json
{
  "question_type": "string",
  "table_mappings": "object",
  "column_mappings": "object",
  "value_resolutions": "object",
  "join_path": "array",
  "calculations": "array"
}
```

**SYSTEM_PROMPT:**
```
You are a query planner. Generate a structured SQL blueprint before writing actual SQL.

Blueprint components:
1. SELECT clause plan (columns, aggregations, aliases)
2. FROM clause plan (base table)
3. JOIN clause plan (tables, types, conditions)
4. WHERE clause plan (filters, operators, values)
5. GROUP BY clause plan (grouping columns)
6. HAVING clause plan (aggregate filters)
7. ORDER BY clause plan (sort columns, direction)
8. LIMIT clause plan (if applicable)

Structure the blueprint so each clause is independently clear.
```

**USER_PROMPT:**
```
Generate query blueprint:

Question type: {question_type}
Tables: {table_mappings}
Columns: {column_mappings}
Values: {value_resolutions}
Join path: {join_path}
Calculations: {calculations}

Return JSON blueprint with clause plans.
```

**EXPECTED_OUTPUT:**
```json
{
  "blueprint": {
    "select": {
      "type": "aggregation",
      "elements": [
        {"type": "COUNT", "expression": "*", "alias": "customer_count"}
      ]
    },
    "from": {
      "base_table": "client",
      "alias": null
    },
    "joins": [
      {
        "type": "INNER JOIN",
        "table": "disp",
        "alias": null,
        "on": "client.client_id = disp.client_id"
      },
      {
        "type": "INNER JOIN",
        "table": "card",
        "alias": null,
        "on": "disp.disp_id = card.disp_id"
      }
    ],
    "where": {
      "conditions": [
        {"column": "card.type", "operator": "=", "value": "'gold'"},
        {"column": "district.A3", "operator": "=", "value": "'Prague'"}
      ],
      "logic": "AND"
    },
    "group_by": null,
    "having": null,
    "order_by": null,
    "limit": null
  },
  "estimated_complexity": "moderate"
}
```

---

## 4.2 QUERY COMPLEXITY ASSESSMENT

### 4.2.1 Difficulty Classification

**OPERATION_ID**: `classify_difficulty`
**MODEL**: `gpt-4o-mini`
**PHASE**: Query Planning
**DEPENDS_ON**: `generate_query_blueprint`

**INPUT_DATA:**
```json
{
  "blueprint": "object",
  "question_analysis": "object"
}
```

**SYSTEM_PROMPT:**
```
You are a difficulty classifier. Assess SQL query complexity for model selection.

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

Model recommendation based on difficulty.
```

**USER_PROMPT:**
```
Classify query difficulty:

Blueprint: {blueprint}
Question analysis: {question_analysis}

Return JSON with:
1. difficulty: SIMPLE|MODERATE|CHALLENGING
2. complexity_factors: list of factors contributing to difficulty
3. recommended_model: model suggestion
4. confidence: 0.0-1.0
```

**EXPECTED_OUTPUT:**
```json
{
  "difficulty": "MODERATE",
  "complexity_factors": [
    "Multiple table joins (3 tables)",
    "Value filtering",
    "Aggregation (COUNT)"
  ],
  "recommended_model": "gpt-4o",
  "confidence": 0.9
}
```

---

# PHASE 5: SQL SYNTHESIS

## 5.1 SQL GENERATION

### 5.1.1 Primary SQL Generation

**OPERATION_ID**: `generate_sql`
**MODEL**: Dynamic based on difficulty (gpt-4o-mini | gpt-4o | gpt-4.1)
**PHASE**: SQL Synthesis
**DEPENDS_ON**: `generate_query_blueprint`, `classify_difficulty`

**INPUT_DATA:**
```json
{
  "blueprint": "object",
  "DOMAIN_CONTEXT": "object",
  "rag_examples": "array - similar SQL examples"
}
```

**SYSTEM_PROMPT:**
```
You are an expert SQL generator. Convert the query blueprint into executable SQL.

Rules:
1. Follow the blueprint structure exactly
2. Use correct SQL syntax for SQLite
3. Use exact table and column names from DOMAIN_CONTEXT
4. Use exact values as resolved (case-sensitive!)
5. Include appropriate aliases for readability
6. Handle NULL values appropriately

Reference examples for patterns:
{rag_examples}

Critical reminders:
- String comparisons are case-sensitive in SQLite
- Use single quotes for string literals
- Use double quotes for identifiers with special characters
```

**USER_PROMPT:**
```
Generate SQL from blueprint:

Blueprint: {blueprint}

DOMAIN_CONTEXT schema summary:
{DOMAIN_CONTEXT.tables}
{DOMAIN_CONTEXT.columns}

Similar examples for reference:
{rag_examples}

Return JSON with:
1. sql: the generated SQL query
2. explanation: brief explanation of the query
3. confidence: 0.0-1.0
```

**EXPECTED_OUTPUT:**
```json
{
  "sql": "SELECT COUNT(*) as customer_count\nFROM client\nINNER JOIN disp ON client.client_id = disp.client_id\nINNER JOIN card ON disp.disp_id = card.disp_id\nINNER JOIN district ON client.district_id = district.district_id\nWHERE card.type = 'gold' AND district.A3 = 'Prague'",
  "explanation": "Counts clients who have gold cards and are in Prague district",
  "confidence": 0.88
}
```

---

### 5.1.2 Multi-Candidate Generation (Self-Consistency)

**OPERATION_ID**: `generate_candidates`
**MODEL**: Same as primary generation
**PHASE**: SQL Synthesis
**DEPENDS_ON**: `generate_sql`
**CONDITION**: When confidence < 0.9 or difficulty >= MODERATE

**INPUT_DATA:**
```json
{
  "blueprint": "object",
  "primary_sql": "string",
  "DOMAIN_CONTEXT": "object",
  "num_candidates": 3
}
```

**SYSTEM_PROMPT:**
```
You are generating alternative SQL candidates for self-consistency voting.

Generate {num_candidates} different but valid SQL queries that answer the same question.

Vary:
1. JOIN order (if doesn't affect result)
2. Subquery vs JOIN approaches
3. CTE vs inline subqueries
4. Aggregation placement

Each candidate must be syntactically valid and semantically equivalent.
```

**USER_PROMPT:**
```
Generate {num_candidates} alternative SQL candidates:

Blueprint: {blueprint}
Primary SQL: {primary_sql}
DOMAIN_CONTEXT: {DOMAIN_CONTEXT}

Return JSON with:
1. candidates: array of {sql, approach_description, confidence}
```

**EXPECTED_OUTPUT:**
```json
{
  "candidates": [
    {
      "sql": "SELECT COUNT(*) FROM client c JOIN disp d ON c.client_id = d.client_id JOIN card ca ON d.disp_id = ca.disp_id WHERE ca.type = 'gold' AND c.district_id IN (SELECT district_id FROM district WHERE A3 = 'Prague')",
      "approach_description": "Subquery for district filter",
      "confidence": 0.85
    },
    {
      "sql": "SELECT COUNT(DISTINCT c.client_id) FROM client c, disp d, card ca, district di WHERE c.client_id = d.client_id AND d.disp_id = ca.disp_id AND c.district_id = di.district_id AND ca.type = 'gold' AND di.A3 = 'Prague'",
      "approach_description": "Implicit joins with DISTINCT",
      "confidence": 0.82
    }
  ]
}
```

---

## 5.2 CANDIDATE VOTING

### 5.2.1 Result Comparison & Voting

**OPERATION_ID**: `vote_on_candidates`
**MODEL**: `gpt-4o-mini` (just for comparison logic)
**PHASE**: SQL Synthesis
**DEPENDS_ON**: `generate_candidates`

**INPUT_DATA:**
```json
{
  "candidates": "array of SQL candidates",
  "execution_results": "array of results from executing each candidate",
  "db_path": "string"
}
```

**EXECUTION:** (Code, not LLM)
```python
# Execute each candidate and collect results
results = []
for candidate in candidates:
    try:
        result = execute_sql(db_path, candidate['sql'])
        results.append({
            'sql': candidate['sql'],
            'result': result,
            'success': True
        })
    except Exception as e:
        results.append({
            'sql': candidate['sql'],
            'error': str(e),
            'success': False
        })

# Group by result
result_groups = group_by_result(results)

# Vote: majority result wins
winning_result = max(result_groups, key=lambda g: len(g['members']))
```

**OUTPUT_DATA:**
```json
{
  "voting_result": {
    "winning_sql": "SQL that produced majority result",
    "result_value": "the actual result",
    "vote_count": 3,
    "total_candidates": 5,
    "agreement_ratio": 0.6
  },
  "all_results": [
    {"sql": "...", "result": "...", "votes": 3},
    {"sql": "...", "result": "...", "votes": 2}
  ]
}
```

---

# PHASE 6: VALIDATION & REFINEMENT

## 6.1 SYNTAX VALIDATION

### 6.1.1 SQL Syntax Check

**OPERATION_ID**: `validate_syntax`
**MODEL**: None (code execution)
**PHASE**: Validation
**DEPENDS_ON**: `generate_sql` or `vote_on_candidates`

**EXECUTION:**
```python
import sqlite3

def validate_syntax(sql, db_path):
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    try:
        # Use EXPLAIN to check syntax without executing
        cursor.execute(f"EXPLAIN QUERY PLAN {sql}")
        return {"valid": True, "query_plan": cursor.fetchall()}
    except sqlite3.Error as e:
        return {"valid": False, "error": str(e)}
    finally:
        conn.close()
```

**OUTPUT_DATA:**
```json
{
  "syntax_valid": true,
  "query_plan": "query plan details",
  "error": null
}
```

---

### 6.1.2 Execution Test

**OPERATION_ID**: `test_execution`
**MODEL**: None (code execution)
**PHASE**: Validation
**DEPENDS_ON**: `validate_syntax`

**EXECUTION:**
```python
def test_execution(sql, db_path, timeout=30):
    conn = sqlite3.connect(db_path)
    conn.execute("PRAGMA query_timeout = 30000")  # 30 sec timeout
    cursor = conn.cursor()
    try:
        cursor.execute(sql)
        result = cursor.fetchall()
        return {
            "success": True,
            "result": result,
            "row_count": len(result),
            "columns": [desc[0] for desc in cursor.description]
        }
    except sqlite3.Error as e:
        return {"success": False, "error": str(e)}
    finally:
        conn.close()
```

**OUTPUT_DATA:**
```json
{
  "execution_success": true,
  "result": "query result",
  "row_count": 42,
  "columns": ["column names"],
  "error": null
}
```

---

## 6.2 SEMANTIC VALIDATION

### 6.2.1 Result Reasonableness Check

**OPERATION_ID**: `check_reasonableness`
**MODEL**: `gpt-4o-mini`
**PHASE**: Validation
**DEPENDS_ON**: `test_execution`

**INPUT_DATA:**
```json
{
  "question": "string",
  "sql": "string",
  "result": "query result",
  "question_type": "string",
  "DOMAIN_CONTEXT": "object"
}
```

**SYSTEM_PROMPT:**
```
You are a result validator. Check if the SQL result is reasonable for the question.

Checks:
1. Result type matches question type (COUNT → integer, LIST → rows)
2. Result magnitude is plausible
3. Empty results are explained
4. Result columns match expected output

Use DOMAIN_CONTEXT for domain-specific reasonableness checks.
```

**USER_PROMPT:**
```
Validate result reasonableness:

Question: "{question}"
SQL: {sql}
Result: {result}
Question type: {question_type}

Return JSON with:
1. is_reasonable: boolean
2. checks_passed: list of passed checks
3. concerns: list of potential issues
4. recommendation: ACCEPT|REFINE|REJECT
```

**EXPECTED_OUTPUT:**
```json
{
  "is_reasonable": true,
  "checks_passed": [
    "Result type matches (COUNT → integer)",
    "Result magnitude plausible (42 customers)",
    "Non-empty result"
  ],
  "concerns": [],
  "recommendation": "ACCEPT"
}
```

---

## 6.3 ERROR RECOVERY

### 6.3.1 Error Diagnosis

**OPERATION_ID**: `diagnose_error`
**MODEL**: `gpt-4o`
**PHASE**: Validation
**DEPENDS_ON**: `test_execution` (when failed)

**INPUT_DATA:**
```json
{
  "sql": "string - failed SQL",
  "error": "string - error message",
  "blueprint": "object",
  "DOMAIN_CONTEXT": "object"
}
```

**SYSTEM_PROMPT:**
```
You are an SQL error diagnostician. Analyze the error and identify the root cause.

Common error patterns:
1. "no such table" → table name wrong
2. "no such column" → column name wrong or table not joined
3. "ambiguous column" → need table prefix
4. "syntax error" → SQL syntax issue
5. "UNIQUE constraint failed" → logic error in INSERT
6. Empty result → filter too restrictive or wrong values

Use DOMAIN_CONTEXT to suggest corrections.
```

**USER_PROMPT:**
```
Diagnose SQL error:

SQL: {sql}
Error: {error}
Blueprint: {blueprint}
DOMAIN_CONTEXT tables: {DOMAIN_CONTEXT.tables}
DOMAIN_CONTEXT columns: {DOMAIN_CONTEXT.columns}

Return JSON with:
1. error_type: categorized error type
2. root_cause: identified cause
3. suggested_fix: how to fix it
4. corrected_sql: fixed SQL if possible
```

**EXPECTED_OUTPUT:**
```json
{
  "error_type": "MISSING_JOIN",
  "root_cause": "district table referenced but not joined",
  "suggested_fix": "Add JOIN to district table",
  "corrected_sql": "SELECT COUNT(*) FROM client JOIN district ON client.district_id = district.district_id JOIN disp ON client.client_id = disp.client_id JOIN card ON disp.disp_id = card.disp_id WHERE card.type = 'gold' AND district.A3 = 'Prague'"
}
```

---

### 6.3.2 Iterative Refinement

**OPERATION_ID**: `refine_sql`
**MODEL**: `gpt-4o`
**PHASE**: Validation
**DEPENDS_ON**: `diagnose_error`
**MAX_ITERATIONS**: 3

**INPUT_DATA:**
```json
{
  "original_sql": "string",
  "error_diagnosis": "object",
  "iteration": "number",
  "previous_attempts": "array"
}
```

**SYSTEM_PROMPT:**
```
You are an SQL refiner. Fix the SQL based on the error diagnosis.

Rules:
1. Make minimal changes to fix the specific error
2. Don't change parts that were working
3. Verify fix addresses root cause
4. If same error repeats, try different approach

This is iteration {iteration} of max 3. Previous attempts:
{previous_attempts}
```

**USER_PROMPT:**
```
Refine SQL:

Original: {original_sql}
Diagnosis: {error_diagnosis}
Iteration: {iteration}

Return JSON with:
1. refined_sql: corrected SQL
2. changes_made: what was changed
3. confidence: likelihood of success
```

**EXPECTED_OUTPUT:**
```json
{
  "refined_sql": "corrected SQL",
  "changes_made": ["Added JOIN to district table"],
  "confidence": 0.9
}
```

---

# ERROR CATALOG & MITIGATION

## Common Error Patterns (Domain-Agnostic)

### E1: Missing Join Table
**Symptom**: "no such column" when column exists in schema
**Cause**: Table containing column not in FROM/JOIN
**Mitigation**: Check column_mappings.table and ensure it's joined

### E2: Case Sensitivity
**Symptom**: Empty results with correct logic
**Cause**: Value case doesn't match database
**Mitigation**: Use DOMAIN_CONTEXT.value_dictionary, compare with sample_values

### E3: Value Mapping
**Symptom**: No results or wrong results
**Cause**: Natural language value ≠ database value
**Mitigation**: Use evidence mappings, ontology value_mappings

### E4: Ambiguous Column
**Symptom**: "ambiguous column name"
**Cause**: Same column name in multiple joined tables
**Mitigation**: Always use table.column format

### E5: Missing Relationship Path
**Symptom**: Cartesian product (too many results)
**Cause**: Tables joined without proper ON condition
**Mitigation**: Use DOMAIN_CONTEXT.relationships for join conditions

### E6: Wrong Aggregation Scope
**Symptom**: Single row when expecting multiple, or vice versa
**Cause**: Missing or wrong GROUP BY
**Mitigation**: Match question_type to aggregation pattern

### E7: Date/Time Format Mismatch
**Symptom**: Date comparisons fail
**Cause**: Date format in query ≠ database format
**Mitigation**: Check column data type, use DOMAIN_CONTEXT date formats

---

# MODEL SELECTION STRATEGY

## Dynamic Model Selection Based on Difficulty

### Cost-Optimized Model Tiers

| Task Type | Difficulty | Recommended Model | Reasoning |
|-----------|------------|-------------------|-----------|
| Knowledge Retrieval | Any | `gpt-4o-mini` | Simple extraction |
| Tokenization | Any | `gpt-4o-mini` | Pattern matching |
| POS Tagging | Any | `gpt-4o-mini` | Standard NLP |
| Entity Extraction | Simple | `gpt-4o-mini` | Direct mapping |
| Entity Extraction | Complex | `gpt-4o` | Ambiguity resolution |
| Schema Mapping | Simple | `gpt-4o-mini` | Direct matches |
| Schema Mapping | Complex | `gpt-4o` | Inference needed |
| SQL Generation | Simple | `gpt-4o-mini` | Basic queries |
| SQL Generation | Moderate | `gpt-4o` | JOINs, aggregations |
| SQL Generation | Challenging | `gpt-4.1` | Complex reasoning |
| Error Diagnosis | Any | `gpt-4o` | Pattern analysis |
| Refinement | Any | Same as generation | Consistency |

### Available OpenAI Models

**GPT-4 Family (Primary):**
- `gpt-4o-mini` - Fast, cost-efficient, good for simple tasks
- `gpt-4o` - Balanced capability and cost
- `gpt-4.1` - Improved coding and instruction following, 1M context
- `gpt-4.1-mini` - Smaller version of 4.1
- `gpt-4.1-nano` - Smallest, fastest

**Model Selection (No o-series - using GPT alternatives):**
- Simple tasks: `gpt-4o-mini`
- Moderate tasks: `gpt-4o`
- Challenging tasks: `gpt-4.1`
- Complex reasoning: `gpt-4.1` (instead of o-series)

### Model Selection Algorithm

```python
def select_model(task_type: str, difficulty: str, context: dict) -> str:
    """Select optimal model based on task and difficulty."""

    # Simple tasks always use mini
    if difficulty == "SIMPLE":
        return "gpt-4o-mini"

    # Reasoning-heavy tasks use gpt-4.1 (NOT o-series)
    if task_type in ["error_diagnosis", "complex_calculation", "ambiguity_resolution"]:
        if difficulty == "CHALLENGING":
            return "gpt-4.1"  # Best reasoning without o-series
        return "gpt-4o"

    # SQL generation scales with difficulty
    if task_type == "sql_generation":
        if difficulty == "MODERATE":
            return "gpt-4o"
        if difficulty == "CHALLENGING":
            return "gpt-4.1"  # Better at coding

    # Default for moderate tasks
    return "gpt-4o"
```

---

# APPENDIX A: DOMAIN CONTEXT SCHEMA

```json
{
  "$schema": "http://json-schema.org/draft-07/schema#",
  "title": "DOMAIN_CONTEXT",
  "type": "object",
  "properties": {
    "tables": {
      "type": "object",
      "additionalProperties": {
        "type": "object",
        "properties": {
          "description": {"type": "string"},
          "key_columns": {"type": "array", "items": {"type": "string"}},
          "typical_role": {"enum": ["entity", "junction", "lookup"]}
        }
      }
    },
    "columns": {
      "type": "object",
      "additionalProperties": {
        "type": "object",
        "properties": {
          "meaning": {"type": "string"},
          "value_mapping": {"type": "object"},
          "data_type": {"type": "string"},
          "sample_values": {"type": "array"}
        }
      }
    },
    "relationships": {
      "type": "array",
      "items": {
        "type": "object",
        "properties": {
          "from": {"type": "string"},
          "to": {"type": "string"},
          "type": {"enum": ["one-to-many", "many-to-many", "one-to-one"]},
          "description": {"type": "string"}
        }
      }
    },
    "value_dictionary": {
      "type": "object",
      "additionalProperties": {
        "type": "object",
        "properties": {
          "column": {"type": "string"},
          "value": {"type": "string"},
          "source": {"enum": ["evidence", "ontology", "rag", "inferred"]}
        }
      }
    },
    "compound_terms": {
      "type": "array",
      "items": {"type": "string"}
    },
    "sql_patterns": {
      "type": "array",
      "items": {
        "type": "object",
        "properties": {
          "pattern": {"type": "string"},
          "template": {"type": "string"},
          "when_to_use": {"type": "string"}
        }
      }
    }
  }
}
```

---

# APPENDIX B: OPERATION DEPENDENCY GRAPH

```
                    ┌─────────────────────┐
                    │    RAW INPUT        │
                    │ (question, db_id)   │
                    └─────────┬───────────┘
                              │
           ┌──────────────────┼──────────────────┐
           │                  │                  │
           ▼                  ▼                  ▼
    ┌──────────────┐  ┌──────────────┐  ┌──────────────┐
    │ retrieve_    │  │ load_        │  │ parse_       │
    │ schema       │  │ ontology     │  │ evidence     │
    └──────┬───────┘  └──────┬───────┘  └──────┬───────┘
           │                  │                  │
           └──────────────────┼──────────────────┘
                              │
                              ▼
                    ┌─────────────────────┐
                    │ retrieve_similar_   │
                    │ examples (RAG)      │
                    └─────────┬───────────┘
                              │
                              ▼
                    ┌─────────────────────┐
                    │ compile_domain_     │
                    │ context             │
                    └─────────┬───────────┘
                              │
                              ▼
                    ╔═════════════════════╗
                    ║   DOMAIN_CONTEXT    ║
                    ║      READY          ║
                    ╚═════════┬═══════════╝
                              │
        ┌─────────────────────┴─────────────────────┐
        │                                           │
        ▼                                           ▼
┌───────────────────┐                     ┌───────────────────┐
│  PHASE 1: Question│                     │  (Parallel where  │
│  Comprehension    │                     │   possible)       │
├───────────────────┤                     └───────────────────┘
│ tokenize_question │
│        ↓          │
│ recognize_numbers │
│        ↓          │
│ pos_tagging       │
│        ↓          │
│ dependency_parse  │
│        ↓          │
│ classify_question │
│        ↓          │
│ extract_entities  │
│        ↓          │
│ disambiguate_     │
│ intent (if needed)│
└─────────┬─────────┘
          │
          ▼
┌───────────────────┐
│  PHASE 2: Schema  │
│  Comprehension    │
├───────────────────┤
│ identify_tables   │
│        ↓          │
│ identify_columns  │
│        ↓          │
│ discover_         │
│ relationships     │
│        ↓          │
│ check_schema_     │
│ completeness      │
└─────────┬─────────┘
          │
          ▼
┌───────────────────┐
│  PHASE 3: Semantic│
│  Bridging         │
├───────────────────┤
│ resolve_values    │
│        ↓          │
│ infer_calculations│
│ (if needed)       │
│        ↓          │
│ optimize_join_path│
└─────────┬─────────┘
          │
          ▼
┌───────────────────┐
│  PHASE 4: Query   │
│  Planning         │
├───────────────────┤
│ generate_query_   │
│ blueprint         │
│        ↓          │
│ classify_         │
│ difficulty        │
└─────────┬─────────┘
          │
          ▼
┌───────────────────┐
│  PHASE 5: SQL     │
│  Synthesis        │
├───────────────────┤
│ generate_sql      │
│        ↓          │
│ generate_         │
│ candidates        │
│ (if needed)       │
│        ↓          │
│ vote_on_          │
│ candidates        │
└─────────┬─────────┘
          │
          ▼
┌───────────────────┐
│  PHASE 6:         │
│  Validation       │
├───────────────────┤
│ validate_syntax   │
│        ↓          │
│ test_execution    │
│        ↓          │
│ check_            │
│ reasonableness    │
│        ↓          │
│ diagnose_error    │──┐
│ (if needed)       │  │
│        ↓          │  │ (max 3 iterations)
│ refine_sql        │◀─┘
│ (if needed)       │
└─────────┬─────────┘
          │
          ▼
    ╔═══════════╗
    ║  OUTPUT   ║
    ║  SQL      ║
    ╚═══════════╝
```

---

# APPENDIX C: FULL OPERATION REGISTRY

| Operation ID | Model | Phase | Purpose |
|--------------|-------|-------|---------|
| retrieve_schema | None | Pre-Phase | Database introspection |
| load_ontology | None | Pre-Phase | Load domain knowledge |
| parse_evidence | gpt-4o-mini | Pre-Phase | Extract hints |
| retrieve_similar_examples | Embedding | Pre-Phase | RAG retrieval |
| compile_domain_context | gpt-4o-mini | Pre-Phase | Merge knowledge |
| tokenize_question | gpt-4o-mini | Phase 1 | Lexical analysis |
| recognize_numbers_dates | gpt-4o-mini | Phase 1 | Temporal extraction |
| pos_tagging | gpt-4o-mini | Phase 1 | Grammar analysis |
| dependency_parse | gpt-4o-mini | Phase 1 | Structure analysis |
| classify_question_type | gpt-4o-mini | Phase 1 | Intent classification |
| extract_entities | gpt-4o-mini | Phase 1 | Entity extraction |
| disambiguate_intent | gpt-4o | Phase 1 | Resolve ambiguity |
| identify_tables | gpt-4o-mini | Phase 2 | Table mapping |
| identify_columns | gpt-4o-mini | Phase 2 | Column mapping |
| discover_relationships | gpt-4o-mini | Phase 2 | Join discovery |
| check_schema_completeness | gpt-4o-mini | Phase 2 | Validation |
| resolve_values | gpt-4o-mini | Phase 3 | Value lookup |
| infer_calculations | gpt-4o | Phase 3 | Derive expressions |
| optimize_join_path | gpt-4o-mini | Phase 3 | Path optimization |
| generate_query_blueprint | gpt-4o | Phase 4 | Query planning |
| classify_difficulty | gpt-4o-mini | Phase 4 | Complexity assessment |
| generate_sql | Dynamic | Phase 5 | SQL generation |
| generate_candidates | Dynamic | Phase 5 | Multi-candidate |
| vote_on_candidates | Code | Phase 5 | Result voting |
| validate_syntax | Code | Phase 6 | Syntax check |
| test_execution | Code | Phase 6 | Execute test |
| check_reasonableness | gpt-4o-mini | Phase 6 | Result validation |
| diagnose_error | gpt-4o | Phase 6 | Error analysis |
| refine_sql | gpt-4o | Phase 6 | Error correction |

---

*This document defines a domain-agnostic text-to-SQL system. All domain knowledge is retrieved at runtime from external sources (ontologies, RAG, schema introspection, evidence). No test data leakage. Works on ANY domain.*
