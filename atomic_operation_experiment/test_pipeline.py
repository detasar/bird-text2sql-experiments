#!/usr/bin/env python3
"""
Test script for the Text-to-SQL Pipeline

Tests basic functionality without requiring OpenAI API key.
"""

import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent))


def test_imports():
    """Test that all modules can be imported."""
    print("Testing imports...")

    # Config
    from src.config import Config, DEFAULT_CONFIG, ModelTier
    print("  ✓ Config")

    # State
    from src.state import (
        Text2SQLState, create_initial_state,
        QuestionType, ResultCardinality, Difficulty
    )
    print("  ✓ State")

    # Knowledge builders
    from src.knowledge_builders import (
        OntologyGenerator,
        KnowledgeGraphBuilder,
        RAGBuilder
    )
    print("  ✓ Knowledge builders")

    # Agents
    from src.agents import (
        SchemaRetriever,
        OntologyLoader,
        EvidenceParser,
        RAGRetriever,
        ContextCompiler,
        Tokenizer,
        QuestionClassifier,
        EntityExtractor,
        IntentDisambiguator,
        TableIdentifier,
        ColumnIdentifier,
        JoinPathFinder,
        ValueResolver,
        CalculationInferencer,
        BlueprintGenerator,
        SQLGenerator,
        SQLExecutor,
        ErrorHandler
    )
    print("  ✓ All agents")

    # Orchestrator
    from src.orchestrator import Text2SQLOrchestrator, create_orchestrator
    print("  ✓ Orchestrator")

    print("\nAll imports successful!")
    return True


def test_schema_retriever():
    """Test schema retriever on financial database."""
    print("\nTesting SchemaRetriever...")

    from src.agents import SchemaRetriever

    db_path = "/Users/Lenovo1/Desktop/bird-poc/data/bird/dev/dev_databases/financial/financial.sqlite"

    if not Path(db_path).exists():
        print(f"  ⚠ Database not found: {db_path}")
        return False

    retriever = SchemaRetriever()
    state = {"db_path": db_path}
    result = retriever.process(state)

    if result.success:
        schema = result.data.get("raw_schema", {})
        tables = schema.get("tables", [])
        print(f"  ✓ Found {len(tables)} tables")
        for table in tables:
            print(f"    - {table['name']}: {len(table.get('columns', []))} columns")
        return True
    else:
        print(f"  ✗ Failed: {result.error}")
        return False


def test_tokenizer():
    """Test tokenizer on sample question."""
    print("\nTesting Tokenizer...")

    from src.agents import Tokenizer

    tokenizer = Tokenizer()

    questions = [
        "How many clients have loans greater than 50000?",
        "What is the average transaction amount for credit transactions?",
        "List all accounts opened in 1995 with balance more than 10000"
    ]

    for question in questions:
        state = {"question": question}
        result = tokenizer.process(state)

        if result.success:
            tokens = result.data.get("tokens", {})
            print(f"  ✓ '{question[:40]}...'")
            print(f"    Tokens: {tokens.get('token_count', 0)}, Compounds: {tokens.get('compounds', [])}")
        else:
            print(f"  ✗ Failed: {result.error}")
            return False

    return True


def test_question_classifier():
    """Test question classifier."""
    print("\nTesting QuestionClassifier...")

    from src.agents import QuestionClassifier

    classifier = QuestionClassifier()

    test_cases = [
        ("How many accounts are there?", "COUNT_QUERY"),
        ("What is the total balance?", "SUM_QUERY"),
        ("What is the average loan amount?", "AVG_QUERY"),
        ("Which client has the highest balance?", "MAX_QUERY"),
        ("List all transactions in 1995", "LIST_QUERY"),
    ]

    for question, expected_type in test_cases:
        state = {"question": question}
        result = classifier.process(state)

        if result.success:
            classification = result.data.get("question_type", {})
            actual_type = classification.get("question_type", "UNKNOWN")
            match = "✓" if actual_type == expected_type else "✗"
            print(f"  {match} '{question[:35]}...' -> {actual_type} (expected: {expected_type})")
        else:
            print(f"  ✗ Failed: {result.error}")

    return True


def test_sql_executor():
    """Test SQL executor on financial database."""
    print("\nTesting SQLExecutor...")

    from src.agents import SQLExecutor

    db_path = "/Users/Lenovo1/Desktop/bird-poc/data/bird/dev/dev_databases/financial/financial.sqlite"

    if not Path(db_path).exists():
        print(f"  ⚠ Database not found: {db_path}")
        return False

    executor = SQLExecutor()

    test_queries = [
        ("SELECT COUNT(*) FROM account", "Count accounts"),
        ("SELECT type, COUNT(*) FROM trans GROUP BY type", "Group by type"),
        ("SELECT * FROM client LIMIT 5", "Get clients"),
    ]

    for sql, description in test_queries:
        state = {
            "db_path": db_path,
            "primary_sql": {"sql": sql}
        }
        result = executor.process(state)

        if result.success:
            exec_result = result.data.get("execution_result", {})
            if exec_result.get("success"):
                print(f"  ✓ {description}: {exec_result.get('row_count')} rows")
            else:
                print(f"  ✗ {description}: {exec_result.get('error')}")
        else:
            print(f"  ✗ Failed: {result.error}")

    return True


def test_evidence_parser():
    """Test evidence parser."""
    print("\nTesting EvidenceParser...")

    from src.agents import EvidenceParser

    parser = EvidenceParser()

    evidence_examples = [
        "PRIJEM means credit; VYDAJ means withdrawal",
        "rate = amount / 12; balance refers to account.balance",
        "active accounts have status = 'A'"
    ]

    for evidence in evidence_examples:
        state = {"question": "Test question", "evidence": evidence}
        result = parser.process(state)

        if result.success:
            parsed = result.data.get("parsed_evidence", {})
            vm_count = len(parsed.get("value_mappings", []))
            calc_count = len(parsed.get("calculations", []))
            print(f"  ✓ '{evidence[:40]}...'")
            print(f"    Value mappings: {vm_count}, Calculations: {calc_count}")
        else:
            print(f"  ✗ Failed: {result.error}")

    return True


def main():
    """Run all tests."""
    print("=" * 60)
    print("TEXT-TO-SQL PIPELINE TESTS")
    print("=" * 60)

    tests = [
        ("Imports", test_imports),
        ("Schema Retriever", test_schema_retriever),
        ("Tokenizer", test_tokenizer),
        ("Question Classifier", test_question_classifier),
        ("Evidence Parser", test_evidence_parser),
        ("SQL Executor", test_sql_executor),
    ]

    passed = 0
    total = len(tests)

    for name, test_func in tests:
        try:
            if test_func():
                passed += 1
        except Exception as e:
            print(f"\n✗ {name} raised exception: {e}")

    print("\n" + "=" * 60)
    print(f"RESULTS: {passed}/{total} tests passed")
    print("=" * 60)

    return passed == total


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
