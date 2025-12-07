#!/usr/bin/env python3
"""
Build Semantic Ontology for Financial Database

This script builds the semantic ontology with embeddings for
effective retrieval. It only uses LEGITIMATE knowledge sources:
1. Schema exploration (SELECT DISTINCT)
2. Czech-English dictionaries
3. Foreign key semantic analysis
4. General domain knowledge

NO DATA LEAKAGE: We never look at dev/test questions.
"""

import json
import logging
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent))

from src.knowledge_builders.semantic_ontology_builder import SemanticOntologyBuilder


def main():
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    logger = logging.getLogger(__name__)

    # Paths
    base_ontology_path = "data/ontologies/financial_ontology.json"
    output_path = "data/ontologies/financial_semantic_ontology.json"

    # Check if base ontology exists
    if not Path(base_ontology_path).exists():
        logger.error(f"Base ontology not found: {base_ontology_path}")
        return 1

    # Load base ontology
    logger.info(f"Loading base ontology from {base_ontology_path}")
    with open(base_ontology_path, 'r', encoding='utf-8') as f:
        base_ontology = json.load(f)

    # Build semantic ontology
    logger.info("Building semantic ontology with embeddings...")
    builder = SemanticOntologyBuilder(
        cache_dir="data/semantic_cache",
        embedding_model="text-embedding-3-small"
    )

    semantic_ontology = builder.build_semantic_ontology(
        db_id="financial",
        base_ontology=base_ontology,
        output_path=output_path
    )

    # Print summary
    print("\n" + "=" * 60)
    print("SEMANTIC ONTOLOGY BUILD COMPLETE")
    print("=" * 60)
    print(f"\nOutput: {output_path}")
    print(f"\nStatistics:")
    print(f"  - Semantic values: {semantic_ontology['metadata']['value_count']}")
    print(f"  - Join semantics: {semantic_ontology['metadata']['join_count']}")
    print(f"  - Business rules: {semantic_ontology['metadata']['rule_count']}")

    # Show sample of what was embedded
    print("\n" + "-" * 60)
    print("SAMPLE SEMANTIC VALUES (for verification):")
    print("-" * 60)

    for sv in semantic_ontology.get("semantic_values", [])[:5]:
        print(f"\n  Column: {sv['column']}")
        print(f"  DB Value: {sv['db_value']}")
        print(f"  Meaning: {sv['meaning']}")
        print(f"  Aliases: {', '.join(sv.get('aliases', [])[:3])}")
        print(f"  Has Embedding: {'Yes' if sv.get('embedding') else 'No'}")

    print("\n" + "-" * 60)
    print("JOIN SEMANTICS:")
    print("-" * 60)

    for js in semantic_ontology.get("join_semantics", []):
        print(f"\n  {js['table']}.{js['column']} → {js['target_table']}")
        print(f"  Meaning: {js['meaning']}")
        print(f"  Use when: {', '.join(js.get('use_when', [])[:3])}")

    print("\n" + "-" * 60)
    print("BUSINESS RULES:")
    print("-" * 60)

    for br in semantic_ontology.get("business_rules", []):
        print(f"\n  Rule: {br['rule']}")
        print(f"  Keywords: {', '.join(br.get('keywords', [])[:3])}")
        if br.get("sql_pattern"):
            print(f"  SQL: {br['sql_pattern']}")

    print("\n" + "=" * 60)
    print("Done! The semantic ontology is ready for use.")
    print("=" * 60)

    return 0


if __name__ == "__main__":
    sys.exit(main())
