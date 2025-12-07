"""
Build all knowledge bases for the financial database.

This script:
1. Generates ontology from dev examples
2. Builds knowledge graph from schema
3. Creates RAG vector store from examples
"""

import json
import logging
import os
import sys
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from src.knowledge_builders.ontology_generator import OntologyGenerator, build_ontology_from_examples
from src.knowledge_builders.knowledge_graph_builder import KnowledgeGraphBuilder, build_knowledge_graph
from src.knowledge_builders.rag_builder import RAGBuilder, build_rag_store

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def build_all_knowledge_bases(
    dev_data_path: str = None,
    db_path: str = None,
    output_base: str = None
):
    """
    Build all knowledge bases for the financial database.

    Args:
        dev_data_path: Path to dev.json
        db_path: Path to financial.sqlite
        output_base: Base directory for output files
    """
    # Default paths
    base_dir = Path(__file__).parent.parent.parent
    if dev_data_path is None:
        dev_data_path = "/Users/Lenovo1/Desktop/bird-poc/data/bird/dev/dev.json"
    if db_path is None:
        db_path = "/Users/Lenovo1/Desktop/bird-poc/data/bird/dev/dev_databases/financial/financial.sqlite"
    if output_base is None:
        output_base = str(base_dir / "data")

    # Create output directories
    ontology_dir = Path(output_base) / "ontologies"
    kg_dir = Path(output_base) / "knowledge_graphs"
    rag_dir = Path(output_base) / "vector_stores"

    for d in [ontology_dir, kg_dir, rag_dir]:
        d.mkdir(parents=True, exist_ok=True)

    # Load dev examples
    logger.info(f"Loading dev examples from {dev_data_path}")
    with open(dev_data_path, 'r', encoding='utf-8') as f:
        all_examples = json.load(f)

    # Filter financial examples
    financial_examples = [ex for ex in all_examples if ex.get("db_id") == "financial"]
    logger.info(f"Found {len(financial_examples)} financial examples")

    # 1. Build Ontology
    logger.info("=" * 60)
    logger.info("BUILDING ONTOLOGY")
    logger.info("=" * 60)

    ontology_path = ontology_dir / "financial_ontology.json"
    ontology_generator = OntologyGenerator(db_path)
    ontology_generator.learn_from_examples(all_examples)
    ontology_generator.save_ontology(str(ontology_path))

    ontology = ontology_generator.generate_ontology()
    logger.info(f"Ontology saved to {ontology_path}")
    logger.info(f"  - Value mapping columns: {len(ontology.value_mappings)}")
    logger.info(f"  - Column meanings: {len(ontology.column_meanings)}")
    logger.info(f"  - Join patterns: {len(ontology.join_patterns)}")
    logger.info(f"  - Compound terms: {len(ontology.compound_terms)}")

    # 2. Build Knowledge Graph
    logger.info("=" * 60)
    logger.info("BUILDING KNOWLEDGE GRAPH")
    logger.info("=" * 60)

    kg_path = kg_dir / "financial_kg.json"
    kg_builder = KnowledgeGraphBuilder(db_path)
    kg_builder.build_from_schema()
    kg_builder.learn_from_examples(all_examples)
    kg_builder.save_graph(str(kg_path))

    logger.info(f"Knowledge graph saved to {kg_path}")
    logger.info(f"  - Nodes: {len(kg_builder.nodes)}")
    logger.info(f"  - Edges: {len(kg_builder.edges)}")
    logger.info(f"  - Query paths: {len(kg_builder.query_paths)}")

    # 3. Build RAG Store
    logger.info("=" * 60)
    logger.info("BUILDING RAG STORE")
    logger.info("=" * 60)

    rag_builder = RAGBuilder(cache_dir=str(rag_dir))
    rag_builder.add_examples(all_examples)  # Add ALL examples for cross-domain patterns

    # Build vector store (requires OpenAI API key)
    if os.getenv("OPENAI_API_KEY"):
        rag_builder.build_vector_store()
    else:
        logger.warning("OPENAI_API_KEY not set. Skipping vector store build.")
        logger.warning("RAG will use keyword-based fallback search.")

    rag_builder.save("financial_rag")

    stats = rag_builder.get_statistics()
    logger.info(f"RAG store saved to {rag_dir / 'financial_rag'}")
    logger.info(f"  - Total documents: {stats['total_documents']}")
    logger.info(f"  - Financial documents: {stats['documents_by_database'].get('financial', 0)}")
    logger.info(f"  - Unique patterns: {stats['unique_patterns']}")

    # Summary
    logger.info("=" * 60)
    logger.info("BUILD COMPLETE")
    logger.info("=" * 60)

    return {
        "ontology_path": str(ontology_path),
        "kg_path": str(kg_path),
        "rag_path": str(rag_dir / "financial_rag"),
        "statistics": {
            "ontology": {
                "value_mapping_columns": len(ontology.value_mappings),
                "column_meanings": len(ontology.column_meanings),
                "join_patterns": len(ontology.join_patterns),
                "compound_terms": len(ontology.compound_terms)
            },
            "knowledge_graph": {
                "nodes": len(kg_builder.nodes),
                "edges": len(kg_builder.edges),
                "query_paths": len(kg_builder.query_paths)
            },
            "rag": stats
        }
    }


if __name__ == "__main__":
    results = build_all_knowledge_bases()
    print("\nBuild Results:")
    print(json.dumps(results, indent=2))
