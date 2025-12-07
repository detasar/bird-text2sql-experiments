"""
RAG (Retrieval-Augmented Generation) Builder - Creates vector store for similar example retrieval.

This is CRITICAL for the text-to-SQL pipeline as it enables:
1. Finding similar questions from training data
2. Retrieving example SQL patterns
3. Learning from past query patterns
4. Cross-domain pattern transfer
"""

import json
import hashlib
import pickle
import os
from typing import Dict, List, Any, Optional, Tuple
from dataclasses import dataclass, field
from pathlib import Path
import logging
import re

logger = logging.getLogger(__name__)

# Try to import optional dependencies
try:
    from langchain_openai import OpenAIEmbeddings
    from langchain_community.vectorstores import FAISS
    from langchain.schema import Document
    HAS_LANGCHAIN = True
except ImportError:
    HAS_LANGCHAIN = False
    logger.warning("LangChain not installed. RAG functionality will be limited.")

try:
    import numpy as np
    HAS_NUMPY = True
except ImportError:
    HAS_NUMPY = False


@dataclass
class RAGDocument:
    """A document for RAG retrieval."""
    doc_id: str
    question: str
    sql: str
    db_id: str
    evidence: str
    difficulty: str
    patterns: List[str]  # Identified SQL patterns
    embedding: Optional[List[float]] = None


@dataclass
class RAGSearchResult:
    """A search result from RAG."""
    question: str
    sql: str
    db_id: str
    evidence: str
    similarity_score: float
    same_domain: bool
    patterns: List[str]


class RAGBuilder:
    """
    Builds and manages a RAG vector store for similar example retrieval.

    Features:
    - Semantic search for similar questions
    - SQL pattern extraction and indexing
    - Cross-domain example retrieval
    - Efficient caching and persistence
    """

    def __init__(
        self,
        embedding_model: str = "text-embedding-3-small",
        cache_dir: str = "data/vector_stores"
    ):
        """
        Initialize the RAG builder.

        Args:
            embedding_model: OpenAI embedding model to use
            cache_dir: Directory to cache vector stores
        """
        self.embedding_model = embedding_model
        self.cache_dir = cache_dir
        os.makedirs(cache_dir, exist_ok=True)

        # Documents
        self.documents: Dict[str, RAGDocument] = {}

        # Vector store (lazily initialized)
        self._vector_store = None
        self._embeddings = None

        # Pattern index for pattern-based retrieval
        self.pattern_index: Dict[str, List[str]] = {}  # pattern -> doc_ids

    def _get_embeddings(self):
        """Get or create embeddings model."""
        if self._embeddings is None and HAS_LANGCHAIN:
            self._embeddings = OpenAIEmbeddings(model=self.embedding_model)
        return self._embeddings

    def add_examples(self, examples: List[Dict[str, Any]]) -> int:
        """
        Add training examples to the RAG store.

        Args:
            examples: List of dicts with question, SQL, db_id, evidence

        Returns:
            Number of examples added
        """
        added = 0
        for example in examples:
            doc = self._create_document(example)
            if doc.doc_id not in self.documents:
                self.documents[doc.doc_id] = doc
                added += 1

                # Index patterns
                for pattern in doc.patterns:
                    if pattern not in self.pattern_index:
                        self.pattern_index[pattern] = []
                    self.pattern_index[pattern].append(doc.doc_id)

        logger.info(f"Added {added} examples to RAG store (total: {len(self.documents)})")
        return added

    def _create_document(self, example: Dict[str, Any]) -> RAGDocument:
        """Create a RAG document from an example."""
        question = example.get("question", "")
        sql = example.get("SQL", "")
        db_id = example.get("db_id", "")
        evidence = example.get("evidence", "")
        difficulty = example.get("difficulty", "unknown")

        # Generate unique ID
        doc_id = hashlib.md5(f"{db_id}:{question}:{sql}".encode()).hexdigest()

        # Extract SQL patterns
        patterns = self._extract_patterns(sql)

        return RAGDocument(
            doc_id=doc_id,
            question=question,
            sql=sql,
            db_id=db_id,
            evidence=evidence,
            difficulty=difficulty,
            patterns=patterns
        )

    def _extract_patterns(self, sql: str) -> List[str]:
        """Extract SQL patterns from a query."""
        patterns = []
        sql_upper = sql.upper()

        # Aggregation patterns
        if "COUNT(" in sql_upper:
            patterns.append("COUNT")
            if "COUNT(DISTINCT" in sql_upper:
                patterns.append("COUNT_DISTINCT")
        if "SUM(" in sql_upper:
            patterns.append("SUM")
        if "AVG(" in sql_upper:
            patterns.append("AVG")
        if "MAX(" in sql_upper:
            patterns.append("MAX")
        if "MIN(" in sql_upper:
            patterns.append("MIN")

        # Join patterns
        join_count = sql_upper.count("JOIN")
        if join_count > 0:
            patterns.append("JOIN")
            if join_count == 1:
                patterns.append("SINGLE_JOIN")
            elif join_count == 2:
                patterns.append("DOUBLE_JOIN")
            elif join_count >= 3:
                patterns.append("MULTI_JOIN")
        if "LEFT JOIN" in sql_upper:
            patterns.append("LEFT_JOIN")
        if "INNER JOIN" in sql_upper or "JOIN" in sql_upper:
            patterns.append("INNER_JOIN")

        # Grouping patterns
        if "GROUP BY" in sql_upper:
            patterns.append("GROUP_BY")
            if "HAVING" in sql_upper:
                patterns.append("HAVING")

        # Filtering patterns
        if "WHERE" in sql_upper:
            patterns.append("WHERE")
            where_match = re.search(r'WHERE\s+(.+?)(?:GROUP|ORDER|LIMIT|$)', sql_upper, re.DOTALL)
            if where_match:
                where_clause = where_match.group(1)
                if " AND " in where_clause:
                    patterns.append("MULTI_CONDITION")
                if " OR " in where_clause:
                    patterns.append("OR_CONDITION")
                if "LIKE" in where_clause:
                    patterns.append("LIKE_FILTER")
                if "IN (" in where_clause:
                    patterns.append("IN_FILTER")
                if "BETWEEN" in where_clause:
                    patterns.append("BETWEEN_FILTER")

        # Sorting and limiting
        if "ORDER BY" in sql_upper:
            patterns.append("ORDER_BY")
            if "DESC" in sql_upper:
                patterns.append("ORDER_DESC")
            if "ASC" in sql_upper or "ORDER BY" in sql_upper:
                patterns.append("ORDER_ASC")
        if "LIMIT" in sql_upper:
            patterns.append("LIMIT")
            if "LIMIT 1" in sql_upper:
                patterns.append("LIMIT_1")

        # Subquery patterns
        subquery_count = sql_upper.count("SELECT") - 1
        if subquery_count > 0:
            patterns.append("SUBQUERY")
            if subquery_count >= 2:
                patterns.append("NESTED_SUBQUERY")
        if "EXISTS" in sql_upper:
            patterns.append("EXISTS")
        if "NOT EXISTS" in sql_upper:
            patterns.append("NOT_EXISTS")

        # Advanced patterns
        if "UNION" in sql_upper:
            patterns.append("UNION")
        if "INTERSECT" in sql_upper:
            patterns.append("INTERSECT")
        if "EXCEPT" in sql_upper:
            patterns.append("EXCEPT")
        if "CASE" in sql_upper:
            patterns.append("CASE")
        if "IIF(" in sql_upper or "IF(" in sql_upper:
            patterns.append("IIF")
        if "COALESCE" in sql_upper:
            patterns.append("COALESCE")
        if "DISTINCT" in sql_upper:
            patterns.append("DISTINCT")

        # Date patterns
        if "strftime" in sql.lower() or "date(" in sql.lower():
            patterns.append("DATE_FUNCTION")
        if re.search(r'\d{4}-\d{2}-\d{2}', sql):
            patterns.append("DATE_LITERAL")

        return patterns

    def build_vector_store(self) -> bool:
        """
        Build the vector store from documents.

        Returns:
            True if successful, False otherwise
        """
        if not HAS_LANGCHAIN:
            logger.warning("LangChain not available. Skipping vector store build.")
            return False

        if len(self.documents) == 0:
            logger.warning("No documents to build vector store from.")
            return False

        logger.info(f"Building vector store with {len(self.documents)} documents")

        # Create documents for FAISS
        texts = []
        metadatas = []

        for doc_id, doc in self.documents.items():
            # Create rich text representation
            text = self._create_search_text(doc)
            texts.append(text)
            metadatas.append({
                "doc_id": doc_id,
                "question": doc.question,
                "sql": doc.sql,
                "db_id": doc.db_id,
                "evidence": doc.evidence,
                "difficulty": doc.difficulty,
                "patterns": ",".join(doc.patterns)
            })

        # Build FAISS index
        embeddings = self._get_embeddings()
        self._vector_store = FAISS.from_texts(texts, embeddings, metadatas=metadatas)

        logger.info("Vector store built successfully")
        return True

    def _create_search_text(self, doc: RAGDocument) -> str:
        """Create searchable text representation of a document."""
        parts = [
            f"Question: {doc.question}",
        ]
        if doc.evidence:
            parts.append(f"Hints: {doc.evidence}")
        if doc.patterns:
            parts.append(f"Patterns: {', '.join(doc.patterns)}")
        return "\n".join(parts)

    def search(
        self,
        question: str,
        db_id: str = None,
        top_k: int = 5,
        include_cross_domain: bool = True,
        pattern_filter: List[str] = None
    ) -> List[RAGSearchResult]:
        """
        Search for similar examples.

        Args:
            question: The question to search for
            db_id: Prefer examples from this database
            top_k: Number of results to return
            include_cross_domain: Include examples from other databases
            pattern_filter: Only include examples with these patterns

        Returns:
            List of similar examples
        """
        if self._vector_store is None:
            logger.warning("Vector store not built. Using fallback search.")
            return self._fallback_search(question, db_id, top_k)

        # Search vector store
        results = []

        # First search within same database
        if db_id:
            same_domain_results = self._vector_store.similarity_search_with_score(
                question,
                k=top_k,
                filter={"db_id": db_id} if not include_cross_domain else None
            )
            results.extend(same_domain_results)

        # If not enough results, search across all databases
        if len(results) < top_k and include_cross_domain:
            all_results = self._vector_store.similarity_search_with_score(
                question,
                k=top_k
            )
            for doc, score in all_results:
                if not any(r[0].metadata["doc_id"] == doc.metadata["doc_id"] for r in results):
                    results.append((doc, score))
                    if len(results) >= top_k:
                        break

        # Convert to RAGSearchResult
        search_results = []
        for doc, score in results[:top_k]:
            meta = doc.metadata
            patterns = meta.get("patterns", "").split(",") if meta.get("patterns") else []

            # Apply pattern filter if specified
            if pattern_filter:
                if not any(p in patterns for p in pattern_filter):
                    continue

            search_results.append(RAGSearchResult(
                question=meta.get("question", ""),
                sql=meta.get("sql", ""),
                db_id=meta.get("db_id", ""),
                evidence=meta.get("evidence", ""),
                similarity_score=1 - score,  # Convert distance to similarity
                same_domain=meta.get("db_id") == db_id,
                patterns=patterns
            ))

        return search_results

    def _fallback_search(
        self,
        question: str,
        db_id: str,
        top_k: int
    ) -> List[RAGSearchResult]:
        """Fallback search using keyword matching."""
        question_lower = question.lower()
        question_words = set(question_lower.split())

        scores = []
        for doc_id, doc in self.documents.items():
            doc_words = set(doc.question.lower().split())
            overlap = len(question_words & doc_words)
            score = overlap / max(len(question_words), 1)

            # Boost same domain
            if doc.db_id == db_id:
                score *= 1.5

            scores.append((doc, score))

        # Sort by score
        scores.sort(key=lambda x: x[1], reverse=True)

        results = []
        for doc, score in scores[:top_k]:
            results.append(RAGSearchResult(
                question=doc.question,
                sql=doc.sql,
                db_id=doc.db_id,
                evidence=doc.evidence,
                similarity_score=score,
                same_domain=doc.db_id == db_id,
                patterns=doc.patterns
            ))

        return results

    def search_by_patterns(
        self,
        patterns: List[str],
        db_id: str = None,
        top_k: int = 5
    ) -> List[RAGSearchResult]:
        """
        Search for examples with specific SQL patterns.

        Args:
            patterns: SQL patterns to search for
            db_id: Prefer examples from this database
            top_k: Number of results to return

        Returns:
            List of examples with matching patterns
        """
        matching_docs = set()

        for pattern in patterns:
            if pattern in self.pattern_index:
                matching_docs.update(self.pattern_index[pattern])

        results = []
        for doc_id in matching_docs:
            if doc_id in self.documents:
                doc = self.documents[doc_id]
                pattern_overlap = len(set(patterns) & set(doc.patterns))
                score = pattern_overlap / len(patterns)

                if db_id and doc.db_id == db_id:
                    score *= 1.5

                results.append((doc, score))

        # Sort by score
        results.sort(key=lambda x: x[1], reverse=True)

        return [
            RAGSearchResult(
                question=doc.question,
                sql=doc.sql,
                db_id=doc.db_id,
                evidence=doc.evidence,
                similarity_score=score,
                same_domain=doc.db_id == db_id,
                patterns=doc.patterns
            )
            for doc, score in results[:top_k]
        ]

    def save(self, name: str) -> None:
        """
        Save the RAG store to disk.

        Args:
            name: Name for the saved store
        """
        base_path = Path(self.cache_dir) / name
        base_path.mkdir(parents=True, exist_ok=True)

        # Save documents
        docs_path = base_path / "documents.pkl"
        with open(docs_path, 'wb') as f:
            pickle.dump(self.documents, f)

        # Save pattern index
        index_path = base_path / "pattern_index.json"
        with open(index_path, 'w') as f:
            json.dump(self.pattern_index, f)

        # Save vector store if available
        if self._vector_store is not None:
            vs_path = base_path / "faiss_index"
            self._vector_store.save_local(str(vs_path))

        logger.info(f"Saved RAG store to {base_path}")

    def load(self, name: str) -> bool:
        """
        Load a RAG store from disk.

        Args:
            name: Name of the saved store

        Returns:
            True if successful, False otherwise
        """
        base_path = Path(self.cache_dir) / name

        if not base_path.exists():
            logger.warning(f"RAG store not found: {base_path}")
            return False

        # Load documents
        docs_path = base_path / "documents.pkl"
        if docs_path.exists():
            with open(docs_path, 'rb') as f:
                self.documents = pickle.load(f)

        # Load pattern index
        index_path = base_path / "pattern_index.json"
        if index_path.exists():
            with open(index_path, 'r') as f:
                self.pattern_index = json.load(f)

        # Load vector store if available
        vs_path = base_path / "faiss_index"
        if vs_path.exists() and HAS_LANGCHAIN:
            embeddings = self._get_embeddings()
            self._vector_store = FAISS.load_local(
                str(vs_path),
                embeddings,
                allow_dangerous_deserialization=True
            )

        logger.info(f"Loaded RAG store from {base_path} ({len(self.documents)} documents)")
        return True

    def get_statistics(self) -> Dict[str, Any]:
        """Get statistics about the RAG store."""
        db_counts = {}
        pattern_counts = {}
        difficulty_counts = {}

        for doc in self.documents.values():
            db_counts[doc.db_id] = db_counts.get(doc.db_id, 0) + 1
            difficulty_counts[doc.difficulty] = difficulty_counts.get(doc.difficulty, 0) + 1
            for pattern in doc.patterns:
                pattern_counts[pattern] = pattern_counts.get(pattern, 0) + 1

        return {
            "total_documents": len(self.documents),
            "documents_by_database": db_counts,
            "documents_by_difficulty": difficulty_counts,
            "pattern_distribution": dict(sorted(pattern_counts.items(), key=lambda x: -x[1])[:20]),
            "unique_patterns": len(self.pattern_index),
            "has_vector_store": self._vector_store is not None
        }


def build_rag_store(
    examples: List[Dict[str, Any]],
    output_dir: str,
    name: str = "default"
) -> Dict[str, Any]:
    """
    Build a RAG store from training examples.

    Args:
        examples: Training examples
        output_dir: Directory to save the store
        name: Name for the store

    Returns:
        Statistics about the built store
    """
    builder = RAGBuilder(cache_dir=output_dir)
    builder.add_examples(examples)
    builder.build_vector_store()
    builder.save(name)

    return builder.get_statistics()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)

    # Load dev examples
    dev_path = "/Users/Lenovo1/Desktop/bird-poc/data/bird/dev/dev.json"
    with open(dev_path, 'r') as f:
        dev_examples = json.load(f)

    # Build RAG store
    output_dir = "/Users/Lenovo1/Desktop/bird-poc/atomic_operation_experiment/data/vector_stores"
    stats = build_rag_store(dev_examples, output_dir, "financial_rag")
    print(f"Built RAG store: {stats}")

    # Test search
    builder = RAGBuilder(cache_dir=output_dir)
    builder.load("financial_rag")

    results = builder.search(
        "How many customers have gold credit cards?",
        db_id="financial",
        top_k=3
    )
    print(f"\nSearch results:")
    for r in results:
        print(f"  - {r.question[:80]}... (score: {r.similarity_score:.3f})")
