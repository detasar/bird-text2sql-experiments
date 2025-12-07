"""Embedding utilities for RAG-based schema retrieval.

Uses OpenAI embeddings for high-quality semantic search.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
from dotenv import load_dotenv

from src.schema_extractor import DatabaseSchema, TableInfo

load_dotenv()


@dataclass
class SchemaEmbedding:
    """Embedded schema element."""

    text: str
    table_name: str
    column_name: Optional[str] = None  # None if table-level
    embedding: Optional[np.ndarray] = None

    @property
    def is_table(self) -> bool:
        """Check if this is a table-level embedding."""
        return self.column_name is None


class SchemaEmbedder:
    """Embed database schema elements for retrieval using OpenAI."""

    def __init__(self, model_name: str = "text-embedding-3-small"):
        """Initialize embedder.

        Args:
            model_name: OpenAI embedding model name.
        """
        from openai import OpenAI

        self.client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
        self.model_name = model_name

    def create_table_text(self, table_info: TableInfo) -> str:
        """Create text description of a table for embedding.

        Args:
            table_info: Table metadata.

        Returns:
            Text description.
        """
        columns_str = ", ".join(
            f"{col.name} ({col.data_type})"
            for col in table_info.columns
        )

        fk_str = ""
        if table_info.foreign_keys:
            fk_str = " References: " + ", ".join(
                f"{fk.ref_table}.{fk.ref_column}"
                for fk in table_info.foreign_keys
            )

        return f"Table {table_info.name} with columns: {columns_str}.{fk_str}"

    def create_column_text(self, table_name: str, col_name: str, col_type: str) -> str:
        """Create text description of a column for embedding.

        Args:
            table_name: Table name.
            col_name: Column name.
            col_type: Column data type.

        Returns:
            Text description.
        """
        return f"Column {col_name} of type {col_type} in table {table_name}"

    def embed_schema(self, schema: DatabaseSchema) -> List[SchemaEmbedding]:
        """Embed all schema elements.

        Args:
            schema: Database schema.

        Returns:
            List of schema embeddings.
        """
        # Create texts for all elements
        texts = []
        elements = []

        for table_name, table_info in schema.tables.items():
            # Table-level embedding
            table_text = self.create_table_text(table_info)
            texts.append(table_text)
            elements.append(SchemaEmbedding(
                text=table_text,
                table_name=table_name,
            ))

            # Column-level embeddings
            for col in table_info.columns:
                col_text = self.create_column_text(table_name, col.name, col.data_type)
                texts.append(col_text)
                elements.append(SchemaEmbedding(
                    text=col_text,
                    table_name=table_name,
                    column_name=col.name,
                ))

        # Batch embed with OpenAI (handles batching internally)
        vectors = self._embed_batch(texts)

        for elem, vec in zip(elements, vectors):
            elem.embedding = vec

        return elements

    def _embed_batch(self, texts: List[str]) -> List[np.ndarray]:
        """Embed a batch of texts using OpenAI API.

        Args:
            texts: List of texts to embed.

        Returns:
            List of embedding vectors.
        """
        response = self.client.embeddings.create(
            model=self.model_name,
            input=texts,
        )

        # Sort by index to maintain order
        embeddings = sorted(response.data, key=lambda x: x.index)
        return [np.array(e.embedding) for e in embeddings]

    def embed_query(self, query: str) -> np.ndarray:
        """Embed a query string.

        Args:
            query: Query text.

        Returns:
            Embedding vector.
        """
        response = self.client.embeddings.create(
            model=self.model_name,
            input=query,
        )
        return np.array(response.data[0].embedding)


class SchemaRetriever:
    """Retrieve relevant schema elements using embeddings."""

    def __init__(self, embeddings: List[SchemaEmbedding]):
        """Initialize retriever.

        Args:
            embeddings: List of schema embeddings.
        """
        self.embeddings = embeddings
        self._build_index()

    def _build_index(self) -> None:
        """Build FAISS index for fast retrieval."""
        import faiss

        # Stack all embeddings
        vectors = np.array([e.embedding for e in self.embeddings]).astype('float32')

        # Normalize for cosine similarity
        faiss.normalize_L2(vectors)

        # Build index
        self.index = faiss.IndexFlatIP(vectors.shape[1])  # Inner product = cosine after normalization
        self.index.add(vectors)

    def retrieve(
        self,
        query_embedding: np.ndarray,
        top_k: int = 10,
        table_only: bool = False,
    ) -> List[Tuple[SchemaEmbedding, float]]:
        """Retrieve top-k relevant schema elements.

        Args:
            query_embedding: Query embedding vector.
            top_k: Number of results to return.
            table_only: Only return table-level embeddings.

        Returns:
            List of (embedding, score) tuples.
        """
        import faiss

        # Normalize query
        query_vec = query_embedding.reshape(1, -1).astype('float32')
        faiss.normalize_L2(query_vec)

        # Search
        scores, indices = self.index.search(query_vec, top_k * 2)  # Get more to filter

        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0:
                continue

            emb = self.embeddings[idx]

            if table_only and not emb.is_table:
                continue

            results.append((emb, float(score)))

            if len(results) >= top_k:
                break

        return results

    def get_relevant_tables(
        self,
        query_embedding: np.ndarray,
        top_k: int = 5,
    ) -> List[str]:
        """Get names of top-k relevant tables.

        Args:
            query_embedding: Query embedding vector.
            top_k: Number of tables to return.

        Returns:
            List of table names.
        """
        # Get more results and deduplicate by table
        results = self.retrieve(query_embedding, top_k=top_k * 3)

        seen_tables = set()
        tables = []

        for emb, score in results:
            if emb.table_name not in seen_tables:
                seen_tables.add(emb.table_name)
                tables.append(emb.table_name)

            if len(tables) >= top_k:
                break

        return tables


class SchemaIndex:
    """Persistent schema index for a database."""

    def __init__(self, db_id: str, embedder: Optional[SchemaEmbedder] = None):
        """Initialize schema index.

        Args:
            db_id: Database identifier.
            embedder: Schema embedder (creates default if not provided).
        """
        self.db_id = db_id
        self.embedder = embedder or SchemaEmbedder()
        self.embeddings: List[SchemaEmbedding] = []
        self.retriever: Optional[SchemaRetriever] = None

    def build(self, schema: DatabaseSchema) -> None:
        """Build index from schema.

        Args:
            schema: Database schema to index.
        """
        self.embeddings = self.embedder.embed_schema(schema)
        self.retriever = SchemaRetriever(self.embeddings)

    def query(self, question: str, top_k: int = 5) -> List[str]:
        """Query for relevant tables.

        Args:
            question: Natural language question.
            top_k: Number of tables to return.

        Returns:
            List of relevant table names.
        """
        if not self.retriever:
            raise ValueError("Index not built. Call build() first.")

        query_emb = self.embedder.embed_query(question)
        return self.retriever.get_relevant_tables(query_emb, top_k)

    def query_with_scores(
        self, question: str, top_k: int = 10
    ) -> List[Tuple[str, str, float]]:
        """Query with detailed scores.

        Args:
            question: Natural language question.
            top_k: Number of results.

        Returns:
            List of (table_name, element_text, score) tuples.
        """
        if not self.retriever:
            raise ValueError("Index not built. Call build() first.")

        query_emb = self.embedder.embed_query(question)
        results = self.retriever.retrieve(query_emb, top_k)

        return [
            (emb.table_name, emb.text, score)
            for emb, score in results
        ]


if __name__ == "__main__":
    from rich.console import Console
    from rich.table import Table as RichTable

    from src.data_loader import BirdDataLoader
    from src.schema_extractor import SchemaExtractor

    console = Console()

    # Load financial schema
    loader = BirdDataLoader()
    db_path = loader.get_database_path("financial")

    console.print("\n[bold]Building Schema Index...[/bold]")

    extractor = SchemaExtractor()
    schema = extractor.extract(db_path, "financial")

    # Build index
    index = SchemaIndex("financial")
    index.build(schema)

    console.print(f"[green]Indexed {len(index.embeddings)} elements[/green]")

    # Test queries
    test_questions = [
        "How many accounts are in Prague region?",
        "What is the average loan amount?",
        "List customers with gold cards",
        "Show transactions from 1998",
    ]

    for question in test_questions:
        console.print(f"\n[cyan]Q:[/cyan] {question}")

        results = index.query_with_scores(question, top_k=5)

        table = RichTable(show_header=True)
        table.add_column("Table", style="yellow")
        table.add_column("Element", style="dim")
        table.add_column("Score", style="green")

        for table_name, text, score in results:
            table.add_row(table_name, text[:50] + "...", f"{score:.3f}")

        console.print(table)

        # Show retrieved tables
        tables = index.query(question, top_k=3)
        console.print(f"[bold]Retrieved tables:[/bold] {', '.join(tables)}")
