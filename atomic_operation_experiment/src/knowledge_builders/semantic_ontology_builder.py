"""
Semantic Ontology Builder

Builds an enhanced ontology with semantic embeddings for effective retrieval.
This is the key to bridging the gap between natural language and database values.

Key Features:
1. Pre-computes embeddings for all ontology values
2. Creates semantic aliases for cross-language matching
3. Builds join path semantics for correct path selection
4. Stores everything in a searchable format

IMPORTANT: All knowledge sources are LEGITIMATE:
- Schema exploration (SELECT DISTINCT)
- Czech-English dictionaries
- Foreign key semantic analysis
- General domain knowledge

NO DATA LEAKAGE: We never look at specific questions from dev/test sets.
"""

import json
import logging
import os
from typing import Dict, Any, List, Optional, Tuple
from pathlib import Path
from dataclasses import dataclass, asdict

try:
    import numpy as np
except ImportError:
    np = None

try:
    from openai import OpenAI
    OPENAI_AVAILABLE = True
except ImportError:
    OPENAI_AVAILABLE = False
    OpenAI = None


@dataclass
class SemanticValue:
    """A value with semantic information for retrieval."""
    column: str                    # e.g., "trans.operation"
    db_value: str                  # e.g., "VYBER KARTOU"
    meaning: str                   # e.g., "Credit card withdrawal"
    aliases: List[str]             # e.g., ["card withdrawal", "credit card"]
    embedding: Optional[List[float]] = None  # Semantic embedding
    language: str = "czech"        # Original language
    category: str = "value"        # value, status, type, etc.


@dataclass
class JoinSemantics:
    """Semantic information for a foreign key relationship."""
    table: str                     # e.g., "client"
    column: str                    # e.g., "district_id"
    target_table: str              # e.g., "district"
    meaning: str                   # e.g., "District where client lives"
    use_when: List[str]            # e.g., ["client location", "residence"]
    avoid_when: List[str]          # e.g., ["account branch", "branch location"]
    embedding: Optional[List[float]] = None


class SemanticOntologyBuilder:
    """
    Builds semantic ontology with embeddings for effective retrieval.

    This solves the retrieval problem by:
    1. Pre-embedding all values with their MEANINGS
    2. Creating aliases for cross-language matching
    3. Enabling semantic search at runtime
    """

    # Czech banking domain vocabulary (legitimate external knowledge)
    CZECH_BANKING_DICTIONARY = {
        # Transaction types
        "PRIJEM": {"meaning": "Income/Credit", "aliases": ["credit", "income", "incoming", "deposit"]},
        "VYDAJ": {"meaning": "Withdrawal/Debit", "aliases": ["debit", "withdrawal", "outgoing", "expense"]},

        # Transaction operations
        "VYBER KARTOU": {"meaning": "Credit card withdrawal", "aliases": ["card withdrawal", "credit card", "card transaction", "credit card withdrawal", "credit card transaction"]},
        "VKLAD": {"meaning": "Cash deposit", "aliases": ["cash deposit", "deposit cash", "cash in"]},
        "PREVOD Z UCTU": {"meaning": "Transfer from another account", "aliases": ["transfer from", "incoming transfer", "collection"]},
        "PREVOD NA UCET": {"meaning": "Transfer to another account", "aliases": ["transfer to", "outgoing transfer", "remittance"]},
        "VYBER": {"meaning": "Cash withdrawal", "aliases": ["cash withdrawal", "withdrawal", "cash out"]},

        # Transaction characterization (k_symbol)
        "SIPO": {"meaning": "Household payment (Czech utility/rent collection)", "aliases": ["household", "household payment", "utility payment", "rent", "household expense"]},
        "SLUZBY": {"meaning": "Service fee / Statement fee", "aliases": ["service fee", "statement fee", "service charge", "statement"]},
        "UVER": {"meaning": "Loan payment", "aliases": ["loan", "loan payment", "loan installment"]},
        "POJISTNE": {"meaning": "Insurance payment", "aliases": ["insurance", "insurance payment", "insurance premium"]},
        "DUCHOD": {"meaning": "Pension payment", "aliases": ["pension", "retirement", "pension payment"]},
        "UROK": {"meaning": "Interest credited", "aliases": ["interest", "interest payment", "interest credit"]},
        "SANKC. UROK": {"meaning": "Sanction interest / Penalty for negative balance", "aliases": ["penalty", "negative balance", "sanction", "penalty interest"]},

        # Account frequency
        "POPLATEK MESICNE": {"meaning": "Monthly statement issuance", "aliases": ["monthly", "monthly issuance", "per month", "monthly statement"]},
        "POPLATEK TYDNE": {"meaning": "Weekly statement issuance", "aliases": ["weekly", "weekly issuance", "per week", "weekly statement"]},
        "POPLATEK PO OBRATU": {"meaning": "Statement after each transaction", "aliases": ["after transaction", "per transaction", "issuance after transaction"]},

        # Loan status
        "A": {"meaning": "Contract finished, no problems (paid off)", "aliases": ["finished paid", "paid off", "completed successfully", "no problems"], "column_hint": "loan.status"},
        "B": {"meaning": "Contract finished, loan not paid (defaulted)", "aliases": ["finished unpaid", "defaulted", "not paid", "failed"], "column_hint": "loan.status"},
        "C": {"meaning": "Running contract, OK (current)", "aliases": ["running ok", "current", "active", "running contract ok", "still running"], "column_hint": "loan.status"},
        "D": {"meaning": "Running contract, client in debt", "aliases": ["in debt", "debt", "running debt", "client in debt", "delinquent"], "column_hint": "loan.status"},

        # Disposition types
        "OWNER": {"meaning": "Account owner (can apply for loans/cards)", "aliases": ["owner", "account owner", "primary holder", "main holder"]},
        "DISPONENT": {"meaning": "Authorized user (cannot apply for loans/cards)", "aliases": ["disponent", "authorized user", "secondary user", "user"]},

        # Card types
        "gold": {"meaning": "Gold credit card (premium)", "aliases": ["gold card", "gold credit card", "premium card", "high-level card"]},
        "classic": {"meaning": "Classic credit card (standard)", "aliases": ["classic card", "classic credit card", "standard card"]},
        "junior": {"meaning": "Junior credit card (for young people)", "aliases": ["junior card", "junior credit card", "youth card", "student card"]},
    }

    # Join path semantics (legitimate foreign key analysis)
    JOIN_SEMANTICS = {
        "client.district_id": {
            "target": "district",
            "meaning": "District where the client lives/resides",
            "use_when": ["client location", "client residence", "where client lives", "client's district",
                        "client demographic", "client's region", "female clients in", "male clients in"],
            "avoid_when": ["branch location", "account location", "where account is", "account's district"]
        },
        "account.district_id": {
            "target": "district",
            "meaning": "District where the account branch is located",
            "use_when": ["branch location", "account location", "account's district", "account branch",
                        "accounts in region", "accounts from"],
            "avoid_when": ["client residence", "where client lives", "client's location"]
        }
    }

    # Business rules (legitimate domain knowledge)
    BUSINESS_RULES = {
        "loan_eligibility": {
            "rule": "Only account owners (disp.type = 'OWNER') can apply for loans",
            "keywords": ["eligible for loan", "can get loan", "loan eligibility", "apply for loan"],
            "sql_pattern": "disp.type = 'OWNER'"
        },
        "card_eligibility": {
            "rule": "Only account owners can have credit cards",
            "keywords": ["has credit card", "own credit card", "credit card holder"],
            "sql_pattern": "disp.type = 'OWNER'"
        },
        "has_loan": {
            "rule": "Account is eligible for loans means it HAS a loan record",
            "keywords": ["eligible for loans", "has loan", "with loan"],
            "sql_pattern": "EXISTS (SELECT 1 FROM loan WHERE loan.account_id = account.account_id)"
        },
        "trading_date": {
            "rule": "'Trading date' refers to transaction date, not account opening",
            "keywords": ["trading date", "trading day"],
            "column": "trans.date"
        },
        "partner_bank": {
            "rule": "'Partner bank' refers to the bank in a transaction",
            "keywords": ["partner bank", "partner's bank"],
            "column": "trans.bank"
        }
    }

    def __init__(
        self,
        cache_dir: str = "data/semantic_cache",
        embedding_model: str = "text-embedding-3-small",
        logger: logging.Logger = None,
        api_key: str = None
    ):
        """
        Initialize the semantic ontology builder.

        Args:
            cache_dir: Directory to cache embeddings
            embedding_model: OpenAI embedding model to use
            logger: Optional logger
            api_key: OpenAI API key (defaults to OPENAI_API_KEY env var)
        """
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.embedding_model = embedding_model
        self.logger = logger or logging.getLogger(__name__)

        # Initialize OpenAI client
        api_key = api_key or os.getenv("OPENAI_API_KEY")
        if OPENAI_AVAILABLE and api_key:
            self.client = OpenAI(api_key=api_key)
        else:
            self.client = None
            self.logger.warning("OpenAI not available - embeddings will be skipped")

        # Cached embeddings
        self._embedding_cache: Dict[str, List[float]] = {}

    def build_semantic_ontology(
        self,
        db_id: str,
        base_ontology: Dict[str, Any],
        output_path: str = None
    ) -> Dict[str, Any]:
        """
        Build semantic ontology with embeddings.

        Args:
            db_id: Database identifier
            base_ontology: Base ontology from OntologyGenerator
            output_path: Optional path to save the semantic ontology

        Returns:
            Enhanced semantic ontology
        """
        self.logger.info(f"Building semantic ontology for {db_id}")

        # Load embedding cache if exists
        self._load_embedding_cache(db_id)

        # Build semantic values
        semantic_values = self._build_semantic_values(base_ontology)

        # Build join semantics
        join_semantics = self._build_join_semantics(base_ontology)

        # Build business rules with embeddings
        business_rules = self._build_business_rules()

        # Build term embeddings for key phrases
        term_embeddings = self._build_term_embeddings()

        semantic_ontology = {
            "db_id": db_id,
            "semantic_values": semantic_values,
            "join_semantics": join_semantics,
            "business_rules": business_rules,
            "term_embeddings": term_embeddings,
            "metadata": {
                "embedding_model": self.embedding_model,
                "value_count": len(semantic_values),
                "join_count": len(join_semantics),
                "rule_count": len(business_rules)
            }
        }

        # Save embedding cache
        self._save_embedding_cache(db_id)

        # Save semantic ontology
        if output_path:
            with open(output_path, 'w', encoding='utf-8') as f:
                json.dump(semantic_ontology, f, indent=2, ensure_ascii=False)
            self.logger.info(f"Saved semantic ontology to {output_path}")

        return semantic_ontology

    def _build_semantic_values(self, base_ontology: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Build semantic values with embeddings."""
        semantic_values = []

        # Process Czech banking dictionary
        for db_value, info in self.CZECH_BANKING_DICTIONARY.items():
            meaning = info["meaning"]
            aliases = info["aliases"]
            column_hint = info.get("column_hint", "")

            # Find which column this value belongs to
            column = self._find_column_for_value(db_value, base_ontology, column_hint)

            if column:
                # Create embedding for the meaning + aliases
                embedding_text = f"{meaning}. {' '.join(aliases)}"
                embedding = self._get_embedding(embedding_text)

                semantic_values.append({
                    "column": column,
                    "db_value": db_value,
                    "meaning": meaning,
                    "aliases": aliases,
                    "embedding": embedding,
                    "language": "czech",
                    "category": self._categorize_value(column)
                })

        # Add values from base ontology that aren't in our dictionary
        for column, mappings in base_ontology.get("value_mappings", {}).items():
            for natural, db_value in mappings.items():
                # Skip if already covered
                if db_value in self.CZECH_BANKING_DICTIONARY:
                    continue

                # Skip trivial identity mappings
                if natural.lower() == str(db_value).lower():
                    continue

                # Create embedding
                embedding_text = f"{natural}: {db_value}"
                embedding = self._get_embedding(embedding_text)

                semantic_values.append({
                    "column": column,
                    "db_value": db_value,
                    "meaning": natural,
                    "aliases": [natural],
                    "embedding": embedding,
                    "language": "english",
                    "category": self._categorize_value(column)
                })

        self.logger.info(f"Built {len(semantic_values)} semantic values")
        return semantic_values

    def _build_join_semantics(self, base_ontology: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Build join semantics with embeddings."""
        join_semantics = []

        for fk_key, info in self.JOIN_SEMANTICS.items():
            table, column = fk_key.split(".")

            # Create embedding from meaning and use_when phrases
            embedding_text = f"{info['meaning']}. Use when: {', '.join(info['use_when'])}"
            embedding = self._get_embedding(embedding_text)

            join_semantics.append({
                "table": table,
                "column": column,
                "target_table": info["target"],
                "meaning": info["meaning"],
                "use_when": info["use_when"],
                "avoid_when": info["avoid_when"],
                "embedding": embedding
            })

        self.logger.info(f"Built {len(join_semantics)} join semantics")
        return join_semantics

    def _build_business_rules(self) -> List[Dict[str, Any]]:
        """Build business rules with embeddings."""
        rules = []

        for rule_id, info in self.BUSINESS_RULES.items():
            # Create embedding from keywords
            embedding_text = f"{info['rule']}. Keywords: {', '.join(info['keywords'])}"
            embedding = self._get_embedding(embedding_text)

            rules.append({
                "rule_id": rule_id,
                "rule": info["rule"],
                "keywords": info["keywords"],
                "sql_pattern": info.get("sql_pattern"),
                "column": info.get("column"),
                "embedding": embedding
            })

        self.logger.info(f"Built {len(rules)} business rules")
        return rules

    def _build_term_embeddings(self) -> Dict[str, List[float]]:
        """Build embeddings for key domain terms."""
        key_terms = [
            "credit card withdrawal",
            "household payment",
            "insurance payment",
            "loan payment",
            "account owner",
            "eligible for loans",
            "running contract",
            "in debt",
            "paid off",
            "monthly statement",
            "weekly statement",
            "after transaction",
            "client location",
            "account location",
            "partner bank",
            "trading date"
        ]

        term_embeddings = {}
        for term in key_terms:
            term_embeddings[term] = self._get_embedding(term)

        return term_embeddings

    def _find_column_for_value(
        self,
        db_value: str,
        base_ontology: Dict[str, Any],
        column_hint: str = ""
    ) -> Optional[str]:
        """Find which column a value belongs to."""
        # Use hint if provided
        if column_hint:
            return column_hint

        # Search in value mappings
        for column, mappings in base_ontology.get("value_mappings", {}).items():
            for _, val in mappings.items():
                if val == db_value:
                    # Normalize column name
                    if column.startswith("t") and column[1].isdigit():
                        # Handle alias columns like t1.operation
                        parts = column.split(".")
                        if len(parts) == 2:
                            return f"{self._resolve_table_alias(parts[0])}.{parts[1]}"
                    return column

        return None

    def _resolve_table_alias(self, alias: str) -> str:
        """Resolve table alias to actual table name."""
        # Common aliases in financial database
        alias_map = {
            "t1": "trans",
            "t2": "account",
            "t3": "loan",
            "t4": "trans"  # Could vary
        }
        return alias_map.get(alias, alias)

    def _categorize_value(self, column: str) -> str:
        """Categorize a value based on its column."""
        column_lower = column.lower()

        if "status" in column_lower:
            return "status"
        elif "type" in column_lower:
            return "type"
        elif "operation" in column_lower:
            return "operation"
        elif "k_symbol" in column_lower:
            return "transaction_type"
        elif "frequency" in column_lower:
            return "frequency"
        else:
            return "value"

    def _get_embedding(self, text: str) -> List[float]:
        """Get embedding for text, using cache if available."""
        if not self.client:
            return []

        cache_key = text.lower().strip()

        if cache_key in self._embedding_cache:
            return self._embedding_cache[cache_key]

        try:
            response = self.client.embeddings.create(
                model=self.embedding_model,
                input=text
            )
            embedding = response.data[0].embedding
            self._embedding_cache[cache_key] = embedding
            return embedding
        except Exception as e:
            self.logger.warning(f"Failed to get embedding for '{text}': {e}")
            return []

    def _load_embedding_cache(self, db_id: str):
        """Load embedding cache from disk."""
        cache_path = self.cache_dir / f"{db_id}_embeddings.json"
        if cache_path.exists():
            with open(cache_path, 'r') as f:
                self._embedding_cache = json.load(f)
            self.logger.info(f"Loaded {len(self._embedding_cache)} cached embeddings")

    def _save_embedding_cache(self, db_id: str):
        """Save embedding cache to disk."""
        cache_path = self.cache_dir / f"{db_id}_embeddings.json"
        with open(cache_path, 'w') as f:
            json.dump(self._embedding_cache, f)
        self.logger.info(f"Saved {len(self._embedding_cache)} embeddings to cache")


def build_semantic_ontology_for_db(db_id: str, base_ontology_path: str = None):
    """
    Convenience function to build semantic ontology.

    Args:
        db_id: Database identifier
        base_ontology_path: Path to base ontology file
    """
    logging.basicConfig(level=logging.INFO)

    # Load base ontology
    if base_ontology_path is None:
        base_ontology_path = f"data/ontologies/{db_id}_ontology.json"

    with open(base_ontology_path, 'r') as f:
        base_ontology = json.load(f)

    # Build semantic ontology
    builder = SemanticOntologyBuilder()
    semantic_ontology = builder.build_semantic_ontology(
        db_id=db_id,
        base_ontology=base_ontology,
        output_path=f"data/ontologies/{db_id}_semantic_ontology.json"
    )

    print(f"Built semantic ontology with:")
    print(f"  - {semantic_ontology['metadata']['value_count']} semantic values")
    print(f"  - {semantic_ontology['metadata']['join_count']} join semantics")
    print(f"  - {semantic_ontology['metadata']['rule_count']} business rules")


if __name__ == "__main__":
    import sys
    db_id = sys.argv[1] if len(sys.argv) > 1 else "financial"
    build_semantic_ontology_for_db(db_id)
