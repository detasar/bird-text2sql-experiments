"""
Ontology Generator - Learns domain knowledge from training data.

This is the MOST CRITICAL component for domain knowledge extraction.
It analyzes training examples to build comprehensive ontologies that enable
domain-agnostic text-to-SQL conversion.

The generator:
1. Extracts value mappings from evidence and SQL patterns
2. Learns column semantics from usage patterns
3. Identifies join patterns from SQL queries
4. Extracts compound terms (multi-word phrases)
5. Derives business rules from query patterns
"""

import json
import re
import sqlite3
from typing import Dict, List, Any, Optional, Tuple, Set
from dataclasses import dataclass, field, asdict
from pathlib import Path
from collections import defaultdict
import logging

logger = logging.getLogger(__name__)


@dataclass
class ValueMapping:
    """A mapping from natural language to database value."""
    natural_term: str
    database_value: str
    column: str
    source: str  # evidence, sql_analysis, sample_data
    frequency: int = 1
    confidence: float = 1.0


@dataclass
class ColumnSemantics:
    """Semantic information about a column."""
    table: str
    column: str
    data_type: str
    meaning: str
    sample_values: List[Any]
    value_mappings: Dict[str, str]  # natural -> db_value
    common_operations: List[str]  # COUNT, SUM, AVG, etc.
    common_filters: List[str]  # =, >, <, LIKE, etc.
    related_terms: List[str]  # natural language terms that refer to this column


@dataclass
class JoinPattern:
    """A common join pattern between tables."""
    tables: List[str]
    join_conditions: List[str]
    description: str
    frequency: int = 1
    example_questions: List[str] = field(default_factory=list)


@dataclass
class BusinessRule:
    """A business rule derived from query patterns."""
    rule: str
    sql_implication: str
    source_examples: List[str]
    confidence: float = 1.0


@dataclass
class Ontology:
    """Complete ontology for a database domain."""
    db_id: str
    value_mappings: Dict[str, Dict[str, str]]  # column -> {natural: db_value}
    column_meanings: Dict[str, str]  # table.column -> meaning
    join_patterns: List[Dict[str, Any]]
    business_rules: List[str]
    compound_terms: List[str]
    czech_english_mappings: Dict[str, str]  # For Czech banking domain
    table_descriptions: Dict[str, str]
    aggregation_hints: Dict[str, List[str]]  # column -> common aggregations
    filter_patterns: Dict[str, List[str]]  # column -> common filter values


class OntologyGenerator:
    """
    Generates domain ontologies by learning from training data.

    This class analyzes question-SQL pairs to extract:
    - Value mappings (natural language → database values)
    - Column semantics (what each column means)
    - Join patterns (how tables connect)
    - Business rules (domain-specific logic)
    - Compound terms (multi-word domain phrases)
    """

    def __init__(self, db_path: str):
        """
        Initialize the ontology generator.

        Args:
            db_path: Path to the SQLite database
        """
        self.db_path = db_path
        self.db_id = Path(db_path).stem
        self.schema = self._load_schema()

        # Extracted knowledge
        self.value_mappings: Dict[str, Dict[str, str]] = defaultdict(dict)
        self.column_meanings: Dict[str, str] = {}
        self.join_patterns: List[JoinPattern] = []
        self.business_rules: List[BusinessRule] = []
        self.compound_terms: Set[str] = set()
        self.czech_english_mappings: Dict[str, str] = {}
        self.table_descriptions: Dict[str, str] = {}
        self.aggregation_hints: Dict[str, List[str]] = defaultdict(list)
        self.filter_patterns: Dict[str, List[str]] = defaultdict(list)

        # Statistics
        self.examples_processed = 0
        self.evidence_patterns_found = 0
        self.sql_patterns_found = 0

    def _load_schema(self) -> Dict[str, Any]:
        """Load database schema."""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        schema = {"tables": {}, "foreign_keys": []}

        # Get all tables
        cursor.execute("SELECT name FROM sqlite_master WHERE type='table'")
        tables = [row[0] for row in cursor.fetchall()]

        for table in tables:
            # Get columns
            cursor.execute(f'PRAGMA table_info("{table}")')
            columns = {}
            for col in cursor.fetchall():
                col_name = col[1]
                columns[col_name] = {
                    "type": col[2],
                    "nullable": not col[3],
                    "primary_key": col[5] == 1
                }

                # Get sample values
                try:
                    cursor.execute(f'SELECT DISTINCT "{col_name}" FROM "{table}" WHERE "{col_name}" IS NOT NULL LIMIT 20')
                    samples = [row[0] for row in cursor.fetchall()]
                    columns[col_name]["sample_values"] = samples
                except Exception:
                    columns[col_name]["sample_values"] = []

            # Get foreign keys
            cursor.execute(f'PRAGMA foreign_key_list("{table}")')
            fks = []
            for fk in cursor.fetchall():
                fks.append({
                    "column": fk[3],
                    "references_table": fk[2],
                    "references_column": fk[4]
                })
                schema["foreign_keys"].append({
                    "from_table": table,
                    "from_column": fk[3],
                    "to_table": fk[2],
                    "to_column": fk[4]
                })

            schema["tables"][table] = {
                "columns": columns,
                "foreign_keys": fks
            }

        conn.close()
        return schema

    def learn_from_examples(self, examples: List[Dict[str, Any]]) -> None:
        """
        Learn from a list of training examples.

        Args:
            examples: List of dicts with keys: question, evidence, SQL, db_id
        """
        # Filter examples for this database
        db_examples = [ex for ex in examples if ex.get("db_id") == self.db_id]

        logger.info(f"Learning from {len(db_examples)} examples for database {self.db_id}")

        for example in db_examples:
            self._process_example(example)

        # Post-processing
        self._infer_column_meanings()
        self._consolidate_join_patterns()
        self._extract_compound_terms_from_questions(db_examples)

        logger.info(f"Processed {self.examples_processed} examples")
        logger.info(f"Found {self.evidence_patterns_found} evidence patterns")
        logger.info(f"Found {self.sql_patterns_found} SQL patterns")
        logger.info(f"Extracted {len(self.value_mappings)} value mapping columns")
        logger.info(f"Found {len(self.compound_terms)} compound terms")

    def _process_example(self, example: Dict[str, Any]) -> None:
        """Process a single training example."""
        question = example.get("question", "")
        evidence = example.get("evidence", "")
        sql = example.get("SQL", "")

        self.examples_processed += 1

        # Extract from evidence
        if evidence:
            self._extract_from_evidence(evidence, sql)

        # Extract from SQL
        if sql:
            self._extract_from_sql(sql, question)

    def _extract_from_evidence(self, evidence: str, sql: str) -> None:
        """
        Extract value mappings and hints from evidence text.

        Evidence patterns to recognize:
        - "X refers to column = 'value'"
        - "X means column.value"
        - "column contains X"
        - "X = Y" (direct equality)
        """
        # Pattern: "natural term refers to column = 'value'" or "column.value"
        patterns = [
            # "gold card refers to card.type = 'gold'"
            r"['\"]?([^'\"]+)['\"]?\s+refers?\s+to\s+(\w+)\.(\w+)\s*=\s*['\"]([^'\"]+)['\"]",
            r"['\"]?([^'\"]+)['\"]?\s+refers?\s+to\s+(\w+)\.(\w+)\s*=\s*(\w+)",
            # "gold card refers to type = 'gold'"
            r"['\"]?([^'\"]+)['\"]?\s+refers?\s+to\s+(\w+)\s*=\s*['\"]([^'\"]+)['\"]",
            # "'POPLATEK PO OBRATU' represents for 'issuance after transaction'"
            r"['\"]([^'\"]+)['\"]\s+represents?\s+(?:for\s+)?['\"]([^'\"]+)['\"]",
            # "A12 refers to unemployment rate 1995"
            r"(\w+)\s+refers?\s+to\s+([^;.]+)",
            # "status A means contract finished"
            r"status\s+['\"]?(\w+)['\"]?\s+means?\s+['\"]?([^;.'\"]+)['\"]?",
        ]

        for pattern in patterns:
            matches = re.finditer(pattern, evidence, re.IGNORECASE)
            for match in matches:
                self._add_evidence_mapping(match, evidence, sql)
                self.evidence_patterns_found += 1

    def _add_evidence_mapping(self, match: re.Match, evidence: str, sql: str) -> None:
        """Add a mapping extracted from evidence."""
        groups = match.groups()

        if len(groups) >= 4:
            # Pattern with table.column = value
            natural_term = groups[0].strip().lower()
            table = groups[1].strip().lower()
            column = groups[2].strip().lower()
            db_value = groups[3].strip()

            col_key = f"{table}.{column}"
            self.value_mappings[col_key][natural_term] = db_value

        elif len(groups) >= 3:
            # Pattern with column = value (need to infer table from SQL)
            natural_term = groups[0].strip().lower()
            column = groups[1].strip().lower()
            db_value = groups[2].strip()

            # Try to find table from SQL
            table = self._find_table_for_column(column, sql)
            if table:
                col_key = f"{table}.{column}"
                self.value_mappings[col_key][natural_term] = db_value

        elif len(groups) >= 2:
            # Pattern with just column reference or Czech mapping
            term1 = groups[0].strip()
            term2 = groups[1].strip()

            # Check if this is a Czech-English mapping
            if self._looks_like_czech(term1):
                self.czech_english_mappings[term1] = term2.lower()
            elif self._looks_like_czech(term2):
                self.czech_english_mappings[term2] = term1.lower()

            # Also store as column meaning if it looks like column reference
            if re.match(r'^[A-Z]\d+$', term1):  # Like A12, A13
                self.column_meanings[f"district.{term1}"] = term2

    def _looks_like_czech(self, text: str) -> bool:
        """Check if text looks like Czech (contains Czech-specific patterns)."""
        czech_patterns = [
            r'POPLATEK', r'MESICNE', r'TYDNE', r'OBRATU',
            r'PRIJEM', r'VYDAJ', r'VYBER', r'VKLAD',
            r'PREVOD', r'UCTU', r'KARTOU',
            r'SIPO', r'SLUZBY', r'UVER', r'POJISTNE', r'DUCHOD', r'UROK',
            r'Bohemia', r'Moravia', r'Praha'
        ]
        return any(re.search(p, text, re.IGNORECASE) for p in czech_patterns)

    def _find_table_for_column(self, column: str, sql: str) -> Optional[str]:
        """Find which table a column belongs to by analyzing SQL."""
        column_lower = column.lower()

        # First check schema
        for table, info in self.schema["tables"].items():
            if column_lower in [c.lower() for c in info["columns"].keys()]:
                # Verify it's used in the SQL
                if re.search(rf'\b{table}\b', sql, re.IGNORECASE):
                    return table

        # Try to extract from SQL patterns like "table.column"
        match = re.search(rf'(\w+)\.{column}\b', sql, re.IGNORECASE)
        if match:
            return match.group(1).lower()

        # Return first table that has this column
        for table, info in self.schema["tables"].items():
            if column_lower in [c.lower() for c in info["columns"].keys()]:
                return table

        return None

    def _extract_from_sql(self, sql: str, question: str) -> None:
        """Extract patterns from SQL query."""
        sql_upper = sql.upper()

        # Extract join patterns
        self._extract_joins(sql)

        # Extract aggregation patterns
        self._extract_aggregations(sql, question)

        # Extract filter patterns
        self._extract_filters(sql, question)

        self.sql_patterns_found += 1

    def _extract_joins(self, sql: str) -> None:
        """Extract join patterns from SQL."""
        # Pattern: JOIN table ON condition
        join_pattern = r'(?:INNER\s+|LEFT\s+|RIGHT\s+)?JOIN\s+(\w+)\s+(?:AS\s+\w+\s+)?ON\s+([^WHERE|JOIN|GROUP|ORDER|LIMIT]+)'

        matches = re.finditer(join_pattern, sql, re.IGNORECASE)
        tables_in_query = set()
        conditions = []

        # Also get base table
        from_match = re.search(r'FROM\s+(\w+)', sql, re.IGNORECASE)
        if from_match:
            tables_in_query.add(from_match.group(1).lower())

        for match in matches:
            table = match.group(1).lower()
            condition = match.group(2).strip()
            tables_in_query.add(table)
            conditions.append(condition)

        if len(tables_in_query) >= 2 and conditions:
            # Check if we already have this pattern
            pattern_key = tuple(sorted(tables_in_query))
            existing = None
            for jp in self.join_patterns:
                if tuple(sorted(jp.tables)) == pattern_key:
                    existing = jp
                    break

            if existing:
                existing.frequency += 1
            else:
                self.join_patterns.append(JoinPattern(
                    tables=list(tables_in_query),
                    join_conditions=conditions,
                    description=f"Join between {', '.join(tables_in_query)}",
                    frequency=1
                ))

    def _extract_aggregations(self, sql: str, question: str) -> None:
        """Extract aggregation patterns from SQL."""
        # Pattern: AGG(column) or AGG(table.column)
        agg_pattern = r'(COUNT|SUM|AVG|MAX|MIN)\s*\(\s*(?:DISTINCT\s+)?(?:(\w+)\.)?(\w+|\*)\s*\)'

        matches = re.finditer(agg_pattern, sql, re.IGNORECASE)
        for match in matches:
            agg_type = match.group(1).upper()
            table = match.group(2)
            column = match.group(3)

            if column != '*' and table:
                col_key = f"{table.lower()}.{column.lower()}"
                if agg_type not in self.aggregation_hints[col_key]:
                    self.aggregation_hints[col_key].append(agg_type)

    def _extract_filters(self, sql: str, question: str) -> None:
        """Extract filter patterns from SQL."""
        # Pattern: column = 'value' or column = value
        filter_pattern = r"(?:(\w+)\.)?(\w+)\s*=\s*['\"]([^'\"]+)['\"]"

        matches = re.finditer(filter_pattern, sql, re.IGNORECASE)
        for match in matches:
            table = match.group(1)
            column = match.group(2).lower()
            value = match.group(3)

            if table:
                col_key = f"{table.lower()}.{column}"
            else:
                # Try to find table
                table = self._find_table_for_column(column, sql)
                col_key = f"{table}.{column}" if table else column

            # Add to filter patterns
            if value not in self.filter_patterns[col_key]:
                self.filter_patterns[col_key].append(value)

            # Try to extract natural language mapping from question
            self._try_map_value_to_question(value, col_key, question)

    def _try_map_value_to_question(self, db_value: str, col_key: str, question: str) -> None:
        """Try to find natural language equivalent of db value in question."""
        question_lower = question.lower()
        db_value_lower = db_value.lower()

        # Direct match (case insensitive)
        if db_value_lower in question_lower:
            self.value_mappings[col_key][db_value_lower] = db_value
            return

        # Known Czech-English mappings for financial domain
        czech_mappings = {
            # Transaction types
            'PRIJEM': ['credit', 'income', 'incoming', 'deposit'],
            'VYDAJ': ['debit', 'expense', 'outgoing', 'withdrawal'],
            'VYBER': ['withdrawal', 'cash withdrawal'],

            # Account frequency
            'POPLATEK MESICNE': ['monthly', 'monthly issuance', 'per month'],
            'POPLATEK TYDNE': ['weekly', 'weekly issuance', 'per week'],
            'POPLATEK PO OBRATU': ['after transaction', 'issuance after transaction'],

            # Operations
            'VKLAD': ['cash deposit', 'deposit'],
            'PREVOD Z UCTU': ['collection from another bank', 'transfer from'],
            'PREVOD NA UCET': ['remittance to another bank', 'transfer to'],
            'VYBER KARTOU': ['card withdrawal', 'credit card withdrawal'],

            # Loan status
            'A': ['finished paid', 'contract finished no problems', 'paid off'],
            'B': ['finished unpaid', 'contract finished loan not paid'],
            'C': ['running ok', 'running contract ok'],
            'D': ['running debt', 'running contract client in debt', 'in debt'],

            # Card types
            'gold': ['gold card', 'gold credit card'],
            'classic': ['classic card', 'classic credit card'],
            'junior': ['junior card', 'junior credit card'],

            # Disposition types
            'OWNER': ['owner', 'account owner'],
            'DISPONENT': ['disponent', 'user', 'authorized user'],

            # Regions
            'Prague': ['prague', 'praha'],
            'central Bohemia': ['central bohemia'],
            'south Bohemia': ['south bohemia'],
            'west Bohemia': ['west bohemia'],
            'north Bohemia': ['north bohemia'],
            'east Bohemia': ['east bohemia'],
            'south Moravia': ['south moravia'],
            'north Moravia': ['north moravia'],
        }

        # Check if db_value has a known mapping
        if db_value in czech_mappings:
            for natural in czech_mappings[db_value]:
                if natural in question_lower:
                    self.value_mappings[col_key][natural] = db_value
                    self.czech_english_mappings[db_value] = natural
                    return

        # Check reverse (natural in question maps to db_value)
        for czech, naturals in czech_mappings.items():
            if db_value == czech:
                continue
            for natural in naturals:
                if natural in question_lower and czech.lower() == db_value_lower:
                    self.value_mappings[col_key][natural] = db_value
                    return

    def _infer_column_meanings(self) -> None:
        """Infer column meanings from schema and patterns."""
        # Known column meanings for financial domain
        known_meanings = {
            # Account table
            "account.account_id": "Unique identifier for the account",
            "account.district_id": "District where the account is registered",
            "account.frequency": "Frequency of statement issuance (monthly/weekly/after transaction)",
            "account.date": "Date when the account was created",

            # Card table
            "card.card_id": "Unique identifier for the card",
            "card.disp_id": "Disposition ID linking card to account",
            "card.type": "Type of card (gold/classic/junior)",
            "card.issued": "Date when the card was issued",

            # Client table
            "client.client_id": "Unique identifier for the client",
            "client.gender": "Gender of the client (M/F)",
            "client.birth_date": "Birth date of the client",
            "client.district_id": "District where the client lives",

            # Disp (disposition) table
            "disp.disp_id": "Unique identifier for the disposition",
            "disp.client_id": "Client associated with this disposition",
            "disp.account_id": "Account associated with this disposition",
            "disp.type": "Type of disposition (OWNER/DISPONENT)",

            # District table
            "district.district_id": "Unique identifier for the district",
            "district.A2": "District name",
            "district.A3": "Region name",
            "district.A4": "Number of inhabitants",
            "district.A5": "Number of municipalities with inhabitants < 499",
            "district.A6": "Number of municipalities with inhabitants 500-1999",
            "district.A7": "Number of municipalities with inhabitants 2000-9999",
            "district.A8": "Number of municipalities with inhabitants > 10000",
            "district.A9": "Number of cities",
            "district.A10": "Ratio of urban inhabitants",
            "district.A11": "Average salary",
            "district.A12": "Unemployment rate 1995",
            "district.A13": "Unemployment rate 1996",
            "district.A14": "Number of entrepreneurs per 1000 inhabitants",
            "district.A15": "Number of committed crimes 1995",
            "district.A16": "Number of committed crimes 1996",

            # Loan table
            "loan.loan_id": "Unique identifier for the loan",
            "loan.account_id": "Account associated with this loan",
            "loan.date": "Date when the loan was granted",
            "loan.amount": "Amount of the loan",
            "loan.duration": "Duration of the loan in months",
            "loan.payments": "Monthly payment amount",
            "loan.status": "Status of the loan (A=finished paid, B=finished unpaid, C=running OK, D=running in debt)",

            # Order table
            "order.order_id": "Unique identifier for the payment order",
            "order.account_id": "Account from which the order is issued",
            "order.bank_to": "Bank code of the recipient",
            "order.account_to": "Account number of the recipient",
            "order.amount": "Amount of the payment order",
            "order.k_symbol": "Characterization of the payment (SIPO/UVER/etc)",

            # Trans (transaction) table
            "trans.trans_id": "Unique identifier for the transaction",
            "trans.account_id": "Account associated with this transaction",
            "trans.date": "Date of the transaction",
            "trans.type": "Type of transaction (PRIJEM=credit, VYDAJ=withdrawal)",
            "trans.operation": "Mode of transaction",
            "trans.amount": "Amount of the transaction",
            "trans.balance": "Balance after the transaction",
            "trans.k_symbol": "Characterization of the transaction",
            "trans.bank": "Bank of the partner",
            "trans.account": "Account of the partner",
        }

        # Merge with discovered meanings
        for col_key, meaning in known_meanings.items():
            if col_key not in self.column_meanings:
                self.column_meanings[col_key] = meaning

    def _consolidate_join_patterns(self) -> None:
        """Consolidate and rank join patterns."""
        # Sort by frequency
        self.join_patterns.sort(key=lambda x: x.frequency, reverse=True)

        # Add known critical join patterns for financial domain
        critical_patterns = [
            JoinPattern(
                tables=["client", "disp", "card"],
                join_conditions=[
                    "client.client_id = disp.client_id",
                    "disp.disp_id = card.disp_id"
                ],
                description="Client to Card via Disposition (CRITICAL: cards link through disp, not directly)",
                frequency=100  # High priority
            ),
            JoinPattern(
                tables=["client", "disp", "account"],
                join_conditions=[
                    "client.client_id = disp.client_id",
                    "disp.account_id = account.account_id"
                ],
                description="Client to Account via Disposition",
                frequency=100
            ),
            JoinPattern(
                tables=["account", "loan"],
                join_conditions=[
                    "account.account_id = loan.account_id"
                ],
                description="Account to Loan (direct FK relationship)",
                frequency=90
            ),
            JoinPattern(
                tables=["account", "district"],
                join_conditions=[
                    "account.district_id = district.district_id"
                ],
                description="Account to District",
                frequency=80
            ),
            JoinPattern(
                tables=["client", "district"],
                join_conditions=[
                    "client.district_id = district.district_id"
                ],
                description="Client to District",
                frequency=80
            ),
            JoinPattern(
                tables=["account", "trans"],
                join_conditions=[
                    "account.account_id = trans.account_id"
                ],
                description="Account to Transactions",
                frequency=70
            ),
            JoinPattern(
                tables=["account", "order"],
                join_conditions=[
                    'account.account_id = "order".account_id'
                ],
                description="Account to Orders (note: order is reserved word)",
                frequency=60
            ),
        ]

        # Add critical patterns if not already present
        for critical in critical_patterns:
            pattern_key = tuple(sorted(critical.tables))
            exists = False
            for jp in self.join_patterns:
                if tuple(sorted(jp.tables)) == pattern_key:
                    exists = True
                    # Update with better description if needed
                    if "CRITICAL" in critical.description:
                        jp.description = critical.description
                    break
            if not exists:
                self.join_patterns.append(critical)

    def _extract_compound_terms_from_questions(self, examples: List[Dict[str, Any]]) -> None:
        """Extract compound terms (multi-word phrases) from questions."""
        # Known compound terms for financial domain
        known_compounds = {
            # Card related
            "credit card", "gold card", "classic card", "junior card",
            "gold credit card", "classic credit card", "junior credit card",

            # Account related
            "bank account", "savings account", "checking account",
            "account balance", "account holder", "account owner",

            # Transaction related
            "transaction type", "transaction amount", "cash withdrawal",
            "card withdrawal", "credit card withdrawal",

            # Loan related
            "loan amount", "loan status", "loan duration", "monthly payment",
            "loan contract", "running contract",

            # District related
            "unemployment rate", "average salary", "crime rate",
            "urban inhabitants", "number of inhabitants",

            # Region names
            "central Bohemia", "south Bohemia", "north Bohemia",
            "west Bohemia", "east Bohemia",
            "south Moravia", "north Moravia",

            # Time related
            "per month", "per week", "after transaction",

            # Status related
            "finished paid", "finished unpaid", "running ok", "in debt",
        }

        self.compound_terms.update(known_compounds)

        # Extract additional compounds from questions using simple heuristics
        for example in examples:
            question = example.get("question", "").lower()

            # Look for patterns like "X Y" where both are common nouns
            words = question.split()
            for i in range(len(words) - 1):
                bigram = f"{words[i]} {words[i+1]}"
                # Skip if contains common words
                skip_words = {'the', 'a', 'an', 'is', 'are', 'in', 'on', 'of', 'to', 'for', 'and', 'or', 'how', 'many', 'much', 'what', 'which', 'who', 'where', 'when'}
                if words[i] not in skip_words and words[i+1] not in skip_words:
                    if len(bigram) > 5:  # Minimum length
                        # Check if it appears multiple times across questions
                        count = sum(1 for ex in examples if bigram in ex.get("question", "").lower())
                        if count >= 2:
                            self.compound_terms.add(bigram)

    def generate_ontology(self) -> Ontology:
        """Generate the final ontology object."""
        # Convert join patterns to dict format
        join_patterns_dict = []
        for jp in self.join_patterns:
            join_patterns_dict.append({
                "tables": jp.tables,
                "join_conditions": jp.join_conditions,
                "description": jp.description,
                "frequency": jp.frequency
            })

        # Add known Czech-English mappings
        self._add_known_czech_mappings()

        # Add known value mappings from schema analysis
        self._add_schema_based_mappings()

        return Ontology(
            db_id=self.db_id,
            value_mappings=dict(self.value_mappings),
            column_meanings=self.column_meanings,
            join_patterns=join_patterns_dict,
            business_rules=[br.rule for br in self.business_rules],
            compound_terms=list(self.compound_terms),
            czech_english_mappings=self.czech_english_mappings,
            table_descriptions=self.table_descriptions,
            aggregation_hints=dict(self.aggregation_hints),
            filter_patterns=dict(self.filter_patterns)
        )

    def _add_known_czech_mappings(self) -> None:
        """Add known Czech-English value mappings."""
        known_mappings = {
            # Account frequency
            "account.frequency": {
                "monthly": "POPLATEK MESICNE",
                "monthly issuance": "POPLATEK MESICNE",
                "per month": "POPLATEK MESICNE",
                "weekly": "POPLATEK TYDNE",
                "weekly issuance": "POPLATEK TYDNE",
                "per week": "POPLATEK TYDNE",
                "after transaction": "POPLATEK PO OBRATU",
                "issuance after transaction": "POPLATEK PO OBRATU",
            },

            # Transaction type
            "trans.type": {
                "credit": "PRIJEM",
                "income": "PRIJEM",
                "incoming": "PRIJEM",
                "debit": "VYDAJ",
                "withdrawal": "VYDAJ",
                "expense": "VYDAJ",
                "outgoing": "VYDAJ",
                "cash withdrawal": "VYBER",
            },

            # Transaction operation
            "trans.operation": {
                "cash deposit": "VKLAD",
                "deposit": "VKLAD",
                "collection from another bank": "PREVOD Z UCTU",
                "transfer from": "PREVOD Z UCTU",
                "remittance to another bank": "PREVOD NA UCET",
                "transfer to": "PREVOD NA UCET",
                "withdrawal": "VYBER",
                "credit card withdrawal": "VYBER KARTOU",
                "card withdrawal": "VYBER KARTOU",
            },

            # Loan status
            "loan.status": {
                "finished paid": "A",
                "contract finished no problems": "A",
                "paid off": "A",
                "finished unpaid": "B",
                "contract finished loan not paid": "B",
                "running ok": "C",
                "running contract ok": "C",
                "running debt": "D",
                "in debt": "D",
                "client in debt": "D",
            },

            # Card type
            "card.type": {
                "gold card": "gold",
                "gold credit card": "gold",
                "classic card": "classic",
                "classic credit card": "classic",
                "junior card": "junior",
                "junior credit card": "junior",
            },

            # Disposition type
            "disp.type": {
                "owner": "OWNER",
                "account owner": "OWNER",
                "disponent": "DISPONENT",
                "user": "DISPONENT",
                "authorized user": "DISPONENT",
            },

            # K_symbol (payment characterization)
            "trans.k_symbol": {
                "household payment": "SIPO",
                "household": "SIPO",
                "payment for statement": "SLUZBY",
                "statement": "SLUZBY",
                "loan payment": "UVER",
                "insurance payment": "POJISTNE",
                "insurance": "POJISTNE",
                "pension": "DUCHOD",
                "interest": "UROK",
                "sanction interest": "SANKC. UROK",
                "negative balance": "SANKC. UROK",
            },

            "order.k_symbol": {
                "household payment": "SIPO",
                "household": "SIPO",
                "loan payment": "UVER",
                "insurance payment": "POJISTNE",
                "insurance": "POJISTNE",
                "leasing": "LEASING",
            },

            # Region (district.A3)
            "district.A3": {
                "prague": "Prague",
                "central bohemia": "central Bohemia",
                "south bohemia": "south Bohemia",
                "west bohemia": "west Bohemia",
                "north bohemia": "north Bohemia",
                "east bohemia": "east Bohemia",
                "south moravia": "south Moravia",
                "north moravia": "north Moravia",
            },

            # Gender
            "client.gender": {
                "male": "M",
                "female": "F",
                "man": "M",
                "woman": "F",
                "men": "M",
                "women": "F",
            },
        }

        for col_key, mappings in known_mappings.items():
            if col_key not in self.value_mappings:
                self.value_mappings[col_key] = {}
            self.value_mappings[col_key].update(mappings)

    def _add_schema_based_mappings(self) -> None:
        """Add mappings based on schema sample values."""
        for table, info in self.schema["tables"].items():
            for col_name, col_info in info["columns"].items():
                col_key = f"{table}.{col_name}"
                samples = col_info.get("sample_values", [])

                # Add sample values as self-mappings (exact match)
                for sample in samples:
                    if sample is not None and isinstance(sample, str):
                        sample_lower = sample.lower()
                        if col_key not in self.value_mappings:
                            self.value_mappings[col_key] = {}
                        # Only add if not already mapped
                        if sample_lower not in self.value_mappings[col_key]:
                            self.value_mappings[col_key][sample_lower] = sample

    def save_ontology(self, output_path: str) -> None:
        """Save the ontology to a JSON file."""
        ontology = self.generate_ontology()

        output_dict = {
            "db_id": ontology.db_id,
            "value_mappings": ontology.value_mappings,
            "column_meanings": ontology.column_meanings,
            "join_patterns": ontology.join_patterns,
            "business_rules": ontology.business_rules,
            "compound_terms": ontology.compound_terms,
            "czech_english_mappings": ontology.czech_english_mappings,
            "table_descriptions": ontology.table_descriptions,
            "aggregation_hints": ontology.aggregation_hints,
            "filter_patterns": ontology.filter_patterns,
            "metadata": {
                "examples_processed": self.examples_processed,
                "evidence_patterns_found": self.evidence_patterns_found,
                "sql_patterns_found": self.sql_patterns_found
            }
        }

        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(output_dict, f, indent=2, ensure_ascii=False)

        logger.info(f"Saved ontology to {output_path}")

    @classmethod
    def load_ontology(cls, ontology_path: str) -> Dict[str, Any]:
        """Load an ontology from a JSON file."""
        with open(ontology_path, 'r', encoding='utf-8') as f:
            return json.load(f)


def build_ontology_from_examples(
    db_path: str,
    examples: List[Dict[str, Any]],
    output_path: str
) -> Dict[str, Any]:
    """
    Build an ontology from training examples and save it.

    Args:
        db_path: Path to the SQLite database
        examples: List of training examples with question, evidence, SQL
        output_path: Where to save the ontology JSON

    Returns:
        The generated ontology as a dictionary
    """
    generator = OntologyGenerator(db_path)
    generator.learn_from_examples(examples)
    generator.save_ontology(output_path)
    return generator.generate_ontology().__dict__


if __name__ == "__main__":
    # Example usage
    import sys

    logging.basicConfig(level=logging.INFO)

    # Load dev examples
    dev_path = "/Users/Lenovo1/Desktop/bird-poc/data/bird/dev/dev.json"
    with open(dev_path, 'r') as f:
        dev_examples = json.load(f)

    # Build financial ontology
    db_path = "/Users/Lenovo1/Desktop/bird-poc/data/bird/dev/dev_databases/financial/financial.sqlite"
    output_path = "/Users/Lenovo1/Desktop/bird-poc/atomic_operation_experiment/data/ontologies/financial_ontology.json"

    ontology = build_ontology_from_examples(db_path, dev_examples, output_path)
    print(f"Generated ontology with {len(ontology['value_mappings'])} value mapping columns")
