"""
Evidence Parser Agent

Parses evidence/hints provided with natural language questions.
Extracts:
- Value mappings (e.g., "credit means PRIJEM")
- Calculation hints (e.g., "rate = amount / price")
- Column hints (e.g., "name refers to T1.name")
- Business rules (e.g., "active accounts have status = 'A'")
"""

import re
import logging
from typing import Dict, Any, List, Optional, Tuple

from src.agents.base import LLMAgent, AgentResponse
from src.config import Config


class EvidenceParser(LLMAgent):
    """
    Agent for parsing evidence/hints from question context.

    Evidence often contains critical information for:
    - Mapping natural language terms to database values
    - Understanding calculation formulas
    - Identifying which columns to use
    - Business rules and domain knowledge
    """

    SYSTEM_PROMPT = """You are a precise evidence parser for text-to-SQL conversion.
Your task is to extract structured information from evidence/hints that accompany natural language questions.

Extract the following types of information:

1. VALUE_MAPPINGS: When evidence maps a natural term to a database value
   - Pattern: "X means Y" or "X refers to Y" or "X = Y"
   - Example: "credit means PRIJEM" → {natural: "credit", db_value: "PRIJEM"}

2. CALCULATIONS: When evidence provides a formula
   - Pattern: "X = formula" or "calculate X as..."
   - Example: "rate = amount / 12" → {name: "rate", formula: "amount / 12"}

3. COLUMN_HINTS: When evidence specifies which column to use
   - Pattern: "X refers to table.column" or "use X.Y for..."
   - Example: "name refers to T1.client_name" → {term: "name", column: "T1.client_name"}

4. BUSINESS_RULES: Domain-specific rules or conditions
   - Pattern: Conditional statements or definitions
   - Example: "active accounts have status = 'A'" → {rule: "active accounts", condition: "status = 'A'"}

Respond in JSON format with these four categories."""

    OUTPUT_FORMAT = """{
  "value_mappings": [
    {"natural": "term", "db_value": "VALUE", "column_hint": "optional_column"}
  ],
  "calculations": [
    {"name": "result_name", "formula": "calculation formula", "columns": ["col1", "col2"]}
  ],
  "column_hints": [
    {"term": "natural term", "table": "table_name", "column": "column_name"}
  ],
  "business_rules": [
    {"rule": "rule description", "condition": "SQL condition", "tables": ["table1"]}
  ]
}"""

    def __init__(
        self,
        config: Config = None,
        logger: logging.Logger = None
    ):
        """
        Initialize the evidence parser.

        Args:
            config: Pipeline configuration
            logger: Optional logger instance
        """
        super().__init__(
            config=config,
            task_type="evidence_parser",
            logger=logger,
            system_prompt=self.SYSTEM_PROMPT
        )

        # Compile regex patterns for rule-based extraction
        self._compile_patterns()

    def _compile_patterns(self):
        """Compile regex patterns for evidence extraction."""
        self.patterns = {
            # "X means Y" or "X refers to Y"
            "means": re.compile(
                r"['\"]?(\w+(?:\s+\w+)*)['\"]?\s+(?:means?|refers?\s+to|is|=)\s+['\"]?([^;,\n]+)['\"]?",
                re.IGNORECASE
            ),
            # "X = formula" for calculations
            "calculation": re.compile(
                r"(\w+)\s*=\s*([^;]+(?:\s*[+\-*/]\s*[^;]+)*)",
                re.IGNORECASE
            ),
            # "table.column" references
            "column_ref": re.compile(
                r"(\w+)\.(\w+)",
                re.IGNORECASE
            ),
            # Quoted values
            "quoted": re.compile(
                r"['\"]([^'\"]+)['\"]",
                re.IGNORECASE
            ),
            # Semicolon separated items
            "semicolon_split": re.compile(r";\s*"),
        }

    def process(self, state: Dict[str, Any]) -> AgentResponse:
        """
        Parse evidence from the state.

        Expected state keys:
            - evidence: Evidence/hints string

        Returns:
            AgentResponse with parsed_evidence data
        """
        evidence = state.get("evidence", "")

        # If no evidence, return empty result
        if not evidence or not evidence.strip():
            return AgentResponse(
                success=True,
                data={
                    "parsed_evidence": {
                        "value_mappings": [],
                        "calculations": [],
                        "column_hints": [],
                        "business_rules": []
                    }
                }
            )

        try:
            # First try rule-based extraction
            rule_based = self._rule_based_parse(evidence)

            # If complex evidence, use LLM
            if self._needs_llm_parsing(evidence, rule_based):
                llm_parsed = self._llm_parse(evidence, state)
                parsed = self._merge_extractions(rule_based, llm_parsed)
            else:
                parsed = rule_based

            return AgentResponse(
                success=True,
                data={"parsed_evidence": parsed}
            )

        except Exception as e:
            self.logger.exception(f"Failed to parse evidence: {evidence[:100]}...")
            return AgentResponse(
                success=False,
                data={},
                error=f"Evidence parsing failed: {str(e)}"
            )

    def get_state_updates(self, response: AgentResponse) -> Dict[str, Any]:
        """Convert response to state updates."""
        if response.success:
            return {"parsed_evidence": response.data.get("parsed_evidence", {})}
        return {}

    def _rule_based_parse(self, evidence: str) -> Dict[str, Any]:
        """
        Parse evidence using rule-based extraction.

        Args:
            evidence: Evidence string

        Returns:
            Parsed evidence dictionary
        """
        result = {
            "value_mappings": [],
            "calculations": [],
            "column_hints": [],
            "business_rules": []
        }

        # Split by semicolons for multiple hints
        parts = self.patterns["semicolon_split"].split(evidence)

        for part in parts:
            part = part.strip()
            if not part:
                continue

            # Try to extract value mappings
            means_matches = self.patterns["means"].findall(part)
            for natural, db_value in means_matches:
                natural = natural.strip().strip("'\"")
                db_value = db_value.strip().strip("'\"")

                # Skip if it looks like a calculation
                if any(op in db_value for op in ['+', '-', '*', '/', '(']):
                    continue

                result["value_mappings"].append({
                    "natural": natural,
                    "db_value": db_value,
                    "column_hint": None
                })

            # Try to extract calculations
            calc_matches = self.patterns["calculation"].findall(part)
            for name, formula in calc_matches:
                # Skip simple assignments that are value mappings
                formula = formula.strip()
                if any(op in formula for op in ['+', '-', '*', '/']):
                    # Extract columns used in formula
                    col_refs = self.patterns["column_ref"].findall(formula)
                    columns = [f"{table}.{col}" for table, col in col_refs]

                    # Also look for standalone column names
                    words = re.findall(r'\b([a-zA-Z_]\w*)\b', formula)
                    columns.extend([w for w in words if w.lower() not in
                                    ['and', 'or', 'not', 'null', 'true', 'false']])

                    result["calculations"].append({
                        "name": name.strip(),
                        "formula": formula,
                        "columns": list(set(columns))
                    })

            # Extract column references
            col_refs = self.patterns["column_ref"].findall(part)
            for table, column in col_refs:
                # Look for associated natural term
                # Pattern: "term refers to table.column" or "table.column is term"
                before_ref = part.split(f"{table}.{column}")[0]
                words = re.findall(r'\b(\w+)\b', before_ref)
                if words:
                    natural_term = words[-1] if words[-1].lower() not in ['the', 'a', 'to', 'is'] else None
                    if natural_term:
                        result["column_hints"].append({
                            "term": natural_term,
                            "table": table,
                            "column": column
                        })

        # Deduplicate
        result["value_mappings"] = self._dedupe_list(result["value_mappings"], "natural")
        result["calculations"] = self._dedupe_list(result["calculations"], "name")
        result["column_hints"] = self._dedupe_list(result["column_hints"], "term")

        return result

    def _needs_llm_parsing(self, evidence: str, rule_based: Dict[str, Any]) -> bool:
        """
        Determine if LLM parsing is needed.

        Args:
            evidence: Original evidence string
            rule_based: Rule-based extraction results

        Returns:
            True if LLM parsing would add value
        """
        # Check if evidence seems complex
        evidence_lower = evidence.lower()

        # Long evidence with few extractions
        total_extractions = sum(len(v) for v in rule_based.values())
        if len(evidence) > 100 and total_extractions < 2:
            return True

        # Contains business rule language
        rule_indicators = ['if', 'when', 'only', 'must', 'should', 'active', 'valid']
        if any(indicator in evidence_lower for indicator in rule_indicators):
            return True

        # Contains complex relationships
        if 'between' in evidence_lower or 'through' in evidence_lower:
            return True

        return False

    def _llm_parse(self, evidence: str, state: Dict[str, Any]) -> Dict[str, Any]:
        """
        Parse evidence using LLM.

        Args:
            evidence: Evidence string
            state: Current state (for additional context)

        Returns:
            Parsed evidence dictionary
        """
        # Build prompt with context
        question = state.get("question", "")

        user_prompt = f"""Parse the following evidence/hints for a text-to-SQL task.

QUESTION: {question}

EVIDENCE:
{evidence}

Extract all value mappings, calculations, column hints, and business rules.
Output as JSON with the following structure:
{self.OUTPUT_FORMAT}"""

        try:
            response = self.call_llm_json(
                messages=self.create_messages(user_prompt),
                model=self.default_model
            )

            parsed = response.get("parsed", {})

            # Validate structure
            return {
                "value_mappings": parsed.get("value_mappings", []),
                "calculations": parsed.get("calculations", []),
                "column_hints": parsed.get("column_hints", []),
                "business_rules": parsed.get("business_rules", [])
            }

        except Exception as e:
            self.logger.warning(f"LLM parsing failed: {e}")
            return {
                "value_mappings": [],
                "calculations": [],
                "column_hints": [],
                "business_rules": []
            }

    def _merge_extractions(
        self,
        rule_based: Dict[str, Any],
        llm_parsed: Dict[str, Any]
    ) -> Dict[str, Any]:
        """
        Merge rule-based and LLM extractions.

        Args:
            rule_based: Rule-based extraction results
            llm_parsed: LLM extraction results

        Returns:
            Merged extraction results
        """
        merged = {
            "value_mappings": rule_based["value_mappings"] + llm_parsed.get("value_mappings", []),
            "calculations": rule_based["calculations"] + llm_parsed.get("calculations", []),
            "column_hints": rule_based["column_hints"] + llm_parsed.get("column_hints", []),
            "business_rules": rule_based.get("business_rules", []) + llm_parsed.get("business_rules", [])
        }

        # Deduplicate
        merged["value_mappings"] = self._dedupe_list(merged["value_mappings"], "natural")
        merged["calculations"] = self._dedupe_list(merged["calculations"], "name")
        merged["column_hints"] = self._dedupe_list(merged["column_hints"], "term")
        merged["business_rules"] = self._dedupe_list(merged["business_rules"], "rule")

        return merged

    def _dedupe_list(self, items: List[Dict], key: str) -> List[Dict]:
        """
        Deduplicate a list of dictionaries by a key.

        Args:
            items: List of dictionaries
            key: Key to deduplicate by

        Returns:
            Deduplicated list
        """
        seen = set()
        result = []
        for item in items:
            k = item.get(key, "").lower() if isinstance(item.get(key), str) else str(item.get(key))
            if k and k not in seen:
                seen.add(k)
                result.append(item)
        return result

    def format_evidence_for_prompt(self, parsed_evidence: Dict[str, Any]) -> str:
        """
        Format parsed evidence for LLM prompts.

        Args:
            parsed_evidence: Parsed evidence dictionary

        Returns:
            Formatted evidence string
        """
        lines = []

        # Value mappings
        value_mappings = parsed_evidence.get("value_mappings", [])
        if value_mappings:
            lines.append("VALUE MAPPINGS FROM EVIDENCE:")
            for vm in value_mappings:
                lines.append(f"  '{vm['natural']}' -> '{vm['db_value']}'")

        # Calculations
        calculations = parsed_evidence.get("calculations", [])
        if calculations:
            lines.append("\nCALCULATIONS FROM EVIDENCE:")
            for calc in calculations:
                lines.append(f"  {calc['name']} = {calc['formula']}")

        # Column hints
        column_hints = parsed_evidence.get("column_hints", [])
        if column_hints:
            lines.append("\nCOLUMN HINTS FROM EVIDENCE:")
            for ch in column_hints:
                lines.append(f"  '{ch['term']}' refers to {ch['table']}.{ch['column']}")

        # Business rules
        business_rules = parsed_evidence.get("business_rules", [])
        if business_rules:
            lines.append("\nBUSINESS RULES FROM EVIDENCE:")
            for br in business_rules:
                lines.append(f"  {br['rule']}: {br.get('condition', '')}")

        return "\n".join(lines) if lines else "No structured evidence extracted."
