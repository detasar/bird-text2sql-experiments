"""
Join Path Advisor Agent

LLM-based agent that recommends the correct join paths based on
SEMANTIC understanding of the question, not just foreign key structure.

Critical Problem Solved:
- client.district_id → where client LIVES
- account.district_id → where account BRANCH is located

These are semantically DIFFERENT despite both being FK to district.
This agent uses LLM reasoning to pick the correct path.

Example:
  Q: "How many female clients live in Prague?"
  → Use client.district_id (client's residence)

  Q: "How many accounts are registered in Prague?"
  → Use account.district_id (account's branch location)
"""

import logging
from typing import Dict, Any, List, Optional

from src.agents.base import LLMAgent, AgentResponse
from src.config import Config


class JoinPathAdvisor(LLMAgent):
    """
    Agent for recommending semantically correct join paths.

    Uses LLM to understand the question's intent and recommend
    the appropriate join paths when multiple options exist.
    """

    SYSTEM_PROMPT = """You are a database join path advisor for text-to-SQL.

Your task is to recommend the SEMANTICALLY CORRECT join paths based on the question's meaning.

CRITICAL DISTINCTION - Foreign Keys with Different Meanings:

1. client.district_id → district
   - Meaning: Where the CLIENT LIVES (residence)
   - Use when: "female clients in Prague", "clients from north Bohemia", "client's region"

2. account.district_id → district
   - Meaning: Where the ACCOUNT BRANCH is located
   - Use when: "accounts in Prague", "account branch location", "accounts from region"

RULES:
- When asking about CLIENT demographics/location → use client.district_id
- When asking about ACCOUNT location/registration → use account.district_id
- When asking about both → you may need both paths or clarify which is needed
- "accounts in region X" usually means account.district_id
- "clients in region X" always means client.district_id

OTHER IMPORTANT PATHS:
- Client → Card: MUST go through disp table (client → disp → card)
- Client → Account: Through disp table (client → disp → account)
- Account → Loan: Direct FK (account.account_id = loan.account_id)
- Account → Transaction: Direct FK (account.account_id = trans.account_id)

Respond in JSON format with your recommendations."""

    OUTPUT_FORMAT = """{
  "join_recommendations": [
    {
      "from_table": "client",
      "to_table": "district",
      "via_column": "client.district_id",
      "reason": "Question asks about where clients LIVE",
      "confidence": 0.95
    }
  ],
  "avoid_paths": [
    {
      "path": "client → disp → account → district",
      "reason": "Unnecessarily complex, client has direct FK to district"
    }
  ],
  "semantic_analysis": "Brief explanation of the question's intent regarding locations"
}"""

    def __init__(
        self,
        config: Config = None,
        logger: logging.Logger = None
    ):
        """
        Initialize the join path advisor.

        Args:
            config: Pipeline configuration
            logger: Optional logger
        """
        super().__init__(
            config=config,
            task_type="join_path_advisor",
            logger=logger,
            system_prompt=self.SYSTEM_PROMPT
        )

    def process(self, state: Dict[str, Any]) -> AgentResponse:
        """
        Analyze question and recommend join paths.

        Expected state keys:
            - question: Natural language question
            - table_mappings: Identified tables
            - raw_schema: Schema information

        Returns:
            AgentResponse with join_recommendations
        """
        try:
            recommendations = self._analyze_join_paths(state)
            return AgentResponse(
                success=True,
                data={"join_path_recommendations": recommendations}
            )
        except Exception as e:
            self.logger.exception("Failed to analyze join paths")
            return AgentResponse(
                success=False,
                data={},
                error=f"Join path analysis failed: {str(e)}"
            )

    def get_state_updates(self, response: AgentResponse) -> Dict[str, Any]:
        """Convert response to state updates."""
        if response.success:
            return {
                "join_path_recommendations": response.data.get("join_path_recommendations", {})
            }
        return {}

    def _analyze_join_paths(self, state: Dict[str, Any]) -> Dict[str, Any]:
        """
        Analyze question and recommend join paths.

        Args:
            state: Current pipeline state

        Returns:
            Join recommendations dictionary
        """
        question = state.get("question", "")
        evidence = state.get("evidence", "")
        table_mappings = state.get("table_mappings", {})
        semantic_context = state.get("semantic_context", {})

        # Check if there's potential join path ambiguity
        tables = table_mappings.get("tables", [])
        table_names = [t.get("name", "") for t in tables]

        # If both client and district are needed, there's potential ambiguity
        needs_advice = self._check_if_needs_advice(table_names, question)

        if not needs_advice:
            return {
                "join_recommendations": [],
                "avoid_paths": [],
                "semantic_analysis": "No ambiguous join paths detected",
                "confidence": 1.0
            }

        # Build context for LLM
        context = self._build_context(
            question, evidence, table_names, semantic_context
        )

        # Call LLM for advice
        user_prompt = f"""{context}

Analyze the question and recommend the correct join paths.

Output JSON in this format:
{self.OUTPUT_FORMAT}"""

        response = self.call_llm_json(
            messages=self.create_messages(user_prompt),
            model=self.default_model
        )

        return response.get("parsed", {
            "join_recommendations": [],
            "avoid_paths": [],
            "semantic_analysis": "Could not analyze"
        })

    def _check_if_needs_advice(
        self,
        table_names: List[str],
        question: str
    ) -> bool:
        """Check if the question needs join path advice."""
        question_lower = question.lower()

        # Check for client + district scenario
        has_client = "client" in table_names
        has_district = "district" in table_names
        has_account = "account" in table_names

        # If we have client/account + district, there's potential ambiguity
        if has_district and (has_client or has_account):
            return True

        # Check for location-related keywords
        location_keywords = [
            "region", "district", "prague", "bohemia", "moravia",
            "location", "where", "live", "from", "in"
        ]

        if any(kw in question_lower for kw in location_keywords):
            if has_client or has_account:
                return True

        return False

    def _build_context(
        self,
        question: str,
        evidence: str,
        table_names: List[str],
        semantic_context: Dict[str, Any]
    ) -> str:
        """Build context for LLM."""
        lines = [
            f"Question: {question}",
            f"\nTables involved: {', '.join(table_names)}"
        ]

        if evidence:
            lines.append(f"\nEvidence: {evidence}")

        # Add join recommendations from semantic context if available
        join_recs = semantic_context.get("join_recommendations", [])
        if join_recs:
            lines.append("\nSemantic hints from embedding search:")
            for jr in join_recs:
                lines.append(f"  - {jr['table']}.{jr['column']} → {jr['target_table']}: {jr['meaning']}")

        # Add schema context
        lines.append("\nRelevant Foreign Keys:")
        lines.append("  - client.district_id → district (where CLIENT lives)")
        lines.append("  - account.district_id → district (where ACCOUNT branch is)")
        lines.append("  - client.client_id ← disp.client_id (client's dispositions)")
        lines.append("  - account.account_id ← disp.account_id (account's dispositions)")
        lines.append("  - disp.disp_id ← card.disp_id (cards through disposition)")

        return "\n".join(lines)

    def format_recommendations_for_prompt(
        self,
        recommendations: Dict[str, Any]
    ) -> str:
        """
        Format recommendations for downstream agents.

        Args:
            recommendations: Join path recommendations

        Returns:
            Formatted string for prompts
        """
        lines = ["JOIN PATH GUIDANCE:"]

        # Recommendations
        recs = recommendations.get("join_recommendations", [])
        if recs:
            lines.append("\n**USE THESE PATHS:**")
            for r in recs:
                lines.append(
                    f"  - {r['from_table']} → {r['to_table']} "
                    f"via {r['via_column']}"
                )
                lines.append(f"    Reason: {r['reason']}")

        # Paths to avoid
        avoids = recommendations.get("avoid_paths", [])
        if avoids:
            lines.append("\n**AVOID THESE PATHS:**")
            for a in avoids:
                lines.append(f"  - {a['path']}")
                lines.append(f"    Reason: {a['reason']}")

        # Analysis
        analysis = recommendations.get("semantic_analysis", "")
        if analysis:
            lines.append(f"\n**ANALYSIS:** {analysis}")

        return "\n".join(lines)


class QuickJoinAdvisor:
    """
    Fast, rule-based join advisor for common patterns.

    Uses heuristics instead of LLM for speed.
    Falls back to LLMJoinAdvisor for complex cases.
    """

    # Heuristic rules for common patterns
    QUICK_RULES = {
        # Pattern: (keyword_in_question, table1, table2) → recommended path
        ("female client", "client", "district"): {
            "use": "client.district_id",
            "reason": "Client demographics → client's location"
        },
        ("male client", "client", "district"): {
            "use": "client.district_id",
            "reason": "Client demographics → client's location"
        },
        ("clients in", "client", "district"): {
            "use": "client.district_id",
            "reason": "Client location query"
        },
        ("clients from", "client", "district"): {
            "use": "client.district_id",
            "reason": "Client origin query"
        },
        ("accounts in", "account", "district"): {
            "use": "account.district_id",
            "reason": "Account location query"
        },
        ("accounts from", "account", "district"): {
            "use": "account.district_id",
            "reason": "Account branch query"
        },
        ("branch location", "account", "district"): {
            "use": "account.district_id",
            "reason": "Branch location explicitly mentioned"
        },
        ("client live", "client", "district"): {
            "use": "client.district_id",
            "reason": "Client residence query"
        },
    }

    @classmethod
    def quick_advise(
        cls,
        question: str,
        table_names: List[str]
    ) -> Optional[Dict[str, Any]]:
        """
        Get quick advice based on heuristics.

        Args:
            question: Natural language question
            table_names: List of involved tables

        Returns:
            Quick recommendation or None if LLM needed
        """
        question_lower = question.lower()

        for (keyword, t1, t2), advice in cls.QUICK_RULES.items():
            if keyword in question_lower:
                if t1 in table_names and t2 in table_names:
                    return {
                        "join_recommendations": [{
                            "from_table": t1,
                            "to_table": t2,
                            "via_column": advice["use"],
                            "reason": advice["reason"],
                            "confidence": 0.9,
                            "source": "heuristic"
                        }],
                        "avoid_paths": [],
                        "semantic_analysis": f"Quick rule matched: '{keyword}'"
                    }

        return None
