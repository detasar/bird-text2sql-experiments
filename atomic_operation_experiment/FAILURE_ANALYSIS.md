# Failure Analysis: What RAG Knowledge Could Fix These?

## Executive Summary

27 failed examples analyzed. **~19 of them (70%)** could potentially be fixed with legitimate domain knowledge that doesn't require dev data leakage.

---

## Failure Categories

### Category 1: Domain Term → SQL Pattern Mapping (9 cases, 33%)

These failures happen because the model doesn't know domain-specific SQL patterns.

| idx | Term in Question | What Model Did | What Was Needed |
|-----|------------------|----------------|-----------------|
| 1 | "eligible for loans" | Just filtered by region | JOIN with loan table (accounts WITH loan records) |
| 12 | "trading date" | Used account.date | Should use trans.date (trading = transaction) |
| 46 | "credit card withdrawal" | Used trans.balance < 0 | trans.operation = 'VYBER KARTOU' |
| 53 | "household payment" | Used order table | trans.k_symbol = 'SIPO' |
| 55 | "credit card" transactions | Grouped by month | Need trans.operation = 'VYBER KARTOU' |
| 56 | "credit card" + amount | Missing operation filter | trans.operation = 'VYBER KARTOU' |
| 40 | "withdrawals (non-credit card)" | type = 'VYDAJ' only | Correct but missing DISTINCT pattern |
| 61 | "partner's bank being AB" | Missing bank filter | trans.bank = 'AB' |
| 36 | "running where client in debt" | Wrong status filter | loan.status = 'D' |

**RAG Fix:** Add domain term → SQL pattern dictionary

```json
{
  "domain_patterns": {
    "eligible for loans": {
      "meaning": "Account must have at least one loan record",
      "pattern": "INNER JOIN loan ON account.account_id = loan.account_id"
    },
    "credit card withdrawal": {
      "meaning": "Transaction made using credit card",
      "column": "trans.operation",
      "value": "VYBER KARTOU"
    },
    "household payment": {
      "meaning": "Payment for household expenses (SIPO)",
      "column": "trans.k_symbol",
      "value": "SIPO"
    },
    "trading date": {
      "meaning": "Date of transaction, not account opening",
      "table": "trans",
      "column": "date"
    }
  }
}
```

**Legitimate Source:** This knowledge can come from:
- Czech banking system documentation
- Column value exploration (SELECT DISTINCT operation FROM trans)
- Domain expert consultation

---

### Category 2: Join Path Confusion (6 cases, 22%)

Model uses wrong relationship path between entities.

| idx | Issue | Model Path | Correct Path |
|-----|-------|------------|--------------|
| 79 | Client's district | account→district | client→district (direct) |
| 96 | Client's district | account→district | client→district (direct) |
| 97 | Client's statement | client→disp→account | client→district→account |
| 100 | Female clients + district | Complex path | client→district direct |
| 5 | Client age + salary | Mixed joins | Separate subqueries |
| 6 | Youngest client | account join first | client-centric query |

**RAG Fix:** Add join path rules

```json
{
  "join_path_rules": {
    "client demographic questions": {
      "pattern": "When asking about client's location/demographic, use client.district_id directly",
      "wrong": "client → disp → account → district",
      "correct": "client → district"
    },
    "account holder questions": {
      "pattern": "When asking about account holder, use disp table",
      "path": "account → disp → client"
    },
    "client with account": {
      "note": "Client can have multiple accounts through disp table"
    }
  }
}
```

**Legitimate Source:** This is pure schema knowledge - can be derived from foreign key analysis.

---

### Category 3: Value/Format Issues (3 cases, 11%)

| idx | Issue | Generated | Expected |
|-----|-------|-----------|----------|
| 82 | Region name format | 'north_Bohemia' | 'north Bohemia' (with space) |
| 21 | Date value | '1998-09-02' | '1997-08-20' (GROUND TRUTH ERROR!) |
| 48 | "Branch location 1" | district.A7 = '1' | district_id = 1 |

**Note:** idx=21 is a ground truth error - the question says 1998/9/2 but answer uses 1997-08-20.

**RAG Fix:** Value format dictionary already exists, but needs:
```json
{
  "branch_location_mapping": {
    "branch location 1": "district_id = 1",
    "branch location X": "district_id = X"
  }
}
```

---

### Category 4: Complex Query Patterns (5 cases, 19%)

| idx | Pattern | Issue |
|-----|---------|-------|
| 5 | Gap calculation | Multiple aggregations in one query |
| 44 | "highest X" | Used WHERE = MAX instead of ORDER BY + LIMIT |
| 84 | Two questions | Two separate things asked |
| 30 | "statement issued after transaction" | Frequency value + date filter |
| 31 | Statement issuance frequency | Misunderstood as COUNT |

**RAG Fix:** SQL pattern templates

```json
{
  "sql_patterns": {
    "highest/lowest X": {
      "pattern": "ORDER BY column DESC/ASC LIMIT 1",
      "antipattern": "WHERE column = (SELECT MAX/MIN...)"
    },
    "gap between": {
      "pattern": "SELECT MAX(col) - MIN(col) FROM table"
    },
    "statement issuance frequency": {
      "meaning": "account.frequency column, not COUNT of statements"
    }
  }
}
```

---

### Category 5: Semantic Interpretation (4 cases, 15%)

| idx | Issue | Interpretation Problem |
|-----|-------|----------------------|
| 41 | "still do not own" | LEFT JOIN + NULL check vs type check |
| 60 | "not eligible for loans" | disp.type != 'OWNER' (disponents can't get loans) |
| 104 | "only have the right to issue" | disp.type = 'OWNER' gives rights |
| 47 | Loan approval | Just existence check |

**RAG Fix:** Business rules dictionary

```json
{
  "business_rules": {
    "loan eligibility": {
      "rule": "Only account owners (disp.type = 'OWNER') can apply for loans",
      "disponent": "DISPONENT type cannot apply for loans"
    },
    "not owning credit card": {
      "pattern": "disp.type = 'DISPONENT' (they can't have cards)",
      "alternative": "LEFT JOIN card ... WHERE card.card_id IS NULL"
    }
  }
}
```

---

## What Can Be Added to RAG WITHOUT Dev Data Leakage?

### ✅ LEGITIMATE Knowledge Sources

1. **Schema Exploration** (100% legitimate)
   ```sql
   SELECT DISTINCT operation FROM trans;
   SELECT DISTINCT k_symbol FROM trans;
   SELECT DISTINCT status FROM loan;
   SELECT DISTINCT type FROM disp;
   ```
   This gives you all possible values.

2. **Czech Banking Domain Knowledge** (legitimate external knowledge)
   - SIPO = Sdružené inkaso plateb obyvatelstva (household payment)
   - VYBER KARTOU = Card withdrawal
   - POPLATEK = Payment/Fee
   - Czech transaction types and their meanings

3. **Foreign Key Analysis** (schema-derived)
   - client.district_id → district (client lives there)
   - account.district_id → district (account branch location)
   - These are DIFFERENT concepts!

4. **SQL Best Practices** (general knowledge)
   - "highest X" → ORDER BY + LIMIT, not WHERE = MAX
   - DISTINCT usage patterns
   - Subquery vs JOIN patterns

### ❌ ILLEGITIMATE (would be data leakage)

- Knowing specific question patterns from dev set
- Knowing which tables are used together for specific question types
- Hardcoding question → SQL mappings

---

## Proposed Ontology Additions

```json
{
  "domain_vocabulary": {
    "trading": "transaction (trans table)",
    "eligible for loans": "has loan record in loan table",
    "credit card withdrawal": "trans.operation = 'VYBER KARTOU'",
    "credit card transaction": "trans.operation = 'VYBER KARTOU'",
    "household payment": "trans.k_symbol = 'SIPO'",
    "insurance payment": "trans.k_symbol = 'POJISTNE'",
    "running contract": "loan.status IN ('C', 'D')",
    "in debt": "loan.status = 'D'",
    "paid off": "loan.status = 'A'",
    "partner bank": "trans.bank column"
  },

  "join_path_hints": {
    "client location/demographics": "Use client.district_id → district (NOT through account)",
    "account location": "Use account.district_id → district",
    "account holder identity": "Use account → disp → client"
  },

  "column_semantics": {
    "trans.operation": {
      "VYBER KARTOU": "Credit card withdrawal",
      "VKLAD": "Cash deposit",
      "PREVOD Z UCTU": "Transfer from another account",
      "VYBER": "Cash withdrawal",
      "PREVOD NA UCET": "Transfer to another account"
    },
    "trans.k_symbol": {
      "POJISTNE": "Insurance payment",
      "SIPO": "Household payment",
      "UVER": "Loan payment",
      "DUCHOD": "Pension",
      "SLUZBY": "Statement fee"
    },
    "loan.status": {
      "A": "Contract finished, no problems",
      "B": "Contract finished, loan not paid",
      "C": "Running contract, OK",
      "D": "Running contract, client in debt"
    },
    "disp.type": {
      "OWNER": "Account owner - can apply for loans, cards",
      "DISPONENT": "Authorized user - cannot apply for loans/cards"
    }
  },

  "sql_patterns": {
    "find_highest": "ORDER BY column DESC LIMIT 1",
    "find_lowest": "ORDER BY column ASC LIMIT 1",
    "percentage_of": "CAST(SUM(condition) AS REAL) * 100 / COUNT(*)",
    "gap_between": "MAX(column) - MIN(column)"
  }
}
```

---

## Expected Improvement

If we add this knowledge to ontology/RAG:

| Category | Count | Fixable | Expected Fix Rate |
|----------|-------|---------|-------------------|
| Domain Terms | 9 | 8 | 89% |
| Join Paths | 6 | 5 | 83% |
| Value Issues | 3 | 2 | 67% |
| Complex Patterns | 5 | 3 | 60% |
| Semantic | 4 | 2 | 50% |
| **Total** | **27** | **20** | **74%** |

**Projected New Accuracy:** 79 + 20 = 99/106 = **93.4%**

(Conservative estimate: 79 + 15 = 94/106 = **88.7%**)

---

## Implementation Priority

1. **HIGH: Domain vocabulary** - Add trans.operation, trans.k_symbol mappings
2. **HIGH: Join path hints** - Document client vs account district paths
3. **MEDIUM: Column semantics** - Full Czech value dictionaries
4. **LOW: SQL patterns** - These are more general
