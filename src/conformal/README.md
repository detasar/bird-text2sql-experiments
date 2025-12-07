# Conformal Prediction for Text-to-SQL Uncertainty Quantification

> **"It's never a problem to ask for clarity, but it IS a problem to not ask for clarity when needed."**

## Overview

This module implements **conformal prediction-based uncertainty quantification** for text-to-SQL systems. The core insight is that many SQL generation failures stem from ambiguous or underspecified questions. By detecting these cases *before* generating SQL, we can flag them for human review or engage in clarifying dialogue.

---

## Executive Summary

### What We Built
- **Uncertainty classifier** that predicts if a question is answerable (F1: 0.7349)
- **Conformal calibration** providing 90% coverage guarantee
- **Two-shot clarification dialogue** for uncertain questions
- **Full pipeline integration** with the agentic SQL generator

### Key Findings

| Component | Result | Status |
|-----------|--------|--------|
| Uncertainty Detection | 95.1% recall on failures | **Working well** |
| Simulated Clarification | -20.76% accuracy drop | **Needs real users** |
| Best Use Case | Human-in-the-loop flagging | **Recommended** |

---

## Benchmark Results

### Full Pipeline Comparison (Financial DB, 106 examples)

| Metric | Baseline | With Conformal | Delta |
|--------|----------|----------------|-------|
| **Execution Accuracy** | 55.66% | 34.9% | **-20.76%** |
| Simple Questions | 67.7% | 46.8% | -20.9% |
| Moderate Questions | 40.5% | 16.2% | -24.3% |
| Challenging Questions | 28.6% | 28.6% | 0% |
| Processing Time | 36 min | 50 min | +14 min |

### Why Simulated Clarification Hurt Performance

| Clarification Mode | Accuracy | Count |
|-------------------|----------|-------|
| Direct (no clarification) | **66.7%** | 9 |
| With clarification | 32.0% | 97 |

**Root Causes:**
1. Simulated user lacks ground-truth information
2. Refined questions become verbose but less precise
3. 91.5% clarification rate is too aggressive (threshold 0.6 too low)

### Uncertainty Detection Performance (Offline)

| Metric | Value | Interpretation |
|--------|-------|----------------|
| **Recall** | 95.1% | Catches 39/41 failed questions |
| Precision | 52.0% | 52% of flags are true positives |
| F1 Score | 0.685 | Balanced metric |

**Detection by Difficulty:**

| Difficulty | Total Failed | Caught | Rate |
|------------|--------------|--------|------|
| Simple | 18 | 16 | 88.9% |
| Moderate | 18 | 18 | **100%** |
| Challenging | 5 | 5 | **100%** |

### Probability Analysis

- Average P(answerable) for **failed** questions: **0.358**
- Average P(answerable) for **passed** questions: **0.421**
- The model correctly assigns lower confidence to questions that will fail

---

## Architecture

```
┌─────────────────────────────────────────────────────────────────────┐
│                     ConformalAgenticPipeline                         │
├─────────────────────────────────────────────────────────────────────┤
│                                                                      │
│  ┌──────────────┐    ┌──────────────┐    ┌────────────────┐         │
│  │   Question   │───►│   Conformal  │───►│    Decision    │         │
│  │   + Evidence │    │   Predictor  │    │     Engine     │         │
│  └──────────────┘    └──────────────┘    └────────────────┘         │
│                             │                     │                  │
│                             ▼            ┌───────┴───────┐          │
│                      P(answerable)       │               │          │
│                      P(needs_clarif)  Confident      Uncertain      │
│                                       (≥ 0.6)        (< 0.6)        │
│                                          │               │          │
│                                          ▼               ▼          │
│                                    ┌──────────┐   ┌────────────┐    │
│                                    │ Generate │   │  Two-Shot  │    │
│                                    │   SQL    │   │  Dialogue  │    │
│                                    └──────────┘   └────────────┘    │
│                                                          │          │
│                                                          ▼          │
│                                                ┌──────────────┐     │
│                                                │   Refined    │     │
│                                                │   Question   │     │
│                                                └──────────────┘     │
│                                                          │          │
│                                                          ▼          │
│                                                ┌──────────────┐     │
│                                                │ Generate SQL │     │
│                                                └──────────────┘     │
└─────────────────────────────────────────────────────────────────────┘
```

---

## Two-Shot Clarification Dialogue

When uncertainty is detected, the system can engage in a two-shot dialogue:

### Shot 1: Clarification
```
System:  "What do you mean by 'high-value transactions'?
          Could you specify a threshold amount?"
User:    "Transactions over $10,000"
```

### Shot 2: Verification
```
System:  "Let me confirm: you want to find all transactions
          with amounts greater than $10,000. Is that correct?"
User:    "Yes, exactly."
```

### Result: Refined Question
```
"List all transactions where the amount exceeds $10,000"
```

---

## Module Components

### 1. Dataset Generator (`dataset_generator.py`)

Generates balanced training data:
- **Positive examples** (label=1): Original BIRD questions (clear and answerable)
- **Negative examples** (label=0): Synthetically generated ambiguous questions

**10 Ambiguity Types:**
| Type | Example Pattern |
|------|-----------------|
| `missing_filter` | Removed WHERE conditions |
| `ambiguous_aggregation` | Unclear COUNT/SUM/AVG |
| `undefined_term` | Vague terms ("active", "VIP") |
| `temporal_ambiguity` | Unclear time references |
| `entity_ambiguity` | Multiple possible entities |
| `threshold_ambiguity` | Undefined numeric boundaries |
| `scope_ambiguity` | Unclear data scope |
| `comparison_ambiguity` | Missing comparison criteria |
| `acronym_jargon` | Unexplained technical terms |
| `output_format_ambiguity` | Unclear result format |

### 2. Classifier (`classifier.py`)

Binary classifier predicting if a question needs clarification:

| Property | Value |
|----------|-------|
| Input | Question + Evidence (embedded) |
| Embedding Model | text-embedding-3-small |
| Best Model | VotingClassifier (LogReg + RF + XGBoost) |
| F1 Score | 0.7349 |

### 3. Calibrator (`calibrator.py`)

Split conformal prediction for calibrated uncertainty:

| Property | Value |
|----------|-------|
| Method | Split conformal with non-conformity scores |
| Target Coverage | 90% (α = 0.1) |
| Actual Coverage | 90.33% |
| Calibrated Threshold | 0.6826 |

### 4. Pipeline Integration (`pipeline_integration.py`)

Wraps the agentic pipeline with uncertainty handling:

| Property | Value |
|----------|-------|
| Clarity Threshold | 0.6 (ask if P(answerable) < 60%) |
| Philosophy | Better to ask than to miss ambiguity |
| Dialogue | Two-shot (clarify + verify) |

---

## Usage

### Training the Model

```bash
# Step 1: Generate dataset (1200 train, 600 calibration, 300 test)
python scripts/12_generate_conformal_dataset.py

# Step 2: Train classifier with deep hyperparameter search
python scripts/12c_train_deep.py

# Step 3: Test the pipeline
python scripts/13_test_conformal_pipeline.py
```

### Integration with Pipeline

```python
from src.conformal.pipeline_integration import load_conformal_pipeline
from src.methods.agentic_pipeline import create_agentic_pipeline

# Create base pipeline
base_pipeline = create_agentic_pipeline(
    llm_client=llm,
    db_path=db_path,
    db_id="financial",
    train_examples=train_examples,
)

# Wrap with conformal prediction
conformal_pipeline = load_conformal_pipeline(
    base_pipeline,
    clarity_threshold=0.9,  # Recommended: only flag truly uncertain
)

# Generate SQL with uncertainty handling
sql, metadata = conformal_pipeline.generate_sql(
    question="Show me the high-value transactions",
    evidence="",
    provide_clarification=True,
)

# Check results
print(f"P(answerable): {metadata['probabilities'][1]:.3f}")
print(f"Clarification triggered: {metadata['clarification_triggered']}")
print(f"Generated SQL: {sql}")
```

### Using for Human-in-the-Loop (Recommended)

```python
# Get uncertainty score without auto-clarification
sql, metadata = conformal_pipeline.generate_sql(
    question=user_question,
    provide_clarification=False,  # Don't auto-clarify
)

prob_answerable = metadata['probabilities'][1]

if prob_answerable < 0.5:
    # Flag for human review
    print(f"Low confidence ({prob_answerable:.2f}) - needs human review")
else:
    # Proceed with generated SQL
    execute_sql(sql)
```

---

## Data Directory Structure

```
data/conformal/
├── splits/
│   ├── train.json          # 1200 training examples
│   ├── calibration.json    # 600 calibration examples
│   └── test.json           # 300 test examples
├── embeddings/
│   ├── train_embeddings.npy
│   ├── val_embeddings.npy
│   └── test_embeddings.npy
├── model/
│   ├── classifier.joblib
│   ├── scaler.joblib
│   └── config.json
├── calibrator/
│   └── calibrator.json
├── training_summary_deep.json
└── failure_analysis.json
```

---

## Theoretical Background

### Conformal Prediction

Conformal prediction provides **distribution-free uncertainty quantification** with finite-sample coverage guarantees:

1. **Non-conformity Score**: Measure how "unusual" each prediction is
   ```
   s(x, y) = 1 - P(y | x)
   ```

2. **Calibration**: Find threshold τ on held-out data
   ```
   P(s(x, y) ≤ τ) ≥ 1 - α
   ```

3. **Prediction Set**: Include labels with low non-conformity
   ```
   C(x) = {y : s(x, y) ≤ τ}
   ```

4. **Coverage Guarantee**:
   ```
   P(y_true ∈ C(x)) ≥ 1 - α
   ```

### Why This Works for Text-to-SQL

1. **Ambiguous questions have higher uncertainty** - The classifier learns underspecification patterns
2. **Coverage guarantee** - Even with imperfect classification, we catch most uncertain cases
3. **Biased towards asking** - Philosophy prioritizes false positives over false negatives

---

## Performance Analysis

### Confusion Matrix

```
                        Predicted
                    Flag     Don't Flag
Actual Failed  │    39    │     2      │  ← 95.1% recall
Actual Passed  │    36    │    29      │  ← 44.6% false positive rate
```

### Design Philosophy

The 52% precision (meaning ~half of flags are unnecessary) is **intentional**:
- **False Positive** (unnecessary question): Minor inconvenience
- **False Negative** (missed ambiguity): Incorrect SQL, user frustration

We accept more false positives to achieve 95%+ recall on failures.

---

## Scripts Reference

| Script | Purpose |
|--------|---------|
| `12_generate_conformal_dataset.py` | Generate training dataset |
| `12b_train_fast.py` | Quick training (3 models) |
| `12c_train_deep.py` | Deep training (15+ configs) |
| `13_test_conformal_pipeline.py` | Test on synthetic examples |
| `14_analyze_failures_with_conformal.py` | Validate on benchmark failures |
| `15_run_conformal_pipeline_demo.py` | End-to-end demo with dialogue |
| `16_benchmark_conformal_pipeline.py` | Full benchmark comparison |

---

## Configuration

### Key Parameters

| Parameter | Default | Recommended | Description |
|-----------|---------|-------------|-------------|
| `alpha` | 0.1 | 0.1 | Target error rate (90% coverage) |
| `clarity_threshold` | 0.6 | **0.9** | Ask if P(answerable) < this |
| `embedding_model` | text-embedding-3-small | - | OpenAI embedding model |

### Tuning Guidelines

Based on benchmark results:

| Threshold | Behavior | Use Case |
|-----------|----------|----------|
| **0.9** | Conservative, few flags | Production with real users |
| 0.7 | Moderate flagging | Balanced approach |
| 0.6 | Aggressive, many flags | Research/analysis only |

---

## Recommended Usage

Based on our benchmark findings:

### Best Use Cases
1. **Human-in-the-loop flagging** - Flag uncertain questions for human review
2. **Confidence scoring** - Provide P(answerable) scores to downstream systems
3. **Selective generation** - Skip SQL generation for very uncertain questions

### Not Recommended
- **Automated clarification without real user input** - Simulated responses degrade accuracy

---

## Lessons Learned

1. **Uncertainty detection is effective** - 95.1% recall on catching failures
2. **Simulated users don't help** - Real human interaction is needed for clarification
3. **Threshold tuning is critical** - 0.6 is too aggressive; use 0.9+ in production
4. **Coverage guarantees work** - Conformal prediction delivers promised coverage

---

## Future Improvements

| Priority | Improvement | Expected Impact |
|----------|-------------|-----------------|
| High | Real user interaction | Enable effective clarification |
| High | Increase default threshold to 0.9 | Reduce false positives |
| Medium | Active learning from failures | Improve classifier over time |
| Medium | Selective clarification | Only clarify when evidence suggests ambiguity |
| Low | Domain adaptation | Fine-tune for specific database schemas |
| Low | Explanation generation | Tell users why clarification is needed |

---

## References

- [Conformal Prediction Under Covariate Shift](https://arxiv.org/abs/1904.06019)
- [BIRD Benchmark](https://bird-bench.github.io/)
- [Text-to-SQL Survey](https://arxiv.org/abs/2208.13629)
- [Uncertainty Quantification in Deep Learning](https://arxiv.org/abs/2107.03342)

---

## License

This module is part of the BIRD-POC project for text-to-SQL research.
