# Training Data Collection

This directory contains training data collected from Text-to-SQL pipeline runs. Each run creates a timestamped subdirectory with JSONL files suitable for LLM fine-tuning.

---

## Directory Structure

```
training_data/
├── README.md                              # This file
├── run_YYYYMMDD_HHMMSS/                  # Individual run directories
│   ├── README.md                         # Run-specific documentation
│   ├── run_summary.json                  # Summary statistics
│   ├── jsonl/
│   │   ├── training_data.jsonl          # All examples
│   │   ├── sql_generation_training.jsonl # Correct examples only
│   │   └── clarification_training.jsonl  # Clarification examples (if any)
│   └── raw_states/
│       └── example_XXX.json              # Full pipeline state per example
└── ...
```

---

## Available Runs

| Run ID | Date | Database | Examples | Accuracy | Notes |
|--------|------|----------|----------|----------|-------|
| run_20251207_214049 | 2025-12-07 | financial | 106 | 74.5% | Full financial benchmark |

---

## Data Formats

### Training Data JSONL

Compatible with OpenAI fine-tuning API and most LLM training frameworks.

```json
{
  "messages": [
    {"role": "system", "content": "You are a text-to-SQL expert..."},
    {"role": "user", "content": "Question: ...\n\nEvidence: ..."},
    {"role": "assistant", "content": "SELECT ..."}
  ],
  "metadata": {
    "db_id": "financial",
    "is_correct": true,
    "generated_sql": "...",
    "clarified_question": "..."
  }
}
```

### SQL Generation Training

Only includes correct examples - recommended for fine-tuning:
- Uses ground truth SQL as target
- Filtered for execution success
- Higher quality training signal

### Clarification Training

Examples where ambiguity was detected and clarification provided:
- Input: Original question + detected ambiguities
- Output: Clarified interpretation + semantic meanings
- Useful for training clarification models

---

## Usage

### Fine-Tuning with OpenAI

```bash
# Navigate to a run directory
cd run_20251207_214049/jsonl

# Upload and create fine-tuning job
openai api fine_tunes.create \
  -t sql_generation_training.jsonl \
  -m gpt-3.5-turbo \
  --suffix "text2sql"
```

### Fine-Tuning with Hugging Face

```python
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM
from trl import SFTTrainer

# Load dataset
dataset = load_dataset('json', data_files='sql_generation_training.jsonl')

# Apply chat template
def format_example(example):
    return tokenizer.apply_chat_template(
        example['messages'],
        tokenize=False
    )

# Train with SFTTrainer
trainer = SFTTrainer(
    model=model,
    train_dataset=dataset['train'],
    formatting_func=format_example,
    ...
)
```

### Combining Multiple Runs

```python
import json
from pathlib import Path

# Collect all correct examples from all runs
all_examples = []
for run_dir in Path('training_data').glob('run_*'):
    jsonl_path = run_dir / 'jsonl' / 'sql_generation_training.jsonl'
    if jsonl_path.exists():
        with open(jsonl_path) as f:
            for line in f:
                all_examples.append(json.loads(line))

# Save combined dataset
with open('combined_training.jsonl', 'w') as f:
    for ex in all_examples:
        f.write(json.dumps(ex) + '\n')
```

---

## Creating New Runs

Use the parallel runner script:

```bash
cd /Users/Lenovo1/Desktop/bird-poc/atomic_operation_experiment
python3 run_106_parallel.py
```

Each run automatically:
1. Creates a timestamped directory
2. Saves all examples in JSONL format
3. Saves full pipeline states
4. Generates summary statistics

---

## Quality Metrics

When evaluating training data quality, consider:

| Metric | Description | Target |
|--------|-------------|--------|
| Accuracy | % of correct SQL generations | >70% |
| Execution Success | % of SQL that executes | >95% |
| Diversity | Variety of query patterns | High |
| Coverage | Schema elements used | Complete |

---

## Notes

- Training data uses ground truth SQL for correct examples
- Metadata includes generated SQL for comparison
- Raw states contain full pipeline context for debugging
- Clarification data captures semantic interpretation process
