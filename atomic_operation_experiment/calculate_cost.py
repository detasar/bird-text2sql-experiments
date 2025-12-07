"""
Calculate API cost for a single pipeline run.

Based on actual API calls observed in logs.
"""

# OpenAI Pricing (as of Dec 2024)
PRICING = {
    "gpt-4o-mini": {
        "input": 0.15 / 1_000_000,   # $0.15 per 1M input tokens
        "output": 0.60 / 1_000_000,  # $0.60 per 1M output tokens
    },
    "gpt-4o": {
        "input": 2.50 / 1_000_000,   # $2.50 per 1M input tokens
        "output": 10.00 / 1_000_000, # $10.00 per 1M output tokens
    }
}

# Estimated token counts per agent (based on typical prompts/responses)
# Format: (model, input_tokens, output_tokens)
SINGLE_EXAMPLE_CALLS = [
    # Knowledge phase - most don't use LLM
    # ("evidence_parser", "gpt-4o-mini", 500, 200),  # Sometimes skipped
    
    # Question comprehension
    ("question_classifier", "gpt-4o-mini", 800, 300),
    ("entity_extractor", "gpt-4o-mini", 1000, 400),
    ("intent_disambiguator", "gpt-4o", 1200, 500),
    
    # Clarification layer
    ("ambiguity_detector", "gpt-4o", 1500, 800),
    ("guidance_provider", "gpt-4o", 1500, 800),
    ("clarity_verifier_q", "gpt-4o", 1200, 400),   # Verification question
    ("clarity_verifier_a", "gpt-4o", 1500, 600),   # Verification answer
    
    # Schema comprehension
    ("table_identifier", "gpt-4o-mini", 1500, 400),
    ("column_identifier", "gpt-4o-mini", 2000, 500),
    # join_path_finder - no LLM call usually
    
    # Bridging
    ("value_resolver", "gpt-4o-mini", 1200, 400),
    # calculation_inferencer - sometimes skipped
    
    # Synthesis
    # blueprint_generator - sometimes skipped
    ("sql_generator", "gpt-4o", 3000, 300),  # Uses gpt-4o when ambiguity detected
]

def calculate_single_run():
    """Calculate cost for a single example."""
    total_cost = 0.0
    
    print("=" * 70)
    print("COST BREAKDOWN FOR SINGLE EXAMPLE")
    print("=" * 70)
    print(f"{'Agent':<25} {'Model':<15} {'In Tok':<8} {'Out Tok':<8} {'Cost':<10}")
    print("-" * 70)
    
    for agent, model, input_tok, output_tok in SINGLE_EXAMPLE_CALLS:
        prices = PRICING[model]
        cost = (input_tok * prices["input"]) + (output_tok * prices["output"])
        total_cost += cost
        print(f"{agent:<25} {model:<15} {input_tok:<8} {output_tok:<8} ${cost:.5f}")
    
    print("-" * 70)
    print(f"{'TOTAL PER EXAMPLE':<50} ${total_cost:.5f}")
    
    return total_cost

def main():
    single_cost = calculate_single_run()
    
    print("\n" + "=" * 70)
    print("COST PROJECTIONS")
    print("=" * 70)
    
    examples_counts = [1, 10, 50, 100, 500, 1000]
    
    print(f"{'Examples':<15} {'Total Cost':<15} {'Can run with $24.68?':<20}")
    print("-" * 70)
    
    budget = 24.68
    
    for n in examples_counts:
        total = single_cost * n
        can_run = "YES" if total <= budget else "NO"
        remaining = budget - total
        print(f"{n:<15} ${total:<14.2f} {can_run:<10} (remaining: ${max(0, remaining):.2f})")
    
    # Calculate max examples
    max_examples = int(budget / single_cost)
    print(f"\n{'MAX EXAMPLES WITH $24.68:':<30} {max_examples} examples")
    print(f"{'Cost per 10 examples:':<30} ${single_cost * 10:.2f}")

if __name__ == "__main__":
    main()
