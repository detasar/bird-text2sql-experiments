# Rollback Information

## What Was Changed (Semantic Retrieval Experiment)

### New Files Added
1. `src/knowledge_builders/semantic_ontology_builder.py`
2. `src/agents/knowledge/semantic_retriever.py`
3. `src/agents/schema/join_path_advisor.py`
4. `build_semantic_ontology.py`
5. `data/ontologies/financial_semantic_ontology.json`
6. `data/semantic_cache/financial_embeddings.json`

### Modified Files
1. `src/agents/__init__.py` - Added SemanticRetriever, HybridRetriever, JoinPathAdvisor imports
2. `src/agents/knowledge/__init__.py` - Added SemanticRetriever, HybridRetriever exports
3. `src/agents/schema/__init__.py` - Added JoinPathAdvisor, QuickJoinAdvisor exports
4. `src/orchestrator.py` - Added new agents to pipeline

---

## How to Rollback

### Option 1: Remove New Agents from Pipeline (Minimal Change)

Edit `src/orchestrator.py`:

1. Remove these imports:
```python
SemanticRetriever,  # NEW: Semantic retrieval
JoinPathAdvisor,  # NEW: Semantic join path advisor
```

2. Remove initialization in `_init_agents()`:
```python
# DELETE these lines:
self.semantic_retriever = SemanticRetriever(...)
self.join_path_advisor = JoinPathAdvisor(...)
```

3. Remove nodes from graph:
```python
# DELETE:
graph.add_node("retrieve_semantic", self.semantic_retriever)
graph.add_node("advise_join_path", self.join_path_advisor)
```

4. Restore original edges:
```python
# Change this:
graph.add_edge("retrieve_rag", "retrieve_semantic")
graph.add_edge("retrieve_semantic", "compile_context")
# Back to:
graph.add_edge("retrieve_rag", "compile_context")

# Change this:
graph.add_edge("identify_tables", "advise_join_path")
graph.add_edge("advise_join_path", "identify_columns")
# Back to:
graph.add_edge("identify_tables", "identify_columns")
```

### Option 2: Git Restore (Full Rollback)

If using git, just checkout the previous commit before these changes.

---

## Baseline Performance

**Previous Run (without semantic retrieval):**
- Run ID: `run_20251207_214049`
- Accuracy: **74.5% (79/106)**
- Location: `data/training_data/run_20251207_214049/`

---

## Final Run Status

**Semantic Retrieval Experiment:**
- Started: 2025-12-07 22:53
- Stopped: 2025-12-07 (after ~56 examples)
- Final accuracy: **~64%** (36/56 correct)
- Status: **ROLLED BACK**

---

## Decision Made

**ROLLED BACK** because:
1. Accuracy dropped from **74.5%** to **~64%** (10+ point regression)
2. Clear negative trend visible early in experiment
3. Added complexity without benefit

---

## Rollback Completed

Changes reverted in `src/orchestrator.py`:
- Commented out SemanticRetriever and JoinPathAdvisor imports
- Removed agent initializations
- Removed graph nodes
- Restored original edges:
  - `retrieve_rag` → `compile_context` (was: retrieve_rag → retrieve_semantic → compile_context)
  - `identify_tables` → `identify_columns` (was: identify_tables → advise_join_path → identify_columns)

Pipeline is now back to baseline configuration achieving **74.5% accuracy**.
