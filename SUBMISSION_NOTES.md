# Submission verification notes

Do not describe a feature as live-verified unless the relevant dependency was installed and exercised.

## Architecture
ForgeAI 2.0 uses a modular monolith with persisted SQLite job/event state, stage checkpoints, immutable JSON run artifacts, hybrid retrieval (dense + BM25 + reciprocal-rank fusion + optional reranking), an Ollama/Groq provider adapter, a generic runtime, evaluation, bounded optimization and a non-technical Streamlit experience.

## Environment verification
Run `python scripts/preflight.py` before the live demonstration. It checks Python packages, model service availability and retrieval dependencies. Run `pytest -q`, then `python scripts/run_demos.py`. Preserve the generated `runtime_metadata.json` and `retrieval_diagnostics.json` in the submission.

## Live demo checklist
1. Start Ollama and verify the selected chat model is installed.
2. Confirm the embedding model and ChromaDB can initialize (first run downloads model weights).
3. Run the HR and marine procurement demos.
4. Confirm both report `dense_enabled: true`; confirm the LLM health check succeeds.
5. Run an unseen brief and document set live.
6. Inspect failures and report them honestly.
