# ForgeAI final reliability build

## What changed
- Lowered the default retrieval relevance threshold to avoid rejecting useful BM25/hybrid evidence on short policy documents.
- Added a clearly labelled extractive, source-attributed fallback for document questions when the configured LLM is unavailable or rate-limited. It does not pretend to be a generated answer.
- Changed factory evaluation to measure retrieval/evidence/citation/fact coverage deterministically instead of issuing one paid LLM generation call for every evaluation case.
- Kept the 24-case evaluation set and existing optimizer interface. `OPTIMIZER_PASSES` defaults to 0 to avoid repeated paid calls; set it to 1-3 only when desired.
- Existing provider adapter does not retry 4xx errors or HTTP 429 responses.

## Setup
1. Extract the project.
2. Create/activate a virtual environment.
3. `pip install -r requirements.txt`
4. Copy `.env.example` to `.env` (or restore your own private `.env`). Never share API keys.
5. Run `python scripts/preflight.py`, then `pytest -q`, then `streamlit run app.py`.

## Retrieval behaviour
- Dense embeddings + ChromaDB are used when dependencies and model files are available.
- BM25 remains an explicit sparse fallback if dense dependencies/model loading fail; diagnostics report which backend was used.
- The build must not be described as dense-vector verified unless `retrieval_diagnostics.json` says `dense_enabled: true`.

## API usage
Factory evaluation no longer calls the LLM once per each of the 24 test cases. Requirements extraction, compilation and optional eval-set generation can still use the configured provider. Chat generation uses the configured provider; if it is unavailable, document questions return relevant retrieved excerpts with source labels instead of a generic error.

## Verification performed in this build environment
- `PYTHONPATH=. pytest -q`: 17 passed.
- BM25 smoke checks retrieved `leave_policy.md` for annual-leave questions and `supplier_terms.md` for supplier-term questions.
- Dense ChromaDB verification was unavailable in this build environment because ChromaDB is not installed here. Install `requirements.txt` and check `retrieval_diagnostics.json` on the target machine before claiming dense retrieval is active.
