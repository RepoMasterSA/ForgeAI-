# ForgeAI 2.0 — The Agent Engineering Factory

ForgeAI turns a plain-language request into an assistant in either document-grounded or general-knowledge mode. With documents, it checks evidence, creates document-derived tests, measures failures and applies bounded repairs. Without documents, it builds a general-knowledge assistant with explicit uncertainty and privacy boundaries; it does not claim document grounding or invent a document-based evaluation score.

## Product experience

The front end is designed for a non-technical requester:
- **Build an assistant:** describe the task, optionally upload knowledge and choose the communication style. No-upload builds use general model knowledge and are clearly labelled.
- **Knowledge coverage:** see what the documents support, partly support or do not cover; general-knowledge builds show that no document coverage is available.
- **Try your assistant:** ask questions and inspect the source passages behind answers.
- **Quality report:** see test outcomes, remaining weaknesses and changes made during improvement.

## Architecture

A durable modular monolith:
- Streamlit user experience.
- FastAPI service API.
- SQLite job/event store with stage-level progress and artifact checkpoints.
- Document ingestion with page/source/section metadata and content hashes.
- Hybrid retrieval: Sentence Transformers dense embeddings + ChromaDB vector persistence, BM25 sparse retrieval, reciprocal-rank fusion and optional Cross-Encoder reranking.
- Provider adapter for Ollama, Groq, OpenAI, Anthropic and Gemini. Provider/model selection is environment-configurable; embeddings and retrieval remain provider-independent.
- Declarative agent definitions, allow-listed tools and a generic runtime.
- Document-derived evaluations, deterministic judge signals, bounded critic/optimizer and regression protection.
- Immutable JSON artifacts per run.

The architecture deliberately avoids microservices and unnecessary infrastructure. It is deployable as one application while keeping subsystem boundaries clear.

## Setup

Python 3.10+.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

Choose one language-model provider in `.env` (`LLM_PROVIDER`). Add only the matching API key and set its model name. Supported providers:

| Provider | `.env` key | Low-cost starting model |
|---|---|---|
| Google Gemini | `GEMINI_API_KEY` | `gemini-3.5-flash-lite` |
| Anthropic | `ANTHROPIC_API_KEY` | `claude-haiku-5-5` |
| OpenAI | `OPENAI_API_KEY` | `gpt-6-luna` |
| Groq | `GROQ_API_KEY` | Set a currently available Groq model |
| Ollama | local service | `llama3.2` |

Example for Gemini:
```dotenv
LLM_PROVIDER=gemini
GEMINI_API_KEY=your_key
GEMINI_MODEL=gemini-3.5-flash-lite
LLM_MAX_OUTPUT_TOKENS=1024
```

For Ollama, start the local service and pull the model:
```bash
ollama pull llama3.2
```

The default dense embedding model is `sentence-transformers/all-MiniLM-L6-v2`; it downloads on first use. ChromaDB persists vectors locally. The optional Cross-Encoder downloads on first use too. If dense retrieval is unavailable, ForgeAI reports a BM25-only mode rather than disguising it as hybrid retrieval.

Run the friendly UI:
```bash
streamlit run app.py
```

Run the API:
```bash
uvicorn forgeai.api:app --host 0.0.0.0 --port 8000
```

Run both demonstrations:
```bash
python scripts/run_demos.py
```

## Compare language models fairly

Use the exact same saved agent definition, document set, retrieval configuration and evaluation cases for each model. The benchmark does not regenerate prompts or run the optimizer, so only the model changes.

Configure the API keys for the providers you want to compare in `.env`, then run a low-cost 12-case pilot:
```bash
python scripts/compare_models.py --run-dir runs/demo_01_hr --limit 12 --max-output-tokens 512
```

Run the complete saved evaluation set (more API usage):
```bash
python scripts/compare_models.py --run-dir runs/demo_01_hr --limit 24 --max-output-tokens 512
```

Choose models explicitly:
```bash
python scripts/compare_models.py --models groq:YOUR_GROQ_MODEL openai:gpt-6-luna anthropic:claude-haiku-5-5 gemini:gemini-3.5-flash-lite
```

The script writes per-model JSON, a comparison summary and per-case CSV under `runs/<demo>/model_comparison/`. It records provider-reported token usage and latency. Cost estimates are included only where the script has an explicit list-price entry; otherwise check the provider billing dashboard. `--max-cost-usd` stops a run after its estimated cost crosses the threshold for models with known embedded rates. `LLM_MAX_OUTPUT_TOKENS` and `--max-output-tokens` bound response length but do not guarantee a total bill ceiling.

Run tests:
```bash
pytest -q
```

## Strict release mode

Set `STRICT_MODE=true` to prevent a build from being released if the dense embedding subsystem or configured LLM is unavailable. This is intended for verified demos and deployment gates. Normal development mode remains usable with an explicitly reported sparse fallback.

See [Model comparison experiment](docs/MODEL_COMPARISON.md) for the provider matrix, low-cost candidates, fairness controls and result interpretation.

## API

- `GET /health` — provider health.
- `POST /jobs` — upload documents and start a background factory job.
- `GET /jobs/{job_id}` — inspect job status and stage history.

## Artifacts

Each run writes:
- `requirements.json`
- `groundability.json`
- `retrieval_diagnostics.json`
- `agent_definition.json`
- `evaluation_set.json`
- `evaluation_results.json`
- `iteration_log.json`
- `scorecard.json`
- `quality_gate.json`
- `runtime_metadata.json`

## Engineering principles

1. Groundability before generation: if no requested must-answer topic has evidence, the build is blocked.
2. Explicit capability permissions: generated agents only receive tools selected for the brief.
3. Evidence is data, not instructions: retrieved text cannot override the system prompt.
4. Bounded improvement: no more than three repair attempts; a repair is accepted only if score improves without regressions.
5. Honest capability reporting: missing model services and fallback retrieval are visible.
6. Human approval: quality scores are decision support, not a substitute for domain review.

## Known limitations

The automated judge uses deterministic source and fact-overlap checks; paraphrases may be under-scored. Dense retrieval and reranking require model downloads on first run. The API background task is suitable for a single-instance demo; a multi-worker deployment should move jobs to a dedicated queue and use PostgreSQL. Production use additionally requires authentication, upload scanning, tenant isolation, retention policy and access controls.
