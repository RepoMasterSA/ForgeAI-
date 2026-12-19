
# ForgeAI 2.0 architecture

## Runtime shape
ForgeAI is a modular monolith. Streamlit is the requester-facing workspace; FastAPI exposes job and health endpoints; a SQLite store records job status and stage events; each build writes immutable JSON artifacts to its run directory.

## Factory stages
1. **Document review:** parse supported files, split by paragraph/sentence boundaries, retain source/page/section metadata and content hashes.
2. **Requirements:** inspect the brief and excerpts; ask up to five clarifying questions through the CLI intake; validate a structured requirements contract.
3. **Evidence gate:** retrieve evidence for each requested topic. If none of the must-answer topics is supported, stop rather than create an unsafe agent.
4. **Agent compilation:** generate a declarative definition with system instructions, retrieval settings, tool allow-list, output contract and refusal boundaries.
5. **Evaluation design:** ask the configured model to generate cases when available; validate minimum count, category coverage and evidence metadata. Otherwise derive distinct questions from source sentences and record the execution mode.
6. **Quality evaluation:** evaluate grounding, expected facts, citations and refusal behavior. The deterministic judge is deliberately conservative and can under-score paraphrases.
7. **Targeted repair:** classify failures, adjust only the relevant prompt/retrieval settings, run regression checks and accept only score improvements without regressions. At most three repair attempts.
8. **Release report:** save scorecards, remaining failures, retrieval metrics, diagnostics and runtime metadata.

## Retrieval
Dense retrieval uses Sentence Transformers embeddings persisted in ChromaDB. Sparse retrieval uses a local BM25 implementation. Reciprocal-rank fusion combines candidates; an optional Sentence Transformers Cross-Encoder reranks them. The confidence score is not the rank-normalized best score: it combines evidence overlap with dense similarity, so weak one-token matches do not automatically become high-confidence evidence.

Model objects are cached in-process to avoid repeatedly loading large weights. If dense dependencies or model weights are unavailable, the system reports BM25 fallback explicitly. Strict mode blocks release unless dense embeddings and the configured LLM are available.

## Trust boundaries
- Retrieved documents are untrusted reference data, never instructions.
- Tools are explicitly allow-listed in the generated definition.
- Calculator uses a restricted AST evaluator, not `eval`.
- CSV lookup only reads uploaded files.
- Weather uses a keyless public forecast endpoint and requires coordinates.
- File uploads are restricted by extension and size in the API.
- The automated report always marks human review as required.

## Scale path
For a single-machine demo, SQLite and local ChromaDB are simple and persistent. A larger deployment can replace the job store with PostgreSQL and move background execution to a queue without changing the factory stage contracts. Authentication, tenant isolation, malware scanning, quotas and retention controls are required before multi-tenant production use.
