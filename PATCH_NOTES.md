# ForgeAI reliability patch

## Changed files
- forgeai/config.py: current Groq model default updated to openai/gpt-oss-120b (an explicit .env value still takes precedence).
- forgeai/factory.py: requirements and compilation share the same configured provider client; removed hard-coded Groq compiler.
- forgeai/pipeline.py: live optimizer re-evaluations are disabled by default to avoid 24 additional model calls per repair iteration. Set OPTIMIZER_PASSES=1..3 to opt in.
- forgeai/llm.py: do not retry HTTP 4xx responses or Groq 429 rate limits.
- forgeai/runtime.py: deterministic routing for clear domain/tool intents; natural-language cheapest-in-stock procurement lookup; verified tool results remain available if the LLM is unavailable; no fabricated bulk discount.
- data/demo_procurement/procurement_brief.txt: correct brief (do not use SYNTHESIS_PROMPT.md as the agent brief).

## Expected procurement test
For 50 units, the supplied sample catalogue's cheapest in-stock item is FLT-110, $48/unit, stock 140, subtotal $2,400. The supplier terms do not specify a bulk discount. Data are synthetic.

## Apply
Copy the included paths over the same paths in the existing project. Keep your own .env untouched. Restart Streamlit after applying.

## API usage
A document build still performs model work for requirements, compilation, eval-case generation and evaluation. Evaluation uses 24 model responses; automatic optimizer re-evaluations are off by default. This reduces quota use but does not guarantee the Groq free-tier daily quota will cover repeated builds.

## Verification
17 unit tests pass in the build environment. A direct procurement runtime check returned FLT-110 and the $2,400 subtotal using verified CSV data even when the fake LLM client returned no response. Live Groq calls could not be tested from this environment.
