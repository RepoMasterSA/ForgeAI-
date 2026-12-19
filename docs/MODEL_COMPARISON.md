# ForgeAI model comparison experiment

## Purpose

Compare candidate language models without changing the saved agent definition, system prompt, source documents, retrieval configuration, evaluation questions or deterministic judge. This isolates the model variable as much as practical.

## Supported providers

- `ollama`: local Ollama chat endpoint.
- `groq`: Groq OpenAI-compatible chat completions endpoint.
- `openai`: OpenAI Responses API.
- `anthropic`: Anthropic Messages API.
- `gemini`: Gemini `generateContent` REST endpoint.
- `openrouter`: OpenRouter OpenAI-compatible chat completions endpoint.

Set `LLM_PROVIDER` and the matching key/model variables in `.env`. For OpenRouter, set `OPENROUTER_API_KEY` and `OPENROUTER_MODEL`. Never commit `.env` or paste API keys into reports.

## Run a model pilot

First run a small, fixed-set comparison against the same existing build:

```powershell
python scripts/compare_models.py --run-dir runs/demo_01_hr --models openrouter:YOUR_CURRENT_MODEL_ID openrouter:YOUR_CANDIDATE_MODEL_ID --limit 12 --max-output-tokens 512
```

Model IDs are passed exactly as listed by OpenRouter. IDs containing a suffix such as `:free` are accepted. You can compare models from different providers in the same command, for example `groq:MODEL_ID openrouter:MODEL_ID`, provided both credentials are configured.

After inspecting the pilot, use `--limit 24` for the complete saved evaluation set. Do not change the prompts, documents or judge between candidates.

## Fairness controls

The runner reuses the saved `agent_definition.json`, `evaluation_set.json`, input documents and retrieval configuration for every model. It does not call the optimizer or regenerate prompts. The same deterministic evaluator scores every model. A stable, category-balanced subset is selected when `--limit` is below the full set.

The experiment controls prompt, evidence, test cases and output-token ceiling, but model-native decoding behavior may differ. It is not a scientific guarantee of identical inference conditions.

## Outputs

`runs/<run>/model_comparison/` contains:

- `comparison_summary.json`: model-level pass rate, latency, token counts and cost notes.
- `case_results.csv`: per-question responses and deterministic judge outcomes.
- One JSON result file per provider/model pair.

The Streamlit Evaluation Center reads the summary and displays the benchmark table when the files exist.

## Cost and interpretation

- `--max-output-tokens` limits each response, not total experiment spend.
- Known model prices are estimated only when a price entry is explicitly configured in the script. OpenRouter pricing may differ by model/provider route; unknown cost is reported as unknown. Check the OpenRouter activity page before larger runs.
- Free model variants may be rate-limited or temporarily unavailable. A model skipped due to provider health is not scored.
- The deterministic judge uses expected-fact overlap, source and refusal checks. It can penalize valid paraphrases and should be paired with human review.
- Compare per-category failures and refusal accuracy, not only overall pass rate. A higher aggregate score does not automatically make a model the best fit.
