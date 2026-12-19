# ForgeAI evaluation fixes

## Changes
- Evaluation now invokes the configured language model for each test case instead of treating retrieved passages as generated answers.
- Multi-document evaluation retrieves at least one relevant passage from each expected source before filling remaining context with globally ranked passages.
- Refusal evaluation checks the structured `ChatResponse.refusal` flag as well as refusal language.
- Evaluation report wording now accurately describes live model generation and the limitations of automated fact-overlap/refusal checks.

## Validation
- Python compilation passed for the changed modules.
- Test suite: 17 passed.

## Runtime note
A document-grounded build now performs live model generation during evaluation. With a local Qwen3 8B model, evaluation may take longer than the previous retrieval-only scorecard. Optimizer repair passes remain controlled by `OPTIMIZER_PASSES` and default to 0, so the baseline evaluation does not repeat all test cases.
