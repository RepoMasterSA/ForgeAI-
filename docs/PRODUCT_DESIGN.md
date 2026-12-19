# Product design

The requester should not need to understand embeddings, vector databases, rerankers, prompts or agent orchestration.

## Navigation
- Overview
- Build an assistant
- What your assistant knows
- Try your assistant
- Quality report

## Product language
Use "documents", "sources", "topics", "answers", "quality checks" and "review". Keep implementation details in engineering documentation and logs, not in the requester-facing interface.

## Hero experiences
1. **Knowledge coverage map:** topic-by-topic view of what is supported, partly supported or missing.
2. **Evidence-backed chat:** every response can reveal the passages and filenames used.
3. **Quality report:** test pass rate, failures and the changes made to improve the agent.
4. **Unseen brief challenge:** demonstrate the factory on a new request and never-before-seen documents during review.
