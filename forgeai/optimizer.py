from collections import Counter
from .evaluation import evaluate

def optimize(agent, cases, chunks, answer_fn, max_iterations=3):
    history = []
    current = agent.model_copy(deep=True)
    results = evaluate(current, cases, chunks, answer_fn)
    baseline = sum(x.passed for x in results) / max(1, len(results))
    history.append({"iteration":0,"score_before":None,"score_after":round(baseline,4),
                    "change":"Initial candidate","reason":"Baseline measurement",
                    "addressed_failures":[],"accepted":True})
    for iteration in range(1, min(max_iterations,3)+1):
        failures = [x for x in results if not x.passed]
        if not failures: break
        categories = Counter(x.failure_category for x in failures)
        before = sum(x.passed for x in results) / max(1,len(results))
        candidate = current.model_copy(deep=True)
        changes = []
        if categories.get("retrieval_miss",0):
            candidate.retrieval.top_k = min(10, candidate.retrieval.top_k + 2)
            candidate.retrieval.min_relevance = max(0.04, candidate.retrieval.min_relevance * 0.85)
            changes.append("Expanded evidence retrieval and cautiously relaxed the evidence threshold.")
        if categories.get("wrong_refusal",0) or categories.get("prompt_defect",0):
            candidate.system_prompt += "\nWhen relevant evidence is present, answer the supported portion instead of refusing the entire question. When evidence is absent, refuse clearly."
            changes.append("Clarified the answer-versus-refusal boundary.")
        if categories.get("hallucination",0):
            candidate.system_prompt += "\nNever introduce facts, numbers or procedures absent from retrieved evidence."
            changes.append("Strengthened evidence-only response constraint.")
        candidate.version = current.version + 1
        candidate_results = evaluate(candidate, cases, chunks, answer_fn)
        after = sum(x.passed for x in candidate_results) / max(1,len(candidate_results))
        old_passes = {x.case_id for x in results if x.passed}
        new_passes = {x.case_id for x in candidate_results if x.passed}
        regressions = sorted(old_passes - new_passes)
        accepted = after > before and not regressions
        history.append({"iteration":iteration,"score_before":round(before,4),
            "score_after":round(after,4),"change":" ".join(changes) or "No applicable targeted repair",
            "reason":"Failure-directed optimization","addressed_failures":[x.case_id for x in failures],
            "regressions":regressions,"accepted":accepted})
        if accepted:
            current, results = candidate, candidate_results
        else:
            break
    return current, results, history
