"""Run a fixed ForgeAI evaluation set against multiple LLMs without changing retrieval or prompts."""
import argparse, csv, json, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from forgeai.config import settings
from forgeai.evaluation import evaluate
from forgeai.ingestion import load_documents
from forgeai.llm import LLMClient
from forgeai.runtime import answer_question
from forgeai.schemas import AgentDefinition, EvalCase
from forgeai.retrieval import HybridRetriever

# USD per 1M tokens. Kept explicit; unknown provider prices are reported as unknown.
PRICING = {
    ("openai", "gpt-6-luna"): (0.10, 0.50),
    ("anthropic", "claude-haiku-5-5"): (0.10, 0.50),
}

def select_cases(cases, limit):
    if limit >= len(cases):
        return cases
    groups = {k: [c for c in cases if c.category == k] for k in
              ("answerable", "multi_document", "ambiguous", "out_of_scope")}
    # Balanced sample with stable source order; answerable cases receive the largest share.
    quotas = {"answerable": max(1, limit // 2), "multi_document": max(1, limit // 6),
              "ambiguous": max(1, limit // 6), "out_of_scope": max(1, limit // 6)}
    chosen, seen = [], set()
    for category, quota in quotas.items():
        for case in groups[category][:quota]:
            chosen.append(case); seen.add(case.id)
    for case in cases:
        if len(chosen) >= limit: break
        if case.id not in seen:
            chosen.append(case); seen.add(case.id)
    return chosen[:limit]

def resolve_paths(manifest):
    paths = []
    for raw in manifest.get("paths", []):
        p = Path(raw)
        if not p.exists():
            try:
                p = ROOT / p.relative_to(Path("/mnt/data/ForgeAI_Final"))
            except Exception:
                p = ROOT / "data" / p.name
        if p.exists(): paths.append(p)
    if not paths:
        raise FileNotFoundError("Could not resolve the document paths in input_manifest.json")
    return paths

def parse_model(value):
    provider, sep, model = value.partition(":")
    if not sep or provider not in {"groq", "openai", "anthropic", "gemini", "ollama", "openrouter"} or not model:
        raise argparse.ArgumentTypeError("Use provider:model, e.g. anthropic:claude-haiku-5-5")
    return provider, model

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", default="runs/demo_01_hr", help="Existing ForgeAI run directory")
    parser.add_argument("--models", nargs="+", type=parse_model, default=[
        (settings.llm_provider, (settings.openrouter_model if settings.llm_provider == "openrouter" else
          settings.groq_model if settings.llm_provider == "groq" else
          settings.openai_model if settings.llm_provider == "openai" else
          settings.anthropic_model if settings.llm_provider == "anthropic" else
          settings.gemini_model if settings.llm_provider == "gemini" else settings.ollama_model))])
    parser.add_argument("--limit", type=int, default=12, help="Cases per model (12 is a low-cost smoke benchmark; use 24 for full set)")
    parser.add_argument("--max-output-tokens", type=int, default=512)
    parser.add_argument("--max-cost-usd", type=float, default=0.25, help="Stop a model run after its estimated cost exceeds this amount; 0 disables")
    parser.add_argument("--output", default=None)
    args = parser.parse_args()

    run_dir = Path(args.run_dir)
    if not run_dir.is_absolute(): run_dir = ROOT / run_dir
    agent = AgentDefinition.model_validate(json.loads((run_dir / "agent_definition.json").read_text()))
    cases = [EvalCase.model_validate(x) for x in json.loads((run_dir / "evaluation_set.json").read_text())]
    cases = select_cases(cases, args.limit)
    paths = resolve_paths(json.loads((run_dir / "input_manifest.json").read_text()))
    chunks = load_documents(paths)
    output = Path(args.output) if args.output else run_dir / "model_comparison"
    output.mkdir(parents=True, exist_ok=True)
    summary, rows = [], []

    for provider, model in args.models:
        client = LLMClient(provider=provider, model=model, max_output_tokens=args.max_output_tokens)
        health = client.health(refresh=True)
        if not health["available"]:
            summary.append({"provider":provider,"model":model,"status":"skipped","reason":health.get("reason")})
            print(f"{provider}:{model}  SKIPPED  {health.get('reason')}")
            continue
        start = time.perf_counter()
        calls = {"count": 0, "input_tokens": 0, "output_tokens": 0, "known_usage_calls": 0}
        cost = 0.0
        budget_stopped = False

        def answer_fn(a, q, hits):
            nonlocal cost, budget_stopped
            if args.max_cost_usd > 0 and cost >= args.max_cost_usd:
                budget_stopped = True
                return "I cannot answer because the model comparison reached its configured cost limit."
            response = answer_question(a, q, hits, paths, llm_client=client)
            calls["count"] += 1
            usage = client.last_usage or {}
            inp, out = usage.get("input_tokens"), usage.get("output_tokens")
            if inp is not None and out is not None:
                calls["known_usage_calls"] += 1
                calls["input_tokens"] += int(inp); calls["output_tokens"] += int(out)
                rates = PRICING.get((provider, model))
                if rates:
                    cost += (int(inp)*rates[0] + int(out)*rates[1]) / 1_000_000
            return response

        results = evaluate(agent, cases, chunks, answer_fn)
        elapsed = round(time.perf_counter() - start, 2)
        passed = sum(x.passed for x in results)
        summary_item = {"provider":provider,"model":model,"status":"completed",
            "cases":len(results),"passed":passed,"pass_rate":round(passed/max(1,len(results)),4),
            "latency_seconds":elapsed,"avg_seconds_per_case":round(elapsed/max(1,len(results)),2),
            "calls":calls["count"],"input_tokens":calls["input_tokens"],
            "output_tokens":calls["output_tokens"],"known_usage_calls":calls["known_usage_calls"],
            "estimated_cost_usd":round(cost,6) if (provider,model) in PRICING else None,
            "cost_limit_enforced":(provider,model) in PRICING and args.max_cost_usd > 0,
            "cost_estimate_note": "Official list-price estimate for configured model" if (provider,model) in PRICING else "Not estimated: pricing not embedded; check provider billing dashboard",
            "budget_stopped":budget_stopped,"health":health}
        summary.append(summary_item)
        for result in results:
            rows.append({"provider":provider,"model":model,**result.model_dump()})
        (output / f"{provider}_{model.replace('/','_')}.json").write_text(
            json.dumps({"summary":summary_item,"results":[x.model_dump() for x in results]},indent=2),encoding="utf-8")
        print(f"{provider}:{model}  {passed}/{len(results)}  {summary_item['pass_rate']:.1%}  {elapsed}s  cost={summary_item['estimated_cost_usd']}")

    report = {"benchmark":"ForgeAI fixed-set model comparison","run_dir":str(run_dir),
        "case_ids":[c.id for c in cases],"fairness_controls":[
        "Same agent definition and system prompt for every model", "Same documents and retrieved evidence",
        "Same fixed evaluation cases and deterministic judge", "No optimizer or prompt changes between models",
        "Same output-token ceiling"],"results":summary}
    (output/"comparison_summary.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    if rows:
        with (output/"case_results.csv").open("w",newline="",encoding="utf-8") as f:
            writer=csv.DictWriter(f,fieldnames=list(rows[0].keys())); writer.writeheader(); writer.writerows(rows)
    print(f"\nSaved comparison artifacts to: {output}")

if __name__ == "__main__": main()
