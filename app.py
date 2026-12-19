from pathlib import Path
import json
import uuid

import pandas as pd
import streamlit as st

from forgeai.pipeline import run_factory
from forgeai.config import settings
from forgeai.llm import LLMClient
from forgeai.loader import load_agent, ask
from forgeai.ingestion import load_documents

st.set_page_config(
    page_title="ForgeAI | Agent Studio",
    page_icon="✦",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Product styling: restrained palette, clear hierarchy, compact workspace.
st.markdown("""
<style>
:root { --forge-ink:#17243a; --forge-muted:#68778d; --forge-line:#e5eaf1; --forge-blue:#3157a6; }
.block-container {max-width: 1420px; padding-top: 1.55rem; padding-bottom: 3rem;}
[data-testid="stSidebar"] {border-right:1px solid var(--forge-line);}
[data-testid="stSidebar"] > div:first-child {padding-top:1.2rem;}
.brand {font-size:1.28rem;font-weight:800;letter-spacing:-.04em;color:#17243a;margin-bottom:.1rem;}
.brand-mark {display:inline-flex;align-items:center;justify-content:center;width:31px;height:31px;border-radius:10px;background:#eaf0ff;color:#3157a6;margin-right:9px;font-weight:900;}
.eyebrow {text-transform:uppercase;letter-spacing:.12em;font-size:.70rem;font-weight:750;color:#58709a;margin-bottom:.45rem;}
.hero {padding:2rem 2.15rem;border:1px solid #dce5f5;border-radius:20px;background:linear-gradient(115deg,#f7f9ff 0%,#edf3ff 58%,#f8faff 100%);margin:.3rem 0 1.5rem;}
.hero h1 {font-size:2.25rem;line-height:1.12;letter-spacing:-.045em;color:#14223a;margin:.1rem 0 .65rem;}
.hero p {font-size:1rem;color:#52647e;max-width:780px;margin:0;}
.section-note {color:#68778d;font-size:.91rem;margin-top:-.35rem;margin-bottom:1rem;}
div[data-testid="stMetric"] {background:#fff;border:1px solid #e5eaf1;padding:15px 17px;border-radius:14px;}
div[data-testid="stMetricLabel"] {color:#66758b;font-weight:600;}
div[data-testid="stMetricValue"] {color:#17243a;}
.stButton>button, .stDownloadButton>button, [data-testid="stFormSubmitButton"] button {border-radius:10px;min-height:2.55rem;font-weight:650;}
.stTextArea textarea, .stTextInput input {border-radius:10px;}
div[data-testid="stExpander"] {border:1px solid #e5eaf1;border-radius:12px;}
.status-pill {display:inline-block;border:1px solid #dce5f5;background:#f4f7ff;color:#3157a6;padding:4px 9px;border-radius:999px;font-size:.75rem;font-weight:700;}
hr {border-color:#e8edf4;}
footer {visibility:hidden;}
</style>
""", unsafe_allow_html=True)


def read_json(path, default=None):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, TypeError):
        return default


def pct(value):
    return f"{value * 100:.1f}%" if isinstance(value, (int, float)) else "—"


def current_run():
    raw = st.session_state.get("run_dir")
    return Path(raw) if raw else None


def render_sidebar():
    with st.sidebar:
        st.markdown('<div class="brand"><span class="brand-mark">✦</span>ForgeAI</div>', unsafe_allow_html=True)
        st.caption("AGENT STUDIO  ·  KNOWLEDGE TO AGENTS")
        st.divider()
        pages = [
            ("Overview", "home", "⌂"),
            ("Create assistant", "build", "＋"),
            ("Knowledge coverage", "knowledge", "◫"),
            ("Test assistant", "playground", "◇"),
            ("Evaluation center", "report", "▥"),
        ]
        for label, key, icon in pages:
            active = st.session_state.page == key
            if st.button(f"{icon}   {label}", key=f"nav_{key}", use_container_width=True,
                         type="primary" if active else "secondary"):
                st.session_state.page = key
                st.rerun()
        st.divider()
        run = current_run()
        if run:
            st.caption("CURRENT WORKSPACE")
            st.markdown(f"**{run.name}**")
            st.caption("Latest assistant build")
        else:
            st.caption("No active assistant build")
        health = LLMClient().health(refresh=True)
        st.divider()
        st.caption("MODEL CONNECTION")
        if health.get("available"):
            st.success(
                f"{health.get('provider', '').upper()} · Configured",
                icon=":material/check_circle:"
            )
            st.caption(health.get("model") or "Model not specified")
        else:
            st.warning(health.get("reason", "Model not configured"), icon="⚠")
        st.caption("Credentials are read from your local environment.")


if "page" not in st.session_state:
    st.session_state.page = "home"
if "run_dir" not in st.session_state:
    st.session_state.run_dir = None
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "agent_docs" not in st.session_state:
    st.session_state.agent_docs = []

render_sidebar()

# -----------------------------------------------------------------------------
# Overview
# -----------------------------------------------------------------------------
if st.session_state.page == "home":
    st.markdown("""
    <div class="hero">
      <div class="eyebrow">THE AGENT FACTORY</div>
      <h1>Build assistants your team can trust.</h1>
      <p>Turn business documents into focused AI assistants. Validate what they know, test how they respond, and inspect measurable quality before sharing.</p>
    </div>
    """, unsafe_allow_html=True)
    run = current_run()
    if run and (run / "scorecard.json").exists():
        score = read_json(run / "scorecard.json", {})
        gate = read_json(run / "quality_gate.json", {})
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Evaluation pass rate", pct(score.get("overall_pass_rate")),
                  f"{score.get('passed_cases', 0)} of {score.get('total_cases', 0)} tests")
        m2.metric("Remaining failures", len(score.get("remaining_failures", [])))
        retrieval = score.get("retrieval_metrics", {})
        m3.metric("Retrieval hit rate @5", pct(retrieval.get("hit_rate_at_5")))
        m4.metric("Release readiness", "Ready" if gate.get("release_ready") else "Review")
        st.markdown("### Continue your work")
        a, b, c = st.columns(3)
        with a:
            if st.button("Review evaluation results", type="primary", use_container_width=True):
                st.session_state.page = "report"; st.rerun()
        with b:
            if st.button("Ask the assistant", use_container_width=True):
                st.session_state.page = "playground"; st.rerun()
        with c:
            if st.button("Inspect knowledge coverage", use_container_width=True):
                st.session_state.page = "knowledge"; st.rerun()
    else:
        st.markdown("### Your workflow")
        st.markdown("<p class='section-note'>A controlled workflow from source material to a tested assistant.</p>", unsafe_allow_html=True)
        cols = st.columns(4)
        steps = [
            ("01", "Define the task", "Describe the assistant's purpose, audience and boundaries."),
            ("02", "Ground it in sources", "Upload policies, guides, spreadsheets or reference files."),
            ("03", "Generate and evaluate", "Create the agent and run answerability, refusal and evidence checks."),
            ("04", "Review and deploy", "Inspect failures, test questions and download the agent definition."),
        ]
        for col, (num, title, desc) in zip(cols, steps):
            with col:
                with st.container(border=True):
                    st.caption(num)
                    st.markdown(f"**{title}**")
                    st.caption(desc)
        st.markdown("### Start a workspace")
        st.write("Create an assistant from your own documents or inspect the included sample projects.")
        left, right = st.columns([1, 1])
        with left:
            if st.button("＋  Create an assistant", type="primary", use_container_width=True):
                st.session_state.page = "build"; st.rerun()
        with right:
            if st.button("View sample evaluation", use_container_width=True):
                st.session_state.page = "report"; st.rerun()

# -----------------------------------------------------------------------------
# Build
# -----------------------------------------------------------------------------
elif st.session_state.page == "build":
    st.markdown('<div class="eyebrow">WORKSPACE SETUP</div>', unsafe_allow_html=True)
    st.title("Create an assistant")
    st.markdown('<p class="section-note">Define the job, add the knowledge, and let ForgeAI build and test the first version.</p>', unsafe_allow_html=True)
    with st.form("build_form", clear_on_submit=False):
        brief = st.text_area("What should the assistant help people do?", height=145,
            placeholder="Example: Help employees understand leave, attendance and shift-reporting policies. Answer only from the uploaded policy documents and cite the source.")
        uploads = st.file_uploader("Knowledge sources", type=["pdf", "docx", "txt", "md", "csv"], accept_multiple_files=True,
                                   help="Add the documents the assistant is allowed to use.")
        c1, c2 = st.columns(2)
        with c1:
            audience = st.text_input("Intended audience", placeholder="e.g. Employees, procurement team")
        with c2:
            tone = st.selectbox("Response style", ["Professional and clear", "Friendly and clear", "Concise", "Detailed and supportive"])
        submitted = st.form_submit_button("Build and evaluate assistant", type="primary", use_container_width=True)
    if submitted:
        if not brief.strip():
            st.error("Add a short description of the assistant's task first.")
        else:
            run_id = str(uuid.uuid4())[:8]
            inbox = Path("storage/uploads") / run_id
            inbox.mkdir(parents=True, exist_ok=True)
            paths = []
            for file in (uploads or []):
                dest = inbox / Path(file.name).name
                dest.write_bytes(file.getbuffer())
                paths.append(dest)
            enriched = brief + (f" Audience: {audience}." if audience else "") + f" Tone: {tone}."
            output = settings.artifacts_dir / run_id
            try:
                with st.status("Building and evaluating your assistant…", expanded=True) as status:
                    st.write("Reading documents and identifying supported topics.")
                    payload, chunks = run_factory(enriched, paths, output)
                    st.write("Generating the assistant and evaluation cases.")
                    st.write("Running quality checks and recording failures.")
                    status.update(label="Build completed", state="complete", expanded=False)
                st.session_state.run_dir = str(output)
                st.session_state.agent_docs = [str(x) for x in paths]
                st.session_state.chat_history = []
                st.success("Assistant generated. Review the evaluation before using it.")
                st.session_state.page = "report"
                st.rerun()
            except Exception as exc:
                st.error(f"Build failed: {exc}")
                failure = read_json(output / "failure.json", {})
                if failure:
                    st.caption(f"Stage: {failure.get('stage', 'unknown')}")

# -----------------------------------------------------------------------------
# Knowledge coverage
# -----------------------------------------------------------------------------
elif st.session_state.page == "knowledge":
    st.markdown('<div class="eyebrow">SOURCE INSPECTION</div>', unsafe_allow_html=True)
    st.title("Knowledge coverage")
    run = current_run()
    if not run:
        st.info("Create an assistant first to inspect its document coverage.")
    else:
        metadata = read_json(run / "runtime_metadata.json", {})
        if metadata.get("knowledge_mode") == "general_knowledge":
            st.warning("This assistant was created without uploaded documents. Document-grounded coverage is not available.")
        else:
            data = read_json(run / "groundability.json", {})
            supported = data.get("supported", [])
            partial = data.get("partial", [])
            unsupported = data.get("unsupported", [])
            total = max(1, len(supported) + len(partial) + len(unsupported))
            c1, c2, c3 = st.columns(3)
            c1.metric("Supported topics", len(supported))
            c2.metric("Partially supported", len(partial))
            c3.metric("Not supported", len(unsupported))
            st.progress((len(supported) + .5 * len(partial)) / total,
                        text="Evidence coverage across requested topics")
            left, right = st.columns(2)
            with left:
                st.markdown("#### Coverage by topic")
                for topic in supported: st.success(topic)
                for topic in partial: st.warning(topic)
                for topic in unsupported: st.error(topic)
            with right:
                st.markdown("#### Source evidence")
                for item in data.get("evidence", []):
                    with st.expander(f"{item.get('topic','Topic')} · {item.get('source','Source')}"):
                        st.caption(f"Evidence status: {item.get('support','unknown')}")
                        st.write(item.get("excerpt", ""))
            diagnostics = read_json(run / "retrieval_diagnostics.json", {})
            with st.expander("Technical retrieval diagnostics"):
                st.json(diagnostics)

# -----------------------------------------------------------------------------
# Playground
# -----------------------------------------------------------------------------
elif st.session_state.page == "playground":
    st.markdown('<div class="eyebrow">LIVE TESTING</div>', unsafe_allow_html=True)
    st.title("Test your assistant")
    st.markdown('<p class="section-note">Ask real questions and inspect the evidence used to produce each answer.</p>', unsafe_allow_html=True)
    run = current_run()
    if not run:
        st.info("Create an assistant before opening the test workspace.")
    else:
        agent_data = read_json(run / "agent_definition.json", {})
        from forgeai.schemas import AgentDefinition
        agent = AgentDefinition.model_validate(agent_data)
        docs = st.session_state.get("agent_docs", [])
        manifest = read_json(run / "input_manifest.json", {})
        if not docs:
            docs = manifest.get("paths", [])
        metadata = read_json(run / "runtime_metadata.json", {})
        general_mode = metadata.get("knowledge_mode") == "general_knowledge"
        if not docs and not general_mode:
            st.warning("The source documents for this run are not available in this workspace. Re-upload them to continue testing.")
        else:
            if general_mode:
                st.info("General-knowledge mode: responses are not grounded in uploaded company documents.")
            chunks = load_documents(docs, agent.retrieval.chunk_size, agent.retrieval.chunk_overlap) if docs else []
            for item in st.session_state.chat_history:
                with st.chat_message(item["role"]):
                    st.markdown(item["content"])
            question = st.chat_input("Ask a question about your knowledge sources…" if not general_mode else "Ask your assistant a question…")
            if question:
                st.session_state.chat_history.append({"role": "user", "content": question})
                with st.chat_message("user"):
                    st.markdown(question)
                with st.chat_message("assistant"):
                    with st.spinner("Retrieving evidence and generating an answer…"):
                        response, hits = ask(agent, chunks, question, docs)
                    st.markdown(response.answer)
                    if response.citations:
                        st.caption("Sources: " + ", ".join(response.citations))
                    if response.tool_activity:
                        with st.expander("Tool activity"):
                            for activity in response.tool_activity: st.write("• " + activity)
                    if response.evidence:
                        with st.expander("Inspect retrieved evidence"):
                            for evidence in response.evidence:
                                st.markdown(f"**{evidence['source']}** · relevance {evidence.get('score', 0):.3f}")
                                st.write(evidence["excerpt"])
                    if hits:
                        with st.expander("Retrieval diagnostics"):
                            st.dataframe(pd.DataFrame([{
                                "Source": hit["chunk"].source,
                                "Score": round(hit["score"], 4),
                                "Excerpt": hit["chunk"].text[:220],
                            } for hit in hits]), use_container_width=True, hide_index=True)
                st.session_state.chat_history.append({"role": "assistant", "content": response.answer})
            if st.session_state.chat_history and st.button("Clear conversation"):
                st.session_state.chat_history = []
                st.rerun()

# -----------------------------------------------------------------------------
# Evaluation center
# -----------------------------------------------------------------------------
elif st.session_state.page == "report":
    st.markdown('<div class="eyebrow">QUALITY ASSURANCE</div>', unsafe_allow_html=True)
    st.title("Evaluation center")
    st.markdown('<p class="section-note">Transparent test results for answer quality, evidence use, refusals and optimization.</p>', unsafe_allow_html=True)
    run = current_run()
    if not run:
        st.info("No active run selected. Showing archived demonstration runs where available.")
        examples = [Path("runs/demo_01_hr"), Path("runs/demo_02_procurement")]
        available = [p for p in examples if (p / "scorecard.json").exists()]
        if not available:
            st.warning("No archived scorecards were found in the current project.")
        for folder in available:
            score = read_json(folder / "scorecard.json", {})
            with st.expander(folder.name.replace("_", " ").title(), expanded=True):
                a, b, c = st.columns(3)
                a.metric("Pass rate", pct(score.get("overall_pass_rate")))
                b.metric("Passed", f"{score.get('passed_cases', 0)} / {score.get('total_cases', 0)}")
                c.metric("Failures", len(score.get("remaining_failures", [])))
    else:
        score = read_json(run / "scorecard.json", {})
        gate = read_json(run / "quality_gate.json", {})
        results = read_json(run / "evaluation_results.json", []) or []
        cases = read_json(run / "evaluation_set.json", []) or []
        iterations = score.get("optimization_iterations", read_json(run / "iteration_log.json", [])) or []
        metadata = read_json(run / "runtime_metadata.json", {})
        retrieval = score.get("retrieval_metrics", {}) or {}

        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Overall pass rate", pct(score.get("overall_pass_rate")),
                  f"{score.get('passed_cases', 0)} / {score.get('total_cases', 0)} passed")
        k2.metric("Grounded answers", f"{sum(bool(x.get('grounded')) for x in results)} / {len(results)}")
        k3.metric("Correct refusals", f"{sum(bool(x.get('refusal_correct')) for x in results)} / {len(results)}")
        k4.metric("Unresolved failures", len([x for x in results if not x.get("passed")]))

        status = "Release checks passed" if gate.get("release_ready") else "Human review required"
        if gate.get("release_ready"):
            st.success(status)
        else:
            st.warning(status)
        st.caption(score.get("score_interpretation", "Scores represent this evaluation set only."))
        if gate.get("warnings"):
            for warning in gate["warnings"]: st.warning(warning)

        tab_overview, tab_cases, tab_retrieval, tab_iterations, tab_model_comparison, tab_artifacts = st.tabs([
            "Overview", "Test cases", "Retrieval", "Optimization", "Model comparison", "Artifacts"
        ])
        with tab_overview:
            left, right = st.columns([1.15, 1])
            with left:
                st.markdown("#### Evaluation outcome")
                passed = sum(bool(x.get("passed")) for x in results)
                failed = len(results) - passed
                if results:
                    st.bar_chart(pd.DataFrame({"Cases": [passed, failed]}, index=["Passed", "Failed"]))
                else:
                    st.info("No automated document-grounded results were recorded for this run.")
            with right:
                st.markdown("#### Failure categories")
                failures = [x for x in results if not x.get("passed")]
                if failures:
                    counts = pd.Series([x.get("failure_category") or "Unclassified" for x in failures]).value_counts()
                    st.bar_chart(counts)
                else:
                    st.success("No failed cases in this run.")
            if results:
                by_category = {}
                case_lookup = {x.get("id"): x for x in cases}
                for result in results:
                    category = case_lookup.get(result.get("case_id"), {}).get("category", "unknown")
                    by_category.setdefault(category, []).append(bool(result.get("passed")))
                st.markdown("#### Pass rate by test category")
                category_rows = [{"Category": key.replace("_", " ").title(),
                                  "Passed": sum(values), "Total": len(values),
                                  "Pass rate": pct(sum(values) / len(values))}
                                 for key, values in by_category.items()]
                st.dataframe(pd.DataFrame(category_rows), use_container_width=True, hide_index=True)
            st.markdown("#### Evaluation method and limitations")
            st.caption(score.get("evaluation_method", "Not recorded"))
            for limitation in score.get("limitations", []): st.caption("• " + limitation)
            st.caption("Model: " + str(metadata.get("llm_provider", settings.llm_provider)) + " / " + str(metadata.get("llm_health", {}).get("model", settings.openrouter_model or "configured model")))

        with tab_cases:
            st.markdown("#### Individual test outcomes")
            if results:
                case_lookup = {x.get("id"): x for x in cases}
                rows = []
                for item in results:
                    case = case_lookup.get(item.get("case_id"), {})
                    rows.append({
                        "ID": item.get("case_id"),
                        "Category": case.get("category", "—"),
                        "Status": "PASS" if item.get("passed") else "FAIL",
                        "Grounded": bool(item.get("grounded")),
                        "Correct": bool(item.get("correct")),
                        "Refusal check": bool(item.get("refusal_correct")),
                        "Failure type": item.get("failure_category") or "—",
                        "Question": item.get("question", ""),
                    })
                frame = pd.DataFrame(rows)
                st.dataframe(frame, use_container_width=True, hide_index=True,
                             column_config={"Question": st.column_config.TextColumn(width="large")})
                for item in results:
                    case = case_lookup.get(item.get("case_id"), {})
                    label = f"{'✓' if item.get('passed') else '✕'} {item.get('case_id')} · {item.get('question','')[:100]}"
                    with st.expander(label):
                        st.markdown(f"**Category:** {case.get('category', 'unknown')}  ·  **Expected refusal:** {case.get('should_refuse', False)}")
                        if case.get("expected_sources"):
                            st.caption("Expected sources: " + ", ".join(case["expected_sources"]))
                        if case.get("expected_facts"):
                            st.caption("Expected facts: " + ", ".join(case["expected_facts"]))
                        st.markdown("**Model response**")
                        st.write(item.get("response", ""))
                        st.caption(item.get("explanation", ""))
                        if item.get("failure_category"):
                            st.error("Failure classification: " + item["failure_category"])
            else:
                st.info("No per-question evaluation results are available.")

        with tab_retrieval:
            st.markdown("#### Evidence retrieval performance")
            r1, r2, r3, r4 = st.columns(4)
            r1.metric("MRR", pct(retrieval.get("mrr")))
            r2.metric("Hit rate @1", pct(retrieval.get("hit_rate_at_1")))
            r3.metric("Hit rate @3", pct(retrieval.get("hit_rate_at_3")))
            r4.metric("Hit rate @5", pct(retrieval.get("hit_rate_at_5")))
            st.caption(f"Retrieval test cases: {retrieval.get('evaluated_cases', 0)}")
            diagnostics = retrieval.get("retrieval_backend", read_json(run / "retrieval_diagnostics.json", {}))
            st.json(diagnostics)
            st.info("Retrieval hit rate measures whether expected source documents appeared in the retrieved results. It does not prove that the final answer was correct.")

        with tab_iterations:
            st.markdown("#### Critic–optimizer history")
            if iterations:
                iteration_rows = [{
                    "Iteration": item.get("iteration"),
                    "Score before": pct(item.get("score_before")),
                    "Score after": pct(item.get("score_after")),
                    "Accepted": bool(item.get("accepted")),
                    "Change": item.get("change", ""),
                    "Reason": item.get("reason", ""),
                } for item in iterations]
                st.dataframe(pd.DataFrame(iteration_rows), use_container_width=True, hide_index=True)
                for item in iterations:
                    with st.expander(f"Iteration {item.get('iteration')} · {'Accepted' if item.get('accepted') else 'Rejected'}"):
                        st.write(item.get("change", "No change description recorded."))
                        st.caption(item.get("reason", ""))
                        if item.get("addressed_failures"):
                            st.write("Addressed: " + ", ".join(item["addressed_failures"]))
                        if item.get("regressions"):
                            st.warning("Regressions: " + ", ".join(item["regressions"]))
            else:
                st.info("No optimization iterations were recorded.")

        with tab_model_comparison:
            st.markdown("#### Compare language models on the same evaluation set")
            comparison = read_json(run / "model_comparison" / "comparison_summary.json", {})
            model_rows = comparison.get("results", []) if isinstance(comparison, dict) else []
            if model_rows:
                visible = [{
                    "Provider": item.get("provider"),
                    "Model": item.get("model"),
                    "Status": item.get("status"),
                    "Pass rate": pct(item.get("pass_rate")),
                    "Passed": f"{item.get('passed', 0)} / {item.get('cases', 0)}",
                    "Avg seconds / case": item.get("avg_seconds_per_case"),
                    "Estimated cost (USD)": item.get("estimated_cost_usd") if item.get("estimated_cost_usd") is not None else "Unknown",
                } for item in model_rows]
                st.dataframe(pd.DataFrame(visible), use_container_width=True, hide_index=True)
                st.caption("All candidates use the same saved agent definition, documents, retrieved evidence settings and evaluation cases. Compare failure categories as well as pass rate.")
                csv_path = run / "model_comparison" / "case_results.csv"
                if csv_path.exists():
                    st.download_button("Download per-case model comparison", csv_path.read_bytes(),
                                       file_name="model_comparison_cases.csv", mime="text/csv")
            else:
                st.info("No model benchmark has been run for this workspace yet.")
                st.code(
                    "python scripts/compare_models.py --run-dir " + str(run) +
                    " --models openrouter:YOUR_MODEL_ID openrouter:ANOTHER_MODEL_ID --limit 12",
                    language="powershell"
                )
                st.caption("Replace the model IDs with exact OpenRouter model slugs. Start with 12 cases per model; run the full evaluation only after reviewing the pilot.")

        with tab_artifacts:
            st.markdown("#### Download evaluation artifacts")
            files = [
                ("Assistant definition", "agent_definition.json", "assistant_definition.json"),
                ("Evaluation cases", "evaluation_set.json", "evaluation_cases.json"),
                ("Per-case results", "evaluation_results.json", "evaluation_results.json"),
                ("Scorecard", "scorecard.json", "scorecard.json"),
                ("Quality gate", "quality_gate.json", "quality_gate.json"),
                ("Optimization log", "iteration_log.json", "optimization_log.json"),
            ]
            cols = st.columns(2)
            for index, (label, source, download_name) in enumerate(files):
                path = run / source
                with cols[index % 2]:
                    if path.exists():
                        st.download_button(f"Download {label}", path.read_bytes(), file_name=download_name,
                                           mime="application/json", use_container_width=True, key=f"download_{source}")
                    else:
                        st.caption(f"{label}: unavailable for this run")
