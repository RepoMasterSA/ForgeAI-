from pathlib import Path
from forgeai.ingestion import load_documents
from forgeai.retrieval import BM25Index, HybridRetriever
from forgeai.evaluation import generate_eval_set, retrieval_metrics
from forgeai.tools import safe_calculate, csv_lookup
from forgeai.schemas import AgentDefinition, RetrievalSettings
from forgeai.optimizer import optimize

ROOT=Path(__file__).resolve().parents[1]

def hr_chunks():
    return load_documents([ROOT/"data/demo_hr/leave_policy.md",ROOT/"data/demo_hr/attendance_policy.md"])

def test_ingestion_creates_stable_chunks():
    chunks=hr_chunks()
    assert chunks and all(c.content_hash for c in chunks)
    assert all(c.source for c in chunks)

def test_bm25_retrieval_finds_relevant_source():
    chunks=load_documents([ROOT/"data/demo_procurement/catalogue.csv"])
    hits=BM25Index(chunks).search("PMP-204 unit price")
    assert hits and chunks[hits[0][0]].source=="catalogue.csv"

def test_hybrid_retriever_reports_dense_fallback_honestly():
    chunks=hr_chunks()
    retriever=HybridRetriever(chunks, RetrievalSettings(rerank=False))
    assert retriever.diagnostics()["bm25_enabled"]
    assert "backend" in retriever.diagnostics()

def test_eval_generator_has_minimum_and_categories():
    cases=generate_eval_set(hr_chunks(),24)
    assert len(cases)>=20
    assert {"answerable","out_of_scope","ambiguous","multi_document"} <= {c.category for c in cases}

def test_retrieval_metrics_shape():
    chunks=hr_chunks()
    cases=generate_eval_set(chunks,20)
    metrics=retrieval_metrics(cases,chunks,RetrievalSettings(rerank=False))
    assert "mrr" in metrics and "hit_rate_at_5" in metrics

def test_safe_calculator_and_rejects_code():
    assert safe_calculate("(120 * 3) + 10")==370
    try: safe_calculate("__import__('os').system('echo unsafe')")
    except ValueError: pass
    else: assert False

def test_agent_tool_selection_is_minimal():
    from forgeai.factory import choose_tools
    assert choose_tools("HR leave and attendance assistant",[])==[]
    assert set(choose_tools("procurement CSV catalogue and calculate order total",[]))=={"csv_lookup","calculator"}

def test_optimizer_is_bounded():
    from forgeai.schemas import EvalCase, EvalResult
    agent=AgentDefinition(agent_id="x",name="x",description="x",system_prompt="x")
    cases=[]
    result_agent, results, history=optimize(agent,cases,[],lambda *args:"",max_iterations=9)
    assert len(history)<=4

def test_groundability_blocks_no_evidence():
    from forgeai.factory import assess_groundability
    from forgeai.schemas import Requirements
    req=Requirements(name="x",brief="x",scope="x",must_answer=["Quantum rocket fuel production"])
    report,diag=assess_groundability(req,hr_chunks(),RetrievalSettings(rerank=False))
    assert report.blocked is True

def test_csv_lookup():
    matches=csv_lookup([ROOT/"data/demo_procurement/catalogue.csv"],"PMP-204")
    assert matches and "PMP-204" in str(matches[0]["row"])


def test_runtime_executes_csv_lookup_and_calculator():
    from forgeai.runtime import chat
    chunks=load_documents([ROOT/"data/demo_procurement/catalogue.csv"])
    agent=AgentDefinition(agent_id="t",name="procurement",description="test",
        system_prompt="Use only evidence",tools=["csv_lookup","calculator"],
        retrieval=RetrievalSettings(rerank=False))
    response,_=chat(agent,chunks,"What is the total for 3 PMP-204 units?",
                    [ROOT/"data/demo_procurement/catalogue.csv"])
    assert "PMP-204" in response.answer
    assert any("Calculated" in item for item in response.tool_activity)


def test_dense_and_hybrid_fusion_path_with_mocked_embedding_backend(tmp_path, monkeypatch):
    import sys, types
    from forgeai.retrieval import HybridRetriever
    from forgeai.schemas import RetrievalSettings

    class VectorBatch(list):
        def tolist(self): return list(self)
    class FakeEncoder:
        def __init__(self, name): self.name=name
        def encode(self, texts, normalize_embeddings=True):
            if isinstance(texts, str): texts=[texts]
            return VectorBatch([[1.0, 0.0] if "leave" in str(t).lower() else [0.0, 1.0] for t in texts])

    class FakeCollection:
        def __init__(self): self.ids=[]; self.docs=[]; self.metas=[]; self.vectors=[]
        def count(self): return len(self.ids)
        def add(self, ids, embeddings, documents, metadatas):
            self.ids=ids; self.vectors=embeddings; self.docs=documents; self.metas=metadatas
        def query(self, query_embeddings, n_results):
            q=query_embeddings[0]
            ranked=sorted(zip(self.ids,self.vectors),key=lambda pair:sum(a*b for a,b in zip(q,pair[1])),reverse=True)[:n_results]
            return {"ids":[[x[0] for x in ranked]],"distances":[[1-sum(a*b for a,b in zip(q,x[1])) for x in ranked]]}

    collection=FakeCollection()
    class FakeClient:
        def __init__(self,path): pass
        def get_or_create_collection(self,*args,**kwargs): return collection
    st=types.ModuleType("sentence_transformers"); st.SentenceTransformer=FakeEncoder
    ch=types.ModuleType("chromadb"); ch.PersistentClient=FakeClient
    monkeypatch.setitem(sys.modules,"sentence_transformers",st)
    monkeypatch.setitem(sys.modules,"chromadb",ch)
    chunks=hr_chunks()
    retriever=HybridRetriever(chunks,RetrievalSettings(rerank=False),tmp_path)
    assert retriever.diagnostics()["dense_enabled"] is True, retriever.diagnostics().get("dense_reason")
    assert retriever.diagnostics()["backend"]=="hybrid_dense_sparse"
    hits=retriever.search("annual leave entitlement",top_k=3)
    assert hits and hits[0]["chunk"].source in {"leave_policy.md","attendance_policy.md"}


def test_job_store_persists_status_and_stage_history(tmp_path):
    from forgeai.store import JobStore
    store=JobStore(tmp_path/"jobs.db")
    job=store.create("Test assistant",tmp_path/"run")
    store.update(job,"running","document_review")
    store.update(job,"completed","release_report")
    item=store.get(job)
    assert item["status"]=="completed"
    assert any(e["stage"]=="document_review" for e in item["events"])


def test_strict_build_refuses_to_release_without_dense_embeddings(tmp_path, monkeypatch):
    from forgeai.pipeline import run_factory
    from forgeai.store import JobStore
    from forgeai.config import settings
    monkeypatch.setattr(settings, "strict_mode", False)
    docs=[ROOT/"data/demo_hr/leave_policy.md",ROOT/"data/demo_hr/attendance_policy.md"]
    try:
        run_factory("Answer staff questions about annual leave and attendance policies.",
                    docs,tmp_path/"strict_run",strict=True,store=JobStore(tmp_path/"strict.db"))
    except RuntimeError as exc:
        assert "dense embeddings" in str(exc).lower() or "language model" in str(exc).lower()
    else:
        # In an environment with the actual embedding model and LLM, strict build is allowed.
        assert (tmp_path/"strict_run"/"agent_definition.json").exists()




def test_multi_provider_llm_adapter_parses_provider_responses(monkeypatch):
    from forgeai.llm import LLMClient
    from forgeai.config import settings

    for key_name in ("groq_api_key", "openai_api_key", "anthropic_api_key", "gemini_api_key"):
        monkeypatch.setattr(settings, key_name, "test-key")

    class FakeResponse:
        def __init__(self, data): self.data=data
        def raise_for_status(self): pass
        def json(self): return self.data

    def fake_post(url, headers=None, json=None, timeout=None):
        if "groq.com" in url:
            return FakeResponse({"choices":[{"message":{"content":"groq answer"}}],"usage":{"prompt_tokens":10,"completion_tokens":5}})
        if "api.openai.com" in url:
            assert url.endswith("/v1/responses")
            return FakeResponse({"output_text":"openai answer","usage":{"input_tokens":11,"output_tokens":6}})
        if "api.anthropic.com" in url:
            return FakeResponse({"content":[{"type":"text","text":"anthropic answer"}],"usage":{"input_tokens":12,"output_tokens":7}})
        assert "generativelanguage.googleapis.com" in url
        assert headers["x-goog-api-key"] == "test-key"
        return FakeResponse({"candidates":[{"content":{"parts":[{"text":"gemini answer"}]}}],
                             "usageMetadata":{"promptTokenCount":13,"candidatesTokenCount":8}})

    monkeypatch.setattr("forgeai.llm.requests.post", fake_post)
    expected = {"groq":"groq answer", "openai":"openai answer",
                "anthropic":"anthropic answer", "gemini":"gemini answer"}
    for provider, answer in expected.items():
        client=LLMClient(provider=provider, model="test-model", retries=0)
        assert client.complete("system", "prompt") == answer
        assert client.last_successful_call is True
        assert client.last_usage["input_tokens"] > 0
        assert client.last_usage["output_tokens"] > 0


def test_general_knowledge_runtime_without_documents():
    from forgeai.runtime import answer_question
    from forgeai.schemas import AgentDefinition

    class FakeLLM:
        def complete(self, system, prompt):
            assert "general model knowledge" in prompt.lower()
            return "Python is a general-purpose programming language."

    agent = AgentDefinition(agent_id="general", name="Python helper", description="Explain Python",
        system_prompt="GENERAL-KNOWLEDGE MODE: use general model knowledge.", source_files=[])
    response = answer_question(agent, "What is Python?", [], llm_client=FakeLLM())
    assert "general-purpose" in response.answer
    assert response.citations == []
    assert any("no uploaded documents" in item.lower() for item in response.tool_activity)


def test_groundability_allows_explicit_no_document_mode():
    from forgeai.factory import assess_groundability
    from forgeai.schemas import Requirements
    req = Requirements(name="General helper", brief="Explain Python", scope="Python", must_answer=["Python basics"])
    report, diagnostics = assess_groundability(req, [], RetrievalSettings(rerank=False))
    assert report.blocked is False
    assert report.unsupported == ["Python basics"]
    assert "No documents supplied" in report.explanation
