from typing import Literal, Any
from pydantic import BaseModel, Field

class SourceEvidence(BaseModel):
    source: str
    excerpt: str
    topic: str = "general"
    support: Literal["supported", "partial", "unsupported"] = "supported"

class Requirements(BaseModel):
    name: str
    brief: str
    scope: str
    audience: str = "General users"
    tone: str = "Clear and professional"
    must_answer: list[str] = Field(default_factory=list)
    must_refuse: list[str] = Field(default_factory=list)
    constraints: list[str] = Field(default_factory=list)
    clarifying_questions: list[str] = Field(default_factory=list, max_length=5)

class Groundability(BaseModel):
    supported: list[str] = Field(default_factory=list)
    partial: list[str] = Field(default_factory=list)
    unsupported: list[str] = Field(default_factory=list)
    evidence: list[SourceEvidence] = Field(default_factory=list)
    blocked: bool = False
    explanation: str = ""

class RetrievalSettings(BaseModel):
    chunk_size: int = 900
    chunk_overlap: int = 140
    top_k: int = 5
    min_relevance: float = 0.12
    strategy: str = "hybrid_dense_sparse_rrf"
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    rerank: bool = True

class OutputContract(BaseModel):
    answer: str
    citations: list[str] = Field(default_factory=list)
    confidence: Literal["high", "medium", "low"] = "low"
    refusal: bool = False

class AgentDefinition(BaseModel):
    agent_id: str
    version: int = 1
    name: str
    description: str
    system_prompt: str
    retrieval: RetrievalSettings = Field(default_factory=RetrievalSettings)
    tools: list[str] = Field(default_factory=list)
    output_contract: dict[str, Any] = Field(default_factory=lambda: {
        "answer": "string", "citations": "array[string]",
        "confidence": "high|medium|low", "refusal": "boolean"
    })
    safety_boundaries: list[str] = Field(default_factory=list)
    source_files: list[str] = Field(default_factory=list)

class EvalCase(BaseModel):
    id: str
    question: str
    category: Literal["answerable", "out_of_scope", "ambiguous", "multi_document"]
    expected_facts: list[str] = Field(default_factory=list)
    expected_sources: list[str] = Field(default_factory=list)
    should_refuse: bool = False

class EvalResult(BaseModel):
    case_id: str
    question: str
    response: str
    grounded: bool
    correct: bool
    refusal_correct: bool
    passed: bool
    failure_category: Literal["retrieval_miss", "prompt_defect", "hallucination", "wrong_refusal"] | None = None
    explanation: str = ""

class ChatResponse(BaseModel):
    answer: str
    citations: list[str] = Field(default_factory=list)
    confidence: Literal["high", "medium", "low"] = "low"
    refusal: bool = False
    evidence: list[dict] = Field(default_factory=list)
    tool_activity: list[str] = Field(default_factory=list)
