import json
from pathlib import Path
from .schemas import AgentDefinition
from .ingestion import load_documents
from .runtime import chat

def load_agent(definition_path, document_paths):
    agent = AgentDefinition.model_validate_json(Path(definition_path).read_text(encoding="utf-8"))
    chunks = load_documents(document_paths, agent.retrieval.chunk_size, agent.retrieval.chunk_overlap)
    return agent, chunks

def ask(agent, chunks, question, document_paths=None):
    return chat(agent, chunks, question, document_paths)
