import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from importlib.util import find_spec
from forgeai.llm import LLMClient
from forgeai.config import settings
from forgeai.ingestion import load_documents
from forgeai.retrieval import HybridRetriever

mods=["fastapi","streamlit","sentence_transformers","chromadb","fitz","docx","multipart"]
print("ForgeAI preflight")
for mod in mods:
    print(f"{mod}: {'available' if find_spec(mod) else 'missing'}")
print("LLM:", LLMClient().health())
print("Embedding model:", settings.embedding_model)
print("Reranker model:", settings.reranker_model)
try:
    root=Path(__file__).resolve().parents[1]
    docs=[root/"data/demo_hr/leave_policy.md",root/"data/demo_hr/attendance_policy.md"]
    chunks=load_documents(docs)
    retriever=HybridRetriever(chunks)
    print("Retrieval check:",retriever.diagnostics())
except Exception as exc:
    print("Retrieval check failed:",type(exc).__name__,str(exc))
