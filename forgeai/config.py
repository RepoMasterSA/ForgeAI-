from pathlib import Path
import os
from dotenv import load_dotenv

load_dotenv()

class Settings:
    app_name = "ForgeAI"
    llm_provider = os.getenv("LLM_PROVIDER", "ollama").lower()
    ollama_base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/")
    ollama_model = os.getenv("OLLAMA_MODEL", "qwen3:8b")
    groq_api_key = os.getenv("GROQ_API_KEY", "")
    groq_model = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")
    openai_api_key = os.getenv("OPENAI_API_KEY", "")
    openai_model = os.getenv("OPENAI_MODEL", "gpt-6-luna")
    anthropic_api_key = os.getenv("ANTHROPIC_API_KEY", "")
    anthropic_model = os.getenv("ANTHROPIC_MODEL", "claude-haiku-5-5")
    gemini_api_key = os.getenv("GEMINI_API_KEY", "")
    gemini_model = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
    llm_max_output_tokens = int(os.getenv("LLM_MAX_OUTPUT_TOKENS", "1024"))
    embedding_model = os.getenv("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5")
    reranker_model = os.getenv("RERANKER_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2")
    use_reranker = os.getenv("USE_RERANKER", "true").lower() == "true"
    vector_store_dir = Path(os.getenv("VECTOR_STORE_DIR", "storage/vectors"))
    database_path = Path(os.getenv("DATABASE_PATH", "storage/forgeai.db"))
    artifacts_dir = Path(os.getenv("ARTIFACTS_DIR", "runs"))
    fast_mode = os.getenv("FAST_MODE", "true").lower() == "true"
    strict_mode = os.getenv("STRICT_MODE", "false").lower() == "true"
    openrouter_api_key = os.getenv("OPENROUTER_API_KEY", "")
    openrouter_model = os.getenv("OPENROUTER_MODEL", "")

settings = Settings()
