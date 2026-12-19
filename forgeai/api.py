from fastapi import FastAPI, UploadFile, File, Form, HTTPException, BackgroundTasks
from pathlib import Path
import shutil, uuid
from .config import settings
from .store import JobStore
from .pipeline import run_factory
from .schemas import AgentDefinition
from .loader import load_agent
from .runtime import chat

app = FastAPI(title="ForgeAI Factory API", version="2.0.0")
store = JobStore()

@app.get("/health")
def health():
    from .llm import LLMClient
    return {"status":"ok","llm":LLMClient().health()}

def _run(job_id, brief, paths, output):
    try:
        run_factory(brief, paths, output, store=store, job_id=job_id)
    except Exception:
        pass

@app.post("/jobs")
async def create_job(background: BackgroundTasks, brief: str = Form(...), documents: list[UploadFile] = File(...)):
    if not brief.strip():
        raise HTTPException(400, "Please describe the assistant you want to build.")
    if not documents:
        raise HTTPException(400, "Please upload at least one document.")
    job_id = str(uuid.uuid4())
    inbox = Path("storage/uploads") / job_id
    inbox.mkdir(parents=True, exist_ok=True)
    paths = []
    max_bytes = 25 * 1024 * 1024
    for upload in documents:
        suffix = Path(upload.filename or "").suffix.lower()
        if suffix not in {".pdf",".txt",".md",".csv",".docx"}:
            raise HTTPException(400, f"Unsupported document type: {suffix}")
        content = await upload.read()
        if len(content) > max_bytes:
            raise HTTPException(413, f"{upload.filename} exceeds the 25 MB upload limit.")
        safe_name = Path(upload.filename or "document").name
        target = inbox / f"{len(paths)+1:02d}_{safe_name}"
        target.write_bytes(content)
        paths.append(str(target))
    output = settings.artifacts_dir / job_id
    store.create(brief, output, job_id=job_id)
    background.add_task(_run, job_id, brief, paths, output)
    return {"job_id":job_id,"status":"queued"}

@app.get("/jobs/{job_id}")
def get_job(job_id: str):
    result = store.get(job_id)
    if not result: raise HTTPException(404,"Job not found")
    return result
