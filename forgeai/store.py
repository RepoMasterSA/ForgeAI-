"""Durable job and run metadata store. Stage outputs are persisted as immutable artifacts."""
import sqlite3, json, uuid
from pathlib import Path
from datetime import datetime, timezone
from .config import settings

class JobStore:
    def __init__(self, db_path=None):
        self.path = Path(db_path or settings.database_path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as db:
            db.execute("""CREATE TABLE IF NOT EXISTS jobs (
                job_id TEXT PRIMARY KEY, status TEXT NOT NULL, stage TEXT NOT NULL,
                brief TEXT NOT NULL, created_at TEXT NOT NULL, updated_at TEXT NOT NULL,
                artifact_dir TEXT, error TEXT)""")
            db.execute("""CREATE TABLE IF NOT EXISTS events (
                event_id INTEGER PRIMARY KEY AUTOINCREMENT, job_id TEXT NOT NULL,
                stage TEXT NOT NULL, status TEXT NOT NULL, detail TEXT,
                created_at TEXT NOT NULL)""")

    def _connect(self):
        db = sqlite3.connect(self.path, timeout=30)
        db.row_factory = sqlite3.Row
        return db

    def create(self, brief, artifact_dir, job_id=None):
        job_id = job_id or str(uuid.uuid4())
        now = datetime.now(timezone.utc).isoformat()
        with self._connect() as db:
            db.execute("INSERT INTO jobs VALUES (?,?,?,?,?,?,?,?)",
                       (job_id,"queued","queued",brief,now,now,str(artifact_dir),None))
        self.event(job_id,"queued","created","Factory request accepted")
        return job_id

    def event(self, job_id, stage, status, detail=""):
        with self._connect() as db:
            db.execute("INSERT INTO events(job_id,stage,status,detail,created_at) VALUES(?,?,?,?,?)",
                       (job_id,stage,status,detail,datetime.now(timezone.utc).isoformat()))

    def update(self, job_id, status, stage, error=None):
        with self._connect() as db:
            db.execute("UPDATE jobs SET status=?,stage=?,updated_at=?,error=? WHERE job_id=?",
                       (status,stage,datetime.now(timezone.utc).isoformat(),error,job_id))
        self.event(job_id,stage,status,error or "")

    def get(self, job_id):
        with self._connect() as db:
            row = db.execute("SELECT * FROM jobs WHERE job_id=?",(job_id,)).fetchone()
            if not row: return None
            data = dict(row)
            data["events"] = [dict(x) for x in db.execute(
                "SELECT stage,status,detail,created_at FROM events WHERE job_id=? ORDER BY event_id",(job_id,))]
            return data
