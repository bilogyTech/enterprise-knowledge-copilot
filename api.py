import logging
import os
import shutil
from pathlib import Path
from typing import List, Tuple

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from rag import DEFAULT_INDEX_DIR, ask_question, build_vector_store

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

UPLOAD_DIR = "/tmp/uploads" if os.getenv("VERCEL") else "uploads"
ALLOWED_EXTENSIONS = {".pdf", ".docx", ".txt"}
MAX_FILE_SIZE_BYTES = 10 * 1024 * 1024  # 10 MB per file

os.makedirs(UPLOAD_DIR, exist_ok=True)

app = FastAPI(
    title="Enterprise Knowledge Copilot API",
    description="RAG API with FAISS vector search, citations, and Responsible AI guardrails.",
    version="1.0.0",
)


class AskRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=2000)
    top_k: int = Field(default=3, ge=1, le=10)


class SourceItem(BaseModel):
    source: str
    page: int
    excerpt: str


class AskResponse(BaseModel):
    answer: str
    sources: List[SourceItem]
    blocked: bool
    refused: bool
    is_grounded: bool
    citations: List[str]
    guardrail_flags: List[str]
    warnings: List[str]


def _list_uploaded_files() -> List[str]:
    if not os.path.exists(UPLOAD_DIR):
        return []
    return sorted(
        f
        for f in os.listdir(UPLOAD_DIR)
        if os.path.isfile(os.path.join(UPLOAD_DIR, f))
        and os.path.splitext(f)[1].lower() in ALLOWED_EXTENSIONS
    )


INDEX_FILE = Path(__file__).resolve().parent / "index.html"


@app.get("/", response_class=HTMLResponse, include_in_schema=False)
def serve_frontend():
    if not INDEX_FILE.is_file():
        raise HTTPException(status_code=500, detail="index.html missing from bundle.")
    return HTMLResponse(INDEX_FILE.read_text(encoding="utf-8"))


@app.get("/health")
def health_check():
    """Verify the API is running and check knowledge-base status."""
    return {
        "status": "ok",
        "provider": os.getenv("LLM_PROVIDER", "gemini").lower(),
        "index_ready": os.path.exists(DEFAULT_INDEX_DIR),
        "uploaded_documents": _list_uploaded_files(),
    }


@app.get("/documents")
def list_documents():
    """List documents currently stored in the uploads directory."""
    files = _list_uploaded_files()
    return {"count": len(files), "documents": files}


@app.post("/upload")
def upload_documents(files: List[UploadFile] = File(...)):
    """Upload one or more PDF, DOCX, or TXT files and rebuild the FAISS index."""
    if not files:
        raise HTTPException(status_code=400, detail="Please upload at least one file.")

    staged: List[Tuple[str, bytes]] = []

    for upload in files:
        original_name = upload.filename or ""
        safe_name = Path(original_name).name  # Strips any directory path segments
        ext = os.path.splitext(safe_name)[1].lower()

        if not safe_name or ext not in ALLOWED_EXTENSIONS:
            raise HTTPException(
                status_code=400,
                detail=f"Unsupported file '{original_name}'. Allowed types: PDF, DOCX, TXT.",
            )

        data = upload.file.read(MAX_FILE_SIZE_BYTES + 1)
        if not data:
            raise HTTPException(status_code=400, detail=f"File '{safe_name}' is empty.")
        if len(data) > MAX_FILE_SIZE_BYTES:
            raise HTTPException(
                status_code=400,
                detail=f"File '{safe_name}' exceeds the 10 MB size limit.",
            )

        staged.append((safe_name, data))

    saved_paths: List[str] = []
    uploaded_names: List[str] = []
    for safe_name, data in staged:
        dest_path = os.path.join(UPLOAD_DIR, safe_name)
        with open(dest_path, "wb") as out_file:
            out_file.write(data)
        saved_paths.append(dest_path)
        uploaded_names.append(safe_name)

    all_paths = [os.path.join(UPLOAD_DIR, name) for name in _list_uploaded_files()]

    try:
        total_chunks = build_vector_store(all_paths, index_dir=DEFAULT_INDEX_DIR)
    except ValueError as e:
        for path in saved_paths:
            if os.path.exists(path):
                os.remove(path)
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.exception("Error indexing uploaded documents")
        raise HTTPException(status_code=500, detail="Failed to index documents.") from e

    return {
        "message": f"Successfully indexed {len(all_paths)} document(s).",
        "newly_uploaded": uploaded_names,
        "total_documents": _list_uploaded_files(),
        "total_chunks": total_chunks,
    }


@app.delete("/documents")
def reset_documents():
    """Delete uploaded files and clear the FAISS index."""
    removed = 0
    for name in _list_uploaded_files():
        os.remove(os.path.join(UPLOAD_DIR, name))
        removed += 1

    if os.path.exists(DEFAULT_INDEX_DIR):
        shutil.rmtree(DEFAULT_INDEX_DIR)

    return {"message": f"Cleared {removed} uploaded file(s) and removed the vector index."}


@app.post("/ask", response_model=AskResponse)
def ask(request: AskRequest):
    """Ask a grounded question against the indexed knowledge base."""
    try:
        return ask_question(
            question=request.question,
            index_dir=DEFAULT_INDEX_DIR,
            top_k=request.top_k,
        )
    except FileNotFoundError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.exception("Error answering question")
        raise HTTPException(status_code=500, detail="Failed to generate an answer.") from e
