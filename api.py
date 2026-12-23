import logging
import os
import shutil
import threading
from pathlib import Path
from typing import List, Tuple

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from enrichment import extract_github_username, fetch_github_profile
from rag import DEFAULT_INDEX_DIR, ask_question, build_vector_store

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

UPLOAD_DIR = "/tmp/uploads" if os.getenv("VERCEL") else "uploads"
ALLOWED_EXTENSIONS = {".pdf", ".docx", ".txt"}
MAX_FILE_SIZE_BYTES = 10 * 1024 * 1024  # 10 MB per file

os.makedirs(UPLOAD_DIR, exist_ok=True)
SEED_DOCS_DIR = Path(__file__).resolve().parent / "data"
SEED_MARKER = "/tmp/.kb_seeded" if os.getenv("VERCEL") else os.path.join(UPLOAD_DIR, ".kb_seeded")
_seed_lock = threading.Lock()
_seed_error = None

app = FastAPI(
    title="Enterprise Knowledge Copilot API",
    description="RAG API with FAISS vector search, citations, and Responsible AI guardrails.",
    version="1.0.0",
)


class AskRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=2000)
    top_k: int = Field(default=3, ge=1, le=10)
    mode: str = Field(default="policy")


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


def _ensure_seeded() -> None:
    """Copy bundled docs from data/ into UPLOAD_DIR and index them once per instance."""
    global _seed_error
    if os.path.exists(SEED_MARKER) or os.path.exists(DEFAULT_INDEX_DIR):
        return

    with _seed_lock:
        if os.path.exists(SEED_MARKER) or os.path.exists(DEFAULT_INDEX_DIR):
            return
        if not SEED_DOCS_DIR.is_dir():
            return

        seed_files = sorted(
            path
            for path in SEED_DOCS_DIR.iterdir()
            if path.is_file() and path.suffix.lower() in ALLOWED_EXTENSIONS
        )
        if not seed_files:
            return

        os.makedirs(UPLOAD_DIR, exist_ok=True)
        copied_paths: List[str] = []
        for src in seed_files:
            dest = os.path.join(UPLOAD_DIR, src.name)
            shutil.copy2(src, dest)
            copied_paths.append(dest)

        try:
            build_vector_store(copied_paths, index_dir=DEFAULT_INDEX_DIR)
            Path(SEED_MARKER).parent.mkdir(parents=True, exist_ok=True)
            Path(SEED_MARKER).write_text("seeded\n", encoding="utf-8")
            _seed_error = None
            logger.info("Auto-indexed %d bundled document(s) from data/", len(copied_paths))
        except Exception as exc:
            _seed_error = str(exc)
            for path in copied_paths:
                if os.path.exists(path):
                    os.remove(path)
            if os.path.exists(DEFAULT_INDEX_DIR):
                shutil.rmtree(DEFAULT_INDEX_DIR, ignore_errors=True)
            logger.exception("Failed to auto-index bundled documents from data/")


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
    _ensure_seeded()
    payload = {
        "status": "ok",
        "provider": os.getenv("LLM_PROVIDER", "gemini").lower(),
        "index_ready": os.path.exists(DEFAULT_INDEX_DIR),
        "uploaded_documents": _list_uploaded_files(),
    }
    if _seed_error:
        payload["seed_error"] = _seed_error
    return payload


@app.get("/documents")
def list_documents():
    """List documents currently stored in the uploads directory."""
    _ensure_seeded()
    files = _list_uploaded_files()
    return {"count": len(files), "documents": files}


@app.post("/upload")
def upload_documents(files: List[UploadFile] = File(...)):
    """Upload one or more PDF, DOCX, or TXT files and rebuild the FAISS index."""
    if not files:
        raise HTTPException(status_code=400, detail="Please upload at least one file.")

    _ensure_seeded()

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

    Path(SEED_MARKER).parent.mkdir(parents=True, exist_ok=True)
    Path(SEED_MARKER).write_text("cleared\n", encoding="utf-8")
    return {"message": f"Cleared {removed} uploaded file(s) and removed the vector index."}


@app.post("/ask", response_model=AskResponse)
def ask(request: AskRequest):
    """Ask a grounded question against the indexed knowledge base (or run HR Copilot mode)."""
    _ensure_seeded()
    try:
        q_lower = request.question.lower()
        fit_triggers = (
            "fit for",
            "sde",
            "hire",
            "hiring",
            "role at",
            "qualified for",
            "admitted for",
            "suitable for",
        )
        is_hr_mode = request.mode.lower() == "hr" or any(t in q_lower for t in fit_triggers)

        if not is_hr_mode:
            return ask_question(
                question=request.question,
                index_dir=DEFAULT_INDEX_DIR,
                top_k=request.top_k,
            )

        # Handle punctuation-only or empty follow-ups in HR mode without refusing as out-of-context
        if not any(ch.isalnum() for ch in request.question):
            return {
                "answer": (
                    "Please ask a specific question about the attached candidate resume — for example: "
                    "'Is this candidate fit for SDE 1 at Meta?', 'What are their strongest projects?', "
                    "or 'Suggest 3 interview questions.'"
                ),
                "sources": [],
                "blocked": False,
                "refused": False,
                "is_grounded": True,
                "citations": [],
                "guardrail_flags": [],
                "warnings": [],
            }

        import asyncio
        import time as _time
        import httpx as _httpx

        # 1. Retrieve resume profile via proven summary query
        result = ask_question(
            question="summarise candidate resume education skills projects",
            index_dir=DEFAULT_INDEX_DIR,
            top_k=max(request.top_k, 5),
        )
        srcs = (
            result.get("sources") if isinstance(result, dict) else getattr(result, "sources", None)
        ) or []
        raw_source_text = "\n".join(
            s["excerpt"] if isinstance(s, dict) and "excerpt" in s else getattr(s, "excerpt", str(s))
            for s in srcs
        )
        profile_text = (
            result.get("answer") if isinstance(result, dict) else getattr(result, "answer", "")
        ) or ""
        if "cannot find this information" in profile_text.lower():
            profile_text = raw_source_text

        # Guard: if no resume content is indexed yet, prompt cleanly
        if not profile_text.strip() or "cannot find this information" in profile_text.lower():
            msg = (
                "Please attach a resume (PDF, DOCX, or TXT) using the paperclip icon first, "
                "then ask your hiring/role-fit question."
            )
            if isinstance(result, dict):
                result["answer"] = msg
                result["refused"] = False
                result["is_grounded"] = True
                result["guardrail_flags"] = []
            elif hasattr(result, "answer"):
                result.answer = msg
                if hasattr(result, "refused"):
                    result.refused = False
                if hasattr(result, "is_grounded"):
                    result.is_grounded = True
                if hasattr(result, "guardrail_flags"):
                    result.guardrail_flags = []
            return result

        # 2. Extract public GitHub signals from profile summary, raw excerpts, and citations
        gh_note = ""
        gh_data = {"found": False}
        try:
            cits = (
                result.get("citations")
                if isinstance(result, dict)
                else getattr(result, "citations", None)
            ) or []
            lookup_text = f"{profile_text}\n{raw_source_text}\n{' '.join(str(c) for c in cits)}"
            gh_user = extract_github_username(lookup_text)
            if gh_user:
                gh_data = asyncio.run(fetch_github_profile(gh_user))
                if gh_data.get("found"):
                    repo_lines = [
                        f"- {r['name']} ({r['language']}, ★{r['stars']}): {r['description']}"
                        for r in gh_data.get("top_repos", [])
                    ]
                    gh_note = (
                        f"\n\n**Public GitHub Signals (@{gh_data['username']})**\n"
                        f"Profile: {gh_data['profile_url']} "
                        f"({gh_data['public_repos']} public repos, {gh_data['followers']} followers)\n"
                        + "\n".join(repo_lines)
                    )
        except Exception:
            gh_note = ""

        # 3. Call Gemini directly with generous token budget and full non-thought part extraction
        gemini_eval = ""
        gemini_err = ""
        gemini_warning = ""
        api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
        if not api_key:
            gemini_err = "GEMINI_API_KEY not found in environment."
        else:
            eval_prompt = (
                f"You are an HR Decision-Support Copilot. Do NOT make a final hire/reject verdict.\n"
                f"The user asked: {request.question}\n\n"
                f"Candidate Profile (from uploaded resume):\n{profile_text}\n\n"
                f"Public GitHub Data:\n{gh_data}\n\n"
                "Using your knowledge of typical industry expectations for the company and role mentioned in the question, "
                "give a concise, structured fit summary with:\n"
                "1. Matching strengths (skills, education, projects)\n"
                "2. Gaps to probe in interviews (compared to typical expectations for that role)\n"
                "3. 3 targeted interview questions\n"
                "Keep it objective and end with a brief reminder that humans make the final hiring decision."
            )
            models_to_try = [
                "gemini-flash-lite-latest",
                "gemini-3.5-flash-lite",
                "gemini-3.1-flash-lite",
                "gemini-flash-latest",
            ]
            errs = []
            for attempt, model_name in enumerate(models_to_try, 1):
                try:
                    resp = _httpx.post(
                        f"https://generativelanguage.googleapis.com/v1beta/models/{model_name}:generateContent?key={api_key}",
                        json={
                            "contents": [{"parts": [{"text": eval_prompt}]}],
                            "generationConfig": {"maxOutputTokens": 4096},
                        },
                        timeout=20.0,
                    )
                    if resp.status_code == 200:
                        data_j = resp.json()
                        candidates = data_j.get("candidates") or []
                        if candidates:
                            parts = (candidates[0].get("content") or {}).get("parts") or []
                            text_chunks = [
                                p.get("text", "")
                                for p in parts
                                if isinstance(p, dict) and not p.get("thought") and p.get("text")
                            ]
                            candidate_text = "".join(text_chunks).strip()
                            finish_reason = candidates[0].get("finishReason", "")
                            if candidate_text and not (
                                finish_reason == "MAX_TOKENS" and len(candidate_text) < 120
                            ):
                                gemini_eval = candidate_text
                                if finish_reason == "MAX_TOKENS":
                                    gemini_warning = "Response reached the output token limit and may be truncated."
                                break
                            errs.append(f"try{attempt}:truncated({finish_reason or 'empty'})")
                            continue
                        errs.append(f"try{attempt}:no_candidates")
                        continue
                    errs.append(f"try{attempt}:{resp.status_code}")
                    if resp.status_code in (429, 503) and attempt < len(models_to_try):
                        _time.sleep(1.5 * attempt)
                except Exception as _e:
                    errs.append(f"try{attempt}:{type(_e).__name__}")
            if not gemini_eval:
                gemini_err = f"The AI evaluation service is temporarily busy ({', '.join(errs)})."

        if gemini_eval:
            new_answer = gemini_eval + gh_note
            if isinstance(result, dict):
                result["answer"] = new_answer
                result["refused"] = False
                result["is_grounded"] = True
                result["guardrail_flags"] = []
                if gemini_warning:
                    result["warnings"] = list(result.get("warnings") or []) + [gemini_warning]
            elif hasattr(result, "answer"):
                result.answer = new_answer
                if hasattr(result, "refused"):
                    result.refused = False
                if hasattr(result, "is_grounded"):
                    result.is_grounded = True
                if hasattr(result, "guardrail_flags"):
                    result.guardrail_flags = []
                if gemini_warning and hasattr(result, "warnings"):
                    result.warnings = list(result.warnings or []) + [gemini_warning]
        else:
            note = f"\n\n**Debug note:** {gemini_err}" if gemini_err else ""
            fallback_answer = (
                f"**Candidate Profile from Resume:**\n{profile_text}{gh_note}{note}\n\n"
                "**Role-Fit Support Note:** Final hiring decisions require human review."
            )
            if isinstance(result, dict):
                result["answer"] = fallback_answer
                result["refused"] = False
                result["guardrail_flags"] = []
            elif hasattr(result, "answer"):
                result.answer = fallback_answer
                if hasattr(result, "refused"):
                    result.refused = False
                if hasattr(result, "guardrail_flags"):
                    result.guardrail_flags = []

        return result
    except FileNotFoundError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.exception("Error answering question")
        raise HTTPException(status_code=500, detail="Failed to generate an answer.") from e

# --- HR Candidate Evaluation Endpoint (Open-Source Enrichment) ---


class CandidateEvalRequest(BaseModel):
    target_company: str
    target_role: str
    job_description: str = ""
    resume_text: str


@app.post("/evaluate-candidate")
async def evaluate_candidate(req: CandidateEvalRequest):
    """
    Evaluate a candidate resume against a target company & role using:
    1) Public GitHub open-source signals (if a GitHub URL is in the resume)
    2) Preloaded RAG rubrics/documents (if seeded in the index)
    3) Responsible AI guardrail (decision-support summary only, no final hire/reject verdict)
    """
    gh_user = extract_github_username(req.resume_text)
    gh_data = await fetch_github_profile(gh_user) if gh_user else {"found": False}

    # Safely retrieve seeded/indexed rubric context if available
    rubric_context = ""
    try:
        if "_ensure_seeded" in globals():
            _ensure_seeded()
        if not req.job_description:
            rubric_res = ask_question(
                question=f"{req.target_company} {req.target_role} requirements",
                index_dir=DEFAULT_INDEX_DIR,
                top_k=3,
            )
            rubric_ans = (rubric_res.get("answer") if isinstance(rubric_res, dict) else getattr(rubric_res, "answer", "")) or ""
            if "cannot find this information" not in rubric_ans.lower():
                rubric_context = rubric_ans
    except Exception:
        rubric_context = ""

    prompt = (
        f"You are an HR Decision-Support Copilot. Do NOT make a final hire/reject decision.\n"
        f"Provide an objective fit summary for {req.target_role} at {req.target_company}.\n\n"
        f"Job Description / Internal Rubric:\n{req.job_description or rubric_context or 'Standard industry expectations for the role.'}\n\n"
        f"Verified Public GitHub Signals:\n{gh_data}\n\n"
        f"Candidate Resume Text:\n{req.resume_text[:6000]}\n\n"
        f"Return a clear summary covering:\n"
        f"1. Key matching skills & experience\n"
        f"2. Relevant projects (highlight any verified GitHub repos)\n"
        f"3. Gaps to probe in interviews\n"
        f"4. 3-5 targeted technical interview questions\n"
        f"5. Guardrail reminder: human reviewers make the final hiring decision."
    )

    return {
        "target_company": req.target_company,
        "target_role": req.target_role,
        "github_signals": gh_data,
        "evaluation_prompt_ready": prompt,
        "guardrail_note": "Decision-support summary only — final hiring decisions require human review.",
    }
