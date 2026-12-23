# Enterprise Knowledge Copilot

**Live Demo:** [enterprise-knowledge-copilot-nine.vercel.app](https://enterprise-knowledge-copilot-nine.vercel.app)

A full-stack AI dashboard built with **FastAPI**, **FAISS**, and **Google Gemini** featuring two dedicated workspaces inside a clean, light-mode SaaS interface:

1. **Internal Policy (RAG)** — Answers employee questions strictly from company policy guidelines (`company_policy.txt`) with FAISS vector search, source citations, and Responsible AI guardrails.
2. **HR Talent Copilot** — Evaluates candidate resumes against target roles using **Gemini Flash-Lite** models (with automatic multi-model fallback and retry logic) combined with public GitHub open-source signals (`enrichment.py`). Final hiring decisions always require human review.

## Architecture Diagram

```text
+-------------------------------------------------------------------+
|                     Frontend (index.html)                         |
|  [1. Internal Policy (RAG)]   [2. HR Talent Copilot]   [Attach]  |
+-----------------------------+-------------------------------------+
                              |
              POST /ask       |       POST /upload (PDF/DOCX/TXT)
                              v
+-------------------------------------------------------------------+
|                    FastAPI Backend (api.py)                       |
|  +---------------------------+  +------------------------------+  |
|  |  Internal Policy Flow     |  |    HR Talent Copilot Flow    |  |
|  |  - FAISS Vector Search    |  |  - Resume Context Guard      |  |
|  |  - company_policy.txt     |  |  - GitHub API (enrichment.py)|  |
|  |  - Grounded Citations     |  |  - Gemini Flash-Lite Fallback|  |
|  +-------------+-------------+  +--------------+---------------+  |
+----------------|-------------------------------|------------------+
                 v                               v
   +---------------------------+   +-----------------------------+
   |   FAISS Index (/tmp)      |   |    Google Gemini API        |
   |   (Ephemeral session      |   | 1. gemini-flash-lite-latest |
   |    + seeded policy)       |   | 2. gemini-3.5-flash-lite    |
   +---------------------------+   | 3. gemini-3.1-flash-lite    |
                                   | 4. gemini-flash-latest      |
                                   +-----------------------------+
## Project Structure

```text
enterprise-knowledge-copilot/
├── api.py                  # FastAPI backend, /ask, /upload, /documents, Gemini fallback
├── rag.py                  # Document loading, FAISS indexing, grounded Q&A
├── enrichment.py           # Public GitHub profile & repository lookup
├── config.py               # Environment & path configuration
├── index.html              # Dual-workspace SaaS frontend with inline paperclip upload
├── data/
│   └── company_policy.txt  # Default seeded internal policy document
└── .env.example            # Sample environment variables
Key Features
Dual-Workspace Dashboard (index.html) — Switch between Internal Policy (RAG) and HR Talent Copilot from the left sidebar.
One-Click Paperclip Upload — Attach PDF, DOCX, or TXT files directly inside the chat bar for automatic upload and indexing.
Privacy-First Document Handling — Only company_policy.txt is pre-seeded on the backend; the shared backend document list is hidden from the frontend so user-uploaded resumes are not exposed to other visitors.
Resilient Gemini Fallback — Uses a fast live fallback chain (gemini-flash-lite-latest → gemini-3.5-flash-lite → gemini-3.1-flash-lite → gemini-flash-latest) to stay responsive within serverless timeouts.
GitHub Enrichment (enrichment.py) — Extracts GitHub usernames from resumes and fetches public repository metadata.
Interactive API Docs — Built-in Swagger UI available at /docs.
Tech Stack
Backend: Python, FastAPI, FAISS, HTTPX
AI / LLM: Google Gemini API (Flash-Lite series)
Frontend: Single-page HTML/CSS/JS SaaS dashboard
Deployment: Vercel Serverless Functions (vercel-api branch)

## Local Setup

1. Clone the repository and switch to `vercel-api`:
   ```bash
   git clone [https://github.com/bilogyTech/enterprise-knowledge-copilot.git](https://github.com/bilogyTech/enterprise-knowledge-copilot.git)
   cd enterprise-knowledge-copilot
   git checkout vercel-api
Create a virtual environment and install dependencies:
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
Add GEMINI_API_KEY=your_api_key_here to .env (see .env.example).
Run the server:
uvicorn api:app --reload
