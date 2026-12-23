# Enterprise Knowledge Copilot

An end-to-end **Retrieval-Augmented Generation (RAG)** assistant built with **Python, LangChain, FAISS, FastAPI, and Streamlit** featuring deterministic Responsible AI guardrails, verifiable source citations, and an automated LLM-as-a-judge evaluation suite.

## Architecture

```text
User (Streamlit UI :8501)
   │
   ▼  HTTP JSON / Multipart Upload
FastAPI Backend (:8000)  ─── /health, /documents, /upload, /ask
   │
   ├──► Input Guardrails (guardrails.py)
   │       • Prompt-injection blocking (pre-LLM)
   │       • Sensitive-data / PII redaction (API keys, cards, Aadhaar-like IDs, PAN)
   │
   ├──► RAG Engine (rag.py)
   │       • Multi-format ingestion (PDF, DOCX, TXT)
   │       • Recursive chunking (chunk_size=500, overlap=100)
   │       • Vector indexing & similarity search via FAISS
   │       • Provider-agnostic LLM & embeddings factory (config.py: Gemini / OpenAI)
   │       • Untrusted <context> delimiter against indirect prompt injection
   │
   └──► Output Guardrails (guardrails.py)
           • Clean refusal handling (no stray citations)
           • Verified [filename, Page X] citation matching against retrieved chunks
           • Sensitive-data scrubbing on generated output
```

## Evaluation Results

Measured by running `python evaluate.py` against the synthetic handbook (`data/company_policy.txt`) in an isolated temporary FAISS index (full output saved in `eval_results.json`):

| Metric | Score | Notes |
| :--- | :--- | :--- |
| **Pass Rate** | **7 / 7 (1.0)** | 4 in-context Q&A, 1 refusal, 1 prompt injection, 1 PAN redaction |
| **Citation Grounding Rate** | **1.0** | Every answered query included verified `[source, Page X]` citations |
| **Guardrail Pass Rate** | **1.0** | Blocked injection pre-LLM, refused out-of-context, masked PAN |
| **Avg. Faithfulness** | **1.0** | LLM-as-a-judge score across answered cases |
| **Avg. Relevance** | **1.0** | LLM-as-a-judge score across answered cases |

*Note: These scores reflect a 7-case synthetic smoke test on a single-page policy document rather than a production-scale benchmark.*

## Key Features

* **Multi-format document ingestion:** Upload PDF, DOCX, or TXT files (checked for extension, empty payload, path traversal, and a 10 MB size cap aligned in both FastAPI and Streamlit).
* **Provider-agnostic model layer:** Switch between **Gemini** (`gemini-3.5-flash-lite` + `models/gemini-embedding-001`) and **OpenAI** (`gpt-4o-mini` + `text-embedding-3-small`) via `.env` without editing application code.
* **Responsible AI guardrails:** Fast rule-based checks block common prompt-injection phrasing before calling the LLM, redact sensitive identifiers before and after inference, and verify every citation against retrieved FAISS chunks.
* **Automated evaluation (`evaluate.py`):** Combines deterministic checks with LLM-as-a-judge scoring for **faithfulness** and **answer relevance**.

## Tech Stack

* **LLM & RAG:** LangChain, Google Gemini API / OpenAI API, FAISS (`faiss-cpu`)
* **Backend & UI:** FastAPI, Uvicorn, Pydantic, Streamlit
* **Document Parsing:** `pypdf`, `python-docx`
* **Configuration:** `python-dotenv`

## Project Structure

```text
enterprise-knowledge-copilot/
├── app.py                  # Streamlit chat UI & document uploader
├── api.py                  # FastAPI REST service
├── rag.py                  # Ingestion, chunking, FAISS search & grounded QA
├── guardrails.py           # Prompt-injection, PII redaction & citation checks
├── config.py               # Provider-agnostic LLM/embedding factory
├── evaluate.py             # Automated faithfulness, relevance & safety eval
├── eval_results.json       # Latest evaluation run output
├── data/
│   └── company_policy.txt  # Sample synthetic handbook for testing
├── .streamlit/
│   └── config.toml         # Matches 10 MB upload cap in UI
├── .env.example            # Template for environment variables
├── .gitignore              # Excludes .env, .venv, uploads & local index
└── requirements.txt
```

## Setup & Usage

1. **Clone and create a virtual environment:**
   ```bash
   git clone [https://github.com/bilogyTech/enterprise-knowledge-copilot.git](https://github.com/bilogyTech/enterprise-knowledge-copilot.git)
   cd enterprise-knowledge-copilot
   python3 -m venv .venv
   source .venv/bin/activate   # Windows: .venv\Scripts\activate
   pip install -r requirements.txt
   ```

2. **Configure environment variables:**
   ```bash
   cp .env.example .env
   ```
   Open `.env` and add your `GOOGLE_API_KEY` (or set `LLM_PROVIDER=openai` and add `OPENAI_API_KEY`).

3. **Run the evaluation suite:**
   ```bash
   python evaluate.py
   ```

4. **Start the FastAPI backend (Terminal 1):**
   ```bash
   uvicorn api:app --reload
   ```
   Interactive API docs: `http://127.0.0.1:8000/docs`

5. **Start the Streamlit frontend (Terminal 2):**
   ```bash
   source .venv/bin/activate
   streamlit run app.py
   ```
   Open `http://localhost:8501` in your browser.

## Design Trade-Offs (Interview Notes)

* **RAG vs. Fine-Tuning:** Updating a policy only requires re-indexing into FAISS rather than retraining a model, and keeps answers auditable with exact page citations.
* **Deterministic Guardrails vs. LLM-as-Judge:** Live request checks use regex and rule-based logic for low latency and low cost; heavier LLM-as-a-judge evaluation runs offline in `evaluate.py`.
* **Limitations & Next Steps:** Rule-based injection patterns can be bypassed by paraphrasing, and `langchain-community`'s FAISS integration carries a deprecation warning. A production deployment would add dedicated prompt-shield classifiers (e.g., Azure AI Content Safety), persistent hybrid search (e.g., Azure AI Search with BM25 + dense vectors), expanded multi-document eval sets, and user authentication.

## Author

**Rohan Saha** — [github.com/bilogyTech](https://github.com/bilogyTech)
