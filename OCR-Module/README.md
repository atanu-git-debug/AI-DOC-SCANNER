# StudentRAG — Document Intelligence Pipeline

A local-first RAG (Retrieval-Augmented Generation) system that ingests student documents (PDFs, images, code, Word files, spreadsheets, etc.), runs OCR and LLM-assisted extraction, and serves a chat API where you can query all ingested content. Backed by FAISS for vector search and Neo4j for a knowledge graph.

---

## Table of Contents

- [Architecture Overview](#architecture-overview)
- [Prerequisites](#prerequisites)
- [Installation](#installation)
- [External Services Setup](#external-services-setup)
- [Environment Configuration](#environment-configuration)
- [Running the System](#running-the-system)
- [API Reference](#api-reference)
- [File Structure](#file-structure)
- [Supported File Types](#supported-file-types)
- [Known Issues & Workarounds](#known-issues--workarounds)

---

## Architecture Overview

```
                        ┌─────────────────────────────────────┐
                        │           FastAPI  (api.py)          │
                        │   POST /upload/    POST /chat/       │
                        └────────────┬────────────┬───────────┘
                                     │            │
                              (background)    (sync)
                                     │            │
                        ┌────────────▼──┐  ┌──────▼──────────┐
                        │  build_db.py  │  │    chat.py       │
                        │  Batch Ingest │  │  DocumentQABot   │
                        └──────┬────────┘  └──────┬───────────┘
                               │                  │
              ┌────────────────▼───┐        ┌─────▼──────────┐
              │   pipeline.py      │        │  vector_engine  │
              │  DocumentPipeline  │        │  FAISS search   │
              └──┬──────────┬──────┘        └────────────────┘
                 │          │
     ┌───────────▼──┐  ┌────▼──────────┐
     │ ingestion.py │  │  extractor.py │
     │ DataIngestor │  │  DataExtractor│
     └──────┬───────┘  └──────┬────────┘
            │                 │
    ┌───────▼──────┐   ┌──────▼───────────┐
    │  handlers.py │   │   ocr_engine.py   │
    │  (per type)  │   │   PaddleOCR       │
    └──────────────┘   └──────┬────────────┘
                              │
                    ┌─────────▼──────────┐
                    │    preprocess.py    │
                    │  Deskew/Denoise/    │
                    │  Threshold (OpenCV) │
                    └────────────────────┘

         Databases
         ┌────────────────┐   ┌──────────────────┐
         │  FAISS Index   │   │  Neo4j Graph DB   │
         │ faiss_index.bin│   │  bolt://7687      │
         │ metadata.json  │   │  (Entities/Docs)  │
         └────────────────┘   └──────────────────┘

         LLM (local)
         ┌──────────────────────────────────┐
         │  Ollama  →  phi3:latest           │
         │  http://127.0.0.1:11434          │
         └──────────────────────────────────┘
```

**Ingestion flow (per file):**
1. `DataIngestor` reads the file and routes it to the correct handler by extension.
2. The handler returns a `ProcessedDocument` — either raw text (code, docx, xlsx) or a list of image paths for OCR (PDF pages, images).
3. `DataExtractor` runs PaddleOCR on any images, then sends the messy OCR text to Phi-3 via Ollama for structured JSON extraction.
4. `DocumentPipeline` stores the result in both FAISS (vector search) and Neo4j (knowledge graph).

**Query flow:**
1. `DocumentQABot` embeds the user query with `all-MiniLM-L6-v2`.
2. FAISS returns the top-5 most relevant chunks.
3. Those chunks + chat history are packed into a strict prompt and sent to Phi-3 via Ollama.
4. The answer + source doc IDs are returned.

---

## Prerequisites

| Requirement | Version | Notes |
|---|---|---|
| Python | 3.10+ | 3.11 recommended |
| Ollama | latest | Must be running before the server starts |
| Neo4j | 5.x | Community Edition is fine |
| Poppler | any | Required by `pdf2image` for PDF→image conversion |
| Visual C++ Build Tools | latest | Windows only — required for some native packages |

---

## Installation

### 1. Clone the repo

```bash
git clone <your-repo-url>
cd OCR-Module
```

### 2. Create and activate a virtual environment

```bash
# Windows
python -m venv paddle_env
paddle_env\Scripts\activate

# macOS / Linux
python -m venv paddle_env
source paddle_env/bin/activate
```

### 3. Install PaddlePaddle first (must be separate from the rest)

PaddlePaddle has strict dependency requirements — install it before anything else.

```bash
# CPU-only (recommended for most setups)
pip install paddlepaddle==2.6.2 -f https://www.paddlepaddle.org.cn/whl/windows/mkl/avx/stable.html

# If the above doesn't work, try PyPI directly
pip install paddlepaddle==2.6.2
```

### 4. Install all other dependencies

```bash
pip install -r requirements.txt
```

> **Windows note:** If `pdf2image` fails to convert PDFs, install Poppler and add it to PATH:
> - Download from https://github.com/oschwartz10612/poppler-windows/releases
> - Extract and add the `bin/` folder to your system PATH

### 5. Install Ollama and pull the model

```bash
# Install Ollama from https://ollama.com/download
# Then pull the model:
ollama pull phi3:latest
```

Verify it works:
```bash
ollama run phi3:latest "say hello"
```

---

## External Services Setup

### Neo4j

1. Download Neo4j Desktop or Community Server from https://neo4j.com/download/
2. Create a new database
3. Set the password (default used in this project: `mystudentrag`)
4. Start the database — it runs on `bolt://localhost:7687` by default

> The pipeline will still work without Neo4j for basic RAG — the graph engine is used for entity linking on top of FAISS. If you want to skip Neo4j entirely, comment out `self.graph_db = GraphEngine(...)` in `pipeline.py` and the `graph_db.ingest_structured_data(...)` call in `build_db.py`.

### Ollama

Ollama must be running as a background service before you start the FastAPI server or run `build_db.py`. It auto-starts on Windows after installation, but you can also run:

```bash
ollama serve
```

---

## Environment Configuration

Rename `_env` to `.env` in the project root:

```bash
# Windows
rename _env .env

# macOS / Linux
mv _env .env
```

Contents of `.env`:

```env
NEO4J_URI=bolt://localhost:7687
NEO4J_USER=neo4j
NEO4J_PASSWORD=mystudentrag

# Prevents HuggingFace from hitting the internet every startup
HF_HUB_OFFLINE=1

# Fixes a common DLL conflict on Windows with Intel MKL
KMP_DUPLICATE_LIB_OK=True
```

Change `NEO4J_PASSWORD` to match whatever you set during Neo4j setup.

---

## Running the System

### Option A: Full API server (recommended)

```bash
# Make sure Ollama and Neo4j are running first
uvicorn api:app --reload --host 0.0.0.0 --port 8000
```

The server will be available at `http://localhost:8000`.  
Interactive docs: `http://localhost:8000/docs`

Upload a document via the `/upload/` endpoint and start chatting via `/chat/`.

### Option B: Batch ingest from the terminal

Drop your files into the `student_documents/` folder, then run:

```bash
python build_db.py
```

This will process all files, build the FAISS index (`faiss_index.bin` + `metadata.json`), and populate Neo4j. The index persists on disk and is reused on subsequent runs.

### Option C: CLI chat (after ingestion)

```bash
python chat.py
```

Starts an interactive loop in the terminal. Type `exit` or `quit` to stop.

---

## API Reference

### `POST /upload/`

Uploads a file and queues it for background ingestion.

**Form fields:**

| Field | Type | Required | Description |
|---|---|---|---|
| `file` | File | Yes | The document to upload |
| `user_profile_json` | string (JSON) | No | User profile injected into identity documents |

**Example `user_profile_json`:**
```json
{
  "name": "Dibyendu Roy",
  "email": "student@college.edu",
  "role": "student",
  "major": "Computer Science",
  "graduation_year": "2026"
}
```

**Response:**
```json
{
  "status": "success",
  "message": "document.pdf Uploaded and added to processing queue."
}
```

---

### `POST /chat/`

Queries the RAG engine.

**Request body:**
```json
{
  "question": "What is the CGPA mentioned in the result document?"
}
```

**Response:**
```json
{
  "answer": "According to the result document, the CGPA is 8.7.",
  "sources": ["doc_2_result.jpeg", "doc_0_document_pdf.pdf"]
}
```

---

## File Structure

```
OCR-Module/
│
├── api.py                  # FastAPI app — /upload/ and /chat/ endpoints
├── build_db.py             # CLI batch processor — threaded Phase 1 OCR + Phase 2 DB save
├── chat.py                 # DocumentQABot — query loop + Ollama LLM call
├── config.py               # Extension → handler routing map
│
├── pipeline.py             # DocumentPipeline — orchestrates ingest + extract + store
├── ingestion.py            # DataIngestor — loads file, dispatches to handler
├── handlers.py             # Per-format handlers (text, pdf, docx, pptx, excel, image, code)
├── extractor.py            # DataExtractor — OCR → Phi-3 structured extraction
│
├── ocr_engine.py           # PaddleOCR wrapper with confidence filtering + form field support
├── preprocess.py           # OpenCV preprocessing (deskew, denoise, CLAHE, threshold)
├── form_parser.py          # Spatial form field detection from OCR bounding boxes
├── transformer_extractor.py# HeavyArtilleryExtractor — Donut-FUNSD ViT for hard forms
│
├── vector_engine.py        # FAISS index — embed, store, search
├── graph_engine.py         # Neo4j driver — document/entity graph
│
├── models.py               # Dataclasses: Document, ProcessedDocument, ExtractedData, etc.
├── utils.py                # clean_text, classify_document, generate_dynamic_identity, etc.
├── logger_setup.py         # Dual file+console logger with timestamped session files
│
├── requirements.txt
├── _env                    # Rename to .env before running
│
├── student_documents/      # Drop files here for ingestion (auto-created)
├── temp_pdf_pages/         # Temp PDF page images — auto-cleaned after each run
├── logger/                 # Session log files (auto-created)
├── outputs/                # Preprocessed image debug outputs (auto-created)
│
├── faiss_index.bin         # Persisted FAISS index (generated after first ingest)
└── metadata.json           # Chunk metadata for FAISS (generated after first ingest)
```

---

## Supported File Types

| Category | Extensions |
|---|---|
| Plain text | `.txt` `.md` `.csv` `.json` `.xml` `.yaml` `.yml` `.ini` `.cfg` `.log` |
| Images (OCR) | `.png` `.jpg` `.jpeg` `.bmp` `.tiff` `.webp` `.gif` |
| PDF | `.pdf` (converted to images, then OCR) |
| Word | `.docx` `.doc` `.odt` |
| PowerPoint | `.pptx` `.ppt` |
| Excel | `.xlsx` `.xls` `.ods` |
| Code | `.py` `.js` `.ts` `.java` `.c` `.cpp` `.h` `.cs` `.go` `.rs` `.rb` `.php` `.swift` `.sh` `.sql` `.html` `.css` `.scss` and more |

Any other extension (e.g. `.exe`) is silently skipped during batch ingestion.

---

## Known Issues & Workarounds

### 1. PaddleOCR crash under multithreading
`RuntimeError: Tensor holds no memory` when processing multiple images simultaneously. PaddlePaddle's inference engine is not thread-safe.

**Fix (already applied in `ocr_engine.py`):** A `threading.Lock()` serializes all `ocr.ocr()` calls while the rest of the pipeline stays concurrent.

---

### 2. `input()` prompt fires mid-batch
When an image produces less than 50 chars of clean text, the OCR fallback triggers `input()` from inside a worker thread, blocking it mid-run and garbling terminal output.

**Workaround:** `build_db.py` should call `process_file(..., allow_manual_tagging=False)` during Phase 1, then handle any flagged documents interactively in Phase 2, after all threads have finished. This isn't fully implemented yet — it's the next refactor target.

---

### 3. Noisy handwritten / scanned documents
Phi-3 extraction on heavily degraded OCR text (messy handwriting, low-res scans) produces garbage keys and null values. This is an upstream data quality issue — the OCR itself is garbling the text before Phi-3 sees it.

**Options to improve:**
- Run the image through `preprocess.py`'s full pipeline manually first (`preprocess_funsd_image`)
- For especially hard forms, use `transformer_extractor.py` (`HeavyArtilleryExtractor` — Donut-FUNSD) which works directly on the image without OCR as an intermediate step. It requires a GPU or significant patience on CPU.

---

### 4. HuggingFace download on first run
`sentence-transformers` will try to download `all-MiniLM-L6-v2` on the first run. If you're offline or on a restricted network, pre-download it:

```bash
python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('all-MiniLM-L6-v2')"
```

Then set `HF_HUB_OFFLINE=1` in `.env` to prevent future network calls.

---

### 5. `KMP_DUPLICATE_LIB_OK=True` in `.env`
Required on Windows when both PyTorch and PaddlePaddle are installed — they both ship Intel MKL, which causes a fatal conflict on import. This env var suppresses the crash. It's safe for development; do not use in production without investigation.