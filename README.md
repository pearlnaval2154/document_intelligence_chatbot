# Folio PDF Chat

A private, local retrieval-augmented (RAG) chatbot for PDFs. It answers only from the PDFs you select, cites the
page behind every claim, and checks each sentence against the PDF before showing it. Everything runs on the
laptop: no API keys, no documents leave the machine.

| Step | Folio | Guide's minimum toolkit |
|---|---|---|
| Interface | Starlette + Uvicorn web app (streaming answers, PDF viewer with highlighted citations) | Streamlit |
| Load PDFs | pypdf (checks, text layer) + Docling (layout, tables, reading order) + RapidOCR (scans, handwriting) | PyPDFLoader |
| Chunk | Page- and section-aware chunks of 1,280 characters, chosen by experiment | RecursiveCharacterTextSplitter |
| Embed | nomic-embed-text (768-d) via Ollama; Sentence Transformers models compared | Sentence Transformers |
| Vector store | FAISS (inner product), saved next to the database | FAISS |
| Retrieve | Hybrid: BM25 + FAISS, reciprocal-rank fusion, section headers; MMR and reranker tested | similarity search |
| Generate | Qwen 3.5 4B (4-bit) in llama.cpp, temperature 0.3 | Ollama |

Upload PDFs, ask questions across selected documents, and generate plain-English summaries. Scroll through the original PDF beside the conversation, or click a citation on a factual answer to jump to its evidence. Every launch opens in a fresh, empty state with no PDFs and no chats; to keep your Library and chats between runs, start it with `FOLIO_KEEP_LIBRARY=1 ./run.sh`.

## Run on your Mac

First time on this Mac? Do the [first-time setup](#first-time-setup-on-another-mac) below once, then come back here.

From this project directory, run `./run.sh` and open [PDF Chatbot](http://127.0.0.1:8501) (if it says `permission denied`, run `chmod +x run.sh` once, or start it with `bash run.sh`). The launcher starts Ollama (embeddings), Folio's model server (answers, see below) and Folio itself. To stop everything, press **Ctrl+C** in its terminal.

1. Drop your PDFs on **Home**. Each file shows a real count as it moves through uploading, checking, reading (page by page), indexing and finalising, then says **Upload complete** as soon as the PDF is ready to chat (Folio keeps preparing faster answers quietly in the background). As soon as one file is ready, you can start chatting while the others finish. Problems you can fix are explained with a button: **Run OCR** for an image-only scan, **Unlock file** for a password-protected PDF, **Replace file** for a damaged or oversized one. Anything else is retried automatically before Folio asks you to retry. Unlocking stores a readable local copy of the PDF without saving your password.
2. In a chat, use **Using … PDFs** to choose which documents the next question searches. Use **Add PDF** or drop a PDF into the chat to index it in the background. Ask for a summary or a follow-up in the same input.
3. Use **Library** to find, open or remove files and to follow uploads in progress (filter by Ready, In progress or Needs attention). New chats are named automatically from the first question. Reopen, pin, or rename chats in the sidebar. Deleting a chat keeps its PDFs in the Library.

After a PDF is indexed, Folio reads it into the model once, writes and checks its summary, and saves that reading to disk. A first question about that PDF then starts in about 1–3 seconds (the saved reading loads in about 0.2 s). A summary asked for before the background one is ready is written live and shown sentence by sentence. For a new combination of PDFs Folio answers straight away from the most relevant excerpts while it reads the whole set in the background, so follow-up questions use all of it; a reading interrupted by a question continues where it stopped. Answers stream in as they are verified, and every claim carries a page citation that opens the PDF with the whole sentence highlighted.

Saved readings live in `.models/kv-cache` (roughly 0.6 GB for a 10,000-token PDF; the oldest are removed beyond `FOLIO_KV_CACHE_GB`, default 8).

The app accepts up to 10 PDFs per upload, 50 MiB per file, and 500 pages per PDF. English OCR is configured.

## First-time setup on another Mac

Requirements: an Apple-silicon Mac with 16 GB of memory (or a Linux machine with a GPU), about 8 GB of free disk
for models and saved readings, Python 3.14, [Ollama](https://ollama.com/download/mac) (embeddings and the model
download) and llama.cpp's `llama-server` (answers). Recent Ollama builds ship `llama-server`; if `model_server.py`
cannot find it, install it with `brew install llama.cpp` or point `FOLIO_LLAMA_SERVER` at it.

Install [Python 3.14](https://www.python.org/downloads/) and Ollama. Open the Ollama app (it runs in the menu bar), then run these commands in Terminal from the project directory. The downloads total about 6 GB. Internet access is required for the initial dependency and model downloads. The app uses local models thereafter and requires no API keys.

```bash
python3.14 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
HF_HOME=.models/huggingface HF_HUB_DISABLE_TELEMETRY=1 .venv/bin/docling-tools models download \
  --output-dir .models/docling layout tableformer rapidocr --rapidocr-backend-lang onnxruntime:en
HF_HUB_DISABLE_TELEMETRY=1 .venv/bin/python -c "from huggingface_hub import snapshot_download; snapshot_download('cross-encoder/nli-deberta-v3-small', local_dir='.models/nli/nli-deberta-v3-small', allow_patterns=['*.json','*.safetensors','*.model','*.txt'])"
ollama pull qwen3.5:4b-q4_K_M
ollama pull nomic-embed-text
./run.sh
```

The launcher can also use the portable Ollama binary at `.models/ollama-runtime/ollama` with weights in `.models/ollama`. Run the same `pull` commands with that binary if you use the portable setup. The Ollama server downloads into its own configured model directory.

## How the chatbot works

- **Index.** A local Python server queues each PDF for background extraction. Docling handles layout, OCR and tables. Native PDF geometry helps recover list order. The index uses page-bounded passages and local Nomic embeddings.
- **Read once.** Answers come from Qwen 3.5 (4B) running in llama.cpp's `llama-server`, started by `model_server.py` with the weights Ollama downloaded. Folio sends whole PDFs when they fit (about 10,500 tokens) and saves the model's reading of them, so later questions skip re-reading. Embeddings (`nomic-embed-text`) still come from Ollama.
- **Retrieve and answer.** BM25 keyword search and embeddings find relevant passages for larger selections. Recent chat turns help resolve follow-ups. Every sentence is checked before it is shown (numbers and arithmetic, dates, true/false answer keys, negation, names, which PDF it credits, and a small entailment model), re-cited to the excerpt that supports it, or removed.
- **Off-topic questions and small talk.** Greetings, thanks and "what can you do?" get an instant reply. A question that shares no word with the selected PDFs (allowing for typos) and is not close in meaning to any passage, such as "what's the weather today?", is answered at once without the model: Folio says the PDFs don't cover it and points to a Library PDF that might. Questions about the PDF itself ("who is the author?"), questions that refer back to it ("is it expensive?"), follow-ups and non-English questions always go to the model. On the evaluation PDFs no benchmark question was wrongly declined this way, and 63% of 416 off-topic messages were answered instantly (median 23 ms).
- **Save and cite.** SQLite stores PDFs, extracted text and conversations for the session, in a temporary folder that is removed when Folio stops (or in `.local-data/workspaces.sqlite3` with `FOLIO_KEEP_LIBRARY=1`). The browser uses each citation’s file, page, and quote to open and highlight the source.

Folio is a **single-user local app**. Run the application and Ollama on loopback only. Every browser profile on this Mac can access the same Library and chats while the server is running. To start a separate localhost instance, set `PDF_CHATBOT_DATABASE` to its database path and use a separate loopback port.

## Settings

- Tunable settings (chunk size and overlap, retrieval candidates, reranker, prompt budgets, windows) live in `folio_config.py`. Override them in a `folio.toml` file next to it or with `FOLIO_<NAME>` environment variables.
- Vector search uses a FAISS index saved next to the database (`<database>.faiss`), filtered to the PDFs selected in each chat.

## What is in this folder

| Path | Contents |
|---|---|
| `folio_api.py`, `folio_store.py`, `workspace_store.py` | Web server, upload queue, storage (SQLite) |
| `pdf_ingestion.py`, `folio_viewer.py` | PDF checks, extraction, cleaning, OCR; citation highlighting |
| `retrieval.py`, `folio_vectors.py`, `folio_config.py` | Chunking, BM25 + FAISS hybrid search, settings |
| `chatbot.py`, `local_model.py`, `model_server.py`, `nli.py` | Routing, prompts, context building, generation, answer checker |
| `folio_web/` | Browser interface |

Not included (created on first run or downloaded): `.venv/`, `.models/` (about 6 GB of model weights),
`.local-data/` (a saved Library and chats, used only with `FOLIO_KEEP_LIBRARY=1`).
