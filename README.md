# Digital Twin

A **personal RAG (retrieval-augmented generation)** assistant: **Yaqub’s digital twin** speaks in the first person to visitors, grounded in markdown you keep under `knowledge_base/` (resume, education, contacts, etc.). The app **does not index** the `knowledge_base/boldlinks/` folder, so scraped company-site pages are excluded from retrieval (use **Refresh my notes index** after upgrading so `vector_db/` drops old chunks).

## What it does

1. **Ingests** `**/*.md` under `knowledge_base/` **except** any file under a `boldlinks` folder, splits into overlapping chunks, and embeds with [sentence-transformers/all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) (local, no API key).
2. **Stores** vectors in a persistent [Chroma](https://www.trychroma.com/) database in `vector_db/`.
3. On each question it **rewrites the query** for better retrieval, **fetches** the top *k* chunks, and sends them as context to a **chat model via [OpenRouter](https://openrouter.ai/)** (OpenAI-compatible API).
4. Serves a **Gradio** chat UI for the outside world: streaming replies, sidebar profile, quick questions, and **Refresh my notes index** when you change markdown.

```mermaid
flowchart LR
  MD[knowledge_base/*.md] --> Split[Chunk + embed]
  Split --> Chroma[(vector_db)]
  Q[User question] --> Rewrite[Query rewrite]
  Rewrite --> Retrieve[Top-k search]
  Chroma --> Retrieve
  Retrieve --> LLM[OpenRouter chat]
  LLM --> UI[Gradio UI]
```

## Requirements

- **Python 3.10+** (3.12 is fine).
- An **[OpenRouter](https://openrouter.ai/) API key** for the chat model.

## Setup

### 1. Virtual environment (recommended)

```powershell
cd path\to\digital_twin
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

On macOS/Linux:

```bash
cd path/to/digital_twin
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Environment variables

Create a `.env` file in the project root (same folder as `app.py`):

| Variable | Required | Description |
|----------|----------|-------------|
| `OPENROUTER_API_KEY` | **Yes** | Your OpenRouter API key. |
| `OPENROUTER_MODEL` | No | Model id, default `openai/gpt-4o-mini`. See [OpenRouter models](https://openrouter.ai/models). |
| `OPENROUTER_BASE_URL` | No | Default `https://openrouter.ai/api/v1`. |
| `OPENROUTER_HTTP_REFERER` | No | Optional site URL for OpenRouter rankings. |
| `OPENROUTER_APP_TITLE` | No | Optional app title (default includes display name + “digital twin”). |
| `GRADIO_SERVER_NAME` | No | Default `127.0.0.1`. Use `0.0.0.0` to listen on all interfaces (LAN). |
| `GRADIO_SERVER_PORT` | No | Default `7860`. |
| `PROFILE_IMAGE` | No | Path to a profile photo; default `assets/profile.png` next to `app.py`. |
| `TWIN_DISPLAY_NAME` | No | Full name shown in the UI (default `Yaqub Raheem`). |
| `TWIN_TAGLINE` | No | One-line role / location under the name. |
| `TWIN_PROFILE_BLURB` | No | Short bio in the sidebar. |
| `TWIN_GREETING` | No | First assistant message (optional override). |
| `RETRIEVAL_K` | No | Chunks to retrieve, default `10` (max `20`). |
| `ANSWER_TEMPERATURE` | No | Chat temperature, default `0`. |

Example `.env`:

```env
OPENROUTER_API_KEY=sk-or-v1-...
OPENROUTER_MODEL=openai/gpt-4o-mini
```

## How to start

From the project root, with the venv activated:

```powershell
python app.py
```

Open **http://127.0.0.1:7860** (or **http://localhost:7860**). Do not use `http://0.0.0.0:7860` in the browser: `0.0.0.0` is only for “listen on all interfaces,” not a valid address to connect to, and you will see errors like `connection refused`.

By default the server binds to **127.0.0.1** (this machine only). To allow other devices on your LAN, set `GRADIO_SERVER_NAME=0.0.0.0` and open `http://<your-computer-ip>:7860` from those devices. Optional: `GRADIO_SERVER_PORT` (default `7860`).

### First run notes

- The **embedding model** downloads on first use (can take a minute).
- If `vector_db/` is missing or empty, the app **builds the index** from `knowledge_base/` automatically.
- **Auto-sync:** The app fingerprints every indexed `.md` path (plus modification time and size). When that changes, the next chat message triggers a **full re-embed** (you may wait briefly while Chroma rebuilds). You can still use **Refresh my notes index** to force a rebuild anytime.

## Project layout

| Path | Role |
|------|------|
| `app.py` | Main entry: RAG pipeline + Gradio UI. |
| `requirements.txt` | Python dependencies. |
| `knowledge_base/` | Your `.md` sources (any subfolders). |
| `assets/profile.png` | Optional portrait for the sidebar (oval crop in the UI). Override path with env `PROFILE_IMAGE`. |
| `vector_db/` | Chroma persistence (generated). Includes `.knowledge_base.sha256` so the app knows when `.md` files changed. |
| `notebooks/personal_rag.ipynb` | Original notebook-style walkthrough of the same ideas. |

## License / privacy

You own the content in `knowledge_base/`. Chat requests go to **OpenRouter** (and the provider behind the model you choose). Embeddings run **locally** unless you change the code.
