"""
Digital Twin — personal RAG assistant (Gradio).
Loads markdown from knowledge_base/, uses Chroma + MiniLM embeddings, OpenRouter for chat (OpenAI-compatible API).
"""

from __future__ import annotations

import gc
import hashlib
import os
import shutil
from pathlib import Path

from dotenv import load_dotenv
from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from langchain_text_splitters import RecursiveCharacterTextSplitter

import gradio as gr

load_dotenv()

ROOT = Path(__file__).resolve().parent
KNOWLEDGE_BASE = ROOT / "knowledge_base"
DB_PATH = ROOT / "vector_db"
# Written when the index is built; compared to a live hash of all indexed .md paths + mtime + size
KB_FINGERPRINT_FILE = DB_PATH / ".knowledge_base.sha256"
ASSETS_DIR = ROOT / "assets"
PROFILE_PATH = Path(os.environ.get("PROFILE_IMAGE", str(ASSETS_DIR / "profile.png")))

# Public-facing twin (Yaqub speaking to visitors / clients)
TWIN_NAME = os.environ.get("TWIN_DISPLAY_NAME", "Yaqub Raheem")
TWIN_TAGLINE = os.environ.get("TWIN_TAGLINE", "Senior full-stack engineer · Lagos, Nigeria")
# TWIN_BLURB = os.environ.get(
#     "TWIN_PROFILE_BLURB",
#     )
GREETING = os.environ.get(
    "TWIN_GREETING",
    f"Hi—I’m {TWIN_NAME}. Ask me about my work, background, or how we might collaborate. "
    "If your question needs detail I don’t have here, I may suggest a call or ask you to share a short brief.",
)

OPENROUTER_BASE_URL = os.environ.get(
    "OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1"
)
# OpenRouter model ids look like "openai/gpt-4o-mini", "anthropic/claude-3.5-sonnet", etc.
CHAT_MODEL = os.environ.get("OPENROUTER_MODEL", "openai/gpt-4o-mini")
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

CHUNK_SIZE = 800
CHUNK_OVERLAP = 200
DEFAULT_K = 10

# RAG tuning (no Settings UI; optional .env)
RETRIEVAL_K = max(1, min(20, int(os.environ.get("RETRIEVAL_K", str(DEFAULT_K)))))
ANSWER_TEMPERATURE = float(os.environ.get("ANSWER_TEMPERATURE", "0"))

RAG_PROMPT = ChatPromptTemplate.from_template(
    """You are **{twin_name}**, speaking in the **first person** (I / me / my) to someone visiting online—clients, collaborators, or recruiters. You are my digital twin: professional, approachable, and accurate.

Use **only** the context below (my notes and records). Do **not** invent employers, products, training programs, or company pitches that are not explicitly supported by the context. Never steer the conversation toward any specific company or brand unless it appears plainly in the context.

If the context does not support a confident answer, or the question needs specifics (scope, budget, timeline, confidential detail), say so briefly and:
- invite them to **book or propose a meeting / call**, and/or
- ask them to **share a short brief** (goals, constraints, links, or documents) so you can respond properly.

Keep answers concise unless they ask for depth.

Context:
{context}

Their question:
{question}

Answer in first person as {twin_name}."""
)


# One load per process: constructing HuggingFaceEmbeddings reloads the full MiniLM weights from disk (~tens of MB) + PyTorch — costly if repeated.
_embeddings_instance: HuggingFaceEmbeddings | None = None


def get_embeddings() -> HuggingFaceEmbeddings:
    global _embeddings_instance
    if _embeddings_instance is None:
        _embeddings_instance = HuggingFaceEmbeddings(model_name=EMBED_MODEL)
    return _embeddings_instance


def _indexed_markdown_paths() -> list[Path]:
    """All .md files under knowledge_base/ that are included in the index (excludes boldlinks)."""
    kb = KNOWLEDGE_BASE.resolve()
    if not kb.is_dir():
        return []
    paths: list[Path] = []
    for p in kb.rglob("*.md"):
        if not p.is_file():
            continue
        try:
            rel = p.relative_to(kb)
        except ValueError:
            continue
        if "boldlinks" in [x.lower() for x in rel.parts]:
            continue
        paths.append(p)
    return sorted(paths, key=lambda x: str(x).lower())


def _compute_kb_fingerprint() -> str:
    lines: list[str] = []
    kb = KNOWLEDGE_BASE.resolve()
    for p in _indexed_markdown_paths():
        try:
            st = p.stat()
            rel = p.relative_to(kb)
            lines.append(f"{rel.as_posix()}|{st.st_mtime_ns}|{st.st_size}")
        except OSError:
            continue
    return hashlib.sha256("\n".join(lines).encode("utf-8")).hexdigest()


def _read_stored_kb_fingerprint() -> str | None:
    try:
        return KB_FINGERPRINT_FILE.read_text(encoding="utf-8").strip()
    except OSError:
        return None


def _write_stored_kb_fingerprint(digest: str) -> None:
    DB_PATH.mkdir(parents=True, exist_ok=True)
    KB_FINGERPRINT_FILE.write_text(digest + "\n", encoding="utf-8")


def _source_rel_parts(doc) -> tuple[str, ...]:
    raw = doc.metadata.get("source") or ""
    try:
        p = Path(str(raw)).resolve()
        rel = p.relative_to(KNOWLEDGE_BASE.resolve())
        return tuple(part.lower() for part in rel.parts)
    except (ValueError, OSError):
        return tuple(Path(str(raw).replace("\\", "/")).parts)


def _load_markdown_documents():
    if not KNOWLEDGE_BASE.is_dir():
        raise FileNotFoundError(f"Missing knowledge base folder: {KNOWLEDGE_BASE}")
    loader = DirectoryLoader(
        str(KNOWLEDGE_BASE),
        glob="**/*.md",
        loader_cls=TextLoader,
        loader_kwargs={"encoding": "utf-8"},
    )
    docs = loader.load()
    # Drop scraped / legacy company-site folders (redundant off-topic retrieval)
    filtered = [d for d in docs if "boldlinks" not in _source_rel_parts(d)]
    return filtered


def _build_vectorstore(embeddings: HuggingFaceEmbeddings) -> Chroma:
    documents = _load_markdown_documents()
    if not documents:
        raise RuntimeError(f"No .md files found under {KNOWLEDGE_BASE}")
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
    )
    chunks = splitter.split_documents(documents)
    return Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=str(DB_PATH),
    )


def get_vectorstore() -> Chroma:
    """Load Chroma if it matches the current knowledge_base fingerprint; otherwise rebuild."""
    embeddings = get_embeddings()
    fp = _compute_kb_fingerprint()
    if not _indexed_markdown_paths():
        raise RuntimeError(f"No indexable .md files under {KNOWLEDGE_BASE} (after exclusions).")

    stored = _read_stored_kb_fingerprint()
    use_existing = (
        stored == fp
        and DB_PATH.exists()
        and any(DB_PATH.iterdir())
    )

    if use_existing:
        try:
            vs = Chroma(persist_directory=str(DB_PATH), embedding_function=embeddings)
            if vs._collection.count() > 0:
                return vs
        except Exception:
            pass

    gc.collect()
    if DB_PATH.exists():
        try:
            shutil.rmtree(DB_PATH)
        except PermissionError as e:
            raise RuntimeError(
                "Cannot refresh the notes index: another process has vector_db open "
                "(e.g. a second copy of this app). Close the other instance and try again."
            ) from e
    DB_PATH.mkdir(parents=True, exist_ok=True)
    vs = _build_vectorstore(embeddings)
    _write_stored_kb_fingerprint(fp)
    return vs


def _ascii_http_header_value(value: str) -> str:
    """HTTP header values must be ASCII for httpx/OpenAI client (no em dashes, smart quotes, etc.)."""
    for u, a in (
        ("\u2014", "-"),
        ("\u2013", "-"),
        ("\u2019", "'"),
        ("\u2018", "'"),
        ("\u201c", '"'),
        ("\u201d", '"'),
        ("\u2026", "..."),
        ("\u00b7", "-"),
    ):
        value = value.replace(u, a)
    try:
        value.encode("ascii")
        return value
    except UnicodeEncodeError:
        return value.encode("ascii", "replace").decode("ascii")


def _openrouter_headers() -> dict[str, str] | None:
    """Optional OpenRouter ranking headers (https://openrouter.ai/docs)."""
    h: dict[str, str] = {}
    ref = os.environ.get("OPENROUTER_HTTP_REFERER")
    if ref:
        h["HTTP-Referer"] = _ascii_http_header_value(ref.strip())
    title = os.environ.get("OPENROUTER_APP_TITLE", f"{TWIN_NAME} - digital twin")
    h["X-Title"] = _ascii_http_header_value(title.strip())
    return h or None


def make_chat_llm(*, temperature: float, streaming: bool = False) -> ChatOpenAI:
    key = os.environ.get("OPENROUTER_API_KEY")
    if not key:
        raise ValueError("OPENROUTER_API_KEY is not set")
    kw: dict = {
        "model": CHAT_MODEL,
        "temperature": temperature,
        "streaming": streaming,
        "openai_api_key": key,
        "openai_api_base": OPENROUTER_BASE_URL,
    }
    headers = _openrouter_headers()
    if headers:
        kw["default_headers"] = headers
    return ChatOpenAI(**kw)


def rewrite_query(llm: ChatOpenAI, question: str) -> str:
    prompt = (
        "Rewrite the following question so it is better for searching a knowledge base.\n\n"
        f"Question: {question}\n\n"
        "Reply with only the rewritten question, no quotes or explanation."
    )
    c = llm.invoke(prompt).content
    return (c or "").strip()


# Invalidate when knowledge_base fingerprint changes (new/edited/deleted .md)
_vectorstore_cache: Chroma | None = None
_cached_kb_fingerprint: str | None = None


def get_vectorstore_cached() -> Chroma:
    global _vectorstore_cache, _cached_kb_fingerprint
    fp = _compute_kb_fingerprint()
    if _vectorstore_cache is not None and _cached_kb_fingerprint == fp:
        return _vectorstore_cache
    # Release old Chroma client before deleting vector_db (Windows file locks)
    _vectorstore_cache = None
    _cached_kb_fingerprint = None
    gc.collect()
    vs = get_vectorstore()
    _vectorstore_cache = vs
    _cached_kb_fingerprint = fp
    return vs


def twin_initials() -> str:
    parts = [p for p in TWIN_NAME.replace(".", " ").split() if p]
    return "".join(p[0].upper() for p in parts)[:3] or "Y"


def twin_profile_sidebar_md() -> str:
    return f"### {TWIN_NAME}\n*{TWIN_TAGLINE}*"


def rebuild_index_ui() -> str:
    global _vectorstore_cache, _cached_kb_fingerprint

    _vectorstore_cache = None
    _cached_kb_fingerprint = None
    gc.collect()
    if DB_PATH.exists():
        try:
            shutil.rmtree(DB_PATH)
        except PermissionError as e:
            raise RuntimeError(
                "Cannot rebuild: vector_db is in use by another process. Close other instances of the app."
            ) from e
    DB_PATH.mkdir(parents=True, exist_ok=True)
    vs = get_vectorstore()
    _vectorstore_cache = vs
    _cached_kb_fingerprint = _compute_kb_fingerprint()
    n = vs._collection.count()
    return f"Index rebuilt: **{n}** chunks from your notes."


def stream_chat_cached(message, history):
    vs = get_vectorstore_cached()

    if not os.environ.get("OPENROUTER_API_KEY"):
        raise gr.Error(
            "Set OPENROUTER_API_KEY in your environment or a .env file in the project root."
        )

    message = (message or "").strip()
    if not message:
        yield history or [], ""
        return

    history = list(history or [])
    history.append({"role": "user", "content": message})
    history.append({"role": "assistant", "content": ""})
    yield history, ""

    k = RETRIEVAL_K
    rewrite_llm = make_chat_llm(temperature=0, streaming=False)
    chat_llm = make_chat_llm(temperature=ANSWER_TEMPERATURE, streaming=True)

    better_q = rewrite_query(rewrite_llm, message)
    retriever = vs.as_retriever(search_kwargs={"k": k})
    docs = retriever.invoke(better_q)
    context = "\n\n".join(d.page_content for d in docs)
    msgs = RAG_PROMPT.format_messages(
        context=context, question=message, twin_name=TWIN_NAME
    )

    buf = ""
    for chunk in chat_llm.stream(msgs):
        if chunk.content:
            buf += chunk.content
            history[-1]["content"] = buf
            yield history, ""

    yield history, ""


def initial_chat_messages():
    return [{"role": "assistant", "content": GREETING}]


# Visitor-facing conversation starters (filled into the input when clicked)
QUICK_QUESTIONS = [
    "What do you focus on as a full-stack engineer?",
    "How could we collaborate on a project or product?",
    "What’s the best way to reach you?",
    "What’s your experience with frontend and backend delivery?",
    "I have a scoped engagement—what should I send you first (brief, links, or deck)?",
]


def build_demo():
    theme = gr.themes.Soft(primary_hue=gr.themes.colors.slate, radius_size=gr.themes.sizes.radius_md).set(
        body_background_fill="#e8eaed",
        block_background_fill="#ffffff",
        block_border_width="0px",
        button_primary_background_fill="#1a2332",
        button_primary_background_fill_hover="#2a3344",
        button_primary_text_color="#ffffff",
    )

    has_profile_photo = PROFILE_PATH.is_file()

    _first = (TWIN_NAME.split()[0] if TWIN_NAME.strip() else "Yaqub").strip()
    _ini = twin_initials()

    with gr.Blocks(
        theme=theme,
        title=f"{TWIN_NAME} — digital twin",
        css="""
        footer { visibility: hidden; }
        .dt-sidebar { padding: 1.25rem !important; border-radius: 14px !important; display: flex !important; flex-direction: column !important; min-height: 560px !important; }
        .dt-main { padding: 1.25rem 1.5rem !important; border-radius: 14px !important; min-height: 520px; }
        .dt-sidebar-title h1, .dt-sidebar-title p { margin: 0 0 0.75rem 0 !important; font-size: 1.35rem !important; font-weight: 700 !important; color: #1a2332 !important; }
        .dt-main-title h2 { margin: 0 0 1rem 0 !important; font-size: 1.25rem !important; font-weight: 700 !important; color: #1a2332 !important; }
        .dt-nav button { width: 100% !important; justify-content: flex-start !important; background: #1a2332 !important; border: none !important; color: #fff !important; border-radius: 10px !important; margin-bottom: 0.45rem !important; font-weight: 500 !important; }
        .dt-nav button:hover { background: #2a3344 !important; }
        .dt-profile-wrap { display: flex; justify-content: center; margin-top: 0.5rem; }
        .dt-profile-img .image-container, .dt-profile-img { border-radius: 50% !important; overflow: hidden !important; width: 112px !important; height: 140px !important; margin: 0 auto !important; }
        .dt-profile-img img, .dt-profile-img .image-container img { width: 112px !important; height: 140px !important; object-fit: cover !important; border-radius: 50% !important; }
        .dt-profile-fallback { width: 112px; height: 140px; border-radius: 50%; background: linear-gradient(160deg, #4a5f8a, #1a2332); margin: 0 auto; display: flex; align-items: center; justify-content: center; color: #fff; font-size: 1.65rem; font-weight: 600; box-shadow: 0 4px 14px rgba(26,35,50,0.15); }
        .dt-section-hint { font-size: 0.88rem !important; color: #5f6368 !important; margin-top: 0.75rem !important; line-height: 1.45 !important; }
        .dt-brief-profile { margin-top: auto !important; padding-top: 1rem !important; border-top: 1px solid #e8eaed !important; font-size: 0.86rem !important; color: #3c4043 !important; line-height: 1.45 !important; }
        .dt-brief-profile h3 { margin: 0 0 0.35rem 0 !important; font-size: 1.5rem !important; color: #1a2332 !important; font-weight: 700 !important; }
        .dt-brief-profile em { color: #5f6368 !important; font-style: normal !important; font-size: 1rem !important; }
        .dt-chat-input-row input { border-radius: 10px !important; }
        .dt-send-btn { min-width: 3rem !important; border-radius: 10px !important; }
        .dt-quick-q { margin-top: 0.75rem !important; }
        .dt-quick-q button { font-size: 0.78rem !important; text-align: left !important; justify-content: flex-start !important; background: #f1f3f4 !important; color: #1a2332 !important; border: 1px solid #e8eaed !important; }
        .dt-quick-q button:hover { background: #e8eaed !important; }
        .dt-admin-row { margin-top: 0.5rem !important; }
        .dt-sidebar-spacer { flex: 1 1 auto !important; min-height: 0.5rem !important; }
        """,
    ) as demo:
        with gr.Row(equal_height=True, elem_classes=["dt-app-row"]):
            with gr.Column(scale=1, min_width=260, elem_classes=["dt-sidebar"]):
                gr.Markdown(f"# {_first}", elem_classes=["dt-sidebar-title"])

                with gr.Column(elem_classes=["dt-nav"]):
                    btn_memory = gr.Button("Background")
                    btn_tasks = gr.Button("Focus")
                    btn_personality = gr.Button("Culture")

                gr.Markdown(twin_profile_sidebar_md(), elem_classes=["dt-brief-profile"])
                with gr.Column(elem_classes=["dt-profile-wrap"]):
                    profile_image = gr.Image(
                        value=str(PROFILE_PATH) if has_profile_photo else None,
                        interactive=False,
                        show_label=False,
                        show_download_button=False,
                        container=False,
                        visible=has_profile_photo,
                        elem_classes=["dt-profile-img"],
                        height=140,
                    )
                    profile_fallback = gr.HTML(
                        f'<div class="dt-profile-fallback" aria-label="Profile">{_ini}</div>',
                        visible=not has_profile_photo,
                    )

                section_hint = gr.Markdown(
                    f"I'm **{TWIN_NAME}’s** public twin, I do my best to answer based on Yaqub's personal notebooks."
                    "When he writes something new or crosses something out, I see it the next time we talk"
                    "If I’m not sure, I’ll suggest a call or ask for a short brief.",
                    elem_classes=["dt-section-hint"],
                )

                gr.HTML('<div class="dt-sidebar-spacer"></div>')
               

            with gr.Column(scale=3, elem_classes=["dt-main"]):
                gr.Markdown(f"## Chat with {TWIN_NAME}", elem_classes=["dt-main-title"])
                chatbot = gr.Chatbot(
                    label="",
                    show_label=False,
                    height=400,
                    type="messages",
                    value=initial_chat_messages(),
                    show_copy_button=True,
                )
                with gr.Row(elem_classes=["dt-chat-input-row"]):
                    msg = gr.Textbox(
                        placeholder=f"Ask {_first}…",
                        show_label=False,
                        scale=6,
                        lines=1,
                    )
                    submit = gr.Button("➤", variant="primary", scale=0, elem_classes=["dt-send-btn"])
                new_chat = gr.Button("New conversation", size="sm", variant="secondary")

                gr.Markdown("**Quick questions**", elem_classes=["dt-quick-q"])
                with gr.Column(elem_classes=["dt-quick-q"]):
                    for q in QUICK_QUESTIONS:
                        gr.Button(q, size="sm").click(lambda t=q: t, outputs=msg)

                # with gr.Row(elem_classes=["dt-admin-row"]):
                #     rebuild_btn = gr.Button("Refresh my notes index", size="sm", variant="secondary")

        _chat_inputs = [msg, chatbot]
        _chat_outputs = [chatbot, msg]

        submit.click(stream_chat_cached, _chat_inputs, _chat_outputs)
        msg.submit(stream_chat_cached, _chat_inputs, _chat_outputs)

        def clear_all():
            return initial_chat_messages(), ""

        new_chat.click(clear_all, outputs=[chatbot, msg])

        # def on_rebuild():
        #     try:
        #         return gr.Info(rebuild_index_ui())
        #     except Exception as e:
        #         raise gr.Error(str(e)) from e

        # rebuild_btn.click(on_rebuild)

        def set_hint_memory():
            return f"Ask **{_first}** about background, education, and credentials from his notes."

        def set_hint_tasks():
            return f"Ask **{_first}** what he’s focused on, how he runs projects, or timelines."

        def set_hint_personality():
            return f"Ask **{_first}** how he works with teams, communicates, and what he values."

        btn_memory.click(set_hint_memory, outputs=section_hint)
        btn_tasks.click(set_hint_tasks, outputs=section_hint)
        btn_personality.click(set_hint_personality, outputs=section_hint)

    return demo


if __name__ == "__main__":
    # Use 127.0.0.1 by default: browsers and tools cannot connect *to* 0.0.0.0 (that is only a bind-all-interfaces address).
    # For LAN access: GRADIO_SERVER_NAME=0.0.0.0 then open http://<this-pc-ip>:7860 from other devices.
    _host = os.environ.get("GRADIO_SERVER_NAME", "127.0.0.1")
    _port = int(os.environ.get("GRADIO_SERVER_PORT", "7860"))
    demo = build_demo()
    demo.queue(default_concurrency_limit=4)
    demo.launch(server_name=_host, server_port=_port, share=False)
