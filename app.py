"""
PaperChat - a chatbot for research papers (RAG + GLM).

Run:  streamlit run app.py
Keys: put ZAI_API_KEY (and optionally GLM_MODEL, OPENALEX_API_KEY) in .env
"""

import hashlib
import io
import os
import re
import time
import warnings
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

warnings.filterwarnings("ignore")
# Re-read on every rerun (override=True) so edits to .env apply without restarting the app.
load_dotenv(Path(__file__).parent / ".env", override=True)   # ZAI_API_KEY, GLM_MODEL, OPENALEX_API_KEY

from rag.arxiv import search_arxiv
from rag.generator import GLM_MODELS, Answer, ClaudeGenerator, ExtractiveReader, GLMChat
from rag.ingest import chunk_pages, ingest_pdf
from rag.openalex import SORT_OPTIONS, SearchUnavailable, Work, fetch_pdf, search_works
from rag.retriever import HybridRetriever, load_embedder, load_reranker

SAMPLE_PDF = Path(__file__).parent / "samples" / "attention_is_all_you_need.pdf"
ENGINE_GLM = "🤖 GLM chatbot (Z.ai)"
ENGINE_OFFLINE = "📴 Offline extractive QA (free, no key)"
ENGINE_CLAUDE = "🟠 Claude (Anthropic key)"
GENERATIVE = (ENGINE_GLM, ENGINE_CLAUDE)
STREAMING = (ENGINE_GLM,)
MODE_LABELS = {
    "hybrid": "Hybrid (BM25 + embeddings, RRF)",
    "bm25": "BM25 (keyword only)",
    "dense": "Dense (embeddings only)",
}
SUGGESTIONS = [
    "Summarise this paper in simple words",
    "What problem does this paper solve?",
    "What are the main results?",
]

st.set_page_config(page_title="PaperChat", page_icon="💬", layout="wide")


# ---------------------------------------------------------------------------
# Cached model loading - each model is loaded once per server process
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading embedding model...")
def get_embedder():
    return load_embedder()


@st.cache_resource(show_spinner="Loading re-ranker...")
def get_reranker():
    return load_reranker()


@st.cache_resource(show_spinner="Loading extractive QA model...")
def get_reader():
    return ExtractiveReader()


def build_index(docs: list[tuple[str, bytes]]) -> HybridRetriever:
    """Docs are (name, bytes). Names ending in .pdf are parsed as PDFs; anything
    else (e.g. an OpenAlex abstract) is treated as plain UTF-8 text."""
    chunks = []
    for name, data in docs:
        if name.lower().endswith(".pdf"):
            chunks += ingest_pdf(io.BytesIO(data), name, start_id=len(chunks))
        else:
            chunks += chunk_pages([(1, data.decode("utf-8"))], name, start_id=len(chunks))
    retriever = HybridRetriever(get_embedder(), get_reranker())
    retriever.index(chunks)
    return retriever


# ---------------------------------------------------------------------------
# Rendering helpers
# ---------------------------------------------------------------------------
def escape_md(text: str) -> str:
    """Stop PDF text (with $, *, _ ...) being interpreted as Markdown / LaTeX."""
    return re.sub(r"([\\`*_{}\[\]<>()#+!|$~])", r"\\\1", text)


def highlight(passage: str, span: str) -> str:
    """Return the passage as Markdown with `span` highlighted."""
    if span and span in passage:
        before, _, after = passage.partition(span)
        return f"{escape_md(before)}:orange-background[**{escape_md(span)}**]{escape_md(after)}"
    return escape_md(passage)


def render_sources(turn: dict) -> None:
    ans: Answer = turn["answer"]
    pages = sorted({c.page for c, _ in turn["results"]})
    with st.expander(f"📚 Sources: pages {', '.join(map(str, pages))}"):
        for n, (chunk, score) in enumerate(turn["results"], start=1):
            is_src = ans.source_index == n - 1
            st.markdown(f"**[{n}] {escape_md(chunk.source)}, page {chunk.page}**"
                        f"{' · ⭐ answer source' if is_src else ''}")
            st.markdown(highlight(chunk.text, ans.text if is_src and ans.confidence else ""))
            st.divider()
    st.caption(f"⏱️ retrieval {turn['t_retrieve']:.1f}s · answer {turn['t_answer']:.1f}s"
               f"{' · ' + turn['model'] if turn.get('model') else ''}")


def render_answer_body(turn: dict) -> None:
    ans: Answer = turn["answer"]
    if turn["engine"] in GENERATIVE:
        st.markdown(ans.text)
    elif ans.confidence:
        chunk = turn["results"][ans.source_index][0]
        st.markdown(f"**{escape_md(ans.text)}** (page {chunk.page}, confidence {ans.confidence:.0%})")
    else:
        st.info(ans.text)


def render_turn(turn: dict) -> None:
    with st.chat_message("user"):
        st.markdown(escape_md(turn["question"]))
    with st.chat_message("assistant"):
        render_answer_body(turn)
        render_sources(turn)


def stream_glm_answer(events) -> str:
    """Show a 'thinking' indicator while GLM reasons, then stream the answer text."""
    status = st.empty()
    status.markdown("🤔 *Thinking...*")

    def text_chunks():
        for kind, value in events:
            if kind == "text":
                status.empty()
                yield value
            elif kind == "error":
                status.empty()
                yield f"\n\n⚠️ {value}"
        status.empty()

    out = st.write_stream(text_chunks())
    return out if isinstance(out, str) else "".join(map(str, out or []))


# ---------------------------------------------------------------------------
# Sidebar - settings
# ---------------------------------------------------------------------------
with st.sidebar:
    st.header("⚙️ Settings")
    engine = st.radio("Answer engine", [ENGINE_GLM, ENGINE_OFFLINE, ENGINE_CLAUDE], key="engine")
    api_key, glm_model = None, None

    if engine == ENGINE_GLM:
        models = list(GLM_MODELS)
        default_model = os.environ.get("GLM_MODEL", "glm-5.3-flash")
        if default_model not in models:
            models.insert(0, default_model)
        glm_model = st.selectbox("GLM model", models, index=models.index(default_model),
                                 format_func=lambda m: GLM_MODELS.get(m, m))
        if os.environ.get("ZAI_API_KEY"):
            st.success("✅ Z.ai key loaded from .env")
        else:
            st.warning("No Z.ai key found. Add ZAI_API_KEY to the .env file and restart, "
                       "or paste a key below for this session.")
            api_key = st.text_input("Z.ai API key", type="password") or None
        st.caption("⚠️ Retrieved passages are sent to Z.ai's servers. "
                   "Use only with public papers, not confidential documents.")
    elif engine == ENGINE_CLAUDE:
        api_key = st.text_input(
            "Anthropic API key", type="password",
            help="Kept only in this browser session. Or set ANTHROPIC_API_KEY.",
        ) or None

    with st.expander("🔎 Retrieval settings"):
        mode = st.selectbox("Retrieval method", list(MODE_LABELS), format_func=MODE_LABELS.get)
        rerank = st.toggle("Cross-encoder re-ranking", value=True,
                           help="Re-scores the top 20 candidates. Slower, more accurate.")
        k = st.slider("Passages per answer (top-k)", 1, 10, 5)

    with st.expander("🔑 OpenAlex API key (optional)"):
        if os.environ.get("OPENALEX_API_KEY"):
            st.caption("✅ Loaded from .env")
        openalex_key = st.text_input(
            "OpenAlex API key", type="password", label_visibility="collapsed",
            help="Without a key, searches share a small free daily budget per IP address.",
        ) or None

    st.divider()
    if st.button("🗑️ New chat", use_container_width=True):
        st.session_state.history = []
    st.caption("**Pipeline:** PDF → chunks → BM25 + MiniLM embeddings → RRF fusion → "
               "cross-encoder re-rank → GLM chatbot with citations.")


# ---------------------------------------------------------------------------
# Document selection
# ---------------------------------------------------------------------------
def openalex_panel() -> list[tuple[str, bytes]]:
    """Search OpenAlex, let the user pick a paper, and load its PDF (or abstract)."""
    with st.form("openalex_search"):
        query = st.text_input("Search 250M+ papers on OpenAlex (falls back to arXiv if busy)",
                              placeholder="e.g. microplastics",
                              key="oa_query")
        c1, c2, c3 = st.columns(3)
        sort = c1.selectbox("Sort by", list(SORT_OPTIONS), key="oa_sort")
        this_year = time.localtime().tm_year
        from_year = c2.selectbox("Published from", [None, *range(this_year, 1949, -1)],
                                 format_func=lambda y: "Any year" if y is None else str(y),
                                 key="oa_year")
        oa_only = c3.checkbox("Open access only (has PDF)", value=True)
        submitted = st.form_submit_button("🔍 Search")
    if submitted and query.strip():
        st.session_state.oa_notice = None
        try:
            with st.spinner("Searching OpenAlex..."):
                st.session_state.oa_results = search_works(
                    query.strip(), n=10, open_access_only=oa_only,
                    api_key=openalex_key or os.environ.get("OPENALEX_API_KEY"),
                    from_year=from_year, sort=sort)
        except SearchUnavailable as e:
            # OpenAlex overloaded / paused / out of quota -> fall back to arXiv.
            try:
                with st.spinner("OpenAlex is busy - searching arXiv instead..."):
                    st.session_state.oa_results = search_arxiv(query.strip(), n=10)
                st.session_state.oa_notice = (
                    f"{e} Showing results from **arXiv** instead. "
                    "For reliable OpenAlex access, add a free API key in the sidebar.")
            except SearchUnavailable as e2:
                st.error(f"{e} The arXiv fallback also failed: {e2}")
                st.session_state.oa_results = []
        except ValueError as e:   # bad request, e.g. unusual characters in the query
            st.error(f"{e} Try simpler keywords.")
            st.session_state.oa_results = []
        except Exception as e:
            st.error(f"OpenAlex search failed: {e}")
            st.session_state.oa_results = []

    if st.session_state.get("oa_notice"):
        st.warning(st.session_state.oa_notice)

    results: list[Work] = st.session_state.get("oa_results", [])
    if not results:
        if "oa_results" in st.session_state:
            st.warning("No papers found. Try different keywords.")
        return st.session_state.get("oa_doc", [])

    labels = [
        f"{w.title} · {w.short_authors} ({w.year})"
        f"{f' · {w.citations:,} citations' if w.citations is not None else ' · arXiv'}"
        f"{' · 📄 PDF' if w.pdf_url else ' · abstract only' if w.abstract else ''}"
        for w in results
    ]
    idx = st.radio("Results", range(len(results)),
                   format_func=labels.__getitem__, key="oa_pick")
    work = results[idx]
    links = " · ".join(f"[{name}]({url})" for name, url in
                       [("DOI", work.doi), ("Publisher page", work.landing_url),
                        ("PDF", work.pdf_url)] if url)
    if links:
        st.caption(links)

    if st.button("📥 Load this paper", type="primary"):
        with st.spinner("Downloading the open-access PDF..."):
            pdf = fetch_pdf(work)
        if pdf:
            st.session_state.oa_doc = [(work.safe_filename, pdf)]
        elif work.abstract:
            st.warning("No downloadable PDF for this paper, so only its abstract will be indexed.")
            st.session_state.oa_doc = [(work.safe_filename[:-4] + " (abstract).txt",
                                        f"{work.title}. {work.abstract}".encode("utf-8"))]
        else:
            st.error("This paper has neither a downloadable PDF nor an abstract. Pick another one.")
    return st.session_state.get("oa_doc", [])


st.title("💬 PaperChat")
st.caption("Chat with research papers. Answers are generated by an LLM from the paper's own text, with page citations.")

with st.expander("📂 Choose a paper", expanded="index_key" not in st.session_state):
    source = st.radio("Document source", ["🔍 Search OpenAlex", "📤 Upload PDF", "📄 Sample paper"],
                      horizontal=True, index=2, key="source")
    if source == "📤 Upload PDF":
        uploads = st.file_uploader("Upload PDF(s)", type="pdf", accept_multiple_files=True)
        docs = [(f.name, f.getvalue()) for f in uploads or []]
    elif source == "🔍 Search OpenAlex":
        docs = openalex_panel()
    else:
        docs = [(SAMPLE_PDF.name, SAMPLE_PDF.read_bytes())] if SAMPLE_PDF.exists() else []

if not docs:
    st.info("Choose a paper above to start chatting.")
    st.stop()

# Re-index only when the set of documents changes.
index_key = hashlib.sha256(b"".join(name.encode() + data for name, data in docs)).hexdigest()
if st.session_state.get("index_key") != index_key:
    with st.spinner("Reading and indexing the paper..."):
        try:
            st.session_state.retriever = build_index(docs)
        except Exception as e:  # e.g. scanned PDF with no text layer
            st.error(f"Could not index the document: {e}")
            st.stop()
    st.session_state.index_key = index_key
    st.session_state.history = []

retriever: HybridRetriever = st.session_state.retriever
chunks = retriever.chunks
doc_names = ", ".join(name for name, _ in docs)
st.caption(f"📄 **{escape_md(doc_names)}** · "
           f"{len({(c.source, c.page) for c in chunks})} pages · {len(chunks)} chunks indexed")


# ---------------------------------------------------------------------------
# Chat
# ---------------------------------------------------------------------------
history: list[dict] = st.session_state.setdefault("history", [])

if not history:
    with st.chat_message("assistant"):
        st.markdown(f"Hi! 👋 I've read **{escape_md(doc_names)}**. "
                    "Ask me anything about it: methods, results, definitions, or a simple summary.")
        cols = st.columns(len(SUGGESTIONS))
        for col, text in zip(cols, SUGGESTIONS):
            if col.button(text, use_container_width=True):
                st.session_state.pending_question = text

for turn in history:
    render_turn(turn)

question = st.chat_input("Message PaperChat...") or st.session_state.pop("pending_question", None)
if question:
    with st.chat_message("user"):
        st.markdown(escape_md(question))

    # Short follow-ups ("explain that more simply") carry little meaning on their own,
    # so the previous question is added to the search query.
    search_query = question
    if history and len(question.split()) <= 8:
        search_query = f"{history[-1]['question']} {question}"

    t0 = time.perf_counter()
    results = retriever.search(search_query, k=k, mode=mode, rerank=rerank)
    t1 = time.perf_counter()

    with st.chat_message("assistant"):
        model_label = None
        if engine in STREAMING:
            try:
                bot = GLMChat(api_key, glm_model)
                model_label = bot.model
                past = [(t["question"], t["answer"].text) for t in history
                        if t["engine"] in GENERATIVE and t.get("ok")]
                text = stream_glm_answer(bot.stream(question, results, past))
            except ValueError as e:   # missing key or model
                text = (f"⚠️ {e} Add `ZAI_API_KEY=...` to the `.env` file and refresh, "
                        "or fill it in the sidebar.")
                st.markdown(text)
            answer = Answer(text)
        elif engine == ENGINE_CLAUDE:
            with st.spinner("Thinking..."):
                try:
                    answer = ClaudeGenerator(api_key).answer(question, results)
                except Exception:
                    answer = Answer("⚠️ Claude needs an API key: enter it in the sidebar "
                                    "(or set ANTHROPIC_API_KEY).")
            st.markdown(answer.text)
        else:
            with st.spinner("Finding the answer..."):
                answer = get_reader().answer(question, results)
        t2 = time.perf_counter()

        turn = dict(question=question, answer=answer, results=results, engine=engine,
                    t_retrieve=t1 - t0, t_answer=t2 - t1, model=model_label,
                    ok=bool(answer.text) and not answer.text.lstrip().startswith("⚠️")
                    and "\n\n⚠️" not in answer.text)
        if engine == ENGINE_OFFLINE:
            render_answer_body(turn)
        render_sources(turn)
    history.append(turn)
