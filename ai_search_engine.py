"""
Sofain Search - AI Search Engine
A semantic search engine: crawl a website, index it, then search by meaning.
"""

import html
import re
import time
import uuid
from urllib.parse import urldefrag, urljoin, urlparse

import chromadb
import requests
import streamlit as st
from bs4 import BeautifulSoup
from sentence_transformers import SentenceTransformer

# ==========================================
# Page setup
# ==========================================
st.set_page_config(
    page_title="Sofain Search",
    page_icon="🔍",
    layout="centered",
    initial_sidebar_state="collapsed",
)

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/124.0 Safari/537.36"
    )
}

# ==========================================
# Styling: clean search-engine look, no Streamlit chrome
# ==========================================
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Roboto:wght@400;500;700&display=swap');

    /* Hide every piece of Streamlit's own UI */
    header[data-testid="stHeader"],
    [data-testid="stToolbar"],
    [data-testid="stDecoration"],
    [data-testid="stStatusWidget"],
    [data-testid="stSidebar"],
    [data-testid="stSidebarCollapsedControl"],
    [data-testid="stAppDeployButton"],
    [data-testid="manage-app-button"],
    .stDeployButton,
    #MainMenu,
    footer,
    div[class*="viewerBadge"],
    div[class*="styles_viewerBadge"] {
        display: none !important;
        visibility: hidden !important;
    }

    .stApp { background: #ffffff; }
    .block-container {
        max-width: 880px;
        padding-top: 3.2rem;
        padding-bottom: 2rem;
    }
    html, body, [class*="css"] {
        font-family: 'Roboto', Arial, sans-serif;
        color: #202124;
    }

    /* Logo */
    .logo {
        text-align: center;
        font-size: 76px;
        font-weight: 500;
        letter-spacing: -3px;
        line-height: 1.05;
        margin: 1.2rem 0 0.2rem 0;
        user-select: none;
    }
    .logo .b { color: #4285f4; }
    .logo .r { color: #ea4335; }
    .logo .y { color: #fbbc05; }
    .logo .g { color: #34a853; }
    .logo .grey { color: #5f6368; font-weight: 400; }
    .tagline {
        text-align: center;
        color: #5f6368;
        font-size: 16px;
        margin-bottom: 1.6rem;
    }
    @media (max-width: 640px) {
        .logo { font-size: 52px; letter-spacing: -2px; }
        .block-container { padding-top: 1.6rem; }
    }

    /* Search box: rounded pill like a real search engine */
    div[data-testid="stTextInput"] input {
        border-radius: 24px !important;
        border: 1px solid #dfe1e5 !important;
        height: 50px;
        padding: 0 22px !important;
        font-size: 16px !important;
        background: #ffffff !important;
        color: #202124 !important;
        box-shadow: none;
    }
    div[data-testid="stTextInput"] input:hover,
    div[data-testid="stTextInput"] input:focus {
        box-shadow: 0 1px 6px rgba(32,33,36,.28) !important;
        border-color: transparent !important;
        outline: none !important;
    }

    /* Buttons */
    .stButton > button, .stFormSubmitButton > button {
        border-radius: 20px !important;
        border: 1px solid #f8f9fa !important;
        background: #f8f9fa !important;
        color: #3c4043 !important;
        font-size: 14px !important;
        font-weight: 500;
        height: 40px;
        padding: 0 20px !important;
    }
    .stButton > button:hover, .stFormSubmitButton > button:hover {
        border: 1px solid #dadce0 !important;
        box-shadow: 0 1px 1px rgba(0,0,0,.1);
        color: #202124 !important;
    }
    .stFormSubmitButton > button[kind="primary"],
    .stButton > button[kind="primary"] {
        background: #1a73e8 !important;
        border-color: #1a73e8 !important;
        color: #ffffff !important;
    }
    .stFormSubmitButton > button[kind="primary"]:hover,
    .stButton > button[kind="primary"]:hover {
        background: #1765cc !important;
        color: #ffffff !important;
    }

    .stats-line {
        text-align: center;
        color: #70757a;
        font-size: 13px;
        margin: 0.4rem 0 1.4rem 0;
    }
    .section-title {
        font-size: 20px;
        font-weight: 500;
        color: #202124;
        margin: 0 0 0.2rem 0;
    }
    .section-sub { color: #5f6368; font-size: 14px; margin-bottom: 0.8rem; }

    /* Results, search-engine style */
    .results-count { color: #70757a; font-size: 13px; margin: 1.2rem 0 1rem 0; }
    .result { margin-bottom: 1.7rem; }
    .result .r-url { color: #006621; font-size: 14px; margin-bottom: 1px;
                     white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
    .result .r-title { font-size: 20px; line-height: 1.3; }
    .result .r-title a { color: #1a0dab; text-decoration: none; }
    .result .r-title a:hover { text-decoration: underline; }
    .result .r-snippet { color: #4d5156; font-size: 14px; line-height: 1.58; margin-top: 2px; }
    .result .r-score {
        display: inline-block; background: #e8f0fe; color: #1a73e8;
        border-radius: 10px; font-size: 11px; font-weight: 500;
        padding: 1px 8px; margin-left: 8px; vertical-align: middle;
    }
    .page-footer {
        text-align: center; color: #70757a; font-size: 13px;
        border-top: 1px solid #dadce0; padding-top: 1rem; margin-top: 2.5rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ==========================================
# Resources (cached)
# ==========================================
@st.cache_resource
def load_models():
    """Load the embedding model and the vector database."""
    with st.spinner("Loading the AI model..."):
        # Multilingual model: understands Arabic and English
        model = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")

    client = chromadb.Client()
    collection = client.get_or_create_collection(
        name="search_engine_db",
        metadata={"hnsw:space": "cosine"},
    )
    return model, client, collection


# ==========================================
# Crawler
# ==========================================
def smart_crawler(url, max_pages=5):
    """Crawl internal pages of a site and collect their text."""
    if not url.startswith(("http://", "https://")):
        url = "https://" + url

    visited = set()
    to_visit = [url]
    all_texts = []
    base_domain = urlparse(url).netloc

    progress_bar = st.progress(0)
    status_text = st.empty()

    for page_num in range(max_pages):
        if not to_visit:
            break

        current_url = to_visit.pop(0)
        if current_url in visited:
            continue
        visited.add(current_url)

        try:
            status_text.caption(
                f"Crawling page {page_num + 1}/{max_pages}: {current_url[:60]}..."
            )
            response = requests.get(current_url, headers=HEADERS, timeout=10)
            response.raise_for_status()
            response.encoding = response.apparent_encoding or "utf-8"
            soup = BeautifulSoup(response.text, "html.parser")

            text_elements = soup.find_all(["p", "h1", "h2", "h3", "article"])
            page_text = "\n".join(elem.get_text() for elem in text_elements)
            clean_text = re.sub(r"\s+", " ", page_text).strip()

            title = soup.title.get_text(strip=True) if soup.title else ""

            if len(clean_text) > 100:
                all_texts.append(
                    {
                        "url": current_url,
                        "text": clean_text,
                        "title": title or "Untitled page",
                    }
                )

            for link in soup.find_all("a", href=True):
                full_url, _ = urldefrag(urljoin(current_url, link["href"]))
                parsed = urlparse(full_url)
                if (
                    parsed.scheme in ("http", "https")
                    and parsed.netloc == base_domain
                    and full_url not in visited
                    and full_url not in to_visit
                ):
                    to_visit.append(full_url)

            progress_bar.progress((page_num + 1) / max_pages)
            time.sleep(0.5)

        except Exception as e:
            st.warning(f"Could not read {current_url}: {str(e)[:60]}")
            continue

    progress_bar.progress(1.0)
    status_text.caption(f"Crawl complete: {len(all_texts)} page(s) collected.")
    return all_texts


# ==========================================
# Indexing
# ==========================================
def index_documents(pages_data, model, collection):
    """Split pages into passages, embed them and store them."""
    if not pages_data:
        st.warning("Nothing to index.")
        return 0

    documents, metadatas, ids = [], [], []

    for page in pages_data:
        text = page["text"]
        chunks = [text[i : i + 1000] for i in range(0, len(text), 800)]
        for chunk in chunks:
            if len(chunk.strip()) > 50:
                documents.append(chunk)
                metadatas.append(
                    {
                        "source": page["url"],
                        "title": (page["title"] or "Untitled page")[:100],
                    }
                )
                ids.append(f"doc_{uuid.uuid4().hex}")

    if not documents:
        st.warning("No readable text found on those pages.")
        return 0

    with st.spinner(f"Indexing {len(documents)} passages..."):
        embeddings = model.encode(documents).tolist()

    collection.add(
        embeddings=embeddings,
        documents=documents,
        metadatas=metadatas,
        ids=ids,
    )
    return len(documents)


# ==========================================
# Semantic search
# ==========================================
def semantic_search(query, model, collection, top_k=5):
    """Search by meaning, not just keywords."""
    empty = {"documents": [[]], "metadatas": [[]], "distances": [[]]}
    count = collection.count()
    if count == 0:
        return empty

    query_embedding = model.encode(query).tolist()
    return collection.query(
        query_embeddings=[query_embedding],
        n_results=min(top_k, count),
    )


def render_results(results, query):
    docs = results["documents"][0] if results["documents"] else []
    if not docs:
        st.info("No results found. Try different words, or index a site first.")
        return

    st.markdown(
        f'<div class="results-count">About {len(docs)} result(s) for '
        f"<b>{html.escape(query)}</b></div>",
        unsafe_allow_html=True,
    )

    terms = [t for t in re.split(r"\s+", query.strip()) if len(t) > 2]
    distances = results.get("distances", [[None] * len(docs)])[0]

    for doc, metadata, distance in zip(docs, results["metadatas"][0], distances):
        snippet = doc.strip()
        if len(snippet) > 320:
            snippet = snippet[:320].rsplit(" ", 1)[0] + " ..."
        snippet_html = html.escape(snippet)
        for term in terms:
            snippet_html = re.sub(
                re.escape(html.escape(term)),
                lambda m: f"<b>{m.group(0)}</b>",
                snippet_html,
                flags=re.IGNORECASE,
            )

        score_html = ""
        if distance is not None:
            score = max(0, round((1 - distance) * 100))
            score_html = f'<span class="r-score">{score}% match</span>'

        st.markdown(
            f"""
            <div class="result">
              <div class="r-url">{html.escape(metadata["source"])}</div>
              <div class="r-title"><a href="{html.escape(metadata["source"])}"
                   target="_blank">{html.escape(metadata["title"])}</a>{score_html}</div>
              <div class="r-snippet">{snippet_html}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )


# ==========================================
# Main page
# ==========================================
def main():
    model, client, collection = load_models()
    indexed = collection.count()

    st.markdown(
        '<div class="logo">'
        '<span class="b">S</span><span class="r">o</span><span class="y">f</span>'
        '<span class="b">a</span><span class="g">i</span><span class="r">n</span>'
        ' <span class="grey">Search</span></div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div class="tagline">Search by meaning, not just keywords — '
        "in Arabic and English</div>",
        unsafe_allow_html=True,
    )

    # --- Search box ---
    with st.form("search_form"):
        query = st.text_input(
            "Search",
            label_visibility="collapsed",
            placeholder="Search the indexed web...",
        )
        col_a, col_b, col_c, col_d = st.columns([1.4, 1, 1, 1.4])
        with col_b:
            search_clicked = st.form_submit_button(
                "Sofain Search", type="primary", use_container_width=True
            )
        with col_c:
            lucky_clicked = st.form_submit_button(
                "I'm Feeling Lucky", use_container_width=True
            )

    if indexed:
        st.markdown(
            f'<div class="stats-line">{indexed} passages indexed · ready to search</div>',
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            '<div class="stats-line">No site indexed yet — index one below, '
            "then search inside it</div>",
            unsafe_allow_html=True,
        )

    if search_clicked or lucky_clicked:
        if not query.strip():
            st.warning("Type something to search for first.")
        elif indexed == 0:
            st.warning("Nothing is indexed yet. Index a website below first.")
        else:
            with st.spinner("Searching..."):
                results = semantic_search(
                    query.strip(), model, collection, top_k=1 if lucky_clicked else 10
                )
            st.session_state["results"] = results
            st.session_state["last_query"] = query.strip()

    if st.session_state.get("results"):
        render_results(st.session_state["results"], st.session_state["last_query"])

    # --- Index a website ---
    st.markdown('<div id="index"></div>', unsafe_allow_html=True)
    with st.container(border=True):
        st.markdown(
            '<div class="section-title">Index a website</div>',
            unsafe_allow_html=True,
        )
        st.markdown(
            '<div class="section-sub">Give Sofain Search a site to crawl. '
            "It reads the pages, understands them, and makes them searchable "
            "by meaning.</div>",
            unsafe_allow_html=True,
        )

        url_input = st.text_input(
            "Website URL",
            value="https://ar.wikipedia.org/wiki/الذكاء_الاصطناعي",
            placeholder="https://example.com",
        )
        col_pages, col_btn, col_clear = st.columns([2, 1.4, 1])
        with col_pages:
            max_pages = st.slider("Pages to crawl", 1, 20, 5)
        with col_btn:
            st.write("")
            crawl_clicked = st.button(
                "Crawl & Index", type="primary", use_container_width=True
            )
        with col_clear:
            st.write("")
            clear_clicked = st.button("Clear index", use_container_width=True)

        if crawl_clicked:
            if not url_input.strip():
                st.error("Enter a website URL first.")
            else:
                pages_data = smart_crawler(url_input.strip(), max_pages)
                if pages_data:
                    added = index_documents(pages_data, model, collection)
                    if added:
                        st.success(
                            f"Indexed {added} passages from "
                            f"{len(pages_data)} page(s). You can search now."
                        )
                        st.session_state.pop("results", None)
                        time.sleep(1)
                        st.rerun()
                else:
                    st.error("No readable content found on that site.")

        if clear_clicked:
            client.delete_collection("search_engine_db")
            st.session_state.pop("results", None)
            load_models.clear()
            st.rerun()

    st.markdown(
        '<div class="page-footer">Sofain Search · semantic search powered by AI</div>',
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
