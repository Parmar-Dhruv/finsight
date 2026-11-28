"""
FinSight AI — SEC 10-K Financial Chatbot (demo/app.py)

A clean ChatGPT-style conversational interface for querying SEC 10-K filings.
Users log in, ask questions, and receive cited answers — no backend details shown.

Run:
    python -m streamlit run demo/app.py
"""

from __future__ import annotations

import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from demo.auth_store import AuthChatStore

# ── Company detection patterns ──────────────────────────────────────────
COMPANY_PATTERNS: List[Tuple[str, str]] = [
    (r"\bapple\b|\baapl\b", "AAPL"),
    (r"\bmicrosoft\b|\bmsft\b", "MSFT"),
    (r"\bamazon\b|\bamzn\b", "AMZN"),
    (r"\balphabet\b|\bgoogle\b|\bgoogl\b", "GOOGL"),
    (r"\bmeta\b|\bfacebook\b", "META"),
    (r"\bnvidia\b|\bnvda\b", "NVDA"),
]

EXAMPLE_QUERIES = [
    "What were Apple's total net sales in fiscal 2024?",
    "What was Microsoft's Intelligent Cloud revenue in FY2024?",
    "How much revenue did AWS generate for Amazon in 2024?",
    "What are Alphabet's primary risk factors?",
    "What capital expenditures did Meta report in 2024?",
]

# ── Page config ─────────────────────────────────────────────────────────
st.set_page_config(
    page_title="FinSight AI",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS — ChatGPT-style polish ───────────────────────────────────
st.markdown(
    """
    <style>
    /* ---- Hide Streamlit Deploy button, hamburger menu & footer ---- */
    [data-testid="stAppDeployButton"],
    [data-testid="stToolbarActions"],
    .stDeployButton,
    #MainMenu,
    footer {
        display: none !important;
        visibility: hidden !important;
    }
    /* ---- Hide header bar entirely ---- */
    header[data-testid="stHeader"] {
        background: transparent !important;
    }

    /* ---- Global ---- */
    .block-container { max-width: 860px; padding-top: 1.5rem; }

    /* ---- Citation badge ---- */
    .src-badge {
        display: inline-block;
        background: #1f6feb;
        color: #fff;
        padding: 1px 7px;
        border-radius: 6px;
        font-size: 0.78em;
        font-weight: 600;
        margin: 0 2px;
        cursor: default;
    }

    /* ---- Source card inside expander ---- */
    .source-card {
        border-left: 3px solid #1f6feb;
        padding: 0.6rem 0.8rem;
        margin-bottom: 0.7rem;
        border-radius: 4px;
        background: rgba(31,111,235,0.04);
    }
    .source-card .src-heading {
        font-weight: 600;
        font-size: 0.92em;
        margin-bottom: 0.3rem;
        color: #1f6feb;
    }
    .source-card .src-text {
        font-size: 0.85em;
        line-height: 1.55;
        color: inherit;
    }
    .source-card table.src-table {
        width: 100%;
        border-collapse: collapse;
        margin: 0.4rem 0;
        font-size: 0.83em;
    }
    .source-card table.src-table th,
    .source-card table.src-table td {
        border: 1px solid rgba(128, 128, 128, 0.25);
        padding: 4px 8px;
        text-align: left;
    }
    .source-card table.src-table tr:first-child td {
        font-weight: 600;
        background: rgba(31, 111, 235, 0.08);
    }
    .cited-pill {
        display: inline-block;
        background: rgba(35, 134, 54, 0.22);
        color: #3fb950;
        border: 1px solid rgba(63, 185, 80, 0.4);
        padding: 0 6px;
        border-radius: 10px;
        font-size: 0.78em;
        margin-left: 6px;
        font-weight: 600;
    }

    /* ---- Welcome card starters ---- */
    .welcome-area { text-align: center; margin-top: 6rem; }
    .welcome-area h2 { font-weight: 400; }

    /* ---- Sidebar polish ---- */
    [data-testid="stSidebar"] {
        display: block;
    }
    [data-testid="stSidebar"] .stButton > button {
        text-align: left;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ═══════════════════════════════════════════════════════════════════════
#  Cached singletons
# ═══════════════════════════════════════════════════════════════════════

@st.cache_resource
def _get_store() -> AuthChatStore:
    return AuthChatStore()


@st.cache_resource(show_spinner="Loading FinSight retrieval engine…")
def _get_retriever():
    from retrieval.search import FinSightRetriever
    return FinSightRetriever.get_instance()


@st.cache_resource(show_spinner="Loading FinSight generator…")
def _get_generator():
    from generation.inference import FinSightGenerator
    return FinSightGenerator.get_instance()


# ═══════════════════════════════════════════════════════════════════════
#  Helpers
# ═══════════════════════════════════════════════════════════════════════

def _auto_detect(query: str) -> Tuple[Optional[str], Optional[int]]:
    """Infer ticker & fiscal year from natural-language question."""
    q = query.lower()
    ticker = None
    for pat, code in COMPANY_PATTERNS:
        if re.search(pat, q):
            ticker = code
            break
    years = set(re.findall(r"(?:fy|fiscal\s*)?(202[234])\b", q))
    year = int(next(iter(years))) if len(years) == 1 else None
    return ticker, year


def _badge_html(answer: str) -> str:
    """Replace [SOURCE N] tokens with styled inline badges."""
    escaped = answer.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    return re.sub(
        r"(\[SOURCE\s+\d+\])",
        r'<span class="src-badge">\1</span>',
        escaped,
    )


def _escape_html(text: str) -> str:
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def _is_heading_line(line: str) -> bool:
    """Detect short SEC section headings, dates, locations, or signature lines."""
    if len(line) > 95 or line.endswith((".", ",", ";", "?", "!", "…")):
        return False
    if line.startswith(("Signed by:", "•", "- ", "(")):
        return True
    if line.isupper():
        return True
    words = [w for w in re.findall(r"[A-Za-z]+", line) if len(w) > 3]
    if 1 <= len(line.split()) <= 12 and words and all(w[0].isupper() for w in words):
        return True
    return False


def _format_source_excerpt(text: str) -> str:
    """Format raw SEC text and pipe-delimited tables into readable HTML for source cards."""
    if not text:
        return ""
    t = text.replace("\ufffd", "'")
    t = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]", "", t)
    t = t.replace("\u2019", "'").replace("\u2018", "'").replace("\u201c", '"').replace("\u201d", '"')

    # Convert SEC electronic signature markers ('/s/ Name') into human-friendly text
    t = re.sub(r"(?im)^/s/\s*\r?\n\s*", "Signed by: ", t)
    t = re.sub(r"(?i)/s/\s*", "Signed by: ", t)

    # Strip SEC EDGAR page numbers, Table of Contents headers, and divider lines
    t = re.sub(r"(?im)^\s*\d{1,3}\s*\r?\n\s*Table\s+of\s*\r?\n?\s*Contents\s*$", "", t)
    t = re.sub(r"(?im)^\s*Table\s+of\s*\r?\n?\s*Contents\s*$", "", t)
    t = re.sub(r"(?m)^\s*[_=\-]{4,}\s*$", "", t)

    # Limit total raw characters processed cleanly at a word boundary
    if len(t) > 700:
        cut = t[:700].rsplit(" ", 1)[0]
        t = cut.rstrip(",;:") + "…"

    html_parts: List[str] = []
    table_rows: List[List[str]] = []
    prose_buffer: List[str] = []

    def _flush_prose() -> None:
        if not prose_buffer:
            return
        merged: List[str] = []
        for l in prose_buffer:
            if re.fullmatch(r"\(\d+\)", l):
                merged.append(l)
                continue
            if merged and re.fullmatch(r"\(\d+\)", merged[-1]):
                merged[-1] = f"{merged[-1]} {l}"
                continue
            if _is_heading_line(l) or (merged and _is_heading_line(merged[-1])):
                merged.append(l)
            elif (
                merged
                and not merged[-1].endswith((".", "?", "!", ":", ";", "…"))
            ):
                merged[-1] = f"{merged[-1]} {l}"
            else:
                merged.append(l)

        for i, m in enumerate(merged):
            if i == 0 and not html_parts and m and m[0].islower():
                m = f"… {m}"
            escaped = _escape_html(m)
            if _is_heading_line(m) and not m.startswith(("•", "- ", "(")):
                html_parts.append(f"<strong>{escaped}</strong>")
            else:
                html_parts.append(escaped)
        prose_buffer.clear()

    def _flush_table() -> None:
        if not table_rows:
            return
        max_cols = max(len(r) for r in table_rows)
        rows_html = []
        for r in table_rows[:8]:
            padded = r + [""] * (max_cols - len(r))
            cells_html = "".join(f"<td>{_escape_html(c)}</td>" for c in padded)
            rows_html.append(f"<tr>{cells_html}</tr>")
        html_parts.append(f'<table class="src-table">{"".join(rows_html)}</table>')
        table_rows.clear()

    for raw_line in t.splitlines():
        line = raw_line.strip()
        if not line or set(line).issubset({"|", "-", " ", ":", "_"}):
            continue
        if line.startswith("|"):
            _flush_prose()
            cells = [
                c.strip()
                for c in line.split("|")
                if c.strip() and not set(c.strip()).issubset({"-", ":"})
            ]
            if cells:
                table_rows.append(cells)
        else:
            _flush_table()
            prose_buffer.append(line)

    _flush_prose()
    _flush_table()
    return "<br>".join(html_parts)


def _render_sources(sources: List[Dict[str, Any]], answer_text: str = "") -> None:
    """Render a clean collapsible sources section (no scores / chunk IDs)."""
    if not sources:
        return
    cited_nums = {int(n) for n in re.findall(r"\[SOURCE\s+(\d+)\]", answer_text or "")}
    with st.expander(f"📄 Sources ({len(sources)} passages)"):
        for idx, ch in enumerate(sources, 1):
            ticker = ch.get("ticker", "")
            fy = ch.get("fiscal_year", "")
            section = str(ch.get("section", "")).replace("_", " ").title()
            text = _format_source_excerpt(ch.get("text", "") or ch.get("excerpt", ""))
            cited_tag = '<span class="cited-pill">✓ Cited</span>' if idx in cited_nums else ""
            st.markdown(
                f'<div class="source-card">'
                f'<div class="src-heading">[SOURCE {idx}]  {ticker} · FY{fy} · {section}{cited_tag}</div>'
                f'<div class="src-text">{text}</div>'
                f"</div>",
                unsafe_allow_html=True,
            )


# ═══════════════════════════════════════════════════════════════════════
#  AUTH SCREEN
# ═══════════════════════════════════════════════════════════════════════

def _render_auth(store: AuthChatStore) -> None:
    if "auth_mode" not in st.session_state:
        st.session_state.auth_mode = "login"

    # Scoped styling for the Auth page
    st.markdown(
        """
        <style>
        /* Hide sidebar and Streamlit headers on auth page */
        [data-testid="stSidebar"],
        [data-testid="stSidebarCollapsedControl"],
        [data-testid="stAppDeployButton"],
        [data-testid="stToolbarActions"],
        .stDeployButton,
        #MainMenu,
        footer,
        header {
            display: none !important;
            visibility: hidden !important;
        }

        /* Perfectly centered card layout */
        .block-container {
            max-width: 440px !important;
            padding-top: 3.5rem !important;
            padding-bottom: 2.5rem !important;
            margin: 0 auto !important;
        }

        /* Container card styling */
        [data-testid="stVerticalBlockBorderWrapper"] {
            background: #141721 !important;
            border: 1px solid rgba(255, 255, 255, 0.08) !important;
            border-radius: 18px !important;
            box-shadow: 0 20px 40px -15px rgba(0, 0, 0, 0.65), 0 0 0 1px rgba(255, 255, 255, 0.04) !important;
            padding: 1.6rem !important;
        }

        /* Form text inputs */
        .stTextInput input {
            background-color: #0c0e14 !important;
            color: #f1f5f9 !important;
            border: 1px solid rgba(255, 255, 255, 0.12) !important;
            border-radius: 10px !important;
            padding: 0.65rem 0.9rem !important;
            font-size: 0.95rem !important;
        }
        .stTextInput input:focus {
            border-color: #6366f1 !important;
            box-shadow: 0 0 0 2px rgba(99, 102, 241, 0.25) !important;
        }
        .stTextInput label {
            color: #94a3b8 !important;
            font-size: 0.88rem !important;
            font-weight: 500 !important;
        }

        /* Primary button: Indigo Gradient (replaces default Streamlit red) */
        button[kind="primary"],
        div[data-testid="stFormSubmitButton"] > button,
        button[data-testid="baseButton-primary"] {
            background: linear-gradient(135deg, #6366f1 0%, #4f46e5 100%) !important;
            color: #ffffff !important;
            border: none !important;
            border-radius: 10px !important;
            padding: 0.65rem 1rem !important;
            font-weight: 600 !important;
            font-size: 0.95rem !important;
            letter-spacing: 0.3px !important;
            box-shadow: 0 4px 14px rgba(99, 102, 241, 0.35) !important;
            transition: all 0.2s ease !important;
        }
        button[kind="primary"]:hover,
        div[data-testid="stFormSubmitButton"] > button:hover,
        button[data-testid="baseButton-primary"]:hover {
            background: linear-gradient(135deg, #818cf8 0%, #6366f1 100%) !important;
            box-shadow: 0 6px 20px rgba(99, 102, 241, 0.5) !important;
            transform: translateY(-1px) !important;
        }

        /* Secondary button: Clean dark outlined button */
        button[kind="secondary"],
        div[data-testid="stButton"] > button[kind="secondary"],
        button[data-testid="baseButton-secondary"] {
            background: rgba(255, 255, 255, 0.03) !important;
            color: #cbd5e1 !important;
            border: 1px solid rgba(255, 255, 255, 0.12) !important;
            border-radius: 10px !important;
            padding: 0.6rem 1rem !important;
            font-weight: 500 !important;
            font-size: 0.9rem !important;
            transition: all 0.2s ease !important;
        }
        button[kind="secondary"]:hover,
        div[data-testid="stButton"] > button[kind="secondary"]:hover,
        button[data-testid="baseButton-secondary"]:hover {
            background: rgba(99, 102, 241, 0.08) !important;
            border-color: rgba(99, 102, 241, 0.4) !important;
            color: #e0e7ff !important;
        }

        /* Tertiary button: Link style */
        button[kind="tertiary"],
        div[data-testid="stButton"] > button[kind="tertiary"],
        button[data-testid="baseButton-tertiary"] {
            color: #818cf8 !important;
            font-weight: 600 !important;
            background: transparent !important;
            border: none !important;
            padding: 0 !important;
            font-size: 0.88rem !important;
        }
        button[kind="tertiary"]:hover,
        div[data-testid="stButton"] > button[kind="tertiary"]:hover,
        button[data-testid="baseButton-tertiary"]:hover {
            color: #a5b4fc !important;
            background: transparent !important;
            text-decoration: underline !important;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

    # ── Top Branding (Centered) ──
    st.markdown(
        """
        <div style="text-align: center; margin-bottom: 24px;">
            <div style="display: inline-flex; align-items: center; justify-content: center; width: 52px; height: 52px; background: linear-gradient(135deg, #6366f1, #3b82f6, #06b6d4); border-radius: 14px; box-shadow: 0 8px 24px rgba(99, 102, 241, 0.35); margin-bottom: 12px;">
                <span style="font-size: 26px;">📊</span>
            </div>
            <h1 style="font-size: 1.85rem; font-weight: 700; color: #f8fafc; margin: 0 0 6px 0; letter-spacing: -0.5px;">FinSight AI</h1>
            <p style="color: #94a3b8; font-size: 0.92rem; margin: 0;">AI-powered SEC 10-K financial research assistant</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # ── Card Container ──
    with st.container(border=True):
        # Segmented mode switch
        col_tab1, col_tab2 = st.columns(2)
        is_login = st.session_state.auth_mode == "login"
        with col_tab1:
            if st.button("Sign In", key="tab_login", type="primary" if is_login else "secondary", use_container_width=True):
                st.session_state.auth_mode = "login"
                st.rerun()
        with col_tab2:
            if st.button("Create Account", key="tab_register", type="secondary" if is_login else "primary", use_container_width=True):
                st.session_state.auth_mode = "register"
                st.rerun()

        st.markdown("<div style='height: 12px;'></div>", unsafe_allow_html=True)

        if is_login:
            # ─── SIGN IN ───
            st.markdown(
                """
                <div style="margin-bottom: 14px;">
                    <h3 style="font-size: 1.15rem; font-weight: 600; color: #f1f5f9; margin: 0 0 2px 0;">Welcome back</h3>
                    <p style="color: #64748b; font-size: 0.84rem; margin: 0;">Enter your credentials to continue</p>
                </div>
                """,
                unsafe_allow_html=True,
            )

            with st.form("login_form", clear_on_submit=False):
                email = st.text_input("Email address", placeholder="you@example.com")
                pwd = st.text_input("Password", type="password", placeholder="••••••••")
                submit = st.form_submit_button("Continue", type="primary", use_container_width=True)
                if submit:
                    user = store.authenticate_user(email, pwd)
                    if user:
                        st.session_state.user = user
                        st.session_state.active_session = None
                        st.rerun()
                    else:
                        st.error("Invalid email or password.")

            # Divider
            st.markdown(
                """
                <div style="display: flex; align-items: center; text-align: center; margin: 16px 0 14px 0;">
                    <div style="flex-grow: 1; height: 1px; background: rgba(255, 255, 255, 0.08);"></div>
                    <span style="padding: 0 10px; color: #64748b; font-size: 0.78rem; text-transform: uppercase; letter-spacing: 0.5px;">or</span>
                    <div style="flex-grow: 1; height: 1px; background: rgba(255, 255, 255, 0.08);"></div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            # Instant Demo Access
            if st.button("⚡ Continue with Demo Account", key="btn_demo", type="secondary", use_container_width=True):
                user = store.authenticate_user("demo@finsight.ai", "finsight123")
                if user:
                    st.session_state.user = user
                    st.session_state.active_session = None
                    st.rerun()

        else:
            # ─── CREATE ACCOUNT ───
            st.markdown(
                """
                <div style="margin-bottom: 14px;">
                    <h3 style="font-size: 1.15rem; font-weight: 600; color: #f1f5f9; margin: 0 0 2px 0;">Create an account</h3>
                    <p style="color: #64748b; font-size: 0.84rem; margin: 0;">Start your SEC 10-K financial research</p>
                </div>
                """,
                unsafe_allow_html=True,
            )

            with st.form("register_form", clear_on_submit=False):
                name = st.text_input("Full name", placeholder="Ada Lovelace")
                new_email = st.text_input("Email address", placeholder="you@example.com")
                new_pwd = st.text_input("Password (min 6 characters)", type="password", placeholder="••••••••")
                reg = st.form_submit_button("Create Account", type="primary", use_container_width=True)
                if reg:
                    ok, msg = store.register_user(name, new_email, new_pwd)
                    if ok:
                        st.success(msg)
                        st.session_state.auth_mode = "login"
                        time.sleep(1)
                        st.rerun()
                    else:
                        st.error(msg)

    # ── Footer ──
    st.markdown(
        """
        <div style="text-align: center; margin-top: 24px; color: #64748b; font-size: 0.78rem; line-height: 1.5;">
            FinSight AI · Built by Nilay, Dhruv & Jay · SGP-II Project<br>
            <span style="color: #475569;">100% self-contained · Local LLM + RAG</span>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ═══════════════════════════════════════════════════════════════════════
#  SIDEBAR — user info, conversations, sign out
# ═══════════════════════════════════════════════════════════════════════

def _render_sidebar(store: AuthChatStore, user: Dict[str, Any]) -> int:
    """Draw sidebar and return active session id."""
    sessions = store.list_sessions(user["id"])

    # Ensure at least one session
    if not sessions:
        new_id = store.create_session(user["id"], "New Chat")
        st.session_state.active_session = new_id
        sessions = store.list_sessions(user["id"])

    # Sync active session
    sid_list = [s["id"] for s in sessions]
    if (
        st.session_state.get("active_session") is None
        or st.session_state.active_session not in sid_list
    ):
        st.session_state.active_session = sid_list[0]

    active = st.session_state.active_session

    with st.sidebar:
        # ── User + sign-out ──
        st.markdown(f"### 👤 {user['name']}")
        st.caption(user["email"])
        if st.button("Sign Out", use_container_width=True):
            for k in ("user", "active_session", "pending_prompt"):
                st.session_state.pop(k, None)
            st.rerun()

        st.divider()

        # ── New Chat ──
        if st.button("➕  New Chat", type="primary", use_container_width=True):
            new_id = store.create_session(user["id"], "New Chat")
            st.session_state.active_session = new_id
            st.rerun()

        # ── Conversation list ──
        st.markdown("##### Recent Chats")
        for sess in sessions:
            is_active = sess["id"] == active
            icon = "▸" if is_active else " "
            label = f"{icon} {sess['title']}"
            if st.button(label, key=f"s_{sess['id']}", use_container_width=True):
                st.session_state.active_session = sess["id"]
                st.rerun()

        st.divider()

        # ── Delete current conversation ──
        if st.button("🗑️  Delete this chat", use_container_width=True):
            store.delete_session(user["id"], active)
            st.session_state.active_session = None
            st.rerun()

    return active


# ═══════════════════════════════════════════════════════════════════════
#  CHAT AREA
# ═══════════════════════════════════════════════════════════════════════

def _render_chat(store: AuthChatStore, user: Dict[str, Any], session_id: int) -> None:
    messages = store.get_messages(session_id)

    # ── Welcome screen (empty conversation) ──
    if not messages:
        st.markdown(
            '<div class="welcome-area">'
            "<h2>📊 What would you like to know?</h2>"
            "<p style='color:#888'>Ask about revenue, margins, risks, or any details "
            "from Apple, Microsoft, Amazon, Alphabet, Meta, or NVIDIA SEC 10-K filings.</p>"
            "</div>",
            unsafe_allow_html=True,
        )
        cols = st.columns(len(EXAMPLE_QUERIES))
        for idx, (col, q) in enumerate(zip(cols, EXAMPLE_QUERIES)):
            short = q[:32] + "…" if len(q) > 32 else q
            if col.button(short, key=f"starter_{idx}", use_container_width=True):
                st.session_state.pending_prompt = q
                st.rerun()
        # Still show chat_input even on welcome screen
        _handle_input(store, user, session_id, messages)
        return

    # ── Render history ──
    for msg in messages:
        with st.chat_message(msg["role"]):
            if msg["role"] == "assistant":
                meta = msg.get("metadata", {})
                if meta.get("is_refusal"):
                    st.warning(msg["content"])
                else:
                    st.markdown(_badge_html(msg["content"]), unsafe_allow_html=True)
                    _render_sources(msg.get("sources", []), msg["content"])
            else:
                st.markdown(msg["content"])

    # ── Input bar ──
    _handle_input(store, user, session_id, messages)


def _handle_input(
    store: AuthChatStore,
    user: Dict[str, Any],
    session_id: int,
    messages: List[Dict[str, Any]],
) -> None:
    """Render chat_input and process any pending or new prompt."""
    pending = st.session_state.pop("pending_prompt", None)
    typed = st.chat_input("Ask about SEC 10-K filings or general finance concepts…")
    prompt = pending or typed
    if not prompt or not prompt.strip():
        return

    prompt = prompt.strip()

    # Title the session after the first user message
    if not messages:
        store.update_session_title(session_id, prompt[:50])

    # Persist & show user message
    store.add_message(session_id, "user", prompt)
    with st.chat_message("user"):
        st.markdown(prompt)

    # ── Generate answer ──
    with st.chat_message("assistant"):
        generator = _get_generator()
        route = generator.classify_query(prompt)

        if route == "refuse":
            from generation.prompt_templates import REFUSAL_MESSAGE

            st.warning(REFUSAL_MESSAGE)
            store.add_message(
                session_id, "assistant", REFUSAL_MESSAGE, metadata={"is_refusal": True}
            )
            st.rerun()
            return

        if route in ("greeting", "general_finance"):
            with st.spinner("Thinking…"):
                result = generator.generate_general_finance(prompt)
            answer = result["answer"]
            is_refusal = bool(result.get("is_refusal"))
            meta = {"is_refusal": is_refusal}
            if is_refusal:
                st.warning(answer)
            else:
                st.markdown(_badge_html(answer), unsafe_allow_html=True)
            store.add_message(session_id, "assistant", answer, metadata=meta)
            st.rerun()
            return

        with st.spinner("Searching filings…"):
            ticker, fiscal_year = _auto_detect(prompt)

            try:
                retriever = _get_retriever()
                chunks = retriever.retrieve(
                    query=prompt,
                    k=5,
                    ticker=ticker,
                    fiscal_year=fiscal_year,
                    hybrid=True,
                    rerank=False,
                )
            except Exception as exc:
                err = f"Sorry, I encountered a retrieval error: {exc}"
                st.error(err)
                store.add_message(session_id, "assistant", err, metadata={"is_refusal": True})
                return

            result = generator.generate(question=prompt, context_chunks=chunks)

            answer = result["answer"]
            is_refusal = bool(result.get("is_refusal"))
            meta = {"is_refusal": is_refusal}

            if is_refusal:
                st.warning(answer)
                store.add_message(session_id, "assistant", answer, metadata=meta)
            else:
                st.markdown(_badge_html(answer), unsafe_allow_html=True)
                _render_sources(chunks, answer)
                store.add_message(
                    session_id, "assistant", answer, sources=chunks, metadata=meta
                )

    st.rerun()


# ═══════════════════════════════════════════════════════════════════════
#  MAIN
# ═══════════════════════════════════════════════════════════════════════

def main() -> None:
    store = _get_store()
    user = st.session_state.get("user")

    if not user:
        _render_auth(store)
        return

    session_id = _render_sidebar(store, user)
    _render_chat(store, user, session_id)


if __name__ == "__main__":
    main()
