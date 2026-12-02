"""
FinSight AI — SEC 10-K Financial Chatbot (demo/app.py)

A clean ChatGPT-style conversational interface for querying SEC 10-K filings.
Users log in, ask questions, and receive cited answers — no backend details shown.

Run:
    python -m streamlit run demo/app.py
"""

from __future__ import annotations

import base64
import io
import re
import sys
import time
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import streamlit as st
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from demo.auth_store import AuthChatStore

LOGO_PATH = ROOT / "docs" / "FinSight_Logo.png"


@lru_cache(maxsize=1)
def _get_logo_icon() -> Optional[Image.Image]:
    """Load the official squircle icon from docs/FinSight_Logo.png with clean rounded corners."""
    if not LOGO_PATH.exists():
        return None
    try:
        full = Image.open(LOGO_PATH).convert("RGBA")
        w, h = full.size
        # Crop the rounded-square icon region in FinSight_Logo.png (proportionally safe)
        left, top = int(w * (431 / 1634)), int(h * (154 / 1439))
        right, bottom = int(w * (1152 / 1634)), int(h * (874 / 1439))
        icon = full.crop((left, top, right, bottom)).resize(
            (160, 160), Image.Resampling.LANCZOS
        )
        # Apply 4x supersampled squircle alpha mask so corners are cleanly transparent
        scale = 4
        mask = Image.new("L", (160 * scale, 160 * scale), 0)
        draw = ImageDraw.Draw(mask)
        radius = int(160 * scale * 0.21)
        draw.rounded_rectangle(
            (0, 0, 160 * scale - 1, 160 * scale - 1), radius=radius, fill=255
        )
        mask = mask.resize((160, 160), Image.Resampling.LANCZOS)
        icon.putalpha(mask)
        return icon
    except Exception:
        return None


@lru_cache(maxsize=1)
def _get_logo_b64() -> str:
    """Return base64-encoded PNG data URI string for inline HTML logo rendering."""
    icon = _get_logo_icon()
    if icon is None:
        return ""
    buf = io.BytesIO()
    icon.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _logo_img_html(size: int = 44, extra_style: str = "") -> str:
    """Render an inline <img> tag using the official FinSight AI logo."""
    b64 = _get_logo_b64()
    if not b64:
        return ""
    return (
        f'<img src="data:image/png;base64,{b64}" alt="FinSight AI Logo" '
        f'style="width:{size}px;height:{size}px;border-radius:22%;'
        f'object-fit:cover;display:block;{extra_style}" />'
    )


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
    page_icon=_get_logo_icon() or str(LOGO_PATH),
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Minimal shared chrome hiding (safe for both auth & chat pages) ────────
st.markdown(
    """
    <style>
    [data-testid="stAppDeployButton"],
    [data-testid="stToolbarActions"],
    .stDeployButton,
    #MainMenu,
    footer { display: none !important; visibility: hidden !important; }
    header[data-testid="stHeader"] { background: transparent !important; }
    </style>
    """,
    unsafe_allow_html=True,
)


def _apply_chat_styles() -> None:
    """Apply FinSight AI dark ChatGPT-style theme only on the authenticated chat page."""
    st.markdown(
        """
        <style>
        /* ── Global dark canvas matching FinSight AI brand ── */
        html, body, [data-testid="stAppViewContainer"],
        [data-testid="stMain"], .main, .stApp {
            background-color: #0d1017 !important;
            background-image: radial-gradient(
                ellipse 65% 40% at 50% 0%,
                rgba(82, 88, 246, 0.09) 0%,
                rgba(56, 189, 248, 0.03) 45%,
                transparent 75%
            ) !important;
            color: #e8ecf4 !important;
        }
        .block-container {
            max-width: 840px !important;
            padding-top: 1.4rem !important;
            padding-bottom: 2rem !important;
        }

        /* ── Sidebar ── */
        [data-testid="stSidebar"] {
            background-color: #111520 !important;
            border-right: 1px solid rgba(255, 255, 255, 0.07) !important;
        }
        [data-testid="stSidebar"] * { color: #cbd5e1 !important; }

        .sb-user-card {
            background: rgba(255, 255, 255, 0.03);
            border: 1px solid rgba(255, 255, 255, 0.08);
            border-radius: 12px;
            padding: 0.65rem 0.75rem;
            margin-bottom: 0.65rem;
            display: flex;
            align-items: center;
            gap: 10px;
        }
        .sb-avatar {
            width: 34px;
            height: 34px;
            border-radius: 50%;
            background: linear-gradient(135deg, #5258f6, #38bdf8);
            color: #ffffff !important;
            font-weight: 700;
            font-size: 0.85rem;
            display: flex;
            align-items: center;
            justify-content: center;
            flex-shrink: 0;
        }
        .sb-user-meta { overflow: hidden; }
        .sb-user-name {
            font-weight: 600;
            font-size: 0.88rem;
            color: #f8fafc !important;
            white-space: nowrap;
            overflow: hidden;
            text-overflow: ellipsis;
        }
        .sb-user-email {
            font-size: 0.75rem;
            color: #7d8699 !important;
            white-space: nowrap;
            overflow: hidden;
            text-overflow: ellipsis;
        }

        /* Sidebar buttons */
        [data-testid="stSidebar"] .stButton > button {
            background: rgba(255, 255, 255, 0.02) !important;
            border: 1px solid rgba(255, 255, 255, 0.09) !important;
            color: #cbd5e1 !important;
            border-radius: 10px !important;
            font-size: 0.84rem !important;
            padding: 0.45rem 0.85rem !important;
            text-align: left !important;
            transition: all 0.16s ease !important;
        }
        [data-testid="stSidebar"] .stButton > button:hover {
            background: rgba(255, 255, 255, 0.07) !important;
            border-color: rgba(255, 255, 255, 0.18) !important;
        }

        /* Primary "+ New Chat" button — FinSight indigo gradient */
        [data-testid="stSidebar"] .stButton > button[kind="primary"],
        [data-testid="stSidebar"] .stButton > button[data-testid*="primary"] {
            background: linear-gradient(135deg, #5258f6 0%, #4349e6 100%) !important;
            border: 1px solid rgba(255, 255, 255, 0.12) !important;
            color: #ffffff !important;
            font-weight: 600 !important;
            text-align: center !important;
            box-shadow: 0 4px 14px rgba(82, 88, 246, 0.28) !important;
        }
        [data-testid="stSidebar"] .stButton > button[kind="primary"]:hover {
            background: linear-gradient(135deg, #6066fa 0%, #5258f6 100%) !important;
            box-shadow: 0 6px 18px rgba(82, 88, 246, 0.38) !important;
        }

        [data-testid="stSidebar"] h5 {
            color: #64748b !important;
            font-size: 0.7rem !important;
            letter-spacing: 0.08em !important;
            text-transform: uppercase !important;
            margin: 0.9rem 0 0.4rem !important;
        }
        [data-testid="stSidebar"] hr {
            border-color: rgba(255, 255, 255, 0.07) !important;
            margin: 0.8rem 0 !important;
        }

        /* ── Welcome hero ── */
        .welcome-area {
            text-align: center;
            margin-top: 2.8rem;
            margin-bottom: 1.6rem;
        }
        .welcome-area h2 {
            font-size: 2.05rem !important;
            font-weight: 600 !important;
            letter-spacing: -0.02em !important;
            color: #f8fafc !important;
            margin: 0 0 0.55rem 0 !important;
        }
        .welcome-area .sub {
            color: #94a3b8;
            font-size: 0.92rem;
            line-height: 1.55;
            max-width: 520px;
            margin: 0 auto 1rem auto;
        }
        .ticker-strip {
            display: flex;
            justify-content: center;
            flex-wrap: wrap;
            gap: 6px;
            margin-bottom: 0.5rem;
        }
        .ticker-pill {
            font-size: 0.72rem;
            font-weight: 600;
            letter-spacing: 0.04em;
            color: #93c5fd;
            background: rgba(56, 189, 248, 0.08);
            border: 1px solid rgba(56, 189, 248, 0.22);
            padding: 2px 9px;
            border-radius: 999px;
        }

        /* ── Starter prompt cards ── */
        .st-key-starter_grid .stButton > button {
            background: #141824 !important;
            border: 1px solid rgba(255, 255, 255, 0.08) !important;
            border-radius: 12px !important;
            color: #cbd5e1 !important;
            font-size: 0.84rem !important;
            line-height: 1.4 !important;
            padding: 0.75rem 0.9rem !important;
            text-align: left !important;
            min-height: 68px !important;
            white-space: normal !important;
            transition: all 0.16s ease !important;
        }
        .st-key-starter_grid .stButton > button:hover {
            background: #1a2030 !important;
            border-color: rgba(82, 88, 246, 0.55) !important;
            color: #ffffff !important;
            transform: translateY(-1px);
            box-shadow: 0 6px 18px rgba(0, 0, 0, 0.28) !important;
        }

        /* ── Chat input bar ── */
        [data-testid="stBottom"],
        [data-testid="stBottom"] > div {
            background: transparent !important;
        }
        [data-testid="stChatInput"] {
            background-color: #141824 !important;
            border: 1px solid rgba(255, 255, 255, 0.12) !important;
            border-radius: 16px !important;
            padding: 0.35rem 0.65rem !important;
            box-shadow: 0 8px 28px rgba(0, 0, 0, 0.35) !important;
        }
        [data-testid="stChatInput"] textarea {
            background: transparent !important;
            color: #f1f5f9 !important;
            font-size: 0.92rem !important;
        }
        [data-testid="stChatInput"] textarea::placeholder { color: #64748b !important; }
        [data-testid="stChatInputSubmitButton"] button {
            background: #5258f6 !important;
            border-radius: 10px !important;
            color: #ffffff !important;
        }
        [data-testid="stChatInput"]:focus-within {
            border-color: rgba(82, 88, 246, 0.65) !important;
            box-shadow: 0 0 0 2px rgba(82, 88, 246, 0.2), 0 8px 28px rgba(0, 0, 0, 0.4) !important;
        }

        /* ── Chat messages ── */
        [data-testid="stChatMessage"] {
            background: transparent !important;
            border: none !important;
            padding: 0.65rem 0.25rem !important;
        }

        /* ── Citation badge ── */
        .src-badge {
            display: inline-block;
            background: rgba(82, 88, 246, 0.22);
            color: #93c5fd;
            border: 1px solid rgba(82, 88, 246, 0.45);
            padding: 1px 7px;
            border-radius: 6px;
            font-size: 0.78em;
            font-weight: 600;
            margin: 0 2px;
        }

        /* ── Source card ── */
        .source-card {
            border-left: 3px solid #5258f6;
            padding: 0.65rem 0.85rem;
            margin-bottom: 0.7rem;
            border-radius: 8px;
            background: #141824;
            border-top: 1px solid rgba(255, 255, 255, 0.06);
            border-right: 1px solid rgba(255, 255, 255, 0.06);
            border-bottom: 1px solid rgba(255, 255, 255, 0.06);
        }
        .source-card .src-heading {
            font-weight: 600; font-size: 0.9em;
            margin-bottom: 0.35rem; color: #93c5fd;
        }
        .source-card .src-text {
            font-size: 0.85em; line-height: 1.55; color: #cbd5e1;
        }
        .source-card table.src-table {
            width: 100%; border-collapse: collapse;
            margin: 0.45rem 0; font-size: 0.83em;
        }
        .source-card table.src-table th,
        .source-card table.src-table td {
            border: 1px solid rgba(255, 255, 255, 0.1);
            padding: 4px 8px; text-align: left;
        }
        .source-card table.src-table tr:first-child td {
            font-weight: 600; background: rgba(82, 88, 246, 0.14);
        }
        .cited-pill {
            display: inline-block;
            background: rgba(35, 134, 54, 0.22); color: #3fb950;
            border: 1px solid rgba(63, 185, 80, 0.4);
            padding: 0 6px; border-radius: 10px;
            font-size: 0.76em; margin-left: 6px; font-weight: 600;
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


_LOADED_BACKEND_MTIME: float = 0.0


def _get_fresh_generator():
    """Return cached FinSightGenerator, auto-reloading whenever backend files change."""
    global _LOADED_BACKEND_MTIME
    import importlib
    import inspect

    inf_path = ROOT / "generation" / "inference.py"
    pt_path = ROOT / "generation" / "prompt_templates.py"
    disk_mtime = max(inf_path.stat().st_mtime, pt_path.stat().st_mtime)

    gen = _get_generator()
    sig_cls = inspect.signature(gen.classify_query).parameters
    sig_gen = inspect.signature(gen.generate).parameters
    needs_reload = (
        (_LOADED_BACKEND_MTIME and disk_mtime > _LOADED_BACKEND_MTIME)
        or "chat_history" not in sig_cls
        or "conversational" not in sig_gen
        or not hasattr(gen, "rewrite_with_context")
        or not hasattr(gen, "route_interactive")
        or not hasattr(gen, "stream_generate")
        or not hasattr(gen, "extract_tickers_and_year")
        or not hasattr(gen, "prepare_rag_search")
        or not hasattr(gen, "format_scope_refusal")
    )
    if needs_reload:
        import generation.inference as inf_mod
        import generation.prompt_templates as pt_mod

        importlib.reload(pt_mod)
        importlib.reload(inf_mod)
        inf_mod.FinSightGenerator._instance = None
        _get_generator.clear()
        gen = _get_generator()
    _LOADED_BACKEND_MTIME = disk_mtime
    return gen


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

_CHART_BG_SVG = (
    "data:image/svg+xml;utf8,"
    "<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 800 800' preserveAspectRatio='xMaxYMid slice'>"
    "<defs>"
    "<linearGradient id='g1' x1='0' y1='0' x2='1' y2='1'>"
    "<stop offset='0%25' stop-color='%2338bdf8' stop-opacity='0.22'/>"
    "<stop offset='100%25' stop-color='%236366f1' stop-opacity='0.06'/>"
    "</linearGradient>"
    "<linearGradient id='fade' x1='0' y1='0' x2='1' y2='0'>"
    "<stop offset='0%25' stop-color='white' stop-opacity='0'/>"
    "<stop offset='45%25' stop-color='white' stop-opacity='0.45'/>"
    "<stop offset='100%25' stop-color='white' stop-opacity='0.95'/>"
    "</linearGradient>"
    "<mask id='m'><rect width='800' height='800' fill='url(%23fade)'/></mask>"
    "</defs>"
    "<g mask='url(%23m)'>"
    "<g stroke='%2394a3b8' stroke-opacity='0.11' stroke-width='1'>"
    "<path d='M220 0V800M280 0V800M340 0V800M400 0V800M460 0V800M520 0V800M580 0V800M640 0V800M700 0V800M760 0V800'/>"
    "<path d='M200 120H800M200 200H800M200 280H800M200 360H800M200 440H800M200 520H800M200 600H800M200 680H800'/>"
    "</g>"
    "<g fill='%2338bdf8' fill-opacity='0.14' stroke='%2338bdf8' stroke-opacity='0.22' stroke-width='1.5'>"
    "<line x1='355' y1='420' x2='355' y2='540'/><rect x='349' y='450' width='12' height='60' rx='2'/>"
    "<line x1='405' y1='380' x2='405' y2='510'/><rect x='399' y='410' width='12' height='70' rx='2'/>"
    "<line x1='455' y1='400' x2='455' y2='525'/><rect x='449' y='430' width='12' height='55' rx='2'/>"
    "<line x1='505' y1='330' x2='505' y2='475'/><rect x='499' y='355' width='12' height='85' rx='2'/>"
    "<line x1='555' y1='290' x2='555' y2='450'/><rect x='549' y='320' width='12' height='90' rx='2'/>"
    "<line x1='605' y1='240' x2='605' y2='420'/><rect x='599' y='265' width='12' height='105' rx='2'/>"
    "<line x1='655' y1='210' x2='655' y2='390'/><rect x='649' y='235' width='12' height='110' rx='2'/>"
    "<line x1='705' y1='165' x2='705' y2='340'/><rect x='699' y='190' width='12' height='95' rx='2'/>"
    "<line x1='755' y1='140' x2='755' y2='315'/><rect x='749' y='165' width='12' height='100' rx='2'/>"
    "</g>"
    "<polyline fill='none' stroke='%237dd3fc' stroke-opacity='0.34' stroke-width='2.2' "
    "points='260,555 310,520 355,535 405,455 455,470 505,390 555,345 605,280 655,255 705,205 785,165'/>"
    "<polyline fill='none' stroke='%236366f1' stroke-opacity='0.24' stroke-width='1.5' "
    "points='260,605 320,585 380,570 440,540 500,505 560,465 620,420 680,385 780,330'/>"
    "</g></svg>"
)


def _render_auth(store: AuthChatStore) -> None:
    if "auth_mode" not in st.session_state:
        st.session_state.auth_mode = "login"

    # Scoped styling for the split-screen Auth page
    st.markdown(
        f"""
        <style>
        /* Hide sidebar and Streamlit chrome on auth page */
        [data-testid="stSidebar"],
        [data-testid="stSidebarCollapsedControl"],
        [data-testid="stAppDeployButton"],
        [data-testid="stToolbarActions"],
        .stDeployButton,
        #MainMenu,
        footer,
        header {{
            display: none !important;
            visibility: hidden !important;
        }}

        /* Full-bleed split viewport fitting cleanly in 100vh without scrollbar */
        html, body,
        [data-testid="stAppViewContainer"],
        section[data-testid="stMain"],
        .stApp {{
            background: #10131c !important;
            overflow-x: hidden !important;
        }}
        .block-container {{
            max-width: 100% !important;
            padding: 0 !important;
            margin: 0 !important;
        }}
        section[data-testid="stMain"] > div {{
            padding: 0 !important;
        }}
        /* Remove Streamlit's default 1rem vertical gap above the split columns */
        .block-container > div[data-testid="stVerticalBlock"] {{
            gap: 0 !important;
        }}

        /* Left hero panel with financial grid & radial glow */
        .st-key-auth_left {{
            min-height: 100vh !important;
            box-sizing: border-box !important;
            background-color: #0b0e15 !important;
            background-image:
                radial-gradient(ellipse 72% 60% at 88% 45%, rgba(56, 189, 248, 0.16) 0%, rgba(79, 70, 229, 0.09) 42%, transparent 72%),
                url("{_CHART_BG_SVG}") !important;
            background-size: cover !important;
            background-position: right center !important;
            border-right: 1px solid rgba(255, 255, 255, 0.06) !important;
            display: flex !important;
            flex-direction: column !important;
            justify-content: center !important;
            padding: 2rem 3.5rem 2rem 9% !important;
        }}

        /* Right auth panel */
        .st-key-auth_right {{
            min-height: 100vh !important;
            box-sizing: border-box !important;
            background: #10131c !important;
            display: flex !important;
            flex-direction: column !important;
            justify-content: center !important;
            align-items: center !important;
            padding: 1rem 1.5rem !important;
        }}

        /* Auth card container */
        .st-key-auth_card {{
            background: #141824 !important;
            border: 1px solid rgba(255, 255, 255, 0.09) !important;
            border-radius: 16px !important;
            box-shadow: 0 22px 55px rgba(0, 0, 0, 0.55) !important;
            padding: 1.05rem 1.25rem 1rem 1.25rem !important;
        }}
        .st-key-auth_card [data-testid="stVerticalBlock"] {{
            gap: 0.45rem !important;
        }}

        /* Pill toggle track [ Sign In | Create Account ] */
        .st-key-auth_pill_track {{
            background: #0b0e15 !important;
            border: 1px solid rgba(255, 255, 255, 0.14) !important;
            border-radius: 9999px !important;
            padding: 3px !important;
            width: fit-content !important;
            margin: 0 auto 0.35rem auto !important;
            gap: 2px !important;
        }}
        .st-key-auth_pill_track button {{
            border-radius: 9999px !important;
            padding: 0.34rem 1.05rem !important;
            font-size: 0.82rem !important;
            min-height: 0 !important;
            line-height: 1.25 !important;
            white-space: nowrap !important;
        }}
        .st-key-auth_pill_track button[kind="primary"] {{
            background: #5258f6 !important;
            color: #ffffff !important;
            border: none !important;
            font-weight: 600 !important;
            box-shadow: 0 2px 10px rgba(82, 88, 246, 0.45) !important;
        }}
        .st-key-auth_pill_track button[kind="secondary"] {{
            background: transparent !important;
            color: #9aa4b8 !important;
            border: none !important;
            font-weight: 500 !important;
            box-shadow: none !important;
        }}
        .st-key-auth_pill_track button[kind="secondary"]:hover {{
            color: #e2e8f0 !important;
            background: rgba(255, 255, 255, 0.04) !important;
        }}

        /* Form inputs inside auth card */
        .st-key-auth_card .stTextInput input {{
            background-color: #0b0e15 !important;
            color: #f1f5f9 !important;
            border: 1px solid rgba(255, 255, 255, 0.12) !important;
            border-radius: 8px !important;
            padding: 0.48rem 0.78rem !important;
            font-size: 0.88rem !important;
        }}
        .st-key-auth_card .stTextInput input::placeholder {{
            color: #5b6478 !important;
        }}
        .st-key-auth_card .stTextInput input:focus {{
            border-color: #5258f6 !important;
            box-shadow: 0 0 0 2px rgba(82, 88, 246, 0.25) !important;
        }}
        .st-key-auth_card .stTextInput label {{
            color: #a1abbf !important;
            font-size: 0.8rem !important;
            font-weight: 500 !important;
            margin-bottom: 0.15rem !important;
        }}

        /* Continue / Create Account primary CTA */
        .st-key-auth_card div[data-testid="stFormSubmitButton"] > button {{
            background: #5258f6 !important;
            color: #ffffff !important;
            border: none !important;
            border-radius: 8px !important;
            padding: 0.52rem 1rem !important;
            font-weight: 600 !important;
            font-size: 0.9rem !important;
            box-shadow: 0 4px 14px rgba(82, 88, 246, 0.35) !important;
            transition: all 0.2s ease !important;
            margin-top: 0.15rem !important;
        }}
        .st-key-auth_card div[data-testid="stFormSubmitButton"] > button:hover {{
            background: #6369ff !important;
            box-shadow: 0 6px 20px rgba(82, 88, 246, 0.48) !important;
            transform: translateY(-1px) !important;
        }}

        /* Continue with Demo Account button */
        .st-key-auth_card div[data-testid="stButton"] > button[kind="secondary"] {{
            background: rgba(255, 255, 255, 0.02) !important;
            color: #e2e8f0 !important;
            border: 1px solid rgba(255, 255, 255, 0.14) !important;
            border-radius: 8px !important;
            padding: 0.5rem 1rem !important;
            font-weight: 500 !important;
            font-size: 0.86rem !important;
            transition: all 0.2s ease !important;
        }}
        .st-key-auth_card div[data-testid="stButton"] > button[kind="secondary"]:hover {{
            background: rgba(255, 255, 255, 0.06) !important;
            border-color: rgba(255, 255, 255, 0.26) !important;
            color: #ffffff !important;
        }}

        /* Responsive stacking on narrow viewports */
        @media (max-width: 900px) {{
            .st-key-auth_left {{
                min-height: auto !important;
                padding: 2rem 1.5rem !important;
                border-right: none !important;
                border-bottom: 1px solid rgba(255, 255, 255, 0.06) !important;
            }}
            .st-key-auth_right {{
                min-height: auto !important;
                padding: 1.75rem 1rem 2.5rem 1rem !important;
            }}
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )

    left_col, right_col = st.columns([1.08, 1], gap=None, vertical_alignment="top")

    # ── LEFT PANEL: Institutional hero ─────────────────────────────────
    with left_col:
        with st.container(key="auth_left"):
            brand_icon = _logo_img_html(
                42, "box-shadow: 0 6px 20px rgba(56, 189, 248, 0.25);"
            )
            st.markdown(
                f"""
                <div style="max-width: 500px;">
                    <div style="display: flex; align-items: center; gap: 14px; margin-bottom: 2.1rem;">
                        {brand_icon}
                        <span style="font-size: 1.48rem; font-weight: 700; color: #f8fafc; letter-spacing: -0.02em;">
                            FinSight AI
                        </span>
                    </div>
                    <h1 style="font-size: clamp(2.1rem, 3.3vw, 3.05rem); font-weight: 700; line-height: 1.14; color: #f8fafc; margin: 0 0 1.85rem 0; letter-spacing: -0.025em;">
                        Institutional-grade<br>SEC 10-K intelligence
                    </h1>
                    <div style="display: flex; flex-direction: column; gap: 0.9rem; color: #a1abbf; font-size: 1.02rem; line-height: 1.5;">
                        <div style="display: flex; align-items: center; gap: 12px;">
                            <span style="color: #6b768c; font-size: 1.2rem; line-height: 1;">•</span>
                            <span>Deep AI-powered document analysis</span>
                        </div>
                        <div style="display: flex; align-items: center; gap: 12px;">
                            <span style="color: #6b768c; font-size: 1.2rem; line-height: 1;">•</span>
                            <span>Real-time market sentiment insights</span>
                        </div>
                        <div style="display: flex; align-items: center; gap: 12px;">
                            <span style="color: #6b768c; font-size: 1.2rem; line-height: 1;">•</span>
                            <span>Automated financial statement extraction</span>
                        </div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    # ── RIGHT PANEL: Centered auth card ────────────────────────────────
    with right_col:
        with st.container(
            key="auth_right",
            horizontal_alignment="center",
            vertical_alignment="center",
        ):
            center_icon = _logo_img_html(
                44,
                "margin: 0 auto 10px auto; box-shadow: 0 8px 24px rgba(82, 88, 246, 0.35);",
            )
            st.markdown(
                f"""
                <div style="text-align: center; margin-bottom: 0.9rem;">
                    {center_icon}
                    <h2 style="font-size: 1.58rem; font-weight: 700; color: #f8fafc; margin: 0 0 2px 0; letter-spacing: -0.025em;">
                        FinSight AI
                    </h2>
                    <p style="color: #8e98ab; font-size: 0.84rem; margin: 0;">
                        AI-powered SEC 10-K financial research assistant
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )

            with st.container(border=True, width=392, key="auth_card"):
                is_login = st.session_state.auth_mode == "login"

                # Pill toggle inside card
                with st.container(
                    horizontal=True,
                    horizontal_alignment="center",
                    gap=None,
                    key="auth_pill_track",
                ):
                    if st.button(
                        "Sign In",
                        key="tab_login",
                        type="primary" if is_login else "secondary",
                    ):
                        st.session_state.auth_mode = "login"
                        st.rerun()
                    if st.button(
                        "Create Account",
                        key="tab_register",
                        type="secondary" if is_login else "primary",
                    ):
                        st.session_state.auth_mode = "register"
                        st.rerun()

                if is_login:
                    st.markdown(
                        """
                        <div style="text-align: center; margin: 0.35rem 0 0.55rem 0;">
                            <h3 style="font-size: 1.12rem; font-weight: 600; color: #f8fafc; margin: 0 0 2px 0;">
                                Welcome back
                            </h3>
                            <p style="color: #7d8699; font-size: 0.78rem; margin: 0;">
                                Enter your credentials to continue
                            </p>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

                    with st.form("login_form", border=False, clear_on_submit=False):
                        email = st.text_input("Email address", placeholder="you@example.com")
                        pwd = st.text_input(
                            "Password", type="password", placeholder="Password"
                        )
                        submit = st.form_submit_button(
                            "Continue", type="primary", use_container_width=True
                        )
                        if submit:
                            user = store.authenticate_user(email, pwd)
                            if user:
                                st.session_state.user = user
                                st.session_state.active_session = None
                                st.rerun()
                            else:
                                st.error("Invalid email or password.")

                    st.markdown(
                        """
                        <div style="display: flex; align-items: center; text-align: center; margin: 0.45rem 0;">
                            <div style="flex-grow: 1; height: 1px; background: rgba(255, 255, 255, 0.08);"></div>
                            <span style="padding: 0 10px; color: #64748b; font-size: 0.76rem;">or</span>
                            <div style="flex-grow: 1; height: 1px; background: rgba(255, 255, 255, 0.08);"></div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

                    if st.button(
                        "⚡ Continue with Demo Account",
                        key="btn_demo",
                        type="secondary",
                        use_container_width=True,
                    ):
                        user = store.authenticate_user("demo@finsight.ai", "finsight123")
                        if user:
                            st.session_state.user = user
                            st.session_state.active_session = None
                            st.rerun()

                else:
                    st.markdown(
                        """
                        <div style="text-align: center; margin: 0.65rem 0 0.85rem 0;">
                            <h3 style="font-size: 1.18rem; font-weight: 600; color: #f8fafc; margin: 0 0 3px 0;">
                                Create an account
                            </h3>
                            <p style="color: #7d8699; font-size: 0.8rem; margin: 0;">
                                Start your SEC 10-K financial research
                            </p>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

                    with st.form("register_form", border=False, clear_on_submit=False):
                        name = st.text_input("Full name", placeholder="Ada Lovelace")
                        new_email = st.text_input(
                            "Email address", placeholder="you@example.com"
                        )
                        new_pwd = st.text_input(
                            "Password (min 6 characters)",
                            type="password",
                            placeholder="Password",
                        )
                        reg = st.form_submit_button(
                            "Create Account", type="primary", use_container_width=True
                        )
                        if reg:
                            ok, msg = store.register_user(name, new_email, new_pwd)
                            if ok:
                                st.success(msg)
                                st.session_state.auth_mode = "login"
                                time.sleep(1)
                                st.rerun()
                            else:
                                st.error(msg)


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
        # ── Brand header ──
        sb_icon = _logo_img_html(28)
        st.markdown(
            f'<div style="display:flex;align-items:center;gap:9px;padding:0.3rem 0 0.9rem 0;">'
            f'{sb_icon}'
            f'<span style="font-size:1.1rem;font-weight:700;color:#f0f2f5;letter-spacing:-0.01em;">FinSight AI</span>'
            f'</div>',
            unsafe_allow_html=True,
        )
        # ── User profile card ──
        initials = "".join(p[0].upper() for p in user["name"].split()[:2]) or "FA"
        st.markdown(
            f'<div class="sb-user-card">'
            f'<div class="sb-avatar">{_escape_html(initials)}</div>'
            f'<div class="sb-user-meta">'
            f'<div class="sb-user-name">{_escape_html(user["name"])}</div>'
            f'<div class="sb-user-email">{_escape_html(user["email"])}</div>'
            f'</div>'
            f'</div>',
            unsafe_allow_html=True,
        )

        # ── Sign Out ──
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
    assistant_avatar = _get_logo_icon()

    # ── Welcome screen (empty conversation) ──
    if not messages:
        welcome_icon = _logo_img_html(
            62,
            "margin: 0 auto 18px auto; box-shadow: 0 10px 30px rgba(82,88,246,0.38);",
        )
        ticker_pills = "".join(
            f'<span class="ticker-pill">{t}</span>'
            for t in ("AAPL", "MSFT", "AMZN", "GOOGL", "META", "NVDA", "FY2023–2024")
        )
        st.markdown(
            f'<div class="welcome-area">'
            f'{welcome_icon}'
            f'<h2>What would you like to know?</h2>'
            f'<p class="sub">Ask about revenue, margins, risks, or any details '
            f'from Apple, Microsoft, Amazon, Alphabet, Meta, or NVIDIA SEC 10-K filings.</p>'
            f'<div class="ticker-strip">{ticker_pills}</div>'
            f'</div>',
            unsafe_allow_html=True,
        )
        # Clean 2-row readable starter prompt cards (no awkward truncation)
        with st.container(key="starter_grid"):
            row1 = st.columns(3)
            for idx, (col, q) in enumerate(zip(row1, EXAMPLE_QUERIES[:3])):
                if col.button(q, key=f"starter_{idx}", use_container_width=True):
                    st.session_state.pending_prompt = q
                    st.rerun()
            if len(EXAMPLE_QUERIES) > 3:
                row2 = st.columns(2)
                for idx, (col, q) in enumerate(zip(row2, EXAMPLE_QUERIES[3:]), start=3):
                    if col.button(q, key=f"starter_{idx}", use_container_width=True):
                        st.session_state.pending_prompt = q
                        st.rerun()
        # Still show chat_input even on welcome screen
        _handle_input(store, user, session_id, messages)
        return

    # ── Render history ──
    for msg in messages:
        avatar = assistant_avatar if msg["role"] == "assistant" else None
        with st.chat_message(msg["role"], avatar=avatar):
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


_TICKER_DISPLAY = {
    "AAPL": "Apple",
    "MSFT": "Microsoft",
    "AMZN": "Amazon",
    "GOOGL": "Alphabet Google",
    "META": "Meta Platforms",
    "NVDA": "NVIDIA",
}


def _scope_query_for_ticker(search_query: str, target_ticker: str) -> str:
    """Scope a multi-company query cleanly to one target company for accurate retrieval."""
    q = search_query
    for pat, _ in COMPANY_PATTERNS:
        q = re.sub(pat + r"(?:'s|s')?", "", q, flags=re.IGNORECASE)
    q = re.sub(r"\b(?:compare|versus|vs\.?|between|and|with)\b", " ", q, flags=re.IGNORECASE)
    q = re.sub(r"\s+", " ", q).strip(" ,.'?")
    label = _TICKER_DISPLAY.get(target_ticker, target_ticker)
    return f"{label} {q}".strip()


def _retrieve_balanced(
    retriever: Any,
    search_query: str,
    tickers: List[str],
    fiscal_year: Optional[int],
    section: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """Retrieve chunks across single, multi-company, or open-corpus queries."""
    if len(tickers) > 1:
        k_each = max(2, 4 // len(tickers))
        per_ticker: List[List[Dict[str, Any]]] = []
        for t in tickers:
            sub_q = _scope_query_for_ticker(search_query, t)
            t_chunks = retriever.retrieve(
                query=sub_q,
                k=k_each,
                ticker=t,
                fiscal_year=fiscal_year,
                section=section,
                hybrid=True,
                rerank=False,
            )
            if not t_chunks and (fiscal_year is not None or section is not None):
                t_chunks = retriever.retrieve(
                    query=sub_q,
                    k=k_each,
                    ticker=t,
                    fiscal_year=None,
                    section=None,
                    hybrid=True,
                    rerank=False,
                )
            per_ticker.append(t_chunks)

        # Round-robin interleave so every company sits in top context slots
        combined: List[Dict[str, Any]] = []
        seen_ids = set()
        for idx in range(k_each):
            for bucket in per_ticker:
                if idx < len(bucket):
                    ch = bucket[idx]
                    cid = ch.get("chunk_id") or id(ch)
                    if cid not in seen_ids:
                        seen_ids.add(cid)
                        combined.append(ch)
        return combined

    single_ticker = tickers[0] if len(tickers) == 1 else None
    top_k = 5 if single_ticker else 6
    chunks = retriever.retrieve(
        query=search_query,
        k=top_k,
        ticker=single_ticker,
        fiscal_year=fiscal_year,
        section=section,
        hybrid=True,
        rerank=False,
    )
    if not chunks and (fiscal_year is not None or section is not None):
        chunks = retriever.retrieve(
            query=search_query,
            k=top_k,
            ticker=single_ticker,
            fiscal_year=None,
            section=None,
            hybrid=True,
            rerank=False,
        )
    return chunks


def _consume_stream(stream_iter: Any, placeholder: Any) -> Dict[str, Any]:
    """Stream tokens live into a Streamlit placeholder and return the final result dict."""
    acc: List[str] = []
    final_res: Dict[str, Any] = {}
    for ev in stream_iter:
        if ev.get("type") == "token":
            acc.append(ev.get("text", ""))
            placeholder.markdown("".join(acc) + " ▌")
        elif ev.get("type") == "final":
            final_res = ev.get("result", {})
    return final_res


def _handle_input(
    store: AuthChatStore,
    user: Dict[str, Any],
    session_id: int,
    messages: List[Dict[str, Any]],
) -> None:
    """Render chat_input and process any pending or new prompt."""
    pending = st.session_state.pop("pending_prompt", None)
    typed = st.chat_input("Ask about SEC 10-K filings, comparisons, or finance concepts…")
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

    # ── Build recent conversation history for context continuity ──
    chat_history = [
        {"role": m["role"], "content": m["content"]}
        for m in messages[-10:]
        if m.get("role") in ("user", "assistant")
        and m.get("content")
        and not m.get("metadata", {}).get("is_refusal")
    ]

    # ── Generate answer ──
    with st.chat_message("assistant", avatar=_get_logo_icon()):
        generator = _get_fresh_generator()
        route = generator.route_interactive(prompt, chat_history=chat_history)

        if route == "refuse":
            refusal_msg = generator.format_scope_refusal(prompt)
            st.warning(refusal_msg)
            store.add_message(
                session_id, "assistant", refusal_msg, metadata={"is_refusal": True}
            )
            st.rerun()
            return

        if route in ("greeting", "general_finance"):
            placeholder = st.empty()
            result = _consume_stream(
                generator.stream_general_finance(prompt, chat_history=chat_history),
                placeholder,
            )
            answer = result.get("answer", "")
            is_refusal = bool(result.get("is_refusal"))
            meta = {"is_refusal": is_refusal}
            if is_refusal:
                placeholder.warning(answer)
            else:
                placeholder.markdown(_badge_html(answer), unsafe_allow_html=True)
            store.add_message(session_id, "assistant", answer, metadata=meta)
            st.rerun()
            return

        with st.spinner("Understanding context & searching filings…"):
            search_query = generator.rewrite_with_context(
                prompt, chat_history=chat_history
            )
            retrieval_query, section_hint = generator.prepare_rag_search(search_query)
            tickers, fiscal_year = generator.extract_tickers_and_year(search_query)

            try:
                retriever = _get_retriever()
                chunks = _retrieve_balanced(
                    retriever, retrieval_query, tickers, fiscal_year, section=section_hint
                )
            except Exception as exc:
                err = f"Sorry, I encountered a retrieval error: {exc}"
                st.error(err)
                store.add_message(session_id, "assistant", err, metadata={"is_refusal": True})
                return

        placeholder = st.empty()
        result = _consume_stream(
            generator.stream_generate(
                question=search_query,
                context_chunks=chunks,
                chat_history=chat_history,
                conversational=True,
            ),
            placeholder,
        )

        answer = result.get("answer", "")
        is_refusal = bool(result.get("is_refusal"))
        meta = {"is_refusal": is_refusal}

        if is_refusal:
            placeholder.warning(answer)
            store.add_message(session_id, "assistant", answer, metadata=meta)
        else:
            placeholder.markdown(_badge_html(answer), unsafe_allow_html=True)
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

    _apply_chat_styles()
    session_id = _render_sidebar(store, user)
    _render_chat(store, user, session_id)


if __name__ == "__main__":
    main()
