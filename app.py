"""Distinctive Streamlit interface for multimodal toxic-content classification."""

from __future__ import annotations

import hashlib
import html
import json
import logging
from io import BytesIO

import pandas as pd
import streamlit as st
import torch
from PIL import Image, UnidentifiedImageError

from classifier import ClassificationResult, ToxicityClassifier
from config import (
    ADAPTER_DIR,
    APP_ICON,
    APP_TITLE,
    CAPTION_MODEL_NAME,
    DATABASE_PATH,
    LABEL_DISPLAY_NAMES,
    MAX_IMAGE_SIZE_MB,
    OFFICIAL_TEST_METRICS_PATH,
    RUN_METADATA_PATH,
    SUPPORTED_IMAGE_EXTENSIONS,
)
from database import initialize_database, load_records, save_classification
from imagecaption import ImageCaptioner, generate_caption
from preprocessing import prepare_text

LOGGER = logging.getLogger(__name__)


st.set_page_config(
    page_title=APP_TITLE,
    page_icon=APP_ICON,
    layout="wide",
    initial_sidebar_state="collapsed",
)

initialize_database()


@st.cache_resource(show_spinner=False)
def get_classifier() -> ToxicityClassifier:
    """Load DistilBERT and the LoRA adapter once per Streamlit process."""

    return ToxicityClassifier()


@st.cache_resource(show_spinner=False)
def get_captioner() -> ImageCaptioner:
    """Load BLIP-2 only when the image workflow is used."""

    return ImageCaptioner()


def inject_interface_css() -> None:
    """Apply the project-specific visual system without extra UI packages."""

    st.markdown(
        """
        <style>
        :root {
            --bg-0: #070b16;
            --bg-1: #0a1122;
            --panel: rgba(15, 25, 48, 0.84);
            --panel-strong: #111d36;
            --line: rgba(133, 164, 210, 0.20);
            --cyan: #47e8ff;
            --cyan-soft: #b8f7ff;
            --violet: #8d7dff;
            --green: #55e6a5;
            --red: #ff6b7d;
            --amber: #ffc768;
            --text: #f4f8ff;
            --muted: #98a8c2;
        }

        html, body, [class*="css"] {
            font-family: Inter, ui-sans-serif, system-ui, -apple-system,
                         BlinkMacSystemFont, "Segoe UI", sans-serif;
        }

        .stApp {
            color: var(--text);
            background:
                radial-gradient(circle at 12% 6%, rgba(71, 232, 255, 0.12), transparent 26rem),
                radial-gradient(circle at 91% 10%, rgba(141, 125, 255, 0.14), transparent 28rem),
                linear-gradient(145deg, var(--bg-0), var(--bg-1) 55%, #080d1a);
        }

        .stApp::before {
            content: "";
            position: fixed;
            inset: 0;
            pointer-events: none;
            opacity: 0.28;
            background-image:
                linear-gradient(rgba(122, 162, 214, 0.035) 1px, transparent 1px),
                linear-gradient(90deg, rgba(122, 162, 214, 0.035) 1px, transparent 1px);
            background-size: 34px 34px;
            mask-image: linear-gradient(to bottom, black, transparent 88%);
        }

        [data-testid="stHeader"], [data-testid="stToolbar"],
        [data-testid="stDecoration"], footer, #MainMenu {
            display: none !important;
        }

        [data-testid="stSidebar"] {
            display: none !important;
        }

        .block-container {
            max-width: 1460px;
            padding: 2.1rem 3.2rem 5rem;
        }

        h1, h2, h3, h4, p, label, div {
            color: inherit;
        }

        .hero-shell {
            position: relative;
            overflow: hidden;
            padding: 2.35rem 2.6rem 2rem;
            border: 1px solid var(--line);
            border-radius: 28px;
            background:
                linear-gradient(120deg, rgba(18, 31, 59, 0.97), rgba(10, 18, 36, 0.92)),
                radial-gradient(circle at 80% 20%, rgba(71, 232, 255, 0.19), transparent 20rem);
            box-shadow: 0 28px 75px rgba(0, 0, 0, 0.38);
            margin-bottom: 1.15rem;
        }

        .hero-shell::after {
            content: "06";
            position: absolute;
            right: 2rem;
            top: -2.5rem;
            font-size: 13rem;
            line-height: 1;
            font-weight: 900;
            letter-spacing: -0.08em;
            color: rgba(109, 232, 255, 0.045);
        }

        .hero-kicker {
            display: inline-flex;
            gap: 0.55rem;
            align-items: center;
            padding: 0.42rem 0.72rem;
            border: 1px solid rgba(71, 232, 255, 0.27);
            border-radius: 999px;
            color: var(--cyan-soft);
            background: rgba(71, 232, 255, 0.075);
            font-size: 0.73rem;
            font-weight: 750;
            letter-spacing: 0.13em;
            text-transform: uppercase;
        }

        .hero-title {
            margin: 0.95rem 0 0.25rem;
            font-size: clamp(2.8rem, 5vw, 5.35rem);
            line-height: 0.98;
            letter-spacing: -0.055em;
            font-weight: 850;
            color: var(--text);
        }

        .hero-title span {
            color: var(--cyan);
            text-shadow: 0 0 28px rgba(71, 232, 255, 0.34);
        }

        .hero-copy {
            max-width: 820px;
            margin: 0.8rem 0 1.25rem;
            color: var(--muted);
            font-size: 1rem;
            line-height: 1.7;
        }

        .pipeline-strip {
            display: flex;
            flex-wrap: wrap;
            align-items: center;
            gap: 0.48rem;
            color: #d7e6fb;
            font-size: 0.78rem;
            font-weight: 750;
            letter-spacing: 0.055em;
            text-transform: uppercase;
        }

        .pipe-node {
            padding: 0.46rem 0.7rem;
            border-radius: 9px;
            border: 1px solid var(--line);
            background: rgba(6, 12, 25, 0.58);
        }

        .pipe-arrow { color: var(--cyan); }

        .status-grid {
            display: grid;
            grid-template-columns: repeat(3, minmax(0, 1fr));
            gap: 0.75rem;
            margin: 0.9rem 0 1.05rem;
        }

        .status-card, .kpi-card, .info-card, .verdict-card {
            border: 1px solid var(--line);
            background: var(--panel);
            border-radius: 18px;
            box-shadow: 0 15px 38px rgba(0, 0, 0, 0.19);
            backdrop-filter: blur(16px);
        }

        .status-card {
            padding: 0.95rem 1.05rem;
        }

        .status-label, .kpi-label {
            color: var(--muted);
            font-size: 0.69rem;
            letter-spacing: 0.12em;
            text-transform: uppercase;
            font-weight: 750;
        }

        .status-value {
            margin-top: 0.25rem;
            color: var(--text);
            font-size: 0.95rem;
            font-weight: 720;
            white-space: nowrap;
            overflow: hidden;
            text-overflow: ellipsis;
        }

        .status-dot {
            display: inline-block;
            width: 0.48rem;
            height: 0.48rem;
            margin-right: 0.44rem;
            border-radius: 999px;
            background: var(--green);
            box-shadow: 0 0 14px rgba(85, 230, 165, 0.72);
        }

        div[role="radiogroup"] {
            width: fit-content;
            display: flex;
            flex-wrap: wrap;
            gap: 0.35rem;
            padding: 0.37rem;
            border: 1px solid var(--line);
            border-radius: 15px;
            background: rgba(6, 12, 25, 0.68);
            margin: 0 0 1.6rem;
        }

        div[role="radiogroup"] label {
            min-height: 2.55rem;
            padding: 0.5rem 0.85rem !important;
            border-radius: 11px;
            transition: 160ms ease;
        }

        div[role="radiogroup"] label:hover {
            background: rgba(71, 232, 255, 0.08);
        }

        div[role="radiogroup"] label:has(input:checked) {
            background: linear-gradient(110deg, rgba(71, 232, 255, 0.22), rgba(141, 125, 255, 0.18));
            box-shadow: inset 0 0 0 1px rgba(71, 232, 255, 0.29);
        }

        div[role="radiogroup"] [data-testid="stMarkdownContainer"] p {
            font-size: 0.78rem;
            font-weight: 760;
            letter-spacing: 0.055em;
            text-transform: uppercase;
        }

        .section-eyebrow {
            color: var(--cyan);
            font-size: 0.72rem;
            font-weight: 800;
            letter-spacing: 0.15em;
            text-transform: uppercase;
            margin-bottom: 0.33rem;
        }

        .section-title {
            margin: 0;
            color: var(--text);
            font-size: clamp(1.8rem, 3vw, 2.65rem);
            line-height: 1.08;
            letter-spacing: -0.035em;
        }

        .section-copy {
            max-width: 790px;
            margin: 0.58rem 0 1.4rem;
            color: var(--muted);
            line-height: 1.65;
        }

        [data-testid="stVerticalBlockBorderWrapper"] {
            border: 1px solid var(--line) !important;
            border-radius: 20px !important;
            background: rgba(15, 25, 48, 0.73) !important;
            box-shadow: 0 18px 44px rgba(0, 0, 0, 0.2);
        }

        [data-testid="stTextArea"] textarea,
        [data-testid="stTextInput"] input,
        [data-baseweb="select"] > div {
            color: var(--text) !important;
            background: rgba(5, 11, 24, 0.84) !important;
            border: 1px solid rgba(133, 164, 210, 0.22) !important;
            border-radius: 14px !important;
        }

        [data-testid="stTextArea"] textarea:focus,
        [data-testid="stTextInput"] input:focus {
            border-color: rgba(71, 232, 255, 0.75) !important;
            box-shadow: 0 0 0 3px rgba(71, 232, 255, 0.09) !important;
        }

        [data-testid="stFileUploader"] {
            border: 1px dashed rgba(71, 232, 255, 0.36);
            border-radius: 18px;
            padding: 0.4rem;
            background: rgba(5, 11, 24, 0.48);
        }

        .stButton > button,
        [data-testid="stFormSubmitButton"] > button,
        .stDownloadButton > button {
            min-height: 3rem;
            border: 1px solid rgba(71, 232, 255, 0.4) !important;
            border-radius: 13px !important;
            color: #06111b !important;
            background: linear-gradient(105deg, #55edff, #8d7dff) !important;
            font-weight: 820 !important;
            letter-spacing: 0.015em;
            box-shadow: 0 11px 28px rgba(71, 232, 255, 0.15);
            transition: transform 150ms ease, box-shadow 150ms ease;
        }

        .stButton > button:hover,
        [data-testid="stFormSubmitButton"] > button:hover,
        .stDownloadButton > button:hover {
            transform: translateY(-1px);
            box-shadow: 0 14px 34px rgba(71, 232, 255, 0.25);
        }

        .info-card {
            padding: 1.18rem 1.25rem;
            margin-bottom: 0.72rem;
        }

        .info-card h4 {
            margin: 0 0 0.45rem;
            color: var(--text);
            font-size: 0.98rem;
        }

        .info-card p, .info-card li {
            color: var(--muted);
            font-size: 0.88rem;
            line-height: 1.58;
        }

        .info-card ul {
            margin: 0.35rem 0 0;
            padding-left: 1.15rem;
        }

        .verdict-card {
            position: relative;
            overflow: hidden;
            padding: 1.35rem 1.45rem;
            margin: 1.25rem 0 0.9rem;
        }

        .verdict-card.toxic {
            border-color: rgba(255, 107, 125, 0.4);
            background: linear-gradient(130deg, rgba(77, 24, 39, 0.88), rgba(28, 24, 46, 0.86));
        }

        .verdict-card.safe {
            border-color: rgba(85, 230, 165, 0.36);
            background: linear-gradient(130deg, rgba(16, 58, 49, 0.84), rgba(17, 29, 54, 0.88));
        }

        .verdict-kicker {
            color: var(--muted);
            font-size: 0.69rem;
            letter-spacing: 0.13em;
            text-transform: uppercase;
            font-weight: 800;
        }

        .verdict-name {
            margin-top: 0.18rem;
            font-size: clamp(2.05rem, 4vw, 3.25rem);
            line-height: 1;
            letter-spacing: -0.045em;
            font-weight: 900;
        }

        .toxic .verdict-name { color: var(--red); }
        .safe .verdict-name { color: var(--green); }

        .verdict-detail {
            margin-top: 0.58rem;
            color: #d6e1f2;
            font-size: 0.9rem;
        }

        .signal-grid {
            display: grid;
            grid-template-columns: repeat(2, minmax(0, 1fr));
            gap: 0.72rem;
            margin: 0.8rem 0 1rem;
        }

        .signal-card {
            padding: 0.92rem 1rem 0.88rem;
            border: 1px solid var(--line);
            border-radius: 15px;
            background: rgba(10, 18, 36, 0.74);
        }

        .signal-head {
            display: flex;
            justify-content: space-between;
            gap: 1rem;
            align-items: baseline;
            margin-bottom: 0.55rem;
        }

        .signal-name {
            font-size: 0.84rem;
            font-weight: 760;
            color: #eaf2ff;
        }

        .signal-score {
            font-size: 0.82rem;
            font-variant-numeric: tabular-nums;
            color: var(--cyan-soft);
            font-weight: 780;
        }

        .signal-track {
            position: relative;
            height: 0.56rem;
            overflow: visible;
            border-radius: 999px;
            background: rgba(126, 150, 190, 0.15);
        }

        .signal-fill {
            height: 100%;
            border-radius: 999px;
            background: linear-gradient(90deg, var(--cyan), var(--violet));
            box-shadow: 0 0 14px rgba(71, 232, 255, 0.22);
        }

        .signal-fill.detected {
            background: linear-gradient(90deg, #ff946f, var(--red));
            box-shadow: 0 0 14px rgba(255, 107, 125, 0.25);
        }

        .threshold-marker {
            position: absolute;
            top: -0.22rem;
            width: 2px;
            height: 1rem;
            border-radius: 2px;
            background: white;
            opacity: 0.78;
        }

        .signal-foot {
            display: flex;
            justify-content: space-between;
            margin-top: 0.47rem;
            color: var(--muted);
            font-size: 0.68rem;
        }

        .caption-box {
            padding: 1.05rem 1.15rem;
            border-left: 3px solid var(--cyan);
            border-radius: 4px 14px 14px 4px;
            background: rgba(71, 232, 255, 0.07);
            color: #eaf7ff;
            font-size: 1.02rem;
            line-height: 1.65;
        }

        .kpi-grid {
            display: grid;
            grid-template-columns: repeat(4, minmax(0, 1fr));
            gap: 0.72rem;
            margin: 0.3rem 0 1rem;
        }

        .kpi-card { padding: 1rem 1.1rem; }
        .kpi-value {
            margin-top: 0.22rem;
            color: var(--text);
            font-size: 1.72rem;
            line-height: 1;
            font-weight: 850;
            letter-spacing: -0.035em;
        }

        .architecture-flow {
            display: grid;
            grid-template-columns: 1fr auto 1fr auto 1fr auto 1fr;
            align-items: center;
            gap: 0.58rem;
            margin: 0.4rem 0 1.3rem;
        }

        .architecture-node {
            min-height: 8.6rem;
            padding: 1rem;
            border: 1px solid var(--line);
            border-radius: 17px;
            background: var(--panel);
        }

        .architecture-index {
            color: var(--cyan);
            font-size: 0.68rem;
            font-weight: 850;
            letter-spacing: 0.13em;
        }

        .architecture-node h4 {
            margin: 0.55rem 0 0.35rem;
            color: var(--text);
        }

        .architecture-node p {
            margin: 0;
            color: var(--muted);
            font-size: 0.8rem;
            line-height: 1.45;
        }

        .architecture-arrow {
            color: var(--cyan);
            font-size: 1.5rem;
        }

        [data-testid="stDataFrame"] {
            border: 1px solid var(--line);
            border-radius: 16px;
            overflow: hidden;
        }

        [data-testid="stAlert"] {
            border-radius: 14px;
            border: 1px solid var(--line);
        }

        @media (max-width: 900px) {
            .block-container { padding: 1.2rem 1rem 3rem; }
            .hero-shell { padding: 1.5rem 1.35rem; border-radius: 20px; }
            .hero-shell::after { display: none; }
            .status-grid, .kpi-grid, .signal-grid { grid-template-columns: 1fr; }
            .architecture-flow { grid-template-columns: 1fr; }
            .architecture-arrow { transform: rotate(90deg); text-align: center; }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def safe(value: object) -> str:
    return html.escape(str(value))


def render_brand_header() -> None:
    st.markdown(
        """
        <section class="hero-shell">
            <div class="hero-kicker">Cellula Technologies · NLP Internship · Task 1</div>
            <div class="hero-title">SENTINEL<span>//6</span></div>
            <div class="hero-copy">
                A multimodal toxicity intelligence console powered by a LoRA-adapted
                DistilBERT classifier and BLIP-2 visual captioning. Six independent
                safety signals, one auditable CSV evidence trail.
            </div>
            <div class="pipeline-strip">
                <span class="pipe-node">Text</span>
                <span class="pipe-node">Image</span>
                <span class="pipe-arrow">→</span>
                <span class="pipe-node">BLIP-2</span>
                <span class="pipe-arrow">→</span>
                <span class="pipe-node">DistilBERT + LoRA</span>
                <span class="pipe-arrow">→</span>
                <span class="pipe-node">6-label verdict</span>
                <span class="pipe-arrow">→</span>
                <span class="pipe-node">CSV vault</span>
            </div>
        </section>
        """,
        unsafe_allow_html=True,
    )


def render_status_grid() -> None:
    adapter_ready = (
        (ADAPTER_DIR / "adapter_config.json").is_file()
        and (ADAPTER_DIR / "adapter_model.safetensors").is_file()
    )
    adapter_value = "Adapter online" if adapter_ready else "Adapter missing"
    device = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU mode"
    database_value = f"{DATABASE_PATH.name} · auto-sync"

    st.markdown(
        f"""
        <div class="status-grid">
            <div class="status-card">
                <div class="status-label">Model state</div>
                <div class="status-value"><span class="status-dot"></span>{safe(adapter_value)}</div>
            </div>
            <div class="status-card">
                <div class="status-label">Inference engine</div>
                <div class="status-value">{safe(device)}</div>
            </div>
            <div class="status-card">
                <div class="status-label">Evidence store</div>
                <div class="status-value">{safe(database_value)}</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_section_header(eyebrow: str, title: str, copy: str) -> None:
    st.markdown(
        f"""
        <div class="section-eyebrow">{safe(eyebrow)}</div>
        <h2 class="section-title">{safe(title)}</h2>
        <p class="section-copy">{safe(copy)}</p>
        """,
        unsafe_allow_html=True,
    )


def render_operation_error(exc: Exception) -> None:
    """Show a clean user-facing error while keeping tracebacks in server logs."""

    error_reference = hashlib.sha256(
        f"{type(exc).__name__}:{exc}".encode("utf-8", errors="replace")
    ).hexdigest()[:8].upper()
    LOGGER.exception("Operation failed [%s]", error_reference)

    if isinstance(exc, ValueError):
        st.error(str(exc))
    else:
        st.error(
            "The operation could not be completed. "
            f"Please check the terminal log using reference {error_reference}."
        )


def friendly_device_label(device: str) -> str:
    """Convert backend device identifiers into presentation-friendly wording."""

    normalized = str(device).strip().lower()
    if normalized.startswith("cuda"):
        return "GPU accelerated"
    if normalized.startswith("mps"):
        return "Apple GPU accelerated"
    return "CPU inference"


def format_label_list(labels: tuple[str, ...]) -> str:
    if not labels:
        return "No toxicity labels crossed their calibrated thresholds."
    return ", ".join(LABEL_DISPLAY_NAMES[label] for label in labels)


def render_result(result: ClassificationResult) -> None:
    verdict_class = "toxic" if result.is_toxic else "safe"
    verdict_detail = format_label_list(result.detected_labels)
    token_note = (
        f"{result.token_count:,} tokens · first 256 used · {friendly_device_label(result.device)}"
        if result.was_truncated
        else f"{result.token_count:,} tokens · {friendly_device_label(result.device)}"
    )

    st.markdown(
        f"""
        <div class="verdict-card {verdict_class}">
            <div class="verdict-kicker">Final system verdict</div>
            <div class="verdict-name">{safe(result.overall_result)}</div>
            <div class="verdict-detail">{safe(verdict_detail)} · {safe(token_note)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    signal_cards: list[str] = []
    for prediction in result.predictions:
        probability_pct = max(0.0, min(100.0, prediction.probability * 100))
        threshold_pct = max(0.0, min(100.0, prediction.threshold * 100))
        detected_class = " detected" if prediction.detected else ""
        state = "TRIGGERED" if prediction.detected else "BELOW LIMIT"
        signal_cards.append(
            f"""
            <div class="signal-card">
                <div class="signal-head">
                    <span class="signal-name">{safe(prediction.display_name)}</span>
                    <span class="signal-score">{probability_pct:.1f}%</span>
                </div>
                <div class="signal-track">
                    <div class="signal-fill{detected_class}" style="width:{probability_pct:.2f}%"></div>
                    <div class="threshold-marker" style="left:{threshold_pct:.2f}%"></div>
                </div>
                <div class="signal-foot">
                    <span>{state}</span>
                    <span>limit {threshold_pct:.0f}%</span>
                </div>
            </div>
            """
        )

    st.markdown(
        '<div class="signal-grid">' + "".join(signal_cards) + "</div>",
        unsafe_allow_html=True,
    )

    with st.expander("Open exact probability table"):
        table = pd.DataFrame(
            [
                {
                    "Label": prediction.display_name,
                    "Probability": prediction.probability,
                    "Threshold": prediction.threshold,
                    "Detected": "Yes" if prediction.detected else "No",
                }
                for prediction in result.predictions
            ]
        )
        st.dataframe(
            table,
            hide_index=True,
            use_container_width=True,
            column_config={
                "Probability": st.column_config.ProgressColumn(
                    "Probability",
                    min_value=0.0,
                    max_value=1.0,
                    format="%.3f",
                ),
                "Threshold": st.column_config.NumberColumn(
                    "Threshold",
                    format="%.2f",
                ),
            },
        )


def render_text_page() -> None:
    render_section_header(
        "01 · Language signal",
        "Scan direct text",
        "Paste a comment, message, or sentence. The system evaluates six toxicity dimensions and writes the full decision record to CSV automatically.",
    )

    input_column, guide_column = st.columns([2.25, 0.95], gap="large")

    with input_column:
        with st.container(border=True):
            with st.form("text_classification_form", clear_on_submit=False):
                text = st.text_area(
                    "Signal payload",
                    height=235,
                    placeholder="Enter the text you want SENTINEL//6 to inspect...",
                    help="The text is preserved except for harmless whitespace normalization.",
                )
                submitted = st.form_submit_button(
                    "RUN SIX-SIGNAL SCAN",
                    use_container_width=True,
                )

    with guide_column:
        st.markdown(
            """
            <div class="info-card">
                <h4>What the scan returns</h4>
                <ul>
                    <li>Six independent probabilities</li>
                    <li>A calibrated threshold per label</li>
                    <li>One overall toxic/non-toxic verdict</li>
                    <li>An automatic CSV audit record</li>
                </ul>
            </div>
            <div class="info-card">
                <h4>Why thresholds differ</h4>
                <p>Rare labels such as threat and identity hate require their own validation-calibrated decision limits rather than a universal 0.50 cutoff.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    if submitted:
        try:
            prepared_text = prepare_text(text)
            with st.spinner("Booting the LoRA adapter and scanning the text..."):
                result = get_classifier().classify(prepared_text)
            record_id = save_classification(
                input_type="text",
                content=prepared_text,
                result=result,
            )
            st.session_state["last_text_result"] = result
            st.session_state["last_text_record_id"] = record_id
        except Exception as exc:
            render_operation_error(exc)

    result = st.session_state.get("last_text_result")
    if isinstance(result, ClassificationResult):
        render_result(result)
        record_id = st.session_state.get("last_text_record_id", "")
        st.caption(
            f"Evidence record {record_id} was saved automatically to data/{DATABASE_PATH.name}."
        )


def uploaded_image(
    uploaded_file: st.runtime.uploaded_file_manager.UploadedFile,
) -> tuple[Image.Image, str]:
    raw_bytes = uploaded_file.getvalue()
    size_mb = len(raw_bytes) / (1024 * 1024)
    if size_mb > MAX_IMAGE_SIZE_MB:
        raise ValueError(
            f"The selected image is {size_mb:.1f} MB. "
            f"The application limit is {MAX_IMAGE_SIZE_MB} MB."
        )

    image_hash = hashlib.sha256(raw_bytes).hexdigest()
    try:
        image = Image.open(BytesIO(raw_bytes))
        image.load()
    except (UnidentifiedImageError, OSError) as exc:
        raise ValueError("The uploaded file is not a readable image.") from exc
    return image, image_hash


def render_image_page() -> None:
    render_section_header(
        "02 · Visual signal",
        "Scan an uploaded image",
        "BLIP-2 converts the visual content into an English caption. That caption then enters the same six-label LoRA classifier and is stored with the image filename.",
    )

    upload_column, pipeline_column = st.columns([1.7, 1], gap="large")

    with upload_column:
        selected_file = st.file_uploader(
            "Visual payload",
            type=list(SUPPORTED_IMAGE_EXTENSIONS),
            accept_multiple_files=False,
            help=f"PNG, JPG, JPEG, or WEBP · maximum {MAX_IMAGE_SIZE_MB} MB",
        )

    with pipeline_column:
        st.markdown(
            """
            <div class="info-card">
                <h4>Vision route</h4>
                <p><strong>Image</strong> → BLIP-2 caption → DistilBERT + LoRA → six safety signals → CSV evidence vault.</p>
            </div>
            <div class="info-card">
                <h4>Important interpretation</h4>
                <p>BLIP-2 now receives a safety-focused prompt so it describes visible conflict and harmful cues instead of returning a vague caption. The final classifier still judges the generated text rather than raw pixels.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    if selected_file is None:
        st.info("Drop an image into the visual payload area to activate this route.")
        return

    try:
        image, image_hash = uploaded_image(selected_file)
    except Exception as exc:
        render_operation_error(exc)
        return

    preview_column, action_column = st.columns([1.45, 1], gap="large")
    with preview_column:
        with st.container(border=True):
            st.image(image, caption=selected_file.name, use_container_width=True)
    with action_column:
        st.markdown(
            f"""
            <div class="info-card">
                <h4>Payload locked</h4>
                <p><strong>{safe(selected_file.name)}</strong><br>{image.width} × {image.height} pixels</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        run_image = st.button(
            "CAPTION, SCAN & ARCHIVE",
            type="primary",
            use_container_width=True,
        )

    if run_image:
        try:
            with st.spinner("BLIP-2 is translating pixels into language..."):
                caption = generate_caption(image, get_captioner())
            with st.spinner("The LoRA classifier is scanning the caption..."):
                result = get_classifier().classify(caption)
            record_id = save_classification(
                input_type="image_caption",
                content=caption,
                result=result,
                source_name=selected_file.name,
            )
            st.session_state["last_image_result"] = {
                "image_hash": image_hash,
                "caption": caption,
                "result": result,
                "record_id": record_id,
            }
        except Exception as exc:
            render_operation_error(exc)

    stored = st.session_state.get("last_image_result")
    if isinstance(stored, dict) and stored.get("image_hash") == image_hash:
        st.markdown(
            f"""
            <div class="section-eyebrow" style="margin-top:1.3rem">BLIP-2 generated caption</div>
            <div class="caption-box">{safe(stored['caption'])}</div>
            """,
            unsafe_allow_html=True,
        )
        render_result(stored["result"])
        st.caption(
            f"Evidence record {stored['record_id']} includes the generated caption and classification."
        )


def render_kpi_grid(records: pd.DataFrame) -> None:
    total = len(records)
    toxic = int((records["overall_result"] == "TOXIC").sum())
    safe_count = total - toxic
    image_count = int((records["input_type"] == "image_caption").sum())
    toxic_rate = (toxic / total * 100) if total else 0.0

    values = [
        ("All evidence", f"{total:,}"),
        ("Toxic verdicts", f"{toxic:,}"),
        ("Non-toxic verdicts", f"{safe_count:,}"),
        ("Toxic rate", f"{toxic_rate:.1f}% · {image_count:,} images"),
    ]
    cards = "".join(
        f"<div class='kpi-card'><div class='kpi-label'>{safe(label)}</div><div class='kpi-value'>{safe(value)}</div></div>"
        for label, value in values
    )
    st.markdown(f"<div class='kpi-grid'>{cards}</div>", unsafe_allow_html=True)


def render_database_page() -> None:
    render_section_header(
        "03 · Evidence vault",
        "Inspect every stored decision",
        "The CSV database is the project audit trail. Filter it, search its contents, inspect probabilities, or download the complete file at any time.",
    )

    try:
        records = load_records()
    except Exception as exc:
        render_operation_error(exc)
        return

    if records.empty:
        st.info("The evidence vault is ready. Run a text or image scan to create its first record.")
        return

    render_kpi_grid(records)

    filter_a, filter_b, filter_c = st.columns([1, 1, 1.4], gap="medium")
    input_filter = filter_a.multiselect(
        "Input route",
        options=["text", "image_caption"],
        default=["text", "image_caption"],
    )
    result_filter = filter_b.multiselect(
        "Verdict",
        options=["TOXIC", "NON-TOXIC"],
        default=["TOXIC", "NON-TOXIC"],
    )
    search_term = filter_c.text_input(
        "Search evidence",
        placeholder="Search text, caption, filename, or label...",
    )

    filtered = records[
        records["input_type"].isin(input_filter)
        & records["overall_result"].isin(result_filter)
    ].copy()

    if search_term.strip():
        needle = search_term.strip().lower()
        searchable = (
            filtered["content"].fillna("").astype(str)
            + " "
            + filtered["source_name"].fillna("").astype(str)
            + " "
            + filtered["detected_labels"].fillna("").astype(str)
        ).str.lower()
        filtered = filtered[searchable.str.contains(needle, regex=False)]

    display_columns = [
        "timestamp_utc",
        "input_type",
        "source_name",
        "content",
        "overall_result",
        "detected_labels",
        *[column for column in records.columns if column.endswith("_probability")],
    ]

    st.caption(f"Showing {len(filtered):,} of {len(records):,} stored records.")
    st.dataframe(
        filtered[display_columns],
        hide_index=True,
        use_container_width=True,
        height=530,
        column_config={
            "timestamp_utc": st.column_config.DatetimeColumn(
                "UTC timestamp",
                format="YYYY-MM-DD HH:mm:ss",
            ),
            "content": st.column_config.TextColumn("Text / generated caption", width="large"),
            "overall_result": st.column_config.TextColumn("Verdict", width="small"),
        },
    )

    csv_bytes = records.to_csv(index=False).encode("utf-8-sig")
    st.download_button(
        "EXPORT COMPLETE CSV VAULT",
        data=csv_bytes,
        file_name="toxicity_records.csv",
        mime="text/csv",
        use_container_width=True,
    )


def load_optional_json(path) -> dict:
    if not path.is_file():
        return {}
    with path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    return payload if isinstance(payload, dict) else {}


def render_model_page() -> None:
    render_section_header(
        "04 · System map",
        "Understand the inference architecture",
        "This page turns the implementation into a clear presentation-ready story: what enters the system, what each model does, and how the final decision becomes auditable.",
    )

    st.markdown(
        """
        <div class="architecture-flow">
            <div class="architecture-node">
                <div class="architecture-index">NODE 01</div>
                <h4>Input routes</h4>
                <p>Direct user text or an uploaded image.</p>
            </div>
            <div class="architecture-arrow">→</div>
            <div class="architecture-node">
                <div class="architecture-index">NODE 02</div>
                <h4>BLIP-2</h4>
                <p>Images only: converts visual content into an English caption.</p>
            </div>
            <div class="architecture-arrow">→</div>
            <div class="architecture-node">
                <div class="architecture-index">NODE 03</div>
                <h4>DistilBERT + LoRA</h4>
                <p>Produces six independent toxicity probabilities.</p>
            </div>
            <div class="architecture-arrow">→</div>
            <div class="architecture-node">
                <div class="architecture-index">NODE 04</div>
                <h4>CSV vault</h4>
                <p>Stores the payload, probabilities, thresholds, and verdict.</p>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    metadata = load_optional_json(RUN_METADATA_PATH)
    metrics = load_optional_json(OFFICIAL_TEST_METRICS_PATH).get(
        "validation_calibrated_thresholds", {}
    )

    model_facts = [
        ("Base model", metadata.get("base_model", "distilbert-base-uncased")),
        ("Fine-tuning", "LoRA · r=16 · alpha=32"),
        ("Caption model", CAPTION_MODEL_NAME),
        ("Training records", f"{metadata.get('train_rows', 'Unknown'):,}" if isinstance(metadata.get("train_rows"), int) else metadata.get("train_rows", "Unknown")),
        ("Validation records", f"{metadata.get('validation_rows', 'Unknown'):,}" if isinstance(metadata.get("validation_rows"), int) else metadata.get("validation_rows", "Unknown")),
        ("Official test records", f"{metadata.get('official_test_rows', 'Unknown'):,}" if isinstance(metadata.get("official_test_rows"), int) else metadata.get("official_test_rows", "Unknown")),
        ("Maximum sequence", f"{metadata.get('max_length', 256)} tokens"),
        ("Official macro ROC-AUC", f"{metrics.get('macro_roc_auc', 0):.4f}" if isinstance(metrics.get("macro_roc_auc"), (int, float)) else "Unknown"),
        ("Official micro F1", f"{metrics.get('micro_f1', 0):.4f}" if isinstance(metrics.get("micro_f1"), (int, float)) else "Unknown"),
    ]

    left, right = st.columns(2, gap="large")
    midpoint = (len(model_facts) + 1) // 2
    for column, facts in ((left, model_facts[:midpoint]), (right, model_facts[midpoint:])):
        with column:
            for label, value in facts:
                st.markdown(
                    f"""
                    <div class="info-card">
                        <div class="status-label">{safe(label)}</div>
                        <div class="status-value">{safe(value)}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

    st.info(
        "LoRA does not replace DistilBERT. It learns a small set of adapter weights, while the classifier head is also saved and restored for the six Jigsaw labels."
    )


inject_interface_css()
render_brand_header()
render_status_grid()

navigation = st.radio(
    "Workspace",
    options=[
        "01  Text scan",
        "02  Vision scan",
        "03  Evidence vault",
        "04  System map",
    ],
    horizontal=True,
    label_visibility="collapsed",
)

if navigation.startswith("01"):
    render_text_page()
elif navigation.startswith("02"):
    render_image_page()
elif navigation.startswith("03"):
    render_database_page()
else:
    render_model_page()
