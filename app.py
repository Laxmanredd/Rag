"""
Gradio UI — Production RAG System
Tabs: Chat | Upload Documents | Upload Data (CSV/Excel) | Monitoring Dashboard
"""

# SSL bypass for corporate/proxy networks — must be before any network imports
import ssl
import os

os.environ["CURL_CA_BUNDLE"] = ""
os.environ["REQUESTS_CA_BUNDLE"] = ""
os.environ["HF_HUB_DISABLE_SSL_VERIFY"] = "1"
ssl._create_default_https_context = ssl._create_unverified_context

# Patch httpx (used by huggingface_hub) to skip SSL verification
try:
    import httpx
    _orig_client = httpx.Client.__init__
    _orig_async = httpx.AsyncClient.__init__

    def _client_no_ssl(self, *a, **kw):
        kw["verify"] = False
        _orig_client(self, *a, **kw)

    def _async_no_ssl(self, *a, **kw):
        kw["verify"] = False
        _orig_async(self, *a, **kw)

    httpx.Client.__init__ = _client_no_ssl
    httpx.AsyncClient.__init__ = _async_no_ssl
except Exception:
    pass

import time
import logging
import tempfile
from pathlib import Path
from typing import List, Tuple, Optional

import gradio as gr
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from dotenv import load_dotenv

from monitoring import Monitor, setup_logging
from indexer import Indexer
from retriever import Retriever
from synthesizer import Synthesizer
from exceptions import (
    RAGBaseException,
    GroqAPIKeyError,
    NoRelevantChunksError,
)

# ── Bootstrap ─────────────────────────────────────────────────────────────────

load_dotenv()
setup_logging()
logger = logging.getLogger(__name__)

# Global singletons
monitor = Monitor()
indexer = Indexer()
retriever = Retriever(indexer)

try:
    synthesizer = Synthesizer()
    _GROQ_OK = True
except GroqAPIKeyError as e:
    logger.error(str(e))
    synthesizer = None
    _GROQ_OK = False


# ── Chat Handler ──────────────────────────────────────────────────────────────

def chat(query: str, history: List[Tuple[str, str]]):
    if not _GROQ_OK:
        yield history + [(query, "⚠️ Groq API key is missing or invalid. Check your .env file.")], "", ""
        return

    if not query.strip():
        yield history, "", ""
        return

    t_start = time.perf_counter()
    timings: dict = {}

    try:
        chunks, timings = retriever.retrieve(query)
        answer, context, usage_meta = synthesizer.synthesize(query, chunks)

        total_ms = round((time.perf_counter() - t_start) * 1000, 2)
        timings.update(usage_meta)

        monitor.log_query(
            query=query,
            success=True,
            timings=timings,
            chunk_count=usage_meta["chunk_count"],
            sources=usage_meta["sources"],
            model=usage_meta["model"],
            total_ms=total_ms,
        )

        sources_text = "\n".join(f"- {s}" for s in usage_meta["sources"])
        latency_info = (
            f"**Latency** | Dense: {timings.get('dense_ms',0)}ms | "
            f"Rerank: {timings.get('rerank_ms',0)}ms | "
            f"Groq: {timings.get('groq_latency_ms',0)}ms | "
            f"Total: {total_ms}ms"
        )

        updated_history = history + [(query, answer)]
        yield updated_history, sources_text, latency_info

    except RAGBaseException as e:
        total_ms = round((time.perf_counter() - t_start) * 1000, 2)
        monitor.log_query(
            query=query, success=False, timings=timings,
            error_type=type(e).__name__, total_ms=total_ms
        )
        err_msg = f"⚠️ {e.user_message()}"
        yield history + [(query, err_msg)], "", ""

    except Exception as e:
        logger.exception(f"Unexpected chat error: {e}")
        yield history + [(query, "❌ An unexpected error occurred. Please retry.")], "", ""


# ── Document Upload Handler ───────────────────────────────────────────────────

def upload_document(files) -> Tuple[str, str]:
    if not files:
        return "No files selected.", ""

    results = []
    for file in files:
        file_path = file.name
        file_name = Path(file_path).name
        try:
            summary = indexer.index_file(file_path)
            msg = f"✅ **{file_name}** — {summary['chunk_count']} chunks indexed"
            monitor.log_upload(
                file_name=file_name,
                file_type=Path(file_name).suffix.lstrip("."),
                chunk_count=summary["chunk_count"],
                success=True,
            )
        except RAGBaseException as e:
            msg = f"⚠️ **{file_name}** — {e.user_message()}"
            monitor.log_upload(
                file_name=file_name,
                file_type=Path(file_name).suffix.lstrip("."),
                chunk_count=0,
                success=False,
                error_type=type(e).__name__,
            )
        except Exception as e:
            logger.exception(f"Unexpected upload error for {file_name}: {e}")
            msg = f"❌ **{file_name}** — Unexpected error. Please retry."
            monitor.log_upload(
                file_name=file_name,
                file_type=Path(file_name).suffix.lstrip("."),
                chunk_count=0,
                success=False,
                error_type="UnexpectedError",
            )
        results.append(msg)

    total = indexer.collection.count()
    status = "\n".join(results)
    footer = f"\n\n📦 Total chunks in index: **{total}**"
    return status + footer, ""


# ── Data Upload Handler (CSV / Excel) ─────────────────────────────────────────

def upload_data(files):
    if not files:
        return "No files selected.", None, None, None, None, None

    all_status = []
    preview_df = None
    fig_dist = fig_missing = fig_corr = fig_cat = None

    for file in files:
        file_path = file.name
        file_name = Path(file_path).name

        try:
            summary = indexer.index_file(file_path)
            df = summary.get("df_preview")
            all_status.append(f"✅ **{file_name}** — {summary['chunk_count']} chunks indexed")

            monitor.log_upload(
                file_name=file_name,
                file_type=Path(file_name).suffix.lstrip("."),
                chunk_count=summary["chunk_count"],
                success=True,
            )

            if df is not None and preview_df is None:
                preview_df = df
                fig_dist, fig_missing, fig_corr, fig_cat = _generate_charts(df, file_name)

        except RAGBaseException as e:
            all_status.append(f"⚠️ **{file_name}** — {e.user_message()}")
            monitor.log_upload(
                file_name=file_name,
                file_type=Path(file_name).suffix.lstrip("."),
                chunk_count=0,
                success=False,
                error_type=type(e).__name__,
            )
        except Exception as e:
            logger.exception(f"Unexpected data upload error for {file_name}: {e}")
            all_status.append(f"❌ **{file_name}** — Unexpected error.")

    status_text = "\n".join(all_status)
    return status_text, preview_df, fig_dist, fig_missing, fig_corr, fig_cat


def _generate_charts(df: pd.DataFrame, file_name: str):
    df_numeric = df.select_dtypes(include="number")
    df_cat = df.select_dtypes(include="object")

    # Distribution — first numeric column
    fig_dist = None
    if not df_numeric.empty:
        col = df_numeric.columns[0]
        fig_dist = px.histogram(
            df_numeric, x=col, title=f"Distribution: {col}",
            template="plotly_dark", color_discrete_sequence=["#7c3aed"]
        )

    # Missing values heatmap
    fig_missing = None
    missing = df.isnull().mean() * 100
    missing = missing[missing > 0]
    if not missing.empty:
        fig_missing = px.bar(
            x=missing.index, y=missing.values,
            labels={"x": "Column", "y": "Missing %"},
            title="Missing Values by Column",
            template="plotly_dark", color_discrete_sequence=["#ef4444"]
        )

    # Correlation matrix
    fig_corr = None
    if df_numeric.shape[1] >= 2:
        corr = df_numeric.corr()
        fig_corr = px.imshow(
            corr, text_auto=True, title="Correlation Matrix",
            template="plotly_dark", color_continuous_scale="RdBu_r"
        )

    # Category bar — first string column value counts
    fig_cat = None
    if not df_cat.empty:
        col = df_cat.columns[0]
        counts = df[col].value_counts().head(15)
        fig_cat = px.bar(
            x=counts.index, y=counts.values,
            labels={"x": col, "y": "Count"},
            title=f"Top Categories: {col}",
            template="plotly_dark", color_discrete_sequence=["#10b981"]
        )

    return fig_dist, fig_missing, fig_corr, fig_cat


# ── Monitoring Dashboard ──────────────────────────────────────────────────────

def load_dashboard():
    stats = monitor.get_query_stats()
    uploads = monitor.get_upload_stats()

    if not stats:
        return "No queries yet.", None, None

    summary = f"""
### Query Statistics
| Metric | Value |
|--------|-------|
| Total Queries | {stats['total_queries']} |
| Successful | {stats['successful']} |
| Failed | {stats['failed']} |
| Avg Total Latency | {stats['avg_total_ms']} ms |
| Avg Dense Retrieval | {stats['avg_dense_ms']} ms |
| Avg Reranking | {stats['avg_rerank_ms']} ms |
| Avg Groq Response | {stats['avg_groq_ms']} ms |
| Avg Chunks Retrieved | {stats['avg_chunks']} |
"""

    # Latency breakdown bar chart
    fig_latency = go.Figure(go.Bar(
        x=["Dense", "Rerank", "Groq"],
        y=[stats["avg_dense_ms"], stats["avg_rerank_ms"], stats["avg_groq_ms"]],
        marker_color=["#7c3aed", "#f59e0b", "#10b981"],
    ))
    fig_latency.update_layout(
        title="Avg Latency Breakdown (ms)",
        template="plotly_dark",
        yaxis_title="ms"
    )

    # Success / failure pie
    fig_pie = go.Figure(go.Pie(
        labels=["Successful", "Failed"],
        values=[stats["successful"], stats["failed"]],
        marker_colors=["#10b981", "#ef4444"],
        hole=0.4,
    ))
    fig_pie.update_layout(title="Query Success Rate", template="plotly_dark")

    # Recent queries table
    recent_df = None
    if stats.get("recent"):
        recent_df = pd.DataFrame(stats["recent"])
        recent_df["success"] = recent_df["success"].map({1: "✅", 0: "❌"})
        recent_df = recent_df[["ts", "query", "success", "total_ms", "chunk_count", "error_type"]]
        recent_df.columns = ["Time", "Query", "Status", "Total ms", "Chunks", "Error"]

    return summary, fig_latency, fig_pie, recent_df


# ── Gradio UI Layout ──────────────────────────────────────────────────────────

with gr.Blocks(
    theme=gr.themes.Soft(primary_hue="violet"),
    title="Production RAG System",
    css="""
        .gr-button-primary { background: #7c3aed !important; }
        footer { display: none !important; }
        .source-box { font-size: 0.85em; color: #9ca3af; }
    """
) as demo:

    gr.Markdown("""
    # 🔍 Production RAG System
    **Hybrid Retrieval · Reranking · Groq LLM · Full Monitoring**

    Upload documents or data files, then ask questions in the Chat tab.
    """)

    with gr.Tabs():

        # ── Tab 1: Chat ───────────────────────────────────────────────────────
        with gr.Tab("💬 Chat"):
            chatbot = gr.Chatbot(
                label="RAG Assistant",
                height=480,
                bubble_full_width=False,
            )
            with gr.Row():
                query_box = gr.Textbox(
                    placeholder="Ask a question about your uploaded documents...",
                    show_label=False,
                    scale=9,
                )
                send_btn = gr.Button("Send", variant="primary", scale=1)

            with gr.Accordion("Retrieved Sources & Latency", open=False):
                sources_box = gr.Markdown(elem_classes=["source-box"])
                latency_box = gr.Markdown()

            clear_btn = gr.Button("Clear Chat", size="sm")

            def respond(query, history):
                gen = chat(query, history)
                for result in gen:
                    yield result[0], result[1], result[2], ""

            query_box.submit(
                respond,
                inputs=[query_box, chatbot],
                outputs=[chatbot, sources_box, latency_box, query_box],
            )
            send_btn.click(
                respond,
                inputs=[query_box, chatbot],
                outputs=[chatbot, sources_box, latency_box, query_box],
            )
            clear_btn.click(lambda: ([], "", ""), outputs=[chatbot, sources_box, latency_box])

        # ── Tab 2: Upload Documents ───────────────────────────────────────────
        with gr.Tab("📄 Upload Documents"):
            gr.Markdown("""
            **Supported:** PDF · TXT · DOCX
            **Limit:** 20 MB per file · Duplicates are detected automatically
            """)
            doc_upload = gr.File(
                file_count="multiple",
                file_types=[".pdf", ".txt", ".docx"],
                label="Drop files here or click to browse",
            )
            doc_upload_btn = gr.Button("Index Documents", variant="primary")
            doc_status = gr.Markdown()

            doc_upload_btn.click(
                upload_document,
                inputs=[doc_upload],
                outputs=[doc_status, gr.Textbox(visible=False)],
            )

        # ── Tab 3: Upload Data (CSV / Excel) ──────────────────────────────────
        with gr.Tab("📊 Upload Data"):
            gr.Markdown("""
            **Supported:** CSV · XLSX · XLS
            **Limit:** 20 MB · Max 50 columns
            Uploaded data is indexed for Q&A AND visualized below.
            """)
            data_upload = gr.File(
                file_count="multiple",
                file_types=[".csv", ".xlsx", ".xls"],
                label="Drop data files here",
            )
            data_upload_btn = gr.Button("Index & Visualize", variant="primary")
            data_status = gr.Markdown()

            with gr.Accordion("Data Preview", open=True):
                data_preview = gr.Dataframe(label="First sheet preview", wrap=True)

            gr.Markdown("### Auto-Generated Visualizations")
            with gr.Row():
                plot_dist = gr.Plot(label="Distribution")
                plot_missing = gr.Plot(label="Missing Values")
            with gr.Row():
                plot_corr = gr.Plot(label="Correlation Matrix")
                plot_cat = gr.Plot(label="Category Counts")

            data_upload_btn.click(
                upload_data,
                inputs=[data_upload],
                outputs=[data_status, data_preview, plot_dist, plot_missing, plot_corr, plot_cat],
            )

        # ── Tab 4: Monitoring Dashboard ───────────────────────────────────────
        with gr.Tab("📈 Monitoring"):
            gr.Markdown("### Live Monitoring Dashboard")
            refresh_btn = gr.Button("Refresh", size="sm")
            dashboard_summary = gr.Markdown()
            with gr.Row():
                dash_latency = gr.Plot(label="Latency Breakdown")
                dash_pie = gr.Plot(label="Success Rate")
            dash_table = gr.Dataframe(label="Recent Queries", wrap=True)

            refresh_btn.click(
                load_dashboard,
                outputs=[dashboard_summary, dash_latency, dash_pie, dash_table],
            )
            demo.load(
                load_dashboard,
                outputs=[dashboard_summary, dash_latency, dash_pie, dash_table],
            )


# ── Entry Point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    demo.launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=False,
        show_error=True,
    )
