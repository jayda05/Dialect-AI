
import json
from pathlib import Path
from io import BytesIO

import pandas as pd
import plotly.express as px
import streamlit as st
import torch

from docx import Document
from src.cloud_inference import UnifiedInferenceEngine
from src.cloud_artifacts import ensure_cloud_artifacts

from src.cloud_research import HybridResearchAssistant

import threading




# =========================================================
# APPLICATION CONFIGURATION
# =========================================================

ROOT = Path(__file__).resolve().parent

OUTPUT = ROOT / "outputs"
EVAL = OUTPUT / "unified_evaluation"
PERF = EVAL / "computational_cost"
ASSETS = ROOT / "assets"

st.set_page_config(
    page_title="Dialect AI",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

MODEL_NAMES = {
    "lstm": "Seq2Seq LSTM",
    "seq2seq": "Seq2Seq LSTM",
    "transformer": "Scratch Transformer",
    "transformer_scratch": "Scratch Transformer",
    "mt5": "mT5 + LoRA",
    "pretrained_mt5": "mT5 + LoRA"
}

MODEL_OPTIONS = {
    "Seq2Seq LSTM": "lstm",
    "Scratch Transformer": "transformer"
}

MODEL_COLORS = {
    "Seq2Seq LSTM": "#60A5FA",
    "Scratch Transformer": "#14B8A6",
    "mT5 + LoRA": "#A78BFA"
}


# =========================================================
# CUSTOM DESIGN
# =========================================================

st.markdown("""
<style>

.block-container {
    max-width: 1450px;
    padding-top: 2rem;
    padding-bottom: 3rem;
}

[data-testid="stSidebar"] {
    background: #0D1728;
    border-right: 1px solid #24344A;
}

.hero {
    padding: 30px;
    border-radius: 22px;
    border: 1px solid #25465A;
    background: linear-gradient(
        120deg, #102A43, #103C40, #101B30
    );
    margin-bottom: 24px;
}

.hero h1 {
    font-size: 42px;
    margin-bottom: 6px;
    color: #F1F5F9;
}

.hero p {
    color: #A5C5CC;
    font-size: 16px;
}

.eyebrow {
    color: #5EEAD4;
    font-size: 12px;
    font-weight: 700;
    letter-spacing: 2px;
}

[data-testid="stMetric"] {
    background: #111E30;
    border: 1px solid #26354A;
    border-radius: 16px;
    padding: 18px;
}

[data-testid="stMetricValue"] {
    color: #5EEAD4;
}

.stButton > button {
    border-radius: 10px;
    font-weight: 600;
}

[data-testid="stChatMessage"] {
    background: #111E30;
    border-radius: 14px;
    padding: 15px;
}



/* DIALECT_AI_UI_V2 */

.block-container {
    max-width: 1500px;
    padding-top: 4.5rem;
    padding-left: 1.5rem;
    padding-right: 1.5rem;
}

[data-testid="stSidebar"] {
    width: 245px !important;
    min-width: 245px !important;
}

[data-testid="stSidebarContent"] {
    padding-left: 0.6rem;
    padding-right: 0.6rem;
}

[data-testid="stMetric"] {
    padding: 14px;
    min-height: 110px;
    border-radius: 14px;
}

[data-testid="stMetricValue"] {
    font-size: clamp(
        1.1rem,
        2.1vw,
        2rem
    );
}

[data-testid="stMetricValue"] > div {
    overflow: visible !important;
    text-overflow: unset !important;
    white-space: normal !important;
    overflow-wrap: anywhere;
}

[data-testid="stMetricLabel"] p {
    white-space: normal !important;
    font-size: 0.85rem;
}

.hero {
    padding: 24px;
    border-radius: 18px;
}

.hero h1 {
    font-size: clamp(
        28px,
        3vw,
        40px
    );
}

[data-testid="stChatMessage"] {
    padding: 18px;
    border: 1px solid #24344A;
    border-radius: 16px;
}

[data-testid="stText"] {
    white-space: pre-wrap !important;
    overflow-wrap: anywhere;
    unicode-bidi: plaintext;
    line-height: 1.8;
}

textarea {
    unicode-bidi: plaintext;
    line-height: 1.8 !important;
}

[data-testid="stRadio"] label {
    padding: 5px 2px;
    border-radius: 8px;
}

[data-testid="stRadio"] label:hover {
    background: #162B3D;
}

.stButton > button {
    min-height: 42px;
    transition: background 0.2s ease;
}

.stButton > button:hover {
    border-color: #14B8A6;
}

@media (max-width: 1000px) {

    .block-container {
        padding-left: 1rem;
        padding-right: 1rem;
    }

    [data-testid="stMetricValue"] {
        font-size: 1.35rem;
    }

    .hero {
        padding: 20px;
    }

}

@media (max-width: 768px) {

    [data-testid="stHorizontalBlock"] {
        flex-wrap: wrap;
    }

    [data-testid="stHorizontalBlock"]
    > [data-testid="stColumn"] {
        flex: 1 1 100% !important;
        min-width: 0 !important;
    }

}


</style>
""", unsafe_allow_html=True)


# =========================================================
# DATA LOADING
# =========================================================

@st.cache_data
def load_csv(path):

    if not Path(path).is_file():
        st.warning(f"Research artifact unavailable: {Path(path).name}")
        st.stop()
    return pd.read_csv(path)


@st.cache_data
def load_json(path):

    with open(path, encoding="utf-8") as f:
        return json.load(f)


metadata = load_json(
    ASSETS / "app_metadata.json"
)

dialects = load_csv(
    ASSETS / "dialects.csv"
)


# Only one shared inference engine at a time
@st.cache_resource
def get_engine():
    torch.set_num_threads(2)

    return UnifiedInferenceEngine(
        root=ROOT,
        device="cpu"
    )




@st.cache_resource
def get_research_assistant():

    return HybridResearchAssistant(
        root=ROOT,
        device="cpu"
    )


@st.cache_resource
def get_model_lock():

    return threading.RLock()


def release_dialogue_models():

    get_engine().unload_model()


def release_rag_model():

    get_research_assistant().unload_model()



def readable_models(df):

    df = df.copy()

    if "model" in df.columns:

        df["model"] = df["model"].map(
            lambda name: MODEL_NAMES.get(name, name)
        )

    return df


def show_chart(fig):

    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#080F1E",
        plot_bgcolor="#111E30",
        font_color="#E2E8F0",
        margin=dict(l=25, r=25, t=60, b=50),
        autosize=True,
        legend=dict(
            orientation="h",
            yanchor="top",
            y=-0.18
        )
    )

    st.plotly_chart(
        fig,
        width="stretch"
    )


def download_csv(df, filename):

    st.download_button(
        "Download CSV",
        data=df.to_csv(
            index=False
        ).encode("utf-8-sig"),
        file_name=filename,
        mime="text/csv",
        key=filename
    )


def select_available(df, column, label, key):

    options = df[column].dropna().unique().tolist()

    return st.selectbox(
        label,
        options,
        key=key
    )


# =========================================================
# SIDEBAR
# =========================================================

with st.sidebar:

    st.markdown("## 🧠 Dialect AI")

    st.caption(
        "MULTILINGUAL RESEARCH PLATFORM"
    )

    st.divider()

    page = st.radio(
        "Navigation",
        [
            "Overview",
            "Dialogue Lab",
            "Compare Models",
            "Evaluation",
            "Dialect Analysis",
            "Training Analysis",
            "Performance",
            "Error Analysis",
            "RAG Assistant",
            "About"
        ],
        label_visibility="collapsed"
    )

    st.divider()

    st.caption("SYSTEM STATUS")

    st.success("Cloud CPU edition")
    st.caption("Two live dialogue models • Three-model research results • Retrieval assistant")

    st.write(
        "Device:",
        "CUDA GPU" if torch.cuda.is_available()
        else "CPU"
    )

    if torch.cuda.is_available():

        st.caption(
            torch.cuda.get_device_name(0)
        )

    st.caption("Research Edition • V2.0")


# =========================================================
# INPUT CONTROLS
# =========================================================

def language_controls(prefix):

    cols = st.columns(3)

    language = cols[0].selectbox(
        "Language",
        ["English", "Arabic"],
        key=f"{prefix}_language"
    )

    country = None
    dialect = None

    if language == "Arabic":

        codes = sorted(
            dialects["country"].unique()
        )

        country = cols[1].selectbox(
            "Country",
            codes,
            format_func=lambda code:
                UnifiedInferenceEngine.COUNTRIES.get(
                    code, code
                ),
            key=f"{prefix}_country"
        )

        dialect_options = dialects.loc[
            dialects["country"] == country,
            "dialect"
        ].tolist()

        dialect = cols[2].selectbox(
            "Dialect",
            dialect_options,
            key=f"{prefix}_dialect"
        )

        if country in {"LY", "SD"}:

            st.info(
                "Zero-shot country: held out from "
                "task-specific training data."
            )

    return language, country, dialect


def generate_response(
    model,
    conversation,
    language,
    country,
    dialect
):

    engine = get_engine()

    context = engine.format_context(
        conversation=conversation,
        language=language,
        dialect=dialect
    )

    with get_model_lock():

        ensure_cloud_artifacts(ROOT)

        return engine.generate(
            model_name=model,
            context=context,
            country=country
        )


# =========================================================
# OVERVIEW
# =========================================================

st.info("Cloud demo: live LSTM and Scratch Transformer on CPU; historical results for all three models; structured/retrieval research assistant. Full mT5 and Qwen generation remain in the downloadable local edition.")

if page == "Overview":

    st.markdown("""
    <div class="hero">
        <div class="eyebrow">
            NATURAL LANGUAGE PROCESSING
        </div>
        <h1>Dialect AI</h1>
        <p>
            Exploring multilingual dialogue generation
            across English and Arabic dialects.
        </p>
    </div>
    """, unsafe_allow_html=True)

    cols = st.columns(4)

    cols[0].metric(
        "Dataset Samples",
        f'{metadata["dataset"]["total"]:,}'
    )

    cols[1].metric(
        "Neural Architectures",
        metadata["models"]
    )

    cols[2].metric(
        "Countries",
        metadata["countries"]
    )

    cols[3].metric(
        "Languages",
        len(metadata["languages"])
    )

    st.subheader("Dataset Distribution")

    dataset = pd.DataFrame({
        "Split": [
            "Training",
            "Development",
            "Test",
            "Zero-shot"
        ],
        "Samples": [
            metadata["dataset"]["train"],
            metadata["dataset"]["dev"],
            metadata["dataset"]["test"],
            metadata["dataset"]["zero_shot"]
        ]
    })

    left, right = st.columns(2)

    with left:

        fig = px.pie(
            dataset,
            names="Split",
            values="Samples",
            hole=0.65
        )

        show_chart(fig)

    with right:

        fig = px.bar(
            dataset,
            x="Split",
            y="Samples",
            text_auto=True,
            color="Split"
        )

        show_chart(fig)

    st.subheader("Model Architectures")

    cols = st.columns(3)

    with cols[0]:

        st.metric("Seq2Seq LSTM", "27.16M")

        st.write(
            "Bidirectional LSTM encoder with "
            "Bahdanau Attention."
        )

    with cols[1]:

        st.metric("Scratch Transformer", "22.71M")

        st.write(
            "Custom encoder-decoder architecture "
            "with manually implemented attention."
        )

    with cols[2]:

        st.metric("mT5 + LoRA", "301.56M")

        st.write(
            "Pretrained multilingual model with "
            "parameter-efficient fine-tuning."
        )

    st.subheader("Research Highlights")

    cols = st.columns(4)

    cols[0].metric(
        "Evaluated Predictions",
        f'{metadata["evaluated_predictions"]:,}'
    )

    cols[1].metric(
        "Benchmark Generations",
        metadata["measured_benchmark_generations"]
    )

    cols[2].metric(
        "Research Charts",
        metadata["research_charts"]
    )

    cols[3].metric(
        "Saved Prediction Checks",
        "300 / 300"
    )

    st.caption(
        "Saved prediction checks measure reproducibility, "
        "not semantic correctness."
    )


# =========================================================
# DIALOGUE LAB
# =========================================================

elif page == "Dialogue Lab":

    st.title("Dialogue Lab")

    st.caption(
        "Generate real responses using the final "
        "trained model weights. Live mT5 is available in the full local edition."
    )

    selected_model = st.selectbox(
        "Select neural architecture",
        list(MODEL_OPTIONS),
        index=1
    )

    language, country, dialect = language_controls(
        "chat"
    )

    if "chat_history" not in st.session_state:

        st.session_state.chat_history = []

    history = st.session_state.chat_history

    if st.button("Clear Conversation"):

        history.clear()
        st.rerun()

    for message in history:

        with st.chat_message("user"):

            st.text(message["input"])

        with st.chat_message("assistant"):

            st.caption(message["model"])
            st.text(message["response"])

            st.caption(
                f'{message["latency"]:.3f} seconds'
            )

    user_input = st.chat_input(
        "Enter a dialogue turn, e.g. Customer: Hello", max_chars=1500
    )

    if user_input:

        with st.chat_message("user"):

            st.text(user_input)

        try:

            # Reuse only turns with matching settings
            matching_history = [
                message for message in history

                if message["language"] == language
                and message["country"] == country
                and message["dialect"] == dialect
            ]

            turns = []

            for message in matching_history[-6:]:

                turns.extend([
                    message["input"],
                    message["response"]
                ])

            current_turn = (
                user_input
                if ":" in user_input
                else f"Customer: {user_input}"
            )

            turns.append(current_turn)

            conversation = "\n".join(turns)

            with st.spinner("Generating response..."):

                result = generate_response(
                    MODEL_OPTIONS[selected_model],
                    conversation,
                    language,
                    country,
                    dialect
                )

            with st.chat_message("assistant"):

                st.caption(selected_model)

                st.text(
                    result["raw_response"]
                    or "[Empty response]"
                )

                st.caption(
                    f'{result["generation_seconds"]:.3f} s'
                    f' • {result["device"]}'
                )

            history.append({
                "input": current_turn,
                "response": result["raw_response"],
                "model": selected_model,
                "language": language,
                "country": country,
                "dialect": dialect,
                "latency": result["generation_seconds"]
            })

            del history[:-20]

        except Exception as e:

            st.error(f"Generation failed: {e}")

    if history:

        document = Document()

        document.add_heading(
            "Dialect AI — Conversation", 0
        )

        for message in history:

            document.add_heading("User", level=2)

            document.add_paragraph(
                message["input"]
            )

            document.add_heading(
                message["model"], level=2
            )

            document.add_paragraph(
                message["response"]
            )

        buffer = BytesIO()

        document.save(buffer)

        st.download_button(
            "Export Conversation to Word",
            data=buffer.getvalue(),
            file_name="dialect_ai_conversation.docx",
            mime=(
                "application/vnd.openxmlformats-"
                "officedocument.wordprocessingml.document"
            )
        )

    st.caption(
        "Research models may generate inaccurate, "
        "incomplete or irrelevant responses."
    )


# =========================================================
# COMPARE MODELS
# =========================================================

elif page == "Compare Models":

    st.title("Compare Models")

    st.caption(
        "Generate two live responses for the same input. See Evaluation for all three models."
    )

    language, country, dialect = language_controls(
        "compare"
    )

    conversation = st.text_area(
        "Conversation context",
        placeholder=(
            "Customer: Could you explain the available options?"
        ),
        height=150, max_chars=1500
    )

    if st.button(
        "Compare Both Live Models",
        type="primary"
    ):

        if not conversation.strip():

            st.warning("Enter a conversation first.")

        else:

            try:

                engine = get_engine()

                context = engine.format_context(
                    conversation,
                    language,
                    dialect
                )

                with st.spinner(
                    "Running both neural models..."
                ):

                    with get_model_lock():

                        ensure_cloud_artifacts(ROOT)

                        results = engine.compare_models(
                            context=context,
                            country=country
                        )

                st.session_state.comparison_results = {
                    "context": context,
                    "results": results
                }

            except Exception as e:

                st.error(str(e))

    comparison = st.session_state.get(
        "comparison_results"
    )

    if comparison:

        st.caption("Last completed comparison")

        with st.expander("Evaluated input"):

            st.text(comparison["context"])

        cols = st.columns(2)

        rows = []

        for col, (key, result) in zip(
            cols,
            comparison["results"].items()
        ):

            with col:

                st.subheader(
                    MODEL_NAMES[key]
                )

                st.text(
                    result["raw_response"]
                )

                st.metric(
                    "Generation",
                    f'{result["generation_seconds"]:.3f} s'
                )

                st.caption(
                    f'{result["parameters"] / 1e6:.2f}M parameters'
                )

            rows.append({
                "model": MODEL_NAMES[key],
                "latency_ms":
                    result["generation_seconds"] * 1000
            })

        fig = px.bar(
            pd.DataFrame(rows),
            x="model",
            y="latency_ms",
            color="model",
            color_discrete_map=MODEL_COLORS,
            text_auto=".2f",
            title="Live Generation Latency"
        )

        show_chart(fig)

        st.caption(
            "Live timing is illustrative. Use the "
            "Performance page for the controlled benchmark."
        )


# =========================================================
# EVALUATION
# =========================================================

elif page == "Evaluation":

    st.title("Model Evaluation")

    tabs = st.tabs([
        "Final Models",
        "V1 vs V2",
        "Baselines",
        "Qualitative",
        "Statistical Analysis"
    ])

    files = [
        "unified_metrics_v2.csv",
        "unified_metrics_all_versions.csv",
        "models_vs_baselines.csv"
    ]

    for index, filename in enumerate(files):

        with tabs[index]:
            if not (EVAL / filename).is_file():
                st.warning(f"Research artifact unavailable: {filename}")
                continue

            df = readable_models(
                load_csv(EVAL / filename)
            )

            cols = st.columns(3)

            with cols[0]:

                split = select_available(
                    df, "split", "Dataset split",
                    f"split_{index}"
                )

            with cols[1]:

                language = select_available(
                    df, "language", "Language",
                    f"language_{index}"
                )

            with cols[2]:

                metric = st.selectbox(
                    "Evaluation metric",
                    [
                        "BLEU",
                        "chrF++",
                        "ROUGE_L",
                        "speaker_normalized",
                        "language_accuracy",
                        "Distinct_1",
                        "Distinct_2",
                        "repetition_rate"
                    ],
                    key=f"metric_{index}"
                )

            filtered = df[
                (df["split"] == split)
                &
                (df["language"] == language)
            ]

            fig = px.bar(
                filtered,
                x="model",
                y=metric,
                color=(
                    "version"
                    if index == 1 else "model"
                ),
                barmode="group",
                text_auto=".2f"
            )

            show_chart(fig)

            st.dataframe(
                filtered,
                width="stretch",
                hide_index=True
            )

            download_csv(
                filtered,
                f"evaluation_{index}.csv"
            )

            if index == 1:

                st.caption(
                    "Historical mT5 comparisons have "
                    "preprocessing and checkpoint "
                    "provenance limitations."
                )

    with tabs[3]:

        df = readable_models(
            load_csv(
                EVAL / "qualitative_evaluation"
                / "contextual_quality_summary.csv"
            )
        )

        metric = st.selectbox(
            "Qualitative metric",
            [
                "overall_score",
                "contextual_quality",
                "relevance",
                "fluency",
                "coherence"
            ]
        )

        fig = px.bar(
            df,
            x="model",
            y=metric,
            color="model",
            text_auto=".2f"
        )

        show_chart(fig)

        st.dataframe(df, hide_index=True)

        st.info(
            "Exploratory AI-assisted evaluation on "
            "60 contexts. Not independent human ratings."
        )

    with tabs[4]:

        df = load_csv(
            EVAL / "statistics"
            / "paired_cluster_bootstrap_results.csv"
        )

        comparison = select_available(
            df,
            "comparison_type",
            "Comparison",
            "stat_type"
        )

        filtered = df[
            df["comparison_type"] == comparison
        ]

        st.dataframe(
            filtered,
            width="stretch",
            hide_index=True
        )

        download_csv(
            filtered,
            "statistical_analysis.csv"
        )

        st.caption(
            "Exploratory paired cluster bootstrap "
            "confidence intervals; no multiplicity adjustment."
        )


# =========================================================
# DIALECT ANALYSIS
# =========================================================

elif page == "Dialect Analysis":

    st.title("Dialect & Country Analysis")

    grouping = st.selectbox(
        "Analysis level",
        ["Country", "Dialect", "Domain"]
    )

    df = readable_models(
        load_csv(
            EVAL /
            f"{grouping.lower()}_level_metrics.csv"
        )
    )

    cols = st.columns(3)

    with cols[0]:

        split = select_available(
            df, "split", "Split", "dialect_split"
        )

    with cols[1]:

        language = select_available(
            df, "language", "Language",
            "dialect_language"
        )

    with cols[2]:

        metric = st.selectbox(
            "Metric",
            [
                "chrF++",
                "BLEU",
                "ROUGE_L",
                "speaker_normalized"
            ]
        )

    filtered = df[
        (df["split"] == split)
        &
        (df["language"] == language)
    ]

    pivot = filtered.pivot_table(
        index="group_name",
        columns="model",
        values=metric
    )

    fig = px.imshow(
        pivot,
        text_auto=".2f",
        aspect="auto",
        color_continuous_scale="Teal"
    )

    fig.update_layout(
        height=max(450, len(pivot) * 32)
    )

    show_chart(fig)

    st.dataframe(
        filtered,
        width="stretch",
        hide_index=True
    )

    download_csv(
        filtered,
        "dialect_analysis.csv"
    )

    st.caption(
        "Groups with fewer than 100 samples "
        "should be interpreted cautiously."
    )


# =========================================================
# TRAINING ANALYSIS
# =========================================================

elif page == "Training Analysis":

    st.title("Training & Optimization")

    figures = sorted(
        (EVAL / "final_figures").glob("*.png")
    )

    training_figures = [
        path for path in figures

        if any(
            term in path.stem

            for term in [
                "training_curves",
                "perplexity",
                "hyperparameter"
            ]
        )
    ]

    for path in training_figures:

        st.subheader(
            path.stem[3:].replace("_", " ").title()
        )

        st.image(
            str(path),
            width="stretch"
        )

    st.caption(
        "Training losses and perplexity are "
        "tokenizer-dependent and should not be "
        "compared directly across architectures."
    )


# =========================================================
# PERFORMANCE
# =========================================================

elif page == "Performance":

    st.title("Computational Performance")

    df = load_csv(
        PERF / "cpu_gpu_performance_comparison.csv"
    )

    batch = load_csv(
        PERF / "batch_benchmark_summary.csv"
    )

    cols = st.columns(3)

    cols[0].metric("Measured Generations", 900)

    cols[1].metric(
        "CPU-GPU Consistency", "99.67%"
    )

    cols[2].metric(
        "Batch-Single Consistency", "100%"
    )

    latency = df.melt(
        id_vars="model",
        value_vars=[
            "cpu_mean_latency_ms",
            "gpu_mean_latency_ms"
        ],
        var_name="Device",
        value_name="Latency"
    )

    fig = px.bar(
        latency,
        x="model",
        y="Latency",
        color="Device",
        barmode="group",
        text_auto=".2f",
        title="CPU vs GPU Latency (ms)"
    )

    show_chart(fig)

    fig = px.bar(
        df,
        x="model",
        y="peak_gpu_memory_mib",
        color="model",
        text_auto=".2f",
        title="Peak GPU Allocated Memory (MiB)"
    )

    show_chart(fig)

    throughput = batch.melt(
        id_vars="model_name",
        value_vars=[
            "single_throughput",
            "batch_throughput"
        ],
        var_name="Mode",
        value_name="Responses/sec"
    )

    fig = px.bar(
        throughput,
        x="model_name",
        y="Responses/sec",
        color="Mode",
        barmode="group",
        text_auto=".2f",
        title="Single vs Group Throughput"
    )

    show_chart(fig)

    st.dataframe(
        df,
        width="stretch",
        hide_index=True
    )

    st.dataframe(
        batch,
        width="stretch",
        hide_index=True
    )

    download_csv(
        df, "performance_comparison.csv"
    )

    st.info(
        "LSTM group inference is sequential. "
        "Transformer and mT5 use true batching."
    )

    with st.expander("Benchmark methodology"):

        manifest = load_json(
            PERF / "benchmark_manifest.json"
        )

        st.json(manifest)


# =========================================================
# ERROR ANALYSIS
# =========================================================

elif page == "Error Analysis":

    st.title("Error Analysis")

    df = readable_models(
        load_csv(
            EVAL / "error_analysis"
            / "error_summary.csv"
        )
    )

    metric = select_available(
        df, "error_type", "Error type", "error_type"
    )

    split = select_available(
        df, "split", "Split", "error_split"
    )

    language = select_available(
        df, "language", "Language", "error_language"
    )

    filtered = df[
        (df["error_type"] == metric)
        &
        (df["split"] == split)
        &
        (df["language"] == language)
    ]

    fig = px.bar(
        filtered,
        x="model",
        y="error_rate",
        color="model",
        text_auto=".2f"
    )

    show_chart(fig)

    st.info("Recorded dialogue examples are available in the full local edition; raw samples are not published by this demo.")

    st.caption(
        "Diagnostic flags are not necessarily "
        "confirmed semantic errors."
    )


# =========================================================
# RAG ASSISTANT
# =========================================================


elif page == "RAG Assistant":

    st.markdown("""
    <div class="hero">
        <div class="eyebrow">
            PROJECT EVIDENCE RETRIEVAL
        </div>
        <h1>Research Knowledge Assistant</h1>
        <p>
            Explore the project documentation,
            neural architectures and evaluation
            results using structured facts and retrieved evidence.
        </p>
    </div>
    """, unsafe_allow_html=True)

    assistant = get_research_assistant()

    engine_info = (
        assistant.generative.retriever.info()
    )

    cols = st.columns(3)

    cols[0].metric(
        "Knowledge Documents",
        engine_info["documents"]
    )

    cols[1].metric(
        "Indexed Passages",
        engine_info["chunks"]
    )

    cols[2].metric(
        "Languages",
        "EN / AR"
    )

    mode_labels = {

        "Smart Auto": "auto",

        "Fast Retrieval": "extractive"

    }

    selected_mode = st.radio(

        "Answer mode",

        list(mode_labels),

        horizontal=True

    )

    mode_descriptions = {

        "Smart Auto":
            "Recognized factual questions use "
            "structured sources. Other questions "
            "use evidence retrieval.",

        "Fast Retrieval":
            "Returns original passages without "
            "LLM generation."

    }

    st.caption(
        mode_descriptions[selected_mode]
    )

    st.info(
        "This assistant answers questions about "
        "the research project using documented evidence. Retrieval can return irrelevant passages. Review the supporting sources. Generative Qwen RAG is available only in the full local edition."
    )


    # ==========================================
    # CHAT HISTORY
    # ==========================================

    if "rag_history" not in st.session_state:

        st.session_state.rag_history = []


    history = st.session_state.rag_history

    controls = st.columns(2)

    if controls[0].button(
        "Clear Research Chat"
    ):

        history.clear()

        st.rerun()


    if controls[1].button(
        "Release AI Model Memory"
    ):

        with get_model_lock():

            release_rag_model()

            release_dialogue_models()

        st.success(
            "Model references released."
        )


    # ==========================================
    # ANSWER RENDERING
    # ==========================================

    def render_rag_result(result):

        labels = {

            "structured":
                "Structured Research Answer",

            "generative":
                "Generative AI Answer",

            "extractive_retrieval":
                "Retrieved Evidence",

            "extractive_fallback":
                "Extractive Fallback",

            "rejected":
                "Insufficient Evidence"

        }

        st.caption(
            labels.get(
                result["mode"],
                result["mode"]
            )
        )

        st.text(
            result["answer"]
        )

        st.caption(
            f'Response time: '
            f'{result["total_seconds"]:.4f} seconds'
        )

        if result.get("sources"):

            with st.expander(
                "View supporting sources"
            ):

                for item in result["sources"]:

                    st.markdown(
                        f'**[{item["citation"]}] '
                        f'{item["filename"]}**'
                    )

                    st.caption(
                        item.get("section", "")
                    )

                    score = item.get("score")

                    if score is not None:

                        st.caption(
                            f"Retrieval similarity: "
                            f"{score:.4f}"
                        )

                    st.text(
                        item.get("excerpt", "")
                    )

                    st.divider()

        validation = result.get(
            "validation", {}
        )

        if validation:

            with st.expander(
                "Answer validation details"
            ):

                st.json(validation)


    # Render previous messages
    for message in history:

        with st.chat_message("user"):

            st.text(message["question"])

        with st.chat_message("assistant"):

            render_rag_result(message)


    # ==========================================
    # EXAMPLE QUESTIONS
    # ==========================================

    examples = [

        "Why did we use LoRA?",

        "What is the total dataset size?",

        "Which model achieved the highest BLEU "
        "on the overall test set?",

        "Can all three implementations perform "
        "true batch inference?",

        "هل استخدمنا Transformer جاهز من PyTorch؟",

        "ازاي حسبنا BLEU؟",

        "ايه اقل موديل في استهلاك ذاكرة GPU؟"

    ]

    selected_example = st.selectbox(

        "Try an example question",

        ["Select a question"] + examples

    )

    example_clicked = st.button(
        "Ask Example"
    )

    typed_question = st.chat_input(
        "Ask about your research project...", max_chars=1000
    )

    question = typed_question

    if (
        example_clicked
        and selected_example != "Select a question"
    ):

        question = selected_example


    # ==========================================
    # GENERATE NEW ANSWER
    # ==========================================

    if question and question.strip():

        with st.chat_message("user"):

            st.text(question)

        try:

            with st.spinner(
                "Searching project evidence..."
            ):

                with get_model_lock():

                    selected_backend = (
                        mode_labels[selected_mode]
                    )

                    result = assistant.answer(

                        question,

                        mode=selected_backend,

                        top_k=5

                    )

            history.append(result)
            del history[:-20]

            with st.chat_message("assistant"):

                render_rag_result(result)

        except Exception as error:

            st.error(
                f"Research assistant error: {error}"
            )


    # ==========================================
    # EXPORT RESEARCH CONVERSATION
    # ==========================================

    if history:

        document = Document()

        document.add_heading(
            "Dialect AI — Research Conversation",
            0
        )

        for result in history:

            document.add_heading(
                "Question",
                level=2
            )

            document.add_paragraph(
                result["question"]
            )

            document.add_heading(
                "Answer",
                level=2
            )

            document.add_paragraph(
                result["answer"]
            )

            document.add_paragraph(
                "Mode: " + result["mode"]
            )

            for item in result.get(
                "sources", []
            ):

                document.add_paragraph(
                    f'[{item["citation"]}] '
                    f'{item["filename"]} — '
                    f'{item.get("section", "")}'
                )

        buffer = BytesIO()

        document.save(buffer)

        st.download_button(

            "Export Research Chat to Word",

            data=buffer.getvalue(),

            file_name="dialect_ai_research_chat.docx",

            mime=(
                "application/vnd.openxmlformats-"
                "officedocument.wordprocessingml.document"
            )

        )


    st.divider()

    st.caption(
        "Hybrid TF-IDF Retrieval • Structured Evidence "
        "• Cloud retrieval edition • No Paid API"
    )



elif page == "About":

    st.title("About the Project")

    st.subheader(
        "Multilingual Dialogue Generation"
    )

    st.write(
        "A comparative research project exploring "
        "recurrent, custom Transformer and pretrained "
        "multilingual neural architectures."
    )

    st.markdown("""
    ### Research objectives

    - English and Arabic dialogue generation.
    - Dialect-aware response generation.
    - Comparison of three neural architectures.
    - Generalization to held-out countries.
    - Computational efficiency and reproducibility.

    ### Limitations

    - Generated responses may contain factual,
      grammatical or speaker-selection errors.
    - Reference-overlap metrics do not fully measure
      conversational quality.
    - The qualitative evaluation is exploratory
      and AI-assisted.
    - Held-out countries refer to task-specific
      training, not necessarily model pretraining.
    - The system is an educational research prototype,
      not a general-purpose assistant.
    """)

st.divider()

st.caption(
    "Dialect AI V2.0 • Multilingual Dialogue "
    "Generation • Cloud CPU Research Prototype"
)
