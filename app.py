"""
WordLab – Interactive Word Embedding Explorer

Main Streamlit entry point.
Responsibilities:
- Page configuration and lightweight academic navy/blue CSS styling.
- Sidebar navigation across all 6 pages.
- Safe loading and caching of the pretrained GloVe model via `model_loader.py`.
- Homepage (Introduction) and About / References page.
- Routing to the four modular experiment pages.
"""

import streamlit as st

from modules.analogy import render_analogy_calculator
from modules.model_loader import (
    MODEL_INFO,
    MODEL_NAME,
    get_cached_model,
    get_model_summary,
)
from modules.similarity import render_similarity_explorer
from modules.vector_explorer import render_vector_explorer
from modules.visualization import render_visualization

# Page navigation labels (kept in one ordered list for consistency)
PAGE_HOME = "Home / Introduction"
PAGE_VECTOR = "Word Vector Explorer"
PAGE_SIMILARITY = "Semantic Similarity"
PAGE_ANALOGY = "Word Analogy Calculator"
PAGE_VIZ = "PCA / t-SNE Visualization"
PAGE_ABOUT = "About / References"

PAGES = [
    PAGE_HOME,
    PAGE_VECTOR,
    PAGE_SIMILARITY,
    PAGE_ANALOGY,
    PAGE_VIZ,
    PAGE_ABOUT,
]


def inject_custom_css() -> None:
    """
    Apply lightweight CSS for a clean, modern academic interface.

    Palette:
    - Dark navy (#0F2942) for primary headings and hero banner
    - Blue accent (#1D4ED8) for borders and interactive highlights
    - Neutral light slate (#F8FAFC / #FFFFFF) for clean readability
    """
    st.markdown(
        """
        <style>
            .stApp {
                background-color: #F8FAFC;
            }
            .block-container {
                padding-top: 2rem;
                padding-bottom: 2.5rem;
                max-width: 1120px;
            }
            section[data-testid="stSidebar"] {
                background-color: #FFFFFF;
                border-right: 1px solid #E2E8F0;
            }
            .wordlab-hero {
                background: linear-gradient(135deg, #0F2942 0%, #1E3A8A 100%);
                color: #FFFFFF;
                padding: 2rem 2.2rem;
                border-radius: 12px;
                margin-bottom: 1.5rem;
                box-shadow: 0 4px 12px rgba(15, 41, 66, 0.12);
            }
            .wordlab-hero h1 {
                color: #FFFFFF;
                font-size: 2rem;
                font-weight: 700;
                margin: 0 0 0.6rem 0;
                line-height: 1.25;
            }
            .wordlab-hero p {
                color: #DBEAFE;
                font-size: 1.05rem;
                margin: 0;
                max-width: 760px;
                line-height: 1.55;
            }
            .wordlab-badge {
                display: inline-block;
                background-color: rgba(255, 255, 255, 0.14);
                color: #EFF6FF;
                font-size: 0.78rem;
                font-weight: 600;
                letter-spacing: 0.04em;
                text-transform: uppercase;
                padding: 0.25rem 0.7rem;
                border-radius: 999px;
                margin-bottom: 0.8rem;
            }
            .wordlab-card {
                background-color: #FFFFFF;
                border: 1px solid #E2E8F0;
                border-top: 4px solid #1D4ED8;
                border-radius: 10px;
                padding: 1.15rem 1.25rem 0.95rem 1.25rem;
                margin-bottom: 0.5rem;
                min-height: 145px;
                box-shadow: 0 1px 4px rgba(15, 41, 66, 0.04);
            }
            .wordlab-card-num {
                color: #1D4ED8;
                font-size: 0.78rem;
                font-weight: 700;
                text-transform: uppercase;
                letter-spacing: 0.05em;
                margin-bottom: 0.3rem;
            }
            .wordlab-card h3 {
                color: #0F2942;
                font-size: 1.12rem;
                margin: 0 0 0.45rem 0;
            }
            .wordlab-card p {
                color: #475569;
                font-size: 0.93rem;
                line-height: 1.5;
                margin: 0;
            }
            .wordlab-info-box {
                background-color: #FFFFFF;
                border: 1px solid #E2E8F0;
                border-left: 4px solid #0F2942;
                border-radius: 8px;
                padding: 1.1rem 1.25rem;
                height: 100%;
            }
            .wordlab-info-box h4 {
                color: #0F2942;
                margin: 0 0 0.5rem 0;
                font-size: 1rem;
            }
            .wordlab-info-box p {
                color: #334155;
                font-size: 0.93rem;
                line-height: 1.55;
                margin: 0;
            }
            div[data-testid="stMetric"] {
                background-color: #FFFFFF;
                border: 1px solid #E2E8F0;
                border-radius: 8px;
                padding: 0.75rem 0.95rem;
            }
        </style>
        """,
        unsafe_allow_html=True,
    )


def navigate_to(page_name: str) -> None:
    """
    Update the active sidebar page via callback.

    Why it is needed:
        Streamlit forbids modifying a widget's session_state key after the
        widget has been rendered. Using `on_click=navigate_to` safely updates
        `nav_page` before the next rerun renders the sidebar.
    """
    st.session_state["nav_page"] = page_name


def load_model_safely():
    """
    Load the cached GloVe model and return (model, error_message).

    Returns:
        tuple: (KeyedVectors, None) on success, or (None, friendly_error) on failure.
    """
    try:
        model = get_cached_model(MODEL_NAME)
        return model, None
    except RuntimeError as error:
        return None, str(error)
    except Exception:
        return (
            None,
            f"An unexpected error occurred while loading '{MODEL_NAME}'. "
            "Please check your environment and try again.",
        )


def render_sidebar(summary: dict | None, load_error: str | None) -> str:
    """
    Render clean sidebar navigation and a compact model status panel.

    Returns:
        str: The currently selected page name.
    """
    if "nav_page" not in st.session_state:
        st.session_state["nav_page"] = PAGE_HOME

    with st.sidebar:
        st.markdown(
            "<h2 style='color:#0F2942; margin-bottom:0.1rem;'>WordLab</h2>"
            "<p style='color:#64748B; font-size:0.86rem; margin-top:0;'>"
            "Interactive Word Embedding Explorer</p>",
            unsafe_allow_html=True,
        )
        st.divider()

        selected_page = st.radio(
            "Navigation",
            options=PAGES,
            key="nav_page",
            label_visibility="collapsed",
        )

        st.divider()
        st.markdown("**Model Status**")
        if summary is not None:
            st.success(f"Loaded: `{summary['model_name']}`")
            st.caption(
                f"Dimensions: **{summary['vector_size']}**  \n"
                f"Vocabulary: **{summary['vocab_size']:,}** words"
            )
        elif load_error is not None:
            st.error("Model unavailable")
            st.caption("Open an experiment page for details.")
        else:
            st.caption(f"Model: `{MODEL_NAME}`")

        st.divider()
        st.caption("Year 4 NLP Classroom Demo  \nPretrained GloVe · No API / LLM")

    return selected_page


def render_home_page(summary: dict | None, load_error: str | None) -> None:
    """Render the WordLab welcoming homepage and four experiment cards."""
    st.markdown(
        """
        <div class="wordlab-hero">
            <div class="wordlab-badge">NLP Interactive Lab</div>
            <h1>WordLab – Interactive Word Embedding Explorer</h1>
            <p>
                Explore how computers represent words as numerical vectors and
                discover how NLP models identify relationships between words
                using real pretrained GloVe embeddings.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Brief introduction to word embeddings + GloVe model facts
    intro_col, model_col = st.columns([1.25, 1])
    with intro_col:
        st.markdown(
            """
            <div class="wordlab-info-box">
                <h4>What are Word Embeddings?</h4>
                <p>
                    Instead of treating words as isolated symbols, modern NLP
                    models map every word into a dense list of real numbers called
                    a <strong>vector</strong>. Words that appear in similar
                    contexts end up near each other in this mathematical space —
                    allowing computers to compare meanings, solve simple analogies,
                    and group related concepts.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with model_col:
        vocab_text = f"{summary['vocab_size']:,} words" if summary else "~400,000 words"
        dim_text = f"{summary['vector_size']}" if summary else str(MODEL_INFO["dimensions"])
        st.markdown(
            f"""
            <div class="wordlab-info-box">
                <h4>Pretrained Model: GloVe</h4>
                <p>
                    <strong>ID:</strong> <code>{MODEL_NAME}</code><br>
                    <strong>Corpus:</strong> {MODEL_INFO['corpus']}<br>
                    <strong>Dimensions:</strong> {dim_text} numbers per word<br>
                    <strong>Vocabulary:</strong> {vocab_text} (lowercase)
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    if load_error is not None:
        st.warning(
            f"The pretrained model could not be loaded right now: {load_error}"
        )

    st.markdown("### Explore the Four Experiments")
    st.caption(
        "Use the buttons below or the sidebar menu on the left to jump into any experiment."
    )

    cards = [
        (
            "Experiment 1",
            "Word Vector Explorer",
            "Inspect the actual 100-dimensional numerical vector for any word, "
            "view its first 10 values, and plot selected dimensions.",
            PAGE_VECTOR,
            "Open Vector Explorer",
        ),
        (
            "Experiment 2",
            "Semantic Similarity",
            "Compare the relationships between two words using cosine similarity, "
            "inspect the formula, and view their top 5 nearest neighbors.",
            PAGE_SIMILARITY,
            "Open Similarity Explorer",
        ),
        (
            "Experiment 3",
            "Word Analogy",
            "Discover relationships through vector arithmetic (A − B + C ≈ D), "
            "such as king − man + woman, and rank the top 5 candidates.",
            PAGE_ANALOGY,
            "Open Analogy Calculator",
        ),
        (
            "Experiment 4",
            "Word Visualization",
            "Reduce 100-dimensional word embeddings into 2D using PCA and t-SNE "
            "to inspect clusters with interactive Plotly scatter plots.",
            PAGE_VIZ,
            "Open Visualization",
        ),
    ]

    # Render cards in a balanced 2x2 grid
    row1 = st.columns(2)
    row2 = st.columns(2)
    slots = [row1[0], row1[1], row2[0], row2[1]]

    for col, (label, title, desc, target_page, button_text) in zip(slots, cards):
        with col:
            st.markdown(
                f"""
                <div class="wordlab-card">
                    <div class="wordlab-card-num">{label}</div>
                    <h3>{title}</h3>
                    <p>{desc}</p>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.button(
                button_text,
                key=f"card_btn_{target_page}",
                on_click=navigate_to,
                args=(target_page,),
                width="stretch",
            )

    st.divider()
    start_col, tip_col = st.columns([1, 2.6])
    with start_col:
        st.button(
            "Start Exploring →",
            type="primary",
            on_click=navigate_to,
            args=(PAGE_VECTOR,),
            width="stretch",
        )
    with tip_col:
        st.caption(
            "All calculations run locally on your machine using real pretrained "
            "GloVe vectors loaded via Gensim — no external APIs or hardcoded scores."
        )


def render_about_page(summary: dict | None) -> None:
    """Render the About / References page with model info, limitations, and citations."""
    st.header("About / References")
    st.write(
        "**WordLab – Interactive Word Embedding Explorer** is an educational "
        "web application designed for university Natural Language Processing (NLP) "
        "classes and live classroom demonstrations."
    )

    st.subheader("Important Project Scope")
    st.info(
        "WordLab uses **pretrained GloVe word embeddings** "
        "(`glove-wiki-gigaword-100`) loaded via Gensim. It does **not** train a "
        "new Word2Vec or GloVe model from scratch, and it does **not** use an "
        "LLM or external API to generate similarity scores or analogies."
    )

    col_tech, col_model = st.columns(2)
    with col_tech:
        st.subheader("Technology Stack")
        st.markdown(
            """
            - **Python** — Core programming language
            - **Streamlit** — Interactive web interface & caching
            - **Gensim** — Pretrained GloVe model loading & neighbor search
            - **NumPy** — Vector arithmetic and cosine similarity
            - **SciPy** — Scientific computing backend for Gensim/scikit-learn
            - **Scikit-learn** — PCA and t-SNE dimensionality reduction
            - **Plotly** — Interactive bar, gauge, and scatter charts
            """
        )

    with col_model:
        st.subheader("Pretrained Model Details")
        vocab_str = f"{summary['vocab_size']:,} words" if summary else "~400,000 words"
        dim_str = str(summary["vector_size"]) if summary else str(MODEL_INFO["dimensions"])
        st.markdown(
            f"""
            - **Model ID:** `{MODEL_NAME}`
            - **Algorithm:** {MODEL_INFO['algorithm']}
            - **Training Corpus:** {MODEL_INFO['corpus']}
            - **Dimensions:** {dim_str}
            - **Vocabulary Size:** {vocab_str}
            - **Casing:** Lowercase single tokens
            """
        )

    st.subheader("Known Limitations")
    st.markdown(
        """
        - **Static embeddings:** Each word has only one vector regardless of context
          (for example, *bank* as a river bank vs. a financial bank share one vector).
        - **Out-of-vocabulary (OOV) words:** Misspellings, brand-new slang, and some
          multi-word names (such as `phnom_penh`) are absent from the vocabulary.
        - **Contextual similarity ≠ synonymy:** Antonyms like `happy` and `sad` can
          score high on cosine similarity because they appear in similar contexts.
        - **Corpus biases & approximate analogies:** Vectors reflect patterns and
          biases present in Wikipedia 2014 and Gigaword 5 news articles; analogies are
          geometric approximations rather than guaranteed facts.
        - **2D projection loss:** PCA and t-SNE compress 100 dimensions into 2, so
          distances and cluster sizes in plots (especially t-SNE) are only approximations.
        """
    )

    st.subheader("References")
    st.markdown(
        """
        - Pennington, J., Socher, R., & Manning, C. D. (2014). *GloVe: Global Vectors for
          Word Representation*. EMNLP 2014. https://nlp.stanford.edu/projects/glove/
        - Mikolov, T., Chen, K., Corrado, G., & Dean, J. (2013). *Efficient Estimation of
          Word Representations in Vector Space* (Word2Vec). https://arxiv.org/abs/1301.3781
        - Gensim Documentation (`KeyedVectors` & `downloader`):
          https://radimrehurek.com/gensim/
        - Scikit-learn Documentation (`PCA` & `TSNE`):
          https://scikit-learn.org/stable/modules/manifold.html
        - Streamlit Documentation: https://docs.streamlit.io/
        - Plotly Python Documentation: https://plotly.com/python/
        """
    )


def render_model_required_error(load_error: str | None) -> None:
    """Display a clear, friendly message when an experiment page lacks the model."""
    st.error(
        load_error
        or f"The pretrained model `{MODEL_NAME}` is not available right now."
    )
    st.info(
        "Tip: Verify your internet connection for the first download, check that "
        "`requirements.txt` is installed in your virtual environment, and click "
        "your browser's refresh button (or restart `streamlit run app.py`)."
    )


def main() -> None:
    """Configure the Streamlit app, load the cached model, and route pages."""
    st.set_page_config(
        page_title="WordLab – Interactive Word Embedding Explorer",
        page_icon="📘",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    inject_custom_css()

    # Load and cache the pretrained GloVe model once across all pages
    model, load_error = load_model_safely()
    summary = get_model_summary(model) if model is not None else None

    selected_page = render_sidebar(summary, load_error)

    if selected_page == PAGE_HOME:
        render_home_page(summary, load_error)
    elif selected_page == PAGE_VECTOR:
        if model is None:
            render_model_required_error(load_error)
        else:
            render_vector_explorer(model)
    elif selected_page == PAGE_SIMILARITY:
        if model is None:
            render_model_required_error(load_error)
        else:
            render_similarity_explorer(model)
    elif selected_page == PAGE_ANALOGY:
        if model is None:
            render_model_required_error(load_error)
        else:
            render_analogy_calculator(model)
    elif selected_page == PAGE_VIZ:
        if model is None:
            render_model_required_error(load_error)
        else:
            render_visualization(model)
    elif selected_page == PAGE_ABOUT:
        render_about_page(summary)


if __name__ == "__main__":
    main()
