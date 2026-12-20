"""
Semantic Similarity Explorer module for WordLab (Feature 2).

Demonstrates how computers measure the relationship between two word vectors
using cosine similarity:

    cos(A, B) = (A · B) / (||A|| × ||B||)

Design note:
- Uses NumPy to compute cosine similarity directly so students can see the
  formula in readable Python code (and verify it matches Gensim).
- Separates calculation and plotting functions from the Streamlit UI so this
  module can be tested independently from the terminal.
"""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from utils.helpers import (
    clean_word,
    is_word_in_vocab,
    suggest_similar_words,
)

# Consistent navy / blue visual palette matching WordLab's design direction
NAVY_COLOR = "#0F2942"
BLUE_ACCENT = "#1D4ED8"
LIGHT_BLUE_TRACK = "#E2E8F0"


def calculate_cosine_similarity(vector_a: np.ndarray, vector_b: np.ndarray) -> float:
    """
    Calculate cosine similarity between two numeric vectors using NumPy.

    Inputs:
        vector_a (np.ndarray): First word vector.
        vector_b (np.ndarray): Second word vector.

    Returns:
        float: Cosine similarity score clamped safely to the range [-1.0, 1.0].

    Raises:
        ValueError: If either vector has zero length (norm == 0).

    Why it is needed:
        Implements the exact classroom formula (A · B) / (||A|| × ||B||) so
        students can connect the math directly to the running code.
    """
    a = np.asarray(vector_a, dtype=float)
    b = np.asarray(vector_b, dtype=float)

    norm_a = np.linalg.norm(a)
    norm_b = np.linalg.norm(b)

    if norm_a == 0 or norm_b == 0:
        raise ValueError("Cannot compute cosine similarity for a zero-length vector.")

    score = float(np.dot(a, b) / (norm_a * norm_b))
    # Clamp tiny floating-point rounding drift (e.g., 1.0000001 -> 1.0)
    return float(np.clip(score, -1.0, 1.0))


def interpret_similarity_score(score: float) -> str:
    """
    Return a plain-language interpretation of a cosine similarity score.

    Inputs:
        score (float): Cosine similarity score between -1 and +1.

    Returns:
        str: Short educational description of vector direction alignment.

    Why it is needed:
        Helps beginners interpret the number as vector direction rather than
        a literal percentage of human understanding.
    """
    if score >= 0.75:
        return (
            "Very similar vector directions — these words frequently appear in "
            "closely related contexts."
        )
    if score >= 0.45:
        return (
            "Moderately similar vector directions — these words share noticeable "
            "contextual overlap."
        )
    if score >= 0.15:
        return (
            "Slightly similar vector directions — some weak contextual connection "
            "may exist."
        )
    if score > -0.15:
        return (
            "Nearly perpendicular directions — these words are largely unrelated "
            "in the model's context patterns."
        )
    return (
        "Opposite-leaning vector directions — the model tends to place these "
        "words on opposing sides of the vector space."
    )


def compare_words(model, raw_word_a: str, raw_word_b: str, top_n: int = 5) -> dict:
    """
    Compare two words using cosine similarity and retrieve top neighbors.

    Inputs:
        model (gensim.models.KeyedVectors): Loaded pretrained GloVe model.
        raw_word_a (str): First word entered by the user.
        raw_word_b (str): Second word entered by the user.
        top_n (int): Number of nearest neighbor words to fetch for each word.

    Returns:
        dict: Structured result with status ("ok", "empty", or "not_found"),
              cleaned words, similarity score, dot product, norms, nearest
              neighbors, and helpful error/suggestion metadata when invalid.
    """
    word_a = clean_word(raw_word_a)
    word_b = clean_word(raw_word_b)

    if not word_a or not word_b:
        return {
            "status": "empty",
            "message": "Please enter both Word A and Word B before clicking Compare.",
        }

    missing = []
    suggestions = {}
    for label, word in [("Word A", word_a), ("Word B", word_b)]:
        if not is_word_in_vocab(model, word):
            missing.append((label, word))
            suggestions[word] = suggest_similar_words(word, model)

    if missing:
        missing_text = ", ".join(f"{label} ('{word}')" for label, word in missing)
        return {
            "status": "not_found",
            "message": f"Not found in the GloVe vocabulary: {missing_text}.",
            "missing": missing,
            "suggestions": suggestions,
        }

    vector_a = np.asarray(model[word_a], dtype=float)
    vector_b = np.asarray(model[word_b], dtype=float)

    try:
        score = calculate_cosine_similarity(vector_a, vector_b)
    except ValueError as error:
        return {
            "status": "error",
            "message": str(error),
        }

    # Fetch top similar neighbors directly from the pretrained model
    neighbors_a = model.most_similar(word_a, topn=top_n)
    neighbors_b = model.most_similar(word_b, topn=top_n)

    return {
        "status": "ok",
        "word_a": word_a,
        "word_b": word_b,
        "similarity": score,
        "dot_product": float(np.dot(vector_a, vector_b)),
        "norm_a": float(np.linalg.norm(vector_a)),
        "norm_b": float(np.linalg.norm(vector_b)),
        "interpretation": interpret_similarity_score(score),
        "neighbors_a": neighbors_a,
        "neighbors_b": neighbors_b,
        "same_word": word_a == word_b,
    }


def create_similarity_gauge(score: float, word_a: str, word_b: str) -> go.Figure:
    """
    Create a clean Plotly gauge displaying cosine similarity on the [-1, +1] scale.

    Inputs:
        score (float): Cosine similarity score in [-1, 1].
        word_a (str): First compared word.
        word_b (str): Second compared word.

    Returns:
        plotly.graph_objects.Figure: Gauge indicator figure.
    """
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=round(score, 4),
            number={"valueformat": ".4f", "font": {"color": NAVY_COLOR, "size": 40}},
            title={
                "text": f"Cosine Similarity: '{word_a}' vs '{word_b}'",
                "font": {"size": 16, "color": NAVY_COLOR},
            },
            gauge={
                "axis": {"range": [-1, 1], "tickvals": [-1, -0.5, 0, 0.5, 1]},
                "bar": {"color": BLUE_ACCENT, "thickness": 0.35},
                "bgcolor": "white",
                "borderwidth": 1,
                "bordercolor": "#CBD5E1",
                "steps": [
                    {"range": [-1, -0.15], "color": "#CBD5E1"},
                    {"range": [-0.15, 0.15], "color": "#E2E8F0"},
                    {"range": [0.15, 0.45], "color": "#DBEAFE"},
                    {"range": [0.45, 0.75], "color": "#93C5FD"},
                    {"range": [0.75, 1], "color": "#60A5FA"},
                ],
                "threshold": {
                    "line": {"color": NAVY_COLOR, "width": 3},
                    "thickness": 0.8,
                    "value": score,
                },
            },
        )
    )

    fig.update_layout(
        height=300,
        margin=dict(l=30, r=30, t=55, b=20),
        template="plotly_white",
    )
    return fig


def _neighbors_to_dataframe(neighbors: list[tuple[str, float]]) -> pd.DataFrame:
    """Convert Gensim's (word, score) neighbor list into a clean display table."""
    return pd.DataFrame(
        [
            {"Rank": idx + 1, "Word": word, "Cosine Similarity": round(float(sim), 4)}
            for idx, (word, sim) in enumerate(neighbors)
        ]
    )


def render_similarity_explorer(model) -> None:
    """
    Render the Semantic Similarity Explorer experiment inside Streamlit.

    Inputs:
        model (gensim.models.KeyedVectors): Loaded pretrained GloVe model.
    """
    st.header("2. Semantic Similarity Explorer")
    st.write(
        "Cosine similarity measures the **angle** between two word vectors. "
        "Values range from **-1** (opposite directions) through **0** "
        "(perpendicular) to **+1** (same direction)."
    )
    st.latex(r"\cos(A, B) = \frac{A \cdot B}{\|A\| \times \|B\|}")

    # Input form for Word A and Word B
    with st.form("similarity_form"):
        col_a, col_b = st.columns(2)
        with col_a:
            raw_word_a = st.text_input(
                "Word A",
                value="cat",
                placeholder="e.g., cat, happy, computer",
            )
        with col_b:
            raw_word_b = st.text_input(
                "Word B",
                value="dog",
                placeholder="e.g., dog, sad, laptop",
            )

        show_neighbors_b = st.checkbox(
            "Also show top 5 most similar words for Word B",
            value=True,
        )
        submitted = st.form_submit_button("Compare", type="primary")

    st.caption(
        "Try classroom examples: `cat` vs `dog`, `happy` vs `sad`, "
        "or `computer` vs `laptop`."
    )

    if submitted:
        st.session_state["similarity_result"] = compare_words(
            model, raw_word_a, raw_word_b, top_n=5
        )
        st.session_state["similarity_show_b"] = show_neighbors_b

    result = st.session_state.get("similarity_result")
    show_b = st.session_state.get("similarity_show_b", True)

    if result is None:
        st.info("Enter two words and click **Compare** to calculate their cosine similarity.")
        return

    st.divider()

    if result["status"] == "empty":
        st.warning(result["message"])
        return

    if result["status"] == "error":
        st.error(result["message"])
        return

    if result["status"] == "not_found":
        st.error(result["message"])
        for word, word_suggestions in result["suggestions"].items():
            if word_suggestions:
                st.info(
                    f"Suggestions for `{word}`: "
                    + ", ".join(f"`{s}`" for s in word_suggestions)
                )
        return

    word_a = result["word_a"]
    word_b = result["word_b"]
    score = result["similarity"]

    # Score summary metrics + visual gauge
    left_col, right_col = st.columns([1.2, 1])
    with left_col:
        gauge_fig = create_similarity_gauge(score, word_a, word_b)
        st.plotly_chart(gauge_fig, width="stretch")
    with right_col:
        st.markdown("#### Calculation Breakdown")
        st.metric("Cosine Similarity", f"{score:.4f}")
        st.metric("Dot Product (A · B)", f"{result['dot_product']:.4f}")
        m_a, m_b = st.columns(2)
        m_a.metric(f"||{word_a}||", f"{result['norm_a']:.4f}")
        m_b.metric(f"||{word_b}||", f"{result['norm_b']:.4f}")

    if result["same_word"]:
        st.caption(
            f"Note: Both inputs normalized to `{word_a}`, so the angle between "
            "a vector and itself is 0° (cosine similarity = 1.0000)."
        )

    st.success(f"**Interpretation:** {result['interpretation']}")

    # Nearest neighbors
    st.markdown("#### Nearest Neighbors in GloVe Space")
    if show_b:
        n_col_a, n_col_b = st.columns(2)
        with n_col_a:
            st.markdown(f"**Top 5 most similar to `{word_a}`**")
            st.dataframe(
                _neighbors_to_dataframe(result["neighbors_a"]),
                width="stretch",
                hide_index=True,
            )
        with n_col_b:
            st.markdown(f"**Top 5 most similar to `{word_b}`**")
            st.dataframe(
                _neighbors_to_dataframe(result["neighbors_b"]),
                width="stretch",
                hide_index=True,
            )
    else:
        st.markdown(f"**Top 5 most similar to `{word_a}`**")
        st.dataframe(
            _neighbors_to_dataframe(result["neighbors_a"]),
            width="stretch",
            hide_index=True,
        )

    # Educational caution about cosine similarity & antonyms
    st.info(
        "**Important NLP insight:** A high cosine similarity does **not** mean "
        "a literal percentage of semantic similarity or true human understanding. "
        "In fact, **antonyms** (like `happy` and `sad`) often receive relatively "
        "high scores because they appear in very similar sentence contexts "
        "(e.g., *'I feel ___ today'*)."
    )


def main() -> None:
    """
    Quick standalone test for Phase 4.

    Run from the WordLab folder with:
        python -m modules.similarity
    """
    from modules.model_loader import load_glove_model

    print("Loading pretrained GloVe model for Semantic Similarity test...")
    model = load_glove_model()

    pairs = [
        ("cat", "dog"),
        ("happy", "sad"),
        ("computer", "laptop"),
        ("cat", "unknownwordxyz"),
        ("cat", ""),
    ]

    for a, b in pairs:
        res = compare_words(model, a, b, top_n=5)
        print(f"\nCompare ({a!r}, {b!r}) -> status: {res['status']}")
        if res["status"] == "ok":
            gensim_score = float(model.similarity(res["word_a"], res["word_b"]))
            diff = abs(res["similarity"] - gensim_score)
            print(f"  NumPy cosine  : {res['similarity']:.6f}")
            print(f"  Gensim cosine : {gensim_score:.6f} (abs diff: {diff:.2e})")
            print(f"  Interpretation: {res['interpretation']}")
            print(
                f"  Top 5 for {res['word_a']!r}: "
                + ", ".join(f"{w} ({s:.3f})" for w, s in res["neighbors_a"])
            )
            fig = create_similarity_gauge(res["similarity"], res["word_a"], res["word_b"])
            print(f"  Gauge OK      : value={fig.data[0].value}")
        else:
            print(f"  Message       : {res['message']}")


if __name__ == "__main__":
    main()
