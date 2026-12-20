"""
Word Vector Explorer module for WordLab (Feature 1).

Demonstrates how a pretrained GloVe model represents a single word as a dense
100-dimensional numerical vector.

Design note:
- Logic functions (`explore_word`, `create_vector_bar_chart`) are separated
  from the Streamlit interface (`render_vector_explorer`) so the core behavior
  can be tested directly from the terminal.
"""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from utils.helpers import (
    clean_word,
    format_vector_values,
    is_word_in_vocab,
    suggest_similar_words,
)

# Consistent navy / blue visual palette matching WordLab's design direction
POSITIVE_BAR_COLOR = "#1D4ED8"  # Blue accent for positive values
NEGATIVE_BAR_COLOR = "#64748B"  # Neutral slate for negative values


def explore_word(model, raw_word: str) -> dict:
    """
    Look up a word in the pretrained model and return its embedding details.

    Inputs:
        model (gensim.models.KeyedVectors): Loaded pretrained GloVe model.
        raw_word (str): Word entered by the user.

    Returns:
        dict: Result dictionary containing:
            - status (str): "ok", "empty", or "not_found"
            - original_input (str): The raw text the user typed
            - word (str): Cleaned lowercase word
            - vector (np.ndarray | None): Actual 100-D vector if found
            - dimensions (int): Number of dimensions (100 for GloVe-100)
            - first_10 (list[float]): First 10 rounded values
            - norm (float): Vector magnitude (L2 norm)
            - min_value (float), max_value (float): Value range
            - suggestions (list[str]): Close vocabulary words if not found

    Why it is needed:
        Validates input, retrieves the real pretrained vector safely, and
        prepares summary statistics in one easy-to-test function.
    """
    cleaned = clean_word(raw_word)

    if not cleaned:
        return {
            "status": "empty",
            "original_input": raw_word or "",
            "word": "",
            "message": "Please enter a word before clicking Explore.",
            "suggestions": [],
        }

    if not is_word_in_vocab(model, cleaned):
        suggestions = suggest_similar_words(cleaned, model)
        return {
            "status": "not_found",
            "original_input": raw_word,
            "word": cleaned,
            "message": (
                f"'{cleaned}' was not found in the GloVe vocabulary "
                "(note: the model only knows single lowercase tokens learned "
                "from Wikipedia 2014 + Gigaword 5)."
            ),
            "suggestions": suggestions,
        }

    # Retrieve the actual pretrained vector (100 floats)
    vector = np.asarray(model[cleaned], dtype=float)

    return {
        "status": "ok",
        "original_input": raw_word,
        "word": cleaned,
        "vector": vector,
        "dimensions": int(vector.shape[0]),
        "first_10": format_vector_values(vector, count=10, decimals=4),
        "norm": float(np.linalg.norm(vector)),
        "min_value": float(np.min(vector)),
        "max_value": float(np.max(vector)),
        "suggestions": [],
    }


def create_vector_bar_chart(
    word: str,
    vector: np.ndarray,
    num_dimensions: int = 20,
) -> go.Figure:
    """
    Create an interactive Plotly bar chart showing selected vector dimensions.

    Inputs:
        word (str): The word whose vector is plotted.
        vector (np.ndarray): Full 100-dimensional word vector.
        num_dimensions (int): Number of leading dimensions to display.

    Returns:
        plotly.graph_objects.Figure: Interactive bar chart figure.

    Why it is needed:
        Visualizing dimension values makes dense numerical vectors easier for
        students to inspect than reading a long list of numbers.
    """
    count = max(1, min(num_dimensions, len(vector)))
    dim_labels = [f"Dim {i + 1}" for i in range(count)]
    values = vector[:count]

    # Use blue for positive values and neutral slate for negative values
    colors = [
        POSITIVE_BAR_COLOR if val >= 0 else NEGATIVE_BAR_COLOR
        for val in values
    ]

    fig = go.Figure(
        data=[
            go.Bar(
                x=dim_labels,
                y=values,
                marker_color=colors,
                hovertemplate="<b>%{x}</b><br>Value: %{y:.4f}<extra></extra>",
            )
        ]
    )

    fig.add_hline(y=0, line_width=1, line_color="#94A3B8")

    fig.update_layout(
        title=f"First {count} Vector Dimensions for '{word}'",
        xaxis_title="Embedding Dimension",
        yaxis_title="Numerical Value",
        template="plotly_white",
        height=400,
        margin=dict(l=40, r=20, t=60, b=50),
        showlegend=False,
    )

    return fig


def render_vector_explorer(model) -> None:
    """
    Render the Word Vector Explorer experiment inside Streamlit.

    Inputs:
        model (gensim.models.KeyedVectors): Loaded pretrained GloVe model.
    """
    st.header("1. Word Vector Explorer")
    st.write(
        "Computers cannot read text directly. Word embeddings convert each word "
        "into a **dense vector of real numbers**. In our pretrained GloVe model, "
        "every known word is represented by **100 numbers**."
    )

    # Input form so pressing Enter or clicking Explore triggers lookup cleanly
    with st.form("vector_explorer_form"):
        col_input, col_dims = st.columns([3, 1])
        with col_input:
            raw_word = st.text_input(
                "Enter a word to explore",
                value="computer",
                placeholder="e.g., computer, cat, science",
                help="Words are automatically lowercased to match the GloVe vocabulary.",
            )
        with col_dims:
            dims_to_plot = st.selectbox(
                "Chart dimensions",
                options=[10, 20, 50, 100],
                index=1,
                help="Choose how many leading dimensions to show in the bar chart.",
            )

        submitted = st.form_submit_button("Explore", type="primary")

    # Save the last explored word in session state so results stay visible on rerun
    if submitted:
        st.session_state["explorer_result"] = explore_word(model, raw_word)
        st.session_state["explorer_dims"] = dims_to_plot

    result = st.session_state.get("explorer_result")
    selected_dims = st.session_state.get("explorer_dims", dims_to_plot)

    if result is None:
        st.info("Enter a word (for example, `computer`) and click **Explore** to inspect its vector.")
        return

    st.divider()

    if result["status"] == "empty":
        st.warning(result["message"])
        return

    if result["status"] == "not_found":
        st.error(result["message"])
        if result["suggestions"]:
            st.info(
                "Did you mean one of these words in the vocabulary? "
                + ", ".join(f"`{w}`" for w in result["suggestions"])
            )
        return

    # Valid result display
    word = result["word"]
    vector = result["vector"]

    if result["original_input"].strip() != word:
        st.caption(
            f"Normalized input `{result['original_input'].strip()}` → `{word}` "
            "(GloVe uses lowercase vocabulary)."
        )

    st.subheader(f"Results for `{word}`")

    # Key summary metrics
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Word Found", word)
    m2.metric("Total Dimensions", result["dimensions"])
    m3.metric("Vector Length (L2 Norm)", f"{result['norm']:.2f}")
    m4.metric("Value Range", f"{result['min_value']:.2f} to {result['max_value']:.2f}")

    # First 10 vector values shown in a clean compact single-row table
    st.markdown("#### First 10 Vector Values")
    first_10_df = pd.DataFrame(
        [[val for val in result["first_10"]]],
        columns=[f"Dim {i + 1}" for i in range(10)],
        index=["Value"],
    )
    st.dataframe(first_10_df, width="stretch")

    # Bar chart of selected dimensions
    st.markdown("#### Visual Profile of Selected Dimensions")
    fig = create_vector_bar_chart(word, vector, num_dimensions=selected_dims)
    st.plotly_chart(fig, width="stretch")
    st.caption(
        "Blue bars show positive values; slate-gray bars show negative values. "
        "Hover over any bar to inspect its exact value."
    )

    # Expandable full 100-dimensional vector
    with st.expander(f"View all {result['dimensions']} vector values"):
        full_df = pd.DataFrame(
            {
                "Dimension": [f"Dim {i + 1}" for i in range(result["dimensions"])],
                "Value": format_vector_values(vector, count=None, decimals=6),
            }
        )
        st.dataframe(full_df, width="stretch", height=320)

    # Educational interpretation note
    st.info(
        "**How to interpret this:** Each number is one coordinate in a "
        "100-dimensional space learned from word co-occurrence statistics. "
        "**Individual dimensions (like Dim 1 or Dim 7) do not have fixed, "
        "human-readable meanings** such as 'is an animal' or 'is technology.' "
        "Meaning emerges from the **overall pattern of all 100 numbers together**, "
        "especially when we compare two word vectors."
    )


def main() -> None:
    """
    Quick standalone test for Phase 3.

    Run from the WordLab folder with:
        python -m modules.vector_explorer
    """
    from modules.model_loader import load_glove_model

    print("Loading pretrained GloVe model for Word Vector Explorer test...")
    model = load_glove_model()

    test_cases = ["computer", "Computer", "asdkjhxzy", "computr", ""]
    for raw_word in test_cases:
        res = explore_word(model, raw_word)
        print(f"\nInput: {raw_word!r} -> status: {res['status']}")
        if res["status"] == "ok":
            print(f"  Word       : {res['word']}")
            print(f"  Dimensions : {res['dimensions']}")
            print(f"  First 10   : {res['first_10']}")
            print(f"  L2 Norm    : {res['norm']:.4f}")
            fig = create_vector_bar_chart(res["word"], res["vector"], num_dimensions=20)
            print(f"  Chart OK   : {len(fig.data[0].x)} bars generated")
        else:
            print(f"  Message    : {res['message']}")
            if res["suggestions"]:
                print(f"  Suggestions: {res['suggestions']}")


if __name__ == "__main__":
    main()
