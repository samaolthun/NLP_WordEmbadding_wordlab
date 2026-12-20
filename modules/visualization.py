"""
Word Embedding Visualization module for WordLab (Feature 4).

Demonstrates how 100-dimensional pretrained GloVe vectors can be projected down
to 2D coordinates for visual exploration using:
- PCA (Principal Component Analysis): Linear, fast, deterministic.
- t-SNE (t-Distributed Stochastic Neighbor Embedding): Non-linear, focuses on
  preserving local neighborhoods.

Design note:
- Runs dimensionality reduction ONLY on the user's selected words (never on all
  400,000 words in the GloVe model).
- Uses a fixed `random_state` for reproducible classroom demonstrations.
- Separates logic and plotting functions from the Streamlit UI for independent testing.
"""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

from utils.helpers import is_word_in_vocab, parse_word_list

# Fixed seed for reproducible layouts during live classroom demos
RANDOM_STATE = 42

# Minimum valid words required per method
MIN_WORDS_PCA = 2
MIN_WORDS_TSNE = 3

# Consistent navy / blue visual palette matching WordLab's design direction
MARKER_COLOR = "#1D4ED8"
MARKER_BORDER_COLOR = "#0F2942"
TEXT_COLOR = "#0F2942"

# Predefined classroom word groups
PREDEFINED_GROUPS = {
    "Animals": [
        "cat", "dog", "horse", "cow",
        "lion", "tiger", "elephant", "monkey",
    ],
    "Technology": [
        "computer", "laptop", "keyboard", "software",
        "internet", "smartphone", "database", "programming",
    ],
    "Countries and capitals": [
        "france", "paris", "italy", "rome",
        "japan", "tokyo", "cambodia", "phnom_penh",
    ],
    "Feelings": [
        "happy", "sad", "angry", "calm",
        "excited", "nervous", "joyful", "afraid",
    ],
}


def prepare_embedding_matrix(model, raw_words: list[str]) -> dict:
    """
    Validate a list of words and build the matrix of actual GloVe vectors.

    Inputs:
        model (gensim.models.KeyedVectors): Loaded pretrained GloVe model.
        raw_words (list[str]): List of word strings to inspect.

    Returns:
        dict: Contains:
            - valid_words (list[str]): Unique words found in the vocabulary.
            - missing_words (list[str]): Unique words not in the vocabulary.
            - duplicate_words (list[str]): Duplicate words removed from input.
            - vectors (np.ndarray): Shape (n_valid, 100) matrix of actual vectors.

    Why it is needed:
        Ensures missing or duplicate words are reported honestly to the user
        and never silently included in PCA or t-SNE.
    """
    unique_words, duplicate_words = parse_word_list(",".join(raw_words))

    valid_words = []
    missing_words = []
    vectors = []

    for word in unique_words:
        if is_word_in_vocab(model, word):
            valid_words.append(word)
            vectors.append(np.asarray(model[word], dtype=float))
        else:
            missing_words.append(word)

    vector_matrix = np.vstack(vectors) if vectors else np.empty((0, 0), dtype=float)

    return {
        "valid_words": valid_words,
        "missing_words": missing_words,
        "duplicate_words": duplicate_words,
        "vectors": vector_matrix,
    }


def compute_default_perplexity(num_samples: int) -> int:
    """
    Choose a safe default t-SNE perplexity strictly smaller than `num_samples`.

    Inputs:
        num_samples (int): Number of valid word vectors.

    Returns:
        int: Recommended perplexity value in [1, num_samples - 1].
    """
    if num_samples <= 2:
        return 1
    return min(5, num_samples - 1)


def reduce_embeddings(
    model,
    raw_words: list[str],
    method: str = "PCA",
    perplexity: int | None = None,
    random_state: int = RANDOM_STATE,
) -> dict:
    """
    Project selected word vectors down to 2D coordinates using PCA or t-SNE.

    Inputs:
        model (gensim.models.KeyedVectors): Loaded pretrained GloVe model.
        raw_words (list[str]): Selected words to visualize.
        method (str): Either "PCA" or "t-SNE".
        perplexity (int | None): Perplexity for t-SNE (must be < number of words).
        random_state (int): Seed for reproducibility.

    Returns:
        dict: Result dictionary with status ("ok", "empty", "too_few_words",
              "invalid_perplexity", or "error"), coordinates DataFrame metadata,
              explained variance (for PCA), and duplicate/missing word reports.
    """
    prepared = prepare_embedding_matrix(model, raw_words)
    valid_words = prepared["valid_words"]
    missing_words = prepared["missing_words"]
    duplicate_words = prepared["duplicate_words"]
    vectors = prepared["vectors"]

    if not valid_words and not missing_words:
        return {
            "status": "empty",
            "message": "Please select a word group or enter at least a few comma-separated words.",
            "valid_words": valid_words,
            "missing_words": missing_words,
            "duplicate_words": duplicate_words,
        }

    num_words = len(valid_words)
    min_required = MIN_WORDS_PCA if method == "PCA" else MIN_WORDS_TSNE

    if num_words < min_required:
        return {
            "status": "too_few_words",
            "message": (
                f"{method} requires at least {min_required} valid vocabulary words, "
                f"but only {num_words} valid word(s) were available."
            ),
            "valid_words": valid_words,
            "missing_words": missing_words,
            "duplicate_words": duplicate_words,
        }

    try:
        if method == "PCA":
            reducer = PCA(n_components=2, random_state=random_state)
            coords = reducer.fit_transform(vectors)
            variance_ratio = [float(v) for v in reducer.explained_variance_ratio_]
            used_perplexity = None
        elif method == "t-SNE":
            if perplexity is None:
                used_perplexity = compute_default_perplexity(num_words)
            else:
                used_perplexity = int(perplexity)

            # scikit-learn requires perplexity strictly less than n_samples
            if used_perplexity < 1 or used_perplexity >= num_words:
                return {
                    "status": "invalid_perplexity",
                    "message": (
                        f"t-SNE perplexity ({used_perplexity}) must be at least 1 "
                        f"and strictly less than the number of valid words ({num_words})."
                    ),
                    "valid_words": valid_words,
                    "missing_words": missing_words,
                    "duplicate_words": duplicate_words,
                }

            reducer = TSNE(
                n_components=2,
                perplexity=used_perplexity,
                random_state=random_state,
                init="pca",
                learning_rate="auto",
            )
            coords = reducer.fit_transform(vectors)
            variance_ratio = None
        else:
            return {
                "status": "error",
                "message": f"Unsupported dimensionality reduction method: '{method}'.",
                "valid_words": valid_words,
                "missing_words": missing_words,
                "duplicate_words": duplicate_words,
            }
    except Exception as error:
        return {
            "status": "error",
            "message": f"Could not compute {method} projection: {error}",
            "valid_words": valid_words,
            "missing_words": missing_words,
            "duplicate_words": duplicate_words,
        }

    coords_df = pd.DataFrame(
        {
            "word": valid_words,
            "x": coords[:, 0],
            "y": coords[:, 1],
        }
    )

    return {
        "status": "ok",
        "method": method,
        "coords_df": coords_df,
        "valid_words": valid_words,
        "missing_words": missing_words,
        "duplicate_words": duplicate_words,
        "explained_variance": variance_ratio,
        "perplexity": used_perplexity,
        "original_dimensions": int(vectors.shape[1]),
    }


def create_embedding_scatter_plot(result: dict, title_suffix: str = "") -> go.Figure:
    """
    Create an interactive 2D Plotly scatter plot for projected word vectors.

    Inputs:
        result (dict): Output dictionary returned by `reduce_embeddings()`.
        title_suffix (str): Optional label (e.g., selected word group name).

    Returns:
        plotly.graph_objects.Figure: Interactive scatter plot with labels and hover.
    """
    method = result["method"]
    coords_df = result["coords_df"]

    if method == "PCA" and result["explained_variance"] is not None:
        var_x = result["explained_variance"][0] * 100
        var_y = result["explained_variance"][1] * 100
        x_label = f"Principal Component 1 ({var_x:.1f}% variance)"
        y_label = f"Principal Component 2 ({var_y:.1f}% variance)"
    else:
        x_label = "t-SNE Dimension 1"
        y_label = "t-SNE Dimension 2"

    title = f"2D Word Embedding Projection using {method}"
    if title_suffix:
        title += f" — {title_suffix}"

    fig = go.Figure(
        data=[
            go.Scatter(
                x=coords_df["x"],
                y=coords_df["y"],
                mode="markers+text",
                text=coords_df["word"],
                textposition="top center",
                textfont=dict(color=TEXT_COLOR, size=13),
                marker=dict(
                    size=12,
                    color=MARKER_COLOR,
                    line=dict(color=MARKER_BORDER_COLOR, width=1.5),
                ),
                hovertemplate=(
                    "<b>Word: %{text}</b><br>"
                    "X: %{x:.3f}<br>"
                    "Y: %{y:.3f}<extra></extra>"
                ),
            )
        ]
    )

    # Add generous axis padding so text labels near edges do not get clipped
    x_values = coords_df["x"].to_numpy()
    y_values = coords_df["y"].to_numpy()
    x_pad = max((x_values.max() - x_values.min()) * 0.16, 0.2)
    y_pad = max((y_values.max() - y_values.min()) * 0.18, 0.2)

    fig.update_layout(
        title=title,
        xaxis_title=x_label,
        yaxis_title=y_label,
        xaxis_range=[x_values.min() - x_pad, x_values.max() + x_pad],
        yaxis_range=[y_values.min() - y_pad, y_values.max() + y_pad],
        template="plotly_white",
        height=520,
        margin=dict(l=50, r=40, t=65, b=55),
        showlegend=False,
    )

    return fig


def render_visualization(model) -> None:
    """
    Render the PCA / t-SNE Word Embedding Visualization page inside Streamlit.

    Inputs:
        model (gensim.models.KeyedVectors): Loaded pretrained GloVe model.
    """
    st.header("4. Word Embedding Visualization (PCA / t-SNE)")
    st.write(
        "Each GloVe word vector lives in **100 dimensions**, which humans cannot "
        "visualize directly. Dimensionality reduction compresses the selected word "
        "vectors into **2D coordinates** so we can plot them on a scatter chart."
    )

    col_left, col_right = st.columns([1.4, 1])
    with col_left:
        source_mode = st.radio(
            "Choose word source",
            options=["Predefined word group", "Custom word list"],
            horizontal=True,
        )

        if source_mode == "Predefined word group":
            selected_group = st.selectbox(
                "Select a word group",
                options=list(PREDEFINED_GROUPS.keys()),
            )
            raw_words = PREDEFINED_GROUPS[selected_group]
            st.caption("Words in this group: " + ", ".join(f"`{w}`" for w in raw_words))
            title_suffix = selected_group
        else:
            default_custom = "cat, dog, tiger, computer, laptop, software, happy, sad"
            custom_text = st.text_area(
                "Enter comma-separated words",
                value=default_custom,
                height=90,
                help="Words are lowercased and duplicates are removed automatically.",
            )
            raw_words = [item for item in custom_text.split(",")]
            title_suffix = "Custom Words"

    with col_right:
        method = st.radio(
            "Dimensionality reduction method",
            options=["PCA", "t-SNE"],
            horizontal=True,
            help=(
                "PCA is linear and fast. t-SNE is non-linear and focuses on "
                "keeping local neighbors close together."
            ),
        )

        perplexity = None
        if method == "t-SNE":
            preview_words, _ = parse_word_list(",".join(raw_words))
            approx_count = len([w for w in preview_words if is_word_in_vocab(model, w)])
            if approx_count >= MIN_WORDS_TSNE:
                max_perp = max(1, approx_count - 1)
                default_perp = compute_default_perplexity(approx_count)
                perplexity = st.slider(
                    "t-SNE perplexity",
                    min_value=1,
                    max_value=max_perp,
                    value=default_perp,
                    help=(
                        "Must be strictly smaller than the number of valid words. "
                        "Controls how t-SNE balances local vs. global neighborhoods."
                    ),
                )
            else:
                st.caption(
                    f"Add at least {MIN_WORDS_TSNE} valid words to adjust perplexity."
                )

    generate_clicked = st.button("Generate Visualization", type="primary")

    if generate_clicked:
        st.session_state["viz_result"] = reduce_embeddings(
            model=model,
            raw_words=raw_words,
            method=method,
            perplexity=perplexity,
            random_state=RANDOM_STATE,
        )
        st.session_state["viz_title_suffix"] = title_suffix

    result = st.session_state.get("viz_result")
    saved_suffix = st.session_state.get("viz_title_suffix", "")

    if result is None:
        st.info("Choose a word group (or enter custom words) and click **Generate Visualization**.")
        return

    st.divider()

    # Always report duplicates or missing words transparently
    if result.get("duplicate_words"):
        st.info(
            "Duplicate words removed before plotting: "
            + ", ".join(f"`{w}`" for w in result["duplicate_words"])
        )

    if result.get("missing_words"):
        st.warning(
            "Excluded because they were not found in the GloVe vocabulary: "
            + ", ".join(f"`{w}`" for w in result["missing_words"])
        )

    if result["status"] != "ok":
        st.error(result["message"])
        return

    # Summary metrics
    m1, m2, m3 = st.columns(3)
    m1.metric("Method", result["method"])
    m2.metric("Words Plotted", len(result["valid_words"]))
    if result["method"] == "PCA" and result["explained_variance"] is not None:
        total_var = sum(result["explained_variance"]) * 100
        m3.metric("2D Variance Retained", f"{total_var:.1f}%")
    else:
        m3.metric("Perplexity (seed=42)", str(result["perplexity"]))

    # Interactive scatter plot
    fig = create_embedding_scatter_plot(result, title_suffix=saved_suffix)
    st.plotly_chart(fig, width="stretch")

    # Expandable 2D coordinate table
    with st.expander("View projected 2D coordinates"):
        display_df = result["coords_df"].copy()
        display_df["x"] = display_df["x"].round(4)
        display_df["y"] = display_df["y"].round(4)
        display_df.columns = ["Word", "X Coordinate", "Y Coordinate"]
        st.dataframe(display_df, width="stretch", hide_index=True)

    # Educational explanation below the chart
    if result["method"] == "PCA":
        total_var = sum(result["explained_variance"]) * 100
        st.info(
            f"**How to read this PCA plot:** PCA is a **linear** projection that "
            f"finds the two perpendicular directions capturing the largest variance "
            f"among the selected words (here **{total_var:.1f}%** of the original "
            f"100-dimensional variance). It is fast and deterministic, though some "
            f"relationships are inevitably lost when compressing 100 dimensions to 2."
        )
    else:
        st.info(
            "**How to read this t-SNE plot:** t-SNE is a **non-linear** projection "
            "focused on keeping close local neighbors near each other. However, "
            "**2D projections are approximations** of the original 100-D space — "
            "do **not** interpret cluster sizes or distances between separate "
            "clusters as exact semantic distances. Results can also change with "
            "different perplexity or random seed values."
        )


def main() -> None:
    """
    Quick standalone test for Phase 6.

    Run from the WordLab folder with:
        python -m modules.visualization
    """
    from modules.model_loader import load_glove_model

    print("Loading pretrained GloVe model for PCA / t-SNE test...")
    model = load_glove_model()

    print("\n=== Testing predefined groups (PCA & t-SNE) ===")
    for group_name, words in PREDEFINED_GROUPS.items():
        for method in ("PCA", "t-SNE"):
            res = reduce_embeddings(model, words, method=method)
            print(f"\nGroup: {group_name} | Method: {method} -> status: {res['status']}")
            print(f"  Valid words   ({len(res['valid_words'])}): {res['valid_words']}")
            if res["missing_words"]:
                print(f"  Missing words ({len(res['missing_words'])}): {res['missing_words']}")
            if res["status"] == "ok":
                if method == "PCA":
                    pct = sum(res["explained_variance"]) * 100
                    print(f"  Variance kept : {pct:.1f}%")
                else:
                    print(f"  Perplexity    : {res['perplexity']}")
                fig = create_embedding_scatter_plot(res, title_suffix=group_name)
                print(f"  Plot OK       : {len(fig.data[0].x)} labeled points")

    print("\n=== Testing edge cases ===")
    edge_cases = [
        ("Custom with duplicates & unknown", ["cat", "Cat", "dog", "tiger", "xyzunknown"], "PCA", None),
        ("Too few words for PCA", ["cat"], "PCA", None),
        ("Too few words for t-SNE", ["cat", "dog"], "t-SNE", None),
        ("Invalid t-SNE perplexity", ["cat", "dog", "horse", "cow"], "t-SNE", 10),
        ("Empty word list", ["", "   "], "PCA", None),
    ]
    for label, words, method, perp in edge_cases:
        res = reduce_embeddings(model, words, method=method, perplexity=perp)
        print(f"\nEdge case: {label} -> status: {res['status']}")
        if res.get("duplicate_words"):
            print(f"  Duplicates: {res['duplicate_words']}")
        if res.get("missing_words"):
            print(f"  Missing   : {res['missing_words']}")
        if res["status"] != "ok":
            print(f"  Message   : {res['message']}")


if __name__ == "__main__":
    main()
