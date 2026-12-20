"""
Word Analogy Calculator module for WordLab (Feature 3).

Demonstrates how pretrained word embeddings can capture relationships through
vector arithmetic:

    A - B + C ≈ D
    Example: king - man + woman ≈ queen

Design note:
- Explicitly computes the resulting vector with NumPy for educational display.
- Uses Gensim's `most_similar(positive=[A, C], negative=[B])` to search for
  the nearest vocabulary words (standard approach that unit-normalizes the
  input vectors so one vector's magnitude does not dominate the arithmetic).
- Separates core logic from the Streamlit UI for easy terminal testing.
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
TOP_CANDIDATE_COLOR = "#0F2942"  # Dark navy for the #1 predicted answer
OTHER_CANDIDATE_COLOR = "#3B82F6"  # Blue accent for remaining candidates


def calculate_analogy(
    model,
    raw_word_a: str,
    raw_word_b: str,
    raw_word_c: str,
    top_n: int = 5,
) -> dict:
    """
    Solve a word analogy of the form: A - B + C ≈ ?

    Inputs:
        model (gensim.models.KeyedVectors): Loaded pretrained GloVe model.
        raw_word_a (str): First positive word (A).
        raw_word_b (str): Negative word to subtract (B).
        raw_word_c (str): Second positive word to add (C).
        top_n (int): Number of top candidate words to return.

    Returns:
        dict: Structured result containing:
            - status (str): "ok", "empty", "not_found", or "error"
            - word_a, word_b, word_c (str): Cleaned lowercase input words
            - expression (str): Readable formula string
            - result_vector (np.ndarray): Computed vector (A - B + C)
            - result_preview (list[float]): First 10 values of result_vector
            - best_word (str): Top predicted word
            - best_score (float): Cosine similarity score for best_word
            - candidates (list[tuple[str, float]]): Top N candidates excluding inputs
            - message (str): Friendly status/error message when not "ok"

    Why it is needed:
        Combines validation, vector arithmetic, and nearest-word search in a
        single function that can be tested independently from Streamlit.
    """
    word_a = clean_word(raw_word_a)
    word_b = clean_word(raw_word_b)
    word_c = clean_word(raw_word_c)

    if not word_a or not word_b or not word_c:
        return {
            "status": "empty",
            "message": "Please enter all three words (A, B, and C) before calculating.",
        }

    # Validate vocabulary membership for all three inputs
    missing = []
    suggestions = {}
    for label, word in [
        ("Word A (positive)", word_a),
        ("Word B (negative)", word_b),
        ("Word C (positive)", word_c),
    ]:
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

    try:
        # Retrieve the actual 100-dimensional vectors
        vec_a = np.asarray(model[word_a], dtype=float)
        vec_b = np.asarray(model[word_b], dtype=float)
        vec_c = np.asarray(model[word_c], dtype=float)

        # Educational arithmetic step: result_vector = A - B + C
        result_vector = vec_a - vec_b + vec_c

        # Find nearest candidate words using Gensim's standard analogy search.
        # Request a few extra results so we still have `top_n` after ensuring
        # none of the three input words appear in the final list.
        excluded_words = {word_a, word_b, word_c}
        raw_candidates = model.most_similar(
            positive=[word_a, word_c],
            negative=[word_b],
            topn=top_n + len(excluded_words),
        )
        candidates = [
            (candidate, float(score))
            for candidate, score in raw_candidates
            if candidate not in excluded_words
        ][:top_n]
    except Exception as error:
        return {
            "status": "error",
            "message": f"Could not calculate analogy due to an unexpected error: {error}",
        }

    if not candidates:
        return {
            "status": "error",
            "message": "No candidate words were found for this analogy.",
        }

    best_word, best_score = candidates[0]

    return {
        "status": "ok",
        "word_a": word_a,
        "word_b": word_b,
        "word_c": word_c,
        "expression": f"{word_a} - {word_b} + {word_c}",
        "result_vector": result_vector,
        "result_preview": format_vector_values(result_vector, count=10, decimals=4),
        "best_word": best_word,
        "best_score": best_score,
        "candidates": candidates,
    }


def create_analogy_bar_chart(
    expression: str,
    candidates: list[tuple[str, float]],
) -> go.Figure:
    """
    Create a horizontal Plotly bar chart of the top analogy candidate words.

    Inputs:
        expression (str): Readable analogy expression (e.g., "king - man + woman").
        candidates (list[tuple[str, float]]): Ordered (word, similarity) pairs.

    Returns:
        plotly.graph_objects.Figure: Horizontal bar chart with #1 highlighted.
    """
    # Reverse order so the highest-scoring candidate appears at the top
    words = [word for word, _ in reversed(candidates)]
    scores = [score for _, score in reversed(candidates)]
    colors = [
        TOP_CANDIDATE_COLOR if i == len(words) - 1 else OTHER_CANDIDATE_COLOR
        for i in range(len(words))
    ]

    fig = go.Figure(
        data=[
            go.Bar(
                x=scores,
                y=words,
                orientation="h",
                marker_color=colors,
                text=[f"{s:.4f}" for s in scores],
                textposition="outside",
                hovertemplate="<b>%{y}</b><br>Similarity: %{x:.4f}<extra></extra>",
            )
        ]
    )

    max_score = max(scores) if scores else 1.0
    fig.update_layout(
        title=f"Top Candidate Words for: {expression} ≈ ?",
        xaxis_title="Cosine Similarity to Analogy Vector",
        yaxis_title="Candidate Word",
        xaxis_range=[0, min(1.12, max(1.0, max_score + 0.12))],
        template="plotly_white",
        height=340,
        margin=dict(l=40, r=40, t=60, b=45),
        showlegend=False,
    )

    return fig


def render_analogy_calculator(model) -> None:
    """
    Render the Word Analogy Calculator experiment inside Streamlit.

    Inputs:
        model (gensim.models.KeyedVectors): Loaded pretrained GloVe model.
    """
    st.header("3. Word Analogy Calculator")
    st.write(
        "Word embeddings often capture regular relationships as directions in "
        "vector space. By adding and subtracting word vectors, we can ask the "
        "model to complete analogies:"
    )
    st.latex(r"\text{vector}(A) - \text{vector}(B) + \text{vector}(C) \approx \text{vector}(D)")

    # Input form for A - B + C
    with st.form("analogy_form"):
        col_a, col_op1, col_b, col_op2, col_c = st.columns([2, 0.4, 2, 0.4, 2])
        with col_a:
            raw_a = st.text_input(
                "Positive word A",
                value="king",
                placeholder="e.g., king, Paris, bigger",
            )
        with col_op1:
            st.markdown(
                "<div style='text-align:center; font-size:24px; padding-top:28px; "
                "font-weight:bold; color:#0F2942;'>−</div>",
                unsafe_allow_html=True,
            )
        with col_b:
            raw_b = st.text_input(
                "Negative word B",
                value="man",
                placeholder="e.g., man, France, big",
            )
        with col_op2:
            st.markdown(
                "<div style='text-align:center; font-size:24px; padding-top:28px; "
                "font-weight:bold; color:#0F2942;'>+</div>",
                unsafe_allow_html=True,
            )
        with col_c:
            raw_c = st.text_input(
                "Positive word C",
                value="woman",
                placeholder="e.g., woman, Italy, small",
            )

        submitted = st.form_submit_button("Calculate Analogy", type="primary")

    st.caption(
        "Try classroom examples: `king - man + woman`, "
        "`Paris - France + Italy`, or `bigger - big + small`."
    )

    if submitted:
        st.session_state["analogy_result"] = calculate_analogy(
            model, raw_a, raw_b, raw_c, top_n=5
        )

    result = st.session_state.get("analogy_result")
    if result is None:
        st.info(
            "Enter three words (for example, `king`, `man`, `woman`) and click "
            "**Calculate Analogy**."
        )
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

    # Highlight the analogy expression and top predicted answer
    m1, m2, m3 = st.columns([2, 1.2, 1])
    m1.metric("Analogy Expression", f"{result['expression']} ≈ ?")
    m2.metric("Predicted Answer (#1)", result["best_word"])
    m3.metric("Top Similarity Score", f"{result['best_score']:.4f}")

    # Top 5 candidate chart + table
    st.markdown("#### Top 5 Candidate Words (Input Words Excluded)")
    chart_col, table_col = st.columns([1.4, 1])

    with chart_col:
        fig = create_analogy_bar_chart(result["expression"], result["candidates"])
        st.plotly_chart(fig, width="stretch")

    with table_col:
        candidates_df = pd.DataFrame(
            [
                {
                    "Rank": idx + 1,
                    "Candidate Word": word,
                    "Similarity Score": round(score, 4),
                }
                for idx, (word, score) in enumerate(result["candidates"])
            ]
        )
        st.dataframe(candidates_df, width="stretch", hide_index=True)

    # Expandable step-by-step vector preview
    with st.expander("How the vector arithmetic worked"):
        st.write(
            f"1. Retrieved the 100-dimensional vectors for `{result['word_a']}`, "
            f"`{result['word_b']}`, and `{result['word_c']}`.\n"
            f"2. Computed `result_vector = vector({result['word_a']}) - "
            f"vector({result['word_b']}) + vector({result['word_c']})`.\n"
            f"3. Searched the pretrained vocabulary with Gensim's `most_similar()` "
            f"(which normalizes input vectors to unit length and excludes the "
            f"three input words).\n"
            f"4. Returned the 5 closest words by cosine similarity."
        )
        st.write("**First 10 values of `vector(A) - vector(B) + vector(C)`:**")
        st.code(str(result["result_preview"]))

    # Educational caution
    st.info(
        "**Important NLP insight:** Word analogies are **approximate geometric "
        "patterns** learned from co-occurrence statistics in Wikipedia 2014 + "
        "Gigaword 5. They are **not guaranteed facts** and do **not** represent "
        "human reasoning. Unusual word pairs, biases in the training text, or "
        "words with multiple meanings can produce surprising answers."
    )


def main() -> None:
    """
    Quick standalone test for Phase 5.

    Run from the WordLab folder with:
        python -m modules.analogy
    """
    from modules.model_loader import load_glove_model

    print("Loading pretrained GloVe model for Word Analogy test...")
    model = load_glove_model()

    test_cases = [
        ("king", "man", "woman"),
        ("Paris", "France", "Italy"),
        ("bigger", "big", "small"),
        ("king", "unknownwordxyz", "woman"),
        ("king", "", "woman"),
    ]

    for a, b, c in test_cases:
        res = calculate_analogy(model, a, b, c, top_n=5)
        print(f"\nAnalogy: {a!r} - {b!r} + {c!r} -> status: {res['status']}")
        if res["status"] == "ok":
            excluded = {res["word_a"], res["word_b"], res["word_c"]}
            candidate_words = [w for w, _ in res["candidates"]]
            inputs_excluded = excluded.isdisjoint(candidate_words)
            print(f"  Expression      : {res['expression']}")
            print(f"  Predicted (#1)  : {res['best_word']} ({res['best_score']:.4f})")
            print(
                "  Top 5 candidates: "
                + ", ".join(f"{w} ({s:.4f})" for w, s in res["candidates"])
            )
            print(f"  Inputs excluded : {inputs_excluded}")
            fig = create_analogy_bar_chart(res["expression"], res["candidates"])
            print(f"  Chart OK        : {len(fig.data[0].y)} bars generated")
        else:
            print(f"  Message         : {res['message']}")


if __name__ == "__main__":
    main()
