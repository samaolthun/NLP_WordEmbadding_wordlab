"""
Model loader module for WordLab.

This module handles downloading, loading, and caching the pretrained GloVe
word embedding model (`glove-wiki-gigaword-100`) using Gensim's downloader.

Why this module is separate:
- Keeps model management in one place instead of duplicating it across pages.
- Uses Streamlit's `@st.cache_resource` so the large embedding matrix is
  loaded into memory only once and reused on every user interaction.
- Provides clear, beginner-friendly error messages if downloading fails.
"""

import streamlit as st

# Pretrained Gensim model configuration
MODEL_NAME = "glove-wiki-gigaword-100"

MODEL_INFO = {
    "name": "GloVe (glove-wiki-gigaword-100)",
    "gensim_id": MODEL_NAME,
    "algorithm": "GloVe (Global Vectors for Word Representation)",
    "corpus": "Wikipedia 2014 + Gigaword 5",
    "dimensions": 100,
    "notes": (
        "Pretrained, lowercase English word vectors (~400,000 words). "
        "Downloaded once by Gensim and stored locally in ~/gensim-data."
    ),
}


def load_glove_model(model_name: str = MODEL_NAME):
    """
    Download (if needed) and load a pretrained Gensim word embedding model.

    Inputs:
        model_name (str): Name of the pretrained model in Gensim's catalog.
                          Defaults to "glove-wiki-gigaword-100".

    Returns:
        gensim.models.KeyedVectors: The loaded pretrained word vectors.

    Raises:
        RuntimeError: With a friendly message if gensim is missing or if the
                      model cannot be downloaded or loaded.

    Why it is needed:
        Separates the actual loading logic from Streamlit caching so we can
        test the model directly from the terminal without running the web UI.
    """
    # Import gensim inside the function so missing-dependency errors are caught
    # and reported cleanly instead of crashing on app startup.
    try:
        import gensim.downloader as api
    except ImportError as error:
        raise RuntimeError(
            "The 'gensim' library is not installed. Please run "
            "'pip install -r requirements.txt' and restart WordLab."
        ) from error

    try:
        # First call downloads (~128 MB) to ~/gensim-data; later calls load locally.
        model = api.load(model_name)
    except Exception as error:
        raise RuntimeError(
            f"Could not download or load the pretrained model '{model_name}'. "
            "Please check your internet connection (required for the first download), "
            "available disk space, and try again."
        ) from error

    return model


@st.cache_resource(
    show_spinner="Loading pretrained GloVe model (glove-wiki-gigaword-100)... "
    "The first download (~128 MB) may take a minute."
)
def get_cached_model(model_name: str = MODEL_NAME):
    """
    Load the pretrained GloVe model once and cache it across Streamlit reruns.

    Inputs:
        model_name (str): Name of the pretrained model in Gensim's catalog.

    Returns:
        gensim.models.KeyedVectors: Cached pretrained word vectors.

    Why it is needed:
        Streamlit reruns the Python script every time a user clicks a button or
        types input. Caching prevents reloading ~400,000 word vectors every time.
        Note: If loading raises an error, Streamlit does not cache the failure,
        so users can retry after fixing the issue (e.g., reconnecting to Wi-Fi).
    """
    return load_glove_model(model_name)


def get_model_summary(model) -> dict:
    """
    Build a simple dictionary of facts about the loaded embedding model.

    Inputs:
        model (gensim.models.KeyedVectors): Loaded pretrained embedding model.

    Returns:
        dict: Model metadata including name, corpus, vector size, and vocab size.

    Why it is needed:
        Allows the Home page, About page, and test scripts to display accurate
        numbers directly from the loaded model instead of hardcoding them.
    """
    return {
        "model_name": MODEL_NAME,
        "algorithm": MODEL_INFO["algorithm"],
        "corpus": MODEL_INFO["corpus"],
        "vector_size": int(model.vector_size),
        "vocab_size": int(len(model.key_to_index)),
    }


def main() -> None:
    """
    Quick standalone test for Phase 2.

    Run from the WordLab folder with:
        python -m modules.model_loader
    """
    test_word = "computer"

    print(f"Loading model: {MODEL_NAME}")
    print("(The first run downloads ~128 MB into your user gensim-data folder.)")

    try:
        model = load_glove_model(MODEL_NAME)
        summary = get_model_summary(model)

        print("\nModel loaded successfully!")
        print(f"- Algorithm      : {summary['algorithm']}")
        print(f"- Training corpus: {summary['corpus']}")
        print(f"- Vocabulary size: {summary['vocab_size']:,} words")
        print(f"- Dimensions     : {summary['vector_size']}")

        if test_word in model:
            vector = model[test_word]
            first_10 = [round(float(val), 4) for val in vector[:10]]
            print(f"\nVector retrieval test for '{test_word}':")
            print(f"- Found in vocabulary: Yes")
            print(f"- Vector shape       : {vector.shape}")
            print(f"- First 10 values    : {first_10}")
        else:
            print(f"\nTest word '{test_word}' was not found in the vocabulary.")
    except RuntimeError as error:
        print(f"\nERROR: {error}")


if __name__ == "__main__":
    main()
