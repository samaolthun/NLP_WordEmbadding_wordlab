"""
Shared utility and input validation helpers for WordLab.

Why this module is separate:
- Avoids duplicating word-cleaning, vocabulary-checking, and suggestion logic
  across all four experiment modules.
- Keeps input validation consistent throughout the application.
"""

import difflib


def clean_word(raw_text: str) -> str:
    """
    Normalize a user-entered word for lookup in the GloVe vocabulary.

    Inputs:
        raw_text (str): Raw text entered by the user.

    Returns:
        str: Lowercased word with leading/trailing whitespace removed.

    Why it is needed:
        The `glove-wiki-gigaword-100` model stores words in lowercase only.
        For example, "Computer " becomes "computer" so lookup succeeds.
    """
    if raw_text is None:
        return ""
    return raw_text.strip().lower()


def is_word_in_vocab(model, word: str) -> bool:
    """
    Check whether a cleaned word exists in the pretrained model vocabulary.

    Inputs:
        model (gensim.models.KeyedVectors): Loaded pretrained embedding model.
        word (str): Cleaned word string.

    Returns:
        bool: True if the word exists in the model, otherwise False.
    """
    return bool(word) and (word in model)


def suggest_similar_words(
    word: str,
    model,
    max_suggestions: int = 5,
    search_limit: int = 50000,
    cutoff: float = 0.6,
) -> list[str]:
    """
    Suggest close vocabulary words when an entered word is not found.

    Inputs:
        word (str): The out-of-vocabulary word entered by the user.
        model (gensim.models.KeyedVectors): Loaded pretrained embedding model.
        max_suggestions (int): Maximum number of suggestions to return.
        search_limit (int): Number of most frequent words to search for speed.
        cutoff (float): Minimum similarity ratio (0 to 1) for fuzzy matching.

    Returns:
        list[str]: Suggested words that actually exist in the vocabulary.

    Why it is needed:
        Helps students recover quickly from typos (e.g., "computr" -> "computer")
        or multi-word phrases (e.g., "phnom penh" -> "phnom_penh").
    """
    cleaned = clean_word(word)
    if not cleaned:
        return []

    suggestions = []

    # Check underscore form first (useful for names like "phnom penh")
    if " " in cleaned:
        underscore_form = cleaned.replace(" ", "_")
        if underscore_form in model:
            suggestions.append(underscore_form)

    # Search the most frequent vocabulary words so matching stays fast
    # and suggestions are common, recognizable English words.
    candidate_vocab = model.index_to_key[:search_limit]
    close_matches = difflib.get_close_matches(
        cleaned,
        candidate_vocab,
        n=max_suggestions,
        cutoff=cutoff,
    )

    for match in close_matches:
        if match not in suggestions:
            suggestions.append(match)

    return suggestions[:max_suggestions]


def format_vector_values(vector, count: int | None = None, decimals: int = 4) -> list[float]:
    """
    Convert a NumPy vector (or its first `count` values) to rounded Python floats.

    Inputs:
        vector (np.ndarray): Numeric embedding vector.
        count (int | None): Number of leading values to return, or None for all.
        decimals (int): Decimal places for rounding.

    Returns:
        list[float]: Rounded floating-point values ready for clean display.
    """
    values = vector if count is None else vector[:count]
    return [round(float(value), decimals) for value in values]


def parse_word_list(raw_text: str) -> tuple[list[str], list[str]]:
    """
    Parse a comma-separated string of words into unique cleaned words.

    Inputs:
        raw_text (str): Comma-separated text (e.g., "cat, dog, Cat, lion").

    Returns:
        tuple[list[str], list[str]]:
            - unique_words: Cleaned lowercase words in original order, no duplicates.
            - duplicates: Words that appeared more than once (in order detected).

    Why it is needed:
        Used by the PCA / t-SNE visualization page so duplicate entries do not
        stack on top of each other or distort dimensionality reduction.
    """
    if not raw_text:
        return [], []

    unique_words = []
    duplicates = []
    seen = set()

    for item in raw_text.split(","):
        word = clean_word(item)
        if not word:
            continue
        if word in seen:
            if word not in duplicates:
                duplicates.append(word)
        else:
            seen.add(word)
            unique_words.append(word)

    return unique_words, duplicates
