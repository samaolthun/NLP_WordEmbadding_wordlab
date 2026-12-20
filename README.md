# WordLab – Interactive Word Embedding Explorer

**WordLab** is an interactive, beginner-friendly Streamlit web application built for university Natural Language Processing (NLP) classes and live classroom demonstrations.

Instead of reading formulas alone, students can explore real pretrained word vectors, measure semantic similarity, solve word analogies using vector arithmetic, and visualize high-dimensional embeddings in 2D using PCA and t-SNE.

> **Important Scope Note:** WordLab uses **pretrained GloVe word embeddings** (`glove-wiki-gigaword-100`) loaded via Gensim. It does **not** train a new Word2Vec or GloVe model from scratch, and it does **not** use an LLM or external API to compute results.

---

## 1. Project Objectives

- Show how computers represent words as dense numerical vectors.
- Demonstrate cosine similarity mathematically and visually.
- Illustrate how vector arithmetic (`A - B + C ≈ D`) captures approximate linguistic relationships.
- Visualize how dimensionality reduction (PCA and t-SNE) projects 100-dimensional vectors into 2D space.
- Provide clean, modular, readable Python code that students can explain step by step during a live demo.

---

## 2. Main Features

1. **Home / Introduction** — Welcoming overview, live GloVe model metadata, and quick-launch cards for all four experiments.
2. **Word Vector Explorer** — Look up any word's 100-D vector, inspect its first 10 values, L2 norm, and value range, plot selected leading dimensions (`10`, `20`, `50`, or `100`), expand all 100 values, and get close vocabulary suggestions for typos.
3. **Semantic Similarity Explorer** — Compare two words with NumPy-computed cosine similarity `(A · B) / (||A|| × ||B||)`, inspect the dot product and vector norms, view a Plotly gauge from `-1` to `+1`, and explore the top 5 nearest neighbors for both words.
4. **Word Analogy Calculator** — Perform `A - B + C ≈ D` arithmetic using real pretrained vectors and Gensim's `most_similar()`, display the #1 predicted word and top 5 candidates (with the three input words excluded), and inspect the first 10 values of the resulting vector.
5. **PCA / t-SNE Visualization** — Choose a predefined word group (`Animals`, `Technology`, `Countries and capitals`, `Feelings`) or enter a custom comma-separated word list, pick **PCA** or **t-SNE** (with safe perplexity control and fixed `random_state=42`), and explore an interactive Plotly scatter plot.
6. **About / References** — Project scope, tech stack, model specifications, known limitations, and academic references.

---

## 3. Technologies Used

| Technology | Purpose |
|---|---|
| **Python 3.12** | Main programming language |
| **Streamlit** | Interactive web interface and resource caching (`@st.cache_resource`) |
| **Gensim (`4.3.3`)** | Download, load, and query pretrained GloVe vectors |
| **NumPy (`<2.0`)** | Vector retrieval, cosine similarity formula, and analogy arithmetic |
| **SciPy (`<1.14.0`)** | Scientific backend compatible with Gensim 4.3.3 |
| **Pandas (`<2.3`) & PyArrow (`<19.0`)** | Table display backend compatible with NumPy 1.x |
| **Scikit-learn (`<1.6`)** | PCA and t-SNE dimensionality reduction |
| **Plotly (`<6.0`)** | Interactive bar charts, similarity gauge, and 2D scatter plots |

---

## 4. Pretrained GloVe Model Information

- **Gensim Model ID:** `glove-wiki-gigaword-100`
- **Algorithm:** GloVe (Global Vectors for Word Representation)
- **Training Corpus:** Wikipedia 2014 + Gigaword 5
- **Dimensions:** `100` numerical values per word
- **Vocabulary Size:** `400,000` lowercase tokens
- **Storage:** Downloaded once (~128 MB) to `%USERPROFILE%\gensim-data` and reused on future runs via Streamlit's `@st.cache_resource`.

---

## 5. Project Folder Structure

```text
WordLab/
├── app.py                  # Main Streamlit app, theme, sidebar, homepage, routing
├── requirements.txt        # Compatible Python dependencies (Python 3.12)
├── README.md               # Project documentation
├── modules/
│   ├── __init__.py
│   ├── model_loader.py     # Loads & caches glove-wiki-gigaword-100
│   ├── vector_explorer.py  # Feature 1: 100-D vector inspection & bar chart
│   ├── similarity.py       # Feature 2: Cosine similarity & nearest neighbors
│   ├── analogy.py          # Feature 3: Vector arithmetic (A - B + C ≈ D)
│   └── visualization.py    # Feature 4: PCA & t-SNE interactive scatter plots
├── utils/
│   ├── __init__.py
│   └── helpers.py          # Word cleaning, vocab checks, suggestions, parsing
└── assets/                 # Optional local images or icons
```

---

## 6. Installation Instructions (Windows PowerShell)

Open PowerShell inside the `WordLab` folder and run:

```powershell
# 1. Create a virtual environment
python -m venv .venv

# 2. Activate the virtual environment
.\.venv\Scripts\Activate.ps1

# 3. Install compatible dependencies
pip install -r requirements.txt
```

*(If PowerShell blocks script activation, run `Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned` once and retry step 2.)*

---

## 7. How to Run the Application

With the virtual environment activated, run:

```powershell
streamlit run app.py
```

The application will open automatically in your default web browser. On the **first** run only, Gensim downloads `glove-wiki-gigaword-100` (~128 MB); subsequent runs load it locally and cache it in memory across page switches.

### Running Individual Module Tests

Each experiment module includes a standalone CLI test runner:

```powershell
python -m modules.model_loader
python -m modules.vector_explorer
python -m modules.similarity
python -m modules.analogy
python -m modules.visualization
```

---

## 8. Explanation of the Four Experiments

### 1. Word Vector Explorer
Looks up a single word (normalized to lowercase) and displays its 100-dimensional vector, L2 norm, first 10 values, a bar chart of selected leading dimensions, and an expandable view of all 100 numbers.
- *Key concept:* Individual dimensions do not have directly interpretable human meanings; meaning arises from the full 100-number pattern.

### 2. Semantic Similarity Explorer
Calculates cosine similarity directly using NumPy:

$$\cos(A, B) = \frac{A \cdot B}{\|A\| \times \|B\|}$$

- Example results from `glove-wiki-gigaword-100`:
  - `cat` vs `dog` → `0.8798`
  - `computer` vs `laptop` → `0.7024`
  - `happy` vs `sad` → `0.6801`
- *Key concept:* Cosine similarity reflects directional alignment from shared **contexts**, not a literal percentage of human understanding. Antonyms like `happy` and `sad` score relatively high because they appear in similar sentence templates (e.g., *"I feel ___ today"*).

### 3. Word Analogy Calculator
Computes `result_vector = vector(A) - vector(B) + vector(C)` and uses Gensim's `most_similar(positive=[A, C], negative=[B])` (excluding all three input words) to rank the top 5 candidates.
- Example results from `glove-wiki-gigaword-100`:
  - `king - man + woman` → **`queen`** (`0.7699`)
  - `paris - france + italy` → **`rome`** (`0.8190`)
  - `bigger - big + small` → **`larger`** (`0.8925`), followed by **`smaller`** (`0.8694`)
- *Key concept:* Analogies are approximate geometric patterns learned from text, not guaranteed factual reasoning.

### 4. PCA / t-SNE Visualization
Projects **only the selected words** (never the entire 400,000-word vocabulary) from 100 dimensions to 2D coordinates:
- **PCA** is linear, fast, deterministic, and displays the percentage of variance explained on each axis.
- **t-SNE** is non-linear and emphasizes local neighborhoods, with a fixed `random_state=42` and safe perplexity validation (`1 <= perplexity < number of valid words`).
- *Classroom note:* In the `Countries and capitals` group, `phnom_penh` is absent from `glove-wiki-gigaword-100` (which stores single tokens). WordLab transparently warns about missing words and excludes them rather than failing or hiding them.

---

## 9. Limitations

- **Static embeddings:** Each word has one fixed vector regardless of sentence context (no disambiguation for words with multiple meanings).
- **Out-of-vocabulary (OOV) tokens:** Misspellings, slang, newer terms, and some multi-word names (like `phnom_penh`) are not present.
- **Lowercase only:** Capitalization distinctions (e.g., *Apple* the company vs. *apple* the fruit) are merged.
- **Corpus bias:** Patterns reflect Wikipedia 2014 and Gigaword 5 news articles, including historical and social biases.
- **Projection distortion:** 2D PCA and t-SNE plots are approximations of a 100-D space. Do **not** interpret t-SNE cluster sizes or distances between separate clusters as exact semantic distances.

---

## 10. References

- Pennington, J., Socher, R., & Manning, C. D. (2014). *GloVe: Global Vectors for Word Representation*. EMNLP 2014. https://nlp.stanford.edu/projects/glove/
- Mikolov, T., Chen, K., Corrado, G., & Dean, J. (2013). *Efficient Estimation of Word Representations in Vector Space*. https://arxiv.org/abs/1301.3781
- Gensim Documentation: https://radimrehurek.com/gensim/
- Scikit-learn Manifold & Decomposition Docs: https://scikit-learn.org/stable/modules/manifold.html
- Streamlit Documentation: https://docs.streamlit.io/
- Plotly Python Documentation: https://plotly.com/python/
