# NLP Text Preprocessing Guide

This directory contains `nlp_preprocessing.py`, a comprehensive script demonstrating various techniques and libraries used for Natural Language Processing (NLP) text preprocessing.

## Purpose

Before feeding text data into machine learning models, it needs to be cleaned, normalized, and converted into a machine-readable format. This script showcases how to achieve this using Python's most popular NLP libraries.

## How to Run

Ensure you have your virtual environment activated and the required dependencies installed. You can run the script using standard Python or via `uv`:

```bash
# Using standard Python
python nlp_preprocessing.py

# Using uv
uv run python nlp_preprocessing.py
```

*Note: The script automatically downloads generic NLTK datasets at runtime, but you might need to install the Spacy language model beforehand by running `python -m spacy download en_core_web_sm`.*

## Detailed Explanation of Methods

The script applies different preprocessing techniques using five distinct libraries:

### 1. NLTK (Natural Language Toolkit)
NLTK provides granular control over individual preprocessing steps.
*   **Tokenization (`word_tokenize`)**: Splits the document into individual words (tokens).
*   **Stopword/Punctuation Removal**: Iterates over tokens to filter out common and unhelpful words (like "the", "and", "is") and punctuations (`string.punctuation`).
*   **Stemming (`PorterStemmer`)**: Heuristically chops off suffixes to get the root word (e.g., "jumping" -> "jump", "lazy" -> "lazi").
*   **Lemmatization (`WordNetLemmatizer`)**: Uses dictionary/vocabulary mapping to convert a word back to its valid morphological base form (e.g., "foxes" -> "fox").

### 2. spaCy
spaCy provides production-ready, highly optimized NLP pipelines.
*   We load an English language model (`en_core_web_sm`) which processes the text into a `Doc` object.
*   In a single list comprehension, spaCy allows us to extract lemmatized forms (`token.lemma_`), whilst filtering out both stopwords (`token.is_stop`) and punctuation (`token.is_punct`).

### 3. Gensim
Gensim focuses on topic modeling, but includes fast pre-processing utility functions.
*   It operates directly on strings rather than lists of tokens.
*   Functions used: `strip_punctuation`, `remove_stopwords`, and `stem_text`.

### 4. Scikit-learn (SKLearn)
SKLearn integrates preprocessing closely with feature extraction (vectorization).
*   **`CountVectorizer`**: We pass arguments like `stop_words='english'` and `lowercase=True`. 
*   Once we fit and transform the text, it inherently performs tokenization and outputs a mathematical matrix of word counts, directly usable for classical Machine Learning models.

### 5. Transformers & PyTorch (HuggingFace)
Modern Deep Learning NLP (like LLMs and BERT) bypasses strict word tokenization and stemming.
*   **Sub-word Tokenization**: Using `AutoTokenizer`, it breaks words down into smaller meaningful sub-words (e.g., `nlp` -> `nl` + `##p`) to handle rare words and unseen vocabularies gracefully.
*   **Tensor Mapping**: The text is immediately correlated with integers (Input IDs) wrapped within a PyTorch tensor (`return_tensors="pt"`), which is the exact numerical format required by neural network inputs.