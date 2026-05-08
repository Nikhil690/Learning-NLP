# TF-IDF Matrix Generation

This directory contains `tfidf_demo.py`, a script that demonstrates how to generate a **Term Frequency - Inverse Document Frequency (TF-IDF)** matrix for a given set of text documents using `scikit-learn`.

## How it works

TF-IDF is a statistical measure that evaluates how relevant a word is to a document in a collection of documents (corpus).
*   **Term Frequency (TF)** measures how frequently a term occurs in a document.
*   **Inverse Document Frequency (IDF)** measures how important a term is across the entire corpus, giving less weight to common words like "the" or "and" and more weight to rare, unique words.

The script uses `TfidfVectorizer` from `sklearn.feature_extraction.text`:
1.  **`vectorizer.fit_transform(documents)`**: Learns the vocabulary dictionary from the corpus and returns the Document-Term matrix (in sparse format).
2.  **`vectorizer.get_feature_names_out()`**: Retrieves the vocabulary elements mapping to columns in the matrix.
3.  **`.toarray()`**: Converts the sparse matrix representation into a standardized dense array for structured display.

## How to run

```bash
uv run python tfidf_matrix/tfidf_demo.py
```