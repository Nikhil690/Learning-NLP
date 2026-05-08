# N-grams Extraction with NLTK

This directory contains `extract_ngrams.py`, a script demonstrating how to easily extract sequence chunks (n-grams) of words from text using the `nltk` library.

## How it works

An **N-gram** is a contiguous sequence of *n* items from a given sample of text.
- If $n=2$, it's called a **bigram** (e.g., ("Natural", "language")).
- If $n=3$, it's called a **trigram** (e.g., ("Natural", "language", "processing")).

The script performs the following core steps:
1. **Tokenization**: Breaks the raw text document down into an ordered list of individual words using `nltk.tokenize.word_tokenize`. It incorporates an optional filter step to remove rogue punctuation.
2. **N-gram mapping**: Drops the token list into `nltk.util.ngrams(tokens, n)`. The function pairs iterating word sequences dynamically with standard generator logic. 

## How to run

```bash
uv run python ngrams_extraction/extract_ngrams.py
```