# Word Frequency Analyzer

This directory contains `word_frequency.py`, a script that calculates the most frequently occurring words in a body of text while aggressively filtering out common English stopwords and punctuation.

## How it works

1. **Tokenization**: Uses `nltk.tokenize.word_tokenize` to split the document into distinct word tokens and lowercases them to ensure case-insensitivity.
2. **Filtration**: Loads `nltk.corpus.stopwords` and standard `string.punctuation`. A list comprehension iterates over the tokens, omitting any word that is a stopword, punctuation mark, or non-alphabetic character.
3. **Counting**: Utilizes the high-performance `collections.Counter` module from Python's standard library to calculate word occurrences.
4. **Ranking**: The `most_common()` function natively sorts and retrieves the highest occurring words paired with their integer frequencies.

## How to run

```bash
uv run python word_frequency/word_frequency.py
```