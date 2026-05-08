# Dependency Analysis & Sentence Roots

This directory demonstrates how to perform syntactic dependency parsing on a document to find the structural root of every sentence using `spaCy`.

## How it works

When `spaCy` processes text via `nlp(text)`, it performs several linguistic tasks under the hood—including **Dependency Parsing**. This parses the grammatical structure of the sentence, mapping out which words govern others (e.g., adjectives modifying nouns, nouns acting as subjects to verbs).

- `doc.sents` yields an iterator of the individual sentences within the whole document text.
- Every parsed sentence has a tree-like dependency structure with a central node, logically known as the `ROOT`. It is usually the principal verb of the sentence.
- We pull the root word by accessing `token.dep_ == 'ROOT'`.
- You can also fetch it directly using `sentence.root.text`.

## How to run

```bash
cd dependency_analysis
uv run python dep_analysis.py
```