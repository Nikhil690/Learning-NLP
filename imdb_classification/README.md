# IMDB Movie Review Classification

This directory contains `imdb_sentiment.py` which sets up a fully functioning Machine Learning text classification pipeline.

## Overview

The user requested using the 50K IMDB Movie Review dataset (commonly found on Kaggle). To make this script instantly runnable without requiring manual CSV downloads and extraction, we use the HuggingFace `datasets` library to pull the exact same standard 50K IMDB dataset natively in the code.

The pipeline comprises:
1. **Fetching**: Loading the IMDB dataset (25k training samples, 25k testing samples).
2. **Feature Extraction (TF-IDF)**: Transforming the raw text strings into numerical Term Frequency-Inverse Document Frequency vectors based on the top 10,000 most significant words.
3. **Model Training**: Feeding the arrays into a Scikit-Learn `LogisticRegression` classifier to learn the difference between positive and negative sentiment weights.
4. **Evaluation**: Determining the accuracy of the model on unseen test data.

## How to run

```bash
uv run python imdb_classification/imdb_sentiment.py
```