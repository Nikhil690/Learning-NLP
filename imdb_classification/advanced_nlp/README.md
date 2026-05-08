# Advanced Deep Learning NLP Tasks

This directory covers advanced Natural Language Processing problems typically run on PyTorch/Transformers architectures.

## Task 1: Building a text classifier using `simpletransformers`
File: `imdb_simpletransformers.py`

This script demonstrates fine-tuning a `roberta-base` Transformer model on the IMDB sentiment dataset. 
* It uses the `simpletransformers` interface, which abstracts away complex HuggingFace boilerplate.
* To prevent your machine from freezing, it is currently programmed to sample a few hundred records. 
* To run it in reality on 50,000 records, you **must run this on Google Colab hardware with a GPU**.

**To run it on Colab:**
Copy this script to Colab, enable GPU, install `simpletransformers`, set `use_cuda=True`, and remove the `[:500]` limiters.

## Task 2: Character-based RNN Text Generation
File: `char_rnn.py`

This script builds a primitive Recurrent Neural Network (RNN) from scratch using exactly `torch.nn.RNN`.
* **Dataset**: Automatically pulls a sample chunk from Shakespeare texts at runtime.
* **Goal**: Instead of predicting words or sentiments, it predicts **one single character at a time** (including spaces and punctuation).
* **Generation**: You feed it an initial set of letters (`"Shakespear"`), and the model uses it to construct a hidden state context and spits out the next character (`"e"`). It repeats this over a loop to generate a brand new paragraph!

**To run it locally:**
```bash
uv run python advanced_nlp/char_rnn.py
```