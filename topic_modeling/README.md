# Topic Modeling (LDA) and Visualization

This directory contains `lda_topics.py`, a script that discovers latent topics in a body of text and outputs an interactive web visualization. 

## How it works

1. **Vectorization**: Uses `Scikit-Learn`'s `CountVectorizer` to generate a Document-Term matrix, converting text into word counts while filtering out standard English stopwords.
2. **Latent Dirichlet Allocation (LDA)**: Uses `sklearn.decomposition.LatentDirichletAllocation` to process the numerical matrix. LDA is a probabilistic/generative model that assumes each document is a mixture of topics and each topic is a mixture of words.
3. **Weight/Strength Extraction**: Iterates over `lda.components_`. This attribute holds the term "weights" for each topic. By dividing the specific term's weight by the sum of all weights for that topic, we produce a percentage representation of its strength/importance.
4. **Visualization (`pyLDAvis`)**: Maps the high-dimensional topic clustering down to a 2D interactive plane via `pyLDAvis.lda_model.prepare()`. It outputs `lda_visualization.html`.

## How to run

```bash
uv run python topic_modeling/lda_topics.py
```

Once successfully executed, open the resulting `lda_visualization.html` file in your preferred web browser to view the interactive bubbles representing the topics and the dynamic bar chart that visualizes term distributions!