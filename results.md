# NLP Workshop Results
## Q1: Text Preprocessing
```text
/home/aditya/NLP/.venv/lib/python3.11/site-packages/huggingface_hub/file_download.py:949: FutureWarning: `resume_download` is deprecated and will be removed in version 1.0.0. Downloads always resume when possible. If you want to force a new download, use `force_download=True`.
  warnings.warn(
==================================================
ORIGINAL TEXT:
The quick brown foxes are jumping over the lazy dogs! NLP is awesome in 2026. Isn't it?
================================================== 

--- 1. NLTK Pre-processing ---
Tokenized: ['the', 'quick', 'brown', 'foxes', 'are', 'jumping', 'over', 'the', 'lazy', 'dogs', '!', 'nlp', 'is', 'awesome', 'in', '2026.', 'is', "n't", 'it', '?']
Filtered (No Stopwords/Punct): ['quick', 'brown', 'foxes', 'jumping', 'lazy', 'dogs', 'nlp', 'awesome', '2026.', "n't"]
Stemmed: ['quick', 'brown', 'fox', 'jump', 'lazi', 'dog', 'nlp', 'awesom', '2026.', "n't"]
Lemmatized: ['quick', 'brown', 'fox', 'jumping', 'lazy', 'dog', 'nlp', 'awesome', '2026.', "n't"]

--- 2. spaCy Pre-processing ---
Tokens/Lemmas (No Stopwords/Punct): ['quick', 'brown', 'fox', 'jump', 'lazy', 'dog', 'NLP', 'awesome', '2026']

--- 3. Gensim Pre-processing ---
Cleaned Text: quick brown foxes jumping lazy dogs nlp awesome 2026 isn t
Stemmed Text: quick brown fox jump lazi dog nlp awesom 2026 isn t

--- 4. Scikit-learn Pre-processing ---
Extracted Vocabulary / Tokens: ['2026' 'awesome' 'brown' 'dogs' 'foxes' 'isn' 'jumping' 'lazy' 'nlp'
 'quick']

--- 5. Transformers & PyTorch Pre-processing ---
Sub-word Tokens: ['[CLS]', 'the', 'quick', 'brown', 'foxes', 'are', 'jumping', 'over', 'the', 'lazy', 'dogs', '!', 'nl', '##p', 'is', 'awesome', 'in', '202', '##6', '.', 'isn', "'", 't', 'it', '?', '[SEP]']
PyTorch Tensor ID Mapping: [101, 1996, 4248, 2829, 24623, 2024, 8660, 2058, 1996, 13971, 6077, 999, 17953, 2361, 2003, 12476, 1999, 16798, 2575, 1012, 3475, 1005, 1056, 2009, 1029, 102]

```

## Q2: Word Frequency
```text
==================================================
Original Text:
 Natural language processing (NLP) is a machine learning technology that gives computers the ability to interpret, manipulate, and comprehend human language. Organizations today have a large volume of voice and text data from various communication channels like emails, text messages, social media newsfeeds, video, audio, and more. They use NLP software to automatically process this data, analyze the intent or sentiment in the message, and respond in real time to human communication.
    NLP is important because it helps resolve ambiguity in language and adds useful numeric structure to the data for many downstream applications, such as speech recognition or text analytics.
================================================== 

Top 10 most common words (excluding stopwords):
1. language (Frequency: 3)
2. nlp (Frequency: 3)
3. text (Frequency: 3)
4. data (Frequency: 3)
5. human (Frequency: 2)
6. communication (Frequency: 2)
7. natural (Frequency: 1)
8. processing (Frequency: 1)
9. machine (Frequency: 1)
10. learning (Frequency: 1)
```

## Q3: Extract Usernames
```text
==================================================
Original Text:
 Welcome to our platform! If you have any issues, please contact support@example.com.
    For billing inquiries, reach out to billing.department@company-corp.org.
    Our CEO, Jane Doe, can be reached at jane.doe+direct@startup.io.
    Make sure not to send emails to invalid formats like missing_domain@ or @missingusername.com.
    Also cc head_of_engineering123@tech.net on technical questions.
================================================== 

Extracted Usernames:
1. support
2. billing.department
3. jane.doe+direct
4. head_of_engineering123
```

## Q4: POS Tagging & Similarity
```text
====================================
1. POS Analysis for: doc1.txt
====================================
Extracted Nouns: ['computers', 'text', 'libraries', 'Learn', 'intelligence', 'applications']

Frequency of Parts of Speech:
  - NOUN (noun): 6
  - PROPN (proper noun): 5
  - PUNCT (punctuation): 5
  - VERB (verb): 5
  - ADJ (adjective): 4
  - PART (particle): 2
  - CCONJ (coordinating conjunction): 2
  - SPACE (space): 1
  - PRON (pronoun): 1
  - ADP (adposition): 1
  - NUM (numeral): 1

====================================
2. Document Similarity
====================================
Comparing 'doc1.txt' with 'doc2.txt'...

Cosine Similarity Score: 0.3714 (where 1.0 is identical and 0.0 is entirely different)
```

## Q5: Dependency Analysis
```text
Dependency Analysis and Sentence Roots:

------------------------------------------------------------
Sentence 1:
  Text: Natural Language Processing is a fascinating subset of artificial intelligence.
  Root Word(s): is
  Root's immediate children: ['Processing', 'subset', '.']
------------------------------------------------------------
Sentence 2:
  Text: We are analyzing this text document right now.
  Root Word(s): analyzing
  Root's immediate children: ['We', 'are', 'document', 'now', '.']
------------------------------------------------------------
Sentence 3:
  Text: The root word usually determines the core meaning of the sentence.
  Root Word(s): determines
  Root's immediate children: ['word', 'usually', 'meaning', '.']
------------------------------------------------------------
Sentence 4:
  Text: Can computers truly understand syntax?
  Root Word(s): understand
  Root's immediate children: ['Can', 'computers', 'truly', 'syntax', '?']
------------------------------------------------------------
Sentence 5:
  Text: Yes, they rely on dependency parsing to map relationships between words.
  Root Word(s): rely
  Root's immediate children: ['Yes', ',', 'they', 'on', 'map', '.']
------------------------------------------------------------
```

## Q6: TF-IDF Matrix
```text
============================================================
Original Documents:
============================================================
Doc 1: The quick brown fox jumps over the lazy dog.
Doc 2: A fast brown fox leaps over a sleepy dog.
Doc 3: The dog is very lazy, but the fox is quick.
Doc 4: Machine learning and natural language processing are fascinating.


============================================================
TF-IDF Matrix:
============================================================
Doc ID   | brown        | dog          | fascinating  | fast         | fox          | jumps        | language     | lazy         | leaps        | learning     | machine      | natural      | processing   | quick        | sleepy      
-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
Doc 1    | 0.4110       | 0.3327       | 0.0000       | 0.0000       | 0.3327       | 0.5213       | 0.0000       | 0.4110       | 0.0000       | 0.0000       | 0.0000       | 0.0000       | 0.0000       | 0.4110       | 0.0000      
Doc 2    | 0.3743       | 0.3030       | 0.0000       | 0.4748       | 0.3030       | 0.0000       | 0.0000       | 0.0000       | 0.4748       | 0.0000       | 0.0000       | 0.0000       | 0.0000       | 0.0000       | 0.4748      
Doc 3    | 0.0000       | 0.4449       | 0.0000       | 0.0000       | 0.4449       | 0.0000       | 0.0000       | 0.5496       | 0.0000       | 0.0000       | 0.0000       | 0.0000       | 0.0000       | 0.5496       | 0.0000      
Doc 4    | 0.0000       | 0.0000       | 0.4082       | 0.0000       | 0.0000       | 0.0000       | 0.4082       | 0.0000       | 0.0000       | 0.4082       | 0.4082       | 0.4082       | 0.4082       | 0.0000       | 0.0000      
```

## Q7: N-grams Extraction
```text
============================================================
Original Text:
Natural language processing makes it possible for computers to learn and understand human language rapidly.
============================================================ 

--- Bigrams (Total: 14) ---
('Natural', 'language')
('language', 'processing')
('processing', 'makes')
('makes', 'it')
('it', 'possible')
('possible', 'for')
('for', 'computers')
('computers', 'to')
('to', 'learn')
('learn', 'and')
('and', 'understand')
('understand', 'human')
('human', 'language')
('language', 'rapidly')

--- Trigrams (Total: 13) ---
('Natural', 'language', 'processing')
('language', 'processing', 'makes')
('processing', 'makes', 'it')
('makes', 'it', 'possible')
('it', 'possible', 'for')
('possible', 'for', 'computers')
('for', 'computers', 'to')
('computers', 'to', 'learn')
('to', 'learn', 'and')
('learn', 'and', 'understand')
('and', 'understand', 'human')
('understand', 'human', 'language')
('human', 'language', 'rapidly')
```

## Q8: Named Entity Recognition
```text
============================================================
Named Entity Recognition (NER) on News Headlines
============================================================ 

Headline 1: Apple announces record-breaking Q3 profits, Tim Cook says.
  Entities Found:
    - 'Apple' -> ORG (Companies, agencies, institutions, etc.)
    - 'Q3' -> PRODUCT (Objects, vehicles, foods, etc. (not services))
    - 'Tim Cook' -> PERSON (People, including fictional)
------------------------------------------------------------
Headline 2: The United Nations to hold a climate summit in Paris next November.
  Entities Found:
    - 'The United Nations' -> ORG (Companies, agencies, institutions, etc.)
    - 'Paris' -> GPE (Countries, cities, states)
    - 'next November' -> DATE (Absolute or relative dates or periods)
------------------------------------------------------------
Headline 3: Amazon is planning to build a new massive headquarters in Austin, Texas.
  Entities Found:
    - 'Amazon' -> ORG (Companies, agencies, institutions, etc.)
    - 'Austin' -> GPE (Countries, cities, states)
    - 'Texas' -> GPE (Countries, cities, states)
------------------------------------------------------------
Headline 4: NASA's Perseverance rover discovers new rock formations on Mars.
  Entities Found:
    - 'NASA' -> ORG (Companies, agencies, institutions, etc.)
    - 'Mars' -> LOC (Non-GPE locations, mountain ranges, bodies of water)
------------------------------------------------------------
Headline 5: World Bank allocates $50 billion for renewable energy initiatives across Africa.
  Entities Found:
    - 'World Bank' -> ORG (Companies, agencies, institutions, etc.)
    - '$50 billion' -> MONEY (Monetary values, including unit)
    - 'Africa' -> LOC (Non-GPE locations, mountain ranges, bodies of water)
------------------------------------------------------------
```

## Q9: LDA Topic Modeling
```text
============================================================
Latent Dirichlet Allocation (LDA) Topic Modeling
============================================================ 

Top 5 terms for each of the 2 latent topics:

--- Topic #1 ---
  * learning        | Weight: 2.55 | Strength: 4.97%
  * new             | Weight: 2.55 | Strength: 4.97%
  * space           | Weight: 1.52 | Strength: 2.97%
  * planets         | Weight: 1.52 | Strength: 2.97%
  * machine         | Weight: 1.52 | Strength: 2.96%

--- Topic #2 ---
  * software        | Weight: 2.50 | Strength: 3.98%
  * computer        | Weight: 2.50 | Strength: 3.98%
  * algorithms      | Weight: 2.50 | Strength: 3.98%
  * science         | Weight: 1.50 | Strength: 2.38%
  * data            | Weight: 1.50 | Strength: 2.38%

------------------------------------------------------------
Generating pyLDAvis visualization...
Visualization saved to 'lda_visualization.html'. Open this file in your web browser to view the interactive charts.
------------------------------------------------------------
```

## Q10: IMDB Classification Baseline
```text
============================================================
IMDB Sentiment Analysis (Positive vs. Negative)
============================================================
1. Loading IMDB dataset...
   Loaded 25000 train and 25000 test reviews.

2. Vectorizing text data using TF-IDF...

3. Training Logistic Regression classifier...

4. Evaluating the Model on Test Data...
----------------------------------------
Overall Accuracy: 88.04%
----------------------------------------
Classification Report:

              precision    recall  f1-score   support

Negative (0)       0.88      0.88      0.88     12500
Positive (1)       0.88      0.88      0.88     12500

    accuracy                           0.88     25000
   macro avg       0.88      0.88      0.88     25000
weighted avg       0.88      0.88      0.88     25000


============================================================
Custom Predictions Test
============================================================
Review: 'This movie was an absolute masterpiece! The acting was phenomenal and the directing was brilliant.'
--> Predicted Sentiment: **Positive**

Review: 'Terrible film. Complete waste of time and money. The plot made absolutely no sense.'
--> Predicted Sentiment: **Negative**

Review: 'It was okay, not the best but it had some mildly entertaining moments. A bit boring in the middle.'
--> Predicted Sentiment: **Negative**

Review: 'I was on the edge of my seat the whole time. What a thrilling experience. Would watch again!'
--> Predicted Sentiment: **Positive**

```

## Q11: IMDB Classification TextBlob
```text
============================================================
IMDB Sentiment Analysis with TextBlob
============================================================
Loading IMDB dataset...
Preparing balanced data for TextBlob...
Training on 500 samples, Evaluating on 100 samples.

Training Naive Bayes Classifier via TextBlob...

Evaluating Model...
Model Accuracy on eval subset: 74.00%

Custom Predictions Test
Review: 'This movie was an absolute masterpiece! The acting was phenomenal.'
Predicted: pos
Review: 'Terrible film. Complete waste of time and money.'
Predicted: pos
```

## Q12: Character-based RNN Gen
```text
/home/aditya/NLP/imdb_classification/advanced_nlp/char_rnn.py:87: UserWarning: Creating a tensor from a list of numpy.ndarrays is extremely slow. Please consider converting the list to a single numpy.ndarray with numpy.array() before converting to a tensor. (Triggered internally at /pytorch/torch/csrc/utils/tensor_new.cpp:253.)
  x_tensor = torch.tensor([x_seq], dtype=torch.long)
============================================================
Character-based RNN Text Generation
============================================================
Data loaded: 10000 characters. Vocabulary size: 57

Training...
Epoch: 20/100 - Loss: 3.3704
Epoch: 40/100 - Loss: 2.2146
Epoch: 60/100 - Loss: 2.3206
Epoch: 80/100 - Loss: 2.5847
Epoch: 100/100 - Loss: 3.2440

Generating Text...

============================================================
OUTPUT:
============================================================
Shakespearrere tat ti's, owis;
leid, nguotst and thy answingongFer the met ourlinge aurlilericingve ddirer.
Wi
```
