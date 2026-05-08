import string

import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import PorterStemmer, WordNetLemmatizer

import spacy
from gensim.parsing.preprocessing import remove_stopwords, stem_text, strip_punctuation
from sklearn.feature_extraction.text import CountVectorizer

from transformers import AutoTokenizer
import torch

# Ensure NLTK datasets are downloaded
nltk.download('punkt', quiet=True)
nltk.download('punkt_tab', quiet=True)
nltk.download('stopwords', quiet=True)
nltk.download('wordnet', quiet=True)

# Sample corpus text
text = "The quick brown foxes are jumping over the lazy dogs! NLP is awesome in 2026. Isn't it?"

print("="*50)
print("ORIGINAL TEXT:")
print(text)
print("="*50, "\n")


# ---------------------------------------------------------
# 1. NLTK (Natural Language Toolkit)
# ---------------------------------------------------------
print("--- 1. NLTK Pre-processing ---")
# Tokenize and lowercase
tokens = word_tokenize(text.lower())

# Define stop words and allowed punctuations
stop_words = set(stopwords.words('english'))
punctuations = set(string.punctuation)

# Remove stop words & punctuation
filtered_tokens = [w for w in tokens if not w in stop_words and not w in punctuations]

# Initialization
stemmer = PorterStemmer()
lemmatizer = WordNetLemmatizer()

# Apply Stemming & Lemmatization
stemmed = [stemmer.stem(w) for w in filtered_tokens]
lemmatized = [lemmatizer.lemmatize(w) for w in filtered_tokens]

print(f"Tokenized: {tokens}")
print(f"Filtered (No Stopwords/Punct): {filtered_tokens}")
print(f"Stemmed: {stemmed}")
print(f"Lemmatized: {lemmatized}\n")


# ---------------------------------------------------------
# 2. spaCy
# ---------------------------------------------------------
print("--- 2. spaCy Pre-processing ---")
try:
    # Load the English language model
    nlp = spacy.load("en_core_web_sm")
    doc = nlp(text)
    
    # Extract lemmatized tokens while skipping stop words and punctuation
    spacy_lemmatized = [token.lemma_ for token in doc if not token.is_stop and not token.is_punct]
    
    print(f"Tokens/Lemmas (No Stopwords/Punct): {spacy_lemmatized}\n")
except OSError:
    print("spaCy model NOT found. Run: python -m spacy download en_core_web_sm")


# ---------------------------------------------------------
# 3. Gensim
# ---------------------------------------------------------
print("--- 3. Gensim Pre-processing ---")
# Gensim offers quick string operations
g_text = strip_punctuation(text.lower())
g_text = remove_stopwords(g_text)
g_stemmed = stem_text(g_text)

print(f"Cleaned Text: {g_text}")
print(f"Stemmed Text: {g_stemmed}\n")


# ---------------------------------------------------------
# 4. Scikit-learn (SKLearn)
# ---------------------------------------------------------
print("--- 4. Scikit-learn Pre-processing ---")
# Scikit-learn preprocesses during vectorization (Term frequencies / TF-IDF)
vectorizer = CountVectorizer(stop_words='english', lowercase=True)
try:
    # Transform text to sparse matrix of occurrences
    X = vectorizer.fit_transform([text])
    print(f"Extracted Vocabulary / Tokens: {vectorizer.get_feature_names_out()}\n")
except Exception as e:
    print(f"SKLearn Error: {e}\n")


# ---------------------------------------------------------
# 5. Transformers and PyTorch
# ---------------------------------------------------------
print("--- 5. Transformers & PyTorch Pre-processing ---")
# Advanced models use sub-word tokenization and output PyTorch (pt) Tensors directly
tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")

# Tokenize text mapping words to indices -> returns PyTorch tensors
inputs = tokenizer(text, return_tensors="pt")

# Display underlying token IDs and their String mapping
input_ids = inputs["input_ids"][0]
tokens_transformers = tokenizer.convert_ids_to_tokens(input_ids)

print(f"Sub-word Tokens: {tokens_transformers}")
print(f"PyTorch Tensor ID Mapping: {input_ids.tolist()}\n")
