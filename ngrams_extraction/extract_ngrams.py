import nltk
from nltk.util import ngrams
from nltk.tokenize import word_tokenize
import string

# Ensure the tokenizer model is downloaded
nltk.download('punkt', quiet=True)

def extract_n_grams(text):
    """
    Tokenizes the text and extracts bigrams and trigrams using NLTK's ngrams utility.
    Optionally, strips out pure punctuation tokens to make the n-grams cleaner.
    """
    # Tokenize text
    raw_tokens = word_tokenize(text)
    
    # Filter out pure punctuation tokens for cleaner ngrams (optional)
    tokens = [token for token in raw_tokens if token not in string.punctuation]
    
    # Extract Bigrams (n=2)
    bigrams = list(ngrams(tokens, 2))
    
    # Extract Trigrams (n=3)
    trigrams = list(ngrams(tokens, 3))
    
    return bigrams, trigrams

if __name__ == "__main__":
    sample_text = "Natural language processing makes it possible for computers to learn and understand human language rapidly."
    
    print("=" * 60)
    print("Original Text:")
    print(sample_text)
    print("=" * 60, "\n")
    
    extracted_bigrams, extracted_trigrams = extract_n_grams(sample_text)
    
    print(f"--- Bigrams (Total: {len(extracted_bigrams)}) ---")
    for bg in extracted_bigrams:
        print(bg)
        
    print(f"\n--- Trigrams (Total: {len(extracted_trigrams)}) ---")
    for tg in extracted_trigrams:
        print(tg)
