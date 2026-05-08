import string
from collections import Counter
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize

# Ensure necessary NLTK datasets are available
nltk.download('punkt', quiet=True)
nltk.download('stopwords', quiet=True)

def get_most_common_words(text, top_n=5):
    """
    Returns the most common words and their frequencies from a given text,
    excluding stopwords and punctuation.
    """
    # 1. Tokenize the text and convert to lowercase
    tokens = word_tokenize(text.lower())
    
    # 2. Define standard English stopwords and punctuation
    stop_words = set(stopwords.words('english'))
    
    # Optional: we can also strip standard punctuation out of the counted words
    punctuations = set(string.punctuation)
    
    # 3. Filter out stopwords, punctuations, and strings that aren't strictly alphabetic
    filtered_tokens = [
        word for word in tokens 
        if word not in stop_words and word not in punctuations and word.isalpha()
    ]
    
    # 4. Count the frequencies using Python's built-in Counter
    word_counts = Counter(filtered_tokens)
    
    # 5. Return the top N most common words
    return word_counts.most_common(top_n)

if __name__ == "__main__":
    # Sample corpus text
    sample_text = """
    Natural language processing (NLP) is a machine learning technology that gives computers the ability to interpret, manipulate, and comprehend human language. Organizations today have a large volume of voice and text data from various communication channels like emails, text messages, social media newsfeeds, video, audio, and more. They use NLP software to automatically process this data, analyze the intent or sentiment in the message, and respond in real time to human communication.
    NLP is important because it helps resolve ambiguity in language and adds useful numeric structure to the data for many downstream applications, such as speech recognition or text analytics.
    """
    
    print("="*50)
    print("Original Text:\n", sample_text.strip())
    print("="*50, "\n")
    
    top_n = 10
    print(f"Top {top_n} most common words (excluding stopwords):")
    
    common_words = get_most_common_words(sample_text, top_n=top_n)
    
    for rank, (word, freq) in enumerate(common_words, start=1):
        print(f"{rank}. {word} (Frequency: {freq})")
