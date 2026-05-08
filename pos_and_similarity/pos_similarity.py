import spacy
from collections import Counter
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Ensure 'en_core_web_sm' is loaded
try:
    nlp = spacy.load("en_core_web_sm")
except OSError:
    print("Running: python -m spacy download en_core_web_sm")
    import subprocess
    subprocess.run(["python", "-m", "spacy", "download", "en_core_web_sm"])
    nlp = spacy.load("en_core_web_sm")

def analyze_pos_and_extract_nouns(file_path):
    """
    Reads a given text file, performs POS tagging, extracts all nouns, 
    and returns a frequency dictionary of all Parts of Speech.
    """
    with open(file_path, 'r', encoding='utf-8') as f:
        text = f.read()

    # Process the text using spaCy (Tokenization + POS Tagging, etc.)
    doc = nlp(text)

    # 1. Extract all Nouns
    # 'token.pos_' gives the coarse-grained POS tag
    nouns = [token.text for token in doc if token.pos_ == 'NOUN']

    # 2. Calculate POS Frequency
    pos_counts = Counter([token.pos_ for token in doc])
    
    return nouns, dict(pos_counts)

def calculate_document_similarity(file_path1, file_path2):
    """
    Reads two text documents and calculates their cosine similarity using TF-IDF.
    """
    with open(file_path1, 'r', encoding='utf-8') as f:
        doc1 = f.read()
    with open(file_path2, 'r', encoding='utf-8') as f:
        doc2 = f.read()

    # Convert a collection of raw documents to a matrix of TF-IDF features.
    vectorizer = TfidfVectorizer(stop_words='english')
    
    # Fit and transform the documents
    tfidf_matrix = vectorizer.fit_transform([doc1, doc2])
    
    # Compute cosine similarity between the first document (index 0) and the second (index 1)
    similarity_score = cosine_similarity(tfidf_matrix[0:1], tfidf_matrix[1:2])[0][0]
    
    return similarity_score

if __name__ == "__main__":
    file1 = "doc1.txt"
    file2 = "doc2.txt"
    
    print("====================================")
    print(f"1. POS Analysis for: {file1}")
    print("====================================")
    
    extracted_nouns, pos_frequency = analyze_pos_and_extract_nouns(file1)
    
    print(f"Extracted Nouns: {extracted_nouns}\n")
    
    print("Frequency of Parts of Speech:")
    for pos_tag, freq in sorted(pos_frequency.items(), key=lambda item: item[1], reverse=True):
        # Using spaCy's explain method to clarify the POS tags
        print(f"  - {pos_tag} ({spacy.explain(pos_tag)}): {freq}")

    print("\n====================================")
    print(f"2. Document Similarity")
    print("====================================")
    print(f"Comparing '{file1}' with '{file2}'...\n")
    
    sim_score = calculate_document_similarity(file1, file2)
    
    print(f"Cosine Similarity Score: {sim_score:.4f} (where 1.0 is identical and 0.0 is entirely different)")
