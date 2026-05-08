from sklearn.feature_extraction.text import TfidfVectorizer

def generate_tfidf_matrix():
    """
    Creates and prints the TF-IDF matrix for a given sample of text documents.
    """
    # Sample set of text documents (corpus)
    documents = [
        "The quick brown fox jumps over the lazy dog.",
        "A fast brown fox leaps over a sleepy dog.",
        "The dog is very lazy, but the fox is quick.",
        "Machine learning and natural language processing are fascinating."
    ]

    print("=" * 60)
    print("Original Documents:")
    print("=" * 60)
    for i, doc in enumerate(documents, 1):
        print(f"Doc {i}: {doc}")
    print("\n")

    # Initialize the TfidfVectorizer
    # stop_words='english' removes common words like 'the', 'is', 'and'
    vectorizer = TfidfVectorizer(stop_words='english')

    # Fit the vectorizer to the documents and transform them into a TF-IDF matrix
    tfidf_sparse_matrix = vectorizer.fit_transform(documents)

    # Convert the sparse matrix to a dense NumPy array for easier viewing
    tfidf_dense_matrix = tfidf_sparse_matrix.toarray()

    # Get the feature names (vocabulary) extracted from the documents
    feature_names = vectorizer.get_feature_names_out()

    print("=" * 60)
    print("TF-IDF Matrix:")
    print("=" * 60)
    
    # Print the vocabulary header
    header = f"{'Doc ID':<8} | " + " | ".join([f"{word:<12}" for word in feature_names])
    print(header)
    print("-" * len(header))

    # Print the TF-IDF values for each document
    for doc_idx, doc_vector in enumerate(tfidf_dense_matrix, 1):
        row = f"Doc {doc_idx:<4} | " + " | ".join([f"{val:<12.4f}" for val in doc_vector])
        print(row)

if __name__ == "__main__":
    generate_tfidf_matrix()
