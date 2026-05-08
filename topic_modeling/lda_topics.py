from sklearn.feature_extraction.text import CountVectorizer
from sklearn.decomposition import LatentDirichletAllocation
import pyLDAvis
import pyLDAvis.lda_model

def perform_lda_and_visualize():
    """
    Applies Latent Dirichlet Allocation (LDA) to find latent topics in a corpus.
    Displays the top 5 terms per topic along with their strengths.
    Generates an HTML visualization of the topics using pyLDAvis.
    """
    # Sample corpus containing two distinct themes: Space/Astronomy and Technology/AI
    documents = [
        "Space exploration and NASA missions to Mars are fascinating.",
        "The new artificial intelligence and machine learning models are powerful computing tools.",
        "Apple and Microsoft announced new computer hardware and software technologies.",
        "Planets, stars, and galaxies are part of the vast expanding universe.",
        "Deep learning neural networks can understand natural language processing.",
        "Astronauts launched a new rocket into outer space to explore planets.",
        "The CPU and GPU perform heavy computation for advanced machine learning algorithms.",
        "Algorithms, data structures, and computer science drive software innovation."
    ]

    print("=" * 60)
    print("Latent Dirichlet Allocation (LDA) Topic Modeling")
    print("=" * 60, "\n")

    # 1. Convert text to a bag-of-words document-term matrix
    vectorizer = CountVectorizer(stop_words='english')
    dtm = vectorizer.fit_transform(documents)
    feature_names = vectorizer.get_feature_names_out()

    # 2. Fit the LDA model (Looking for 2 main topics here)
    n_topics = 2
    lda = LatentDirichletAllocation(n_components=n_topics, random_state=42)
    lda.fit(dtm)

    # 3. Display the top 5 terms per topic and their absolute/normalized strength
    print(f"Top 5 terms for each of the {n_topics} latent topics:\n")
    
    for topic_idx, topic_weights in enumerate(lda.components_):
        print(f"--- Topic #{topic_idx + 1} ---")
        
        # Get the indices of the top 5 weights
        top_indices = topic_weights.argsort()[-5:][::-1]
        
        # Sum of weights to normalize and show relative percentage (strength)
        total_weight = topic_weights.sum()
        
        for i in top_indices:
            term = feature_names[i]
            weight = topic_weights[i]
            strength = (weight / total_weight) * 100
            print(f"  * {term:<15} | Weight: {weight:.2f} | Strength: {strength:.2f}%")
        print()

    # 4. Generate Visualization
    print("-" * 60)
    print("Generating pyLDAvis visualization...")
    vis_data = pyLDAvis.lda_model.prepare(lda, dtm, vectorizer)
    
    output_filename = 'lda_visualization.html'
    pyLDAvis.save_html(vis_data, output_filename)
    print(f"Visualization saved to '{output_filename}'. Open this file in your web browser to view the interactive charts.")
    print("-" * 60)

if __name__ == "__main__":
    perform_lda_and_visualize()