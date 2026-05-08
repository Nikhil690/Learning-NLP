import spacy

def perform_ner_on_headlines():
    """
    Applies Named Entity Recognition (NER) to a collection of news headlines,
    identifying and printing the entities and their categories.
    """
    # Load the English NLP model
    try:
        nlp = spacy.load("en_core_web_sm")
    except OSError:
        import subprocess
        subprocess.run(["python", "-m", "spacy", "download", "en_core_web_sm"])
        nlp = spacy.load("en_core_web_sm")

    # A collection of sample news headlines
    headlines = [
        "Apple announces record-breaking Q3 profits, Tim Cook says.",
        "The United Nations to hold a climate summit in Paris next November.",
        "Amazon is planning to build a new massive headquarters in Austin, Texas.",
        "NASA's Perseverance rover discovers new rock formations on Mars.",
        "World Bank allocates $50 billion for renewable energy initiatives across Africa."
    ]

    print("=" * 60)
    print("Named Entity Recognition (NER) on News Headlines")
    print("=" * 60, "\n")

    for i, headline in enumerate(headlines, start=1):
        print(f"Headline {i}: {headline}")
        
        # Process the headline text with spaCy
        doc = nlp(headline)
        
        # Extract entities
        if doc.ents:
            print("  Entities Found:")
            for ent in doc.ents:
                # ent.text is the actual word/phrase
                # ent.label_ is the category (e.g., ORG, GPE, PERSON)
                # spacy.explain() gives a human-readable description of the label
                print(f"    - '{ent.text}' -> {ent.label_} ({spacy.explain(ent.label_)})")
        else:
            print("  No entities found.")
        print("-" * 60)

if __name__ == "__main__":
    perform_ner_on_headlines()
