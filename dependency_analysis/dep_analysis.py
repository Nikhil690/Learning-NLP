import spacy

try:
    nlp = spacy.load("en_core_web_sm")
except OSError:
    import subprocess
    subprocess.run(["python", "-m", "spacy", "download", "en_core_web_sm"])
    nlp = spacy.load("en_core_web_sm")

def analyze_dependencies_and_roots(file_path):
    """
    Reads a given text file, performs dependency parsing, 
    and prints the root word of every sentence.
    """
    with open(file_path, 'r', encoding='utf-8') as f:
        text = f.read()

    # The spaCy pipeline automatically performs dependency parsing
    doc = nlp(text)

    print("Dependency Analysis and Sentence Roots:\n")
    print("-" * 60)
    
    # Iterate over individual sentences in the document
    for i, sentence in enumerate(doc.sents, start=1):
        # A well-formed sentence typically has exactly one ROOT dependency
        # We can extract it by checking the dependency tag (token.dep_)
        roots = [token.text for token in sentence if token.dep_ == "ROOT"]
        
        # Alternatively, sentence.root provides direct access to the root token
        # roots = [sentence.root.text]
        
        print(f"Sentence {i}:\n  Text: {sentence.text.strip()}")
        print(f"  Root Word(s): {', '.join(roots)}")
        
        # Optional: showing the child dependencies of the root for extra context
        for root_token in [t for t in sentence if t.dep_ == "ROOT"]:
            children = [child.text for child in root_token.children]
            print(f"  Root's immediate children: {children}")
        print("-" * 60)

if __name__ == "__main__":
    analyze_dependencies_and_roots("sample.txt")
