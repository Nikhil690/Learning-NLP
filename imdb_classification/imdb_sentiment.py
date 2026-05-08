from datasets import load_dataset
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

def train_imdb_classifier():
    """
    Loads the 50K IMDB Movie Review dataset, vectorizes the text using TF-IDF,
    and trains a Logistic Regression model to classify reviews as Positive or Negative.
    """
    print("=" * 60)
    print("IMDB Sentiment Analysis (Positive vs. Negative)")
    print("=" * 60)

    # 1. Load Dataset
    # We use HuggingFace datasets to automatically download the 50K IMDB dataset!
    # This dataset contains 25,000 training reviews and 25,000 testing reviews.
    print("1. Loading IMDB dataset...")
    dataset = load_dataset("imdb")
    
    train_texts = dataset['train']['text']
    train_labels = dataset['train']['label'] # 0 = Negative, 1 = Positive
    
    test_texts = dataset['test']['text']
    test_labels = dataset['test']['label']
    
    print(f"   Loaded {len(train_texts)} train and {len(test_texts)} test reviews.")

    # 2. Vectorize the Text
    # Convert the string text reviews into a numerical matrix using TF-IDF. 
    # We limit to the top 10000 frequent terms to save memory/time.
    print("\n2. Vectorizing text data using TF-IDF...")
    vectorizer = TfidfVectorizer(max_features=10000, stop_words='english')
    
    # Fit the vocabulary and transform the train data
    X_train = vectorizer.fit_transform(train_texts)
    # Only transform the test data (never fit on test data to prevent data leakage)
    X_test = vectorizer.transform(test_texts)

    # 3. Train Model
    # A Logistic Regression model provides an excellent baseline for text classification
    print("\n3. Training Logistic Regression classifier...")
    model = LogisticRegression(max_iter=1000, random_state=42)
    model.fit(X_train, train_labels)

    # 4. Evaluate Model
    print("\n4. Evaluating the Model on Test Data...")
    predictions = model.predict(X_test)
    acc = accuracy_score(test_labels, predictions)
    print("-" * 40)
    print(f"Overall Accuracy: {acc * 100:.2f}%")
    print("-" * 40)
    print("Classification Report:\n")
    print(classification_report(test_labels, predictions, target_names=['Negative (0)', 'Positive (1)']))

    # 5. Make Custom Predictions
    print("\n" + "=" * 60)
    print("Custom Predictions Test")
    print("=" * 60)
    
    sample_reviews = [
        "This movie was an absolute masterpiece! The acting was phenomenal and the directing was brilliant.",
        "Terrible film. Complete waste of time and money. The plot made absolutely no sense.",
        "It was okay, not the best but it had some mildly entertaining moments. A bit boring in the middle.",
        "I was on the edge of my seat the whole time. What a thrilling experience. Would watch again!"
    ]
    
    # Vectorize the new sample sentences using our fitted vectorizer
    sample_vecs = vectorizer.transform(sample_reviews)
    sample_preds = model.predict(sample_vecs)
    
    for review, pred in zip(sample_reviews, sample_preds):
        label_str = "Positive" if pred == 1 else "Negative"
        print(f"Review: '{review}'")
        print(f"--> Predicted Sentiment: **{label_str}**\n")

if __name__ == "__main__":
    train_imdb_classifier()