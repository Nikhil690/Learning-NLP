import pandas as pd
from datasets import load_dataset
from textblob.classifiers import NaiveBayesClassifier
import random

def train_imdb_classifier():
    print("=" * 60)
    print("IMDB Sentiment Analysis with TextBlob")
    print("=" * 60)

    print("Loading IMDB dataset...")
    dataset = load_dataset("imdb")
    
    print("Preparing balanced data for TextBlob...")
    
    # Shuffle to get both classes
    train_indices = list(range(len(dataset['train'])))
    random.shuffle(train_indices)
    
    test_indices = list(range(len(dataset['test'])))
    random.shuffle(test_indices)
    
    train_data = []
    for idx in train_indices[:500]:
        text = dataset['train']['text'][idx]
        label = "pos" if dataset['train']['label'][idx] == 1 else "neg"
        train_data.append((text, label))
        
    eval_data = []
    for idx in test_indices[:100]:
        text = dataset['test']['text'][idx]
        label = "pos" if dataset['test']['label'][idx] == 1 else "neg"
        eval_data.append((text, label))
    
    print(f"Training on {len(train_data)} samples, Evaluating on {len(eval_data)} samples.")

    print("\nTraining Naive Bayes Classifier via TextBlob...")
    model = NaiveBayesClassifier(train_data)

    print("\nEvaluating Model...")
    accuracy = model.accuracy(eval_data)
    print(f"Model Accuracy on eval subset: {accuracy * 100:.2f}%")

    print("\nCustom Predictions Test")
    
    review1 = "This movie was an absolute masterpiece! The acting was phenomenal."
    pred1 = model.classify(review1)
    print(f"Review: '{review1}'\nPredicted: {pred1}")
    
    review2 = "Terrible film. Complete waste of time and money."
    pred2 = model.classify(review2)
    print(f"Review: '{review2}'\nPredicted: {pred2}")

if __name__ == "__main__":
    train_imdb_classifier()
