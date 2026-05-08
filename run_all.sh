#!/bin/bash

echo "# NLP Workshop Results" > results.md
echo "Running all scripts and recording results..."

run_script() {
    title="$1"
    dir="$2"
    script="$3"
    
    echo "Running $title..."
    echo "## $title" >> results.md
    echo '```text' >> results.md
    
    # Navigate to dir and run securely, append output to root results.md
    cd "$dir" || return
    uv run python "$script" >> ../results.md 2>&1
    
    # Return to root (assuming script was 1-level deep. If 2 levels deep, need relative path fixes, so let's just use absolute path for results.md)
    cd - > /dev/null
    
    echo '```' >> results.md
    echo "" >> results.md
    echo "Finished $title!"
}

# Define root so we can write to it globally inside the function
ROOT_DIR=$(pwd)

# Redefine function to use absolute paths
run_script() {
    title="$1"
    dir="$2"
    script="$3"
    
    echo "Running $title..."
    echo "## $title" >> "$ROOT_DIR/results.md"
    echo '```text' >> "$ROOT_DIR/results.md"
    
    cd "$ROOT_DIR/$dir" || return
    uv run python "$script" >> "$ROOT_DIR/results.md" 2>&1
    cd "$ROOT_DIR" || return
    
    echo '```' >> "$ROOT_DIR/results.md"
    echo "" >> "$ROOT_DIR/results.md"
    echo "Finished $title!"
}

run_script "Q1: Text Preprocessing" "preprocessing" "nlp_preprocessing.py"
run_script "Q2: Word Frequency" "word_frequency" "word_frequency.py"
run_script "Q3: Extract Usernames" "extract_email_usernames" "extract_usernames.py"
run_script "Q4: POS Tagging & Similarity" "pos_and_similarity" "pos_similarity.py"
run_script "Q5: Dependency Analysis" "dependency_analysis" "dep_analysis.py"
run_script "Q6: TF-IDF Matrix" "tfidf_matrix" "tfidf_demo.py"
run_script "Q7: N-grams Extraction" "ngrams_extraction" "extract_ngrams.py"
run_script "Q8: Named Entity Recognition" "ner_extraction" "ner_headlines.py"
run_script "Q9: LDA Topic Modeling" "topic_modeling" "lda_topics.py"
run_script "Q10: IMDB Classification Baseline" "imdb_classification" "imdb_sentiment.py"
run_script "Q11: IMDB Classification TextBlob" "imdb_classification/advanced_nlp" "imdb_simpletransformers.py"
run_script "Q12: Character-based RNN Gen" "advanced_nlp" "char_rnn.py"

echo "All tasks executed! Results saved to results.md"
