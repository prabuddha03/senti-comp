# train_naive_bayes.py
import os
import random
import pickle
import numpy as np
import matplotlib.pyplot as plt
import time

import nltk
from nltk.corpus import twitter_samples
from nltk.corpus import stopwords
from nltk.tokenize import TweetTokenizer
import re

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, precision_recall_fscore_support

# ---------------------------
# Download NLTK data if needed
# ---------------------------
nltk.download('twitter_samples', quiet=True)
nltk.download('stopwords', quiet=True)

# ---------------------------
# Load data from nltk twitter_samples
# ---------------------------
positive_tweets = twitter_samples.strings('positive_tweets.json')
negative_tweets = twitter_samples.strings('negative_tweets.json')

# Labels: positive = 1, negative = 0
texts = positive_tweets + negative_tweets
labels = [1] * len(positive_tweets) + [0] * len(negative_tweets)

# Shuffle
combined = list(zip(texts, labels))
random.seed(42)
random.shuffle(combined)
texts, labels = zip(*combined)
texts = list(texts)
labels = np.array(labels)

print(f"Total samples: {len(texts)}")
print(f"Positive: {sum(labels)}, Negative: {len(labels) - sum(labels)}")

# ---------------------------
# Simple preprocessing function
# ---------------------------
tknzr = TweetTokenizer(reduce_len=True)
stop_words = set(stopwords.words('english'))

def clean_tweet(text):
    # Lowercase
    text = text.lower()
    # remove URLs
    text = re.sub(r'http\S+|www.\S+', '', text)
    # remove mentions and hashtags (keep the text without #)
    text = re.sub(r'@\w+', '', text)
    text = text.replace('#', '')
    # remove punctuation (except apostrophes), numbers
    text = re.sub(r'[^a-z\'\s]', ' ', text)
    # tokenize
    tokens = tknzr.tokenize(text)
    tokens = [t for t in tokens if t not in stop_words and len(t) > 1]
    return ' '.join(tokens)

print("Cleaning tweets (this may take a moment)...")
texts_clean = [clean_tweet(t) for t in texts]

# ---------------------------
# Train / test split
# ---------------------------
X_train, X_test, y_train, y_test = train_test_split(
    texts_clean, labels, test_size=0.2, random_state=42, stratify=labels
)

print(f"Training samples: {len(X_train)}")
print(f"Test samples: {len(X_test)}")

# ---------------------------
# Feature extraction with TF-IDF
# ---------------------------
print("\nExtracting TF-IDF features...")
vectorizer = TfidfVectorizer(max_features=10000, ngram_range=(1, 2))
X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)

print(f"TF-IDF feature dimension: {X_train_tfidf.shape[1]}")

# ---------------------------
# Train Naive Bayes classifier
# ---------------------------
print("\nTraining Naive Bayes classifier...")
start_time = time.time()

model = MultinomialNB(alpha=1.0)
model.fit(X_train_tfidf, y_train)

training_time = time.time() - start_time
print(f"Training completed in {training_time:.2f} seconds")

# ---------------------------
# Evaluate on test set
# ---------------------------
print("\nEvaluating on test set...")
y_pred = model.predict(X_test_tfidf)
y_pred_proba = model.predict_proba(X_test_tfidf)

acc = accuracy_score(y_test, y_pred)
precision, recall, f1, _ = precision_recall_fscore_support(y_test, y_pred, average='binary')

print(f"\nTest Accuracy: {acc:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall: {recall:.4f}")
print(f"F1-Score: {f1:.4f}")
print(f"Training Time: {training_time:.2f} seconds")
print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=['negative', 'positive']))

# ---------------------------
# Save model and vectorizer
# ---------------------------
os.makedirs('models', exist_ok=True)

model_data = {
    'model': model,
    'vectorizer': vectorizer,
    'accuracy': acc,
    'precision': precision,
    'recall': recall,
    'f1_score': f1,
    'training_time': training_time
}

with open(os.path.join('models', 'naive_bayes.pkl'), 'wb') as f:
    pickle.dump(model_data, f)

print("\nModel saved to models/naive_bayes.pkl")

# ---------------------------
# Plot confusion matrix
# ---------------------------
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(6, 5))
plt.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
plt.title('Naive Bayes - Confusion Matrix')
plt.colorbar()
plt.xticks([0, 1], ['Negative', 'Positive'])
plt.yticks([0, 1], ['Negative', 'Positive'])

# Add text annotations
for i in range(2):
    for j in range(2):
        plt.text(j, i, cm[i, j], ha='center', va='center', 
                color='white' if cm[i, j] > cm.max()/2 else 'black')

plt.xlabel('Predicted Label')
plt.ylabel('True Label')
plt.tight_layout()
plt.savefig('models/naive_bayes_confusion_matrix.png', dpi=150)
print("Confusion matrix saved to models/naive_bayes_confusion_matrix.png")

# ---------------------------
# Feature importance (top positive and negative words)
# ---------------------------
feature_names = vectorizer.get_feature_names_out()
log_prob_positive = model.feature_log_prob_[1]
log_prob_negative = model.feature_log_prob_[0]

# Get top features for positive sentiment
top_positive_idx = np.argsort(log_prob_positive)[-20:][::-1]
top_positive_words = [(feature_names[i], log_prob_positive[i]) for i in top_positive_idx]

# Get top features for negative sentiment
top_negative_idx = np.argsort(log_prob_negative)[-20:][::-1]
top_negative_words = [(feature_names[i], log_prob_negative[i]) for i in top_negative_idx]

print("\n=== Top 20 Positive Features ===")
for word, score in top_positive_words:
    print(f"{word:20s} {score:.4f}")

print("\n=== Top 20 Negative Features ===")
for word, score in top_negative_words:
    print(f"{word:20s} {score:.4f}")

# ---------------------------
# Test on sample sentences
# ---------------------------
print("\n=== Sample Predictions ===")
test_sentences = [
    "I love this product! It's amazing!",
    "This is terrible. I hate it.",
    "Not sure if I like it or not.",
    "Absolutely fantastic experience!",
    "Worst purchase ever. Very disappointed."
]

for sentence in test_sentences:
    cleaned = clean_tweet(sentence)
    features = vectorizer.transform([cleaned])
    pred = model.predict(features)[0]
    proba = model.predict_proba(features)[0]
    sentiment = "Positive" if pred == 1 else "Negative"
    confidence = proba[pred]
    print(f"\nText: {sentence}")
    print(f"Prediction: {sentiment} (confidence: {confidence:.3f})")

print("\n✅ Naive Bayes training complete!")

