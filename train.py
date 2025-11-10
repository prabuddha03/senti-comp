# train.py
import os
import random
import pickle
import numpy as np
import matplotlib.pyplot as plt

import nltk
from nltk.corpus import twitter_samples
from nltk.corpus import stopwords
from nltk.tokenize import TweetTokenizer
import re

from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from keras.models import Sequential
from keras.layers import Embedding, LSTM, Dense, Dropout, Bidirectional
from keras.callbacks import EarlyStopping, ModelCheckpoint


# ---------------------------
# Download NLTK data if needed
# ---------------------------
nltk.download('twitter_samples')
nltk.download('stopwords')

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
random.shuffle(combined)
texts, labels = zip(*combined)
texts = list(texts)
labels = np.array(labels)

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
# Tokenize & sequence
# ---------------------------
vocab_size = 15000
tokenizer = Tokenizer(num_words=vocab_size, oov_token="<OOV>")
tokenizer.fit_on_texts(texts_clean)
sequences = tokenizer.texts_to_sequences(texts_clean)

maxlen = 40
X = pad_sequences(sequences, maxlen=maxlen, padding='post', truncating='post')
y = labels

# Train / validation split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# ---------------------------
# Build model
# ---------------------------
embedding_dim = 100

model = Sequential([
    Embedding(input_dim=vocab_size, output_dim=embedding_dim, input_length=maxlen),
    Bidirectional(LSTM(64, return_sequences=False)),
    Dropout(0.4),
    Dense(32, activation='relu'),
    Dropout(0.3),
    Dense(1, activation='sigmoid')
])

model.compile(loss='binary_crossentropy', optimizer='adam', metrics=['accuracy'])
model.summary()

# ---------------------------
# Train
# ---------------------------
epochs = 10
batch_size = 64

os.makedirs('models', exist_ok=True)
checkpoint_path = os.path.join('models', 'best_lstm.keras')
checkpoint = ModelCheckpoint(
    checkpoint_path, monitor='val_accuracy',
    verbose=1, save_best_only=True, mode='max'
)

early = EarlyStopping(monitor='val_loss', patience=3, restore_best_weights=True)

history = model.fit(
    X_train, y_train,
    epochs=epochs,
    batch_size=batch_size,
    validation_split=0.1,
    callbacks=[checkpoint, early],
    verbose=1
)

# Save final model (best will be saved at checkpoint path)
model.save(os.path.join('models', 'lstm_sentiment.keras'))

# Save tokenizer and metadata
metadata = {
    'tokenizer': tokenizer,
    'vocab_size': vocab_size,
    'maxlen': maxlen
}

with open(os.path.join('models', 'tokenizer.pkl'), 'wb') as f:
    pickle.dump(metadata, f)

# ---------------------------
# Evaluate on test set
# ---------------------------
print("Evaluating on test set...")
model = model  # model already loaded in memory; if you want to re-load checkpoint, use load_model()

y_pred_prob = model.predict(X_test)
y_pred = (y_pred_prob.flatten() >= 0.5).astype(int)

acc = accuracy_score(y_test, y_pred)
print(f"Test Accuracy: {acc:.4f}")
print("Classification Report:")
print(classification_report(y_test, y_pred, target_names=['negative', 'positive']))

# Confusion matrix plot
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(5,4))
plt.imshow(cm, interpolation='nearest')
plt.title('Confusion matrix')
plt.colorbar()
plt.xticks([0,1], ['neg','pos'])
plt.yticks([0,1], ['neg','pos'])
for i in range(2):
    for j in range(2):
        plt.text(j, i, cm[i,j], ha='center', va='center', color='white')
plt.xlabel('Predicted')
plt.ylabel('True')
plt.tight_layout()
plt.savefig('models/confusion_matrix.png')
print("Saved model and tokenizer to models/")

# Optionally show training curves
plt.figure(figsize=(8,4))
plt.plot(history.history['loss'], label='train_loss')
plt.plot(history.history['val_loss'], label='val_loss')
plt.legend()
plt.title('Loss')
plt.savefig('models/loss_curve.png')

plt.figure(figsize=(8,4))
plt.plot(history.history['accuracy'], label='train_acc')
plt.plot(history.history['val_accuracy'], label='val_acc')
plt.legend()
plt.title('Accuracy')
plt.savefig('models/acc_curve.png')

print("Plots saved to models/")