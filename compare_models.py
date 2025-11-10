# compare_models.py
"""
Comprehensive comparison script for all three sentiment analysis models:
1. Naive Bayes
2. LSTM
3. Hugging Face (DistilBERT)
"""
import os
import pickle
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import time

import nltk
from nltk.corpus import twitter_samples
from nltk.tokenize import TweetTokenizer
import re

from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix, roc_curve, auc

import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences

# Set style
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")

print("=" * 80)
print("SENTIMENT ANALYSIS MODEL COMPARISON")
print("=" * 80)

# ---------------------------
# Load test data
# ---------------------------
print("\n[1/6] Loading test data...")
nltk.download('twitter_samples', quiet=True)
nltk.download('stopwords', quiet=True)

positive_tweets = twitter_samples.strings('positive_tweets.json')
negative_tweets = twitter_samples.strings('negative_tweets.json')

texts = positive_tweets + negative_tweets
labels = [1] * len(positive_tweets) + [0] * len(negative_tweets)

# Use same split as training
import random
random.seed(42)
combined = list(zip(texts, labels))
random.shuffle(combined)
texts, labels = zip(*combined)
texts = list(texts)
labels = np.array(labels)

# Get test set (20% split with same seed)
_, X_test_raw, _, y_test = train_test_split(texts, labels, test_size=0.2, random_state=42, stratify=labels)

print(f"Test samples: {len(X_test_raw)}")

# ---------------------------
# Helper functions
# ---------------------------
tknzr = TweetTokenizer(reduce_len=True)

def clean_tweet(text):
    """Cleaning for Naive Bayes and LSTM"""
    from nltk.corpus import stopwords
    stop_words = set(stopwords.words('english'))
    text = text.lower()
    text = re.sub(r'http\S+|www.\S+', '', text)
    text = re.sub(r'@\w+', '', text)
    text = text.replace('#', '')
    text = re.sub(r'[^a-z\'\s]', ' ', text)
    tokens = tknzr.tokenize(text)
    tokens = [t for t in tokens if t not in stop_words and len(t) > 1]
    return ' '.join(tokens)

def clean_tweet_light(text):
    """Light cleaning for Hugging Face"""
    text = re.sub(r'http\S+|www.\S+', '', text)
    text = ' '.join(text.split())
    return text

# ---------------------------
# Load Model 1: Naive Bayes
# ---------------------------
print("\n[2/6] Loading Naive Bayes model...")
nb_path = 'models/naive_bayes.pkl'
if os.path.exists(nb_path):
    with open(nb_path, 'rb') as f:
        nb_data = pickle.load(f)
    nb_model = nb_data['model']
    nb_vectorizer = nb_data['vectorizer']
    print("✓ Naive Bayes model loaded")
    nb_available = True
else:
    print("✗ Naive Bayes model not found. Run train_naive_bayes.py first.")
    nb_available = False

# ---------------------------
# Load Model 2: LSTM
# ---------------------------
print("\n[3/6] Loading LSTM model...")
lstm_model_path = 'models/lstm_sentiment.keras'
lstm_tokenizer_path = 'models/tokenizer.pkl'

if os.path.exists(lstm_model_path) and os.path.exists(lstm_tokenizer_path):
    lstm_model = load_model(lstm_model_path)
    with open(lstm_tokenizer_path, 'rb') as f:
        lstm_meta = pickle.load(f)
    lstm_tokenizer = lstm_meta['tokenizer']
    lstm_maxlen = lstm_meta['maxlen']
    print("✓ LSTM model loaded")
    lstm_available = True
else:
    print("✗ LSTM model not found. Run train.py first.")
    lstm_available = False

# ---------------------------
# Load Model 3: Hugging Face
# ---------------------------
print("\n[4/6] Loading Hugging Face model...")
hf_model_path = 'models/huggingface_sentiment'

if os.path.exists(hf_model_path) and os.path.exists(os.path.join(hf_model_path, 'config.json')):
    hf_tokenizer = AutoTokenizer.from_pretrained(hf_model_path)
    hf_model = AutoModelForSequenceClassification.from_pretrained(hf_model_path)
    hf_model.eval()
    print("✓ Hugging Face model loaded")
    hf_available = True
else:
    print("✗ Hugging Face model not found. Run train_huggingface.py first.")
    hf_available = False

if not (nb_available or lstm_available or hf_available):
    print("\n❌ No models available for comparison. Please train at least one model first.")
    exit(1)

# ---------------------------
# Make predictions
# ---------------------------
print("\n[5/6] Generating predictions...")
results = {}

# Naive Bayes predictions
if nb_available:
    print("  → Predicting with Naive Bayes...")
    start = time.time()
    X_test_clean = [clean_tweet(t) for t in X_test_raw]
    X_test_tfidf = nb_vectorizer.transform(X_test_clean)
    nb_pred = nb_model.predict(X_test_tfidf)
    nb_pred_proba = nb_model.predict_proba(X_test_tfidf)[:, 1]
    nb_time = time.time() - start
    
    results['Naive Bayes'] = {
        'predictions': nb_pred,
        'probabilities': nb_pred_proba,
        'inference_time': nb_time
    }
    print(f"    Time: {nb_time:.3f}s ({nb_time/len(X_test_raw)*1000:.2f}ms per sample)")

# LSTM predictions
if lstm_available:
    print("  → Predicting with LSTM...")
    start = time.time()
    X_test_clean = [clean_tweet(t) for t in X_test_raw]
    X_test_seq = lstm_tokenizer.texts_to_sequences(X_test_clean)
    X_test_padded = pad_sequences(X_test_seq, maxlen=lstm_maxlen, padding='post', truncating='post')
    lstm_pred_proba = lstm_model.predict(X_test_padded, verbose=0).flatten()
    lstm_pred = (lstm_pred_proba >= 0.5).astype(int)
    lstm_time = time.time() - start
    
    results['LSTM'] = {
        'predictions': lstm_pred,
        'probabilities': lstm_pred_proba,
        'inference_time': lstm_time
    }
    print(f"    Time: {lstm_time:.3f}s ({lstm_time/len(X_test_raw)*1000:.2f}ms per sample)")

# Hugging Face predictions
if hf_available:
    print("  → Predicting with Hugging Face...")
    start = time.time()
    X_test_clean = [clean_tweet_light(t) for t in X_test_raw]
    
    hf_pred = []
    hf_pred_proba = []
    
    # Batch prediction for efficiency
    batch_size = 32
    for i in range(0, len(X_test_clean), batch_size):
        batch = X_test_clean[i:i+batch_size]
        inputs = hf_tokenizer(batch, return_tensors="pt", truncation=True, padding=True, max_length=128)
        
        with torch.no_grad():
            outputs = hf_model(**inputs)
            probs = torch.nn.functional.softmax(outputs.logits, dim=-1)
            preds = torch.argmax(probs, dim=-1)
            
            hf_pred.extend(preds.cpu().numpy())
            hf_pred_proba.extend(probs[:, 1].cpu().numpy())
    
    hf_pred = np.array(hf_pred)
    hf_pred_proba = np.array(hf_pred_proba)
    hf_time = time.time() - start
    
    results['Hugging Face'] = {
        'predictions': hf_pred,
        'probabilities': hf_pred_proba,
        'inference_time': hf_time
    }
    print(f"    Time: {hf_time:.3f}s ({hf_time/len(X_test_raw)*1000:.2f}ms per sample)")

# ---------------------------
# Calculate metrics
# ---------------------------
print("\n[6/6] Computing metrics...")

metrics_data = []

for model_name, data in results.items():
    y_pred = data['predictions']
    y_proba = data['probabilities']
    
    acc = accuracy_score(y_test, y_pred)
    precision, recall, f1, _ = precision_recall_fscore_support(y_test, y_pred, average='binary')
    cm = confusion_matrix(y_test, y_pred)
    
    # ROC-AUC
    fpr, tpr, _ = roc_curve(y_test, y_proba)
    roc_auc = auc(fpr, tpr)
    
    metrics_data.append({
        'Model': model_name,
        'Accuracy': acc,
        'Precision': precision,
        'Recall': recall,
        'F1-Score': f1,
        'ROC-AUC': roc_auc,
        'Inference Time (s)': data['inference_time'],
        'Time per Sample (ms)': data['inference_time'] / len(X_test_raw) * 1000,
        'Confusion Matrix': cm
    })

# Create DataFrame
df_metrics = pd.DataFrame(metrics_data)

# ---------------------------
# Print comparison table
# ---------------------------
print("\n" + "=" * 80)
print("MODEL COMPARISON RESULTS")
print("=" * 80)

print("\n📊 Performance Metrics:")
print(df_metrics[['Model', 'Accuracy', 'Precision', 'Recall', 'F1-Score', 'ROC-AUC']].to_string(index=False))

print("\n⚡ Speed Metrics:")
print(df_metrics[['Model', 'Inference Time (s)', 'Time per Sample (ms)']].to_string(index=False))

# Save to CSV
os.makedirs('results', exist_ok=True)
df_metrics[['Model', 'Accuracy', 'Precision', 'Recall', 'F1-Score', 'ROC-AUC', 
            'Inference Time (s)', 'Time per Sample (ms)']].to_csv('results/model_comparison.csv', index=False)
print("\n💾 Results saved to results/model_comparison.csv")

# ---------------------------
# Visualizations
# ---------------------------
print("\n📈 Generating visualizations...")

# 1. Metrics comparison bar chart
fig, axes = plt.subplots(2, 2, figsize=(14, 10))

metrics_to_plot = ['Accuracy', 'Precision', 'Recall', 'F1-Score']
colors = ['#FF6B6B', '#4ECDC4', '#45B7D1', '#96CEB4']

for idx, metric in enumerate(metrics_to_plot):
    ax = axes[idx // 2, idx % 2]
    bars = ax.bar(df_metrics['Model'], df_metrics[metric], color=colors[idx], alpha=0.8)
    ax.set_ylabel(metric, fontsize=12, fontweight='bold')
    ax.set_ylim(0.7, 1.0)
    ax.grid(axis='y', alpha=0.3)
    
    # Add value labels on bars
    for bar in bars:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.4f}',
                ha='center', va='bottom', fontsize=10)

plt.suptitle('Model Performance Comparison', fontsize=16, fontweight='bold', y=1.00)
plt.tight_layout()
plt.savefig('results/metrics_comparison.png', dpi=150, bbox_inches='tight')
print("  ✓ Saved results/metrics_comparison.png")

# 2. Speed comparison
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

# Total inference time
bars1 = ax1.bar(df_metrics['Model'], df_metrics['Inference Time (s)'], color='#FF6B6B', alpha=0.8)
ax1.set_ylabel('Total Inference Time (seconds)', fontsize=12, fontweight='bold')
ax1.set_title('Total Inference Time', fontsize=13, fontweight='bold')
ax1.grid(axis='y', alpha=0.3)

for bar in bars1:
    height = bar.get_height()
    ax1.text(bar.get_x() + bar.get_width()/2., height,
            f'{height:.2f}s',
            ha='center', va='bottom', fontsize=10)

# Time per sample
bars2 = ax2.bar(df_metrics['Model'], df_metrics['Time per Sample (ms)'], color='#4ECDC4', alpha=0.8)
ax2.set_ylabel('Time per Sample (milliseconds)', fontsize=12, fontweight='bold')
ax2.set_title('Average Time per Sample', fontsize=13, fontweight='bold')
ax2.grid(axis='y', alpha=0.3)

for bar in bars2:
    height = bar.get_height()
    ax2.text(bar.get_x() + bar.get_width()/2., height,
            f'{height:.2f}ms',
            ha='center', va='bottom', fontsize=10)

plt.suptitle('Inference Speed Comparison', fontsize=16, fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig('results/speed_comparison.png', dpi=150, bbox_inches='tight')
print("  ✓ Saved results/speed_comparison.png")

# 3. Confusion matrices side by side
n_models = len(results)
fig, axes = plt.subplots(1, n_models, figsize=(5*n_models, 4))

if n_models == 1:
    axes = [axes]

for idx, (model_name, metric_row) in enumerate(zip(df_metrics['Model'], metrics_data)):
    cm = metric_row['Confusion Matrix']
    ax = axes[idx]
    
    im = ax.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
    ax.set_title(f'{model_name}\nAccuracy: {metric_row["Accuracy"]:.4f}', fontweight='bold')
    
    # Colorbar
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    
    # Ticks
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(['Negative', 'Positive'])
    ax.set_yticklabels(['Negative', 'Positive'])
    
    # Text annotations
    for i in range(2):
        for j in range(2):
            text_color = 'white' if cm[i, j] > cm.max()/2 else 'black'
            ax.text(j, i, cm[i, j], ha='center', va='center', 
                   color=text_color, fontsize=14, fontweight='bold')
    
    ax.set_xlabel('Predicted Label', fontweight='bold')
    ax.set_ylabel('True Label', fontweight='bold')

plt.suptitle('Confusion Matrices Comparison', fontsize=16, fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig('results/confusion_matrices_comparison.png', dpi=150, bbox_inches='tight')
print("  ✓ Saved results/confusion_matrices_comparison.png")

# 4. ROC curves
plt.figure(figsize=(10, 8))

for model_name, data in results.items():
    y_proba = data['probabilities']
    fpr, tpr, _ = roc_curve(y_test, y_proba)
    roc_auc = auc(fpr, tpr)
    
    plt.plot(fpr, tpr, linewidth=2, label=f'{model_name} (AUC = {roc_auc:.4f})')

plt.plot([0, 1], [0, 1], 'k--', linewidth=2, label='Random Classifier')
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('False Positive Rate', fontsize=12, fontweight='bold')
plt.ylabel('True Positive Rate', fontsize=12, fontweight='bold')
plt.title('ROC Curves Comparison', fontsize=16, fontweight='bold')
plt.legend(loc="lower right", fontsize=11)
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig('results/roc_curves_comparison.png', dpi=150, bbox_inches='tight')
print("  ✓ Saved results/roc_curves_comparison.png")

# 5. Radar chart for overall comparison
if len(results) >= 2:
    from math import pi
    
    categories = ['Accuracy', 'Precision', 'Recall', 'F1-Score', 'ROC-AUC']
    N = len(categories)
    
    angles = [n / float(N) * 2 * pi for n in range(N)]
    angles += angles[:1]
    
    fig, ax = plt.subplots(figsize=(10, 10), subplot_kw=dict(projection='polar'))
    
    colors_radar = ['#FF6B6B', '#4ECDC4', '#45B7D1']
    
    for idx, (model_name, metric_row) in enumerate(zip(df_metrics['Model'], metrics_data)):
        values = [metric_row[cat] for cat in categories]
        values += values[:1]
        
        ax.plot(angles, values, 'o-', linewidth=2, label=model_name, color=colors_radar[idx % len(colors_radar)])
        ax.fill(angles, values, alpha=0.15, color=colors_radar[idx % len(colors_radar)])
    
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(categories, size=12, fontweight='bold')
    ax.set_ylim(0.7, 1.0)
    ax.set_title('Overall Model Comparison (Radar Chart)', size=16, fontweight='bold', pad=20)
    ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.1), fontsize=11)
    ax.grid(True)
    
    plt.tight_layout()
    plt.savefig('results/radar_comparison.png', dpi=150, bbox_inches='tight')
    print("  ✓ Saved results/radar_comparison.png")

# ---------------------------
# Test on sample sentences
# ---------------------------
print("\n" + "=" * 80)
print("SAMPLE PREDICTIONS")
print("=" * 80)

test_sentences = [
    "I love this product! It's amazing!",
    "This is terrible. I hate it.",
    "Not sure if I like it or not.",
    "Absolutely fantastic experience!",
    "Worst purchase ever. Very disappointed.",
    "It's okay, nothing special.",
    "Best day of my life!",
    "I'm so angry and frustrated."
]

sample_results = []

for sentence in test_sentences:
    print(f"\n📝 Text: {sentence}")
    print("-" * 80)
    
    sentence_preds = {'text': sentence}
    
    # Naive Bayes
    if nb_available:
        cleaned = clean_tweet(sentence)
        features = nb_vectorizer.transform([cleaned])
        pred = nb_model.predict(features)[0]
        proba = nb_model.predict_proba(features)[0]
        sentiment = "Positive" if pred == 1 else "Negative"
        confidence = proba[pred]
        print(f"  Naive Bayes:    {sentiment:8s}  (confidence: {confidence:.3f})")
        sentence_preds['nb_sentiment'] = sentiment
        sentence_preds['nb_confidence'] = confidence
    
    # LSTM
    if lstm_available:
        cleaned = clean_tweet(sentence)
        seq = lstm_tokenizer.texts_to_sequences([cleaned])
        padded = pad_sequences(seq, maxlen=lstm_maxlen, padding='post', truncating='post')
        prob = float(lstm_model.predict(padded, verbose=0)[0][0])
        sentiment = "Positive" if prob >= 0.5 else "Negative"
        confidence = prob if prob >= 0.5 else 1 - prob
        print(f"  LSTM:           {sentiment:8s}  (confidence: {confidence:.3f})")
        sentence_preds['lstm_sentiment'] = sentiment
        sentence_preds['lstm_confidence'] = confidence
    
    # Hugging Face
    if hf_available:
        cleaned = clean_tweet_light(sentence)
        inputs = hf_tokenizer(cleaned, return_tensors="pt", truncation=True, padding=True, max_length=128)
        with torch.no_grad():
            outputs = hf_model(**inputs)
            probs = torch.nn.functional.softmax(outputs.logits, dim=-1)
            pred = torch.argmax(probs, dim=-1).item()
            confidence = probs[0][pred].item()
        sentiment = "Positive" if pred == 1 else "Negative"
        print(f"  Hugging Face:   {sentiment:8s}  (confidence: {confidence:.3f})")
        sentence_preds['hf_sentiment'] = sentiment
        sentence_preds['hf_confidence'] = confidence
    
    sample_results.append(sentence_preds)

# Save sample predictions
df_samples = pd.DataFrame(sample_results)
df_samples.to_csv('results/sample_predictions.csv', index=False)

print("\n" + "=" * 80)
print("✅ COMPARISON COMPLETE!")
print("=" * 80)
print("\n📁 Results saved in 'results/' directory:")
print("   - model_comparison.csv")
print("   - metrics_comparison.png")
print("   - speed_comparison.png")
print("   - confusion_matrices_comparison.png")
print("   - roc_curves_comparison.png")
if len(results) >= 2:
    print("   - radar_comparison.png")
print("   - sample_predictions.csv")
print("\n" + "=" * 80)

# ---------------------------
# Summary recommendations
# ---------------------------
print("\n🎯 RECOMMENDATIONS:")
print("-" * 80)

best_accuracy = df_metrics.loc[df_metrics['Accuracy'].idxmax()]
fastest = df_metrics.loc[df_metrics['Time per Sample (ms)'].idxmin()]
best_f1 = df_metrics.loc[df_metrics['F1-Score'].idxmax()]

print(f"🏆 Best Accuracy:    {best_accuracy['Model']} ({best_accuracy['Accuracy']:.4f})")
print(f"⚡ Fastest:          {fastest['Model']} ({fastest['Time per Sample (ms)']:.2f} ms/sample)")
print(f"🎯 Best F1-Score:    {best_f1['Model']} ({best_f1['F1-Score']:.4f})")

print("\n💡 Use Case Recommendations:")
print("   - For SPEED: Choose " + fastest['Model'])
print("   - For ACCURACY: Choose " + best_accuracy['Model'])
print("   - For BALANCE: Choose " + best_f1['Model'])

print("\n" + "=" * 80)

