# check_overfitting.py - Diagnostic script to detect overfitting
import torch
import numpy as np
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from torch.utils.data import DataLoader
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import nltk
from nltk.corpus import twitter_samples
import re

# Import the dataset class from training script
import sys
sys.path.append('.')
from train_huggingface import SentimentDataset, eval_model

# Set device
device = torch.device("mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu")

print("=" * 70)
print("OVERFITTING DIAGNOSTIC - Hugging Face Model")
print("=" * 70)

# Load data (same as training)
nltk.download('twitter_samples', quiet=True)
positive_tweets = twitter_samples.strings('positive_tweets.json')
negative_tweets = twitter_samples.strings('negative_tweets.json')
texts = positive_tweets + negative_tweets
labels = [1] * len(positive_tweets) + [0] * len(negative_tweets)

# Same preprocessing
def clean_tweet_light(text):
    text = re.sub(r'http\S+|www.\S+', '', text)
    text = ' '.join(text.split())
    return text

texts_clean = [clean_tweet_light(t) for t in texts]

# Same split as training (must match exactly!)
X_temp, X_test, y_temp, y_test = train_test_split(
    texts_clean, labels, test_size=0.2, random_state=42, stratify=labels
)
X_train, X_val, y_train, y_val = train_test_split(
    X_temp, y_temp, test_size=0.1, random_state=42, stratify=y_temp
)

print(f"\n📊 Dataset Split:")
print(f"  Train:  {len(X_train)} samples")
print(f"  Val:     {len(X_val)} samples")
print(f"  Test:    {len(X_test)} samples")

# Check class balance
print(f"\n📈 Class Balance:")
print(f"  Train - Positive: {sum(y_train)}/{len(y_train)} ({sum(y_train)/len(y_train)*100:.1f}%)")
print(f"  Val   - Positive: {sum(y_val)}/{len(y_val)} ({sum(y_val)/len(y_val)*100:.1f}%)")
print(f"  Test  - Positive: {sum(y_test)}/{len(y_test)} ({sum(y_test)/len(y_test)*100:.1f}%)")

# Load model
model_path = 'models/huggingface_sentiment'
print(f"\n🔍 Loading model from: {model_path}")

try:
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForSequenceClassification.from_pretrained(model_path)
    model = model.to(device)
    model.eval()
    
    print(f"✓ Model loaded successfully")
    print(f"  Label mapping: {model.config.id2label}")
    
except Exception as e:
    print(f"✗ Error loading model: {e}")
    exit(1)

# Create loaders
train_dataset = SentimentDataset(X_train, y_train, tokenizer)
val_dataset = SentimentDataset(X_val, y_val, tokenizer)
test_dataset = SentimentDataset(X_test, y_test, tokenizer)

train_loader = DataLoader(train_dataset, batch_size=32, shuffle=False)
val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)
test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)

# Evaluate on all splits
print(f"\n{'='*70}")
print("PERFORMANCE METRICS")
print(f"{'='*70}")

train_acc, train_loss, train_preds, train_labels = eval_model(model, train_loader, device)
val_acc, val_loss, val_preds, val_labels = eval_model(model, val_loader, device)
test_acc, test_loss, test_preds, test_labels = eval_model(model, test_loader, device)

print(f"\n📊 Accuracy Comparison:")
print(f"  Train:  {train_acc:.4f} ({train_acc*100:.2f}%)")
print(f"  Val:    {val_acc:.4f} ({val_acc*100:.2f}%)")
print(f"  Test:   {test_acc:.4f} ({test_acc*100:.2f}%)")
print(f"  Gap (Train-Test): {train_acc - test_acc:.4f}")

print(f"\n📉 Loss Comparison:")
print(f"  Train:  {train_loss:.4f}")
print(f"  Val:    {val_loss:.4f}")
print(f"  Test:   {test_loss:.4f}")
print(f"  Gap (Test-Train): {test_loss - train_loss:.4f}")

# Check for overfitting
print(f"\n{'='*70}")
print("OVERFITTING ANALYSIS")
print(f"{'='*70}")

overfitting_detected = False

if train_acc - test_acc > 0.10:
    print(f"\n🚨 CRITICAL: Very large train-test gap ({train_acc - test_acc:.4f}) - SEVERE OVERFITTING!")
    overfitting_detected = True
elif train_acc - test_acc > 0.05:
    print(f"\n⚠️  WARNING: Large train-test gap ({train_acc - test_acc:.4f}) - OVERFITTING detected!")
    overfitting_detected = True
else:
    print(f"\n✅ Train-test gap is reasonable ({train_acc - test_acc:.4f} < 0.05)")

if test_loss > train_loss * 1.5:
    print(f"⚠️  WARNING: Test loss ({test_loss:.4f}) is much higher than train loss ({train_loss:.4f})")
    overfitting_detected = True

# Check prediction distribution
print(f"\n{'='*70}")
print("PREDICTION DISTRIBUTION ANALYSIS")
print(f"{'='*70}")

train_pos_pred = sum(train_preds)
train_neg_pred = len(train_preds) - train_pos_pred
val_pos_pred = sum(val_preds)
val_neg_pred = len(val_preds) - val_pos_pred
test_pos_pred = sum(test_preds)
test_neg_pred = len(test_preds) - test_pos_pred

print(f"\nTrain Predictions:")
print(f"  Positive: {train_pos_pred} ({train_pos_pred/len(train_preds)*100:.1f}%)")
print(f"  Negative: {train_neg_pred} ({train_neg_pred/len(train_preds)*100:.1f}%)")

print(f"\nVal Predictions:")
print(f"  Positive: {val_pos_pred} ({val_pos_pred/len(val_preds)*100:.1f}%)")
print(f"  Negative: {val_neg_pred} ({val_neg_pred/len(val_preds)*100:.1f}%)")

print(f"\nTest Predictions:")
print(f"  Positive: {test_pos_pred} ({test_pos_pred/len(test_preds)*100:.1f}%)")
print(f"  Negative: {test_neg_pred} ({test_neg_pred/len(test_preds)*100:.1f}%)")

# Check if model is predicting only one class
if test_pos_pred == len(test_preds) or test_neg_pred == len(test_preds):
    print(f"\n🚨 CRITICAL: Model is predicting only ONE class! This is a bug!")
    print(f"   Model is predicting: {'Positive' if test_pos_pred == len(test_preds) else 'Negative'} for ALL samples")
    overfitting_detected = True
elif test_pos_pred / len(test_preds) > 0.95 or test_neg_pred / len(test_preds) > 0.95:
    print(f"\n⚠️  WARNING: Model is heavily biased toward one class!")
    print(f"   {test_pos_pred/len(test_preds)*100:.1f}% predictions are positive")

# Test on specific examples
print(f"\n{'='*70}")
print("SAMPLE PREDICTION TEST")
print(f"{'='*70}")

test_sentences = [
    ("I love this product! It's amazing!", 1),
    ("This is terrible. I hate it.", 0),
    ("Worst purchase ever. Very disappointed.", 0),
    ("Absolutely fantastic experience!", 1),
    ("I'm so angry and frustrated.", 0),
]

print(f"\nTesting on specific examples:")
for text, expected_label in test_sentences:
    inputs = tokenizer(text, return_tensors="pt", truncation=True, padding=True, max_length=128)
    inputs = {k: v.to(device) for k, v in inputs.items()}
    
    with torch.no_grad():
        outputs = model(**inputs)
        probs = torch.nn.functional.softmax(outputs.logits, dim=-1)
        pred = torch.argmax(probs, dim=-1).item()
        confidence = probs[0][pred].item()
    
    predicted_label = model.config.id2label[pred]
    expected_label_name = "Positive" if expected_label == 1 else "Negative"
    is_correct = (pred == expected_label)
    
    status = "✓" if is_correct else "✗"
    print(f"  {status} '{text[:40]}...'")
    print(f"     Expected: {expected_label_name}, Got: {predicted_label} ({confidence:.3f})")

# Confusion matrices
print(f"\n{'='*70}")
print("CONFUSION MATRICES")
print(f"{'='*70}")

cm_train = confusion_matrix(train_labels, train_preds)
cm_val = confusion_matrix(val_labels, val_preds)
cm_test = confusion_matrix(test_labels, test_preds)

print(f"\nTrain Confusion Matrix:")
print(cm_train)
print(f"\nVal Confusion Matrix:")
print(cm_val)
print(f"\nTest Confusion Matrix:")
print(cm_test)

# Summary
print(f"\n{'='*70}")
print("SUMMARY")
print(f"{'='*70}")

if overfitting_detected:
    print("\n🚨 OVERFITTING DETECTED!")
    print("\nRecommendations:")
    print("  1. Retrain with regularization (dropout, weight decay)")
    print("  2. Add early stopping")
    print("  3. Reduce learning rate")
    print("  4. Increase validation set size")
    print("  5. Check for data leakage")
else:
    print("\n✅ No significant overfitting detected")
    print("   Model performance looks healthy!")

print(f"\n{'='*70}")

