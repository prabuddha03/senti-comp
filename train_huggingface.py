# train_huggingface.py
import os
import random
import pickle
import numpy as np
import time
import json

import nltk
from nltk.corpus import twitter_samples
import re

from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, precision_recall_fscore_support

import torch
from torch.utils.data import DataLoader, Dataset
from torch.optim import AdamW
from transformers import (
    AutoTokenizer, 
    AutoModelForSequenceClassification,
    get_linear_schedule_with_warmup
)
from tqdm import tqdm
import matplotlib.pyplot as plt

# Set device
device = torch.device("mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# ---------------------------
# Download NLTK data if needed
# ---------------------------
nltk.download('twitter_samples', quiet=True)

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
labels = list(labels)

print(f"Total samples: {len(texts)}")
print(f"Positive: {sum(labels)}, Negative: {len(labels) - sum(labels)}")

# ---------------------------
# Basic preprocessing (lighter for transformers)
# ---------------------------
def clean_tweet_light(text):
    """Light preprocessing for transformer models - they handle most complexity"""
    # Remove URLs
    text = re.sub(r'http\S+|www.\S+', '', text)
    # Remove excessive whitespace
    text = ' '.join(text.split())
    return text

print("Preprocessing tweets...")
texts_clean = [clean_tweet_light(t) for t in texts]

# ---------------------------
# Train / validation / test split
# ---------------------------
# First split: 80% train+val, 20% test
X_temp, X_test, y_temp, y_test = train_test_split(
    texts_clean, labels, test_size=0.2, random_state=42, stratify=labels
)

# Second split: 85% train, 15% val from the temp set (increased val set for better validation)
X_train, X_val, y_train, y_val = train_test_split(
    X_temp, y_temp, test_size=0.15, random_state=42, stratify=y_temp
)

print(f"Training samples: {len(X_train)}")
print(f"Validation samples: {len(X_val)}")
print(f"Test samples: {len(X_test)}")

# ---------------------------
# Create Dataset class
# ---------------------------
class SentimentDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_length=128):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length
    
    def __len__(self):
        return len(self.texts)
    
    def __getitem__(self, idx):
        text = self.texts[idx]
        label = self.labels[idx]
        
        encoding = self.tokenizer(
            text,
            add_special_tokens=True,
            max_length=self.max_length,
            padding='max_length',
            truncation=True,
            return_tensors='pt'
        )
        
        return {
            'input_ids': encoding['input_ids'].flatten(),
            'attention_mask': encoding['attention_mask'].flatten(),
            'labels': torch.tensor(label, dtype=torch.long)
        }

# ---------------------------
# Load tokenizer and model with regularization
# ---------------------------
model_name = "distilbert-base-uncased"
print(f"\nLoading tokenizer and model: {model_name}")

tokenizer = AutoTokenizer.from_pretrained(model_name)

# Load model with custom config to add dropout for regularization
from transformers import AutoConfig
config = AutoConfig.from_pretrained(model_name)
config.num_labels = 2
config.hidden_dropout_prob = 0.3  # Add dropout to hidden layers
config.attention_probs_dropout_prob = 0.2  # Add dropout to attention
config.id2label = {0: "negative", 1: "positive"}
config.label2id = {"negative": 0, "positive": 1}

model = AutoModelForSequenceClassification.from_pretrained(
    model_name,
    config=config  # Use config with dropout and label mappings
)

print(f"✓ Model loaded with dropout (hidden: 0.3, attention: 0.2)")

model = model.to(device)

# ---------------------------
# Create data loaders
# ---------------------------
train_dataset = SentimentDataset(X_train, y_train, tokenizer)
val_dataset = SentimentDataset(X_val, y_val, tokenizer)
test_dataset = SentimentDataset(X_test, y_test, tokenizer)

train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)
test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)

# ---------------------------
# Training setup with regularization
# ---------------------------
epochs = 5  # More epochs but with early stopping
optimizer = AdamW(model.parameters(), lr=1e-5, weight_decay=0.01)  # Reduced LR + weight decay

# Calculate total training steps
total_steps = len(train_loader) * epochs

# Create learning rate scheduler
scheduler = get_linear_schedule_with_warmup(
    optimizer,
    num_warmup_steps=500,
    num_training_steps=total_steps
)

# ---------------------------
# Training function
# ---------------------------
def train_epoch(model, data_loader, optimizer, scheduler, device):
    model.train()
    total_loss = 0
    correct_predictions = 0
    
    progress_bar = tqdm(data_loader, desc='Training')
    
    for batch in progress_bar:
        input_ids = batch['input_ids'].to(device)
        attention_mask = batch['attention_mask'].to(device)
        labels = batch['labels'].to(device)
        
        optimizer.zero_grad()
        
        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels
        )
        
        loss = outputs.loss
        logits = outputs.logits
        
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        scheduler.step()
        
        total_loss += loss.item()
        
        preds = torch.argmax(logits, dim=1)
        correct_predictions += torch.sum(preds == labels)
        
        progress_bar.set_postfix({'loss': loss.item()})
    
    return correct_predictions.float() / len(data_loader.dataset), total_loss / len(data_loader)

# ---------------------------
# Evaluation function
# ---------------------------
def eval_model(model, data_loader, device):
    model.eval()
    total_loss = 0
    correct_predictions = 0
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        for batch in tqdm(data_loader, desc='Evaluating'):
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = batch['labels'].to(device)
            
            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=labels
            )
            
            loss = outputs.loss
            logits = outputs.logits
            
            total_loss += loss.item()
            
            preds = torch.argmax(logits, dim=1)
            correct_predictions += torch.sum(preds == labels)
            
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
    
    accuracy = correct_predictions.float() / len(data_loader.dataset)
    avg_loss = total_loss / len(data_loader)
    
    return accuracy, avg_loss, all_preds, all_labels

# ---------------------------
# Training loop
# ---------------------------
print("\nStarting training...")
start_time = time.time()

best_val_acc = 0
patience = 2  # Early stopping patience
patience_counter = 0
history = {
    'train_acc': [],
    'train_loss': [],
    'val_acc': [],
    'val_loss': []
}

output_dir = 'models/huggingface_sentiment'
os.makedirs(output_dir, exist_ok=True)

print(f"\nTraining with early stopping (patience={patience}) and regularization")
print("=" * 70)

for epoch in range(epochs):
    print(f'\nEpoch {epoch + 1}/{epochs}')
    print('-' * 50)
    
    train_acc, train_loss = train_epoch(model, train_loader, optimizer, scheduler, device)
    print(f'Train loss: {train_loss:.4f}, Train accuracy: {train_acc:.4f}')
    
    val_acc, val_loss, _, _ = eval_model(model, val_loader, device)
    print(f'Val loss: {val_loss:.4f}, Val accuracy: {val_acc:.4f}')
    
    history['train_acc'].append(float(train_acc))
    history['train_loss'].append(train_loss)
    history['val_acc'].append(float(val_acc))
    history['val_loss'].append(val_loss)
    
    # Early stopping: save best model and check for improvement
    if val_acc > best_val_acc:
        best_val_acc = val_acc
        patience_counter = 0
        model.save_pretrained(output_dir)
        tokenizer.save_pretrained(output_dir)
        print(f'✓ Saved best model (val_acc: {val_acc:.4f})')
    else:
        patience_counter += 1
        print(f'  No improvement. Patience: {patience_counter}/{patience}')
        if patience_counter >= patience:
            print(f'\n⏹️  Early stopping triggered at epoch {epoch+1}')
            print(f'   Best validation accuracy: {best_val_acc:.4f}')
            break
    
    # Check for overfitting warning
    if len(history['train_acc']) > 0 and len(history['val_acc']) > 0:
        train_val_gap = history['train_acc'][-1] - history['val_acc'][-1]
        if train_val_gap > 0.05:
            print(f'⚠️  Warning: Train-Val gap is {train_val_gap:.4f} (>0.05) - possible overfitting')

training_time = time.time() - start_time
print(f"\nTraining completed in {training_time/60:.2f} minutes")

# ---------------------------
# Load best model and evaluate on test set
# ---------------------------
print("\nEvaluating on test set...")
model = AutoModelForSequenceClassification.from_pretrained(output_dir)
model = model.to(device)

test_acc, test_loss, y_pred, y_test_list = eval_model(model, test_loader, device)

y_pred = np.array(y_pred)
y_test_array = np.array(y_test_list)

acc = accuracy_score(y_test_array, y_pred)
precision, recall, f1, _ = precision_recall_fscore_support(y_test_array, y_pred, average='binary')

print(f"\n=== Test Set Results ===")
print(f"Test Accuracy: {acc:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall: {recall:.4f}")
print(f"F1-Score: {f1:.4f}")
print(f"Training Time: {training_time/60:.2f} minutes")
print("\nClassification Report:")
print(classification_report(y_test_array, y_pred, target_names=['negative', 'positive']))

# ---------------------------
# Save metrics
# ---------------------------
metrics = {
    'accuracy': float(acc),
    'precision': float(precision),
    'recall': float(recall),
    'f1_score': float(f1),
    'training_time': training_time,
    'model_name': model_name,
    'num_train_samples': len(X_train),
    'num_test_samples': len(X_test)
}

with open(os.path.join(output_dir, 'metrics.json'), 'w') as f:
    json.dump(metrics, f, indent=2)

print(f"Model saved to {output_dir}")

# ---------------------------
# Plot confusion matrix
# ---------------------------
cm = confusion_matrix(y_test_array, y_pred)
plt.figure(figsize=(6, 5))
plt.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
plt.title('Hugging Face (DistilBERT) - Confusion Matrix')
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
plt.savefig(os.path.join(output_dir, 'confusion_matrix.png'), dpi=150)
print(f"Confusion matrix saved to {output_dir}/confusion_matrix.png")

# ---------------------------
# Plot training history
# ---------------------------
plt.figure(figsize=(12, 4))

plt.subplot(1, 2, 1)
plt.plot(history['train_loss'], label='Train Loss')
plt.plot(history['val_loss'], label='Val Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.title('Training and Validation Loss')
plt.legend()
plt.grid(True, alpha=0.3)

plt.subplot(1, 2, 2)
plt.plot(history['train_acc'], label='Train Acc')
plt.plot(history['val_acc'], label='Val Acc')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.title('Training and Validation Accuracy')
plt.legend()
plt.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(os.path.join(output_dir, 'training_curves.png'), dpi=150)
print(f"Training curves saved to {output_dir}/training_curves.png")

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

model.eval()
for sentence in test_sentences:
    inputs = tokenizer(sentence, return_tensors="pt", truncation=True, padding=True, max_length=128)
    inputs = {k: v.to(device) for k, v in inputs.items()}
    
    with torch.no_grad():
        outputs = model(**inputs)
        probs = torch.nn.functional.softmax(outputs.logits, dim=-1)
        pred = torch.argmax(probs, dim=-1).item()
        confidence = probs[0][pred].item()
    
    sentiment = "Positive" if pred == 1 else "Negative"
    print(f"\nText: {sentence}")
    print(f"Prediction: {sentiment} (confidence: {confidence:.3f})")

print("\n✅ Hugging Face model training complete!")
