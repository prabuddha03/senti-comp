# predict.py
"""
Unified inference script for all three sentiment analysis models.
Usage: python predict.py "Your text here"
"""
import sys
import os
import pickle
import re
import warnings
warnings.filterwarnings('ignore')

import nltk
from nltk.tokenize import TweetTokenizer
from nltk.corpus import stopwords

import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences

class SentimentAnalyzer:
    """Unified sentiment analyzer for all three models"""
    
    def __init__(self):
        self.models = {}
        self.load_models()
        
        # Download NLTK data if needed
        try:
            nltk.data.find('corpora/stopwords')
        except LookupError:
            nltk.download('stopwords', quiet=True)
        
        self.tknzr = TweetTokenizer(reduce_len=True)
        self.stop_words = set(stopwords.words('english'))
    
    def clean_tweet(self, text):
        """Cleaning for Naive Bayes and LSTM"""
        text = text.lower()
        text = re.sub(r'http\S+|www.\S+', '', text)
        text = re.sub(r'@\w+', '', text)
        text = text.replace('#', '')
        text = re.sub(r'[^a-z\'\s]', ' ', text)
        tokens = self.tknzr.tokenize(text)
        tokens = [t for t in tokens if t not in self.stop_words and len(t) > 1]
        return ' '.join(tokens)
    
    def clean_tweet_light(self, text):
        """Light cleaning for Hugging Face"""
        text = re.sub(r'http\S+|www.\S+', '', text)
        text = ' '.join(text.split())
        return text
    
    def load_models(self):
        """Load all available models"""
        
        # Load Naive Bayes
        nb_path = 'models/naive_bayes.pkl'
        if os.path.exists(nb_path):
            with open(nb_path, 'rb') as f:
                nb_data = pickle.load(f)
            self.models['Naive Bayes'] = {
                'model': nb_data['model'],
                'vectorizer': nb_data['vectorizer'],
                'type': 'naive_bayes'
            }
            print("✓ Naive Bayes model loaded")
        else:
            print("✗ Naive Bayes model not found")
        
        # Load LSTM
        lstm_model_path = 'models/lstm_sentiment.keras'
        lstm_tokenizer_path = 'models/tokenizer.pkl'
        
        if os.path.exists(lstm_model_path) and os.path.exists(lstm_tokenizer_path):
            lstm_model = load_model(lstm_model_path)
            with open(lstm_tokenizer_path, 'rb') as f:
                lstm_meta = pickle.load(f)
            
            self.models['LSTM'] = {
                'model': lstm_model,
                'tokenizer': lstm_meta['tokenizer'],
                'maxlen': lstm_meta['maxlen'],
                'type': 'lstm'
            }
            print("✓ LSTM model loaded")
        else:
            print("✗ LSTM model not found")
        
        # Load Hugging Face
        hf_model_path = 'models/huggingface_sentiment'
        
        if os.path.exists(hf_model_path) and os.path.exists(os.path.join(hf_model_path, 'config.json')):
            hf_tokenizer = AutoTokenizer.from_pretrained(hf_model_path)
            hf_model = AutoModelForSequenceClassification.from_pretrained(hf_model_path)
            hf_model.eval()
            
            self.models['Hugging Face'] = {
                'model': hf_model,
                'tokenizer': hf_tokenizer,
                'type': 'huggingface'
            }
            print("✓ Hugging Face model loaded")
        else:
            print("✗ Hugging Face model not found")
        
        if not self.models:
            print("\n❌ No models found! Please train at least one model first.")
            sys.exit(1)
    
    def predict(self, text):
        """Make predictions with all available models"""
        results = {}
        
        for model_name, model_data in self.models.items():
            
            if model_data['type'] == 'naive_bayes':
                cleaned = self.clean_tweet(text)
                features = model_data['vectorizer'].transform([cleaned])
                pred = model_data['model'].predict(features)[0]
                proba = model_data['model'].predict_proba(features)[0]
                
                sentiment = "Positive" if pred == 1 else "Negative"
                confidence = float(proba[pred])
                
                results[model_name] = {
                    'sentiment': sentiment,
                    'confidence': confidence,
                    'probabilities': {'negative': float(proba[0]), 'positive': float(proba[1])}
                }
            
            elif model_data['type'] == 'lstm':
                cleaned = self.clean_tweet(text)
                seq = model_data['tokenizer'].texts_to_sequences([cleaned])
                padded = pad_sequences(seq, maxlen=model_data['maxlen'], padding='post', truncating='post')
                prob = float(model_data['model'].predict(padded, verbose=0)[0][0])
                
                sentiment = "Positive" if prob >= 0.5 else "Negative"
                confidence = prob if prob >= 0.5 else 1 - prob
                
                results[model_name] = {
                    'sentiment': sentiment,
                    'confidence': confidence,
                    'probabilities': {'negative': 1 - prob, 'positive': prob}
                }
            
            elif model_data['type'] == 'huggingface':
                cleaned = self.clean_tweet_light(text)
                inputs = model_data['tokenizer'](cleaned, return_tensors="pt", truncation=True, padding=True, max_length=128)
                
                with torch.no_grad():
                    outputs = model_data['model'](**inputs)
                    probs = torch.nn.functional.softmax(outputs.logits, dim=-1)
                    pred = torch.argmax(probs, dim=-1).item()
                    confidence = probs[0][pred].item()
                
                sentiment = "Positive" if pred == 1 else "Negative"
                
                results[model_name] = {
                    'sentiment': sentiment,
                    'confidence': float(confidence),
                    'probabilities': {'negative': float(probs[0][0]), 'positive': float(probs[0][1])}
                }
        
        return results
    
    def predict_batch(self, texts):
        """Make predictions for a batch of texts"""
        return [self.predict(text) for text in texts]


def main():
    """Main function for command-line usage"""
    
    if len(sys.argv) < 2:
        print("Usage: python predict.py \"Your text here\"")
        print("\nExample:")
        print("  python predict.py \"I love this product!\"")
        sys.exit(1)
    
    text = ' '.join(sys.argv[1:])
    
    print("=" * 80)
    print("SENTIMENT ANALYSIS - ALL MODELS")
    print("=" * 80)
    print(f"\nInput Text: {text}")
    print("\n" + "-" * 80)
    print("Loading models...")
    print("-" * 80 + "\n")
    
    analyzer = SentimentAnalyzer()
    
    print("\n" + "-" * 80)
    print("Making predictions...")
    print("-" * 80 + "\n")
    
    results = analyzer.predict(text)
    
    # Display results
    print("RESULTS:")
    print("=" * 80)
    
    for model_name, result in results.items():
        print(f"\n{model_name}:")
        print(f"  Sentiment:   {result['sentiment']}")
        print(f"  Confidence:  {result['confidence']:.4f}")
        print(f"  Probabilities:")
        print(f"    Negative: {result['probabilities']['negative']:.4f}")
        print(f"    Positive: {result['probabilities']['positive']:.4f}")
    
    # Consensus
    print("\n" + "=" * 80)
    sentiments = [r['sentiment'] for r in results.values()]
    if sentiments.count('Positive') > sentiments.count('Negative'):
        consensus = "Positive"
    elif sentiments.count('Negative') > sentiments.count('Positive'):
        consensus = "Negative"
    else:
        consensus = "Mixed"
    
    print(f"Consensus: {consensus}")
    print("=" * 80 + "\n")


if __name__ == "__main__":
    main()

