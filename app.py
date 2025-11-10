# app.py - Comprehensive Sentiment Analysis App with All Three Models
import streamlit as st
import pickle
import numpy as np
import os
import re
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from PIL import Image
import warnings
warnings.filterwarnings('ignore')

import nltk
from nltk.tokenize import TweetTokenizer
from nltk.corpus import stopwords

import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences

st.set_page_config(
    page_title="Sentiment Analysis Comparison", 
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        font-weight: bold;
        text-align: center;
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 2rem;
    }
    .model-card {
        padding: 1.5rem;
        border-radius: 10px;
        background-color: #f0f2f6;
        margin: 1rem 0;
    }
    .metric-card {
        padding: 1rem;
        border-radius: 8px;
        text-align: center;
    }
</style>
""", unsafe_allow_html=True)

st.markdown('<h1 class="main-header">🧠 Sentiment Analysis Model Comparison</h1>', unsafe_allow_html=True)
st.markdown('<p style="text-align: center; font-size: 1.2rem; color: #666;">Compare Naive Bayes, LSTM, and Hugging Face models side-by-side</p>', unsafe_allow_html=True)

# Caching functions
@st.cache_resource
def load_all_models():
    """Load all available models"""
    models = {}
    
    # Download NLTK data
    try:
        nltk.data.find('corpora/stopwords')
    except LookupError:
        nltk.download('stopwords', quiet=True)
    
    # Load Naive Bayes
    nb_path = 'models/naive_bayes.pkl'
    if os.path.exists(nb_path):
        with open(nb_path, 'rb') as f:
            nb_data = pickle.load(f)
        models['Naive Bayes'] = {
            'model': nb_data['model'],
            'vectorizer': nb_data['vectorizer'],
            'type': 'naive_bayes',
            'metrics': {
                'accuracy': nb_data.get('accuracy', 'N/A'),
                'f1_score': nb_data.get('f1_score', 'N/A'),
                'training_time': nb_data.get('training_time', 'N/A')
            }
        }
    
    # Load LSTM
    lstm_model_path = 'models/lstm_sentiment.keras'
    lstm_tokenizer_path = 'models/tokenizer.pkl'
    
    if os.path.exists(lstm_model_path) and os.path.exists(lstm_tokenizer_path):
        lstm_model = load_model(lstm_model_path)
        with open(lstm_tokenizer_path, 'rb') as f:
            lstm_meta = pickle.load(f)
        
        models['LSTM'] = {
            'model': lstm_model,
            'tokenizer': lstm_meta['tokenizer'],
            'maxlen': lstm_meta['maxlen'],
            'type': 'lstm',
            'metrics': {}
        }
    
    # Load Hugging Face
    hf_model_path = 'models/huggingface_sentiment'
    
    if os.path.exists(hf_model_path) and os.path.exists(os.path.join(hf_model_path, 'config.json')):
        hf_tokenizer = AutoTokenizer.from_pretrained(hf_model_path)
        hf_model = AutoModelForSequenceClassification.from_pretrained(hf_model_path)
        hf_model.eval()
        
        # Load metrics if available
        import json
        metrics_path = os.path.join(hf_model_path, 'metrics.json')
        hf_metrics = {}
        if os.path.exists(metrics_path):
            with open(metrics_path, 'r') as f:
                hf_metrics = json.load(f)
        
        models['Hugging Face'] = {
            'model': hf_model,
            'tokenizer': hf_tokenizer,
            'type': 'huggingface',
            'metrics': hf_metrics
        }
    
    return models

# Helper functions
def clean_tweet(text):
    """Cleaning for Naive Bayes and LSTM"""
    tknzr = TweetTokenizer(reduce_len=True)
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

def predict_sentiment(text, models):
    """Make predictions with all available models"""
    results = {}
    
    for model_name, model_data in models.items():
        
        if model_data['type'] == 'naive_bayes':
            cleaned = clean_tweet(text)
            features = model_data['vectorizer'].transform([cleaned])
            pred = model_data['model'].predict(features)[0]
            proba = model_data['model'].predict_proba(features)[0]
            
            sentiment = "Positive" if pred == 1 else "Negative"
            confidence = float(proba[pred])
            
            results[model_name] = {
                'sentiment': sentiment,
                'confidence': confidence,
                'probabilities': {'Negative': float(proba[0]), 'Positive': float(proba[1])}
            }
        
        elif model_data['type'] == 'lstm':
            cleaned = clean_tweet(text)
            seq = model_data['tokenizer'].texts_to_sequences([cleaned])
            padded = pad_sequences(seq, maxlen=model_data['maxlen'], padding='post', truncating='post')
            prob = float(model_data['model'].predict(padded, verbose=0)[0][0])
            
            sentiment = "Positive" if prob >= 0.5 else "Negative"
            confidence = prob if prob >= 0.5 else 1 - prob
            
            results[model_name] = {
                'sentiment': sentiment,
                'confidence': confidence,
                'probabilities': {'Negative': 1 - prob, 'Positive': prob}
            }
        
        elif model_data['type'] == 'huggingface':
            cleaned = clean_tweet_light(text)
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
                'probabilities': {'Negative': float(probs[0][0]), 'Positive': float(probs[0][1])}
            }
    
    return results

# Load models
with st.spinner('🔄 Loading models...'):
    models = load_all_models()

if not models:
    st.error("❌ No models found! Please train at least one model first.")
    st.info("""
    To train models, run:
    - `python train_naive_bayes.py` for Naive Bayes
    - `python train.py` for LSTM
    - `python train_huggingface.py` for Hugging Face model
    """)
    st.stop()

# Sidebar
with st.sidebar:
    st.header("📊 Available Models")
    for model_name in models.keys():
        st.success(f"✓ {model_name}")
    
    st.markdown("---")
    
    st.header("📈 Model Performance")
    
    # Try to load comparison metrics
    comparison_csv = 'results/model_comparison.csv'
    if os.path.exists(comparison_csv):
        df_comp = pd.read_csv(comparison_csv)
        st.dataframe(df_comp[['Model', 'Accuracy', 'F1-Score']], hide_index=True)
        
        # Show comparison images
        st.markdown("---")
        st.subheader("Visualizations")
        
        if os.path.exists('results/metrics_comparison.png'):
            st.image('results/metrics_comparison.png', caption="Metrics Comparison", use_container_width=True)
        
        if os.path.exists('results/confusion_matrices_comparison.png'):
            st.image('results/confusion_matrices_comparison.png', caption="Confusion Matrices", use_container_width=True)
    else:
        st.info("Run `python compare_models.py` to generate detailed comparison metrics.")
    
    st.markdown("---")
    st.markdown("""
    ### 📖 About
    This app compares three sentiment analysis approaches:
    - **Naive Bayes**: Traditional ML with TF-IDF
    - **LSTM**: Deep learning with recurrent networks
    - **Hugging Face**: Transformer-based (DistilBERT)
    """)

# Main content
tab1, tab2, tab3 = st.tabs(["🔍 Single Prediction", "📝 Batch Analysis", "📊 Model Comparison"])

with tab1:
    st.markdown("### Enter text to analyze")
    
    # Example texts
    example_texts = [
        "I love this product! It's amazing!",
        "This is terrible. I hate it.",
        "Not sure if I like it or not.",
        "Absolutely fantastic experience!",
        "Worst purchase ever. Very disappointed.",
        "The movie was okay, nothing special.",
        "Best day of my life!",
        "I'm so angry and frustrated."
    ]
    
    col1, col2 = st.columns([3, 1])
    with col1:
        user_input = st.text_area(
            "Your text:",
            value="I love this product! It's amazing!",
            height=100,
            placeholder="Enter any text to analyze sentiment..."
        )
    
    with col2:
        st.markdown("**Quick Examples:**")
        for example in example_texts[:4]:
            if st.button(example[:30] + "...", key=example):
                user_input = example
    
    if st.button("🚀 Analyze Sentiment", type="primary", use_container_width=True):
        if user_input.strip():
            with st.spinner('🔄 Analyzing...'):
                results = predict_sentiment(user_input, models)
            
            st.markdown("---")
            st.markdown("### 📊 Results")
            
            # Create columns for each model
            cols = st.columns(len(results))
            
            for idx, (model_name, result) in enumerate(results.items()):
                with cols[idx]:
                    sentiment = result['sentiment']
                    confidence = result['confidence']
                    
                    # Color based on sentiment
                    if sentiment == "Positive":
                        color = "🟢"
                        bg_color = "#d4edda"
                    else:
                        color = "🔴"
                        bg_color = "#f8d7da"
                    
                    st.markdown(f"""
                    <div style="background-color: {bg_color}; padding: 1.5rem; border-radius: 10px; text-align: center;">
                        <h3>{model_name}</h3>
                        <h1>{color} {sentiment}</h1>
                        <p style="font-size: 1.5rem; font-weight: bold;">{confidence:.1%}</p>
                        <p style="font-size: 0.9rem; color: #666;">Confidence</p>
                    </div>
                    """, unsafe_allow_html=True)
                    
                    # Probability distribution
                    probs = result['probabilities']
                    fig = go.Figure(data=[
                        go.Bar(
                            x=list(probs.keys()),
                            y=list(probs.values()),
                            marker_color=['#dc3545', '#28a745'],
                            text=[f"{v:.1%}" for v in probs.values()],
                            textposition='auto',
                        )
                    ])
                    fig.update_layout(
                        title="Probability Distribution",
                        xaxis_title="Sentiment",
                        yaxis_title="Probability",
                        height=300,
                        showlegend=False
                    )
                    st.plotly_chart(fig, use_container_width=True)
            
            # Consensus
            st.markdown("---")
            st.markdown("### 🎯 Consensus")
            
            sentiments = [r['sentiment'] for r in results.values()]
            pos_count = sentiments.count('Positive')
            neg_count = sentiments.count('Negative')
            
            if pos_count > neg_count:
                consensus = "Positive"
                consensus_emoji = "🟢"
            elif neg_count > pos_count:
                consensus = "Negative"
                consensus_emoji = "🔴"
            else:
                consensus = "Mixed"
                consensus_emoji = "🟡"
            
            avg_confidence = np.mean([r['confidence'] for r in results.values()])
            
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Consensus", f"{consensus_emoji} {consensus}")
            with col2:
                st.metric("Agreement", f"{max(pos_count, neg_count)}/{len(results)}")
            with col3:
                st.metric("Avg Confidence", f"{avg_confidence:.1%}")
        else:
            st.warning("⚠️ Please enter some text to analyze.")

with tab2:
    st.markdown("### Batch Analysis")
    st.markdown("Analyze multiple texts at once")
    
    batch_input = st.text_area(
        "Enter multiple texts (one per line):",
        value="I love this product!\nThis is terrible.\nNot sure about this.",
        height=200
    )
    
    if st.button("📊 Analyze Batch", type="primary"):
        texts = [t.strip() for t in batch_input.split('\n') if t.strip()]
        
        if texts:
            batch_results = []
            
            progress_bar = st.progress(0)
            for idx, text in enumerate(texts):
                results = predict_sentiment(text, models)
                
                row = {'Text': text[:50] + '...' if len(text) > 50 else text}
                for model_name, result in results.items():
                    row[f'{model_name} Sentiment'] = result['sentiment']
                    row[f'{model_name} Confidence'] = f"{result['confidence']:.2%}"
                
                batch_results.append(row)
                progress_bar.progress((idx + 1) / len(texts))
            
            df_batch = pd.DataFrame(batch_results)
            
            st.markdown("---")
            st.markdown("### 📊 Batch Results")
            st.dataframe(df_batch, use_container_width=True, hide_index=True)
            
            # Summary statistics
            st.markdown("### 📈 Summary")
            
            cols = st.columns(len(models))
            for idx, model_name in enumerate(models.keys()):
                with cols[idx]:
                    sentiment_col = f'{model_name} Sentiment'
                    sentiments = df_batch[sentiment_col].value_counts()
                    
                    st.markdown(f"**{model_name}**")
                    st.write(sentiments)
                    
                    # Pie chart
                    fig = px.pie(
                        values=sentiments.values,
                        names=sentiments.index,
                        color=sentiments.index,
                        color_discrete_map={'Positive': '#28a745', 'Negative': '#dc3545'}
                    )
                    fig.update_layout(height=300)
                    st.plotly_chart(fig, use_container_width=True)
        else:
            st.warning("⚠️ Please enter at least one text to analyze.")

with tab3:
    st.markdown("### 📊 Detailed Model Comparison")
    
    if os.path.exists('results/model_comparison.csv'):
        df_comp = pd.read_csv('results/model_comparison.csv')
        
        st.markdown("#### Performance Metrics")
        st.dataframe(df_comp, use_container_width=True, hide_index=True)
        
        # Visualizations
        col1, col2 = st.columns(2)
        
        with col1:
            if os.path.exists('results/metrics_comparison.png'):
                st.image('results/metrics_comparison.png', caption="Metrics Comparison", use_container_width=True)
        
        with col2:
            if os.path.exists('results/speed_comparison.png'):
                st.image('results/speed_comparison.png', caption="Speed Comparison", use_container_width=True)
        
        if os.path.exists('results/roc_curves_comparison.png'):
            st.image('results/roc_curves_comparison.png', caption="ROC Curves", use_container_width=True)
        
        if os.path.exists('results/radar_comparison.png'):
            st.image('results/radar_comparison.png', caption="Radar Comparison", use_container_width=True)
        
    else:
        st.info("""
        ### 📝 Generate Comparison Report
        
        To generate a detailed comparison of all models, run:
        
        ```bash
        python compare_models.py
        ```
        
        This will:
        - Evaluate all models on the test set
        - Generate comprehensive metrics
        - Create visualizations
        - Save results in the `results/` directory
        """)

# Footer
st.markdown("---")
st.markdown("""
<div style="text-align: center; color: #666; padding: 2rem;">
    <p>Built with Streamlit, TensorFlow, Scikit-learn, and Transformers</p>
    <p>🧠 Three approaches to sentiment analysis: Traditional ML, Deep Learning, and Transformers</p>
</div>
""", unsafe_allow_html=True)
