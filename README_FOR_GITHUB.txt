# Copy this content to README.md if you want documentation on GitHub
# (Currently all .md files are ignored)

# Sentiment Analysis Model Comparison

A comprehensive sentiment analysis system comparing three different approaches:
- **Naive Bayes** - Traditional ML with TF-IDF
- **LSTM** - Deep learning with bidirectional LSTM
- **Hugging Face** - State-of-the-art transformer (DistilBERT)

## Features

- 🎯 Three different sentiment analysis models
- 📊 Comprehensive comparison with metrics and visualizations
- 🌐 Interactive Streamlit web interface
- 💻 Command-line inference tool
- 📈 Model performance analysis

## Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Train Models

```bash
# Train all models (30-40 minutes)
./train_all.sh

# Or train individually:
python train_naive_bayes.py  # ~30 seconds
python train.py              # ~5-10 minutes
python train_huggingface.py  # ~15-30 minutes
```

### 3. Run Web Application

```bash
streamlit run app.py
```

Visit http://localhost:8501

### 4. Compare Models

```bash
python compare_models.py
```

## Command-Line Usage

```bash
python predict.py "I love this product!"
```

## Project Structure

```
├── app.py                    # Streamlit web app
├── train_naive_bayes.py      # Naive Bayes training
├── train.py                  # LSTM training
├── train_huggingface.py      # Hugging Face training
├── compare_models.py         # Model comparison
├── predict.py                # CLI inference
├── check_overfitting.py      # Overfitting diagnostics
└── requirements.txt          # Dependencies
```

## Model Performance

| Model | Accuracy | Speed | Best For |
|-------|----------|-------|----------|
| Naive Bayes | ~78-80% | ⚡ 0.09 ms/sample | Real-time APIs |
| LSTM | ~82-85% | ⚡⚡ 0.66 ms/sample | Balanced use |
| Hugging Face | ~85-88% | ⚡⚡⚡ 5.96 ms/sample | Maximum accuracy |

## Requirements

- Python 3.8+
- See `requirements.txt` for package dependencies

## Notes

- Models must be trained locally (not included in repository)
- Training uses NLTK Twitter Samples dataset (10,000 tweets)
- GPU/MPS acceleration recommended for LSTM and Hugging Face

## License

Open source for educational purposes.

