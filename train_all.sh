#!/bin/bash

# train_all.sh - Train all sentiment analysis models and generate comparison

set -e  # Exit on error

echo "╔════════════════════════════════════════════════════════════════╗"
echo "║     Sentiment Analysis - Training All Models                   ║"
echo "╚════════════════════════════════════════════════════════════════╝"
echo ""
echo "This script will train three models sequentially:"
echo "  1. Naive Bayes     (~30 seconds)"
echo "  2. LSTM            (~5-10 minutes)"
echo "  3. Hugging Face    (~15-30 minutes)"
echo "  4. Compare Models  (~1-2 minutes)"
echo ""
echo "Total estimated time: 30-40 minutes"
echo ""
read -p "Press Enter to start training, or Ctrl+C to cancel..."
echo ""

# Create necessary directories
mkdir -p models
mkdir -p results

# 1. Train Naive Bayes
echo "════════════════════════════════════════════════════════════════"
echo "📊 Step 1/4: Training Naive Bayes Model"
echo "════════════════════════════════════════════════════════════════"
echo "⏱️  Estimated time: ~30 seconds"
echo ""
START_TIME=$SECONDS

python train_naive_bayes.py

ELAPSED_TIME=$(($SECONDS - $START_TIME))
echo ""
echo "✅ Naive Bayes training complete! (took ${ELAPSED_TIME}s)"
echo ""
sleep 2

# 2. Train LSTM
echo "════════════════════════════════════════════════════════════════"
echo "🧠 Step 2/4: Training LSTM Model"
echo "════════════════════════════════════════════════════════════════"
echo "⏱️  Estimated time: 5-10 minutes"
echo ""
START_TIME=$SECONDS

python train.py

ELAPSED_TIME=$(($SECONDS - $START_TIME))
echo ""
echo "✅ LSTM training complete! (took ${ELAPSED_TIME}s)"
echo ""
sleep 2

# 3. Train Hugging Face
echo "════════════════════════════════════════════════════════════════"
echo "🤗 Step 3/4: Training Hugging Face Model (DistilBERT)"
echo "════════════════════════════════════════════════════════════════"
echo "⏱️  Estimated time: 15-30 minutes"
echo "💡 Tip: This is the longest step. Feel free to grab a coffee! ☕"
echo ""
START_TIME=$SECONDS

python train_huggingface.py

ELAPSED_TIME=$(($SECONDS - $START_TIME))
echo ""
echo "✅ Hugging Face training complete! (took ${ELAPSED_TIME}s)"
echo ""
sleep 2

# 4. Compare Models
echo "════════════════════════════════════════════════════════════════"
echo "📈 Step 4/4: Comparing All Models"
echo "════════════════════════════════════════════════════════════════"
echo ""
START_TIME=$SECONDS

python compare_models.py

ELAPSED_TIME=$(($SECONDS - $START_TIME))
echo ""
echo "✅ Model comparison complete! (took ${ELAPSED_TIME}s)"
echo ""

# Summary
echo ""
echo "╔════════════════════════════════════════════════════════════════╗"
echo "║                    🎉 ALL DONE!                                ║"
echo "╚════════════════════════════════════════════════════════════════╝"
echo ""
echo "✅ All models have been trained and compared successfully!"
echo ""
echo "📁 Saved files:"
echo "   • models/naive_bayes.pkl"
echo "   • models/lstm_sentiment.keras"
echo "   • models/huggingface_sentiment/"
echo "   • results/model_comparison.csv"
echo "   • results/*.png (visualizations)"
echo ""
echo "🚀 Next steps:"
echo ""
echo "   1. Launch web app:"
echo "      streamlit run app.py"
echo ""
echo "   2. Test with command line:"
echo "      python predict.py \"Your text here\""
echo ""
echo "   3. View results:"
echo "      open results/model_comparison.csv"
echo "      open results/*.png"
echo ""
echo "════════════════════════════════════════════════════════════════"

