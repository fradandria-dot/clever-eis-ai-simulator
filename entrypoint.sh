#!/bin/bash
set -e

cd /app

# Step 1: Download dataset if not present
if [ ! -f "data/raw/LD2011_2014.txt" ]; then
    echo "=== Downloading UCI Electricity dataset (678 MB) ==="
    python src/download_data.py
else
    echo "=== Dataset already present, skipping download ==="
fi

# Step 2: Preprocess if not done
if [ ! -f "data/processed/X.npy" ]; then
    echo "=== Preprocessing data ==="
    python src/preprocess.py
else
    echo "=== Preprocessed data found, skipping ==="
fi

# Step 3: Train model if not already trained
if [ ! -f "models/cvae_final.pt" ] && [ ! -f "models/cvae_best.pt" ]; then
    echo "=== Training CVAE model ==="
    echo "    This will take a while (30 epochs, 50% of data)..."
    python src/train.py
else
    echo "=== Trained model found, skipping training ==="
fi

# Step 4: Generate samples
echo "=== Generating synthetic profiles ==="
python src/generate.py

# Step 5: Launch dashboard
echo "=== Starting Streamlit dashboard on http://0.0.0.0:8501 ==="
exec streamlit run src/app.py --server.port=8501 --server.address=0.0.0.0
