# Source Code Usage Guide

## 📂 File Overview

This directory contains the modular source code for the AI Factuality Detection project.

### Core Modules

1. **`feature_engineering.py`** (3.8 KB)
   - Text cleaning and normalization
   - TF-IDF vectorization (word and character level)
   - Similarity metrics (Jaccard, cosine)
   - Feature extraction pipeline

2. **`models.py`** (5.2 KB)
   - `FactualityEnsemble` class
   - Weighted ensemble (60% HistGradientBoosting + 40% Random Forest)
   - 5-fold stratified cross-validation
   - Prediction methods

3. **`train_model.py`** (4.1 KB)
   - Training pipeline script
   - Loads data, extracts features, trains model
   - Saves metrics to `results/` directory
   - Run with: `python src/train_model.py`

4. **`predict.py`** (4.5 KB)
   - Prediction pipeline script
   - Generates submission files
   - Includes probability scores option
   - Run with: `python src/predict.py`

5. **`__init__.py`** (0.3 KB)
   - Package initialization
   - Exports main functions and classes

---

## 🚀 Quick Start

### Step 1: Place Files in `src/` Directory

```
your-repo/
├── src/
│   ├── __init__.py
│   ├── feature_engineering.py
│   ├── models.py
│   ├── train_model.py
│   └── predict.py
└── data/
    ├── train.json
    └── test.json
```

### Step 2: Train the Model

```bash
# From repository root
python src/train_model.py
```

**Output:**
- `results/training_metrics.json` - CV scores, fold results
- `results/feature_importance.json` - Top 20 features
- Console output with detailed training progress

**Expected Output:**
```
AI FACTUALITY DETECTION - TRAINING
====================================
[1/4] Loading training data...
✓ Successfully loaded 21,021 training examples

[2/4] Extracting features...
✓ Feature extraction complete!
  Feature matrix shape: (21021, 4003)

[3/4] Training ensemble model...
Fold 1/5
  → Training HistGradientBoosting... ✓
  → Training Random Forest... ✓
  → Fold AUC: 0.9401 | Accuracy: 0.8756
...

FINAL CV AUC: 0.9354
```

### Step 3: Generate Predictions

```bash
# Basic usage (default paths)
python src/predict.py

# With custom paths
python src/predict.py --input data/test.json --output data/submission.json

# With probability scores
python src/predict.py --save-probs
```

**Output:**
- `data/submission.json` - Competition submission file
- `data/submission_with_probabilities.json` (if --save-probs used)

---

## 📖 Detailed Usage

### Training Script Options

```bash
# The training script uses default paths
# Edit train_model.py to change these:
# - Training data: data/train.json
# - Output: results/training_metrics.json
```

### Prediction Script Options

```bash
python src/predict.py [OPTIONS]

Options:
  --train PATH       Path to training data (default: data/train.json)
  --input PATH       Path to test data (default: data/test.json)
  --output PATH      Path to save predictions (default: data/submission.json)
  --save-probs       Save detailed results with probabilities
  --help            Show help message
```

**Examples:**

```bash
# Use custom training data
python src/predict.py --train data/my_train.json

# Save to custom output location
python src/predict.py --output submissions/final_submission.json

# Generate detailed predictions with probabilities
python src/predict.py --save-probs
```

---

## 🔧 Using Modules in Your Code

### Import and Use

```python
# Import modules
from src.feature_engineering import extract_features, prepare_target
from src.models import FactualityEnsemble
import pandas as pd

# Load data
train_df = pd.read_json('data/train.json')

# Extract features
X_train, word_vec, char_vec = extract_features(train_df, is_train=True)
y_train, label_to_idx, idx_to_label = prepare_target(train_df)

# Train model
model = FactualityEnsemble(n_splits=5, random_state=42)
metrics = model.train(X_train, y_train)

# Make predictions
X_test, _, _ = extract_features(test_df, word_vec=word_vec, char_vec=char_vec, is_train=False)
predictions = model.predict(X_test)
probabilities = model.predict_proba(X_test)
```

---

## 🧪 Testing Individual Components

### Test Feature Engineering

```python
from src.feature_engineering import clean_text, jaccard_similarity

# Test text cleaning
text = "Hello, World! 123"
cleaned = clean_text(text)
print(cleaned)  # Output: "hello world 123"

# Test Jaccard similarity
str1 = "the quick brown fox"
str2 = "the lazy brown dog"
similarity = jaccard_similarity(str1, str2)
print(f"Similarity: {similarity:.4f}")  # Output: ~0.4286
```

### Test Model Training

```python
from src.models import FactualityEnsemble
import numpy as np

# Create dummy data
X_dummy = np.random.rand(1000, 100)
y_dummy = np.random.randint(0, 3, 1000)

# Train model
model = FactualityEnsemble(n_splits=3, random_state=42)
metrics = model.train(X_dummy, y_dummy, verbose=True)

print(f"CV AUC: {metrics['cv_auc']:.4f}")
```

---

## 📊 Understanding Output Files

### training_metrics.json

```json
{
    "timestamp": "2024-01-15T10:30:00",
    "dataset_size": 21021,
    "n_features": 4003,
    "cv_auc": 0.9354,
    "cv_accuracy": 0.8756,
    "fold_scores": [0.9401, 0.9380, 0.9298, 0.9345, 0.9348],
    "mean_fold_auc": 0.9354,
    "std_fold_auc": 0.0037
}
```

### submission.json

```json
[
    {"ID": 1, "type": "factual"},
    {"ID": 2, "type": "factual"},
    {"ID": 3, "type": "contradiction"},
    ...
]
```

### submission_with_probabilities.json

```json
[
    {
        "ID": 1,
        "type": "factual",
        "prob_factual": 0.9234,
        "prob_contradiction": 0.0456,
        "prob_irrelevant": 0.0310
    },
    ...
]
```

---

## ⚙️ Customization

### Modify Model Hyperparameters

Edit `models.py`:

```python
# In FactualityEnsemble.__init__()
self.hgb_params = {
    'max_iter': 500,        # Increase iterations
    'max_depth': 15,        # Deeper trees
    'learning_rate': 0.03,  # Slower learning
    'random_state': random_state
}

self.rf_params = {
    'n_estimators': 300,    # More trees
    'max_depth': 20,        # Deeper trees
    'n_jobs': -1,
    'random_state': random_state
}
```

### Modify Feature Engineering

Edit `feature_engineering.py`:

```python
# Change TF-IDF parameters
word_vec = TfidfVectorizer(
    ngram_range=(1, 3),      # Include trigrams
    max_features=5000,       # More features
    stop_words='english',
    sublinear_tf=True,
    min_df=2,                # Minimum document frequency
    max_df=0.95              # Maximum document frequency
)
```

### Change Ensemble Weights

Edit `models.py` in `train()` and `predict_proba()` methods:

```python
# Current: 60% HGB, 40% RF
fold_probs = hgb.predict_proba(X_val) * 0.6 + rf.predict_proba(X_val) * 0.4

# Try: 70% HGB, 30% RF
fold_probs = hgb.predict_proba(X_val) * 0.7 + rf.predict_proba(X_val) * 0.3

# Try: 50% HGB, 50% RF (equal weight)
fold_probs = hgb.predict_proba(X_val) * 0.5 + rf.predict_proba(X_val) * 0.5
```

---

## 🐛 Troubleshooting

### Error: "No module named 'src'"

**Solution:**
```bash
# Make sure you're in the repository root
cd /path/to/AI-Factuality-Detection-ML

# Run from root, not from src/
python src/train_model.py  # ✓ Correct
cd src && python train_model.py  # ✗ Wrong
```

### Error: "FileNotFoundError: data/train.json"

**Solution:**
```bash
# Check if file exists
ls data/train.json

# If missing, download from competition
# Place in data/ directory
```

### Error: "ImportError: cannot import name 'extract_features'"

**Solution:**
```bash
# Ensure __init__.py exists in src/
ls src/__init__.py

# If missing, create it
touch src/__init__.py
```

### Low Performance (AUC < 0.90)

**Solutions:**
1. Check data quality - ensure no missing values
2. Increase features: `max_features=5000` in TF-IDF
3. Try more folds: `n_splits=10`
4. Adjust ensemble weights
5. Add more data if available

---

## 📈 Performance Tips

### Speed Optimization

```python
# Use n_jobs for parallel processing
model = FactualityEnsemble(n_splits=3)  # Fewer folds = faster

# Reduce features for testing
word_vec = TfidfVectorizer(max_features=1000)  # Fewer features = faster
```

### Memory Optimization

```python
# Use sparse matrices (already implemented)
# Reduce batch size if needed
# Clear variables after use: del X_train
```

---

## 📝 Code Style

These files follow:
- **PEP 8** Python style guide
- **Type hints** where appropriate
- **Comprehensive docstrings** for all functions/classes
- **Meaningful variable names**
- **Modular design** for easy testing

---

## 🤝 Contributing

To add new features:

1. Create new functions in appropriate module
2. Add docstrings with examples
3. Update this README
4. Test thoroughly
5. Submit pull request

---

## 📞 Support

If you encounter issues:

1. Check this README first
2. Review error messages carefully
3. Ensure all dependencies are installed
4. Check that files are in correct directories
5. Open an issue on GitHub with:
   - Error message
   - Steps to reproduce
   - Python version and OS

---

**Good luck with your AI Factuality Detection project!** 🚀
