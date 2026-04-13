"""
Training script for AI Factuality Detection Model
Trains the ensemble model and saves metrics
"""

import json
import pandas as pd
import numpy as np
from datetime import datetime
from feature_engineering import extract_features, prepare_target
from models import FactualityEnsemble


def main():
    print("\n" + "="*70)
    print(" "*15 + "AI FACTUALITY DETECTION - TRAINING")
    print("="*70)
    
    # Load data
    print("\n[1/4] Loading training data...")
    try:
        train_df = pd.read_json('data/train.json')
        print(f"✓ Successfully loaded {len(train_df)} training examples")
    except FileNotFoundError:
        print("❌ Error: data/train.json not found!")
        print("\nPlease ensure:")
        print("  1. You have created the 'data/' directory")
        print("  2. You have placed train.json in the data/ directory")
        print("\nIf you don't have the data file, download it from the Data4Good competition.")
        return
    
    # Display class distribution
    print("\n📊 Class Distribution:")
    print("-"*70)
    type_col = 'Type' if 'Type' in train_df.columns else 'type'
    class_counts = train_df[type_col].value_counts()
    total = len(train_df)
    
    for label, count in class_counts.items():
        percentage = (count / total) * 100
        bar = "█" * int(percentage / 2)
        print(f"  {label:15s}: {count:5d} ({percentage:5.1f}%) {bar}")
    print("-"*70)
    
    # Extract features
    print("\n[2/4] Extracting features...")
    print("  → Cleaning text...")
    print("  → Computing TF-IDF (word-level & character-level)...")
    print("  → Calculating similarity metrics...")
    
    X_train, word_vec, char_vec = extract_features(
        train_df,
        is_train=True
    )
    
    print(f"✓ Feature extraction complete!")
    print(f"  Feature matrix shape: {X_train.shape}")
    print(f"  Total features: {X_train.shape[1]:,}")
    
    # Prepare target
    y_train, label_to_idx, idx_to_label = prepare_target(train_df)
    
    print(f"\n📝 Label Encoding:")
    print("-"*70)
    for idx, label in idx_to_label.items():
        print(f"  {idx} → {label}")
    print("-"*70)
    
    # Train model
    print("\n[3/4] Training ensemble model...")
    model = FactualityEnsemble(n_splits=5, random_state=42)
    metrics = model.train(X_train, y_train, verbose=True)
    
    # Prepare results
    print("\n[4/4] Saving results...")
    
    # Create results directory if it doesn't exist
    import os
    os.makedirs('results', exist_ok=True)
    
    # Save training metrics
    results = {
        'timestamp': datetime.now().isoformat(),
        'dataset_size': len(train_df),
        'n_features': X_train.shape[1],
        'n_classes': len(idx_to_label),
        'label_mapping': label_to_idx,
        'cv_auc': float(metrics['cv_auc']),
        'cv_accuracy': float(metrics['cv_accuracy']),
        'fold_scores': [float(s) for s in metrics['fold_scores']],
        'mean_fold_auc': float(np.mean(metrics['fold_scores'])),
        'std_fold_auc': float(np.std(metrics['fold_scores'])),
        'hyperparameters': {
            'n_splits': 5,
            'random_state': 42,
            'hgb_max_iter': 300,
            'hgb_max_depth': 10,
            'hgb_learning_rate': 0.05,
            'rf_n_estimators': 200,
            'rf_max_depth': 15
        }
    }
    
    with open('results/training_metrics.json', 'w') as f:
        json.dump(results, f, indent=4)
    
    print(f"✓ Metrics saved to results/training_metrics.json")
    
    # Save feature importance (top 20)
    try:
        importance = model.get_feature_importance()
        top_indices = np.argsort(importance)[-20:][::-1]
        
        importance_data = {
            'top_20_features': {
                f'feature_{idx}': float(importance[idx])
                for idx in top_indices
            }
        }
        
        with open('results/feature_importance.json', 'w') as f:
            json.dump(importance_data, f, indent=4)
        
        print(f"✓ Feature importance saved to results/feature_importance.json")
    except Exception as e:
        print(f"⚠ Could not save feature importance: {e}")
    
    # Print summary
    print("\n" + "="*70)
    print(" "*20 + "TRAINING COMPLETE!")
    print("="*70)
    print(f"\n🎯 Final Results:")
    print(f"  • CV AUC Score:      {metrics['cv_auc']:.4f}")
    print(f"  • CV Accuracy:       {metrics['cv_accuracy']:.4f}")
    print(f"  • Mean Fold AUC:     {np.mean(metrics['fold_scores']):.4f} (+/- {np.std(metrics['fold_scores']):.4f})")
    print(f"  • Training Examples: {len(train_df):,}")
    print(f"  • Total Features:    {X_train.shape[1]:,}")
    
    print("\n📁 Output Files:")
    print("  • results/training_metrics.json")
    print("  • results/feature_importance.json")
    
    print("\n🚀 Next Steps:")
    print("  1. Review the training metrics in results/")
    print("  2. Run predictions: python src/predict.py")
    print("  3. Submit your predictions to the competition!")
    
    print("\n" + "="*70 + "\n")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n⚠ Training interrupted by user.")
    except Exception as e:
        print(f"\n\n❌ ERROR: {e}")
        import traceback
        traceback.print_exc()
        print("\nIf you need help, check:")
        print("  • Make sure data/train.json exists")
        print("  • Verify all dependencies are installed: pip install -r requirements.txt")
        print("  • Check that feature_engineering.py and models.py are in the same directory")
