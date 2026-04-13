"""
Prediction script for generating submission files
Trains the model on train.json and predicts on test.json
"""

import argparse
import json
import pandas as pd
import numpy as np
from feature_engineering import extract_features, prepare_target
from models import FactualityEnsemble


def main(args):
    print("="*60)
    print("AI Factuality Detection - Prediction Pipeline")
    print("="*60)
    
    # Load training data (needed to train the model)
    print(f"\n[1/5] Loading training data from {args.train}...")
    train_df = pd.read_json(args.train)
    print(f"✓ Training set: {len(train_df)} examples")
    
    # Load test data
    print(f"\n[2/5] Loading test data from {args.input}...")
    test_df = pd.read_json(args.input)
    print(f"✓ Test set: {len(test_df)} examples")
    
    # Extract features from training data
    print(f"\n[3/5] Extracting features from training data...")
    X_train, word_vec, char_vec = extract_features(train_df, is_train=True)
    print(f"✓ Training features shape: {X_train.shape}")
    
    # Prepare training labels
    y_train, label_to_idx, idx_to_label = prepare_target(train_df)
    print(f"✓ Classes: {list(idx_to_label.values())}")
    
    # Train model
    print(f"\n[4/5] Training ensemble model...")
    model = FactualityEnsemble(n_splits=5, random_state=42)
    metrics = model.train(X_train, y_train, verbose=True)
    print(f"✓ Training complete! CV AUC: {metrics['cv_auc']:.4f}")
    
    # Extract features from test data using fitted vectorizers
    print(f"\n[5/5] Generating predictions on test data...")
    X_test, _, _ = extract_features(
        test_df, 
        word_vec=word_vec, 
        char_vec=char_vec, 
        is_train=False
    )
    print(f"✓ Test features shape: {X_test.shape}")
    
    # Generate predictions
    predictions = model.predict(X_test)
    prediction_labels = [idx_to_label[pred] for pred in predictions]
    
    # Get prediction probabilities for analysis
    probabilities = model.predict_proba(X_test)
    
    print(f"\n✓ Predictions generated!")
    print(f"  - Factual: {sum(1 for p in prediction_labels if p == 'factual')}")
    print(f"  - Contradiction: {sum(1 for p in prediction_labels if p == 'contradiction')}")
    print(f"  - Irrelevant: {sum(1 for p in prediction_labels if p == 'irrelevant')}")
    
    # Create submission
    print(f"\nCreating submission file...")
    
    # Handle different possible ID column names
    id_col = None
    for col in ['ID', 'Id', 'id']:
        if col in test_df.columns:
            id_col = col
            break
    
    if id_col is None:
        print("⚠ Warning: No ID column found, using index")
        submission = pd.DataFrame({
            'ID': range(1, len(test_df) + 1),
            'type': prediction_labels
        })
    else:
        submission = pd.DataFrame({
            'ID': test_df[id_col],
            'type': prediction_labels
        })
    
    # Save to JSON
    submission.to_json(args.output, orient='records', indent=4)
    
    print(f"✓ Predictions saved to {args.output}")
    
    # Optional: Save detailed results with probabilities
    if args.save_probs:
        detailed_output = args.output.replace('.json', '_with_probabilities.json')
        detailed_submission = submission.copy()
        detailed_submission['prob_factual'] = probabilities[:, idx_to_label[0] == 'factual'][0] if 'factual' in idx_to_label.values() else probabilities[:, 0]
        detailed_submission['prob_contradiction'] = probabilities[:, 1]
        detailed_submission['prob_irrelevant'] = probabilities[:, 2]
        detailed_submission.to_json(detailed_output, orient='records', indent=4)
        print(f"✓ Detailed results with probabilities saved to {detailed_output}")
    
    print("\n" + "="*60)
    print("✅ SUCCESS! Prediction pipeline complete.")
    print("="*60)
    print(f"\nYour submission file is ready: {args.output}")
    print(f"Total predictions: {len(submission)}")
    print("\nNext steps:")
    print("1. Review the submission file")
    print("2. Submit to the Data4Good competition")
    print("3. Check the leaderboard for your score!")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description='Generate predictions for AI Factuality Detection',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Basic usage (default paths)
  python predict.py

  # Custom input/output paths
  python predict.py --input data/test.json --output data/my_submission.json

  # Save predictions with probability scores
  python predict.py --save-probs

  # Custom training data location
  python predict.py --train data/my_train.json --input data/test.json
        """
    )
    
    parser.add_argument(
        '--train',
        type=str,
        default='data/train.json',
        help='Path to training data (default: data/train.json)'
    )
    
    parser.add_argument(
        '--input',
        type=str,
        default='data/test.json',
        help='Path to test data (default: data/test.json)'
    )
    
    parser.add_argument(
        '--output',
        type=str,
        default='data/submission.json',
        help='Path to save predictions (default: data/submission.json)'
    )
    
    parser.add_argument(
        '--save-probs',
        action='store_true',
        help='Save detailed results with prediction probabilities'
    )
    
    args = parser.parse_args()
    
    try:
        main(args)
    except FileNotFoundError as e:
        print(f"\n❌ ERROR: File not found - {e}")
        print("\nMake sure you have:")
        print(f"  - Training data at: {args.train}")
        print(f"  - Test data at: {args.input}")
        print("\nUse --help to see all options")
    except Exception as e:
        print(f"\n❌ ERROR: {e}")
        import traceback
        traceback.print_exc()
