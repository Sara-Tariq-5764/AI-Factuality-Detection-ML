"""
Ensemble Model for AI Factuality Detection
Combines HistGradientBoosting and Random Forest classifiers.
"""

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score, accuracy_score, classification_report, confusion_matrix


class FactualityEnsemble:
    """
    Weighted ensemble combining HistGradientBoosting and Random Forest.
    Uses 60% HistGradientBoosting and 40% Random Forest for predictions.
    """
    
    def __init__(self, n_splits=5, random_state=42):
        """
        Initialize ensemble with cross-validation strategy.
        
        Args:
            n_splits (int): Number of CV folds (default: 5)
            random_state (int): Random seed for reproducibility (default: 42)
        """
        self.n_splits = n_splits
        self.random_state = random_state
        self.models = []
        self.n_classes = None
        
        # Model hyperparameters (optimized for the Data4Good dataset)
        self.hgb_params = {
            'max_iter': 300,
            'max_depth': 10,
            'learning_rate': 0.05,
            'random_state': random_state
        }
        
        self.rf_params = {
            'n_estimators': 200,
            'max_depth': 15,
            'n_jobs': -1,
            'random_state': random_state
        }
        
    def train(self, X_train, y_train, verbose=True):
        """
        Train ensemble using stratified K-fold cross-validation.
        
        Args:
            X_train (np.array): Training features
            y_train (np.array): Training labels
            verbose (bool): Print training progress
            
        Returns:
            dict: Training metrics including CV AUC scores and OOF predictions
        """
        self.n_classes = len(np.unique(y_train))
        
        skf = StratifiedKFold(
            n_splits=self.n_splits,
            shuffle=True,
            random_state=self.random_state
        )
        
        oof_probs = np.zeros((len(X_train), self.n_classes))
        fold_scores = []
        
        if verbose:
            print("\n" + "="*60)
            print("Training Ensemble Model")
            print("="*60)
            print(f"Strategy: {self.n_splits}-Fold Stratified Cross-Validation")
            print(f"Models: HistGradientBoosting (60%) + Random Forest (40%)")
            print("="*60 + "\n")
        
        for fold, (train_idx, val_idx) in enumerate(skf.split(X_train, y_train)):
            X_tr, X_val = X_train[train_idx], X_train[val_idx]
            y_tr, y_val = y_train[train_idx], y_train[val_idx]
            
            if verbose:
                print(f"Fold {fold+1}/{self.n_splits}")
                print(f"  Training samples: {len(X_tr)}")
                print(f"  Validation samples: {len(X_val)}")
            
            # Train HistGradientBoosting
            if verbose:
                print(f"  → Training HistGradientBoosting...", end=" ")
            hgb = HistGradientBoostingClassifier(**self.hgb_params)
            hgb.fit(X_tr, y_tr)
            if verbose:
                print("✓")
            
            # Train Random Forest
            if verbose:
                print(f"  → Training Random Forest...", end=" ")
            rf = RandomForestClassifier(**self.rf_params)
            rf.fit(X_tr, y_tr)
            if verbose:
                print("✓")
            
            # Store models
            self.models.append({'hgb': hgb, 'rf': rf})
            
            # Weighted ensemble prediction (60% HGB, 40% RF)
            fold_probs = (
                hgb.predict_proba(X_val) * 0.6 + 
                rf.predict_proba(X_val) * 0.4
            )
            oof_probs[val_idx] = fold_probs
            
            # Calculate fold AUC
            fold_auc = roc_auc_score(
                y_val, fold_probs,
                multi_class='ovr',
                average='macro'
            )
            fold_scores.append(fold_auc)
            
            # Calculate accuracy for this fold
            fold_preds = np.argmax(fold_probs, axis=1)
            fold_acc = accuracy_score(y_val, fold_preds)
            
            if verbose:
                print(f"  → Fold AUC: {fold_auc:.4f} | Accuracy: {fold_acc:.4f}")
                print()
        
        # Calculate overall CV AUC
        cv_auc = roc_auc_score(
            y_train, oof_probs,
            multi_class='ovr',
            average='macro'
        )
        
        # Calculate overall accuracy
        oof_preds = np.argmax(oof_probs, axis=1)
        cv_acc = accuracy_score(y_train, oof_preds)
        
        if verbose:
            print("="*60)
            print("Cross-Validation Results")
            print("="*60)
            print(f"Mean Fold AUC:    {np.mean(fold_scores):.4f} (+/- {np.std(fold_scores):.4f})")
            print(f"Overall CV AUC:   {cv_auc:.4f}")
            print(f"Overall Accuracy: {cv_acc:.4f}")
            print("="*60)
            
            # Print per-class metrics
            print("\nPer-Class Metrics (Out-of-Fold):")
            print("-"*60)
            for i in range(self.n_classes):
                class_mask = y_train == i
                class_auc = roc_auc_score(
                    (y_train == i).astype(int),
                    oof_probs[:, i]
                )
                class_preds = oof_preds[class_mask]
                class_acc = np.mean(class_preds == i)
                print(f"  Class {i}: AUC = {class_auc:.4f} | Accuracy = {class_acc:.4f}")
            print()
        
        return {
            'cv_auc': cv_auc,
            'cv_accuracy': cv_acc,
            'fold_scores': fold_scores,
            'oof_predictions': oof_probs,
            'oof_labels': oof_preds
        }
    
    def predict_proba(self, X_test):
        """
        Generate probability predictions using trained ensemble.
        
        Args:
            X_test (np.array): Test features
            
        Returns:
            np.array: Predicted probabilities for each class
        """
        if not self.models:
            raise ValueError("Model not trained! Call train() first.")
        
        if self.n_classes is None:
            raise ValueError("Model not trained! Call train() first.")
        
        test_probs = np.zeros((len(X_test), self.n_classes))
        
        for models_dict in self.models:
            hgb = models_dict['hgb']
            rf = models_dict['rf']
            
            # Weighted ensemble: 60% HGB, 40% RF
            test_probs += (
                hgb.predict_proba(X_test) * 0.6 + 
                rf.predict_proba(X_test) * 0.4
            ) / self.n_splits
        
        return test_probs
    
    def predict(self, X_test):
        """
        Generate class predictions.
        
        Args:
            X_test (np.array): Test features
            
        Returns:
            np.array: Predicted class labels (0, 1, or 2)
        """
        probs = self.predict_proba(X_test)
        return np.argmax(probs, axis=1)
    
    def get_feature_importance(self, feature_names=None):
        """
        Get average feature importance from Random Forest models.
        
        Args:
            feature_names (list): Optional list of feature names
            
        Returns:
            dict: Feature importances
        """
        if not self.models:
            raise ValueError("Model not trained! Call train() first.")
        
        # Average RF feature importances across folds
        importances = np.zeros(self.models[0]['rf'].n_features_in_)
        
        for models_dict in self.models:
            importances += models_dict['rf'].feature_importances_
        
        importances /= len(self.models)
        
        if feature_names is not None:
            return dict(zip(feature_names, importances))
        else:
            return importances
