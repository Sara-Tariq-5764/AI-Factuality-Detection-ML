"""
AI Factuality Detection - Source Code Package
Data4Good Competition 2024
Team DataDynasts
"""

__version__ = "1.0.0"
__author__ = "Team DataDynasts"

# Import main components for easy access
from .feature_engineering import extract_features, prepare_target, clean_text
from .models import FactualityEnsemble

__all__ = [
    'extract_features',
    'prepare_target', 
    'clean_text',
    'FactualityEnsemble'
]
