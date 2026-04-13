"""
Feature Engineering Module for AI Factuality Detection
Extracts semantic, structural, and character-level features from text data.
"""

import numpy as np
import pandas as pd
import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


def clean_text(text):
    """
    Clean and normalize text data.
    
    Args:
        text (str): Raw text input
        
    Returns:
        str: Cleaned and lowercased text
    """
    text = str(text).lower()
    text = re.sub(r'[^a-z0-9\s\?\!]', '', text)
    return text


def jaccard_similarity(str1, str2):
    """
    Calculate Jaccard similarity between two strings.
    
    Args:
        str1 (str): First string
        str2 (str): Second string
        
    Returns:
        float: Jaccard similarity score [0, 1]
    """
    a, b = set(str1.split()), set(str2.split())
    return float(len(a & b)) / (len(a | b) + 1e-8)


def extract_features(df, word_vec=None, char_vec=None, is_train=True):
    """
    Extract comprehensive features from Q&A dataset.
    
    Args:
        df (pd.DataFrame): Input dataframe with Question, Context, Answer
        word_vec (TfidfVectorizer): Pre-fitted word vectorizer (for test data)
        char_vec (TfidfVectorizer): Pre-fitted character vectorizer (for test data)
        is_train (bool): Whether this is training data (fit vectorizers)
        
    Returns:
        tuple: (X_features, word_vectorizer, char_vectorizer)
    """
    # Standardize column names (handle case variations)
    df.columns = [c.capitalize() if c.lower() in ['question', 'context', 'answer', 'type', 'id'] 
                  else c for c in df.columns]
    
    # Clean text columns
    for col in ['Question', 'Context', 'Answer']:
        if col in df.columns:
            df[col] = df[col].apply(clean_text)
    
    # 1. Jaccard Similarity (Logic Check)
    df['Jaccard_sim'] = [
        jaccard_similarity(df['Answer'].iloc[i], df['Context'].iloc[i])
        for i in range(len(df))
    ]

    # 2. Semantic Alignment (Cosine Distance)
    sim_tfidf = TfidfVectorizer(max_features=1000, stop_words='english')
    all_txt = pd.concat([df['Answer'], df['Context']])
    sim_tfidf.fit(all_txt)
    
    ans_vec = sim_tfidf.transform(df['Answer'])
    ctx_vec = sim_tfidf.transform(df['Context'])
    
    sims = np.array([
        cosine_similarity(ans_vec[i], ctx_vec[i])[0][0]
        for i in range(len(df))
    ])
    
    # 3. Combined Text for TF-IDF
    df['Combined'] = (
        df['Question'] + " [SEP] " + 
        df['Context'] + " [SEP] " + 
        df['Answer']
    )
    
    # 4. TF-IDF Vectorization
    if is_train:
        # Fit on training data
        word_vec = TfidfVectorizer(
            ngram_range=(1, 2),
            max_features=3000,
            stop_words='english',
            sublinear_tf=True
        )
        char_vec = TfidfVectorizer(
            ngram_range=(3, 5),
            max_features=1000,
            analyzer='char',
            sublinear_tf=True
        )
        word_tfidf = word_vec.fit_transform(df['Combined'])
        char_tfidf = char_vec.fit_transform(df['Combined'])
    else:
        # Transform using fitted vectorizers
        word_tfidf = word_vec.transform(df['Combined'])
        char_tfidf = char_vec.transform(df['Combined'])
    
    # 5. Structural Features
    df['Word_ratio'] = (
        df['Answer'].str.split().str.len() / 
        (df['Context'].str.split().str.len() + 1)
    )
    
    # Combine all features
    X = np.hstack([
        word_tfidf.toarray(),
        char_tfidf.toarray(),
        df[['Word_ratio', 'Jaccard_sim']].values,
        sims.reshape(-1, 1)
    ])
    
    return X, word_vec, char_vec


def prepare_target(df):
    """
    Encode target labels for classification.
    
    Args:
        df (pd.DataFrame): Dataframe with 'Type' column
        
    Returns:
        tuple: (y_encoded, label_to_idx, idx_to_label)
    """
    # Handle both 'Type' and 'type' column names
    type_col = 'Type' if 'Type' in df.columns else 'type'
    
    target_labels = sorted(df[type_col].unique())
    label_to_idx = {label: i for i, label in enumerate(target_labels)}
    idx_to_label = {i: label for label, i in label_to_idx.items()}
    y = df[type_col].map(label_to_idx).values
    
    return y, label_to_idx, idx_to_label
