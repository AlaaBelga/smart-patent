import os
import re
import pandas as pd
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import SGDClassifier
from sklearn.pipeline import Pipeline

def roll_up_to_main_group(class_code: str) -> str:
    """
    Rolls up a granular subclass-group code (e.g. H01M 10/42)
    to its parent main group representation (e.g. H01M 10/00).
    """
    clean = re.sub(r"\s+", "", class_code)
    match = re.match(r"^([A-H]\d{2}[A-Z])(\d+)/", clean)
    if match:
        subclass = match.group(1)
        group = match.group(2)
        return f"{subclass} {group}/00"
    return class_code

def main():
    print("Loading IPC definitions dataset...")
    csv_path = "classes/ipc_definitions.csv"
    if not os.path.exists(csv_path):
        print(f"Error: {csv_path} not found.")
        return
        
    df = pd.read_csv(csv_path)
    
    # Drop rows with empty definitions
    df = df.dropna(subset=['definition', 'class_code'])
    
    print("Rolling up classes to Main Group level...")
    df['main_group'] = df['class_code'].apply(roll_up_to_main_group)
    
    print(f"Total subgroups (rows): {len(df)}")
    print(f"Unique main groups (classes): {df['main_group'].nunique()}")
    
    # Training Data
    X = df['definition']
    y = df['main_group']
    
    # We use SGDClassifier for speed, memory efficiency, and scale
    print("Building model pipeline...")
    pipeline = Pipeline([
        ('tfidf', TfidfVectorizer(stop_words='english', ngram_range=(1, 2), max_features=5000)),
        ('clf', SGDClassifier(loss='log_loss', max_iter=100, class_weight='balanced', random_state=42, n_jobs=-1))
    ])
    
    print("Training model (this might take a few minutes)...")
    pipeline.fit(X, y)
    
    print("Sparsifying classifier coefficients to optimize memory footprint...")
    pipeline.named_steps['clf'].sparsify()
    
    # Export Model
    os.makedirs("models", exist_ok=True)
    model_path = "models/ipc_model.pkl"
    print(f"Saving model to {model_path}...")
    joblib.dump(pipeline, model_path)
    print("Model successfully trained and saved!")

if __name__ == "__main__":
    main()
