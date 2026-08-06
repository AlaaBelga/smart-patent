import os
import urllib.request
import joblib
import numpy as np

# Load the model once when the module is imported
MODEL_PATH = os.path.join(os.path.dirname(__file__), 'models', 'ipc_model.pkl')
MODEL_URL = "https://huggingface.co/AlaaBelga/patent-classifier/resolve/main/ipc_model.pkl"
_model = None

def get_model():
    global _model
    if _model is None:
        if not os.path.exists(MODEL_PATH):
            print(f"Model not found locally. Downloading from Hugging Face (~477MB)...")
            os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
            urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
            print("Download complete!")
            
        _model = joblib.load(MODEL_PATH)
    return _model

def predict_classes(summary, top_k=4):
    """
    Predicts the top_k IPC Main Groups for a given patent summary
    using the trained ML classifier.
    """
    if not summary or "Résumé non" in summary:
        return []
        
    model = get_model()
    
    # Predict probabilities for the single summary
    # SGDClassifier with log_loss provides predict_proba
    probas = model.predict_proba([summary])[0]
    classes = model.classes_
    
    # Apply Domain Multiplier for Stellantis (Automotive / Mobility / EV) Bias
    # B60/B62 = Vehicles, F01-F04 = Engines, F16 = Engineering, G01/G05 = Sensors/Control, G06/G08 = Computing/Signaling, H01/H02 = Batteries/Power
    STELLANTIS_PREFIXES = ("B60", "B62", "F01", "F02", "F03", "F04", "F16", "G01", "G05", "G06", "G08", "H01", "H02")
    
    for i, cls in enumerate(classes):
        cls_str = str(cls)
        if cls_str.startswith(STELLANTIS_PREFIXES):
            probas[i] *= 3.0  # Massive artificial boost for Automotive/Mobility classes
            
    # Get the indices of the top K probabilities
    top_indices = np.argsort(probas)[::-1][:top_k]
    
    # Extract the top classes as native python strings to avoid np.str_ serialization issues
    suggested_classes = [str(classes[i]) for i in top_indices]
    
    return suggested_classes
