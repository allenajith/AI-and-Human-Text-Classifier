import joblib
import re

# Load model and vectorizer
model = joblib.load("model.pkl")
vectorizer = joblib.load("vectorizer.pkl")

# same cleaning function used during training
def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^a-z\s]', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

def predict_text_origin(text):
    cleaned = clean_text(text)
    vec = vectorizer.transform([cleaned])
    prediction = model.predict(vec)[0]

    # Debug: Check decision function scores (for LinearSVC)
    if hasattr(model, 'decision_function'):
        decision_score = model.decision_function(vec)[0]
        print(f"DEBUG: Prediction={prediction}, Decision Score={decision_score:.4f}")
        # Positive score means AI-generated, negative means human-written
    

    if prediction == 1:
        return "AI-generated text"
    else:
        return "Human-written text"

# Simple loop for testing
if __name__ == "__main__":
    while True:
        text = input("\nEnter text (or 'quit' to stop): ")
        if text.lower() == "quit":
            break
        print(predict_text_origin(text))
