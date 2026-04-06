from flask import Flask, request, render_template
import joblib
import re

app = Flask(__name__)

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
    return "AI-generated text" if prediction == 1 else "Human-written text"

@app.route("/", methods=["GET", "POST"])
def index():
    text = ""
    result = ""
    if request.method == "POST":
        text = request.form.get("text", "")
        if text.strip():
            result = predict_text_origin(text)
        else:
            result = "Please enter some text to analyze."
    return render_template("index.html", text=text, result=result)


if __name__ == "__main__":
    app.run(debug=True)

