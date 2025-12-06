from flask import Flask, request, jsonify
import spacy
import joblib

app = Flask(__name__)

# Load model + vectorizer
model = joblib.load("model.pkl")
vectorizer = joblib.load("vectorizer.pkl")
nlp = spacy.load("en_core_web_sm")

@app.route("/")
def home():
    return {"message": "Spam Detection API is running"}

@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json()
    text = data.get("text", "")

    if text.strip() == "":
        return jsonify({"error": "Text is empty"}), 400

    # NLP processing
    doc = nlp(text)
    tokens = [token.lemma_.lower() for token in doc if not token.is_stop and not token.is_punct]
    processed = " ".join(tokens)

    # Vectorize
    vec = vectorizer.transform([processed])
    prediction = model.predict(vec)[0]

    return jsonify({"prediction": prediction})

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=10000)
