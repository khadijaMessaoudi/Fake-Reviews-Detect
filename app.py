from flask import Flask, render_template, request
import pickle

# Charger le modèle et le vectorizer sauvegardés
with open("model.pkl", "rb") as f:
    model = pickle.load(f)

with open("vectorizer.pkl", "rb") as f:
    tfidf = pickle.load(f)

app = Flask(__name__)

@app.route("/", methods=["GET", "POST"])
def index():
    result = None
    if request.method == "POST":
        review = request.form["review"]
        review_vec = tfidf.transform([review])
        proba = model.predict_proba(review_vec)[0]

        result = {
            "review": review,
            "prob_real": f"{proba[0]:.2f}",
            "prob_fake": f"{proba[1]:.2f}",
            "label": "FAKE" if proba[1] >= 0.6 else "REAL"
        }

    return render_template("index.html", result=result)

if __name__ == "__main__":
    app.run(debug=True)
