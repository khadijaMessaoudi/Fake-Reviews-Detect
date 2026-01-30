import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, roc_curve, auc
import pickle


sns.set_theme(style="whitegrid")


RESULTS_DIR = "results"
os.makedirs(RESULTS_DIR, exist_ok=True)


csv_path = r"C:\Users\MSI\Desktop\projetML\amazon_vfl_reviews.csv"
df = pd.read_csv(csv_path)

print("Colonnes disponibles :", df.columns)


TEXT_COL = "review"  # ✅ colonne existante dans ton CSV


df = df.dropna(subset=[TEXT_COL, "rating"])  # enlever lignes vides
df = df[df["rating"] != 3]                   # supprimer avis neutres
df["deceptive"] = df["rating"].apply(lambda x: 1 if x <= 2 else 0)


plt.figure(figsize=(6,4))
sns.countplot(x="deceptive", data=df)
plt.title("Distribution des classes (0 = REAL, 1 = FAKE)")
plt.tight_layout()
plt.savefig(f"{RESULTS_DIR}/class_distribution.png", dpi=300)
plt.close()


df["review_length"] = df[TEXT_COL].astype(str).apply(len)

plt.figure(figsize=(8,5))
sns.histplot(
    data=df,
    x="review_length",
    hue="deceptive",
    bins=50
)
plt.title("Longueur des reviews")
plt.xlabel("Nombre de caractères")
plt.ylabel("Fréquence")
plt.tight_layout()
plt.savefig(f"{RESULTS_DIR}/review_length.png", dpi=300)
plt.close()


X = df[TEXT_COL].astype(str)
y = df["deceptive"]


X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)


tfidf = TfidfVectorizer(
    stop_words="english",
    max_df=0.95,
    min_df=3,
    ngram_range=(1, 3)
)

Xtr = tfidf.fit_transform(X_train)
Xte = tfidf.transform(X_test)


model = LogisticRegression(
    class_weight="balanced",
    max_iter=1000
)
model.fit(Xtr, y_train)


feature_names = tfidf.get_feature_names_out()
coefficients = model.coef_[0]

top_fake = sorted(zip(coefficients, feature_names))[-15:]
top_real = sorted(zip(coefficients, feature_names))[:15]

plt.figure(figsize=(10,6))
plt.barh([w for _, w in top_fake], [c for c, _ in top_fake])
plt.title("Top mots associés aux FAKE reviews")
plt.xlabel("Poids")
plt.tight_layout()
plt.savefig(f"{RESULTS_DIR}/top_fake_words.png", dpi=300)
plt.close()

plt.figure(figsize=(10,6))
plt.barh([w for _, w in top_real], [abs(c) for c, _ in top_real])
plt.title("Top mots associés aux REAL reviews")
plt.xlabel("Poids")
plt.tight_layout()
plt.savefig(f"{RESULTS_DIR}/top_real_words.png", dpi=300)
plt.close()

# =========================
# 11. Évaluation du modèle
# =========================
y_pred = model.predict(Xte)
y_proba = model.predict_proba(Xte)[:, 1]

print("\nClassification Report :\n")
print(classification_report(y_test, y_pred))

# =========================
# 12. Matrice de confusion
# =========================
cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(6,5))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
plt.title("Matrice de confusion")
plt.xlabel("Prédit")
plt.ylabel("Réel")
plt.tight_layout()
plt.savefig(f"{RESULTS_DIR}/confusion_matrix.png", dpi=300)
plt.close()


fpr, tpr, _ = roc_curve(y_test, y_proba)
roc_auc = auc(fpr, tpr)

plt.figure(figsize=(6,5))
plt.plot(fpr, tpr, label=f"AUC = {roc_auc:.2f}")
plt.plot([0,1], [0,1], linestyle="--")
plt.title("ROC Curve")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.legend()
plt.tight_layout()
plt.savefig(f"{RESULTS_DIR}/roc_curve.png", dpi=300)
plt.close()


with open("model.pkl", "wb") as f:
    pickle.dump(model, f)

with open("vectorizer.pkl", "wb") as f:
    pickle.dump(tfidf, f)

print("✅ Modèle, vectorizer et images sauvegardés dans /results")


while True:
    comment = input("\nEnter a review (or exit): ")
    if comment.lower() == "exit":
        break

    vec = tfidf.transform([comment])
    proba = model.predict_proba(vec)[0]

    print(f"REAL probability : {proba[0]:.2f}")
    print(f"FAKE probability : {proba[1]:.2f}")

    if proba[1] >= 0.6:
        print("🟥 FAKE review")
    else:
        print("🟩 REAL review")
