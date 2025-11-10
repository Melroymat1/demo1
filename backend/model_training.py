import pandas as pd
import numpy as np
import re, string, os, pickle, json
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, classification_report

# ------------------------------------------------------
# 1️⃣ Load dataset
# ------------------------------------------------------
data = pd.read_csv("emotions.csv")

print("✅ Dataset loaded successfully!")
print("Total records:", len(data))
print("Columns:", list(data.columns))
print("Sample:\n", data.head(3))

# ------------------------------------------------------
# 2️⃣ Clean and normalize text
# ------------------------------------------------------
def clean_text(text):
    if not isinstance(text, str):
        return ""
    text = text.lower().strip()

    # Common chat shortcuts & slang replacements
    slang_dict = {
        "u": "you", "ur": "your", "r": "are", "btw": "by the way", "idk": "i don't know",
        "imo": "in my opinion", "omg": "oh my god", "thx": "thanks", "pls": "please",
        "luv": "love", "gr8": "great", "b4": "before", "nvm": "never mind", "wtf": "what the hell",
        "brb": "be right back", "afaik": "as far as i know", "smh": "shaking my head"
    }

    for slang, full in slang_dict.items():
        text = re.sub(rf"\b{slang}\b", full, text)

    # Remove punctuation and digits
    text = re.sub(f"[{string.punctuation}]", "", text)
    text = re.sub(r"\d+", "", text)
    return text.strip()

print("🧹 Cleaning text...")
data["text"] = data["text"].apply(clean_text)
print("✅ Text cleaned!")

# ------------------------------------------------------
# 3️⃣ Split dataset
# ------------------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    data["text"], data["label"], test_size=0.2, random_state=42, stratify=data["label"]
)

# ------------------------------------------------------
# 4️⃣ Convert text to numeric features (TF-IDF)
# ------------------------------------------------------
vectorizer = TfidfVectorizer(
    max_features=5000,
    ngram_range=(1, 2),
    stop_words="english"
)
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

print("✅ TF-IDF vectorization complete!")

# ------------------------------------------------------
# 5️⃣ Define models
# ------------------------------------------------------
models = {
    "SVM": LinearSVC(),
    "NaiveBayes": MultinomialNB(),
    "LogisticRegression": LogisticRegression(max_iter=300)
}

# ------------------------------------------------------
# 6️⃣ Train models and evaluate
# ------------------------------------------------------
metrics_summary = {}
os.makedirs("models", exist_ok=True)

for name, model in models.items():
    print(f"\n🚀 Training {name}...")
    model.fit(X_train_vec, y_train)
    y_pred = model.predict(X_test_vec)

    acc = accuracy_score(y_test, y_pred)
    p, r, f1, _ = precision_recall_fscore_support(y_test, y_pred, average="weighted")

    print(f"{name} → Accuracy: {acc:.4f} | Precision: {p:.4f} | Recall: {r:.4f} | F1: {f1:.4f}")

    metrics_summary[name] = {
        "accuracy": round(acc, 4),
        "precision": round(p, 4),
        "recall": round(r, 4),
        "f1": round(f1, 4)
    }

    # Save trained model
    pickle.dump(model, open(f"models/{name.lower()}.pkl", "wb"))

# Save vectorizer
pickle.dump(vectorizer, open("models/vectorizer.pkl", "wb"))

# Save metrics for React comparison page
json.dump(metrics_summary, open("models/metrics.json", "w"), indent=4)

# ------------------------------------------------------
# 7️⃣ Display metrics summary
# ------------------------------------------------------
print("\n📊 MODEL PERFORMANCE SUMMARY:")
for model_name, m in metrics_summary.items():
    print(f"{model_name}: Accuracy={m['accuracy']} | Precision={m['precision']} | Recall={m['recall']} | F1={m['f1']}")

print("\n✅ All models trained and saved in /models directory!")
