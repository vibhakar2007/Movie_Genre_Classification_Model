import pandas as pd
import tensorflow as tf
import joblib

from tensorflow.keras.utils import to_categorical


# ---------- Load Saved Objects ----------
model = tf.keras.models.load_model("genre_model.keras")
vectorizer = joblib.load("tfidf.pkl")
label_encoder = joblib.load("label_encoder.pkl")


# ---------- Load Test Data (WITH SOLUTION) ----------
test_df = pd.read_csv(
    "test_data_solution.txt",
    sep=" ::: ",
    engine="python",
    names=["id", "title", "genre", "description"]
)

# Combine text
test_df["text"] = test_df["title"].fillna("") + " " + test_df["description"].fillna("")


# ---------- Prepare Inputs ----------
X_test = vectorizer.transform(test_df["text"]).toarray()

y_true = label_encoder.transform(test_df["genre"])
y_true = to_categorical(y_true)


# ---------- Evaluate ----------
loss, accuracy = model.evaluate(X_test, y_true)

print("\n📊 MODEL EVALUATION RESULTS")
print(f"Accuracy : {accuracy * 100:.2f}%")
print(f"Loss     : {loss:.4f}")
