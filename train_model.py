import pandas as pd
import tensorflow as tf
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import LabelEncoder
from tensorflow.keras.utils import to_categorical

train_df = pd.read_csv(
    "train_data.txt",
    sep=" ::: ",
    engine="python",
    names=["id", "title", "genre", "description"]
)
train_df["text"] = train_df["title"].fillna("") + " " + train_df["description"].fillna("")

label_encoder = LabelEncoder()
y = label_encoder.fit_transform(train_df["genre"])
y = to_categorical(y)

vectorizer = TfidfVectorizer(
    max_features=25000,
    ngram_range=(1, 2),
    stop_words="english"
)

X = vectorizer.fit_transform(train_df["text"]).toarray()

model = tf.keras.Sequential([
    tf.keras.layers.Dense(512, activation="relu", input_shape=(X.shape[1],)),
    tf.keras.layers.Dropout(0.3),
    tf.keras.layers.Dense(256, activation="relu"),
    tf.keras.layers.Dropout(0.3),
    tf.keras.layers.Dense(y.shape[1], activation="softmax")
])

model.compile(
    optimizer="adam",
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()

model.fit(
    X,
    y,
    epochs=10,
    batch_size=32,
    validation_split=0.1
)

model.save("genre_model.keras")
joblib.dump(vectorizer, "tfidf.pkl")
joblib.dump(label_encoder, "label_encoder.pkl")

print("✅ Model training completed and saved successfully")
