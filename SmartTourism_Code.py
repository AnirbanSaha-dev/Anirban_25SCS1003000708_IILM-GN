import pandas as pd
import numpy as np
import re
import nltk

nltk.download('stopwords')

from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.metrics.pairwise import cosine_similarity  # FIXED (added space)

# ---------------------------------------------------------

df = pd.read_csv("tourism_dataset_large.csv")

# FIX: handle missing values
df.fillna("", inplace=True)

print("Dataset Loaded Successfully. Rows:", len(df))
print(df.head())

stop_words = set(stopwords.words("english"))
stemmer = PorterStemmer()

def clean_text(text):
    text = re.sub(r"[^a-zA-Z ]", " ", str(text))
    text = text.lower().split()
    text = [stemmer.stem(w) for w in text if w not in stop_words]
    return " ".join(text)

df["clean_review"] = df["review"].apply(clean_text)

df["label"] = df["rating"].apply(lambda x: 1 if x > 3 else 0)
print("\nLabel counts:\n", df["label"].value_counts())

tfidf = TfidfVectorizer(max_features=6000, ngram_range=(1, 2))
X = tfidf.fit_transform(df["clean_review"])
y = df["label"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

model = LogisticRegression(max_iter=2500)
model.fit(X_train, y_train)

pred = model.predict(X_test)
accuracy = accuracy_score(y_test, pred)

print("\n==============================")
print("Sentiment Model Accuracy:", accuracy)
print("==============================\n")

unique_places = df.drop_duplicates(subset="place").reset_index(drop=True)

unique_places["combined"] = (
    unique_places["description"] + " "
    + unique_places["category"] + " "
    + unique_places["city"] + " "
    + unique_places["state"]
)

tfidf_places = TfidfVectorizer()
place_vectors = tfidf_places.fit_transform(unique_places["combined"])

similarity_matrix = cosine_similarity(place_vectors)


def recommend(place_name, topn=5):
    if place_name not in list(unique_places["place"]):
        return ["Place Not Found! Check spelling."]

    idx = unique_places.index[unique_places["place"] == place_name][0]

    scores = list(enumerate(similarity_matrix[idx]))
    scores = sorted(scores, key=lambda x: x[1], reverse=True)

    recommended_places = []
    for i in scores[1:topn+1]:  # skip itself
        recommended_places.append(unique_places.iloc[i[0]]["place"])

    return recommended_places


def predict_sentiment(text):
    cleaned = clean_text(text)
    vector = tfidf.transform([cleaned])
    result = model.predict(vector)[0]
    return "Positive Review" if result == 1 else "Negative Review"


print("TESTING PREDICTIONS:\n")

print("Prediction 1:",
      predict_sentiment("The place was beautiful and peaceful!"))

print("Prediction 2:",
      predict_sentiment("Terrible place, dirty and crowded."))

print("\nRecommendations for 'Taj Mahal':")
print(recommend("Taj Mahal"))

print("\nRecommendations for 'Goa Beach':")
print(recommend("Goa Beach"))

print("\nProject Ready!")