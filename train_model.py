import pandas as pd
import joblib
import os
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)


# STEP 1: Load Dataset

print("Loading dataset...")

df = pd.read_csv("dataset/cleaned_data.csv")


df = df.sample(n=1000, random_state=42)

print("Dataset Loaded Successfully!")
print("Shape:", df.shape)

# STEP 2: Select Features & Target

X = df["clean_text"]

y = df["class"]


# STEP 3: Convert Text to Numbers


print("\nApplying TF-IDF Vectorization...")

vectorizer = TfidfVectorizer(max_features=500)

X = vectorizer.fit_transform(X)

print("Vectorization Completed!")


# STEP 4: Split Dataset

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.40,
    random_state=42
)

print("\nTraining Samples :", X_train.shape[0])
print("Testing Samples  :", X_test.shape[0])


# STEP 5: Train Model


print("\nTraining Naive Bayes Model...")

model = MultinomialNB()

model.fit(X_train, y_train)

print("Model Trained Successfully!")


# STEP 6: Prediction


y_pred = model.predict(X_test)


# STEP 7: Evaluation


accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(
    y_test,
    y_pred,
    average="weighted",
    zero_division=0
)
recall = recall_score(y_test, y_pred, average="weighted")
f1 = f1_score(y_test, y_pred, average="weighted")

print("\n==============================")
print(" MODEL PERFORMANCE")
print("==============================")

print(f"Accuracy : {accuracy*100:.2f}%")
print(f"Precision: {precision*100:.2f}%")
print(f"Recall   : {recall*100:.2f}%")
print(f"F1 Score : {f1*100:.2f}%")


# STEP 8: Classification Report


print("\nClassification Report\n")

print(classification_report(y_test, y_pred, zero_division=0))

# STEP 9: Confusion Matrix


cm = confusion_matrix(y_test, y_pred)

print("\nConfusion Matrix\n")

print(cm)

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm
)

disp.plot(cmap="Blues")

plt.title("Confusion Matrix")

plt.show()


# STEP 10: Save Model


os.makedirs("models", exist_ok=True)

joblib.dump(model, "models/model.pkl")
joblib.dump(vectorizer, "models/vectorizer.pkl")

print("\nModel Saved Successfully!")

print("Location:")
print("models/model.pkl")
print("models/vectorizer.pkl")

accuracy_percent = accuracy * 100

with open("models/accuracy.txt", "w") as f:
    f.write(f"{accuracy_percent:.2f}")