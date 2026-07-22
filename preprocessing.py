import pandas as pd
import re
import nltk

nltk.download('stopwords')

from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

# Load dataset 
df = pd.read_csv("dataset/labeled_data.csv")

print("Columns:", df.columns) 

stemmer = PorterStemmer()
stop_words = set(stopwords.words("english"))

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"http\S+", "", text)
    text = re.sub(r"[^a-zA-Z\s]", "", text)
    words = text.split()
    words = [stemmer.stem(word) for word in words if word not in stop_words]
    return " ".join(words)

# Davidson dataset uses the 'tweet' column
df["clean_text"] = df["tweet"].apply(clean_text)

# Save cleaned data
df.to_csv("dataset/cleaned_data.csv", index=False)

print("✅ Preprocessing completed successfully!")
print(df[["tweet", "clean_text"]].head())

