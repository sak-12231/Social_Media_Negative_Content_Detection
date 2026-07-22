import pandas as pd

df = pd.read_csv("dataset/labeled_data.csv")

print(df.shape)
print(df.columns)
print(df.head())