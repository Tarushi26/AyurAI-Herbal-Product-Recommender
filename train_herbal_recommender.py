import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.neighbors import KNeighborsClassifier
import pickle
import os

# Load dataset
df = pd.read_csv("user_data.csv")

# Drop nulls and clean text
df.dropna(inplace=True)
text_columns = ['Gender', 'Location', 'Health_Issue', 'Recommended_Product', 'Preferred form of product']
for col in text_columns:
    df[col] = df[col].astype(str).str.strip().str.lower()

# Encode categorical columns
encoders = {}
for col in text_columns:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col])
    encoders[col] = le

# Split features and label
X = df[['Age', 'Gender', 'Location', 'Health_Issue', 'Preferred form of product']]
y = df['Recommended_Product']

# Train KNN model
model = KNeighborsClassifier(n_neighbors=3)
model.fit(X, y)

# Save model and encoders
os.makedirs("model", exist_ok=True)
with open("model/knn_model.pkl", "wb") as f:
    pickle.dump(model, f)
with open("model/label_encoders.pkl", "wb") as f:
    pickle.dump(encoders, f)

print("✅ Model and encoders saved in the 'model/' folder.")
