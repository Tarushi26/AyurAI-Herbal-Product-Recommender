import streamlit as st
import pandas as pd
import pickle
import numpy as np
import os
import matplotlib.pyplot as plt
import seaborn as sns

st.set_page_config(page_title="Herbal Recommender", page_icon="🌿", layout="wide")

# Load model and encoders
try:
    with open("model/knn_model.pkl", "rb") as f:
        model = pickle.load(f)
    with open("model/label_encoders.pkl", "rb") as f:
        encoders = pickle.load(f)
except FileNotFoundError:
    st.error("❌ Model files not found. Run train_herbal_recommender.py first.")
    st.stop()

# Load dataset for visualization
df = pd.read_csv("user_data.csv")
text_cols = ['Gender', 'Location', 'Health_Issue', 'Recommended_Product', 'Preferred form of product']
for col in text_cols:
    df[col] = df[col].astype(str).str.strip().str.lower()

# 🌿 Custom CSS for green branding
st.markdown("""
    <style>
    body {
        background-color: #f4fff4;
    }
    .main {
        background-color: #f4fff4;
    }
    h1, h2, h3 {
        color: #1e5631;
    }
    .stButton>button {
        background-color: #1e5631;
        color: white;
        border-radius: 8px;
    }
    .stButton>button:hover {
        background-color: #4caf50;
        color: white;
    }
    </style>
""", unsafe_allow_html=True)

# 🌿 App Header
st.markdown("<h1 style='text-align: center; color: #1e5631;'>🌿 Herbal Product Recommender</h1>", unsafe_allow_html=True)

# 📊 Visualizations
with st.expander("📊 View Data Visualizations"):
    col1, col2 = st.columns(2)

    with col1:
        gender_counts = df['Gender'].value_counts()
        fig1, ax1 = plt.subplots()
        ax1.pie(gender_counts, labels=gender_counts.index.str.capitalize(), autopct='%1.1f%%', startangle=90)
        ax1.set_title("Gender Distribution", color='#1e5631')
        st.pyplot(fig1)

    with col2:
        health_counts = df['Health_Issue'].value_counts().sort_values(ascending=False)
        fig2, ax2 = plt.subplots()
        sns.barplot(x=health_counts.values, y=health_counts.index.str.capitalize(), ax=ax2, palette="Greens_r")
        ax2.set_title("Top Health Issues", color='#1e5631')
        ax2.set_xlabel("Count")
        st.pyplot(fig2)

    st.markdown("### Preferred Form of Product")
    form_counts = df['Preferred form of product'].value_counts()
    fig3, ax3 = plt.subplots()
    sns.barplot(x=form_counts.index.str.capitalize(), y=form_counts.values, ax=ax3, palette="YlGn")
    ax3.set_ylabel("Count")
    ax3.set_title("Form Preferences", color='#1e5631')
    st.pyplot(fig3)

# 🧪 User Input Section
st.subheader("🧪 Enter Your Details Below")

age = st.slider("Select Age", 10, 80, 30)
gender = st.selectbox("Select Gender", encoders['Gender'].classes_)
location = st.selectbox("Location", encoders['Location'].classes_)
issue = st.selectbox("Health Concern", encoders['Health_Issue'].classes_)
form = st.selectbox("Preferred Product Form", encoders['Preferred form of product'].classes_)

if st.button("🌿 Recommend Product"):
    input_data = np.array([
        age,
        encoders['Gender'].transform([gender])[0],
        encoders['Location'].transform([location])[0],
        encoders['Health_Issue'].transform([issue])[0],
        encoders['Preferred form of product'].transform([form])[0]
    ]).reshape(1, -1)

    pred = model.predict(input_data)[0]
    product = encoders['Recommended_Product'].inverse_transform([pred])[0]

    st.markdown(f"""
    <div style='background-color: #e8f5e9; padding: 20px; border-radius: 10px; border-left: 8px solid #1e5631;'>
        <h2 style='color:#1e5631;'>🌱 Recommended Herbal Product:</h2>
        <h3 style='color:#388e3c;'>{product.capitalize()}</h3>
    </div>
    """, unsafe_allow_html=True)

