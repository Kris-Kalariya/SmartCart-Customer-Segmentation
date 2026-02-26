import streamlit as st
import pandas as pd
import os

from src.train import train_model
from src.predict import predict_cluster

st.set_page_config(page_title="SmartCart Segmentation", layout="wide")

st.title("🛒 SmartCart Customer Segmentation System")
st.markdown("AI-powered clustering system for customer intelligence")

menu = st.sidebar.selectbox("Navigation", ["Train Model", "Upload & Predict", "View Visualizations"])

# ---------------------------------------------------------
# TRAIN MODEL
# ---------------------------------------------------------
if menu == "Train Model":

    st.subheader("Train Clustering Model")

    if st.button("Start Training"):
        train_model()
        st.success("✅ Model trained successfully!")
        st.balloons()

# ---------------------------------------------------------
# UPLOAD & PREDICT
# ---------------------------------------------------------
elif menu == "Upload & Predict":

    st.subheader("Upload Customer CSV File")

    uploaded_file = st.file_uploader("Upload CSV", type=["csv"])

    if uploaded_file:

        df = pd.read_csv(uploaded_file)
        st.write("### Uploaded Data Preview")
        st.dataframe(df.head())

        if st.button("Predict Clusters"):

            df_clustered = predict_cluster(df)
            st.write("### Clustered Data (After Cleaning)")
            st.dataframe(df_clustered.head())

            st.success("✅ Clustering Completed Successfully!")

# ---------------------------------------------------------
# VIEW VISUALIZATIONS
# ---------------------------------------------------------
elif menu == "View Visualizations":

    st.subheader("Model Visualizations")

    image_files = [
        "heatmap.png",
        "elbow_plot.png",
        "silhouette_plot.png",
        "pca_3d.png",
        "cluster_characterization.png"
    ]

    for img in image_files:
        img_path = os.path.join("images", img)
        if os.path.exists(img_path):
            st.image(img_path, caption=img, use_container_width=True)
        else:
            st.warning(f"{img} not found. Train model first.")