import pandas as pd
import numpy as np
import os
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

from .preprocess import preprocess_data

def train_model():

    print("Starting training...")

    # -------------------------
    # Load Dataset
    # -------------------------
    df = pd.read_csv("data/smartcart_customers.csv")
    df = preprocess_data(df)

    # Create images folder
    os.makedirs("images", exist_ok=True)
    os.makedirs("models", exist_ok=True)

    # -------------------------
    # Encoding
    # -------------------------
    cat_cols = ['Education', 'Living_With']

    encoder = OneHotEncoder(sparse_output=False)
    encoded = encoder.fit_transform(df[cat_cols])

    encoded_df = pd.DataFrame(
        encoded,
        columns=encoder.get_feature_names_out(cat_cols),
        index=df.index
    )

    df_model = pd.concat([df.drop(columns=cat_cols), encoded_df], axis=1)

    # -------------------------
    # Scaling
    # -------------------------
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(df_model)

    # -------------------------
    # PCA
    # -------------------------
    pca = PCA(n_components=3)
    X_pca = pca.fit_transform(X_scaled)

    # -------------------------
    # KMeans Clustering
    # -------------------------
    kmeans = KMeans(n_clusters=4, random_state=42)
    labels = kmeans.fit_predict(X_pca)

    df["Cluster"] = labels

    # -------------------------
    # Save Models
    # -------------------------
    joblib.dump(kmeans, "models/clustering_model.pkl")
    joblib.dump(scaler, "models/scaler.pkl")
    joblib.dump(pca, "models/pca.pkl")
    joblib.dump(encoder, "models/encoder.pkl")

    print("Models saved successfully.")

    # ==========================================================
    # -------------------- VISUALIZATIONS ----------------------
    # ==========================================================

    # 1️⃣ Correlation Heatmap
    corr = df_model.corr(numeric_only=True)

    plt.figure(figsize=(8,6))
    sns.heatmap(corr, cmap="coolwarm")
    plt.title("Correlation Heatmap")
    plt.tight_layout()
    plt.savefig("images/heatmap.png")
    plt.close()

    # 2️⃣ Elbow Method
    wcss = []
    for k in range(1,11):
        km = KMeans(n_clusters=k, random_state=42)
        km.fit(X_pca)
        wcss.append(km.inertia_)

    plt.figure()
    plt.plot(range(1,11), wcss, marker="o")
    plt.title("Elbow Method")
    plt.xlabel("K")
    plt.ylabel("WCSS")
    plt.savefig("images/elbow_plot.png")
    plt.close()

    # 3️⃣ Silhouette Score
    scores = []
    for k in range(2,11):
        km = KMeans(n_clusters=k, random_state=42)
        lbl = km.fit_predict(X_pca)
        scores.append(silhouette_score(X_pca, lbl))

    plt.figure()
    plt.plot(range(2,11), scores, marker="o")
    plt.title("Silhouette Score")
    plt.xlabel("K")
    plt.ylabel("Score")
    plt.savefig("images/silhouette_plot.png")
    plt.close()

    # 4️⃣ PCA 3D Plot
    fig = plt.figure()
    ax = fig.add_subplot(111, projection='3d')
    ax.scatter(X_pca[:,0], X_pca[:,1], X_pca[:,2], c=labels)
    ax.set_title("3D PCA Projection")
    plt.savefig("images/pca_3d.png")
    plt.close()

    # 5️⃣ Cluster Characterization (Income vs Spending)
    plt.figure(figsize=(8,6))
    sns.scatterplot(
        x=df["Total_Spending"],
        y=df["Income"],
        hue=df["Cluster"],
        palette="Set1"
    )
    plt.title("Cluster Characterization: Income vs Spending")
    plt.xlabel("Total Spending")
    plt.ylabel("Income")
    plt.legend(title="Cluster")
    plt.tight_layout()
    plt.savefig("images/cluster_characterization.png")
    plt.close()

    # 6️⃣ Save Cluster Summary
    cluster_summary = df.groupby("Cluster").mean(numeric_only=True)
    cluster_summary.to_csv("images/cluster_summary.csv")

    print("All visualizations saved in images/ folder.")
    print("Training Complete ✅")


if __name__ == "__main__":
    train_model()