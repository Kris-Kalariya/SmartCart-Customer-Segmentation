# 🛒 SmartCart Customer Segmentation System

## 🚀 Overview

SmartCart is a growing e-commerce platform with 2240 customers and multiple behavioral attributes including demographics, purchase history, website activity, and engagement metrics.

Currently, SmartCart applies generic marketing strategies to all customers, leading to inefficient campaigns and missed revenue opportunities.

This project builds an **AI-powered Customer Segmentation System** using Unsupervised Machine Learning to group customers into meaningful clusters based on purchasing behavior, income, engagement, and loyalty patterns.

---

## 🎯 Problem Statement

SmartCart wants to:

- Identify high-value customers
- Detect churn-prone users
- Optimize marketing spend
- Personalize campaigns
- Discover hidden behavioral patterns

Since no labeled data is available, we use **Unsupervised Learning (Clustering)**.

---

## 🧠 Solution Approach

### 1️⃣ Data Preprocessing
- Handle missing values
- Remove outliers
- Clean categorical features
- Feature engineering (Age, Tenure, Spending, Children)

### 2️⃣ Feature Engineering
Created intelligent features:
- `Age`
- `Customer_Tenure_Days`
- `Total_Spending`
- `Total_Children`

### 3️⃣ Data Transformation
- OneHotEncoding (Education, Living status)
- Standard Scaling
- PCA (3D dimensionality reduction)

### 4️⃣ Clustering
- KMeans (k=4)
- Elbow Method
- Silhouette Score

### 5️⃣ Model Deployment
- Modular ML pipeline
- Saved trained model (.pkl)
- Interactive Streamlit dashboard

---

## 📂 Project Structure

```
SmartCart-Customer-Segmentation/
│
├── data/
│ └── smartcart_customers.csv
│
├── images/
│ ├── heatmap.png
│ ├── elbow_plot.png
│ ├── silhouette_plot.png
│ ├── pca_3d.png
│ ├── cluster_characterization.png
│ └── cluster_summary.csv
│
├── models/
│
├── src/
│ ├── preprocess.py
│ ├── train.py
│ ├── predict.py
│
├── app.py
├── requirements.txt
└── README.md
```

---

## 📊 Visualizations

### 🔥 Correlation Heatmap
![Heatmap](images/heatmap.png)

### 📉 Elbow Method
![Elbow](images/elbow_plot.png)

### 📈 Silhouette Score
![Silhouette](images/silhouette_plot.png)

### 🧠 3D PCA Projection
![PCA](images/pca_3d.png)

### 💎 Cluster Characterization (Income vs Spending)
![Cluster](images/cluster_characterization.png)

---

## 📈 Business Insights

Example cluster interpretations:

- **Cluster 0 → Premium Customers**
  - High Income
  - High Spending
  - Loyal users

- **Cluster 1 → Budget Customers**
  - Low Income
  - Low Spending

- **Cluster 2 → Upsell Opportunity**
  - High Income
  - Low Spending

- **Cluster 3 → Churn Risk**
  - High Recency
  - Low Engagement

This enables targeted marketing strategies.

---

## 🛠 Tech Stack

- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Seaborn
- Streamlit
- Joblib

---

## ▶️ How to Run Locally

### 1️⃣ Install dependencies
pip install -r requirements.txt

### 2️⃣ Train Model

### 3️⃣ Run Streamlit App

---

## 🚀 Features

- End-to-end ML pipeline
- Automated preprocessing
- Cluster validation
- Interactive dashboard
- Model persistence
- Business-oriented visualization

---

## 💡 Future Improvements

- Add DBSCAN comparison
- Add RFM segmentation
- Deploy on cloud (Render / HuggingFace)
- Add automated cluster naming
- Marketing recommendation engine

---

## 👨‍💻 Author

**Kris Kalariya**  
AI/ML Engineer  
GitHub: https://github.com/Kris-Kalariya

---

⭐ If you found this project interesting, consider giving it a star!
