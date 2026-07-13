# Customer Segmentation Clustering Project

This project performs unsupervised machine learning to segment customers into distinct groups using **K-Means Clustering** and **Principal Component Analysis (PCA)**. It contains a complete pipeline starting from data cleaning and exploration up to model evaluation and export.

## 📋 Table of Contents
* [Overview](#overview)
* [Dataset Description](#dataset-description)
* [Pipeline Architecture](#pipeline-architecture)
* [Visualizations](#visualizations)
* [Output Artifacts](#output-artifacts)
* [How to Run](#how-to-run)

---

## 🔍 Overview
Understanding customer behavior is crucial for tailored marketing strategies and product personalization. This project segments customers using multi-dimensional demographic and spending behavioral data. The segments are analyzed by computing their profile characteristics (e.g., mean Age, Work Experience, and Family Size) for each cluster.

---

## 📊 Dataset Description
The model reads customer data from `Customer Segmentation.csv` consisting of:
* **Numerical Features**: `Age`, `Work_Experience`, `Family_Size`.
* **Categorical Features**: `Gender`, `Ever_Married`, `Graduated`, `Profession`, `Spending_Score`, `Var_1`.
* **Identifiers/Target Labels**: `ID`, `Segmentation` (dropped during feature selection to enable unsupervised clustering).

---

## ⚙️ Pipeline Architecture

1. **Exploratory Data Analysis (EDA)**: Prints basic dataframe info, statistical descriptions, and checks for missing values.
2. **Missing Value Imputation**: 
   * Categorical columns (`Ever_Married`, `Graduated`, `Profession`, `Var_1`) are imputed using their respective **mode**.
   * Numerical columns (`Work_Experience`, `Family_Size`) are imputed using their respective **mean**.
3. **Data Visualization**: Generates charts to understand demographics and feature relationships.
4. **Feature Encoding**: Categorical features are converted into numerical representation using **One-Hot Encoding** (`pd.get_dummies` with `drop_first=True`).
5. **Feature Scaling**: Scaled using **StandardScaler** to ensure all features contribute equally to the cluster distances.
6. **Elbow Method (Optimal $K$ Selection)**: Runs K-Means for $k \in [1, 10]$ and plots the **Within-Cluster Sum of Squares (WCSS)** to find the "elbow" point.
7. **Model Fitting**: Trains a K-Means model with **5 clusters** (determined as optimal).
8. **Dimensionality Reduction**: Utilizes **PCA** (2 components) to project the high-dimensional clusters onto a 2D scatter plot for visualization.
9. **Cluster Profiling**: Groups the data by the computed cluster and calculates the mean characteristics of each group.

---

## 📈 Visualizations
The script generates the following visual insights (built with `matplotlib` and `seaborn`):
1. **Age Distribution** (Histogram)
2. **Profession Distribution** (Count Plot)
3. **Spending Score distribution** (Count Plot)
4. **Feature Correlation Heatmap**
5. **Age vs. Spending Score** (Scatter Plot)
6. **Elbow Curve** (WCSS over $K$)
7. **PCA Projection of Clusters** (2D Scatter Plot)

---

## 💾 Output Artifacts
After execution, the following files are saved to the workspace:
* **`Customer_segmentation.pkl`**: The trained K-Means model.
* **`scaler_kmeans.pkl`**: The fitted `StandardScaler` used to scale feature inputs.
* **`cluster_centers.csv`**: The inverse-scaled center coordinates of the 5 clusters, showing average feature values per cluster.

---

## 🚀 How to Run

### Prerequisites
Make sure you have the required libraries installed:
```bash
pip install pandas numpy matplotlib seaborn scikit-learn joblib
```

### Run the Script
Execute the script using Python:
```bash
python project3.py
```
*(Note: To run the script in a headless terminal context without displaying pop-up plot windows, set the `MPLBACKEND` environment variable to `Agg` before running).*
