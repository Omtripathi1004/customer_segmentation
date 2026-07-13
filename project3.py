import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib 
from sklearn.cluster import KMeans
from sklearn.preprocessing import OneHotEncoder , StandardScaler
from sklearn.model_selection import train_test_split
# loading dataset 

df = pd.read_csv("Customer Segmentation.csv")

# basic info and checking for missing values

print(df.head())
print(df.info())
print(df.describe())
print(df.isnull().sum())

# handling missing values

df['Ever_Married'] = df['Ever_Married'].fillna(df['Ever_Married'].mode()[0])
df['Graduated'] = df['Graduated'].fillna(df['Graduated'].mode()[0])
df['Profession'] = df['Profession'].fillna(df['Profession'].mode()[0])
df['Var_1'] = df['Var_1'].fillna(df['Var_1'].mode()[0])
df['Work_Experience'] = df['Work_Experience'].fillna(df['Work_Experience'].mean())
df['Family_Size'] = df['Family_Size'].fillna(df['Family_Size'].mean())

print(df.isnull().sum())


# visualization

# 1. Age Distribution

plt.figure(figsize= (8,6))
plt.hist(df['Age'], color='skyblue', alpha = 0.7)
plt.xlabel('Age of the customers ')
plt.ylabel('Number of customer ')
plt.title("Age Distribution")
plt.savefig('age_distribution.png', bbox_inches='tight')
plt.show()

# 2. Profession count

plt.figure(figsize=(8,6))
sns.countplot(data = df , x = 'Profession')
plt.xlabel('Profession')
plt.ylabel('Number of people in that profession ')
plt.title('profession count')
plt.savefig('profession_count.png', bbox_inches='tight')
plt.show()

# 3.Spending Score Distribution 

plt.figure(figsize = (9,7))
sns.countplot(data = df , x = 'Spending_Score', hue = 'Spending_Score', palette='Set2', legend=False)
plt.xlabel("Spending Score")
plt.ylabel("Number of people with that score")
plt.title("Spending Scores distribution")
plt.savefig('spending_score_distribution.png', bbox_inches='tight')
plt.show()

# 4. Correlational Heatmap

plt.figure(figsize=(10,8))
sns.heatmap(df.corr(numeric_only= True),annot= True, cmap='coolwarm',fmt='.2f')
plt.title('Correlation Heatmap')
plt.savefig('correlation_heatmap.png', bbox_inches='tight')
plt.show()

# 5. Scatter Plot vs Spending Score

plt.figure(figsize=(8,6))

sns.scatterplot(x='Age', y='Spending_Score', data = df)
plt.xlabel("Age of the customer")
plt.ylabel("Spending Scores")
plt.title("Age vs Spending Scores")
plt.savefig('age_vs_spending.png', bbox_inches='tight')
plt.show()

# Features Engineering

df.drop(columns = ['ID','Segmentation'], inplace = True)
df = df.dropna()

object_columns = [
    'Gender',
    'Ever_Married',
    'Profession',
    'Graduated',
    'Spending_Score',
    'Var_1'
]

df= pd.get_dummies( df , columns = object_columns , drop_first= True)

X = df.copy()

# Features Scaling

scaler = StandardScaler()

X_scaled = scaler.fit_transform(X)

# Elbow Method

wcss = []

for i in range (1,11):
    kmeans = KMeans(n_clusters = i, random_state = 42)
    kmeans.fit(X_scaled)

    wcss.append(kmeans.inertia_)

plt.figure(figsize = (7,5))
plt.plot(range(1,11),wcss,marker ='o')
plt.xlabel("Number of Clusters")
plt.ylabel("WCESS")
plt.title("Elbow Method")
plt.savefig('elbow_method.png', bbox_inches='tight')
plt.show()

# model train 

kmeans = KMeans(n_clusters = 5 , random_state= 42)

clusters = kmeans.fit_predict(X_scaled)

df['Cluster'] = clusters

# cluster center

print(kmeans.cluster_centers_)

centers = scaler.inverse_transform(kmeans.cluster_centers_)

centers = pd.DataFrame( centers, columns= X.columns)

print(centers)


# PCA : It is used to remove the number of columns or inputs to a specific number without removing or reducing its importance. 

from sklearn.decomposition import PCA

pca = PCA(n_components= 2)

X_pca = pca.fit_transform(X_scaled)

# pca visualization

plt.figure(figsize=(8,6))

plt.scatter(X_pca[:,0], X_pca[:,1], c= clusters, cmap='viridis')

plt.xlabel("Pricipal Component 1")
plt.ylabel("Pricipal Component 2")

plt.title("Customer Segmentation using PCA")
plt.savefig('customer_segmentation_pca.png', bbox_inches='tight')
plt.show()

# cluster analysis

cluster_summary = df.groupby("Cluster").agg({
    "Age":"mean",
    "Work_Experience":  "mean",
    "Family_Size": "mean"
    })
print(cluster_summary)

print(df['Cluster'].value_counts())

# saving model , scaler , centers

joblib.dump(kmeans,'Customer_segmentation.pkl')
joblib.dump(scaler, "scaler_kmeans.pkl")
centers.to_csv("cluster_centers.csv", index = False)

