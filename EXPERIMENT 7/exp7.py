import os
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

# Dataset is in the same EXPERIMENT 7 folder as this script
possible_paths = [
    "Mall_Customers.csv",
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "Mall_Customers.csv"),
]

file_path = next((p for p in possible_paths if os.path.isfile(p)), None)

if file_path is None:
    raise FileNotFoundError(
        "Mall_Customers.csv not found. "
        "Ensure it is in the same EXPERIMENT 7 folder as exp7.py."
    )

df = pd.read_csv(file_path)
df.columns = [c.strip() for c in df.columns]

print("Dataset loaded:", file_path)
print("Dataset shape:", df.shape)
print("Columns:", df.columns.tolist())

# Select features for clustering
features = ["Annual Income (k$)", "Spending Score (1-100)"]
missing = [c for c in features if c not in df.columns]

if missing:
    raise ValueError(
        "Expected columns were not found: " + str(missing) +
        ". Check the column names in Mall_Customers.csv."
    )

df_cluster = df[features].dropna()
X = df_cluster.to_numpy()

# Standardise features before clustering
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Elbow Method to find optimal number of clusters
inertia_values = []
k_range = range(1, 11)

for k in k_range:
    km = KMeans(n_clusters=k, random_state=42, n_init=10)
    km.fit(X_scaled)
    inertia_values.append(km.inertia_)

# Plot the Elbow Curve
plt.figure(figsize=(8, 5))
plt.plot(list(k_range), inertia_values, marker="o")
plt.title("Elbow Method — Optimal Number of Clusters")
plt.xlabel("Number of Clusters (k)")
plt.ylabel("Inertia (Within-cluster Sum of Squares)")
plt.grid(True)
plt.tight_layout()
plt.show()

# Apply K-Means with k=5 (optimal based on elbow curve)
n_clusters = 5
model = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
clusters = model.fit_predict(X_scaled)
centres = scaler.inverse_transform(model.cluster_centers_)

# Display results
print("\nK-Means Clustering Results")
print("--------------------------")
print("Number of clusters:", n_clusters)
print("Cluster labels assigned:", clusters)
print("\nCluster centres (Annual Income, Spending Score):")
print(centres.round(2))
print("\nInertia:", round(model.inertia_, 4))

cluster_counts = pd.Series(clusters).value_counts().sort_index()
print("\nNumber of customers in each cluster:")
print(cluster_counts.to_string())

# Scatter plot of clusters
plt.figure(figsize=(9, 6))
scatter = plt.scatter(X[:, 0], X[:, 1], c=clusters, cmap="viridis", s=80, alpha=0.8)
plt.scatter(
    centres[:, 0], centres[:, 1],
    marker="X", s=250, color="red", label="Cluster Centres"
)
plt.xlabel("Annual Income (k$)")
plt.ylabel("Spending Score (1-100)")
plt.title("K-Means Customer Segmentation — 5 Clusters")
plt.legend()
plt.colorbar(scatter, label="Cluster")
plt.tight_layout()
plt.show()
