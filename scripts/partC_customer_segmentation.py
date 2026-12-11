
import pandas as pd
from sklearn.preprocessing import StandardScaler

# Load customer data
customers = pd.read_csv("data/customers.csv")

# Select behavioural features
features = [
    "monthly_orders",
    "avg_order_value_inr",
    "promo_share",
    "late_night_share"
]

X = customers[features]

# Standardise features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Display results
print("Original feature means:")
print(X.mean())

print("\nOriginal feature standard deviations:")
print(X.std())

print("\nStandardised feature means:")
print(pd.DataFrame(X_scaled, columns=features).mean().round(4))

print("\nStandardised feature standard deviations:")
print(pd.DataFrame(X_scaled, columns=features).std().round(4))

print("\nScaled data shape:", X_scaled.shape)

print("\nTask 1, Step 3 completed successfully.")


from sklearn.cluster import KMeans
from sklearn.metrics import pairwise_distances
import numpy as np

# Calculate pairwise distances between all customers
distance_matrix = pairwise_distances(X_scaled)

results = []

# Test K values from 2 to 7
for k in range(2, 8):

    kmeans = KMeans(
        n_clusters=k,
        n_init=10,
        random_state=42
    )

    labels = kmeans.fit_predict(X_scaled)

    # Calculate WCSS
    wcss = kmeans.inertia_

    # Calculate Dunn Index
    unique_clusters = np.unique(labels)

    min_inter_cluster = np.inf
    max_intra_cluster = 0

    for i in unique_clusters:

        cluster_i = np.where(labels == i)[0]

        # Maximum distance within the same cluster
        intra_distances = distance_matrix[np.ix_(cluster_i, cluster_i)]

        max_intra_cluster = max(
            max_intra_cluster,
            intra_distances.max()
        )

        # Minimum distance between different clusters
        for j in unique_clusters:
            if i < j:
                cluster_j = np.where(labels == j)[0]

                inter_distances = distance_matrix[
                    np.ix_(cluster_i, cluster_j)
                ]

                min_inter_cluster = min(
                    min_inter_cluster,
                    inter_distances.min()
                )

    dunn_index = min_inter_cluster / max_intra_cluster

    results.append({
        "K": k,
        "WCSS": wcss,
        "Dunn_Index": dunn_index
    })

# Display results
results_df = pd.DataFrame(results)

print("\nK-Means Clustering Results:")
print(results_df.to_string(index=False))

print("\nTask 1, Step 4 completed successfully.")


from sklearn.decomposition import PCA

# Fit final K-Means model with K=3
final_kmeans = KMeans(
    n_clusters=3,
    n_init=10,
    random_state=42
)

customers["segment"] = final_kmeans.fit_predict(X_scaled)

# Customer segment profiles
print("\nCUSTOMER SEGMENT PROFILES")

profile = customers.groupby("segment")[features].mean().round(2)

segment_sizes = customers["segment"].value_counts().sort_index()

print("\nSegment sizes:")
print(segment_sizes)

print("\nAverage behavioural features per segment:")
print(profile)

# City distribution for each segment
print("\nCity distribution by segment:")
print(pd.crosstab(
    customers["segment"],
    customers["city"],
    normalize="index"
).round(2))

# PCA analysis
pca = PCA()
pca.fit(X_scaled)

explained_variance = pca.explained_variance_ratio_

print("\nPCA EXPLAINED VARIANCE RATIOS:")
for i, variance in enumerate(explained_variance, start=1):
    print(f"PC{i}: {variance:.4f} ({variance * 100:.2f}%)")

cumulative_variance = np.cumsum(explained_variance)

components_95 = np.argmax(cumulative_variance >= 0.95) + 1

print("\nComponents needed to explain 95% variance:", components_95)

# Two-dimensional PCA representation
pca_2d = PCA(n_components=2)
customer_pca = pca_2d.fit_transform(X_scaled)

pca_df = pd.DataFrame(
    customer_pca,
    columns=["PC1", "PC2"]
)

pca_df["segment"] = customers["segment"].values

print("\nPCA CENTROIDS:")
print(
    pca_df.groupby("segment")[["PC1", "PC2"]]
    .mean()
    .round(4)
)

print("\nTask 2 analysis completed.")