"""
Let’s do K-Means in code both ways:
    From scratch (step by step) → to understand the internals.
    Using scikit-learn → how you’ll actually use it in projects/interviews.
"""
##########################--- 1.K-Means from Scratch (Python) ---################################
import numpy as np
import matplotlib.pyplot as plt
#
# # Generate sample data (2D points)
np.random.seed(42)
X = np.vstack([
    np.random.normal([2, 2], 0.5, size=(50, 2)),
    np.random.normal([7, 7], 0.5, size=(50, 2)),
    np.random.normal([2, 7], 0.5, size=(50, 2))
])
# print(X)
# # print(X.shape)
#
# # KMeans from scratch
# def kmeans(X, k, max_iters=100):
#     # Step 1: Randomly initialize centroids
#     rng = np.random.default_rng()
#     print(rng.choice(X.shape[0], k, replace=False))
#     centroids = X[rng.choice(X.shape[0], k, replace=False)]
#     print(centroids)
#     for _ in range(max_iters):
#         # Step 2: Assign each point to nearest centroid
#         distances = np.linalg.norm(X[:, np.newaxis] - centroids, axis=2)
#         labels = np.argmin(distances, axis=1)
#         # print(labels)
#         # Step 3: Compute new centroids
#         new_centroids = np.array([X[labels == j].mean(axis=0) for j in range(k)])
#
#         # Step 4: Check for convergence
#         if np.allclose(centroids, new_centroids):
#             break
#         centroids = new_centroids
#
#     return labels, centroids
#
#
# # Run kmeans
# labels, centroids = kmeans(X, k=3)
#
# # Visualize
# plt.scatter(X[:, 0], X[:, 1], c=labels, cmap="viridis", s=30)
# plt.scatter(centroids[:, 0], centroids[:, 1], c="red", marker="X", s=200)
# plt.title("K-Means Clustering (from scratch)")
# plt.show()

##########################--- 2. K-Means with Scikit-Learn ---################################
from sklearn.cluster import KMeans
# # import matplotlib.pyplot as plt
#
# # Fit KMeans
# kmeans = KMeans(n_clusters=3, random_state=42)
# kmeans.fit(X)
#
# # Predictions
# labels = kmeans.labels_
# centroids = kmeans.cluster_centers_
#
# # Visualize
# plt.scatter(X[:,0], X[:,1], c=labels, cmap="viridis", s=30)
# plt.scatter(centroids[:,0], centroids[:,1], c="red", marker="X", s=200)
# plt.title("K-Means Clustering (scikit-learn)")
# plt.show()
#
# # Print results
# print("Centroids:\n", centroids)


##########################--- 3. How to Choose K (Elbow Method Example) ---################################

inertia = []  # WCSS for each k
K = range(1, 10)

for k in K:
    kmeans = KMeans(n_clusters=k, random_state=42)
    kmeans.fit(X)
    inertia.append(kmeans.inertia_)

plt.plot(K, inertia, marker='o')
plt.xlabel("Number of clusters (k)")
plt.ylabel("WCSS (Inertia)")
plt.title("Elbow Method for Optimal k")
plt.show()
