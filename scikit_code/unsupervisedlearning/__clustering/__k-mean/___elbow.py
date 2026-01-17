"""
Idea
    K-Means needs you to choose k (number of clusters).
    If k is too small → clusters are messy.
    If k is too big → too many clusters (overfitting).
    Elbow method helps find a balance.

We check SSE (error) for different k:

    SSE = how far points are from their cluster center.
    As k increases, SSE always goes down (clusters fit better).
    At some point, adding more clusters doesn’t help much → curve bends like an elbow.
    That elbow is your best k.

Steps

    Try KMeans with k = 1,2,3… up to 10.
    Record SSE (inertia in sklearn).
    Plot k vs SSE.
    Look for the bend → that’s the “elbow”.

"""

from sklearn.cluster import KMeans
import matplotlib.pyplot as plt
import numpy as np
np.random.seed(42)
X = np.vstack([
    np.random.normal([2, 2], 0.5, size=(50, 2)),
    np.random.normal([7, 7], 0.5, size=(50, 2)),
    np.random.normal([2, 7], 0.5, size=(50, 2))
])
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