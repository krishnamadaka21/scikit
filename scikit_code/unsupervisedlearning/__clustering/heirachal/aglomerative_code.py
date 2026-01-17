#########################################---- all linkages ----#######################################
# import numpy as np
# import matplotlib.pyplot as plt
# from sklearn.cluster import AgglomerativeClustering
#
# # Sample data (2D for clarity)
# X = np.array([
#     [1, 2],
#     [2, 2],
#     [8, 8],
#     [9, 8]
# ])
#
# # Try all linkage types
# linkages = ["single", "complete", "average", "ward"]
#
# plt.figure(figsize=(10, 8))
#
# for i, link in enumerate(linkages, 1):
#     # Create model
#     model = AgglomerativeClustering(n_clusters=2, linkage=link, metric="euclidean")
#
#     # Fit and get cluster labels
#     labels = model.fit_predict(X)
#
#     # Plot results
#     plt.subplot(2, 2, i)
#     plt.scatter(X[:, 0], X[:, 1], c=labels, cmap="rainbow")
#     plt.title(f"Agglomerative ({link} linkage)")
#
# plt.tight_layout()
# plt.show()

#########################################---- dendrogram & scatter plot ----#######################################
import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import AgglomerativeClustering
from scipy.cluster.hierarchy import dendrogram, linkage

# Create a larger dataset (3 groups)
X = np.vstack([
    np.random.normal([2, 2], 0.5, size=(10, 2)),
    np.random.normal([8, 8], 0.5, size=(10, 2)),
    np.random.normal([2, 8], 0.5, size=(10, 2))
])

# ---------------------------
# 1. Dendrogram (theory part)
# ---------------------------
Z = linkage(X, method="ward")  # ward linkage for compact clusters
print(Z)
plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
dendrogram(Z, truncate_mode="lastp", p=12, show_leaf_counts=True)
plt.title("Hierarchical Clustering Dendrogram (Ward)")
plt.xlabel("Cluster Index")
plt.ylabel("Distance")

# ---------------------------
# 2. Agglomerative (sklearn)
# ---------------------------
model = AgglomerativeClustering(n_clusters=3, linkage="ward")
labels = model.fit_predict(X)

plt.subplot(1, 2, 2)
plt.scatter(X[:, 0], X[:, 1], c=labels, cmap="rainbow", s=50)
plt.title("Agglomerative Clustering Result (3 clusters)")
plt.xlabel("Feature 1")
plt.ylabel("Feature 2")

plt.tight_layout()
plt.show()
