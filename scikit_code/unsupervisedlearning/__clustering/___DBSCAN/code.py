# import numpy as np
# from collections import deque
# import matplotlib.pyplot as plt

##########################--- 1. DBScan from Scratch (Python) ---################################

# class DBSCAN:
#     def __init__(self, eps=0.5, min_pts=5):
#         self.eps = eps
#         self.min_pts = min_pts
#
#     def fit(self, X):
#         n = X.shape[0]
#         self.labels = np.full(n, -1)  # -1 means noise
#         visited = np.zeros(n, dtype=bool)
#         cluster_id = 0
#
#         for i in range(n):
#             if visited[i]:
#                 continue
#             visited[i] = True
#             neighbors = self._region_query(X, i)
#
#             if len(neighbors) < self.min_pts:
#                 self.labels[i] = -1  # noise
#             else:
#                 # expand cluster
#                 self._expand_cluster(X, i, neighbors, cluster_id, visited)
#                 cluster_id += 1
#         return self.labels
#
#     def _region_query(self, X, idx):
#         """Find neighbors within eps"""
#         dists = np.linalg.norm(X - X[idx], axis=1)
#         print(dists)
#         return np.where(dists <= self.eps)[0]
#
#     def _expand_cluster(self, X, idx, neighbors, cluster_id, visited):
#         """Grow cluster starting from a core point"""
#         self.labels[idx] = cluster_id
#         queue = deque(neighbors)
#
#         while queue:
#             point = queue.popleft()
#             if not visited[point]:
#                 visited[point] = True
#                 point_neighbors = self._region_query(X, point)
#                 if len(point_neighbors) >= self.min_pts:
#                     queue.extend(point_neighbors)
#             if self.labels[point] == -1:  # noise → border
#                 self.labels[point] = cluster_id
#             elif self.labels[point] == -1:  # unlabeled point
#                 self.labels[point] = cluster_id
#
#
# # -------------------------
# # Example usage
# # -------------------------
#
# if __name__ == "__main__":
#     # Generate sample data
#     X = np.vstack([
#         np.random.normal([2, 2], 0.3, size=(50, 2)),
#         np.random.normal([6, 6], 0.3, size=(50, 2)),
#         np.random.normal([2, 6], 0.3, size=(50, 2))
#     ])
#
#     # Run DBSCAN
#     db = DBSCAN(eps=0.5, min_pts=5)
#     labels = db.fit(X)
#
#     # Plot result
#     plt.scatter(X[:, 0], X[:, 1], c=labels, cmap="plasma", s=50)
#     plt.title("DBSCAN Clustering")
#     plt.show()

##########################--- 2. DBScan with Scikit-Learn ---################################

import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_blobs
from sklearn.cluster import DBSCAN

# Generate sample data
X, _ = make_blobs(n_samples=200, centers=[(2, 2), (6, 6), (2, 6)], cluster_std=0.4, random_state=42)

# Run DBSCAN
db = DBSCAN(eps=0.5, min_samples=5)  # eps = radius, min_samples = min points in neighborhood
labels = db.fit_predict(X)

# Plot results
plt.scatter(X[:, 0], X[:, 1], c=labels, cmap="plasma", s=50)
plt.title("DBSCAN Clustering (scikit-learn)")
plt.show()
