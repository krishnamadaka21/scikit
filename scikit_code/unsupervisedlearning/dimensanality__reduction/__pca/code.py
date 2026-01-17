##########################--- 1. PCA from Scratch (Python) ---################################
import numpy as np
import matplotlib.pyplot as plt

# Step 1: Sample dataset (10 points, 3 features)
X = np.array([
    [2.5, 2.4, 1.2],
    [0.5, 0.7, 0.8],
    [2.2, 2.9, 1.5],
    [1.9, 2.2, 1.1],
    [3.1, 3.0, 2.2],
    [2.3, 2.7, 1.7],
    [2, 1.6, 0.9],
    [1, 1.1, 0.7],
    [1.5, 1.6, 0.8],
    [1.1, 0.9, 0.6]
])

# Step 2: Standardize (zero mean)
X_meaned = X - np.mean(X, axis=0)

# Step 3: Covariance matrix
cov_matrix = np.cov(X_meaned, rowvar=False)

# Step 4: Eigenvalues & eigenvectors
eigenvalues, eigenvectors = np.linalg.eigh(cov_matrix)

# Step 5: Sort eigenvalues & eigenvectors
sorted_idx = np.argsort(eigenvalues)[::-1]
eigenvalues = eigenvalues[sorted_idx]
eigenvectors = eigenvectors[:, sorted_idx]

# Step 6: Select top k eigenvectors (say k=2)
k = 2
eigenvectors_subset = eigenvectors[:, :k]

# Step 7: Project data
X_reduced = np.dot(X_meaned, eigenvectors_subset)

print("Original shape:", X.shape)
print("Reduced shape:", X_reduced.shape)
print("Eigenvalues:", eigenvalues)

# Plot reduced data
plt.scatter(X_reduced[:, 0], X_reduced[:, 1], c='blue', edgecolors='k')
plt.xlabel("PC1")
plt.ylabel("PC2")
plt.title("PCA from Scratch")
plt.show()



##########################--- 2. PCA with Scikit-Learn ---################################
# import numpy as np
# from sklearn.decomposition import PCA
# import matplotlib.pyplot as plt
#
# # Sample dataset (2D points with 3 features)
# X = np.array([
#     [2.5, 2.4, 1.2],
#     [0.5, 0.7, 0.8],
#     [2.2, 2.9, 1.5],
#     [1.9, 2.2, 1.1],
#     [3.1, 3.0, 2.2],
#     [2.3, 2.7, 1.7],
#     [2, 1.6, 0.9],
#     [1, 1.1, 0.7],
#     [1.5, 1.6, 0.8],
#     [1.1, 0.9, 0.6]
# ])
#
# # Create PCA object, reduce to 2 components
# pca = PCA(n_components=2)
# X_pca = pca.fit_transform(X)
#
# print("Original shape:", X.shape)
# print("Transformed shape:", X_pca.shape)
# print("Explained variance ratio:", pca.explained_variance_ratio_)
#
# # Plot
# plt.scatter(X_pca[:, 0], X_pca[:, 1], c='blue', edgecolors='k')
# plt.xlabel("Principal Component 1")
# plt.ylabel("Principal Component 2")
# plt.title("PCA Transformation")
# plt.show()
