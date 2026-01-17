from sklearn.datasets import load_digits
from sklearn.manifold import TSNE
import matplotlib.pyplot as plt

# Load dataset
digits = load_digits()
X, y = digits.data, digits.target

# Apply t-SNE (reduce to 2D)
tsne = TSNE(n_components=2, random_state=42)
X_embedded = tsne.fit_transform(X)

# Plot
plt.scatter(X_embedded[:,0], X_embedded[:,1], c=y, cmap="tab10", s=10)
plt.colorbar()
plt.show()
