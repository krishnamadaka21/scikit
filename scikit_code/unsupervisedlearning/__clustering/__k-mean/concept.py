"""
1. Core Concept

    What is clustering and where K-Means fits in unsupervised learning.
    Why K-Means is called partition-based clustering.
    How the algorithm works step by step:
        Choose k clusters.
        Initialize centroids.
        Assign each point to nearest centroid.
        Update centroids (mean of assigned points).
        Repeat until convergence.

2. Mathematical Foundation

    Distance metric used (usually Euclidean).
    Objective function: minimizing Within-Cluster Sum of Squares (WCSS).
    Formula for centroid update (mean of cluster points).
    Convergence: why algorithm always converges (though sometimes to local minima).

3. Key Concepts You MUST Know

    Choice of k → Elbow method, Silhouette score, Gap statistic.
    Initialization problem → why random initialization sometimes gives bad clusters.
    Know K-Means++ initialization.
    Complexity → Time: O(n * k * d * i) (n = points, k = clusters, d = dimensions, i = iterations).
    Scaling → Why feature scaling (normalization/standardization) is important.

    Limitations:
        Assumes spherical clusters.
        Sensitive to outliers.
        Not good for varying density clusters.

4. Practical Implementation

    Implement K-Means from scratch in Python.
    Use scikit-learn implementation (KMeans class).
    Be able to visualize 2D clusters (matplotlib).
    Apply on a real dataset (Iris, customer segmentation, image compression).

5. Advanced Variants (FAANG edge)

    Mini-Batch K-Means → efficient for large datasets.
    Soft clustering vs hard clustering → compare with Gaussian Mixture Models (GMM).
    Dimensionality reduction + K-Means (PCA + clustering).

6. Interview-Level Knowledge

    You should be ready to answer:
    Explain K-Means in your own words.
    What happens if k is too large or too small?
    How do you choose initial centroids?
    Why is K-Means unsupervised, not supervised?
    Compare K-Means vs Hierarchical clustering vs DBSCAN.
    If dataset is high-dimensional, how does K-Means perform?

👉 For FAANG, they won’t just test if you can code K-Means – they want to see if you:

    Understand the math intuition,
    Know the strengths/weaknesses,
    Can compare with other clustering methods,
    Can apply it to a real-world use case (like recommendation, customer segmentation, anomaly detection, image compression).

"""