"""
Core Concepts You Must Learn

    Definition & Intuition
        DBSCAN = Density-Based Spatial Clustering of Applications with Noise
        Understand how it differs from K-Means (doesn’t need k, works with arbitrary shapes, handles noise).

    Key Parameters
        ε (Epsilon): radius of the neighborhood.
        minPts (Minimum Points): minimum number of neighbors required to form a dense region.
        Effect of these parameters on cluster formation.

    Types of Points
        Core Point: Has ≥ minPts neighbors within ε.
        Border Point: Lies within ε of a core point but has < minPts neighbors.
        Noise/Outlier: Neither core nor border.

    Algorithm Steps
        Start with an unvisited point.
        Check neighbors within ε.
        If core point → expand cluster.
        Continue until all points are visited.

Advanced Understanding for FAANG

    Parameter Selection Problem
        Why choosing ε and minPts is tricky.
        Use of k-distance graph to find the “elbow” point for ε.

    Complexity
        Naïve DBSCAN: O(n²)
        With spatial indexing (KD-tree, Ball tree): O(n log n).
        Important for scalability questions.

    Strengths vs Weaknesses
        ✅ Finds arbitrarily shaped clusters
        ✅ Robust to outliers
        ❌ Sensitive to ε, minPts
        ❌ Struggles with varying densities

    Real-World Applications
        Customer segmentation (marketing).
        Anomaly detection (fraud, cybersecurity).
        Image segmentation, spatial data (geography).

    Comparison with Other Algorithms
        K-Means vs DBSCAN: K-Means fails on non-spherical clusters; DBSCAN doesn’t need k.
        DBSCAN vs Hierarchical Clustering.
        DBSCAN vs HDBSCAN (improved version, handles varying density).

    Evaluation Metrics for Unsupervised Learning
        Silhouette score
        Davies-Bouldin index
        Adjusted Rand Index (if true labels are known)

If you learn all of the above, you’ll be prepared to:

    Explain DBSCAN in interviews (theory + intuition).
    Write working code and tune parameters.
    Compare it with other clustering algorithms (very common interview question).
    Relate it to real-world problems (FAANG loves this).
"""