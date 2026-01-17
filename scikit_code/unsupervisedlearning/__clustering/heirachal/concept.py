"""
✅ What you must know for interviews

    Concept & Intuition
        What hierarchical clustering is and how it differs from K-Means / DBSCAN.
        The two approaches:
            Agglomerative (bottom-up) → start with each point as a cluster, merge step by step.
            Divisive (top-down) → start with one cluster, split step by step.

    Linkage Criteria (Core Interview Point)
        Single linkage → min distance between points in clusters.
        Complete linkage → max distance.
        Average linkage → average pairwise distance.
        Ward’s method → minimizes variance (often best for compact clusters).
    Dendrograms
        How to read and cut a dendrogram to get clusters.
        How dendrograms help when the number of clusters isn’t known in advance.
    Complexity & Limitations
        Time complexity: O(n^2 log n)   → not scalable for huge data.
        Sensitive to outliers & choice of linkage method.

🔥 What you should know for FAANG-level edge

    Comparison with Other Clustering
        When to use Hierarchical vs K-Means vs DBSCAN.
        Example:
            Hierarchical → small datasets, when you need hierarchy insight.
            K-Means → large, spherical clusters.
            DBSCAN → arbitrary shapes, noise handling.
    Applications
        Text clustering (document similarity).
        Bioinformatics (gene/protein similarity).
        Customer segmentation when hierarchy matters.
    Implementation (Code)
        Using SciPy (scipy.cluster.hierarchy) and scikit-learn (AgglomerativeClustering).
        Be able to show how to generate and cut dendrograms.
    Math Behind Distance Metrics
        Euclidean, Manhattan, Cosine distance.
        Why choice of distance affects results.

🚀 What FAANG interviewers might test

    Conceptual Question:
        “Why would you prefer hierarchical clustering over K-Means?”
    Problem-Solving:
        Given a dataset, choose linkage type and justify.
    Coding:
        Implement Agglomerative clustering on a small dataset, draw dendrogram, cut at threshold = k clusters.
    Critical Thinking:
        “Hierarchical clustering has O(n^2) complexity. How would you handle 1M data points?” (expected: mention sampling, approximate clustering, hybrid methods).

👉 So, for FAANG-level prep:

    Must: Concept, linkage methods, dendrograms, limitations.
    Good-to-have: Applications + Python code practice.
    FAANG-edge: Complexity analysis + compare with other clustering methods.
"""