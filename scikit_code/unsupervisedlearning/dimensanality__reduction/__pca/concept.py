"""
📌 What to Learn in PCA for FAANG Internships
    1. Conceptual Understanding
        What PCA is: A dimensionality reduction technique that finds new orthogonal axes (principal components).
        Why PCA: Reduce features → less noise, avoid curse of dimensionality, faster models.
        Key idea: Maximizes variance in the new components.

    2. Mathematical Foundations (interviewers love this 💯)
        Variance & Covariance matrix.
        Eigenvalues & Eigenvectors (how they relate to principal components).
        Why PCA works by projecting data on directions of maximum variance.
        Relation between SVD (Singular Value Decomposition) and PCA (common FAANG question).

    3. Implementation
        From scratch (using NumPy):
            Standardize data
            Compute covariance matrix
            Get eigenvectors & eigenvalues
            Select top-k eigenvectors
            Project data into new space
            Using scikit-learn (sklearn.decomposition.PCA):
            fit, transform, fit_transform
            Choosing n_components (variance ratio explained)

    4. Practical Uses in ML
        Preprocessing step before clustering (KMeans, DBSCAN).
        Feature compression in images (e.g., MNIST dataset).
        Noise reduction in datasets.
        Visualization of high-dimensional data in 2D/3D.
    5. FAANG-Level Expected Questions
        Explain PCA intuitively (without equations).
        Why do we need to standardize features before PCA?
        Difference between PCA and feature selection.
        PCA vs t-SNE / UMAP (for visualization).
        Real-life example: “How would you use PCA to speed up a recommendation system / NLP model?”
✅ Summary:
    For FAANG internships, don’t just memorize PCA—understand math intuition, implement from scratch, use sklearn, and know applications.
    Expect both coding + conceptual interview questions

"""