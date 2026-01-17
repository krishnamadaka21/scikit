"""
eps (ε) → neighborhood radius
min_samples (minPts) → minimum number of points to form a dense region

1. How to choose min_samples

    A common rule of thumb:
    min_samples = dimension of data + 1

    Example:
        For 2D data → min_samples ≈ 3–5
        For 10D data → min_samples ≈ 11
    If you expect clusters to be denser, set it higher.

2. How to choose eps

    The best way is to use the k-distance plot (also called elbow method for DBSCAN):
    Steps:
        Compute distance from each point to its k-th nearest neighbor (k = min_samples - 1).
        Sort these distances in ascending order.
        lot them → look for the “elbow” (sharp bend).
        That distance is a good candidate for eps.

"""