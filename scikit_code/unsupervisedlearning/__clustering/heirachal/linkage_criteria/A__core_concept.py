"""
🌱 What is "Linkage"?

    When we do hierarchical (agglomerative) clustering, we start with each point as its own cluster and then keep merging clusters.
    👉 To merge, we need to know "distance between clusters".
    That rule is called Linkage.

🛠️ Main Types of Linkage

    Single Linkage (Nearest Neighbor)
        Distance between two clusters = the closest pair of points (one from each cluster).
            Think: "Find the shortest bridge connecting two islands."
            🔹 Shape: Can create long, thin chains.

    Complete Linkage (Farthest Neighbor)
        Distance = the farthest pair of points (one from each cluster).
        Think: "Measure the longest bridge connecting two islands."
        🔹 Shape: Makes tight, compact clusters.

    Average Linkage
        Distance = average of all pairwise distances between points of the two clusters.
        Think: "What’s the average distance between all people in group A and all in group B?"
        🔹 Shape: Balanced clusters.

    Centroid Linkage
        Distance = distance between the centroids (centers of gravity) of the two clusters.
        🔹 Can sometimes merge clusters in a non-intuitive way.

    Ward’s Method
        Instead of distance, it merges clusters to minimize variance increase inside clusters.
        🔹 Best for forming equal-sized, compact clusters.

🌰 Super Simple Example

    Imagine 2 clusters of students:
        Group A: {1, 2}
        Group B: {8, 9}
    Distances:
        Single linkage: distance = min(2–8, 2–9, 1–8, 1–9) = 6
        Complete linkage: distance = max(2–8, 2–9, 1–8, 1–9) = 8
        Average linkage: distance = average of {6,7,7,8} = 7
        Centroid linkage: centers = (1.5 and 8.5) → distance = 7

✅ In short:

    Single → shortest bridge
    Complete → longest bridge
    Average → middle ground
    Centroid → distance between centers
    Ward → best for equal clusters
"""


