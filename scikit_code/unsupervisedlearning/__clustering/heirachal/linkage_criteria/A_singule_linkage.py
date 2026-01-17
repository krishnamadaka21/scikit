###########################################--- 1d points ---##############################################
"""
📌 Single Linkage (Nearest Neighbor) Example
    Example Data (points on a line)
        A = 1
        B = 2
        C = 8
        D = 10

Step 1: Start with each point as its own cluster

    {A}, {B}, {C}, {D}

Step 2: Find distances (Single Linkage = closest pair of points)

    Dist(A,B) = |1−2| = 1
    Dist(A,C) = |1−8| = 7
    Dist(A,D) = |1−10| = 9
    Dist(B,C) = |2−8| = 6
    Dist(B,D) = |2−10| = 8
    Dist(C,D) = |8−10| = 2

Step 3: First merge

    Smallest distance = 1 (A and B)
    Merge → {A,B}

    Now clusters: {A,B}, {C}, {D}

Step 4: Update distances

    Dist({A,B}, C) = min(|1−8|, |2−8|) = min(7,6) = 6
    Dist({A,B}, D) = min(|1−10|, |2−10|) = min(9,8) = 8
    Dist(C,D) = |8−10| = 2

Step 5: Second merge

    Smallest distance = 2 (C and D)
    Merge → {C,D}

    Now clusters: {A,B}, {C,D}

Step 6: Final merge

    Dist({A,B}, {C,D}) = min(7, 9, 6, 8) = 6
    Merge → {A,B,C,D}

✅ Summary

    A and B merged at distance = 1
    C and D merged at distance = 2
    {A,B} and {C,D} merged at distance = 6

👉 In Single Linkage, we always look at the nearest points between clusters.
This often creates chain-like clusters when points are spread out.
"""



