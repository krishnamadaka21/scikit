"""
Example Data (points on a line)
        A = 1
        B = 2
        C = 8
        D = 10
🌱 Step 1: Start with each point as its own cluster

    {A}, {B}, {C}, {D}

🌱 Step 2: Distances (Complete Linkage = farthest pair of points)

    Dist(A,B) = |1−2| = 1
    Dist(A,C) = |1−8| = 7
    Dist(A,D) = |1−10| = 9
    Dist(B,C) = |2−8| = 6
    Dist(B,D) = |2−10| = 8
    Dist(C,D) = |8−10| = 2

🌱 Step 3: First merge

    Smallest distance = 1 (A,B).
    Merge → {A,B}

    Now clusters: {A,B}, {C}, {D}

🌱 Step 4: Update distances (Complete Linkage → use farthest points)

    Dist({A,B}, C) = max(|1−8|, |2−8|) = max(7,6) = 7
    Dist({A,B}, D) = max(|1−10|, |2−10|) = max(9,8) = 9
    Dist(C,D) = |8−10| = 2

🌱 Step 5: Next merge

    Smallest distance = 2 (C,D).
    Merge → {C,D}
    Now clusters: {A,B}, {C,D}

🌱 Step 6: Final merge

    Dist({A,B}, {C,D}) = max(|1−8|, |1−10|, |2−8|, |2−10|)
                    = max(7,9,6,8) = 9

    So final merge at distance 9.

✅ Summary of merges (Complete Linkage):

    A and B merged at distance 1
    C and D merged at distance 2
    {A,B} and {C,D} merged at distance 9

👉 Key difference from Single Linkage:

    Single looks at nearest points → forms chains.
    Complete looks at farthest points → makes tight, compact clusters.
"""

###########################################--- 2d points ---##############################################
"""
🌱 Example Dataset (4 points in 2D)
    A = (1,1), B = (2,1), C = (8,9), D = (9,10)
"""