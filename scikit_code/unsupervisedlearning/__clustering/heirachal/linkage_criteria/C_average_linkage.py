"""
Example Data (points on a line)
        A = 1
        B = 2
        C = 8
        D = 10
🌱 Step 1: Start with each point as its own cluster

    Clusters: {A}, {B}, {C}, {D}

🌱 Step 2: Distances (Average Linkage = average of all pairwise distances)

    Dist(A,B) = |1−2| = 1
    Dist(A,C) = |1−8| = 7
    Dist(A,D) = |1−10| = 9
    Dist(B,C) = |2−8| = 6
    Dist(B,D) = |2−10| = 8
    Dist(C,D) = |8−10| = 2

🌱 Step 3: First merge

    Smallest distance = 1 (A,B)
    Merge → {A,B}

    Now: {A,B}, {C}, {D}

🌱 Step 4: Update distances (Average of cross-pairs)

    Dist({A,B}, C) = average(|1−8|, |2−8|) = average(7,6) = 6.5
    Dist({A,B}, D) = average(|1−10|, |2−10|) = average(9,8) = 8.5
    Dist(C,D) = 2

🌱 Step 5: Next merge

    Smallest distance = 2 (C,D)
    Merge → {C,D}

    Now: {A,B}, {C,D}

🌱 Step 6: Final merge

    Dist({A,B}, {C,D}) = average of all 2×2=4 pairs:

        |1−8|=7, |1−10|=9, |2−8|=6, |2−10|=8

    Average = (7+9+6+8)/4 = 30/4 = 7.5

    So final merge = 7.5

✅ Summary (Average Linkage):

    Merge A and B at 1
    Merge C and D at 2
    Merge {A,B} and {C,D} at 7.5

"""

###########################################--- 2d points ---##############################################
"""
🌱 Example Dataset (4 points in 2D)
    A = (1,1), B = (2,1), C = (8,9), D = (9,10)
"""