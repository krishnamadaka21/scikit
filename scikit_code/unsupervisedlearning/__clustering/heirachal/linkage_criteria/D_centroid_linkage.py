"""
Example Data (points on a line)
        A = 1
        B = 2
        C = 8
        D = 10

🌱 Step 1: Start with singletons

    Clusters: {A}, {B}, {C}, {D}

🌱 Step 2: First merge

    Dist(A,B) = 1 (smallest) → merge {A,B}
    Centroid of {A,B} = (1+2)/2 = 1.5

    Now: {AB=1.5}, {C=8}, {D=10}

🌱 Step 3: Update distances (Centroid rule = distance between cluster centers)

    Dist({AB}, C) = |1.5−8| = 6.5
    Dist({AB}, D) = |1.5−10| = 8.5
    Dist(C,D) = |8−10| = 2

🌱 Step 4: Next merge

    Smallest = 2 (C,D) → merge {C,D}
    Centroid of {C,D} = (8+10)/2 = 9

    Now: {AB=1.5}, {CD=9}

🌱 Step 5: Final merge

    Dist({AB}, {CD}) = |1.5−9| = 7.5

✅ Summary (Centroid Linkage):

    Merge A and B at distance 1 (centroid = 1.5)
    Merge C and D at distance 2 (centroid = 9)
    Merge {AB} and {CD} at distance 7.5

⚖️ Now let’s compare all four so far:

    Single Linkage: 6 (nearest neighbor)
    Complete Linkage: 9 (farthest neighbor)
    Average Linkage: 7.5 (mean of all distances)
    Centroid Linkage: 7.5 (distance between centers)

👉 Notice: Average and Centroid both gave 7.5 in this dataset, but in general they can differ.

"""

###########################################--- 2d points ---##############################################
"""
🌱 Example Dataset (4 points in 2D)
    A = (1,1), B = (2,1), C = (8,9), D = (9,10)
"""