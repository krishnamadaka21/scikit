"""
Example Data (points on a line)
        A = 1
        B = 2
        C = 8
        D = 10

🌱 Step 1: Start with singletons

    Clusters: {A}, {B}, {C}, {D}
    Each cluster has variance = 0 (since just one point).

🌱 Step 2: Possible merges (Ward looks at increase in SSE)

    Merge (A,B):
        Mean = (1+2)/2 = 1.5
        SSE = (1−1.5)² + (2−1.5)² = 0.25 + 0.25 = 0.5

    Merge (C,D):
        Mean = (8+10)/2 = 9
        SSE = (8−9)² + (10−9)² = 1 + 1 = 2

    Merge (A,C), (A,D), (B,C), (B,D):
        Much larger SSEs (because points are far apart).

    👉 Smallest increase in SSE = 0.5 (A,B).
    So merge A and B.

🌱 Step 3: Clusters now

    {A,B} with mean = 1.5, SSE = 0.5
    {C}, {D}

🌱 Step 4: Next merge

    Merge (C,D): SSE = 2 (we already calculated).
    So now clusters: {A,B}, {C,D}

🌱 Step 5: Final merge

    Now we check merging {A,B} and {C,D}:

        Mean = (1+2+8+10)/4 = 21/4 = 5.25

        SSE = (1−5.25)² + (2−5.25)² + (8−5.25)² + (10−5.25)²
            = 18.06 + 10.56 + 7.56 + 22.56 ≈ 58.75

    So final merge cost = 58.75

✅ Summary (Ward’s Method):

    Merge A and B first (smallest variance increase)
    Merge C and D
    Final merge {A,B} with {C,D}, with total SSE ≈ 58.75

⚖️ Comparison of all linkages for our dataset:

    Single Linkage: final merge at 6 (chains)
    Complete Linkage: final merge at 9 (compact clusters)
    Average Linkage: final merge at 7.5 (balanced)
    Centroid Linkage: final merge at 7.5 (distance between centers)
    Ward’s Method: final merge cost based on variance ≈ 58.75 (not a raw distance, but a “compactness” measure)

👉 Ward’s is usually best for spherical, equal-sized clusters (like K-Means style).

"""

###########################################--- 2d points ---##############################################
"""
🌱 Example Dataset (4 points in 2D)
    A = (1,1), B = (2,1), C = (8,9), D = (9,10)
"""