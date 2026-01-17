"""
🌱 Example Dataset (4 points in 2D)
    A = (1,1), B = (2,1), C = (8,9), D = (9,10)

We’ll compute distances using Euclidean distance:

    d((x1,y1),(x2,y2)) = √((x1−x2)² + (y1−y2)²)

Step 1: Distance Matrix

    Dist(A,B) = √((1−2)²+(1−1)²) = √1 = 1
    Dist(A,C) = √((1−8)²+(1−9)²) = √(49+64) = √113 ≈ 10.63
    Dist(A,D) = √((1−9)²+(1−10)²) = √(64+81) = √145 ≈ 12.04
    Dist(B,C) = √((2−8)²+(1−9)²) = √(36+64) = √100 = 10
    Dist(B,D) = √((2−9)²+(1−10)²) = √(49+81) = √130 ≈ 11.40
    Dist(C,D) = √((8−9)²+(9−10)²) = √2 ≈ 1.41

Step 2: Apply Different Linkages

    1. Single Linkage (nearest neighbor)

        Closest pair = (A,B) = 1   and   (C,D) = 1.41
        First merges: {A,B}, {C,D}
        Final merge = min distance between {A,B} and {C,D}
                     = min(10.63, 12.04, 10, 11.40)
                    = 10


    2. Complete Linkage (farthest neighbor)

        First merges are same: {A,B}, {C,D}
        Final merge = max distance between {A,B} and {C,D}
                    = max(10.63, 12.04, 10, 11.40) = 12.04

    3. Average Linkage

        Distance({A,B},{C,D}) = average of all 2×2 distances:
        (10.63 + 12.04 + 10 + 11.40)/4 = 44.07/4 ≈ 11.02

    4. Centroid Linkage

        Centroid of {A,B} = (1.5, 1)
        Centroid of {C,D} = (8.5, 9.5)
        Distance = √((1.5−8.5)²+(1−9.5)²) = √(49+72.25) = √121.25 ≈ 11.01
"""

#################--- wards_method
"""
🌱 Example Points
        A = (1,1),  B = (2,1),  C = (8,9),  D = (9,10)
        Ward’s method doesn’t just look at distances — instead, it asks:

👉 “If I merge these two clusters, how much will the total variance (SSE) inside clusters increase?”
    It always picks the merge with the smallest increase in variance.


────────────────────────────
Step 1: Start with singletons
────────────────────────────
Clusters: {A}, {B}, {C}, {D}

SSE = 0   (since each cluster has one point)


────────────────────────────
Step 2: Possible merges
────────────────────────────

Merge (A,B):
Centroid = (1.5, 1)
SSE = (1−1.5)² + (1−1)² + (2−1.5)² + (1−1)²
    = 0.25 + 0 + 0.25 + 0
    = 0.5

Merge (C,D):
Centroid = (8.5, 9.5)
SSE = (8−8.5)² + (9−9.5)² + (9−8.5)² + (10−9.5)²
    = 0.25 + 0.25 + 0.25 + 0.25
    = 1.0

Merge (A,C):
Centroid = (4.5, 5)
SSE ≈ 65   (large)

👉 Smallest increase = 0.5 → merge A and B


────────────────────────────
Step 3: New clusters
────────────────────────────
Clusters = {A,B}, {C}, {D}
Total SSE = 0.5


────────────────────────────
Step 4: Next merge
────────────────────────────
Merge (C,D):
SSE = 1.0   (small)

Merge ({A,B},C):  ≈ 90   (large)
Merge ({A,B},D):  ≈ 100  (large)

👉 Best choice = merge C and D

Clusters = {A,B}, {C,D}
Total SSE = 0.5 + 1.0 = 1.5


────────────────────────────
Step 5: Final merge
────────────────────────────
Clusters = {A,B} and {C,D}

Centroid of {A,B,C,D} = (5, 5.25)

SSE calculations:

A = (1,1):   (1−5)² + (1−5.25)² = 16 + 18.06 = 34.06
B = (2,1):   (2−5)² + (1−5.25)² = 9 + 18.06  = 27.06
C = (8,9):   (8−5)² + (9−5.25)² = 9 + 14.06  = 23.06
D = (9,10):  (9−5)² + (10−5.25)²= 16 + 22.56 = 38.56

Total SSE = 34.06 + 27.06 + 23.06 + 38.56 = 122.75

Increase in SSE = 122.75 − 1.5 = 121.25


────────────────────────────
✅ Ward’s Method Result
────────────────────────────
- Merge A and B first  (cost = 0.5)
- Merge C and D next   (cost = 1.0)
- Merge {A,B} with {C,D} last (cost = 121.25)


────────────────────────────
🌟 Simple Intuition
────────────────────────────
Ward’s method doesn’t care about the nearest or farthest point.

It asks:
👉 “If I combine these groups, how much worse will my cluster compactness get?”

So it prefers tight, round clusters (like K-Means).

"""

"""
Summary (2D Example Results)

    Single Linkage: final merge = 10
    Complete Linkage: final merge = 12.04
    Average Linkage: final merge = 11.02
    Centroid Linkage: final merge = 11.01
    Ward’s Method: based on variance, much larger cost (~180 in this case
"""
