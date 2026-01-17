"""
:

🌳 What is Divisive Clustering?

    It is a "Top-Down" approach to clustering.
    You start with all data points in one big cluster.
    Then, you divide (split) that cluster into smaller clusters step by step until every point is its own cluster (or until you stop earlier).

🆚 Difference from Agglomerative
    Agglomerative (Bottom-Up): Start with each point as its own cluster → keep merging.
    Divisive (Top-Down): Start with one big cluster → keep splitting.

🔑 Simple Steps of Divisive (DIANA)

    Put all data points in one cluster.
    Find the cluster that is least homogeneous (too spread out / not similar).
    Split that cluster into two smaller clusters.
        Points that are most dissimilar → go to a new cluster.
        Remaining points → stay in the old cluster.
    Repeat steps 2–3 until:
        Every point is alone, or
        You reach the number of clusters you want.

📌 Example (with numbers)

    Say we have points: {1, 2, 3, 20, 21}
        Step 1: Put them all together → {1, 2, 3, 20, 21}
        Step 2: Notice {1, 2, 3} are close, but {20, 21} are far away → split →
            Cluster A = {1, 2, 3}
            Cluster B = {20, 21}
        Step 3: Check again:
            {1, 2, 3} is still tight → keep it.
            {20, 21} is also tight → keep it.
        ✅ Final clusters = {1, 2, 3}, {20, 21}

👉 So basically:

    Agglomerative = Build Up
    Divisive = Break Down
"""
######--it doesn't have direct sk code

"""
################---dendrogram
Start: {1,2,3,4,5,6}   <-- root
Split: {1,2,3}, {4,5,6}
Split again: {1,2}, {3}, {4,5}, {6}

           ALL
          /   \
      {1,2,3} {4,5,6}
      /   \      /   \
   {1,2}  {3} {4,5}  {6}

"""