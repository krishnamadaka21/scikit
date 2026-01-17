"""
C4.5 is an improved version of the ID3 decision tree algorithm. It is used for classification and builds decision trees based on information gain ratio instead of just information gain.
this is just like id3 but in c4.5 we uses gain ratio
Simple Explanation of C4.5:
    Start with all the data at the root.
    At each step:
        Check all attributes (features).
        For each attribute, calculate Information Gain Ratio.
        Choose the attribute with the highest Gain Ratio.
        Split the data based on that attribute's values.
        Repeat this process recursively for each split until:
        All data in a node belongs to the same class (pure).
        Or no more attributes are left.
        Create leaf nodes with the class label that occurs most frequently.
    information gain ratio:
            Gain Ratio = Information Gain / Split Info

1. Entropy of the whole dataset (before split)

        This shows the impurity (how mixed the class labels are).
                Entropy(S) = - Σ [ p_i * log2(p_i) ]
        Where:
                    S = dataset (or subset)
                    p_i = proportion of class i in S
2. Information Gain (IG) of splitting on an attribute:

            Information Gain – Measures the reduction in entropy after a split
                IG(S, A) = Entropy(S) - Σ [ ( |S_v| / |S| ) * Entropy(S_v) ]
            Where:
                A = feature we split on
                S_v = subset of S where feature A has value v
                |S_v| = number of samples in that subset
                |S| = total number of samples
3. Split Information (SplitInfo)

    This measures how evenly the data is split:
        SplitInfo(S, A) = - Σ ( |Sv| / |S| ) * log2( |Sv| / |S| )
        Where:
            S = full dataset
            Sv = subset of S when attribute A takes value v

4. Information Gain Ratio

    GainRatio(S, A) = InformationGain(S, A) / SplitInfo(S, A)

for more about it
https://chatgpt.com/c/68746394-f0c4-8011-848b-4a5e9b4a328b in harimadaka

"""