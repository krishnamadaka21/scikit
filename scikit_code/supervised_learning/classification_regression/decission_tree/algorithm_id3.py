"""
What is ID3?
    ID3 is a tree-building algorithm for classification problems. It uses Entropy and Information Gain to decide how to split the data at each node.
Key Concepts in ID3
    Entropy – Measures the impurity or randomness in data
            Entropy(S) = - Σ [ p_i * log2(p_i) ]
            Where:
                    S = dataset (or subset)
                    p_i = proportion of class i in S

    Information Gain – Measures the reduction in entropy after a split
                IG(S, A) = Entropy(S) - Σ [ ( |S_v| / |S| ) * Entropy(S_v) ]
            Where:
                A = feature we split on
                S_v = subset of S where feature A has value v
                |S_v| = number of samples in that subset
                |S| = total number of samples
ID3 Algorithm Steps
    Start with all training data.
    Calculate entropy of the current dataset.
    For each feature, calculate the information gain.
    Choose the feature with the highest gain to split.
    Split dataset into subsets based on the best feature.
    Repeat the above steps for each subset (recursively).
    Stop when:
        All instances in a node belong to the same class.
        No more features left.
        Entropy becomes 0.

Dataset

| Outlook  | Temperature | Humidity | Windy | Play |
| -------- | ----------- | -------- | ----- | ---- |
| Sunny    | Hot         | High     | False | No   |
| Sunny    | Hot         | High     | True  | No   |
| Overcast | Hot         | High     | False | Yes  |
| Rain     | Mild        | High     | False | Yes  |
| Rain     | Cool        | Normal   | False | Yes  |
| Rain     | Cool        | Normal   | True  | No   |
| Overcast | Cool        | Normal   | True  | Yes  |
| Sunny    | Mild        | High     | False | No   |
| Sunny    | Cool        | Normal   | False | Yes  |
| Rain     | Mild        | Normal   | False | Yes  |


Dataset (Simplified)
    Outlook	Play
    Sunny	No
    Sunny	No
    Overcast	Yes
    Rain	Yes
    Rain	Yes
    Rain	No
    Overcast	Yes
    Sunny	No
    Sunny	Yes
    Rain	Yes

Step 1: Calculate Entropy of entire dataset
    Total samples: 10
    "Yes": 6
    "No": 4
    Entropy(s)=-((6/10)*log(6/10)+((4/10)*log(4/10))
              =0.971
Step 2: Calculate Information Gain for each feature
    Let’s say:
        Gain(Outlook) = 0.246
        Gain(Temperature) = 0.029
        Gain(Humidity) = 0.151
        Gain(Windy) = 0.048
    Choose Outlook to split (highest gain)
Step 3: Split on Outlook:
    Sunny → Subset 1
    Overcast → Subset 2
    Rain → Subset 3
    Repeat the same entropy and gain steps recursively for each subset.

        Outlook
        /   |    \
     Sunny Overcast Rain
      /       |      \
  Humidity   Yes     Windy
   /    \            /    \
 High Normal      False   True
  No    Yes        Yes     No

Summary
    ID3 builds the tree using Information Gain.
    Entropy measures impurity; ID3 tries to reduce entropy at each step.
    Recursive splits stop when pure nodes are reached.

for more clarity follow this link
https://chatgpt.com/c/68732c17-b340-8011-aed3-fcb7a8e5644c in harimadaka chatgpt account

"""