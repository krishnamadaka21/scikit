"""
1️⃣ What is Pruning (General Definition)?

    Pruning means removing unnecessary or unimportant parts of a structure, process, or system to make it simpler, efficient, and more effective.
    It’s a reduction/optimization technique used in many fields like ML, neural networks, trees (data structures), and even gardening 😄.
    Core idea: Cut what doesn’t matter → keep what’s essential.

2️⃣ Where Pruning is Used
    Decision Trees (ML) – remove branches to prevent overfitting.
    Neural Networks – remove neurons or connections with very small weights → faster and smaller model.
    Search Algorithms – remove paths that are guaranteed not to lead to a solution (e.g., Alpha-Beta pruning in game trees).
    Graphs / Data Structures – remove unnecessary nodes/edges to optimize.
    General Optimization – pruning steps, options, or features that don’t add value.

3️⃣ Purpose of Pruning

    Reduce complexity → simpler, smaller structures
    Increase efficiency → faster computation
    Prevent overfitting (ML) → better generalization
    Focus on essentials → discard unimportant information

4️⃣ Analogy

    Think of pruning a real tree:
    Cut tiny, weak, or dead branches → tree grows stronger and healthier.
    Same principle in algorithms or models: remove weak/irrelevant parts → system performs better.

5️⃣ Key Idea

    No matter the domain, pruning always has two steps:
        Identify unnecessary parts
        Remove them carefully
"""


"""
Pruning in Decision Tree – Simple Explanation:

👉 What is pruning?
    Pruning means cutting down parts of the decision tree that are unnecessary or too detailed, to make it simpler and better.

🎯 Why do we prune?
    To avoid overfitting.
    A fully grown decision tree can be too complex, fitting even noise or random patterns in training data.
    Pruning helps the tree generalize better to new, unseen data.

🔪 Types of Pruning:
    1. Pre-pruning (Early Stopping)
        Stop growing the tree early, before it becomes too complex.
        Example rules to stop:
            If node has less than 5 samples
            If the depth reaches a certain value (e.g., max_depth=4)
            If further split doesn't improve performance much
        ✅ Fast, simple
        ❌ Might stop too early and miss useful patterns

    2. Post-pruning (Cost Complexity Pruning)
        First, let the tree grow fully
        Then, go back and cut off branches that give little benefit
        Steps:
            Build a full tree
            Use a validation set to test accuracy
            Remove branches that don’t help much
            Keep the version of tree with best validation accuracy
        ✅ More accurate
        ❌ Slower

🌳 Simple Example

    Suppose the tree splits like this:

            [Is age > 25?]
                /      \
             Yes       No
             /           \
     [Is income > 50K?]   → [Buy: No]
        /       \
     Buy: Yes  Buy: No


    Let’s say the "income > 50K" split doesn't improve accuracy much.

    ✂️ Then we prune it:

         [Is age > 25?]
            /      \
          Yes       No
       Buy: Yes   Buy: No

    Now the tree is smaller, and still accurate.

📌 Summary:
    Term	            Meaning
    Pruning	        Removing unnecessary parts of tree
    Why?	        To reduce overfitting
    Pre-pruning	    Stop tree from growing too deep
    Post-pruning	Cut branches after full tree built
"""