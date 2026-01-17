"""
Example Dataset (Fruits)
    Fruit	Diameter
    Apple	7
    Apple	8
    Lemon	5
    Lemon	6
    Apple	9
Goal:
    Build a CART decision tree that can classify whether a fruit is an Apple or Lemon, based on Diameter only.

Step 1: List possible splits
    Sorted Diameter values: 5, 6, 7, 8, 9
    We try splitting between these values:
            5.5
            6.5
            7.5
            8.5
    We will calculate Gini impurity for each split and pick the best one.

Step 2: Try split at 6.5
    ➤ Left Node: Diameter ≤ 6.5
        Fruit	Diameter
        Lemon	5
        Lemon	6

    All are Lemon
        Gini = 1 - (2/2)² = 0 → pure

    ➤ Right Node: Diameter > 6.5
        Fruit	Diameter
        Apple	7
        Apple	8
        Apple	9

    All are Apple
            Gini = 1 - (3/3)² = 0 → pure

        ➤ Weighted Gini (Total 5 records):
                Gsplit= (2/5)*0+(3/5)*0 = 0

    Perfect split — Gini = 0

Step 3: Try split at 7.5
    ➤ Left Node: Diameter ≤ 7.5
        Fruit	Diameter
        Lemon	5
        Lemon	6
        Apple	7

        Classes: 2 Lemons, 1 Apple
            Gini = 1 - (2/3)² - (1/3)²
                = 1 - 0.444 - 0.111
                = 0.445

    ➤ Right Node: Diameter > 7.5
        Fruit	Diameter
        Apple	8
        Apple	9

        Classes: 2 Apples
                Gini = 1 - (2/2)² = 0

    ➤ Weighted Gini:
            Gsplit=(3/5)*0.455+(2/5)*0=0.267


Not as good as the 6.5 split.

Best Split:
    6.5 has Gini = 0 (perfect),
    7.5 has Gini = 0.267 (worse),
    So, Diameter < 6.5 is the best split.

If Diameter ≤ 6.5:
    → Lemon
Else:
    → Apple

Summary:
    CART:
        Tried all possible thresholds (5.5, 6.5, etc.),
        Calculated Gini impurity for each,
        Picked the split with lowest (best) Gini,
        Recursively repeats this at every node.
"""
"""
1) Dataset (16 fruits, 4 classes, 3 features)
(You don’t need to run code; this is just our working example.)

    Apple (A): (Diameter, Weight, Color)
         A1: (6.6, 170, Red)
         A2: (7.2, 180, Green)
         A3: (8.0, 190, Red) 
         A4: (8.5, 200, Red)
    Orange (O):
        O1: (5.5, 130, Orange)
        O2: (6.2, 140, Orange)
        O3: (6.8, 150, Orange)
        O4: (7.0, 160, Orange) ← slightly large orange
    Lime (L):
        L1: (4.5, 95, Green)
        L2: (5.0, 100, Green)
        L3: (5.3, 105, Green)
        L4: (5.8, 110, Green)
    Grape (G):
        G1: (3.0, 5, Purple)
        G2: (3.2, 6, Purple)
        G3: (3.5, 7, Purple)
        G4: (3.8, 8, Purple)

    Goal: Predict one of four classes: {Apple, Orange, Lime, Grape}.

2) Root split search (greedy)
    sort the given data based on diameter then find best threshold
    CART tries all features/thresholds. Suppose one strong candidate is:
    
        Split S₁: Diameter ≤ 6.8 (Left) vs > 6.8 (Right)
                Left (≤ 6.8): A1; O1,O2,O3; L1–L4; G1–G4
                        Counts: A=1, O=3, L=4, G=4 → 12 total
                        Gini_left = 1 − [(1/12)² + (3/12)² + (4/12)² + (4/12)²]
                                  = 1 − [1/144 + 9/144 + 16/144 + 16/144]
                                  = 1 − 42/144 = 0.708
                Right (> 6.8): A2,A3,A4; O4
                        Counts: A=3, O=1 → 4 total
                        Gini_right = 1 − [(3/4)² + (1/4)²]
                                   = 1 − (9/16 + 1/16) = 0.375

                Weighted Gini(S₁) = (12/16)0.708 + (4/16)0.375
                                  = 0.750.708 + 0.250.375 ≈ 0.625
        
        Assume S₁ is the best among all tried splits (CART actually checks many). 
        Notice both sides are mixed → the tree must keep growing.

3) Recurse on the Left child (most mixed)
    Left has {A1, O1–O3, L1–L4, G1–G4}. A natural way to reduce impurity here is to use Weight, because grapes are ultra‑light.

    Candidate S₂ (inside Left): Weight ≤ 50 vs > 50
            
            Left-Left (≤ 50): 
                    G1–G4 (all Grapes) → Gini = 0 (pure)
            Left-Right (> 50): A1; O1–O3; L1–L4
                Counts: A=1, O=3, L=4 → 8 total
                Gini = 1 − [(1/8)² + (3/8)² + (4/8)²]
                     = 1 − [1/64 + 9/64 + 16/64] = 1 − 26/64 = 0.594

            Weighted Gini(S₂) on the Left node = (4/12)*0 + (8/12)*0.594 = 0.396
            This is a big improvement from 0.708, so CART will accept S₂.

    So far:
        Root: if Diameter ≤ 6.8 → go Left
                Left: if Weight ≤ 50 → Grape (pure)
                      else → (A,O,L still mixed)
        Root: else (> 6.8) → go Right (A,O mixed)
        
4) Keep splitting Left-Right (A,O,L mixed)
    Current Left-Right set (8 items): A1; O1–O3; L1–L4.
    Try a diameter cut to separate Limes (smaller) from (Oranges + that one small Apple):

    Candidate S₃ (inside Left-Right): Diameter ≤ 6.0 vs > 6.0
            (≤ 6.0): L1–L4 (4), plus O1 (5.5) → 5 total
                    Counts: L=4, O=1 →
                    Gini = 1 − [(4/5)² + (1/5)²] = 1 − (16/25 + 1/25) = 0.32
            (> 6.0): O2 (6.2), O3 (6.8), A1 (6.6) → 3 total
                     Counts: O=2, A=1 →
                     Gini = 1 − [(2/3)² + (1/3)²] = 1 − (4/9 + 1/9) = 4/9 ≈ 0.444

    Weighted Gini(S₃) on Left-Right = (5/8)*0.32 + (3/8)*0.444
                                    = 0.200 + 0.1665 ≈ 0.367

    That’s better than 0.594, so CART takes S₃.

    Purifying these two grandchildren:
            Node (Diameter ≤ 6.0): {L=4, O=1}
                A quick Color split finishes it:
                     If Color = Orange → Orange (that single O1)
                     Else (Color = Green) → Lime (all Limes)
                → Both leaves become pure.
            Node (Diameter > 6.0): {O=2, A=1}
                Split by Color again:
                    If Color = Orange → Orange
                    Else → Apple    
                → Leaves pure.
            The entire Left side is now purified into Grape, Lime, Orange, Apple leaves using Weight, Diameter, and Color.

5) Recurse on the Right child (A,O mixed)
    Right set was {A2, A3, A4, O4}. An easy, low-impurity split here is Color:
        Candidate S₄ (inside Right): Color = Orange ?
            If Color = Orange → O4 → pure Orange
            Else → A2, A3, A4 → pure Apple
        (Any of Weight or Diameter would also work here because the apples are heavier/larger than this single orange.)

6) Final tree (conceptually)

[ Root ]  Diameter ≤ 6.8 ?
 ├─ Yes (Left)
 │   ├─ Weight ≤ 50 ? → Grape (pure)
 │   └─ Weight > 50
 │       ├─ Diameter ≤ 6.0 ?
 │       │   ├─ Color = Orange → Orange (pure)
 │       │   └─ else → Lime (pure)
 │       └─ Diameter > 6.0
 │           ├─ Color = Orange → Orange (pure)
 │           └─ else → Apple (pure)
 └─ No (Right)
     ├─ Color = Orange → Orange (pure)
     └─ else → Apple (pure)

"""