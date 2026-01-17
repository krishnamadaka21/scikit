"""
Step 1: Training Data
    Message         	    Class
    "buy cheap"	            Yes
    "buy offer"	            Yes
    "cheap offer"	        No
    "hello how are you"	    No

  Vocabulary (all unique words):
    Vocabulary=["buy","cheap","offer","hello","how","are","you"]
    So feature vectors are binary 7-length vectors indicating presence (1) or absence (0) of each word.

  Convert Training Data to Binary Vectors:
    Message	             buy	cheap	offer	hello	how  are	you	 Class
    "buy cheap"        	 1     	1	    0	    0	    0	  0	     0	 Yes
    "buy offer"     	 1	    0	    1	    0	    0	  0   	 0	 Yes
    "cheap offer"   	 0	    1	    1	    0	    0	  0 	 0	 No
    "hello how are you"	 0	    0	    0   	1	    1     1      1   No

Step 2: Prior Probabilities
    p(yes)=2/4=0.5
    p(no)=2/4=0.5

Step 3: Likelihood Probabilities with Laplace Smoothing
    Formula:
            P(w=1∣class)=(#docs where w  appears in class+1)/(#docs in class+2)

                            ---or---

            P(w=1∣class)=(count of word present in class+1)/(total class examples +2)
    Yes class: 2 samples
    No class:  2 samples
    total class examples are 2(Yes,No)
    P(w=1∣class)=(count of word present in class+1)/(2+2)=(count+1)/4
    Laplace smoothing: +1 in numerator, +2 in denominator

    | Word   | Count in Yes | P(word=1 | Yes) | Count in No | P(word=1 | No) |
    |--------|--------------|-----------------|--------------|----------------|
    | buy    | 2            | 3/4 = 0.75       | 0            | 1/4 = 0.25      |
    | cheap  | 1            | 2/4 = 0.50       | 1            | 2/4 = 0.50      |
    | offer  | 1            | 2/4 = 0.50       | 1            | 2/4 = 0.50      |
    | hello  | 0            | 1/4 = 0.25       | 1            | 2/4 = 0.50      |
    | how    | 0            | 1/4 = 0.25       | 1            | 2/4 = 0.50      |
    | are    | 0            | 1/4 = 0.25       | 1            | 2/4 = 0.50      |
    | you    | 0            | 1/4 = 0.25       | 1            | 2/4 = 0.50      |

Step 4: Test Input:
    Let’s classify:
    "buy offer" → Convert to binary vector:

    Word	Present?
    buy     	1
    cheap   	0
    offer   	1
    hello   	0
    how     	0
    are     	0
    you     	0

Binary Vector: [1, 0, 1, 0, 0, 0, 0]


Step 5: Posterior Probabilities
    P(Class∣features)∝P(Class)×P(f1∣Class)×P(f2∣Class)×P(f3∣Class).....

    For Class = Yes:

    P(Yes | x) ∝ P(Yes)
           × P(buy=1 | Yes)
           × P(cheap=0 | Yes)         = 1 - P(cheap=1 | Yes)
           × P(offer=1 | Yes)
           × P(hello=0 | Yes)         = 1 - P(hello=1 | Yes)
           × P(how=0 | Yes)
           × P(are=0 | Yes)
           × P(you=0 | Yes)

    = 0.5 × 0.75 × (1 - 0.50) × 0.50 × (1 - 0.25)^4
    = 0.5 × 0.75 × 0.50 × 0.50 × 0.75^4
    = 0.5 × 0.75 × 0.50 × 0.50 × 0.316

    Intermediate:
    = 0.5 × 0.75 = 0.375
    = 0.375 × 0.5 = 0.1875
    = 0.1875 × 0.5 = 0.09375
    = 0.09375 × 0.316 ≈ 0.0296

    → P(Yes | x) ≈ 0.0296

    For Class = No:

    P(No | x) ∝ P(No)
          × P(buy=1 | No)
          × P(cheap=0 | No)
          × P(offer=1 | No)
          × P(hello=0 | No)
          × P(how=0 | No)
          × P(are=0 | No)
          × P(you=0 | No)

    = 0.5 × 0.25 × (1 - 0.50) × 0.50 × (1 - 0.50)^4
    = 0.5 × 0.25 × 0.50 × 0.50 × 0.50^4
    = 0.5 × 0.25 × 0.50 × 0.50 × 0.0625

    Intermediate:
    = 0.5 × 0.25 = 0.125
    = 0.125 × 0.5 = 0.0625
    = 0.0625 × 0.5 = 0.03125
    = 0.03125 × 0.0625 = 0.001953

    → P(No | x) ≈ 0.00195

Final Prediction:
    P(Yes | x) ≈ 0.0296
    P(No  | x) ≈ 0.00195
    → Predicted Class: **Yes**

"""
"""
Bernoulli Naive Bayes
    Used for binary/boolean features (e.g., word present or not).
"""
# Example: Similar to above but uses binary features (presence/absence of words)

from sklearn.naive_bayes import BernoulliNB
from sklearn.feature_extraction.text import CountVectorizer

# Sample dataset
texts = ["buy cheap", "cheap offer", "hi friend", "let’s meet"]
labels = ['spam', 'spam', 'ham', 'ham']

# Binary features: presence/absence of words
vectorizer = CountVectorizer(binary=True)
X = vectorizer.fit_transform(texts)
# print(X.toarray())
# Model
model = BernoulliNB()
model.fit(X, labels)

# Predict
new_text = ["cheap friend"]
new_X = vectorizer.transform(new_text)
print(new_X.toarray())
print(model.predict(new_X))  # Output: ['spam']
"""
When using Naive Bayes with text data in scikit-learn (like in CountVectorizer), you often see something like:

    X = vectorizer.fit_transform(texts)
    This X is a sparse matrix (especially for larger datasets), and it has:
    coords (coordinates) – the positions of non-zero entries in the matrix
    values – the actual counts or binary values in those positions
    
    
    Let’s break it down simply:
        texts = ["buy cheap", "cheap offer"]
        With CountVectorizer, your vocabulary might look like:
        ['buy', 'cheap', 'offer']
        So each sentence becomes a vector:
            all words of vocabulary wii be arranged in sorted order(buy<cheap<offer)
            Text	        buy	 cheap	offer
            "buy cheap"	     1	  1	     0   
            "cheap offer"	 0	  1	     1
    Now the matrix looks like:
        [[1 1 0]
        [0 1 1]]
    Internally Stored as Sparse Matrix:
    Only store non-zero entries:
    coords (row, col) =[(0,0), (0,1), (1,1), (1,2)]
    values =    [1, 1, 1, 1] (these are word counts or presence values)
    
    X = vectorizer.fit_transform(texts)
    print(X.toarray())       # Shows full dense matrix
    print(X.nonzero())       # Shows coordinates of non-zero elements
    print(X.data)            # Shows the actual values
    
    output:
    [[1 1 0]
    [0 1 1]]
    X.nonzero() → (array([0, 0, 1, 1]), array([0, 1, 1, 2]))
    X.data     → [1 1 1 1]

"""