"""
Training Data
ID	Sentence	                Class
1	"buy cheap now"	            Spam
2	"cheap offer available"	    Spam
3	"meeting at noon"       	Ham
4	"project meeting schedule"	Ham

vocabulary:(unique elements of training data)
   [buy, cheap, now, offer, available, meeting, at, noon, project, schedule]
   V(size)=10


Word Counts Per Class
    Spam documents (ID 1 & 2)
        buy: 1
        cheap: 2
        now: 1
        offer: 1
        available: 1
        Total Spam words = 6

    Ham documents (ID 3 & 4)
        meeting: 2
        at: 1
        noon: 1
        project: 1
        schedule: 1
        Total Ham words = 6

Laplace Smoothing Formula:
    P(word∣class)= (count(word in class)+1)/(total words in class+V)
    Where V=10 (vocabulary size)

P(Class∣features)∝logP(Class)+logP(f1∣Class)+logP(f2∣Class)+logP(f3∣Class)......

Since 2 documents are Spam and 2 are Ham:
    P(Spam)= 2/4=0.5,P(Ham)= 2/4=0.5

Now let’s go through the new sentence you’re classifying:
👉 "cheap meeting offer"

Step-by-step: Use Laplace smoothing
Vocabulary size
V=10
Total word count per class (before smoothing): 6 words in both Spam and Ham

Calculate Likelihoods (with smoothing)
    For Spam
        Using:P(word∣Spam)= (count in Spam+1)/(6+10)=(count+1)/16
                | Wo      | Count in Spam | Smoothed P(word | Spam) |
                | cheap   |    2          | (2+1)/16 = 3/16         |
                | meeting |    0          | (0+1)/16 = 1/16         |
                | offer   |    1          | (1+1)/16 = 2/16         |
        logP(Spam)=log(0.5),logP(cheap∣Spam)=log(3/16),logP(meeting∣Spam)=log(1/16),logP(offer∣Ham)=log(1/16)
    For Ham
        Using:P(word∣ham)= (count in ham+1)/(6+10)=(count+1)/16
                | Word    | Count in Ham | Smoothed P(word | Ham) |
                | cheap   |    0         | (0+1)/16 = 1/16        |
                | meeting |    2         | (2+1)/16 = 3/16        |
                | offer   |    0         | (0+1)/16 = 1/16        |
        logP(Ham)=log(0.5),logP(cheap∣Ham)=log(1/16),logP(meeting∣Ham)=log(3/16),logP(offer∣Ham)=log(1/16)
    Now plug these into:
    For Spam:
            log(0.5)+log(3/16)+log(1/16)+log(2/16)=−7.2181
    For Ham:
            log(0.5)+log(1/16)+log(3/16)+log(1/16)=−7.9113
    Note:You can use base-10 or natural logs, any is fine since it's a comparison.

     Final Decision
        Log-probability for Spam = -7.2181
        Log-probability for Ham = -7.9113
        Since -7.2181 > -7.9113, the predicted class is:Spam

"""
"""
Multinomial Naive Bayes
    Used for text classification with word count features (Bag-of-Words).
"""
# Example: Predict if a message is spam or ham (not spam).

from sklearn.naive_bayes import MultinomialNB
from sklearn.feature_extraction.text import CountVectorizer

# Sample dataset
texts = ["buy cheap meds", "limited offer now", "hello friend", "let’s meet today"]
labels = ['spam', 'spam', 'ham', 'ham']

# Convert text to feature vectors
vectorizer = CountVectorizer()
X = vectorizer.fit_transform(texts)
# print(X.toarray())
# Model
model = MultinomialNB()
model.fit(X, labels)

# Predict
new_text = ["cheap offer for you"]
new_X = vectorizer.transform(new_text)
# print(new_X.toarray())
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