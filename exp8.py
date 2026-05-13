"""
Experiment 8: Word Sense Disambiguation (WSD)

(a) Accuracy
(b) Most Informative Features
(c) Predicted Sense
"""

import nltk
import random

from nltk.corpus import senseval
from nltk.classify import NaiveBayesClassifier
from nltk.classify.util import accuracy

# -------------------------------------------------
# DOWNLOADS
# -------------------------------------------------

nltk.download('senseval')

# -------------------------------------------------
# LOAD DATASET
# -------------------------------------------------

instances = senseval.instances('hard.pos')

print("Total Instances:", len(instances))

# -------------------------------------------------
# FEATURE EXTRACTION
# -------------------------------------------------

def extract_features(instance):

    features = {}

    # Take surrounding words
    for word in instance.context:

        if isinstance(word, tuple):

            features[word[0].lower()] = True

    return features

# -------------------------------------------------
# CREATE FEATURE SET
# -------------------------------------------------

featuresets = [
    (extract_features(inst), inst.senses[0])
    for inst in instances
]

# Shuffle data
random.shuffle(featuresets)

# -------------------------------------------------
# TRAIN TEST SPLIT
# -------------------------------------------------

split = int(0.8 * len(featuresets))

train_set = featuresets[:split]

test_set = featuresets[split:]

# -------------------------------------------------
# TRAIN NAIVE BAYES MODEL
# -------------------------------------------------

classifier = NaiveBayesClassifier.train(train_set)

# -------------------------------------------------
# (a) ACCURACY
# -------------------------------------------------

print("\n" + "=" * 50)
print("(a) ACCURACY")

acc = accuracy(classifier, test_set)

print("Accuracy:",
      round(acc * 100, 2), "%")

# -------------------------------------------------
# (b) MOST INFORMATIVE FEATURES
# -------------------------------------------------

print("\n" + "=" * 50)
print("(b) MOST INFORMATIVE FEATURES")

classifier.show_most_informative_features(10)

# -------------------------------------------------
# (c) PREDICTED SENSE
# -------------------------------------------------

print("\n" + "=" * 50)
print("(c) PREDICTED SENSE")

# Sample sentence
test_instance = instances[0]
print(test_instance)
prediction = classifier.classify(
    extract_features(test_instance)
)

print("\nPredicted Sense:")
print(prediction)