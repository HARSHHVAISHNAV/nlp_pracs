"""
Experiment 1: Text Preprocessing for Email Classification
(a) Tokenization and Stop-word Removal
(b) Stemming
(c) POS Tagging
"""

import nltk
import string

from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from nltk import pos_tag

nltk.download("punkt")
nltk.download("punkt_tab")
nltk.download("stopwords")
nltk.download("averaged_perceptron_tagger_eng")

# Sample customer email
email = """
Dear Support Team, I am unable to login to my account since yesterday.
I have tried resetting my password but the issue persists. Please help me resolve this problem quickly.
"""

print("Original email:")
print(email)


print("Tokenization")

tokens = word_tokenize(email.lower())
print(tokens)

print("Stop word removal")

stop_words = set(stopwords.words('english'))
filtered_tokens = [word for word in tokens if word not in stop_words and word not in string.punctuation]
print(filtered_tokens)

print("Stemming")

stemmer = PorterStemmer()
stemmed_words = [stemmer.stem(word) for word in filtered_tokens]
print(stemmed_words)

print("POS tagging")

pos_tags = pos_tag(filtered_tokens)
print(pos_tags)

print("\ntag legend : NN : noun , VB : verb, JJ : adjective, RB : Adverb, IN : Preposition")