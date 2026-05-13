"""
Experiment 2: Document Processing for Digital Library System
(a) Tokenization and Stop-word Removal
(b) Lemmatization
(c) POS Tagging
"""

import nltk
import string

from nltk import pos_tag
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer

nltk.download('punkt')
nltk.download('punkt_tab')
nltk.download('stop_words')
nltk.download('averaged_perceptron_tagger_eng')
nltk.download('wordnet')

document = """
Machine learning algorithms are being widely used in modern computing systems.
Researchers have developed advanced methods for training neural networks efficiently.
Books on artificial intelligence cover topics like deep learning and data processing.
"""
print(document)

print("Tokenization")
tokens = word_tokenize(document.lower())

print(tokens)

print("Stop word Removal")

stop_words = set(stopwords.words('english'))
filtered_text = [word for word in tokens if word not in stop_words and word not in string.punctuation]
print(filtered_text)

print("Lemmatization")

lemmatizer = WordNetLemmatizer()
lemmatized_words = [lemmatizer.lemmatize(word) for word in filtered_text]
print(lemmatized_words)

print("POS Tagging")

pos_tags = pos_tag(lemmatized_words)
print(pos_tags)

print("\ntag legend : NN : noun , VB : verb, JJ : adjective, RB : Adverb, IN : Preposition")