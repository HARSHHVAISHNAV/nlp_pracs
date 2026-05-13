"""
Experiment 3: Morphological Analyzer for Chatbot Application
(a) Tokenization and Stop-word Removal
(b) Morphological Analysis (root words using stemming + lemmatization)
(c) Word Generation (prefixes, suffixes, related forms)
"""

import nltk
import string
import spacy

from nltk import pos_tag
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.stem import PorterStemmer
from nltk.tokenize import word_tokenize
from nltk.corpus import wordnet

nltk.download("punkt")
nltk.download("punkt_tab")
nltk.download("averaged_perceptron_tagger_eng")
nltk.download("stopwords")
nltk.download("wordnet")

user_input = "I am running faster and the players are happily playing games"

print(user_input)

print("Tokenization")

tokens = word_tokenize(user_input.lower())
print(tokens)

print("Stop word removal")

stop_words = set(stopwords.words("english"))
filtered_text = [word for word in tokens if word not in stop_words and word not in string.punctuation]
print(filtered_text)

print("Morphological analysis")

stemmer = PorterStemmer()
lemmatizer = WordNetLemmatizer()

print(f"{'Word':<20}    {'Stem':<20}    {'Lemma':<20}")
print("-"*60)
for word in filtered_text:
    stem = stemmer.stem(word)
    lemma = lemmatizer.lemmatize(word, pos='v')
    print(f"{word:<20}    {stem:<20}    {lemma:<20}")


print("Word Generation")

for word in filtered_text:
    synsets = wordnet.synsets(word)
    if synsets:
        synonyms = set()
        for syn in synsets[:-2]:
            for lemma in syn.lemmas():
                synonyms.add(lemma.name().replace('_',' '))
        synonyms.discard(word)
        print(f"\nWord: {word}")
        print(f"\nRelated Words: {list(synonyms)[:5]}")
    else:
        print("Not found")