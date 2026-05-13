"""
Experiment 7: Predictive Typing System using N-Gram Model

(a) Tokenization and Stop-word Removal
(b) Stemming
(c) N-Gram Model
    - Sentence Probability
    - Next Word Prediction
"""

import nltk
import string
import spacy

from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from nltk import pos_tag
from nltk.util import bigrams
from nltk.stem import PorterStemmer
from collections import Counter
nltk.download('punkt')
nltk.download('punkt_tab')
nltk.download('stopwords')

corpus = """
I will be there soon.
Let me know when you arrive.
Are you coming to the party tonight?
I am on my way home.
Please send me the location.
I will call you later.
Good morning have a great day.
See you tomorrow morning.
Let me know if you need help.
I am coming home soon.
Can you please call me?
I will be there in some time.
Machine learning is very interesting.
Natural language processing is useful.
Chatbots are becoming very popular.
Artificial intelligence is changing the world.
"""

print(corpus)

print("Tokenization")

tokens = word_tokenize(corpus.lower())
print(tokens)

print("Stop word removal")

stop_words = set(stopwords.words('english'))
filtered_text = [word for word in tokens if word not in stop_words and word not in string.punctuation]
print(filtered_text)

print("Stemming")

stemmer = PorterStemmer()
stemmed = [stemmer.stem(word) for word in filtered_text]
print(stemmed)

print("N-gram model")

print("\n bigram pairs")
bigram_pairs = list(bigrams(filtered_text))
print(bigram_pairs)

print("\n frequency")
bigram_freq = Counter(bigram_pairs)
print(bigram_freq)

print("Sentence probability")

sentence = ['let','know']

if tuple(sentence) in bigram_freq:
    print("\n Sentence probability exists" )

    print('Count:',bigram_freq[tuple(sentence)])
else:
    print("sentence probabilty does not exist or low probability")


print("\n" + "=" * 60)
print("NEXT WORD PREDICTION")

input_word = "coming"

next_words = []

for (w1, w2) in bigram_freq:

    if w1 == input_word:
        next_words.append(w2)

print(f"\nNext words after '{input_word}':")
print(next_words)