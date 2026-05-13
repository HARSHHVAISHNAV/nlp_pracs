"""
Experiment 4: Text Analytics for Product Reviews
(a) Tokenization and Stop-word Removal
(b) Filtration (punctuation, numbers, short words)
(c) Unigram, Bigram, and Trigram Generation
"""

import nltk
import string
nltk.download('punkt')
nltk.download('stopwords')
nltk.download('punkt_tab')

from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from nltk.util import ngrams
from collections import Counter

# Sample product reviews
reviews = """
The product quality is very good and the delivery was fast.
I love this product. The battery life is excellent and the screen quality is amazing.
Good product but the packaging could be better. Fast delivery and great quality overall.
The product is worth the price. Quality is outstanding and delivery was quick.
"""

print("=" * 60)
print("Original Reviews:")
print(reviews)

# -------------------------------------------------------
# (a) Tokenization and Stop-word Removal
# -------------------------------------------------------
print("=" * 60)
print("(a) Tokenization and Stop-word Removal")

tokens = word_tokenize(reviews.lower())
stop_words = set(stopwords.words('english'))

# Remove stopwords (keeping punctuation for now)
tokens_no_stop = [word for word in tokens if word not in stop_words and word not in string.punctuation]
print("After Stop-word Removal:", tokens_no_stop)

# -------------------------------------------------------
# (b) Filtration
# -------------------------------------------------------
print("=" * 60)
print("(b) Filtration (removing punctuation, numbers, short words)")

filtered = [word for word in tokens_no_stop if word.isalpha() and len(word) > 2]
print("Filtered Tokens:", filtered)

# -------------------------------------------------------
# (c) Unigram, Bigram, Trigram Generation
# -------------------------------------------------------
print("=" * 60)
print("(c) N-Gram Generation")

# Unigrams
unigrams = list(ngrams(filtered, 1))
unigram_freq = Counter(unigrams)
print("\nTop 5 Unigrams:")
for gram, count in unigram_freq.most_common(5):
    print(f"  {gram[0]}: {count}")

# Bigrams
bigrams = list(ngrams(filtered, 2))
bigram_freq = Counter(bigrams)
print("\nTop 5 Bigrams:")
for gram, count in bigram_freq.most_common(5):
    print(f"  {' '.join(gram)}: {count}")

# Trigrams
trigrams = list(ngrams(filtered, 3))
trigram_freq = Counter(trigrams)
print("\nTop 5 Trigrams:")
for gram, count in trigram_freq.most_common(5):
    print(f"  {' '.join(gram)}: {count}")