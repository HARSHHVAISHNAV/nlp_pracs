"""
Experiment 6: Resume Information Extraction System
(a) Tokenization and Stop-word Removal
(b) Lemmatization
(c) Named Entity Recognition (NER)
"""

import nltk
import spacy
import string
nltk.download('punkt')
nltk.download('stopwords')
nltk.download('wordnet')
nltk.download('maxent_ne_chunker')
nltk.download('words')
nltk.download('averaged_perceptron_tagger')
nltk.download('punkt_tab')
nltk.download('averaged_perceptron_tagger_eng')
nltk.download('maxent_ne_chunker_tab')

from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk import pos_tag, ne_chunk
from nltk.tree import Tree

nlp = spacy.load("en_core_web_sm")

# Sample resume text
resume = """
John Smith is a Software Engineer at Google India located in Bangalore.
He has experience in Python, Java, and Machine Learning.
Previously he worked at Microsoft and Amazon in New York.
He completed his B.Tech from IIT Mumbai.
"""

print("=" * 60)
print("Resume Text:")
print(resume)

# -------------------------------------------------------
# (a) Tokenization and Stop-word Removal
# -------------------------------------------------------
print("=" * 60)
print("(a) Tokenization and Stop-word Removal")

tokens = word_tokenize(resume)
stop_words = set(stopwords.words('english'))
filtered_tokens = [word for word in tokens if word.isalpha() and word not in stop_words and word not in string.punctuation]

print("Tokens:", tokens[:15], "...")
print("Filtered:", filtered_tokens)

# -------------------------------------------------------
# (b) Lemmatization
# -------------------------------------------------------
print("=" * 60)
print("(b) Lemmatization")

lemmatizer = WordNetLemmatizer()
lemmatized = [lemmatizer.lemmatize(word) for word in filtered_tokens]
print("Lemmatized:", lemmatized)

# -------------------------------------------------------
# (c) Named Entity Recognition (NER)
# -------------------------------------------------------
print("=" * 60)
print("(c) Named Entity Recognition (NER)")

# NER works best on original (non-lowercased) tokens
# NER
doc = nlp(resume)

print("\nNamed Entities:")
for ent in doc.ents:
    print(ent.text, "->", ent.label_)