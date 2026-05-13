"""
Experiment 5: Spell-Checking Module for Online Examination System
(a) Tokenization and Stop-word Removal
(b) Stemming
(c) Edit Distance for Spell Correction
"""

import nltk
import string

from nltk import pos_tag
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import PorterStemmer
from nltk.stem import WordNetLemmatizer
from nltk.metrics.distance import edit_distance

nltk.download('punkt')
nltk.download('punkt_tab')
nltk.download('stopwords')
nltk.download('words')

exam_text = "The studant answerred the queston corectly and submited the asignment on time"

print(exam_text)

print("Tokenization")

tokens = word_tokenize(exam_text)
print(tokens)

print("Stop word removal")

stop_words = set(stopwords.words('english'))
filtered_text = [word for word in tokens if word not in stop_words and word not in string.punctuation]
print(filtered_text)

print('Stemming')

stemmer = PorterStemmer()
filtered = [stemmer.stem(word) for word in filtered_text]
print(filtered)

print('Edit distance - spell correction')

candidates = ["student","The",
    "answered",
    "question",
    "correctly",
    "submitted","assignment","time"]
for word in filtered_text:
    if word not in candidates:
        min_distance = float('inf')
        correction = ''
        
        for correct_word in candidates:
            distance = edit_distance(word,correct_word)
    
            if distance < min_distance:
                min_distance = distance
                correction = correct_word
        print(f"Misspelled Word:{word}")
        print(f"Suggested Word:{correction}")
        print(f"Edit distance:{min_distance}")
    else:
        continue