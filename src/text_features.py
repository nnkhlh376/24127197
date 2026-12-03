"""Quy tắc bỏ stop words đã chọn ở text/03: danh sách NLTK, tách bằng cùng tokenizer, giữ từ phủ định."""
import nltk
from nltk.corpus import stopwords

NEGATION = frozenset({'not', 'no', 'nor', "n't"})


def nltk_stopwords_tokenized():
    """Danh sách stop words NLTK, mỗi mục tách bằng word_tokenize ("didn't" -> "did", "n't") để khớp với token."""
    return frozenset(t for w in stopwords.words('english') for t in nltk.word_tokenize(w))


def stopwords_keep_negation():
    return nltk_stopwords_tokenized() - NEGATION


def remove_words(tokens, words):
    return [t for t in tokens if t not in words]
