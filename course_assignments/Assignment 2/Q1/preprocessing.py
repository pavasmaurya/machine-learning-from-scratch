import numpy as np
import pandas as pd
from collections import Counter
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer


class Tokenization:
    def __init__(self, texts, add_special_tokens=True, min_freq=1,
                 remove_stopwords=False, do_stemming=False,
                 use_bigrams=False, handle_negations=False):
        self.min_freq = min_freq
        self.add_special_tokens = add_special_tokens
        self.remove_stopwords = remove_stopwords
        self.do_stemming = do_stemming
        self.use_bigrams = use_bigrams
        self.handle_negations = handle_negations
        self.stop_words = set(stopwords.words("english")) if remove_stopwords else set()
        self.stemmer = PorterStemmer() if do_stemming else None
        self.max_len = 0
        self.build_vocab(texts)

    def preprocess_text(self, text):
        text = text.lower()
        text = re.sub(r"[^a-z0-9\s]", "", text)
        tokens = text.split()
        if self.remove_stopwords:
            tokens = [w for w in tokens if w not in self.stop_words]
        if self.do_stemming:
            tokens = [self.stemmer.stem(w) for w in tokens]
        return tokens

    def handle_negations_tokens(self, tokens, window=3):
        negation_words = {
            "not", "no", "never", "none", "nothing", "nowhere",
            "neither", "nor", "hardly", "scarcely", "barely",
            "isnt", "wasnt", "werent", "arent", "dont", "didnt", "doesnt",
            "cant", "couldnt", "shouldnt", "won't", "wouldnt", "havent", "hasnt", "hadnt"
        }

        negated_tokens = []
        i = 0
        while i < len(tokens):
            word = tokens[i]
            if word in negation_words:
                for j in range(1, window + 1):
                    if i + j < len(tokens):
                        negated_tokens.append(f"NOT_{tokens[i+j]}")
                negated_tokens.append(word)
                i += window
            else:
                negated_tokens.append(word)
                i += 1
        return negated_tokens

    def feature_engineering(self, tokens):
        if self.handle_negations:
            tokens = self.handle_negations_tokens(tokens)

        if self.use_bigrams and len(tokens) > 1:
            bigrams = [f"{tokens[i]}_{tokens[i+1]}" for i in range(len(tokens)-1)]
            tokens = tokens + bigrams  # concatenate unigrams + bigrams

        return tokens

    def build_vocab(self, texts):
        counter = Counter()
        self.max_len = 0
        for text in texts:
            tokens = self.preprocess_text(text)
            tokens = self.feature_engineering(tokens)
            counter.update(tokens)
            self.max_len = max(self.max_len, len(tokens))

        words = [w for w, c in counter.items() if c >= self.min_freq]
        words.sort()
        self.idx2word = ["<PAD>", "<UNK>"] if self.add_special_tokens else []
        self.idx2word.extend(words)
        self.word2idx = {w: i for i, w in enumerate(self.idx2word)}

    def encode(self, tokens):
        unk = self.word2idx.get("<UNK>")
        return [self.word2idx.get(t, unk) for t in tokens]

    def pad_and_clip(self, indices):
        pad_idx = self.word2idx["<PAD>"]
        if len(indices) > self.max_len:
            return indices[:self.max_len]
        return indices + [pad_idx] * (self.max_len - len(indices))

    def decode(self, indices):
        return [self.idx2word[i] for i in indices]

    def transform(self, texts):
        encoded = [self.encode(self.feature_engineering(self.preprocess_text(t))) for t in texts]
        return [self.pad_and_clip(e) for e in encoded]

    def vocab_size(self):
        return len(self.idx2word)

    def return_max_len(self):
        return self.max_len

    def get_pad_idx(self):
        return self.word2idx.get("<PAD>", 0)
