from collections import Counter
import json
import os
import re
from datasets import load_from_disk

VOCAB_PATH = "data/vocab.json"

def tokenize(sentence):
    sentence = sentence.lower()

    # Keep only letters, numbers and whitespace
    sentence = re.sub(r"[^a-z0-9\s]", "", sentence)

    tokens = sentence.split()

    return tokens

class Vocabulary:

    def __init__(self, min_freq=2):

        self.min_freq = min_freq

        self.word2idx = {
            "<PAD>": 0,
            "<SOS>": 1,
            "<EOS>": 2,
            "<UNK>": 3
        }

        self.idx2word = {
            0: "<PAD>",
            1: "<SOS>",
            2: "<EOS>",
            3: "<UNK>"
        }

        if os.path.exists(VOCAB_PATH):
            with open(VOCAB_PATH) as f:
                self.word2idx = json.load(f)
            self.idx2word = {i: w for w, i in self.word2idx.items()}
            return

        train_data = load_from_disk("data/flickr8k")["train"]
        all_train_captions = []
        for i in range(5):
            all_train_captions.extend(train_data[f"caption_{i}"])

        self._build_vocabulary(all_train_captions)

        with open(VOCAB_PATH, "w") as f:
            json.dump(self.word2idx, f)

    def _build_vocabulary(self, captions):

        frequencies = Counter()

        for caption in captions:
            tokens = tokenize(caption)
            frequencies.update(tokens)

        for word, freq in frequencies.items():

            if freq >= self.min_freq:

                idx = len(self.word2idx)

                self.word2idx[word] = idx
                self.idx2word[idx] = word

    def __len__(self):
        return len(self.word2idx)

    def encode(self, caption):

        tokens = tokenize(caption)

        encoded = [self.word2idx["<SOS>"]]

        for word in tokens:

            encoded.append(
                self.word2idx.get(
                    word,
                    self.word2idx["<UNK>"]
                )
            )

        encoded.append(self.word2idx["<EOS>"])

        return encoded


    def decode(self, token_ids):

        words = []

        for idx in token_ids:

            word = self.idx2word[int(idx)]

            if word == "<EOS>":
                break

            if word not in ["<PAD>", "<SOS>"]:
                words.append(word)

        return " ".join(words)