import random
import sys

import matplotlib.pyplot as plt
import torch
from datasets import load_from_disk
from nltk.translate.bleu_score import corpus_bleu

from src.utils.decoder import Decoder
from src.utils.tokenizer import Vocabulary, tokenize

CKPT = "data/decoder.pt"


def evaluate(model, vocab, split, device, batch_size=64):
    feats = torch.load(
        f"data/feature_maps/{split}_features.pt",
        map_location="cpu",
        weights_only=True
    )["features"]

    data = load_from_disk("data/flickr8k")["dev" if split == "val" else split]
    captions = [data[f"caption_{i}"] for i in range(5)]
    refs = [[tokenize(c) for c in caps] for caps in zip(*captions)]

    model.eval()
    hyps = []
    for i in range(0, len(feats), batch_size):
        ids = model.generate(
            feats[i:i + batch_size].to(device),
            vocab.word2idx["<SOS>"]
        )
        hyps.extend(vocab.decode(row.tolist()).split() for row in ids)

    return {
        f"BLEU-{n}": corpus_bleu(refs, hyps, weights=(1 / n,) * n)
        for n in range(1, 5)
    }, hyps


def show_random(model, vocab, split, device):
    feats = torch.load(
        f"data/feature_maps/{split}_features.pt",
        map_location="cpu",
        weights_only=True
    )["features"]
    data = load_from_disk("data/flickr8k")["dev" if split == "val" else split]

    idx = random.randrange(len(data))
    sample = data[idx]
    refs = [sample[f"caption_{i}"] for i in range(5)]

    model.eval()
    ids = model.generate(feats[idx:idx + 1].to(device), vocab.word2idx["<SOS>"])
    pred = vocab.decode(ids[0].tolist())

    print(f"Image {idx} ({split})")
    for i, ref in enumerate(refs, 1):
        print(f"  GT {i}: {ref}")
    print(f"  Predicted: {pred}")

    plt.imshow(sample["image"])
    plt.axis("off")
    plt.title(f"Predicted: {pred}")
    plt.show()


if __name__ == "__main__":
    split = sys.argv[1] if len(sys.argv) > 1 else "test"
    mode = sys.argv[2] if len(sys.argv) > 2 else "bleu"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    vocab = Vocabulary()
    model = Decoder(len(vocab)).to(device)
    model.load_state_dict(torch.load(CKPT, map_location=device, weights_only=True))

    if mode == "random":
        show_random(model, vocab, split, device)
    else:
        scores, hyps = evaluate(model, vocab, split, device)
        print(scores)
        print("Example:", " ".join(hyps[0]))
