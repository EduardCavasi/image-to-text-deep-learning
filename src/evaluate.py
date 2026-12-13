import sys

import torch
from datasets import load_from_disk
from nltk.translate.bleu_score import corpus_bleu

from src.models.decoder import Decoder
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


if __name__ == "__main__":
    split = sys.argv[1] if len(sys.argv) > 1 else "test"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    vocab = Vocabulary()
    model = Decoder(len(vocab)).to(device)
    model.load_state_dict(torch.load(CKPT, map_location=device, weights_only=True))

    scores, hyps = evaluate(model, vocab, split, device)
    print(scores)
    print("Example:", " ".join(hyps[0]))
