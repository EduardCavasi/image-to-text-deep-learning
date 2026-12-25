import sys

import torch

from src.evaluate import evaluate, show_random
from src.train_transformer import CKPT
from src.utils.tokenizer import Vocabulary
from src.utils.transformer_decoder import TransformerDecoder


if __name__ == "__main__":
    split = sys.argv[1] if len(sys.argv) > 1 else "test"
    mode = sys.argv[2] if len(sys.argv) > 2 else "bleu"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    vocab = Vocabulary()
    model = TransformerDecoder(len(vocab)).to(device)
    model.load_state_dict(torch.load(CKPT, map_location=device, weights_only=True))

    if mode == "random":
        show_random(model, vocab, split, device)
    else:
        scores, hyps = evaluate(model, vocab, split, device)
        print(scores)
        print("Example:", " ".join(hyps[0]))
