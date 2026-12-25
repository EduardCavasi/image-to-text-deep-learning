import math

import torch
import torch.nn as nn
from tqdm.auto import tqdm

from src.data.caption_dataloader import get_loaders
from src.utils.transformer_decoder import TransformerDecoder

EPOCHS = 20
LR = 3e-4
WARMUP = 0.05
CLIP = 5.0
WEIGHT_DECAY = 0.1
LABEL_SMOOTHING = 0.1
CKPT = "data/transformer_decoder.pt"
PATIENCE = 5

def run_epoch(model, loader, criterion, device, desc, optimizer=None, scheduler=None):
    training = optimizer is not None
    model.train(training)
    total, n = 0.0, 0

    with torch.set_grad_enabled(training):
        bar = tqdm(loader, desc=desc)
        for feats, caps in bar:
            feats, caps = feats.to(device), caps.to(device)
            target = caps[:, 1:]

            logits = model(feats, caps)
            loss = criterion(logits.flatten(0, 1), target.reshape(-1))

            if training:
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), CLIP)
                optimizer.step()
                scheduler.step()

            total += loss.item()
            n += 1
            bar.set_postfix(loss=f"{total / n:.3f}")

    return total / n


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_loader, val_loader, _, vocab = get_loaders()

    model = TransformerDecoder(len(vocab)).to(device)
    criterion = nn.CrossEntropyLoss(ignore_index=vocab.word2idx["<PAD>"])
    train_criterion = nn.CrossEntropyLoss(ignore_index=vocab.word2idx["<PAD>"], label_smoothing=LABEL_SMOOTHING)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, LR, total_steps=EPOCHS * len(train_loader), pct_start=WARMUP, cycle_momentum=False
    )

    print("Device:", device)
    print("Vocab size:", len(vocab))
    print("Train samples:", len(train_loader.dataset), f"({len(train_loader)} batches)")
    print("Val samples:", len(val_loader.dataset), f"({len(val_loader)} batches)")
    print("Batch size:", train_loader.batch_size)
    print("Parameters:", sum(p.numel() for p in model.parameters()))
    print(f"Epochs: {EPOCHS} | lr: {LR} | clip: {CLIP} | weight_decay: {WEIGHT_DECAY}")
    print("Checkpoint:", CKPT)
    print()

    best_val = float("inf")
    current_patience = 0

    for epoch in range(1, EPOCHS + 1):
        stop = False
        tag = f"Epoch {epoch}/{EPOCHS}"
        train_loss = run_epoch(model, train_loader, train_criterion, device, f"{tag} train", optimizer, scheduler)
        val_loss = run_epoch(model, val_loader, criterion, device, f"{tag} val  ")

        saved = val_loss < best_val
        if saved:
            best_val = val_loss
            torch.save(model.state_dict(), CKPT)
            current_patience = 0
        else:
            current_patience += 1
            stop = current_patience >= PATIENCE

        print(
            f"{tag}: "
            f"train {train_loss:.3f} (ppl {math.exp(train_loss):.1f}) | "
            f"val {val_loss:.3f} (ppl {math.exp(val_loss):.1f})"
            f"{' | saved' if saved else ''}\n"
        )

        if stop:
            break


if __name__ == "__main__":
    main()
