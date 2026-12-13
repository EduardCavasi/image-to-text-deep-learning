from torch.utils.data.dataloader import DataLoader
import torch
from torch.nn.utils.rnn import pad_sequence
from src.data.caption_dataset import CaptionDataset
from src.utils.tokenizer import Vocabulary

BATCH_SIZE = 32
PAD_IDX = 0

def collate_fn(batch):

    features, captions = zip(*batch)

    features = torch.stack(features)

    captions = pad_sequence(
        captions,
        batch_first=True,
        padding_value=PAD_IDX
    )

    return features, captions

def get_loaders(batch_size=BATCH_SIZE, num_workers=0):
    vocab = Vocabulary()

    def make(split, shuffle):
        return DataLoader(
            CaptionDataset(split, vocab),
            batch_size,
            shuffle=shuffle,
            num_workers=num_workers,
            collate_fn=collate_fn
        )

    return (
        make("train", True),
        make("val", False),
        make("test", False),
        vocab
    )

if __name__ == "__main__":
    train_dataloader, val_dataloader, test_dataloader, vocab = get_loaders()

    features, captions = next(iter(train_dataloader))

    print("Feature shape:", features.shape)
    print("Caption shape:", captions.shape)

    print("Encoded caption:", captions[0].tolist())

    print(
        "Decoded caption:",
        vocab.decode(captions[0].tolist())
    )
