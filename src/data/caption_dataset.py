from typing import Literal

from torch.utils.data.dataset import Dataset
import torch

from src.utils.tokenizer import Vocabulary
from datasets import load_from_disk

class CaptionDataset(Dataset):

    def __init__(self, split: Literal["train", "val", "test"], vocab: Vocabulary = None):
        saved_features = torch.load(
            f"data/feature_maps/{split}_features.pt",
            map_location="cpu",
            weights_only=True
        )
        self.features = saved_features["features"]

        dataset = load_from_disk("data/flickr8k")
        data = dataset["dev" if split == "val" else split]
        assert len(data) == len(self.features)

        self.vocab = vocab or Vocabulary()

        captions = [data[f"caption_{i}"] for i in range(5)]

        self.samples = [
            (image_idx, captions[caption_idx][image_idx])
            for image_idx in range(len(data))
            for caption_idx in range(5)
        ]

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):

        image_idx, caption = self.samples[idx]

        image_features = self.features[image_idx]

        encoded_caption = torch.tensor(
            self.vocab.encode(caption),
            dtype=torch.long
        )

        return image_features, encoded_caption
