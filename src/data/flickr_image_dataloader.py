from src.data.flickr_image_dataset import FlickrImageDataset
from torch.utils.data.dataloader import DataLoader
from datasets import load_from_disk
from src.utils.encoder import get_transform

BATCH_SIZE = 32
dataset = load_from_disk("data/flickr8k")

train_data = dataset["train"]
val_data = dataset["dev"]
test_data = dataset["test"]

transform = get_transform()

train_images = FlickrImageDataset(train_data, transform)
val_images = FlickrImageDataset(val_data, transform)
test_images = FlickrImageDataset(test_data, transform)

train_loader = DataLoader(
    train_images,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=2,
    pin_memory=True
)

val_loader = DataLoader(
    val_images,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=2,
    pin_memory=True
)

test_loader = DataLoader(
    test_images,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=2,
    pin_memory=True
)