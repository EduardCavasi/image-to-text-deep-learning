from torch.utils.data import Dataset

class FlickrImageDataset(Dataset):

    def __init__(self, hf_dataset, transform):
        self.data = hf_dataset
        self.transform = transform

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):

        sample = self.data[idx]

        image = sample["image"].convert("RGB")
        image = self.transform(image)

        return image, idx