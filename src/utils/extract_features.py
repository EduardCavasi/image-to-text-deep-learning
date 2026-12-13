import os
import torch
from tqdm.auto import tqdm

from src.utils.encoder import get_encoder
from src.data.flickr_image_dataloader import train_loader, val_loader, test_loader

FEATURE_DIR = "data/feature_maps"

def extract_features(dataloader, split_name):
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    
    all_features = []
    all_image_ids = []

    encoder = get_encoder(device)

    with torch.inference_mode():

        for images, image_ids in tqdm(
            dataloader,
            desc=f"Extracting {split_name}"
        ):

            images = images.to(device, non_blocking=True)

            feature_maps = encoder(images)

            # (B, 2048, 7, 7) -> (B, 49, 2048)
            features = feature_maps.flatten(2).transpose(1, 2)

            # Move to CPU and store
            all_features.append(features.cpu())
            all_image_ids.extend(image_ids)

    # Combine all batches
    all_features = torch.cat(all_features, dim=0)

    # Save everything together
    save_path = os.path.join(
        FEATURE_DIR,
        f"{split_name}_features.pt"
    )

    torch.save(
        {
            "image_ids": all_image_ids,
            "features": all_features
        },
        save_path
    )

    print(f"\nSaved: {save_path}")
    print("Number of images:", len(all_image_ids))
    print("Feature tensor shape:", all_features.shape)
    print(
        "Storage size:",
        round(os.path.getsize(save_path) / (1024**3), 2),
        "GB"
    )

    return all_features

if __name__ == "__main__":
    os.makedirs(FEATURE_DIR, exist_ok=True)

    extract_features(train_loader, "train")
    extract_features(val_loader, "val")
    extract_features(test_loader, "test")