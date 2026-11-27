from pathlib import Path

from ddpm.data import download_dataset, find_images


if __name__ == "__main__":
    root = download_dataset(Path("data"))
    print(f"Downloaded to {root}; found {len(find_images(root))} image files")
