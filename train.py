import argparse
import random
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split

from src.data import CTDataset
from src.model import UNet


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def main():
    parser = argparse.ArgumentParser(description="Train the liver lesion U-Net.")
    parser.add_argument("--images", default="data/images")
    parser.add_argument("--masks", default="data/masks")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--validation-split", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", default="models/unet.pth")
    args = parser.parse_args()

    if args.epochs < 1 or args.batch_size < 1:
        parser.error("--epochs and --batch-size must be positive.")
    if not 0 <= args.validation_split < 1:
        parser.error("--validation-split must be in [0, 1).")

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dataset = CTDataset(args.images, args.masks)

    val_size = int(len(dataset) * args.validation_split)
    train_size = len(dataset) - val_size
    if train_size == 0:
        raise ValueError("Not enough samples for the selected validation split.")

    if val_size:
        train_set, val_set = random_split(
            dataset, [train_size, val_size],
            generator=torch.Generator().manual_seed(args.seed)
        )
        val_loader = DataLoader(val_set, batch_size=args.batch_size, shuffle=False)
    else:
        train_set, val_loader = dataset, None

    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True)
    model = UNet().to(device)
    criterion = nn.BCELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)

    for epoch in range(args.epochs):
        model.train()
        train_loss = 0.0
        for images, masks in train_loader:
            images, masks = images.to(device), masks.to(device)
            optimizer.zero_grad()
            predictions = model(images)
            loss = criterion(predictions, masks)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * images.size(0)

        train_loss /= len(train_loader.dataset)
        message = f"Epoch {epoch + 1}/{args.epochs} - train loss: {train_loss:.4f}"

        if val_loader:
            model.eval()
            val_loss = 0.0
            with torch.no_grad():
                for images, masks in val_loader:
                    images, masks = images.to(device), masks.to(device)
                    val_loss += criterion(model(images), masks).item() * images.size(0)
            val_loss /= len(val_loader.dataset)
            message += f" - validation loss: {val_loss:.4f}"

        print(message)

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), output_path)
    print(f"Saved model weights to: {output_path.resolve()}")


if __name__ == "__main__":
    main()
