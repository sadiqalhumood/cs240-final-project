import argparse
import os
import sys
import time

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import torchvision
import torchvision.transforms as transforms


def get_dataloaders(data_dir: str, batch_size: int, num_workers: int = 4):
    transform_train = transforms.Compose(
        [
            transforms.RandomHorizontalFlip(),
            transforms.RandomCrop(32, padding=4),
            transforms.ToTensor(),
            transforms.Normalize((0.4914, 0.4822, 0.4465),
                                 (0.2023, 0.1994, 0.2010)),
        ]
    )

    trainset = torchvision.datasets.CIFAR10(
        root=data_dir, train=True, download=True, transform=transform_train
    )

    trainloader = DataLoader(
        trainset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )

    return trainloader


def get_model(device: torch.device):
    model = torchvision.models.resnet18(num_classes=10)
    model.to(device)
    return model


def parse_args():
    parser = argparse.ArgumentParser(
        description="CS240 Gemini Baseline: Disk-only checkpointing on CIFAR-10"
    )
    parser.add_argument("--data_dir", type=str, default="./data",
                        help="Path to CIFAR-10 data")
    parser.add_argument("--epochs", type=int, default=5,
                        help="Number of training epochs")
    parser.add_argument("--batch_size", type=int, default=128,
                        help="Batch size")
    parser.add_argument("--lr", type=float, default=0.1,
                        help="Learning rate")
    parser.add_argument("--momentum", type=float, default=0.9,
                        help="SGD momentum")
    parser.add_argument("--weight_decay", type=float, default=5e-4,
                        help="Weight decay")
    parser.add_argument("--checkpoint_every", type=int, default=100,
                        help="Steps between disk checkpoints")
    parser.add_argument("--crash_step", type=int, default=-1,
                        help="Global step to simulate a crash (-1 = no crash)")
    parser.add_argument("--checkpoint_path", type=str,
                        default="checkpoint_disk.pt",
                        help="Path for disk checkpoint")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed")
    return parser.parse_args()


def set_seed(seed: int):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    import random
    import numpy as np
    random.seed(seed)
    np.random.seed(seed)


def main():
    args = parse_args()
    set_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] Using device: {device}")

    train_loader = get_dataloaders(args.data_dir, args.batch_size)

    model = get_model(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(
        model.parameters(),
        lr=args.lr,
        momentum=args.momentum,
        weight_decay=args.weight_decay,
    )

    start_epoch = 0
    start_batch_idx = 0
    global_step = 0

    # Try to resume from disk checkpoint if it exists
    if os.path.exists(args.checkpoint_path):
        print(f"[DISK] Found checkpoint at {args.checkpoint_path}, loading...")
        t0 = time.time()
        checkpoint = torch.load(args.checkpoint_path, map_location=device)
        load_time = time.time() - t0

        model.load_state_dict(checkpoint["model_state"])
        optimizer.load_state_dict(checkpoint["optimizer_state"])
        start_epoch = checkpoint["epoch"]
        start_batch_idx = checkpoint["batch_idx"] + 1  # resume after this batch
        global_step = checkpoint["global_step"]

        print(
            f"[DISK] Resumed from epoch {start_epoch}, batch {start_batch_idx}, "
            f"global_step {global_step} in {load_time:.3f}s"
        )
    else:
        print("[DISK] No checkpoint found. Starting from scratch.")

    checkpoint_times = []

    num_batches = len(train_loader)
    print(f"[INFO] Starting training from epoch {start_epoch} for {args.epochs} epochs.")
    print(f"[INFO] Each epoch has {num_batches} batches.")

    for epoch in range(start_epoch, args.epochs):
        model.train()
        epoch_loss = 0.0

        for batch_idx, (inputs, targets) in enumerate(train_loader):
            # Skip already-processed batches when resuming
            if epoch == start_epoch and batch_idx < start_batch_idx:
                continue

            inputs = inputs.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)

            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()

            global_step += 1
            epoch_loss += loss.item()

            if global_step % 50 == 0:
                avg_loss = epoch_loss / (batch_idx + 1)
                print(
                    f"[TRAIN] Epoch {epoch} | Batch {batch_idx}/{num_batches} | "
                    f"Global step {global_step} | Loss {avg_loss:.4f}"
                )

            # Disk checkpoint
            if args.checkpoint_every > 0 and global_step % args.checkpoint_every == 0:
                checkpoint = {
                    "epoch": epoch,
                    "batch_idx": batch_idx,
                    "global_step": global_step,
                    "model_state": model.state_dict(),
                    "optimizer_state": optimizer.state_dict(),
                }
                t0 = time.time()
                torch.save(checkpoint, args.checkpoint_path)
                ckpt_time = time.time() - t0
                checkpoint_times.append(ckpt_time)
                print(
                    f"[DISK] Saved checkpoint at step {global_step} "
                    f"(epoch {epoch}, batch {batch_idx}) in {ckpt_time:.3f}s"
                )

            # Crash simulation
            if args.crash_step > 0 and global_step == args.crash_step:
                print(f"[CRASH] Simulating crash at global_step {global_step}")
                print("[CRASH] Exiting process now.")
                sys.exit(1)

        print(
            f"[EPOCH] Finished epoch {epoch} | "
            f"Avg loss: {epoch_loss / num_batches:.4f}"
        )

        # After first resumed epoch, reset start_batch_idx
        if epoch == start_epoch:
            start_batch_idx = 0

    if checkpoint_times:
        avg_ckpt = sum(checkpoint_times) / len(checkpoint_times)
        print(
            f"[STATS] Average disk checkpoint time over "
            f"{len(checkpoint_times)} saves: {avg_ckpt:.3f}s"
        )
    else:
        print("[STATS] No checkpoints were saved.")

    print("[DONE] Training completed without simulated crash.")


if __name__ == "__main__":
    main()
