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

# Define the size of the large payload (~1GB of float32 tensors).
# This is CRITICAL for simulating the I/O bottleneck in the recovery phase.
# 1GB = 1024 * 1024 * 1024 bytes. torch.float32 is 4 bytes.
PAYLOAD_SIZE = 268435456 


def get_dataloaders(data_dir: str, batch_size: int, num_workers: int = 4):
    """Initializes and returns the CIFAR-10 training data loader."""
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
        # Pin memory is good practice for GPU training
        pin_memory=torch.cuda.is_available(),
    )

    return trainloader


def get_model(device: torch.device):
    """Initializes and returns the ResNet-18 model."""
    model = torchvision.models.resnet18(num_classes=10)
    model.to(device)
    return model


def parse_args():
    """Parses command line arguments, including new GEMINI parameters."""
    parser = argparse.ArgumentParser(
        description="CS240 Gemini Implementation: Two-Tier Checkpointing"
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
    
    # Disk Checkpoint Parameters (Slow, Durable)
    parser.add_argument("--checkpoint_every", type=int, default=1000,
                        help="Steps between slow disk checkpoints (e.g., 1000)")
    parser.add_argument("--checkpoint_path", type=str,
                        default="checkpoint_disk.pt",
                        help="Path for slow persistent disk checkpoint")

    # RAM Checkpoint Parameters (Fast, Volatile to node failure, durable to process crash)
    parser.add_argument("--ram_checkpoint_every", type=int, default=10,
                        help="Steps between fast RAM checkpoints (e.g., 10)")
    parser.add_argument("--ram_checkpoint_path", type=str,
                        # /dev/shm is RAM-backed and survives process crashes
                        default="/dev/shm/checkpoint_ram.pt", 
                        help="Path for fast RAM-backed checkpoint")

    parser.add_argument("--crash_step", type=int, default=-1,
                        help="Global step to simulate a crash (-1 = no crash)")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed")
    return parser.parse_args()


def set_seed(seed: int):
    """Sets the random seed for reproducibility."""
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    import random
    import numpy as np
    random.seed(seed)
    np.random.seed(seed)


def load_checkpoint_and_resume(args, model, optimizer, device):
    """
    Implements the core hierarchical recovery logic (RAM -> Disk).
    
    Returns: (start_epoch, start_batch_idx, global_step)
    """
    start_epoch = 0
    start_batch_idx = 0
    global_step = 0
    
    # 1. --- TRY FAST RAM CHECKPOINT FIRST (GEMINI CORE) ---
    if os.path.exists(args.ram_checkpoint_path):
        print(f"[RAM] Found fast checkpoint at {args.ram_checkpoint_path}. Attempting instant recovery...")
        t0 = time.time()
        
        # Load the checkpoint from the RAM file system
        # The file is loaded from host memory to host memory, then mapped to GPU (if map_location=device is cuda)
        checkpoint = torch.load(args.ram_checkpoint_path, map_location=device)
        load_time = time.time() - t0
        
        model.load_state_dict(checkpoint["model_state"])
        optimizer.load_state_dict(checkpoint["optimizer_state"])
        start_epoch = checkpoint["epoch"]
        start_batch_idx = checkpoint["batch_idx"] + 1
        global_step = checkpoint["global_step"]

        # The core measurement: how fast recovery is from RAM
        print(
            f"[RAM] Resumed from epoch {start_epoch}, batch {start_batch_idx}, "
            f"global_step {global_step} in {load_time:.3f}s (FAST RECOVERY)"
        )
        return start_epoch, start_batch_idx, global_step

    # 2. --- FALLBACK TO SLOW DISK CHECKPOINT ---
    elif os.path.exists(args.checkpoint_path):
        print(f"[DISK] No RAM checkpoint found. Falling back to slow disk checkpoint at {args.checkpoint_path}")
        t0 = time.time()
        
        # Load the checkpoint from slow disk
        checkpoint = torch.load(args.checkpoint_path, map_location=device)
        load_time = time.time() - t0

        model.load_state_dict(checkpoint["model_state"])
        optimizer.load_state_dict(checkpoint["optimizer_state"])
        start_epoch = checkpoint["epoch"]
        start_batch_idx = checkpoint["batch_idx"] + 1
        global_step = checkpoint["global_step"]

        # The slow measurement: how fast recovery is from Disk
        print(
            f"[DISK] Resumed from epoch {start_epoch}, batch {start_batch_idx}, "
            f"global_step {global_step} in {load_time:.3f}s (SLOW RECOVERY)"
        )
        return start_epoch, start_batch_idx, global_step

    # 3. --- START FROM SCRATCH ---
    else:
        print("[INIT] No checkpoints found. Starting from scratch.")
        return start_epoch, start_batch_idx, global_step


def save_checkpoint(epoch: int, batch_idx: int, global_step: int, model, optimizer, path: str, is_ram: bool):
    """Saves a checkpoint to the specified path, including the large payload."""
    
    # Create the large dummy tensor payload (~1GB)
    # This must be done on the CPU since /dev/shm is a host filesystem
    dummy_payload = torch.zeros(PAYLOAD_SIZE, dtype=torch.float32)

    checkpoint = {
        "epoch": epoch,
        "batch_idx": batch_idx,
        "global_step": global_step,
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "dummy_payload": dummy_payload, # The large bottleneck
    }
    
    t0 = time.time()
    torch.save(checkpoint, path)
    ckpt_time = time.time() - t0
    
    location = "[RAM]" if is_ram else "[DISK]"
    print(
        f"{location} Saved checkpoint at step {global_step} "
        f"(epoch {epoch}, batch {batch_idx}) in {ckpt_time:.3f}s"
    )
    return ckpt_time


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

    # Load and resume execution point using hierarchical logic
    start_epoch, start_batch_idx, global_step = load_checkpoint_and_resume(
        args, model, optimizer, device
    )

    checkpoint_times_disk = []
    checkpoint_times_ram = []

    num_batches = len(train_loader)
    print(f"[INFO] Starting training from epoch {start_epoch} for {args.epochs} epochs.")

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
            # Calculate running average loss only over batches processed in this run
            current_batch_count = batch_idx + 1 - (start_batch_idx if epoch == start_epoch else 0)
            epoch_loss += loss.item()

            if global_step % 50 == 0:
                avg_loss = epoch_loss / current_batch_count
                print(
                    f"[TRAIN] Epoch {epoch} | Batch {batch_idx}/{num_batches} | "
                    f"Global step {global_step} | Loss {avg_loss:.4f}"
                )

            # 1. FAST RAM checkpoint (High frequency)
            if args.ram_checkpoint_every > 0 and global_step % args.ram_checkpoint_every == 0:
                ckpt_time = save_checkpoint(
                    epoch, batch_idx, global_step, model, optimizer, 
                    args.ram_checkpoint_path, is_ram=True
                )
                checkpoint_times_ram.append(ckpt_time)

            # 2. SLOW DISK checkpoint (Low frequency)
            if args.checkpoint_every > 0 and global_step % args.checkpoint_every == 0:
                ckpt_time = save_checkpoint(
                    epoch, batch_idx, global_step, model, optimizer, 
                    args.checkpoint_path, is_ram=False
                )
                checkpoint_times_disk.append(ckpt_time)

            # Crash simulation
            if args.crash_step > 0 and global_step == args.crash_step:
                print(f"[CRASH] Simulating crash at global_step {global_step}")
                print("[CRASH] Exiting process now.")
                # sys.exit(1) simulates the crash. The file in /dev/shm will survive.
                sys.exit(1) 

        print(
            f"[EPOCH] Finished epoch {epoch} | "
            f"Avg loss: {epoch_loss / num_batches:.4f}"
        )

        # After first resumed epoch, reset start_batch_idx
        if epoch == start_epoch:
            start_batch_idx = 0

    print("[DONE] Training completed without simulated crash.")

    if checkpoint_times_disk:
        avg_ckpt = sum(checkpoint_times_disk) / len(checkpoint_times_disk)
        print(f"[STATS] Average disk checkpoint time: {avg_ckpt:.3f}s over {len(checkpoint_times_disk)} saves.")
    
    if checkpoint_times_ram:
        avg_ckpt = sum(checkpoint_times_ram) / len(checkpoint_times_ram)
        print(f"[STATS] Average RAM checkpoint time: {avg_ckpt:.3f}s over {len(checkpoint_times_ram)} saves.")


if __name__ == "__main__":
    main()