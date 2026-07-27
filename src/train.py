from pathlib import Path
import time
import csv
import math
import random

import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

import torch
import torch.nn as nn

from torch.utils.data import DataLoader
from tqdm import tqdm

from dataset import ANPRDataset
from vocab import Vocabulary
from collate import ocr_collate
from resize import ResizePad
from augment import OCRAugment

from models.model import OCRModel


# ==================================================
# v1 Paths
# ==================================================

ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_CONFIG_DIR = ROOT_DIR / "data_config"

TRAIN_CSV = DATA_CONFIG_DIR / "train.csv"
VAL_CSV = DATA_CONFIG_DIR / "val.csv"

CHECKPOINT_DIR = ROOT_DIR / "model_checkpoint"
CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

RESULT_DIR = CHECKPOINT_DIR / "results_v1"
RESULT_DIR.mkdir(parents=True, exist_ok=True)

LAST_MODEL = CHECKPOINT_DIR / "last_model_v1.pth"
BEST_MODEL = CHECKPOINT_DIR / "best_model_v1.pth"

CSV_FILE = RESULT_DIR / "train_results.csv"
LOSS_PLOT = RESULT_DIR / "loss_curve.png"


# ==================================================
# V1 Training Configuration
# ==================================================

SEED = 42

IMAGE_SIZE = (64, 256)

BATCH_SIZE = 16
EPOCHS = 150

LEARNING_RATE = 3e-4
MIN_LEARNING_RATE = 1e-6
WEIGHT_DECAY = 1e-4

WARMUP_EPOCHS = 5
PATIENCE = 15
MAX_CTC_LENGTH = 64

NUM_WORKERS = 16
GRAD_CLIP = 5.0


# ==================================================
# v1 Architecture Configuration
# ==================================================

EMBED_DIM = 384
DEPTH = 6
NUM_HEADS = 8
MLP_DIM = 768

TRANSFORMER_DROPOUT = 0.1
ATTENTION_DROPOUT = 0.1
DROP_PATH = 0.075

SEQUENCE_HIDDEN = 256
SEQUENCE_LAYERS = 2
SEQUENCE_DROPOUT = 0.2

HEAD_HIDDEN = 256
HEAD_DROPOUT = 0.1


# ==================================================
# Reproducibility
# ==================================================

def set_seed(seed):
    """
    Seed all relevant RNGs (Python, NumPy, PyTorch CPU/GPU) so that
    dataset shuffling, augmentation, and weight init are reproducible
    across runs.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ==================================================
# Learning Rate Schedule
# ==================================================

def learning_factor(epoch):
    """
    LR multiplier for torch.optim.lr_scheduler.LambdaLR.

    - For the first WARMUP_EPOCHS, ramps linearly from ~0 to 1x
      the base LEARNING_RATE (helps stabilize early training).
    - After warmup, follows a cosine decay down to a floor of
      (MIN_LEARNING_RATE / LEARNING_RATE), so the LR never hits
      exactly zero.

    Returns a multiplier in (0, 1] that optimizer LR is scaled by.
    """
    # Linear warmup
    if epoch < WARMUP_EPOCHS:
        return float(epoch + 1) / float(WARMUP_EPOCHS)

    # Cosine decay
    progress = (epoch - WARMUP_EPOCHS) / max(1, EPOCHS - WARMUP_EPOCHS - 1)
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    minimum = MIN_LEARNING_RATE / LEARNING_RATE

    return minimum + (1.0 - minimum) * cosine


# ==================================================
# CTC Loss
# ==================================================

def ctc_loss(logits, labels, target_lengths, criterion):
    """
    Prepare raw model logits for nn.CTCLoss and compute the loss.

    Args:
        logits: Model output of shape [B, T, C] (batch, timesteps, classes).
        labels: Flattened/concatenated ground-truth label indices for the batch.
        target_lengths: Length of each sample's label sequence (for CTC alignment).
        criterion: An nn.CTCLoss instance (blank=0, zero_infinity=True).

    Returns:
        Scalar CTC loss tensor.
    """
    # Expected logits: [B, T, C], e.g. [16, 64, 37]
    if logits.ndim != 3:
        raise RuntimeError(f"Expected model output [B, T, C], received {tuple(logits.shape)}")

    batch = logits.size(0)
    timesteps = logits.size(1)

    # Convert logits to CTC format
    log_probs = torch.log_softmax(logits, dim=-1)

    # [B,T,C] -> [T,B,C]
    log_probs = log_probs.permute(1, 0, 2).contiguous()

    input_lengths = torch.full(size=(batch,), fill_value=timesteps, dtype=torch.long, device=logits.device)

    loss = criterion(log_probs, labels, input_lengths, target_lengths)

    return loss


# ==================================================
# Train One Epoch
# ==================================================

def run_epoch(model, loader, criterion, optimizer, scaler, device, amp_enabled):
    """
    Run one full training epoch: forward pass (in mixed precision if
    amp_enabled), CTC loss, backward pass with gradient clipping, and
    an optimizer step via the AMP GradScaler.

    Returns the average training loss over all batches in `loader`.
    """
    model.train()
    total_loss = 0.0

    iterator = tqdm(loader, desc="Training", leave=False)

    for images, labels, target_lengths in iterator:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        target_lengths = target_lengths.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)

        # Mixed precision forward
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp_enabled):
            logits = model(images)
            loss = ctc_loss(logits, labels, target_lengths, criterion)

        if not torch.isfinite(loss):
            raise RuntimeError(f"Non-finite training loss detected: {loss.item()}")

        # Backward
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)

        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=GRAD_CLIP)

        scaler.step(optimizer)
        scaler.update()

        total_loss += loss.item()
        iterator.set_postfix(loss=f"{loss.item():.4f}")

    return total_loss / len(loader)


# ==================================================
# Validation
# ==================================================

def validate(model, loader, criterion, device, amp_enabled):
    """
    Run one validation pass over `loader` with gradients disabled.
    Uses the same mixed-precision + CTC loss setup as training but
    performs no backward pass or weight updates.

    Returns the average validation loss over all batches.
    """
    model.eval()
    total_loss = 0.0

    with torch.inference_mode():
        for images, labels, target_lengths in tqdm(loader, desc="Validation", leave=False):
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            target_lengths = target_lengths.to(device, non_blocking=True)

            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp_enabled):
                logits = model(images)
                loss = ctc_loss(logits, labels, target_lengths, criterion)

            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite validation loss detected: {loss.item()}")

            total_loss += loss.item()

    return total_loss / len(loader)


# ==================================================
# Main
# ==================================================

def main():
    """
    End-to-end training entrypoint for the v1 ANPR (Automatic Number
    Plate Recognition) OCR model:

      1. Seed RNGs and sanity-check that the train/val CSVs exist.
      2. Build the vocabulary, datasets, and dataloaders.
      3. Build the v1 ViT-style OCR model and verify its output shape
         matches the vocabulary size and has enough CTC timesteps.
      4. Set up loss, optimizer, warmup+cosine LR scheduler, and AMP scaler.
      5. Resume from the last checkpoint if one exists.
      6. Loop over epochs: train, validate, log to CSV, checkpoint,
         and apply early stopping on validation loss.
      7. Save a loss curve plot and print a final summary.
    """
    # Reproducibility
    set_seed(SEED)

    # Validate required files exist before doing any heavier setup
    if not TRAIN_CSV.exists():
        raise FileNotFoundError(f"Training CSV not found: {TRAIN_CSV}")

    if not VAL_CSV.exists():
        raise FileNotFoundError(f"Validation CSV not found: {VAL_CSV}")

    # Device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_enabled = device.type == "cuda"

    print("=" * 65)
    print("ViT OCR v1 - ANPR TRAINING")
    print("=" * 65)

    print(f"Device              : {device}")
    print(f"AMP Enabled         : {amp_enabled}")

    if device.type == "cuda":
        print(f"GPU                 : {torch.cuda.get_device_name(0)}")

    # Vocabulary maps characters <-> indices; index 0 is reserved for
    # the CTC blank token, so recognizable characters start from 1.
    vocab = Vocabulary()

    print(f"Vocabulary Size     : {vocab.size}")
    print("CTC Blank Index     : 0")

    if vocab.size != 37:
        raise RuntimeError(f"Expected 37 vocabulary classes but found {vocab.size}.")

    # v1 Preprocessing: resize/pad every plate crop to a fixed
    # IMAGE_SIZE so batches can be stacked into a single tensor.
    # Augmentation is applied only on the training split.
    train_resize = ResizePad(height=IMAGE_SIZE[0], width=IMAGE_SIZE[1])
    val_resize = ResizePad(height=IMAGE_SIZE[0], width=IMAGE_SIZE[1])
    train_augment = OCRAugment(probability=0.5)

    # v1 ANPR Datasets: reads (image_path, plate_text) pairs from CSV
    # and encodes plate_text into vocab indices for CTC training.
    train_dataset = ANPRDataset(
        csv_path=TRAIN_CSV, root=ROOT_DIR, vocab=vocab,
        transform=train_resize, augment=train_augment, max_ctc_length=MAX_CTC_LENGTH
    )

    val_dataset = ANPRDataset(
        csv_path=VAL_CSV, root=ROOT_DIR, vocab=vocab,
        transform=val_resize, augment=None, max_ctc_length=MAX_CTC_LENGTH
    )

    print(f"Training Images     : {len(train_dataset)}")
    print(f"Validation Images   : {len(val_dataset)}")

    # Sanity check: these counts come from the prepared v1 data split.
    # A mismatch usually means the CSVs point at a different/incomplete
    # dataset version, so we warn (but don't fail) the run.
    if len(train_dataset) != 7292:
        print("WARNING: Expected 7292 training samples.")

    if len(val_dataset) != 904:
        print("WARNING: Expected 904 validation samples.")

    # DataLoaders. A seeded generator is passed to the training loader
    # so the shuffle order is reproducible run-to-run; the validation
    # loader isn't shuffled so it doesn't need one.
    generator = torch.Generator()
    generator.manual_seed(SEED)

    train_loader = DataLoader(
        train_dataset, batch_size=BATCH_SIZE, shuffle=True, collate_fn=ocr_collate,
        num_workers=NUM_WORKERS, pin_memory=(device.type == "cuda"),
        persistent_workers=(NUM_WORKERS > 0), generator=generator
    )

    val_loader = DataLoader(
        val_dataset, batch_size=BATCH_SIZE, shuffle=False, collate_fn=ocr_collate,
        num_workers=NUM_WORKERS, pin_memory=(device.type == "cuda"),
        persistent_workers=(NUM_WORKERS > 0)
    )

    print(f"Train Batches       : {len(train_loader)}")
    print(f"Validation Batches  : {len(val_loader)}")

    # v1 Model: a ViT-style visual backbone feeding a BiLSTM sequence
    # encoder and a linear head producing per-timestep class logits
    # for CTC decoding.
    model = OCRModel(
        num_classes=vocab.size, image_size=IMAGE_SIZE, in_channels=3,
        embed_dim=EMBED_DIM, depth=DEPTH, num_heads=NUM_HEADS, mlp_dim=MLP_DIM,
        transformer_dropout=TRANSFORMER_DROPOUT, attention_dropout=ATTENTION_DROPOUT,
        drop_path=DROP_PATH, sequence_hidden=SEQUENCE_HIDDEN, sequence_layers=SEQUENCE_LAYERS,
        sequence_dropout=SEQUENCE_DROPOUT, head_hidden=HEAD_HIDDEN, head_dropout=HEAD_DROPOUT
    ).to(device)

    # Model Statistics
    total_parameters = sum(parameter.numel() for parameter in model.parameters())
    trainable_parameters = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)

    print(f"Model Parameters    : {total_parameters:,}")
    print(f"Trainable Params    : {trainable_parameters:,}")

    # Verify actual model output by running one dummy forward pass.
    # This confirms (a) the model emits one logit vector per class per
    # timestep matching vocab.size, and (b) it produces enough
    # timesteps to encode the longest plate string via CTC.
    model.eval()

    with torch.inference_mode():
        dummy = torch.zeros(1, 3, IMAGE_SIZE[0], IMAGE_SIZE[1], device=device)
        dummy_output = model(dummy)

    ctc_timesteps = dummy_output.size(1)

    print(f"CTC Timesteps       : {ctc_timesteps}")
    print(f"Model Output        : {tuple(dummy_output.shape)}")

    if dummy_output.size(-1) != vocab.size:
        raise RuntimeError(
            f"Model/vocabulary mismatch: model outputs {dummy_output.size(-1)} classes, "
            f"vocabulary contains {vocab.size}."
        )

    # CTC needs at least as many timesteps as the longest target
    # sequence (18 characters is the max plate length in this dataset).
    if ctc_timesteps < 18:
        raise RuntimeError("Model does not provide enough CTC timesteps for the v1 dataset.")

    print("Maximum Dataset CTC : 18")
    print("CTC Capacity Check  : PASSED")

    model.train()

    # Loss: CTC with blank index 0; zero_infinity clamps inf losses
    # (which can occur when a batch has impossible alignments) to 0
    # instead of poisoning gradients with NaNs.
    criterion = nn.CTCLoss(blank=0, zero_infinity=True)

    # Optimizer: AdamW with decoupled weight decay.
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)

    # Warmup + Cosine Scheduler, driven by learning_factor() above.
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=learning_factor)

    # AMP Scaler: scales loss to avoid float16 gradient underflow
    # during mixed-precision training; no-op when amp_enabled=False.
    scaler = torch.cuda.amp.GradScaler(enabled=amp_enabled)

    # Monitoring State
    start_epoch = 0
    best_val_loss = float("inf")
    patience_counter = 0

    # Resume v1 Checkpoint: if a previous run left a "last" checkpoint,
    # restore model/optimizer/scheduler/scaler state and continue from
    # the next epoch instead of starting over.
    if LAST_MODEL.exists():
        print("\nExisting v1 checkpoint found.")

        checkpoint = torch.load(LAST_MODEL, map_location=device, weights_only=False)

        version = checkpoint.get("version")

        if version != "v1":
            raise RuntimeError("Checkpoint is not a v1 checkpoint.")

        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])

        if "scheduler" in checkpoint:
            scheduler.load_state_dict(checkpoint["scheduler"])

        if "scaler" in checkpoint:
            scaler.load_state_dict(checkpoint["scaler"])

        start_epoch = checkpoint["epoch"] + 1
        best_val_loss = checkpoint.get("best_val_loss", float("inf"))
        patience_counter = checkpoint.get("patience_counter", 0)

        print(f"Resuming from Epoch {start_epoch + 1}")
        print(f"Best Validation Loss: {best_val_loss:.4f}")

    # Initialize CSV only for new training. If we're starting from
    # scratch (start_epoch == 0) but a CSV from a previous run exists,
    # remove it so old rows aren't mixed in with the new run's history.
    if start_epoch == 0 and CSV_FILE.exists():
        CSV_FILE.unlink()

    if not CSV_FILE.exists():
        with open(CSV_FILE, "w", newline="", encoding="utf-8") as file:
            writer = csv.writer(file)
            writer.writerow(["Epoch", "Train Loss", "Validation Loss", "Learning Rate", "Epoch Time"])

    # Configuration Summary
    print("\n" + "=" * 65)
    print("v1 TRAINING CONFIGURATION")
    print("=" * 65)

    print(f"Image Size          : {IMAGE_SIZE[0]}x{IMAGE_SIZE[1]}")
    print(f"Batch Size          : {BATCH_SIZE}")
    print(f"Maximum Epochs      : {EPOCHS}")
    print(f"Initial LR          : {LEARNING_RATE}")
    print(f"Minimum LR          : {MIN_LEARNING_RATE}")
    print(f"Weight Decay        : {WEIGHT_DECAY}")
    print(f"Warmup Epochs       : {WARMUP_EPOCHS}")
    print(f"Early Stop Patience : {PATIENCE}")
    print(f"Gradient Clip       : {GRAD_CLIP}")
    print(f"Random Seed         : {SEED}")
    print("=" * 65)

    # Training Loop: train + validate each epoch, log metrics, save
    # the best checkpoint whenever validation loss improves, always
    # save a "last" checkpoint for resuming, and stop early if
    # validation loss hasn't improved for PATIENCE epochs in a row.
    for epoch in range(start_epoch, EPOCHS):
        epoch_start = time.time()
        current_lr = optimizer.param_groups[0]["lr"]

        print(f"\nEpoch [{epoch + 1}/{EPOCHS}]")

        train_loss = run_epoch(model, train_loader, criterion, optimizer, scaler, device, amp_enabled)
        val_loss = validate(model, val_loader, criterion, device, amp_enabled)

        epoch_time = time.time() - epoch_start

        print(f"Train Loss          : {train_loss:.4f}")
        print(f"Validation Loss     : {val_loss:.4f}")
        print(f"Learning Rate       : {current_lr:.8f}")
        print(f"Epoch Time          : {epoch_time:.2f} sec")

        # CSV Monitoring
        with open(CSV_FILE, "a", newline="", encoding="utf-8") as file:
            writer = csv.writer(file)
            writer.writerow([epoch + 1, train_loss, val_loss, current_lr, round(epoch_time, 2)])

        # Best v1 Model
        improved = val_loss < best_val_loss

        if improved:
            best_val_loss = val_loss
            patience_counter = 0

            torch.save({
                "version": "v1",
                "epoch": epoch,
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "scaler": scaler.state_dict(),
                "train_loss": train_loss,
                "val_loss": val_loss,
                "best_val_loss": best_val_loss,
                "vocab_size": vocab.size,
                "ctc_blank": 0,
                "ctc_timesteps": ctc_timesteps,
                "image_size": IMAGE_SIZE,
                "architecture": {
                    "embed_dim": EMBED_DIM,
                    "depth": DEPTH,
                    "num_heads": NUM_HEADS,
                    "mlp_dim": MLP_DIM,
                    "sequence_hidden": SEQUENCE_HIDDEN,
                    "sequence_layers": SEQUENCE_LAYERS
                }
            }, BEST_MODEL)

            print("Best v1 Model Saved")
        else:
            patience_counter += 1

            print(f"No Improvement      : {patience_counter}/{PATIENCE}")

        # Scheduler
        scheduler.step()

        # Last v1 Checkpoint
        torch.save({
            "version": "v1",
            "epoch": epoch,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "scaler": scaler.state_dict(),
            "train_loss": train_loss,
            "val_loss": val_loss,
            "best_val_loss": best_val_loss,
            "patience_counter": patience_counter,
            "vocab_size": vocab.size,
            "ctc_blank": 0,
            "ctc_timesteps": ctc_timesteps,
            "image_size": IMAGE_SIZE
        }, LAST_MODEL)

        print("v1 Checkpoint Saved")

        # Early Stopping
        if patience_counter >= PATIENCE:
            print(f"\nEarly Stopping at Epoch {epoch + 1}")
            break

    # Loss Curve: plot train vs. validation loss across all logged
    # epochs (read back from the CSV) and save it as a PNG.
    history = pd.read_csv(CSV_FILE)

    plt.figure(figsize=(8, 5))
    plt.plot(history["Epoch"], history["Train Loss"], label="Train Loss")
    plt.plot(history["Epoch"], history["Validation Loss"], label="Validation Loss")
    plt.xlabel("Epoch")
    plt.ylabel("CTC Loss")
    plt.title("v1 ANPR Training and Validation Loss")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.savefig(LOSS_PLOT, dpi=300, bbox_inches="tight")
    plt.close()

    # Final Summary
    print("\n" + "=" * 65)
    print("v1 TRAINING FINISHED")
    print("=" * 65)

    print(f"Best Validation Loss : {best_val_loss:.4f}")
    print(f"Best Model           : {BEST_MODEL}")
    print(f"Last Checkpoint      : {LAST_MODEL}")
    print(f"Training Results     : {CSV_FILE}")
    print(f"Loss Curve           : {LOSS_PLOT}")
    print("=" * 65)


if __name__ == "__main__":
    main()