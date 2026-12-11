
from pathlib import Path
import json
import copy

import numpy as np
import torch
import torch.nn as nn

from torch.utils.data import TensorDataset, DataLoader
from sklearn.metrics import average_precision_score

from partB_neural_model import CancelMLP


ROOT = Path(__file__).resolve().parents[1]

RANDOM_STATE = 42
BATCH_SIZE = 256
MAX_EPOCHS = 60
EARLY_STOPPING_PATIENCE = 8
LEARNING_RATE = 0.001


def evaluate_model(model, X, y, criterion):

    model.eval()

    with torch.no_grad():

        logits = model(X)

        loss = criterion(
            logits,
            y.reshape(-1, 1),
        ).item()

        probabilities = torch.sigmoid(logits).cpu().numpy().ravel()

    pr_auc = average_precision_score(
        y.cpu().numpy(),
        probabilities,
    )

    return loss, pr_auc


def main():

    torch.manual_seed(RANDOM_STATE)
    np.random.seed(RANDOM_STATE)

    device = torch.device("cpu")

    print("Loading prepared neural network data...")

    data = np.load(
        ROOT / "experiments" / "cancel_neural_data.npz"
    )

    with open(
        ROOT / "experiments" / "cancel_neural_data_summary.json",
        "r",
        encoding="utf-8",
    ) as file:
        summary = json.load(file)

    X_fit = torch.tensor(
        data["X_fit"],
        dtype=torch.float32,
        device=device,
    )

    y_fit = torch.tensor(
        data["y_fit"],
        dtype=torch.float32,
        device=device,
    )

    X_val = torch.tensor(
        data["X_val"],
        dtype=torch.float32,
        device=device,
    )

    y_val = torch.tensor(
        data["y_val"],
        dtype=torch.float32,
        device=device,
    )

    input_dim = X_fit.shape[1]

    pos_weight = torch.tensor(
        [summary["positive_class_weight"]],
        dtype=torch.float32,
        device=device,
    )

    # Training DataLoader: mini-batches of 256, shuffled.
    train_dataset = TensorDataset(X_fit, y_fit)

    generator = torch.Generator()
    generator.manual_seed(RANDOM_STATE)

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        generator=generator,
        drop_last=False,
    )

    print("\nTRAINING CONFIGURATION")
    print("----------------------")
    print("Device:", device)
    print("Input features:", input_dim)
    print("Fit rows:", len(y_fit))
    print("Validation rows:", len(y_val))
    print("Batch size:", BATCH_SIZE)
    print("Maximum epochs:", MAX_EPOCHS)
    print("Positive class weight:", pos_weight.item())
    print("Optimiser: Adam")
    print("Initial learning rate:", LEARNING_RATE)

    # Build the model.
    model = CancelMLP(input_dim).to(device)

    # Weighted binary cross-entropy using raw logits.
    criterion = nn.BCEWithLogitsLoss(
        pos_weight=pos_weight
    )

    # Adam optimiser.
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE,
    )

    # Reduce learning rate when validation PR-AUC plateaus.
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=0.5,
        patience=3,
        min_lr=0.00001,
    )

    best_val_pr_auc = -np.inf
    best_epoch = 0
    best_state = None
    epochs_without_improvement = 0

    epoch_history = []

    print("\nTRAINING STARTED")
    print("=" * 85)

    for epoch in range(1, MAX_EPOCHS + 1):

        model.train()

        total_train_loss = 0.0
        total_train_rows = 0

        for batch_X, batch_y in train_loader:

            # STEP 1: Zero gradients.
            optimizer.zero_grad()

            # STEP 2: Forward pass.
            logits = model(batch_X)

            # STEP 3: Calculate weighted BCE loss.
            loss = criterion(
                logits,
                batch_y.reshape(-1, 1),
            )

            # STEP 4: Backpropagation.
            loss.backward()

            # STEP 5: Update model weights.
            optimizer.step()

            batch_rows = len(batch_y)

            total_train_loss += loss.item() * batch_rows
            total_train_rows += batch_rows

        train_loss = total_train_loss / total_train_rows

        # Validation runs without gradient tracking.
        val_loss, val_pr_auc = evaluate_model(
            model,
            X_val,
            y_val,
            criterion,
        )

        # Update learning rate using validation PR-AUC.
        scheduler.step(val_pr_auc)

        # Read the current learning rate after scheduler update.
        current_lr = optimizer.param_groups[0]["lr"]

        improved = val_pr_auc > best_val_pr_auc + 1e-6

        if improved:

            best_val_pr_auc = val_pr_auc
            best_epoch = epoch

            best_state = copy.deepcopy(
                model.state_dict()
            )

            epochs_without_improvement = 0

        else:
            epochs_without_improvement += 1

        epoch_history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "validation_loss": val_loss,
            "validation_pr_auc": val_pr_auc,
            "learning_rate": current_lr,
            "best_epoch_so_far": best_epoch,
        })

        print(
            f"Epoch {epoch:02d}/{MAX_EPOCHS} | "
            f"Train Loss: {train_loss:.5f} | "
            f"Val Loss: {val_loss:.5f} | "
            f"Val PR-AUC: {val_pr_auc:.5f} | "
            f"LR: {current_lr:.7f}"
        )

        # Early stopping on validation PR-AUC.
        if epochs_without_improvement >= EARLY_STOPPING_PATIENCE:

            print(
                f"\nEarly stopping triggered at epoch {epoch}."
            )
            break

    assert best_state is not None

    print("\nTRAINING COMPLETE")
    print("-----------------")
    print("Best epoch:", best_epoch)
    print(f"Best validation PR-AUC: {best_val_pr_auc:.6f}")
    print("Epochs completed:", len(epoch_history))

    # Restore the best validation checkpoint.
    model.load_state_dict(best_state)
    model.eval()

    # Save best model weights.
    models_dir = ROOT / "models"
    models_dir.mkdir(exist_ok=True)

    checkpoint_path = models_dir / "cancel_mlp.pt"

    torch.save(
        model.state_dict(),
        checkpoint_path,
    )

    # Reload into a freshly constructed model.
    reloaded_model = CancelMLP(input_dim).to(device)

    reloaded_model.load_state_dict(
        torch.load(
            checkpoint_path,
            map_location=device,
        )
    )

    reloaded_model.eval()

    # Verify validation logits match after reload.
    with torch.no_grad():

        original_logits = model(X_val)
        reloaded_logits = reloaded_model(X_val)

        max_difference = torch.max(
            torch.abs(original_logits - reloaded_logits)
        ).item()

    assert max_difference <= 1e-6

    print("\nCHECKPOINT RELOAD VALIDATION")
    print("----------------------------")
    print("Saved:", checkpoint_path)
    print(f"Maximum validation logit difference: {max_difference:.10f}")
    print("Checkpoint reload assertion: PASSED")

    # Write the training history into the Stage 3 report.
    reports_dir = ROOT / "reports"
    reports_dir.mkdir(exist_ok=True)

    report_path = reports_dir / "partB_neural_challenger.md"

    with open(
        report_path,
        "w",
        encoding="utf-8",
    ) as report:

        report.write("# Part B — Neural Network Challenger\n\n")

        report.write("## Training configuration\n\n")

        report.write(
            f"- Input features: {input_dim}\n"
            f"- Hidden layers: 64 and 32 units\n"
            f"- Batch size: {BATCH_SIZE}\n"
            f"- Positive class weight: {pos_weight.item():.4f}\n"
            f"- Optimiser: Adam\n"
            f"- Initial learning rate: {LEARNING_RATE}\n"
            f"- Scheduler: ReduceLROnPlateau (mode=max, factor=0.5, patience=3)\n"
            f"- Early stopping: patience {EARLY_STOPPING_PATIENCE}, "
            f"maximum {MAX_EPOCHS} epochs\n"
            f"- Validation split: stratified 20%, random_state={RANDOM_STATE}\n\n"
        )

        report.write("## Epoch training history\n\n")

        report.write(
            "| Epoch | Train loss | Validation loss | "
            "Validation PR-AUC | Learning rate |\n"
        )

        report.write(
            "|---:|---:|---:|---:|---:|\n"
        )

        for row in epoch_history:

            report.write(
                f"| {row['epoch']} "
                f"| {row['train_loss']:.6f} "
                f"| {row['validation_loss']:.6f} "
                f"| {row['validation_pr_auc']:.6f} "
                f"| {row['learning_rate']:.7f} |\n"
            )

        report.write("\n## Best checkpoint\n\n")

        report.write(
            f"- Best epoch: {best_epoch}\n"
            f"- Best validation PR-AUC: {best_val_pr_auc:.6f}\n"
            f"- Epochs completed: {len(epoch_history)}\n"
            f"- Early stopping patience: {EARLY_STOPPING_PATIENCE}\n"
            f"- Maximum validation logit difference after reload: "
            f"{max_difference:.10f}\n"
            f"- Checkpoint: `models/cancel_mlp.pt`\n"
        )

    print("\nTASK 19–20 OUTPUTS")
    print("------------------")
    print("Training report:", report_path)
    print("Model checkpoint:", checkpoint_path)
    print("Training history rows:", len(epoch_history))
    print("\nTRAINING AND RELOAD VALIDATION: PASSED")


if __name__ == "__main__":
    main()
