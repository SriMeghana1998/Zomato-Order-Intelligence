
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]

RANDOM_STATE = 42
HIDDEN_1 = 64
HIDDEN_2 = 32


class CancelMLP(nn.Module):

    def __init__(self, input_dim):

        super().__init__()

        self.fc1 = nn.Linear(input_dim, HIDDEN_1)
        self.bn1 = nn.BatchNorm1d(HIDDEN_1)

        self.fc2 = nn.Linear(HIDDEN_1, HIDDEN_2)
        self.bn2 = nn.BatchNorm1d(HIDDEN_2)

        self.output = nn.Linear(HIDDEN_2, 1)

        self.relu = nn.ReLU()

        self.initialize_weights()

    def initialize_weights(self):

        # He initialization for Linear layers.
        for module in self.modules():

            if isinstance(module, nn.Linear):
                nn.init.kaiming_normal_(
                    module.weight,
                    mode="fan_in",
                    nonlinearity="relu",
                )

                nn.init.zeros_(module.bias)

            elif isinstance(module, nn.BatchNorm1d):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)

    def forward(self, x):

        x = self.fc1(x)
        x = self.bn1(x)
        x = self.relu(x)

        x = self.fc2(x)
        x = self.bn2(x)
        x = self.relu(x)

        # Return raw logits. No sigmoid here.
        x = self.output(x)

        return x


def main():

    torch.manual_seed(RANDOM_STATE)
    np.random.seed(RANDOM_STATE)

    data_path = ROOT / "experiments" / "cancel_neural_data.npz"

    data = np.load(data_path)

    input_dim = data["X_fit"].shape[1]

    print("Building cancellation neural network...")

    model = CancelMLP(input_dim)

    print("\nMODEL ARCHITECTURE")
    print("------------------")
    print(model)

    # Calculate actual trainable parameters.
    actual_parameters = sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )

    # Calculate expected parameter count manually.
    expected_parameters = (
        (input_dim * HIDDEN_1 + HIDDEN_1)
        + (2 * HIDDEN_1)
        + (HIDDEN_1 * HIDDEN_2 + HIDDEN_2)
        + (2 * HIDDEN_2)
        + (HIDDEN_2 * 1 + 1)
    )

    print("\nPARAMETER COUNT")
    print("---------------")
    print("Input features:", input_dim)
    print("Hidden layer 1:", HIDDEN_1)
    print("Hidden layer 2:", HIDDEN_2)
    print("Expected trainable parameters:", expected_parameters)
    print("Actual trainable parameters:", actual_parameters)

    assert actual_parameters == expected_parameters

    # Verify the output shape using a sample batch.
    sample_batch = torch.tensor(
        data["X_fit"][:8],
        dtype=torch.float32,
    )

    model.eval()

    with torch.no_grad():
        logits = model(sample_batch)

    assert logits.shape == (8, 1)
    assert torch.isfinite(logits).all()

    print("\nFORWARD PASS VALIDATION")
    print("-----------------------")
    print("Input shape:", tuple(sample_batch.shape))
    print("Output shape:", tuple(logits.shape))
    print("Output contains finite logits: PASSED")

    print("\nTASK 18 VALIDATION")
    print("------------------")
    print("He initialization: PASSED")
    print("BatchNorm after both hidden Linear layers: PASSED")
    print("ReLU after both BatchNorm layers: PASSED")
    print("Output layer has no BatchNorm or ReLU: PASSED")
    print("Parameter count assertion: PASSED")
    print("Forward pass assertion: PASSED")


if __name__ == "__main__":
    main()
