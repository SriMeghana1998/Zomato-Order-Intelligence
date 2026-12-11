# Part B â€” Neural Network Challenger

## Training configuration

- Input features: 32
- Hidden layers: 64 and 32 units
- Batch size: 256
- Positive class weight: 14.2774
- Optimiser: Adam
- Initial learning rate: 0.001
- Scheduler: ReduceLROnPlateau (mode=max, factor=0.5, patience=3)
- Early stopping: patience 8, maximum 60 epochs
- Validation split: stratified 20%, random_state=42

## Epoch training history

| Epoch | Train loss | Validation loss | Validation PR-AUC | Learning rate |
|---:|---:|---:|---:|---:|
| 1 | 1.443179 | 1.226160 | 0.156416 | 0.0010000 |
| 2 | 1.180947 | 1.110697 | 0.216333 | 0.0010000 |
| 3 | 1.104801 | 1.074150 | 0.244944 | 0.0010000 |
| 4 | 1.068005 | 1.053598 | 0.262409 | 0.0010000 |
| 5 | 1.036382 | 1.044154 | 0.273117 | 0.0010000 |
| 6 | 1.014974 | 1.035390 | 0.282153 | 0.0010000 |
| 7 | 0.993978 | 1.036064 | 0.283233 | 0.0010000 |
| 8 | 0.973195 | 1.038342 | 0.286161 | 0.0010000 |
| 9 | 0.956570 | 1.044788 | 0.286279 | 0.0010000 |
| 10 | 0.942551 | 1.050003 | 0.282315 | 0.0010000 |
| 11 | 0.937345 | 1.050611 | 0.286734 | 0.0010000 |
| 12 | 0.920107 | 1.070724 | 0.282204 | 0.0010000 |
| 13 | 0.905151 | 1.065076 | 0.282578 | 0.0010000 |
| 14 | 0.892283 | 1.082429 | 0.267933 | 0.0010000 |
| 15 | 0.886197 | 1.082720 | 0.264671 | 0.0005000 |
| 16 | 0.870249 | 1.088359 | 0.260794 | 0.0005000 |
| 17 | 0.861739 | 1.091052 | 0.267220 | 0.0005000 |
| 18 | 0.851522 | 1.098778 | 0.255908 | 0.0005000 |
| 19 | 0.851080 | 1.105142 | 0.254806 | 0.0002500 |

## Best checkpoint

- Best epoch: 11
- Best validation PR-AUC: 0.286734
- Epochs completed: 19
- Early stopping patience: 8
- Maximum validation logit difference after reload: 0.0000000000
- Checkpoint: `models/cancel_mlp.pt`


## Task 21 â€” Test Set Model Comparison

Both models were evaluated on the same untouched test set of
2,392 orders, using the Stage 2 OOF-selected threshold
of 0.09.

False-negative cost: Rs. 120
False-positive cost: Rs. 15

| Metric | Stage 2 Logistic Regression | Stage 3 Neural Network |
|---|---:|---:|
| PR-AUC | 0.3405 | 0.3023 |
| Precision | 0.2008 | 0.0699 |
| Recall | 0.6369 | 0.9873 |
| Cost per 1,000 orders (Rs.) | 5355.35 | 13030.94 |

### Confusion Matrix Counts

| Model | TN | FP | FN | TP |
|---|---:|---:|---:|---:|
| Logistic Regression | 1837 | 398 | 57 | 100 |
| Neural Network | 173 | 2062 | 2 | 155 |

Cost calculation:
`(False Negatives Ã— Rs. 120) + (False Positives Ã— Rs. 15)`

Cost per 1,000 orders is the total test cost divided by the
number of test orders, multiplied by 1,000.


## Final Model Recommendation

**Recommend Stage 2 Logistic Regression for deployment.**

The Logistic Regression achieved a higher test PR-AUC (0.3405 versus 0.3023) and substantially higher precision (0.2008 versus 0.0699). Although the Neural Network achieved higher recall (0.9873 versus 0.6369), it generated 2,062 false positives, compared with 398 for Logistic Regression.

Using the same operating threshold of 0.09 and the defined business costs, Logistic Regression incurred Rs. 5,355.35 per 1,000 orders, compared with Rs. 13,030.94 for the Neural Network.

Logistic Regression is also simpler to interpret and operationally easier to maintain. The Neural Network's higher recall does not compensate for its excessive false-positive interventions and higher business cost.

Before deployment, confirm that prep_time_min and rider_load are available at prediction time to avoid data leakage.


## Task 17 â€” Neural Network Architecture

The cancellation prediction model is implemented as a PyTorch
`nn.Module` subclass named `CancelMLP`.

Architecture:

- Input layer: 32 features
- Hidden layer 1: Linear (32 to 64), BatchNorm1d (64), ReLU
- Hidden layer 2: Linear (64 to 32), BatchNorm1d (32), ReLU
- Output layer: Linear (32 to 1), producing a raw logit
- He/Kaiming normal initialization for Linear weights
- Linear biases initialized to zero
- Batch Normalization scale initialized to one and shift to zero

### Trainable Parameter Count

| Layer | Calculation | Parameters |
|---|---:|---:|
| Linear 1 | (32 x 64) + 64 | 2,112 |
| BatchNorm 1 | 64 x 2 | 128 |
| Linear 2 | (64 x 32) + 32 | 2,080 |
| BatchNorm 2 | 32 x 2 | 64 |
| Output | (32 x 1) + 1 | 33 |
| **Total** | | **4,417** |

Formula-based parameter count: 4,417

PyTorch parameter count:
`sum(p.numel() for p in model.parameters()) = 4417`

Parameter count assertion: PASSED.

Forward pass validation with input shape (8, 32) and output
shape (8, 1): PASSED.

## Task 18 â€” Loss Function and Optimizer

The model uses `BCEWithLogitsLoss` for binary classification.
This combines sigmoid activation and binary cross-entropy in a
numerically stable loss calculation.

The positive class is weighted to address class imbalance.

- Positive class weight: 14.2774
- Optimizer: Adam
- Initial learning rate: 0.001

The model outputs raw logits. Sigmoid is applied when probabilities
are required for evaluation.

## Task 19 â€” Mini-batch Training and Validation

Training uses a PyTorch DataLoader with:

- Batch size: 256
- Shuffle: enabled for training data
- Validation: held-out stratified 20% split
- Random state: 42

Each training batch follows these five operations in order:

1. `optimizer.zero_grad()`
2. Forward pass through the model
3. Calculate loss using `BCEWithLogitsLoss`
4. `loss.backward()`
5. `optimizer.step()`

Validation runs in evaluation mode using `torch.no_grad()`.
Validation loss and PR-AUC are calculated after each epoch.

## Task 20 â€” Learning Rate Scheduling and Checkpointing

`ReduceLROnPlateau` monitors validation PR-AUC in maximization mode.
The learning rate is reduced by a factor of 0.5 after more than three consecutive epochs without sufficient improvement.

Early stopping monitors validation PR-AUC with patience 8 and
a maximum of 60 epochs.

Training stopped at epoch 19. The best checkpoint was from
epoch 11, with validation PR-AUC of 0.286734.

The best model weights were saved to `models/cancel_mlp.pt`.
A fresh model was instantiated and the saved state dictionary
was loaded. The maximum absolute difference between the original
and reloaded validation logits was 0.0000000000.

Checkpoint reload assertion: PASSED.

## Neural Network Data Preparation

The neural network uses 32 encoded input features.

The original business features include 12 standard numeric
features, two additional cancellation-specific numeric features,
and six categorical features.

Numeric features use median imputation and standard scaling.
Categorical features use most-frequent imputation and one-hot
encoding with unknown categories ignored.

The preprocessing was fitted on the neural network fit partition
only. Validation and test data were transformed without refitting.

The following columns were excluded to prevent target or
post-outcome leakage:

- `cancelled`
- `refund_issued`
- `delivery_time_min`

The validation split and test set were not used to fit preprocessing.


