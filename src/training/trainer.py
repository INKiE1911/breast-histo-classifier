"""
Training loop with validation, class-weighted loss, AMP, and early stopping.
"""

import time
import copy

import numpy as np
import torch
import torch.nn as nn
from torch.amp import GradScaler, autocast
from sklearn.metrics import (
    accuracy_score, f1_score, roc_auc_score, precision_score, recall_score
)


class Trainer:
    """
    Handles the full training lifecycle:
      - Training loop with mixed-precision
      - Validation after each epoch
      - Class-weighted loss to handle imbalance
      - Early stopping on validation loss
      - Checkpoint saving (best model)
      - Metric logging (W&B-ready dicts)
    """

    def __init__(
        self,
        model,
        train_loader,
        val_loader,
        num_classes=2,
        lr=3e-4,
        class_weights=None,
        patience=5,
        device=None,
    ):
        """
        Args:
            model: the BreastHistoClassifier instance
            train_loader: DataLoader for training split
            val_loader: DataLoader for validation split
            num_classes: 2 (binary) or 8 (multiclass)
            lr: learning rate — how big each optimizer step is.
                Too large = overshoots and never converges.
                Too small = learns too slowly, might get stuck.
                3e-4 is a solid default for Adam with a frozen backbone.
            class_weights: a tensor like [weight_benign, weight_malignant].
                           Higher weight = more penalty for getting that class wrong.
                           We compute this from the training set's class frequencies.
            patience: how many epochs with no val improvement before we stop.
            device: "cuda" (GPU) or "cpu". None = auto-detect.
        """
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = model.to(self.device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.num_classes = num_classes
        self.patience = patience

        # ── Loss function ──
        # CrossEntropyLoss combines two operations:
        #   1. softmax: converts raw logits to probabilities
        #   2. negative log-likelihood: penalises wrong predictions
        # The "weight" parameter makes the loss care more about the minority class.
        if class_weights is not None:
            class_weights = class_weights.to(self.device)
        self.criterion = nn.CrossEntropyLoss(weight=class_weights)

        # ── Optimizer ──
        # Adam (Adaptive Moment estimation) maintains per-weight learning rates
        # that adapt based on the history of gradients. More stable than plain SGD.
        # filter(requires_grad) = only optimize unfrozen parameters.
        self.optimizer = torch.optim.Adam(
            filter(lambda p: p.requires_grad, model.parameters()),
            lr=lr,
        )

        # ── Mixed precision ──
        # GradScaler prevents underflow when using float16
        self.scaler = GradScaler('cuda', enabled=(self.device == 'cuda'))
        self.use_amp = (self.device == "cuda")

        # ── Early stopping state ──
        self.best_val_loss = float("inf")
        self.best_model_state = None
        self.epochs_without_improvement = 0

    def compute_class_weights(train_loader):
        """
        Compute inverse-frequency weights from the training set.

        If 69% of images are malignant and 31% benign, we want the loss to
        penalise benign mistakes ~2.2x more, so the model can't ignore the
        minority class. Formula: total_samples / (num_classes * class_count).
        """
        counts = np.zeros(2)  # adjust if multiclass
        for _, labels in train_loader:
            for label in labels:
                counts[label.item()] += 1
        weights = len(train_loader.dataset) / (len(counts) * counts)
        return torch.tensor(weights, dtype=torch.float32)

    def _train_one_epoch(self):
        """
        One full pass through the training data.

        Returns:
            avg_loss: mean loss across all batches
            all_preds, all_labels: for metric computation
        """
        self.model.train()   # puts model in training mode (enables dropout, etc.)
        running_loss = 0.0
        all_preds = []
        all_labels = []

        for images, labels in self.train_loader:
            # Move data to GPU (or stay on CPU)
            images = images.to(self.device)
            labels = labels.to(self.device)

            # ── Forward pass (with optional float16) ──
            # autocast automatically uses float16 for safe operations (matmuls)
            # and keeps float32 for sensitive ones (loss, softmax)
            with autocast(device_type=self.device, enabled=self.use_amp):
                logits = self.model(images)        # [B, num_classes]
                loss = self.criterion(logits, labels)

            # ── Backward pass ──
            self.optimizer.zero_grad()             # clear old gradients
            self.scaler.scale(loss).backward()     # compute new gradients (scaled for AMP)
            self.scaler.step(self.optimizer)        # update weights
            self.scaler.update()                    # adjust scale factor for next step

            # Track metrics
            running_loss += loss.item() * images.size(0)
            preds = logits.argmax(dim=1)           # highest score = predicted class
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

        avg_loss = running_loss / len(self.train_loader.dataset)
        return avg_loss, np.array(all_preds), np.array(all_labels)

    @torch.no_grad()   # disables gradient tracking — saves memory during evaluation
    def _validate(self):
        """
        Evaluate on the validation set. No gradient computation, no augmentation.
        """
        self.model.eval()   # puts model in eval mode (disables dropout)
        running_loss = 0.0
        all_preds = []
        all_labels = []
        all_probs = []

        for images, labels in self.val_loader:
            images = images.to(self.device)
            labels = labels.to(self.device)

            with autocast(device_type=self.device, enabled=self.use_amp):
                logits = self.model(images)
                loss = self.criterion(logits, labels)

            running_loss += loss.item() * images.size(0)
            probs = torch.softmax(logits, dim=1)   # logits → probabilities
            preds = logits.argmax(dim=1)

            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())

        avg_loss = running_loss / len(self.val_loader.dataset)
        return avg_loss, np.array(all_preds), np.array(all_labels), np.array(all_probs)

    def _compute_metrics(self, labels, preds, probs=None):
        """
        Compute all the metrics we care about.

        Returns a dict ready to log to W&B.
        """
        metrics = {
            "accuracy":  accuracy_score(labels, preds),
            "macro_f1":  f1_score(labels, preds, average="macro"),
            "precision": precision_score(labels, preds, average="macro", zero_division=0),
            "recall":    recall_score(labels, preds, average="macro", zero_division=0),
        }

        # AUC needs probability scores, not hard predictions.
        # For binary: probability of the positive class (column 1).
        # For multiclass: pass all probabilities, use "ovr" (one-vs-rest).
        if probs is not None:
            try:
                if self.num_classes == 2:
                    metrics["auc_roc"] = roc_auc_score(labels, probs[:, 1])
                else:
                    metrics["auc_roc"] = roc_auc_score(
                        labels, probs, multi_class="ovr", average="macro"
                    )
            except ValueError:
                metrics["auc_roc"] = 0.0   # can fail if a class has 0 samples in batch

        return metrics

    def fit(self, epochs=20):
        """
        The main training loop.

        For each epoch:
          1. Train on all batches
          2. Validate
          3. Print metrics
          4. Check early stopping
          5. Save best model

        Returns:
            history: list of dicts, one per epoch, with all logged metrics
        """
        history = []
        print(f"Training on {self.device} for up to {epochs} epochs (patience={self.patience})")
        print("-" * 80)

        for epoch in range(1, epochs + 1):
            start = time.time()

            # ── Train ──
            train_loss, train_preds, train_labels = self._train_one_epoch()
            train_metrics = self._compute_metrics(train_labels, train_preds)

            # ── Validate ──
            val_loss, val_preds, val_labels, val_probs = self._validate()
            val_metrics = self._compute_metrics(val_labels, val_preds, val_probs)

            elapsed = time.time() - start

            # ── Log ──
            record = {
                "epoch": epoch,
                "train_loss": train_loss,
                "val_loss": val_loss,
                "elapsed": elapsed,
            }
            for k, v in train_metrics.items():
                record[f"train_{k}"] = v
            for k, v in val_metrics.items():
                record[f"val_{k}"] = v
            history.append(record)

            print(
                f"Epoch {epoch:>2d}/{epochs}  "
                f"train_loss={train_loss:.4f}  val_loss={val_loss:.4f}  "
                f"val_acc={val_metrics['accuracy']:.3f}  "
                f"val_f1={val_metrics['macro_f1']:.3f}  "
                f"val_auc={val_metrics.get('auc_roc', 0):.3f}  "
                f"[{elapsed:.1f}s]"
            )

            # ── Early stopping check ──
            if val_loss < self.best_val_loss:
                self.best_val_loss = val_loss
                self.best_model_state = copy.deepcopy(self.model.state_dict())
                self.epochs_without_improvement = 0
                print(f"         ↑ new best val_loss — checkpoint saved")
            else:
                self.epochs_without_improvement += 1
                if self.epochs_without_improvement >= self.patience:
                    print(f"\nEarly stopping at epoch {epoch} (no improvement for {self.patience} epochs)")
                    break

        # Restore the best weights
        if self.best_model_state is not None:
            self.model.load_state_dict(self.best_model_state)
            print("Restored best model weights.")

        return history