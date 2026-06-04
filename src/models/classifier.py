"""
Breast histopathology classifier.
Pretrained ResNet50 with a replaced classification head.
"""

import torch.nn as nn
from torchvision.models import resnet50, ResNet50_Weights


class BreastHistoClassifier(nn.Module):
    """
    Transfer-learning classifier built on ResNet50.

    Architecture:
        [Input 3×224×224]
            ↓
        [ResNet50 backbone]  ← pretrained on ImageNet (frozen initially)
            ↓
        [2048-dim feature vector]
            ↓
        [Dropout]            ← regularization to reduce overfitting
            ↓
        [Linear → num_classes] ← the only new layer we train first
    """

    def __init__(self, num_classes=2, pretrained=True, freeze_backbone=True, dropout=0.3):
        """
        Args:
            num_classes: 2 for binary (benign/malignant), 8 for subtypes
            pretrained: if True, load ImageNet weights (almost always True)
            freeze_backbone: if True, lock the pretrained weights initially
            dropout: probability of dropping a feature during training.
                     This randomly "turns off" 30% of the 2048 features each
                     forward pass, forcing the network to not rely on any
                     single feature too heavily. Only active during training —
                     at test time all features are used.
        """
        super().__init__()

        # Load ResNet50 with pretrained ImageNet weights.
        # This single line downloads ~100MB of weights the first time —
        # millions of numbers that encode everything the network learned
        # from 1.2 million ImageNet images.
        weights = ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
        self.backbone = resnet50(weights=weights)

        # The backbone's original final layer:
        #   self.backbone.fc = Linear(in_features=2048, out_features=1000)
        # We need to know in_features (2048) to build our replacement.
        in_features = self.backbone.fc.in_features

        # Replace the final layer with our own head.
        # nn.Sequential chains layers: dropout first, then the linear classifier.
        self.backbone.fc = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(in_features, num_classes),
        )

        # Optionally freeze the backbone so only the head trains initially
        if freeze_backbone:
            self.freeze_backbone()

    def freeze_backbone(self):
        """
        Lock all pretrained weights. Only the new head (self.backbone.fc)
        will have requires_grad=True, so only it gets updated by the optimizer.
        """
        for name, param in self.backbone.named_parameters():
            # "fc" appears in the name of parameters belonging to our new head
            if "fc" not in name:
                param.requires_grad = False

    def unfreeze_backbone(self):
        """
        Unlock everything for full fine-tuning (Phase 2 of training).
        Call this after the head is trained, then use a smaller learning rate.
        """
        for param in self.backbone.parameters():
            param.requires_grad = True

    def count_trainable_params(self):
        """How many parameters will the optimizer actually update right now?"""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def count_total_params(self):
        """Total parameters in the model (frozen + unfrozen)."""
        return sum(p.numel() for p in self.parameters())

    def forward(self, x):
        """
        The forward pass. x is a batch of images: shape [B, 3, 224, 224].
        Returns logits (raw scores) of shape [B, num_classes].

        "Logits" = unnormalized scores, one per class. The highest score is
        the model's prediction. During training we feed these into the loss
        function (CrossEntropyLoss), which internally converts them to
        probabilities. During inference we can get probabilities ourselves
        with torch.softmax(logits, dim=1).
        """
        return self.backbone(x)