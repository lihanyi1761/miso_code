"""
Copyright (c) Owkin Inc.
This source code is licensed under the CC BY-NC-SA 4.0 license found in the
LICENSE file in the root directory of this source tree.

Module implementing loss functions.
"""
import torch
import torch.nn.functional as F

from torch.nn import CosineSimilarity


class LossWrapper(torch.nn.Module):
    """Wrapper around a regular loss to add a mask input.

    Parameters
    ----------
    loss_fn : nn.Module
        loss, needs to be unreduced.
    """

    def __init__(self, loss_fn):
        super().__init__()
        self.loss = loss_fn

    def forward(self, preds, labels, mask):
        """Forward function."""
        loss = self.loss(preds, labels)
        return self.loss(preds, labels)


class CosineSimilarityLoss(torch.nn.Module):
    """Loss based on cosine similarity used to train models.
    """

    def __init__(self, eps=1e-8):
        super().__init__()
        self.loss_fn = CosineSimilarity(dim=1, eps=eps)

    def forward(self, pred, label, mask=None):
        """Compute forward pass."""
        loss = 1 - self.loss_fn(pred, label)
        loss = torch.mean(loss)
        return loss


class InfoNCELoss(torch.nn.Module):
    """Spot-level InfoNCE contrastive loss between image and gene projections.

    Positive pairs: same spot's img_proj and gene_proj.
    Negative pairs: all other spots within the batch (flattened across slides).

    Parameters
    ----------
    temperature : float
        Softmax temperature. Default 0.07.
    """

    def __init__(self, temperature: float = 0.07):
        super().__init__()
        self.temperature = temperature

    def forward(
        self,
        img_proj: torch.Tensor,
        gene_proj: torch.Tensor,
        mask: torch.Tensor = None,
    ) -> torch.Tensor:
        """
        Parameters
        ----------
        img_proj : torch.Tensor
            (B, N, D) L2-normalized image projections.
        gene_proj : torch.Tensor
            (B, N, D) L2-normalized gene projections.
        mask : torch.Tensor, optional
            (B, N, 1) bool, True for padded spots to exclude.

        Returns
        -------
        torch.Tensor
            Scalar InfoNCE loss.
        """
        B, N, D = img_proj.shape

        # Flatten to (B*N, D) and filter out padded spots
        img_flat = img_proj.reshape(B * N, D)
        gene_flat = gene_proj.reshape(B * N, D)

        if mask is not None:
            valid = ~mask.reshape(B * N)  # (B*N,) True = valid
            img_flat = img_flat[valid]
            gene_flat = gene_flat[valid]

        n = img_flat.shape[0]
        if n == 0:
            return img_proj.sum() * 0.0

        # Similarity matrix (n, n)
        logits = torch.matmul(img_flat, gene_flat.T) / self.temperature
        labels = torch.arange(n, device=img_flat.device)

        # Symmetric loss: img->gene and gene->img
        loss_i2g = F.cross_entropy(logits, labels)
        loss_g2i = F.cross_entropy(logits.T, labels)
        return (loss_i2g + loss_g2i) / 2.0


class CellGatingLoss(torch.nn.Module):
    """Sparsity constraint: low-density spots should predict near-zero expression.

    For spots where gate < threshold, penalizes non-zero gene predictions.

    Parameters
    ----------
    gate_threshold : float
        Spots with gate below this value are considered cell-sparse.
    """

    def __init__(self, gate_threshold: float = 0.3):
        super().__init__()
        self.gate_threshold = gate_threshold

    def forward(
        self,
        gene_pred: torch.Tensor,
        gate: torch.Tensor,
        mask: torch.Tensor = None,
    ) -> torch.Tensor:
        """
        Parameters
        ----------
        gene_pred : torch.Tensor
            (B, N, G) predicted gene expression.
        gate : torch.Tensor
            (B, N, 1) gate values in [0, 1].
        mask : torch.Tensor, optional
            (B, N, 1) bool, True for padded spots.

        Returns
        -------
        torch.Tensor
            Scalar sparsity loss.
        """
        # Identify low-density spots
        low_density = (gate < self.gate_threshold).float()  # (B, N, 1)

        if mask is not None:
            low_density = low_density * (~mask).float()

        # Penalize absolute prediction magnitude in low-density spots
        penalty = low_density * gene_pred.abs().mean(dim=-1, keepdim=True)
        n_low = low_density.sum().clamp(min=1.0)
        return penalty.sum() / n_low


class EnhancedLoss(torch.nn.Module):
    """Combined loss for EnhancedLocalAttentionMIL.

    L_total = w_pred * L_pred + w_contrast * L_contrast + w_gate * L_gate

    Parameters
    ----------
    w_pred : float
    w_contrast : float
    w_gate : float
    temperature : float
        InfoNCE temperature.
    gate_threshold : float
        Threshold for cell gating sparsity loss.
    """

    def __init__(
        self,
        w_pred: float = 1.0,
        w_contrast: float = 0.1,
        w_gate: float = 0.05,
        temperature: float = 0.07,
        gate_threshold: float = 0.3,
    ):
        super().__init__()
        self.w_pred = w_pred
        self.w_contrast = w_contrast
        self.w_gate = w_gate
        self.pred_loss = CosineSimilarityLoss()
        self.contrast_loss = InfoNCELoss(temperature=temperature)
        self.gate_loss = CellGatingLoss(gate_threshold=gate_threshold)

    def forward(
        self,
        gene_pred: torch.Tensor,
        labels: torch.Tensor,
        mask: torch.Tensor = None,
        img_proj: torch.Tensor = None,
        gene_proj: torch.Tensor = None,
        gate: torch.Tensor = None,
    ) -> torch.Tensor:
        """
        Parameters
        ----------
        gene_pred : (B, N, G)
        labels : (B, N, G)
        mask : (B, N, 1) optional
        img_proj : (B, N, D) optional, for contrastive loss
        gene_proj : (B, N, D) optional, for contrastive loss
        gate : (B, N, 1) optional, for gating loss

        Returns
        -------
        torch.Tensor
            Scalar total loss.
        """
        # Flatten (B,N,G) -> (B*N, G) for CosineSimilarityLoss
        B, N, G = gene_pred.shape
        pred_flat = gene_pred.reshape(B * N, G)
        label_flat = labels.reshape(B * N, G)
        loss = self.w_pred * self.pred_loss(pred_flat, label_flat, mask)

        if img_proj is not None and gene_proj is not None:
            loss = loss + self.w_contrast * self.contrast_loss(
                img_proj, gene_proj, mask
            )

        if gate is not None and self.w_gate > 0:
            loss = loss + self.w_gate * self.gate_loss(gene_pred, gate, mask)

        return loss
