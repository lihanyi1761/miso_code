"""
Enhanced Local Attention MIL with three biological priors:
1. Cluster soft assignment prior (tissue microenvironment conditioning)
2. Cell density gating (sparsity prior from nuclei detection)
3. Cross-modal contrastive alignment (image-gene InfoNCE)
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, List

from miso.models.layers import MaskedLinear
from miso.models.local_attention import Transformer


class ClusterPriorEncoder(nn.Module):
    """Encode soft cluster assignment vector into feature space."""

    def __init__(self, n_clusters: int, d_model: int):
        super().__init__()
        self.proj = nn.Linear(n_clusters, d_model)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, cluster_soft: torch.Tensor) -> torch.Tensor:
        # cluster_soft: (B, N, C) -> (B, N, D)
        return self.norm(self.proj(cluster_soft))


class CellGatingMLP(nn.Module):
    """Compute per-spot gate from cell density features.

    Gate near 0 suppresses predictions in cell-sparse regions.
    """

    def __init__(self, cell_feat_dim: int = 7):
        super().__init__()
        self.gate = nn.Sequential(
            nn.Linear(cell_feat_dim, 16),
            nn.ReLU(),
            nn.Linear(16, 1),
            nn.Sigmoid(),
        )

    def forward(self, cell_density: torch.Tensor) -> torch.Tensor:
        # cell_density: (B, N, F) -> (B, N, 1)
        return self.gate(cell_density)


class GeneProjector(nn.Module):
    """Project gene expression into contrastive embedding space."""

    def __init__(self, n_genes: int, d_proj: int):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(n_genes, d_proj),
            nn.LayerNorm(d_proj),
            nn.ReLU(),
            nn.Linear(d_proj, d_proj),
        )

    def forward(self, gene_expr: torch.Tensor) -> torch.Tensor:
        # gene_expr: (B, N, G) -> (B, N, D_proj) L2-normalized
        return F.normalize(self.proj(gene_expr), dim=-1)


class EnhancedLocalAttentionMIL(nn.Module):
    """LocalAttentionMIL enhanced with three biological priors.

    Parameters
    ----------
    input_dim : int
        Input feature dimension (e.g. 768 for H-optimus-mini CLS token).
    output_dim : int
        Number of genes to predict.
    n_clusters : int
        Number of clusters for soft assignment prior. Set to 0 to disable.
    cell_feat_dim : int
        Cell density feature dimension. Set to 0 to disable cell gating.
    d_proj : int
        Projection dimension for contrastive learning heads.
    emb_dim : Optional[int]
        Optional linear embedding before transformer.
    depth : int
        Number of transformer layers.
    d_model : int
        Transformer hidden dimension.
    num_heads : int
        Number of attention heads.
    feed_forward_hidden : Optional[List[int]]
    dropout : float
    device : str
    """

    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        n_clusters: int = 15,
        cell_feat_dim: int = 7,
        d_proj: int = 128,
        emb_dim: Optional[int] = None,
        depth: int = 1,
        d_model: int = 128,
        num_heads: int = 4,
        feed_forward_hidden: Optional[List[int]] = None,
        dropout: float = 0.0,
        device: str = "cuda",
    ):
        super().__init__()
        self.device_name = device
        self.n_clusters = n_clusters
        self.cell_feat_dim = cell_feat_dim

        # --- Optional prior encoders ---
        self.use_cluster_prior = n_clusters > 0
        if self.use_cluster_prior:
            self.cluster_encoder = ClusterPriorEncoder(n_clusters, input_dim)

        self.use_cell_gating = cell_feat_dim > 0
        if self.use_cell_gating:
            self.cell_gating = CellGatingMLP(cell_feat_dim)

        # --- Backbone (mirrors LocalAttentionMIL internals) ---
        if emb_dim is not None:
            self.emb_layer = MaskedLinear(
                in_features=input_dim,
                out_features=emb_dim,
                bias=True,
                mask_value=0.0,
            )
            self.emb_dim = emb_dim
            self.enable_embedding = True
        else:
            self.emb_dim = input_dim
            self.enable_embedding = False

        self.transformer = Transformer(
            in_features=self.emb_dim,
            depth=depth,
            d_model=d_model,
            num_heads=num_heads,
            feed_forward_hidden=feed_forward_hidden,
            dropout=dropout,
        )

        # --- Prediction head ---
        self.mlp = MaskedLinear(self.emb_dim, output_dim, mask_value=0.0)

        # --- Contrastive projection heads (always present) ---
        self.img_projector = nn.Sequential(
            nn.Linear(self.emb_dim, d_proj),
            nn.LayerNorm(d_proj),
            nn.ReLU(),
            nn.Linear(d_proj, d_proj),
        )
        self.gene_projector = GeneProjector(output_dim, d_proj)

        self.to(device)

    def forward(
        self,
        x: torch.Tensor,
        neighbors: torch.LongTensor,
        mask: Optional[torch.BoolTensor] = None,
        cluster_soft: Optional[torch.Tensor] = None,
        cell_density: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None,
    ):
        """Forward pass.

        Parameters
        ----------
        x : torch.Tensor
            (B, N, D_input) tile CLS features.
        neighbors : torch.LongTensor
            (B, N, K) spatial neighbor indices.
        mask : Optional[torch.BoolTensor]
            (B, N, 1) True for padded positions.
        cluster_soft : Optional[torch.Tensor]
            (B, N, C) soft cluster assignment. If None, prior is skipped.
        cell_density : Optional[torch.Tensor]
            (B, N, F) cell density features. If None, gating is skipped.
        labels : Optional[torch.Tensor]
            (B, N, G) gene expression GT. Required for contrastive loss
            during training; None during inference.

        Returns
        -------
        gene_pred : torch.Tensor
            (B, N, G) predicted gene expression.
        img_proj : torch.Tensor or None
            (B, N, D_proj) L2-normalized image projection (training only).
        gene_proj : torch.Tensor or None
            (B, N, D_proj) L2-normalized gene projection (training only).
        gate : torch.Tensor or None
            (B, N, 1) cell gate values (for gate loss computation).
        """
        # Ensure batch dim
        if x.ndim == 2:
            x = x.unsqueeze(0)
            if mask is not None:
                mask = mask.unsqueeze(0)

        # Step 1: cluster prior conditioning (residual add)
        if self.use_cluster_prior and cluster_soft is not None:
            x = x + self.cluster_encoder(cluster_soft)

        # Step 2: optional embedding layer
        if self.enable_embedding:
            x = self.emb_layer(x, mask)

        # Step 3: local attention transformer
        x = self.transformer(x, neighbors, mask)

        # Step 4: cell density gating
        gate = None
        if self.use_cell_gating and cell_density is not None:
            gate = self.cell_gating(cell_density)  # (B, N, 1)
            x_gated = x * gate
        else:
            x_gated = x

        # Step 5: gene prediction
        gene_pred = self.mlp(x_gated, mask)

        # Step 6: contrastive projections (only when labels available)
        img_proj = None
        gene_proj = None
        if labels is not None:
            img_proj = F.normalize(self.img_projector(x_gated), dim=-1)
            gene_proj = self.gene_projector(labels)

        return gene_pred, img_proj, gene_proj, gate
