"""
Copyright (c) Owkin Inc.
This source code is licensed under the CC BY-NC-SA 4.0 license found in the
LICENSE file in the root directory of this source tree.

Fit function for training a model.
Supports both original LocalAttentionMIL and EnhancedLocalAttentionMIL.
"""
from __future__ import annotations

import torch
import numpy as np
from tqdm import tqdm
import mlflow

from miso.models.enhanced_mil import EnhancedLocalAttentionMIL
from miso.engine.losses import EnhancedLoss


def _is_enhanced(model: torch.nn.Module) -> bool:
    return isinstance(model, EnhancedLocalAttentionMIL)


def _get_optional(batch: dict, key: str, device: str):
    """Return batch tensor on device if present and non-empty, else None."""
    if key not in batch:
        return None
    t = batch[key].float().to(device)
    if t.shape[-1] == 0:
        return None
    return t


def fit(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    criterion: torch.nn.Module,
    train_set: torch.utils.data.Dataset,
    test_set: torch.utils.data.Dataset | None,
    params: dict[str, any],
):
    n_epochs = params["n_epochs"]
    batch_size = params["batch_size"]
    num_workers = params["num_workers"]

    train_loader = torch.utils.data.DataLoader(
        train_set,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
    )

    if test_set is not None:
        test_loader = torch.utils.data.DataLoader(
            test_set,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
        )

    for epoch in range(n_epochs):
        train_loss = training_epoch(model, optimizer, criterion, train_loader)
        mlflow.log_metric("train_loss", train_loss, step=epoch)

    preds, labels, slide_ids, masks, coords = predict(model, test_loader)

    return preds, labels, slide_ids, masks, coords


def training_epoch(model, optimizer, loss_fn, dataloader):
    """Train model for one epoch."""
    model.train()
    train_loss = []

    for batch in tqdm(dataloader, desc="Training..."):
        feats = batch["features"].float().to(model.device_name if _is_enhanced(model) else model.device)
        labels = batch["labels"].float().to(feats.device)
        mask = torch.sum(feats ** 2, dim=-1, keepdim=True) == 0.0
        neighbors = batch["neighbors"].long().to(feats.device)

        if _is_enhanced(model):
            cluster_soft = _get_optional(batch, "cluster_soft", feats.device)
            cell_density = _get_optional(batch, "cell_density", feats.device)
            gene_pred, img_proj, gene_proj, gate = model(
                feats, neighbors, mask,
                cluster_soft=cluster_soft,
                cell_density=cell_density,
                labels=labels,
            )
            if isinstance(loss_fn, EnhancedLoss):
                loss = loss_fn(
                    gene_pred, labels, mask,
                    img_proj=img_proj,
                    gene_proj=gene_proj,
                    gate=gate,
                )
            else:
                loss = loss_fn(gene_pred, labels, mask)
        else:
            pred = model(feats, neighbors, mask)
            loss = loss_fn(pred, labels, mask)

        train_loss.append(loss.detach().cpu().numpy())
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    return np.mean(train_loss)


def predict(model, dataloader):
    """Perform prediction on the test set."""
    model.eval()
    labels_list, preds, coords_list, mask_list, slide_ids_list = [], [], [], [], []

    device = model.device_name if _is_enhanced(model) else model.device

    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Predicting..."):
            feats = batch["features"].float().to(device)
            labels = batch["labels"].float()
            slide_ids = batch["slide_id"]
            coords_ids = batch["coords"]
            mask = torch.sum(feats ** 2, dim=-1, keepdim=True) == 0.0
            neighbors = batch["neighbors"].long().to(device)

            if _is_enhanced(model):
                cluster_soft = _get_optional(batch, "cluster_soft", device)
                cell_density = _get_optional(batch, "cell_density", device)
                gene_pred, _, _, _ = model(
                    feats, neighbors, mask,
                    cluster_soft=cluster_soft,
                    cell_density=cell_density,
                    labels=None,
                )
            else:
                gene_pred = model(feats, neighbors, mask)

            gene_pred = torch.nn.ReLU()(gene_pred).cpu().numpy()

            preds.append(gene_pred)
            labels_list.append(labels.numpy())
            slide_ids_list += list(slide_ids)
            coords_list += list(coords_ids)
            mask_list.append(mask.cpu().numpy())

    slide_ids = np.array(slide_ids_list)
    coords = np.concatenate(coords_list)
    preds = np.concatenate(preds)
    labels = np.concatenate(labels_list)
    masks = np.concatenate(mask_list)

    return preds, labels, slide_ids, masks, coords
