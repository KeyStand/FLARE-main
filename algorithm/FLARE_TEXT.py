"""Utilities for extracting transformer layer features and training Ridge-based FLARE classifiers."""

from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader


class TransformerLayer4FeatureExtractor(torch.nn.Module):
    def __init__(self, backbone: torch.nn.Module, layer_num: int, pooling: str = "cls"):
        super().__init__()
        if not (1 <= layer_num <= 4):
            raise ValueError(f"TransformerLayer4FeatureExtractor only supports layers 1-4, got layer_num={layer_num}")

        self.backbone = backbone
        self.layer_num = layer_num
        self.pooling = pooling
        self.feature_dim = int(getattr(backbone.config, "hidden_size", 768))

    def extract_features(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        outputs = self.backbone(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_hidden_states=True,
            return_dict=True,
        )
        hidden_states = outputs.hidden_states
        total_encoder_layers = len(hidden_states) - 1
        mapped_layer = max(1, round(self.layer_num * total_encoder_layers / 4.0))
        hidden = hidden_states[mapped_layer]
        if self.pooling == "cls":
            return hidden[:, 0, :]
        mask = attention_mask.unsqueeze(-1).to(hidden.dtype)
        return (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1.0)


def extract_layer_features_for_loader(
    backbone: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    layer_num: int,
    pooling: str,
    client_id: Optional[int] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    backbone.eval()
    extractor = TransformerLayer4FeatureExtractor(backbone, layer_num=layer_num, pooling=pooling).to(device)
    feats_list: List[torch.Tensor] = []
    labels_list: List[torch.Tensor] = []

    client_tag = f"Client {client_id} " if client_id is not None else ""
    print(f"    [Feature] {client_tag}Layer{layer_num} extraction started")
    with torch.no_grad():
        for batch in loader:
            input_ids = batch["input_ids"].to(device, non_blocking=True)
            attention_mask = batch["attention_mask"].to(device, non_blocking=True)
            feats = extractor.extract_features(input_ids=input_ids, attention_mask=attention_mask)
            feats_list.append(feats.cpu())
            labels_list.append(batch["labels"].cpu())

    X = torch.cat(feats_list, dim=0).numpy()
    y = torch.cat(labels_list, dim=0).numpy()
    return X, y


def collect_ridge_stats(X: np.ndarray, y: np.ndarray, num_classes: int) -> Dict[str, torch.Tensor]:
    X_tensor = torch.from_numpy(X).double()
    y_tensor = torch.from_numpy(y).long()
    D = X_tensor.shape[1]
    class_sum = torch.zeros((num_classes, D), dtype=torch.double)
    class_counts = torch.zeros(num_classes, dtype=torch.double)

    for class_idx in range(num_classes):
        mask = y_tensor == class_idx
        class_counts[class_idx] = mask.sum().double()
        if mask.any():
            class_sum[class_idx] = X_tensor[mask].sum(dim=0)

    return {
        "class_sum": class_sum,
        "total_outer": X_tensor.t() @ X_tensor,
        "class_counts": class_counts,
        "total_count": torch.tensor(float(X_tensor.shape[0]), dtype=torch.double),
    }


def train_ridge_classifier_from_stats(stats: Dict[str, torch.Tensor], reg: float = 1e-3) -> Dict[str, np.ndarray]:
    class_sum_np = stats["class_sum"].cpu().numpy().astype(np.float64, copy=False)
    total_outer_np = stats["total_outer"].cpu().numpy().astype(np.float64, copy=False)
    class_counts_np = stats["class_counts"].cpu().numpy().astype(np.float64, copy=False)
    total_counts_np = float(stats["total_count"].item())
    print(f"  [Ridge] Reconstructing classifier, feature_dim={class_sum_np.shape[1]}, num_classes={class_sum_np.shape[0]}")

    K, D = class_sum_np.shape
    feature_sum = class_sum_np.sum(axis=0)

    augmented_a = np.zeros((D + 1, D + 1), dtype=np.float64)
    augmented_a[:D, :D] = total_outer_np
    augmented_a[:D, D] = feature_sum
    augmented_a[D, :D] = feature_sum
    augmented_a[D, D] = total_counts_np

    augmented_b = np.zeros((D + 1, K), dtype=np.float64)
    augmented_b[:D, :] = class_sum_np.T
    augmented_b[D, :] = class_counts_np

    reg_matrix = np.eye(D + 1, dtype=np.float64)
    reg_matrix[D, D] = 0.0
    system_matrix = augmented_a + reg * reg_matrix

    augmented_w = np.linalg.solve(system_matrix, augmented_b)

    print(f"  [Ridge] Classifier reconstruction completed, W.shape={augmented_w[:D, :].T.shape}")

    return {
        "classes": np.arange(K),
        "W": augmented_w[:D, :].T,
        "b": augmented_w[D, :],
        "augmented_W": augmented_w,
        "class_counts": class_counts_np,
    }


def ridge_predict_scores(X: np.ndarray, ridge: Dict[str, np.ndarray]) -> Tuple[np.ndarray, np.ndarray]:
    classes = ridge["classes"]
    scores = X @ ridge["W"].T + ridge["b"][None, :]
    return scores, classes


def ridge_predict(X: np.ndarray, ridge: Dict[str, np.ndarray]) -> np.ndarray:
    scores, classes = ridge_predict_scores(X, ridge)
    return classes[np.argmax(scores, axis=1)]


def ensemble_predict_scores(
    X_test_list: List[np.ndarray],
    ridge_list: List[Dict[str, np.ndarray]],
) -> np.ndarray:
    assert len(X_test_list) == len(ridge_list), "Feature list and Ridge list must have the same length"
    assert len(X_test_list) > 0, "At least one classifier is required"
    N = X_test_list[0].shape[0]
    global_classes = np.unique(np.concatenate([ridge["classes"] for ridge in ridge_list], axis=0))
    ensemble_scores = np.zeros((N, global_classes.shape[0]), dtype=np.float64)
    class_to_idx = {int(c): idx for idx, c in enumerate(global_classes)}

    for X_test, ridge in zip(X_test_list, ridge_list):
        scores_j, classes_j = ridge_predict_scores(X_test, ridge)
        idx_j = np.array([class_to_idx[int(c)] for c in classes_j], dtype=np.int64)
        ensemble_scores[:, idx_j] += scores_j

    return global_classes[np.argmax(ensemble_scores, axis=1)]


def compute_css_adaptive_coupling_coefficient(class_counts: torch.Tensor) -> float:
    eps = torch.finfo(torch.double).eps
    class_counts = class_counts.double()
    valid_counts = class_counts[class_counts > 0]
    if valid_counts.numel() == 0:
        return 0.0
    k_pos = torch.tensor(float(valid_counts.numel()), dtype=torch.double)
    n_h = k_pos / torch.sum(1.0 / valid_counts.clamp_min(eps)).clamp_min(eps)
    denominator = torch.log1p(n_h)
    if denominator <= eps:
        return 0.0
    adaptive_coupling_coefficient = torch.log1p(n_h / k_pos) / denominator
    return float(torch.clamp(adaptive_coupling_coefficient, 0.0, 1.0).item())


def train_joint_ridge_classifier(
    stats_by_layer: Dict[int, Dict[str, torch.Tensor]],
    cross_outer_by_pair: Dict[Tuple[int, int], torch.Tensor],
    layer_nums: List[int],
    reg: float = 1e-3,
    adaptive_coupling_coefficient: float = 1.0,
) -> Dict[str, np.ndarray]:
    print(f"  [JointRidge] Starting joint reconstruction, adaptive_coupling_coefficient={adaptive_coupling_coefficient:.4f}")
    offsets: Dict[int, Tuple[int, int]] = {}
    start = 0
    for layer_num in layer_nums:
        d = int(stats_by_layer[layer_num]["class_sum"].shape[1])
        offsets[layer_num] = (start, start + d)
        start += d

    first_stats = stats_by_layer[layer_nums[0]]
    K = int(first_stats["class_counts"].shape[0])
    D = start
    A = torch.zeros((D, D), dtype=torch.double)
    B = torch.zeros((D, K), dtype=torch.double)

    for layer_num in layer_nums:
        s, e = offsets[layer_num]
        A[s:e, s:e] = stats_by_layer[layer_num]["total_outer"].double()
        B[s:e, :] = stats_by_layer[layer_num]["class_sum"].double().T

    for i, li in enumerate(layer_nums):
        si, ei = offsets[li]
        for lj in layer_nums[i + 1:]:
            sj, ej = offsets[lj]
            pair = (li, lj)
            if pair not in cross_outer_by_pair:
                raise KeyError(f"Missing aggregated cross_outer for layer pair {pair}")
            block = cross_outer_by_pair[pair].double() * float(adaptive_coupling_coefficient)
            expected_shape = (ei - si, ej - sj)
            if tuple(block.shape) != expected_shape:
                raise ValueError(f"cross_outer for layer pair {pair} should have shape {expected_shape}, got {tuple(block.shape)}")
            A[si:ei, sj:ej] = block
            A[sj:ej, si:ei] = block.T

    feature_sum = torch.cat([stats_by_layer[layer_num]["class_sum"].double().sum(dim=0) for layer_num in layer_nums], dim=0)
    total_counts_np = float(first_stats["total_count"].item())
    class_counts_np = first_stats["class_counts"].cpu().numpy().astype(np.float64, copy=False)

    augmented_a = np.zeros((D + 1, D + 1), dtype=np.float64)
    augmented_a[:D, :D] = A.cpu().numpy()
    augmented_a[:D, D] = feature_sum.cpu().numpy()
    augmented_a[D, :D] = feature_sum.cpu().numpy()
    augmented_a[D, D] = total_counts_np

    augmented_b = np.zeros((D + 1, K), dtype=np.float64)
    augmented_b[:D, :] = B.cpu().numpy()
    augmented_b[D, :] = class_counts_np

    reg_matrix = np.eye(D + 1, dtype=np.float64)
    reg_matrix[D, D] = 0.0
    system_matrix = augmented_a + reg * reg_matrix
    try:
        augmented_w = np.linalg.solve(system_matrix, augmented_b)
    except np.linalg.LinAlgError:
        print("  [JointRidge] Linear system is singular; using pseudo-inverse instead")
        augmented_w = np.linalg.pinv(system_matrix) @ augmented_b
    print(f"  [JointRidge] Joint classifier reconstruction completed, W.shape={augmented_w[:D, :].T.shape}")

    return {
        "classes": np.arange(K),
        "W": augmented_w[:D, :].T,
        "b": augmented_w[D, :],
        "augmented_W": augmented_w,
        "adaptive_coupling_coefficient": np.array(float(adaptive_coupling_coefficient)),
    }


def client_collect_ridge_layer_stats(
    backbone: torch.nn.Module,
    client_loader: DataLoader,
    device: torch.device,
    layer_num: int,
    pooling: str,
    num_classes: int,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, torch.Tensor]]:
    X, y = extract_layer_features_for_loader(backbone, client_loader, device, layer_num, pooling)
    return X, y, collect_ridge_stats(X, y, num_classes)


def server_aggregate_ridge_stats(client_stats: List[Dict[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
    if not client_stats:
        raise ValueError("FLARE requires at least one client statistic")
    return {key: sum(stats[key] for stats in client_stats) for key in client_stats[0]}


def client_collect_crosslayer_ridge_stats(
    backbone: torch.nn.Module,
    client_loader: DataLoader,
    device: torch.device,
    layer_nums: List[int],
    pooling: str,
    num_classes: int,
) -> Tuple[Dict[int, Dict[str, torch.Tensor]], Dict[Tuple[int, int], torch.Tensor]]:
    features_by_layer: Dict[int, torch.Tensor] = {}
    stats_by_layer: Dict[int, Dict[str, torch.Tensor]] = {}
    labels_ref: Optional[np.ndarray] = None

    for layer_num in layer_nums:
        X, y = extract_layer_features_for_loader(backbone, client_loader, device, layer_num, pooling, client_id=None)
        if labels_ref is None:
            labels_ref = y
        elif not np.array_equal(labels_ref, y):
            raise RuntimeError("Within the same client, feature order or labels differ across layers; cross_outer cannot be computed")
        features_by_layer[layer_num] = torch.from_numpy(X).double()
        stats_by_layer[layer_num] = collect_ridge_stats(X, y, num_classes)

    cross_outer_by_pair: Dict[Tuple[int, int], torch.Tensor] = {}
    for i, li in enumerate(layer_nums):
        for lj in layer_nums[i + 1:]:
            cross_outer_by_pair[(li, lj)] = features_by_layer[li].T @ features_by_layer[lj]

    return stats_by_layer, cross_outer_by_pair


def server_aggregate_crosslayer_ridge_stats(
    client_updates: List[Tuple[Dict[int, Dict[str, torch.Tensor]], Dict[Tuple[int, int], torch.Tensor]]],
    layer_nums: List[int],
) -> Tuple[Dict[int, Dict[str, torch.Tensor]], Dict[Tuple[int, int], torch.Tensor]]:
    if not client_updates:
        raise ValueError("FLARE requires at least one cross-layer client statistic")

    aggregated_layers = {
        layer_num: server_aggregate_ridge_stats([update[0][layer_num] for update in client_updates])
        for layer_num in layer_nums
    }
    aggregated_cross: Dict[Tuple[int, int], torch.Tensor] = {}
    for i, li in enumerate(layer_nums):
        for lj in layer_nums[i + 1:]:
            pair = (li, lj)
            aggregated_cross[pair] = sum(update[1][pair] for update in client_updates)
    return aggregated_layers, aggregated_cross


def evaluate_layers_and_ensemble(
    backbone: torch.nn.Module,
    client_loaders: List[DataLoader],
    eval_loader: DataLoader,
    device: torch.device,
    layer_nums: List[int],
    pooling: str,
    ridge_reg: float,
    dataset_name: str,
    num_classes: int,
) -> Tuple[Optional[float], float, float]:
    print("  Each client computes local statistics and cross-layer cross_outer, then uploads them to the server ...")
    client_updates = []
    for client_id, loader in enumerate(client_loaders):
        print(f"  [Client {client_id + 1}/{len(client_loaders)}] Starting to collect cross-layer statistics")
        client_updates.append(
            client_collect_crosslayer_ridge_stats(backbone, loader, device, layer_nums, pooling, num_classes)
        )
    stats_by_layer, cross_outer_by_pair = server_aggregate_crosslayer_ridge_stats(client_updates, layer_nums)

    X_test_list: List[np.ndarray] = []
    y_test: Optional[np.ndarray] = None
    for layer_num in layer_nums:
        print(f"  Extracting Layer{layer_num} test features ...")
        X_test, y_test_layer = extract_layer_features_for_loader(backbone, eval_loader, device, layer_num, pooling)
        if y_test is None:
            y_test = y_test_layer
        else:
            assert np.array_equal(y_test, y_test_layer), "Test labels should be identical across layers"
        X_test_list.append(X_test)

    X_joint_test = np.concatenate(X_test_list, axis=1)
    class_counts = stats_by_layer[layer_nums[0]]["class_counts"]
    adaptive_adaptive_coupling_coefficient = compute_css_adaptive_coupling_coefficient(class_counts)


    adaptive_joint_ridge = train_joint_ridge_classifier(
        stats_by_layer=stats_by_layer,
        cross_outer_by_pair=cross_outer_by_pair,
        layer_nums=layer_nums,
        reg=ridge_reg,
        adaptive_coupling_coefficient=adaptive_adaptive_coupling_coefficient,
    )
    adaptive_scores, adaptive_classes = ridge_predict_scores(X_joint_test, adaptive_joint_ridge)
    adaptive_acc = 100.0 * (adaptive_classes[np.argmax(adaptive_scores, axis=1)] == y_test).mean()

    return float(adaptive_acc), float(adaptive_adaptive_coupling_coefficient)
