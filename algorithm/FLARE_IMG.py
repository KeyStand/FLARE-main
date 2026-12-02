"""Utilities for extracting image features and training joint FLARE classifiers on MobileNet-style backbones."""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from typing import Dict, List, Optional, Tuple, Union




class MobileNetLayerXClassifier(nn.Module):
    def __init__(self, backbone: nn.Module, layer_num: int, num_classes: int = 10, target_dim: int = 1024, etf_model: bool = False):
        super().__init__()
        self.backbone = backbone
        self.layer_num = layer_num
        self.etf_model = etf_model
        if layer_num == 1:
            pool_map = {256: (4, 4), 512: (4, 8), 1024: (8, 8), 2048: (8, 16)}
            h_out, w_out = pool_map[target_dim]
            self.pool = nn.AdaptiveAvgPool2d((h_out, w_out))
            self.feature_dim = 16 * h_out * w_out
        elif layer_num == 2:
            pool_map = {256: (2, 4), 512: (2, 8), 1024: (4, 8), 2048: (4, 16)}
            h_out, w_out = pool_map[target_dim]
            self.pool = nn.AdaptiveAvgPool2d((h_out, w_out))
            self.feature_dim = 32 * h_out * w_out
        elif layer_num == 3:
            pool_map = {256: ((1, 3), 288), 512: ((2, 3), 576), 1024: ((3, 4), 1152), 2048: ((4, 6), 2304)}
            (h_out, w_out), actual_dim = pool_map[target_dim]
            self.pool = nn.AdaptiveAvgPool2d((h_out, w_out))
            self.feature_dim = actual_dim
            self.target_dim = actual_dim
        elif layer_num == 4:
            pool_map = {256: ((1, 1), 1280), 512: ((1, 1), 1280), 1024: ((1, 1), 1280), 2048: ((1, 2), 2560)}
            (h_out, w_out), actual_dim = pool_map[target_dim]
            self.pool = nn.AdaptiveAvgPool2d((h_out, w_out))
            self.feature_dim = actual_dim
            self.target_dim = actual_dim
            self.proj = None
        else:
            raise ValueError(f"MobileNetLayerXClassifier only supports layers 1/2/3/4, got layer_num={layer_num}")

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        out = F.relu(self.backbone.bn1(self.backbone.conv1(x)))
        if self.layer_num == 1:
            out = self.backbone.layers[0](out)
        elif self.layer_num == 2:
            for i in range(6):
                out = self.backbone.layers[i](out)
        elif self.layer_num == 3:
            for i in range(13):
                out = self.backbone.layers[i](out)
        elif self.layer_num == 4:
            for i in range(len(self.backbone.layers)):
                out = self.backbone.layers[i](out)
            out = F.relu(self.backbone.bn2(self.backbone.conv2(out)))
            if self.etf_model:
                out = F.normalize(out, p=2, dim=1)
        out = self.pool(out)
        return torch.flatten(out, 1)


def extract_layer_features(model: nn.Module, loader: DataLoader, device: torch.device, layer_num: int, target_dim: int, num_classes: int, model_type: str, is_etf: bool = False) -> Tuple[np.ndarray, np.ndarray]:
    model.eval()
    feats_list: List[torch.Tensor] = []
    labels_list: List[torch.Tensor] = []
    if model_type.lower() in ['mobilenetv2', 'mobilenet']:
        feature_extractor = MobileNetLayerXClassifier(model, layer_num=layer_num, num_classes=num_classes, target_dim=target_dim, etf_model=is_etf).to(device)
        def forward_extract(x: torch.Tensor) -> torch.Tensor:
            with torch.no_grad():
                return feature_extractor.extract_features(x)
    else:
        raise ValueError(f"Unsupported model type: {model_type}")
    with torch.no_grad():
        for inputs, targets in loader:
            inputs = inputs.to(device, non_blocking=True)
            feats = forward_extract(inputs)
            feats_list.append(feats.cpu())
            labels_list.append(targets.cpu())
    return torch.cat(feats_list, dim=0).numpy(), torch.cat(labels_list, dim=0).numpy()




def ridge_predict_scores(X: np.ndarray, ridge: Dict[str, np.ndarray]) -> Tuple[np.ndarray, np.ndarray]:
    classes = ridge["classes"]
    scores = X @ ridge["W"].T + ridge["b"][None, :]
    return scores, classes



def client_collect_layer_stats(model: nn.Module, loader: DataLoader, device: torch.device, layer_num: int, target_dim: int, num_classes: int, model_type: str, is_etf: bool = False) -> Dict[str, torch.Tensor]:
    feature_dim: Optional[int] = None
    class_sum = torch.zeros((num_classes, 0), dtype=torch.float32, device=device)
    class_counts = torch.zeros(num_classes, dtype=torch.float32, device=device)
    total_count = torch.tensor(0.0, dtype=torch.float32, device=device)
    total_outer: Optional[torch.Tensor] = None
    feature_sum: Optional[torch.Tensor] = None
    model.eval()
    with torch.no_grad():
        for inputs, targets in loader:
            inputs = inputs.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True).long()
            feats = _extract_single_layer_features(model, inputs, layer_num, target_dim, num_classes, model_type, device, is_etf=is_etf).detach()
            if feature_dim is None:
                feature_dim = feats.shape[1]
                class_sum = torch.zeros((num_classes, feature_dim), dtype=torch.float32, device=device)
                total_outer = torch.zeros((feature_dim, feature_dim), dtype=torch.float32, device=device)
                feature_sum = torch.zeros(feature_dim, dtype=torch.float32, device=device)
            for cls in range(num_classes):
                cls_mask = targets == cls
                if cls_mask.any():
                    cls_feats = feats[cls_mask]
                    class_sum[cls] += cls_feats.sum(dim=0)
                    class_counts[cls] += float(cls_feats.size(0))
            total_outer += feats.t() @ feats
            feature_sum += feats.sum(dim=0)
            total_count += float(targets.size(0))
    if feature_dim is None or total_outer is None or feature_sum is None:
        raise RuntimeError(f"Failed to extract any features for Layer{layer_num} from the client data")
    return {"class_sum": class_sum.cpu().double(), "total_outer": total_outer.cpu().double(), "class_counts": class_counts.cpu().double(), "total_count": total_count.cpu().double(), "feature_sum": feature_sum.cpu().double(), "feature_dim": torch.tensor(float(feature_dim), dtype=torch.double)}


def _extract_single_layer_features(model: nn.Module, inputs: torch.Tensor, layer_num: int, target_dim: int, num_classes: int, model_type: str, device: torch.device, is_etf: bool = False) -> torch.Tensor:
    model_type = model_type.lower()
    if model_type in ['mobilenetv2', 'mobilenet']:
        feature_extractor = MobileNetLayerXClassifier(model, layer_num=layer_num, num_classes=num_classes, target_dim=target_dim, etf_model=is_etf).to(device)
        return feature_extractor.extract_features(inputs)
    raise ValueError(f"Unsupported model type: {model_type}")


def aggregate_layer_stats(class_sum_list: List[torch.Tensor], total_outer_list: List[torch.Tensor], class_counts_list: List[torch.Tensor], total_count_list: List[torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    total_counts = sum(total_count_list)
    class_counts = sum(class_counts_list)
    class_sum = sum(class_sum_list)
    total_outer = sum(total_outer_list)
    return class_sum.double(), total_outer.double(), class_counts.double(), total_counts.double()


def aggregate_joint_layer_stats(
    client_updates: List[Tuple[Dict[int, Dict[str, torch.Tensor]], Dict[Tuple[int, int], torch.Tensor]]],
    layer_nums: List[int],
) -> Tuple[Dict[int, Dict[str, torch.Tensor]], Dict[Tuple[int, int], torch.Tensor]]:
    if not client_updates:
        raise ValueError("client_updates cannot be empty")

    aggregated_layers: Dict[int, Dict[str, torch.Tensor]] = {}
    for layer_num in layer_nums:
        layer_stats = [stats_by_layer[layer_num] for stats_by_layer, _ in client_updates]
        aggregated_layers[layer_num] = {
            key: sum(stats[key] for stats in layer_stats)
            for key in ("class_sum", "total_outer", "class_counts", "total_count")
        }

    aggregated_cross: Dict[Tuple[int, int], torch.Tensor] = {}
    for i, li in enumerate(layer_nums):
        for lj in layer_nums[i + 1:]:
            pair = (li, lj)
            aggregated_cross[pair] = sum(cross_outer[pair] for _, cross_outer in client_updates)

    return aggregated_layers, aggregated_cross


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


def build_FLARE_from_stats(class_sum: torch.Tensor, total_outer: torch.Tensor, total_counts: torch.Tensor, class_counts: torch.Tensor, reg: float = 1e-3) -> Dict[str, np.ndarray]:
    class_sum_np = class_sum.cpu().numpy().astype(np.float64, copy=False)
    total_outer_np = total_outer.cpu().numpy().astype(np.float64, copy=False)
    class_counts_np = class_counts.cpu().numpy().astype(np.float64, copy=False)
    total_counts_np = float(total_counts.item())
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
    try:
        augmented_w = np.linalg.solve(system_matrix, augmented_b)
    except np.linalg.LinAlgError:
        augmented_w = np.linalg.pinv(system_matrix) @ augmented_b
    return {"classes": np.arange(K), "W": augmented_w[:D, :].T, "b": augmented_w[D, :], "augmented_W": augmented_w, "class_counts": class_counts_np}


def compute_adaptive_coupling_coefficient(class_counts: torch.Tensor) -> float:
    eps = torch.finfo(torch.double).eps
    class_counts = class_counts.double()
    valid_counts = class_counts[class_counts > 0]
    if valid_counts.numel() == 0:
        return 0.0
    k_pos = torch.tensor(float(valid_counts.numel()), dtype=torch.double, device=valid_counts.device)
    n_h = k_pos / torch.sum(1.0 / valid_counts.clamp_min(eps)).clamp_min(eps)
    denominator = torch.log1p(n_h)
    if denominator <= eps:
        return 0.0
    adaptive_coupling_coefficient = torch.log1p(n_h / k_pos) / denominator
    return float(torch.clamp(adaptive_coupling_coefficient, 0.0, 1.0).item())


def build_joint_FLARE_from_stats(class_sum_by_layer: Dict[int, torch.Tensor], total_outer_by_layer: Dict[int, torch.Tensor], cross_outer: Dict[Tuple[int, int], torch.Tensor], total_counts: torch.Tensor, class_counts: torch.Tensor, layer_nums: List[int], reg: float = 1e-3, adaptive_coupling_coefficient: float = 1.0) -> Dict[str, np.ndarray]:
    offsets: Dict[int, Tuple[int, int]] = {}
    start = 0
    for layer_num in layer_nums:
        d = int(class_sum_by_layer[layer_num].shape[1])
        offsets[layer_num] = (start, start + d)
        start += d
    K = int(class_counts.shape[0])
    D = start
    A = torch.zeros((D, D), dtype=torch.double)
    B = torch.zeros((D, K), dtype=torch.double)
    for layer_num in layer_nums:
        s, e = offsets[layer_num]
        A[s:e, s:e] = total_outer_by_layer[layer_num].double()
        B[s:e, :] = class_sum_by_layer[layer_num].double().T
    for i, li in enumerate(layer_nums):
        si, ei = offsets[li]
        for lj in layer_nums[i + 1:]:
            sj, ej = offsets[lj]
            key = (li, lj)
            if key not in cross_outer:
                raise KeyError(f"Missing cross-layer second-order moment {key}")
            block = cross_outer[key].double() * float(adaptive_coupling_coefficient)
            A[si:ei, sj:ej] = block
            A[sj:ej, si:ei] = block.T
    feature_sum = torch.cat([class_sum_by_layer[layer_num].double().sum(dim=0) for layer_num in layer_nums], dim=0)
    total_counts_np = float(total_counts.item())
    class_counts_np = class_counts.cpu().numpy().astype(np.float64, copy=False)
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
        augmented_w = np.linalg.pinv(system_matrix) @ augmented_b
    return {"classes": np.arange(K), "W": augmented_w[:D, :].T, "b": augmented_w[D, :], "augmented_W": augmented_w}


def run_FLARE(model: nn.Module, client_loaders: List[DataLoader], test_loader: DataLoader, device: torch.device, num_classes: int, layer_nums: List[int] = [1, 2, 3, 4], target_dim: int = 1024, model_type: str = 'mobilenetv2', reg: float = 1e-3, adaptive_coupling_coefficient_sweep: Optional[List[float]] = [0.0, 0.2, 0.4, 0.6,0.8, 1.0], is_etf: bool = False, pseudo_prototypes_per_class: int = 1000, pseudo_seed: int = 0) -> Tuple[float, Optional[float], Dict[float, float]]:
    print(f"\n[FLARE] Performing joint cross-layer reconstruction with layers {layer_nums}")
    X_test_list: List[np.ndarray] = []
    y_test = None
    client_joint_stats_list: List[Dict[int, Dict[str, torch.Tensor]]] = []
    for client_id, client_loader in enumerate(client_loaders):
        client_stats: Dict[int, Dict[str, torch.Tensor]] = {}
        for layer_num in layer_nums:
            stats = client_collect_layer_stats(model=model, loader=client_loader, device=device, layer_num=layer_num, target_dim=target_dim, num_classes=num_classes, model_type=model_type, is_etf=is_etf)
            client_stats[layer_num] = stats
        layer_feature_batches: Dict[int, List[torch.Tensor]] = {ln: [] for ln in layer_nums}
        for inputs, _ in client_loader:
            inputs = inputs.to(device, non_blocking=True)
            for layer_num in layer_nums:
                feats = _extract_single_layer_features(model, inputs, layer_num, target_dim, num_classes, model_type, device, is_etf=is_etf).detach()
                layer_feature_batches[layer_num].append(feats)
        for i, li in enumerate(layer_nums):
            fi_all = torch.cat(layer_feature_batches[li], dim=0)
            for lj in layer_nums[i + 1:]:
                fj_all = torch.cat(layer_feature_batches[lj], dim=0)
                client_stats.setdefault((li, lj), {})["cross_outer"] = fi_all.t() @ fj_all
        client_joint_stats_list.append(client_stats)
        if (client_id + 1) % 10 == 0 or client_id == len(client_loaders) - 1:
            print(f"    Client {client_id}: cross-layer statistics collected")
    class_sum_by_layer = {ln: sum(c[ln]["class_sum"] for c in client_joint_stats_list) for ln in layer_nums}
    total_outer_by_layer = {ln: sum(c[ln]["total_outer"] for c in client_joint_stats_list) for ln in layer_nums}
    cross_outer = {(li, lj): sum(c[(li, lj)]["cross_outer"] for c in client_joint_stats_list) for i, li in enumerate(layer_nums) for lj in layer_nums[i + 1:]}
    class_counts = sum(c[layer_nums[0]]["class_counts"] for c in client_joint_stats_list)
    total_counts = sum(c[layer_nums[0]]["total_count"] for c in client_joint_stats_list)
    adaptive_adaptive_coupling_coefficient = compute_adaptive_coupling_coefficient(class_counts)
    for layer_num in layer_nums:
        X_test, y_test_layer = extract_layer_features(model=model, loader=test_loader, device=device, layer_num=layer_num, target_dim=target_dim, num_classes=num_classes, model_type=model_type, is_etf=is_etf)
        if y_test is None:
            y_test = y_test_layer
        else:
            assert np.array_equal(y_test, y_test_layer), "Test labels should be identical across layers"
        X_test_list.append(X_test)
    baseline_joint_ridge = build_joint_FLARE_from_stats(class_sum_by_layer, total_outer_by_layer, cross_outer, total_counts, class_counts, layer_nums, reg=reg, adaptive_coupling_coefficient=0.0)
    baseline_scores_joint, baseline_classes_joint = ridge_predict_scores(np.concatenate(X_test_list, axis=1), baseline_joint_ridge)
    baseline_y_test_joint = baseline_classes_joint[np.argmax(baseline_scores_joint, axis=1)]
    baseline_joint_acc = float(100.0 * (baseline_y_test_joint == y_test).mean())
    adaptive_joint_ridge = build_joint_FLARE_from_stats(class_sum_by_layer, total_outer_by_layer, cross_outer, total_counts, class_counts, layer_nums, reg=reg, adaptive_coupling_coefficient=adaptive_adaptive_coupling_coefficient)
    adaptive_scores_joint, adaptive_classes_joint = ridge_predict_scores(np.concatenate(X_test_list, axis=1), adaptive_joint_ridge)
    adaptive_y_test_joint = adaptive_classes_joint[np.argmax(adaptive_scores_joint, axis=1)]
    joint_cross_layer_acc = float(100.0 * (adaptive_y_test_joint == y_test).mean())
    print(f"  Original joint classification accuracy: {baseline_joint_acc:.2f}%")
    print(f"  FLARE joint classification accuracy: {joint_cross_layer_acc:.2f}%")
    return baseline_joint_acc, joint_cross_layer_acc, {float(adaptive_adaptive_coupling_coefficient): float(joint_cross_layer_acc)}
