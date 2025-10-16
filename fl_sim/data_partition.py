# fl_sim/data_partition.py
import os
import numpy as np
import pandas as pd
from typing import Dict, List, Tuple
from torch.utils.data import Subset
import torchvision
from torchvision import transforms

DEFAULT_MEAN = (0.4914, 0.4822, 0.4465)
DEFAULT_STD = (0.2470, 0.2435, 0.2616)

def get_cifar10_datasets(data_root: str = "./data"):
    train_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=DEFAULT_MEAN, std=DEFAULT_STD),
    ])
    test_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=DEFAULT_MEAN, std=DEFAULT_STD),
    ])
    train_dataset = torchvision.datasets.CIFAR10(
        root=data_root, train=True, download=True, transform=train_transform
    )
    test_dataset = torchvision.datasets.CIFAR10(
        root=data_root, train=False, download=True, transform=test_transform
    )
    num_classes = 10
    return train_dataset, test_dataset, num_classes

def build_class_to_indices(train_dataset, num_classes: int) -> Dict[int, List[int]]:
    targets = np.array(train_dataset.targets)
    return {c: np.where(targets == c)[0].tolist() for c in range(num_classes)}

def dirichlet_partition_indices(
    class_to_indices: Dict[int, List[int]],
    num_clients: int,
    alpha: float,
    num_classes: int,
    min_size_per_client: int = 1,
    shuffle_within_class: bool = True,
    seed: int = 42,
) -> Tuple[Dict[int, List[int]], List[Tuple[int, int, int]]]:
    rng = np.random.default_rng(seed)
    client_to_indices: Dict[int, List[int]] = {cid: [] for cid in range(num_clients)}
    histogram = np.zeros((num_clients, num_classes), dtype=np.int64)

    for cls in range(num_classes):
        idxs = class_to_indices[cls][:]
        if shuffle_within_class:
            rng.shuffle(idxs)
        n = len(idxs)
        proportions = rng.dirichlet(alpha=np.full(num_clients, alpha))
        alloc = rng.multinomial(n, proportions)
        start = 0
        for cid in range(num_clients):
            count = int(alloc[cid])
            if count > 0:
                sel = idxs[start:start + count]
                client_to_indices[cid].extend(sel)
                histogram[cid, cls] = count
                start += count
        assert start == n, f"Allocation mismatch for class {cls}"

    sizes = {cid: len(v) for cid, v in client_to_indices.items()}
    too_small = [cid for cid, sz in sizes.items() if sz < min_size_per_client]
    if len(too_small) > 0:
        print(f"Warning: {len(too_small)} clients have < {min_size_per_client} samples.")

    # Non-overlap and full coverage:
    all_idxs = set()
    for cid in range(num_clients):
        cur = set(client_to_indices[cid])
        assert all_idxs.isdisjoint(cur), "Overlap detected between clients!"
        all_idxs |= cur
    expected = sum(len(v) for v in class_to_indices.values())
    total_assigned = sum(len(v) for v in client_to_indices.values())
    assert total_assigned == expected, "Some samples were dropped or double-counted."

    histogram_rows: List[Tuple[int, int, int]] = []
    for cid in range(num_clients):
        for cls in range(num_classes):
            cnt = int(histogram[cid, cls])
            if cnt > 0:
                histogram_rows.append((cid, cls, cnt))
    return client_to_indices, histogram_rows

def build_client_subsets(train_dataset, client_to_indices: Dict[int, List[int]]) -> Dict[int, Subset]:
    return {cid: Subset(train_dataset, idxs) for cid, idxs in client_to_indices.items()}

def save_distribution_csv(hist_rows: List[Tuple[int, int, int]], path: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    df = pd.DataFrame(hist_rows, columns=["client_id", "class", "count"])
    df.to_csv(path, index=False)

