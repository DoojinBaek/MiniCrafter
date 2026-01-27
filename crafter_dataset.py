"""
PyTorch Dataset classes for Crafter compositional learning.

Datasets:
1. CrafterTrainDataset: Training dataset (single observations)
2. CrafterTestDataset: Test dataset with paired observations for transferability evaluation
"""

import pickle
import torch
import numpy as np
from torch.utils.data import Dataset
from pathlib import Path


class CrafterTrainDataset(Dataset):
    """
    Training dataset for Crafter compositional learning.

    Each item contains:
    - cells: (2, 63, 14) tensor - [before_state, after_state]
    - composition: tuple of action names (ground truth)
    - length: int (number of actions)
    """

    def __init__(self, data_path: str):
        """
        Args:
            data_path: Path to train.pkl file
        """
        with open(data_path, 'rb') as f:
            self.data = pickle.load(f)

        # Pre-convert to tensors for efficiency
        self.cells = []
        self.compositions = []
        self.lengths = []

        for obs in self.data:
            # Stack before and after states: (2, 63, 14)
            before = torch.from_numpy(obs['before']).float()
            after = torch.from_numpy(obs['after']).float()
            cells = torch.stack([before, after], dim=0)

            self.cells.append(cells)
            self.compositions.append(obs['composition'])
            self.lengths.append(obs['length'])

        # Stack all cells into single tensor for faster access
        self.cells = torch.stack(self.cells, dim=0)  # (N, 2, 63, 14)
        self.lengths = torch.tensor(self.lengths, dtype=torch.long)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return {
            'cells': self.cells[idx],  # (2, 63, 14)
            'composition': self.compositions[idx],
            'length': self.lengths[idx],
        }


class CrafterTestDataset(Dataset):
    """
    Test dataset for Crafter compositional learning with paired observations.

    Each item contains a pair of observations with the same composition.
    This enables transferability evaluation:
    - policy(x1, y1) → action → transition(x2, action) = y2?

    Each item contains:
    - cells: (4, 63, 14) tensor - [x1, y1, x2, y2]
    - composition: tuple of action names
    - length: int (number of actions)
    """

    def __init__(self, data_path: str):
        """
        Args:
            data_path: Path to id_test_paired.pkl or ood_test_paired.pkl
        """
        with open(data_path, 'rb') as f:
            self.data = pickle.load(f)

        # Pre-convert to tensors
        self.cells = []
        self.compositions = []
        self.lengths = []

        for pair in self.data:
            obs1 = pair['obs1']
            obs2 = pair['obs2']

            # Stack: [x1, y1, x2, y2] where x=before, y=after
            x1 = torch.from_numpy(obs1['before']).float()
            y1 = torch.from_numpy(obs1['after']).float()
            x2 = torch.from_numpy(obs2['before']).float()
            y2 = torch.from_numpy(obs2['after']).float()

            cells = torch.stack([x1, y1, x2, y2], dim=0)  # (4, 63, 14)

            self.cells.append(cells)
            self.compositions.append(pair['composition'])
            self.lengths.append(obs1['length'])  # Same length for both

        # Stack all cells
        self.cells = torch.stack(self.cells, dim=0)  # (N, 4, 63, 14)
        self.lengths = torch.tensor(self.lengths, dtype=torch.long)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return {
            'cells': self.cells[idx],  # (4, 63, 14)
            'composition': self.compositions[idx],
            'length': self.lengths[idx],
        }


class CrafterRawTestDataset(Dataset):
    """
    Raw test dataset for self-explainability evaluation (single observations).

    Same structure as CrafterTrainDataset but for test data.
    Use this for self-explainability: policy(x, y) → action → transition(x, action) = y?
    """

    def __init__(self, data_path: str):
        """
        Args:
            data_path: Path to id_test_raw.pkl or ood_test_raw.pkl
        """
        with open(data_path, 'rb') as f:
            self.data = pickle.load(f)

        self.cells = []
        self.compositions = []
        self.lengths = []

        for obs in self.data:
            before = torch.from_numpy(obs['before']).float()
            after = torch.from_numpy(obs['after']).float()
            cells = torch.stack([before, after], dim=0)

            self.cells.append(cells)
            self.compositions.append(obs['composition'])
            self.lengths.append(obs['length'])

        self.cells = torch.stack(self.cells, dim=0)
        self.lengths = torch.tensor(self.lengths, dtype=torch.long)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return {
            'cells': self.cells[idx],  # (2, 63, 14)
            'composition': self.compositions[idx],
            'length': self.lengths[idx],
        }


def crafter_collate_fn(batch):
    """
    Custom collate function that handles variable-length compositions.

    Returns:
        Dict with:
        - cells: Stacked tensor (batch_size, ...)
        - composition: List of tuples (not batched)
        - length: Stacked tensor (batch_size,)
    """
    cells = torch.stack([item['cells'] for item in batch], dim=0)
    compositions = [item['composition'] for item in batch]
    lengths = torch.stack([item['length'] for item in batch], dim=0)

    return {
        'cells': cells,
        'composition': compositions,
        'length': lengths,
    }


def get_dataloaders(data_dir: str, batch_size: int = 32, num_workers: int = 4):
    """
    Convenience function to create all dataloaders.

    Args:
        data_dir: Path to data directory containing pkl files
        batch_size: Batch size for dataloaders
        num_workers: Number of worker processes

    Returns:
        Dict of dataloaders:
        - train: Training dataloader (single observations)
        - id_test_paired: ID test dataloader (paired observations)
        - ood_test_paired: OOD test dataloader (paired observations)
        - id_test_raw: ID test raw dataloader (single observations, for self-explainability)
        - ood_test_raw: OOD test raw dataloader (single observations, for self-explainability)
    """
    from torch.utils.data import DataLoader

    data_dir = Path(data_dir)

    # Create datasets
    train_dataset = CrafterTrainDataset(data_dir / 'train.pkl')
    id_test_paired_dataset = CrafterTestDataset(data_dir / 'id_test_paired.pkl')
    ood_test_paired_dataset = CrafterTestDataset(data_dir / 'ood_test_paired.pkl')
    id_test_raw_dataset = CrafterRawTestDataset(data_dir / 'id_test_raw.pkl')
    ood_test_raw_dataset = CrafterRawTestDataset(data_dir / 'ood_test_raw.pkl')

    # Create dataloaders with custom collate function
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        collate_fn=crafter_collate_fn
    )

    id_test_paired_loader = DataLoader(
        id_test_paired_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        collate_fn=crafter_collate_fn
    )

    ood_test_paired_loader = DataLoader(
        ood_test_paired_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        collate_fn=crafter_collate_fn
    )

    id_test_raw_loader = DataLoader(
        id_test_raw_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        collate_fn=crafter_collate_fn
    )

    ood_test_raw_loader = DataLoader(
        ood_test_raw_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        collate_fn=crafter_collate_fn
    )

    return {
        'train': train_loader,
        'id_test_paired': id_test_paired_loader,
        'ood_test_paired': ood_test_paired_loader,
        'id_test_raw': id_test_raw_loader,
        'ood_test_raw': ood_test_raw_loader,
    }


if __name__ == '__main__':
    # Quick test
    import json

    data_dir = Path('data/crafter_compositional')

    print("Testing CrafterTrainDataset...")
    train_dataset = CrafterTrainDataset(data_dir / 'train.pkl')
    print(f"  Length: {len(train_dataset)}")
    sample = train_dataset[0]
    print(f"  Sample cells shape: {sample['cells'].shape}")
    print(f"  Sample composition: {sample['composition']}")
    print(f"  Sample length: {sample['length']}")

    print("\nTesting CrafterTestDataset (ID paired)...")
    id_test_dataset = CrafterTestDataset(data_dir / 'id_test_paired.pkl')
    print(f"  Length: {len(id_test_dataset)}")
    sample = id_test_dataset[0]
    print(f"  Sample cells shape: {sample['cells'].shape}")
    print(f"  Sample composition: {sample['composition']}")

    print("\nTesting CrafterTestDataset (OOD paired)...")
    ood_test_dataset = CrafterTestDataset(data_dir / 'ood_test_paired.pkl')
    print(f"  Length: {len(ood_test_dataset)}")
    sample = ood_test_dataset[0]
    print(f"  Sample cells shape: {sample['cells'].shape}")
    print(f"  Sample composition: {sample['composition']}")

    print("\nTesting CrafterRawTestDataset...")
    raw_test_dataset = CrafterRawTestDataset(data_dir / 'id_test_raw.pkl')
    print(f"  Length: {len(raw_test_dataset)}")
    sample = raw_test_dataset[0]
    print(f"  Sample cells shape: {sample['cells'].shape}")

    print("\nTesting get_dataloaders...")
    loaders = get_dataloaders(data_dir, batch_size=32)
    for name, loader in loaders.items():
        print(f"  {name}: {len(loader)} batches")

    # Test one batch
    print("\nTesting batch iteration...")
    for batch in loaders['train']:
        print(f"  Train batch cells: {batch['cells'].shape}")
        print(f"  Train batch compositions: {len(batch['composition'])}")
        break

    for batch in loaders['id_test_paired']:
        print(f"  ID test paired batch cells: {batch['cells'].shape}")
        break

    print("\n✓ All tests passed!")
