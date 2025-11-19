import os
import torch
from torch.utils.data import IterableDataset

class ShardedHighDDataset(IterableDataset):
    """
    IterableDataset to load high-dimensional data from shard .pt files.
    Yields dicts with keys: past, future, neighbors, adj.
    Optional scaling applied to coordinates for stability.
    """

    def __init__(self, shards_dir, coord_scale: float = 1.0):
        super().__init__()
        self.shards_dir = shards_dir
        self.coord_scale = coord_scale
        print("Looking for shards in:", shards_dir)
        self.shard_files = sorted([
            os.path.join(shards_dir, f)
            for f in os.listdir(shards_dir)
            if f.endswith(".pt")
        ])
        if not self.shard_files:
            raise ValueError(f"No .pt shards found in {shards_dir}")
        print(f"Found {len(self.shard_files)} shard files.")

    def _scale(self, t: torch.Tensor) -> torch.Tensor:
        # Scale only last dimension if it represents coordinates
        return (t * self.coord_scale).float()

    def __iter__(self):
        for shard_file in self.shard_files:
            shard_data = torch.load(shard_file)

            # Normalize to list of samples
            if isinstance(shard_data, dict):
                if 'data' in shard_data:
                    shard_data = shard_data['data']
                else:
                    shard_data = [shard_data]

            for sample in shard_data:
                if not isinstance(sample, dict):
                    raise TypeError(f"Unexpected sample type: {type(sample)}")

                past = sample.get('past')
                future = sample.get('future')
                neighbors = sample.get('neighbors')
                adj = sample.get('adj')

                # Fallback shapes if missing (adjust to your data spec)
                if past is None:
                    past = torch.zeros(8, 2)
                if future is None:
                    future = torch.zeros(12, 2)
                if neighbors is None:
                    neighbors = torch.zeros(6, 8, 2)
                if adj is None:
                    adj = torch.zeros(7, 7)

                # Apply coordinate scaling for stability
                past = self._scale(past)
                future = self._scale(future)
                neighbors = self._scale(neighbors)
                adj = adj.float()  # adjacency typically not scaled

                yield {
                    'past': past,
                    'future': future,
                    'neighbors': neighbors,
                    'adj': adj,
                }
