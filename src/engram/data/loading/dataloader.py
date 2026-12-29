from bisect import bisect_left
from collections.abc import Iterator
from dataclasses import dataclass
from functools import partial
from pathlib import Path

import einx
import numpy as np
import torch
from jaxtyping import Int, Int64
from torch import Tensor
from torch.utils.data import Sampler
from torchdata.stateful_dataloader import StatefulDataLoader

from engram.data.loading.bucketing import compute_bucket_seq_lens
from engram.data.loading.dataset import ChessDataset, TrainingPhase


@dataclass
class IndicesBucket:
    seq_len: int
    indices: Int64[np.ndarray, " games"]


class ShuffledBatchBucketSampler(Sampler[list[int]]):
    def __init__(self, indices_buckets: list[IndicesBucket], batch_budget: int, seed: int) -> None:
        if any(bucket.seq_len > batch_budget for bucket in indices_buckets):
            raise ValueError(
                "Sequence lengths of all buckets must not exceed the batch budget (batch size cannot be lower than one)"
            )

        self.indices_buckets = indices_buckets
        self.batch_budget = batch_budget
        self.seed = seed
        self.epoch = 0

    def __iter__(self) -> Iterator[list[int]]:
        rng = np.random.default_rng((self.seed, self.epoch))

        batches: list[np.ndarray] = []

        for bucket in self.indices_buckets:
            shuffled_indices = rng.permutation(bucket.indices)
            num_batches, batch_size = self._batch_shape(bucket)
            bucket_batches = einx.id(
                "(num_batches batch_size) -> num_batches batch_size",
                shuffled_indices[: num_batches * batch_size],
                batch_size=batch_size,
            )
            batches.extend(np.unstack(bucket_batches))

        for idx in rng.permutation(len(batches)):
            yield batches[idx].tolist()

    def __len__(self) -> int:
        return sum(self._batch_shape(indices_bucket)[0] for indices_bucket in self.indices_buckets)

    def _batch_shape(self, bucket: IndicesBucket) -> tuple[int, int]:
        batch_size = self.batch_budget // bucket.seq_len
        num_batches = len(bucket.indices) // batch_size
        return num_batches, batch_size

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch


def collate_fn(
    items: list[tuple[Int[Tensor, " seq"], Int[Tensor, " seq"]]],
    bucket_seq_lens: list[int],
    pad_id: int,
    ignore_id: int,
) -> tuple[Int[Tensor, "batch seq"], Int[Tensor, "batch seq"]]:
    seq_len = bucket_seq_lens[bisect_left(bucket_seq_lens, max(item[0].shape[0] for item in items))]

    x, y = tuple(list(col) for col in zip(*items, strict=True))
    x = _pad_batch(x, seq_len, pad_id)
    y = _pad_batch(y, seq_len, ignore_id)

    return x, y


def _pad_batch(items: list[Int[Tensor, " seq"]], seq_len: int, fill_id: int) -> Int[Tensor, "batch seq"]:
    batch = torch.full((len(items), seq_len), fill_id, dtype=items[0].dtype)

    for idx, item in enumerate(items):
        seq = item.shape[0]
        batch[idx, :seq] = item

    return batch


class ChessDataLoader(StatefulDataLoader):
    def __init__(
        self,
        dataset_dir: Path,
        training_phase: TrainingPhase,
        chunk_size: int,
        max_buckets: int,
        batch_budget: int,
        seed: int,
        num_workers: int = 4,
    ) -> None:
        dataset = ChessDataset(dataset_dir, training_phase)
        seq_lens = np.diff(dataset.offsets) + 1

        bucket_seq_lens = compute_bucket_seq_lens(seq_lens, chunk_size, max_buckets)
        buckets = _split_into_buckets(seq_lens, bucket_seq_lens)

        sampler = ShuffledBatchBucketSampler(buckets, batch_budget, seed)
        collate = partial(
            collate_fn,
            bucket_seq_lens=bucket_seq_lens,
            pad_id=int(dataset.end_token[0]),
            ignore_id=dataset.metadata.missing_target_id,
        )

        super().__init__(
            dataset,
            batch_sampler=sampler,
            collate_fn=collate,
            num_workers=num_workers,
            pin_memory=True,
            persistent_workers=num_workers > 0,
        )

    def set_epoch(self, epoch: int) -> None:
        assert isinstance(self.batch_sampler, ShuffledBatchBucketSampler)
        self.batch_sampler.set_epoch(epoch)


def _split_into_buckets(seq_lens: np.ndarray, bucket_seq_lens: list[int]) -> list[IndicesBucket]:
    bucket_indices = np.searchsorted(bucket_seq_lens, seq_lens)
    indices = np.arange(len(bucket_indices))
    values = np.unique_values(bucket_indices)

    return sorted(
        [IndicesBucket(bucket_seq_lens[value], indices[bucket_indices == value]) for value in values],
        key=lambda x: x.seq_len,
    )
