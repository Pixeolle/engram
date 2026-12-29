import math
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class PartitionInfo:
    nb_game: int
    sum_len: int
    partition_size: int


def compute_bucket_seq_lens(seq_lens: np.ndarray, chunk_size: int, max_buckets: int) -> list[int]:
    nb_partition = math.ceil(seq_lens.max() / chunk_size)

    cost_map = np.ones(shape=(nb_partition, max_buckets)) * np.inf
    choice_map = np.zeros_like(cost_map, dtype=np.int16)

    partitions_info = _compute_partition_info(nb_partition, chunk_size, seq_lens)

    for column in range(max_buckets):
        _fill_column(cost_map, choice_map, partitions_info, column)

    return _extract_solution(choice_map, partitions_info)


def _compute_partition_info(nb_partition: int, chunk_size: int, data: np.ndarray) -> list[PartitionInfo]:
    start_value = 0
    partitions_info: list[PartitionInfo] = []

    for _ in range(nb_partition):
        mask = (data >= start_value) & (data < start_value + chunk_size)
        extracted_data = data[mask]
        partitions_info.append(
            PartitionInfo(
                partition_size=start_value + chunk_size, nb_game=len(extracted_data), sum_len=int(extracted_data.sum())
            )
        )
        start_value += chunk_size

    return partitions_info


def _cost_function(count: int, partition_size: int, len_sum: int) -> int:
    return count * partition_size - len_sum


def _fill_column(
    cost_map: np.ndarray, choice_map: np.ndarray, partitions_info: list[PartitionInfo], column: int
) -> None:
    nb_partition, nb_bucket = cost_map.shape

    for partition_idx in range(column, nb_partition - nb_bucket + column + 1):
        choice_map[partition_idx, column], cost_map[partition_idx, column] = _get_best_choice(
            cost_map, partitions_info, partition_idx, column
        )


def _get_best_choice(
    cost_map: np.ndarray, partitions_info: list[PartitionInfo], partition_idx: int, column: int
) -> tuple[int, int]:
    candidates: list[int] = []
    start_idx = column
    end_idx = partition_idx + 1 if column != 0 else start_idx + 1
    for previous_partition_idx in range(start_idx, end_idx):
        previous_partition_cost = 0 if column < 1 else cost_map[previous_partition_idx - 1, column - 1]
        complement_partitions = partitions_info[previous_partition_idx : partition_idx + 1]
        complement_cost = _cost_function(
            count=sum([partition.nb_game for partition in complement_partitions]),
            partition_size=complement_partitions[-1].partition_size,
            len_sum=sum([partition.sum_len for partition in complement_partitions]),
        )
        candidates.append(previous_partition_cost + complement_cost)

    return min(enumerate(candidates, start=column - 1), key=lambda x: x[1])


def _extract_solution(choice_map: np.ndarray, partition_infos: list[PartitionInfo]) -> list[int]:
    last_idx = choice_map.shape[0] - 1
    solution: list[int] = []

    for column in range(choice_map.shape[1] - 1, -1, -1):
        solution.insert(0, partition_infos[last_idx].partition_size)
        last_idx = int(choice_map[last_idx, column])

    return solution
