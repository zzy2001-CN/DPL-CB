import itertools

import numpy as np
from torch.utils.data import Sampler


class TwoStreamBatchSampler(Sampler):
    def __init__(
        self, total_count, labeled_count, labeled_batch_size, unlabeled_batch_size
    ):
        super().__init__()

        self.indices = list(range(total_count))

        self.labeled_indices = self.indices[:labeled_count]
        self.unlabeled_indices = self.indices[labeled_count:]
        self.labeled_batch_size = labeled_batch_size
        self.unlabeled_batch_size = unlabeled_batch_size

        assert len(self.labeled_indices) >= self.labeled_batch_size > 0
        assert len(self.unlabeled_indices) >= self.unlabeled_batch_size > 0

    def __iter__(self):
        labeled_iter = iterate_once(self.labeled_indices)
        unlabeled_iter = iterate_eternally(self.unlabeled_indices)
        return (
            labeled_batch + unlabeled_batch
            for (labeled_batch, unlabeled_batch) in zip(
                grouper(labeled_iter, self.labeled_batch_size),
                grouper(unlabeled_iter, self.unlabeled_batch_size),
            )
        )

    def __len__(self):
        return len(self.labeled_indices) // self.labeled_batch_size


def iterate_once(iterable):
    return np.random.permutation(iterable)


def iterate_eternally(indices):
    def infinite_shuffles():
        while True:
            yield np.random.permutation(indices)

    return itertools.chain.from_iterable(infinite_shuffles())


def grouper(iterable, n):
    args = [iter(iterable)] * n
    return zip(*args)
