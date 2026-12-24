# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Actor ranks as threads."""

import threading
from concurrent.futures import ThreadPoolExecutor


class Ranks:
    def __init__(self, world):
        self.world = world
        self._local = threading.local()
        self._slots = [None] * world
        self._barrier = threading.Barrier(world, timeout=60)

    def all_gather(self, obj):
        self._slots[self._local.rank] = obj
        self._barrier.wait()
        out = list(self._slots)
        self._barrier.wait()
        return out

    def run(self, fn):
        """``fn(rank)`` on every rank; a rank that raised returns its exception."""

        def go(rank):
            self._local.rank = rank
            try:
                return fn(rank)
            except Exception as e:
                return e

        with ThreadPoolExecutor(self.world) as pool:
            return list(pool.map(go, range(self.world)))
