"""Provisional CPU smoke-test guard. Limits are independent of model history."""

import os
import sys
from threading import Event, Lock, Thread

import psutil

MIB = 2**20
GIB = 2**30
START_AVAILABLE = 3 * GIB
MIN_AVAILABLE = 2 * GIB
MAX_RSS = 3 * GIB
MAX_SWAP_STEP = 32 * MIB
INTERVAL = 0.25


class ResourceWatch:
    def __init__(self):
        self.process = psutil.Process()
        self.stop = Event()
        self.lock = Lock()
        self.thread = Thread(target=self.poll, daemon=True)
        self.minimum_available = None
        self.peak_rss = 0
        self.max_swap_step = 0
        self.samples = 0

    def sample(self):
        with self.lock:
            available = psutil.virtual_memory().available
            rss = self.process.memory_info().rss
            self.minimum_available = (available if self.minimum_available is None
                                      else min(self.minimum_available, available))
            self.peak_rss = max(self.peak_rss, rss)
            self.samples += 1
            return available, rss

    def poll(self):
        try:
            previous = psutil.swap_memory().sout
            swapping = 0
            while not self.stop.is_set():
                available, rss = self.sample()
                current = psutil.swap_memory().sout
                increase = max(0, current - previous)
                self.max_swap_step = max(self.max_swap_step, increase)
                previous = current
                swapping = swapping + 1 if increase >= MAX_SWAP_STEP else 0
                if available < MIN_AVAILABLE or rss > MAX_RSS or swapping >= 2:
                    raise RuntimeError(f"available={available}, RSS={rss}, swap increment={increase}")
                self.stop.wait(INTERVAL)
        except Exception as error:
            print(f"Stopped for smoke-test resource safety: {error}", file=sys.stderr, flush=True)
            os._exit(86)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *exc):
        self.stop.set()
        self.thread.join()
