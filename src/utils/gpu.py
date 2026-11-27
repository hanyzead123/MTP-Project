
import time

import torch


def synchronize_gpu():

    if torch.cuda.is_available():
        torch.cuda.synchronize()


def reset_gpu_memory():

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()


def get_gpu_memory():

    if not torch.cuda.is_available():
        return {
            "peak_allocated_mib": 0.0,
            "peak_reserved_mib": 0.0,
        }

    return {
        "peak_allocated_mib": (
            torch.cuda.max_memory_allocated()
            / 1024**2
        ),
        "peak_reserved_mib": (
            torch.cuda.max_memory_reserved()
            / 1024**2
        ),
    }


class Timer:

    def start(self):
        synchronize_gpu()
        self.start_time = time.perf_counter()

    def stop(self):
        synchronize_gpu()
        return time.perf_counter() - self.start_time
