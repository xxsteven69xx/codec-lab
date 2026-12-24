"""Measure isolated runs, without changing clocks or terminating other clients."""
import ctypes as ct
import fcntl
import os
from pathlib import Path
import threading
import time

import torch
from benchmark import Board


class Memory(ct.Structure):
    _fields_ = [(k, ct.c_ulonglong) for k in ("total", "free", "used")]


class Process(ct.Structure):
    _fields_ = [("pid", ct.c_uint), ("used", ct.c_ulonglong),
                ("instance", ct.c_uint), ("compute", ct.c_uint)]


class Isolated(Board):
    """The only GPU job allowed here is this process. No clock/profile changes."""
    def __init__(self, cap=10240, *, exclusive=True):
        super().__init__()
        if not self.lib:
            raise RuntimeError("Need NVML to establish an isolated run")
        self.cap = cap
        self.exclusive = exclusive
        self.mutex = None
        self.stop = threading.Event()
        self.thread = None
        self.samples = []
        self.problem = None

    def state(self):
        mem = Memory()
        if self.lib.nvmlDeviceGetMemoryInfo(self.handle, ct.byref(mem)) != 0:
            raise RuntimeError("Cannot read physical memory usage")
        count = ct.c_uint(32)
        rows = (Process*32)()
        if self.lib.nvmlDeviceGetComputeRunningProcesses_v3(self.handle, ct.byref(count), rows):
            raise RuntimeError("Cannot count active GPU processes")
        def get(name, *args):
            word = ct.c_uint()
            if getattr(self.lib, "nvmlDeviceGet"+name)(self.handle, *args, ct.byref(word)) == 0:
                return word.value
            return None
        return dict(clients=count.value, used_MiB=round(mem.used/2**20, 1),
                    cap_MiB=self.cap, power_limit_mW=get("PowerManagementLimit"),
                    temperature_C=get("Temperature", 0), gpu_MHz=get("ClockInfo", 0),
                    memory_MHz=get("ClockInfo", 2), video_MHz=get("ClockInfo", 3),
                    power_mW=get("PowerUsage"), **self.utilization())

    def record(self):
        info = self.state()
        self.samples.append(info)
        if self.exclusive and info["clients"] != 1:
            self.problem = f"Expected one GPU client, observed {info['clients']}; invalid timing"
        if info["used_MiB"] > self.cap:
            self.problem = "GPU memory budget exceeded"
        if info["power_limit_mW"] != self.samples[0]["power_limit_mW"]:
            self.problem = "GPU power policy changed; invalid timing"
        return info

    def check(self):
        # Called at drained trial boundaries. Never stop a video job mid-frame.
        info = self.record()
        if self.problem:
            raise RuntimeError(self.problem)
        return info

    def watch(self):
        while not self.stop.wait(.5):
            try:
                self.record()
                if self.problem:
                    return
            except Exception as e:
                self.problem = str(e)
                return

    def __enter__(self):
        self.mutex = Path("work/isolated.lock").open("a+")
        try:
            fcntl.flock(self.mutex, fcntl.LOCK_EX | fcntl.LOCK_NB)
            torch.cuda.init()
            torch.empty(1, device="cuda")
            self.check()
            self.thread = threading.Thread(target=self.watch, daemon=True)
            self.thread.start()
            return self
        except Exception:
            self.close()
            raise

    def summary(self):
        self.check()
        return dict(samples=len(self.samples), start=self.samples[0], end=self.samples[-1],
                    exclusive=self.exclusive,
                    peak_MiB=max(r["used_MiB"] for r in self.samples),
                    max_clients=max(r["clients"] for r in self.samples))

    def close(self):
        self.stop.set()
        if self.thread:
            self.thread.join()
        if self.mutex:
            self.mutex.close()
        super().close()

    def __exit__(self, exc_type, exc, tb):
        try:
            if exc_type is None:
                self.check()
        finally:
            self.close()
