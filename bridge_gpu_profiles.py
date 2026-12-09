"""GPU allocation policy shared by the local bridge and cloud image.

Counts reserve devices for multi-GPU-aware nodes; they do not shard ComfyUI.
Memory estimates always use the capacity of ONE device.
"""
import re

GPU_VRAM_GB = {
    "T4": 16, "L4": 24, "A10": 24, "L40S": 48,
    "A100-40GB": 40, "A100-80GB": 80, "RTX-PRO-6000": 96,
    "H100": 80, "H200": 141, "B200": 180, "B300": 288,
}
GPU_MAX_COUNT = {name: (4 if name == "A10" else 1 if name == "RTX-PRO-6000" else 8)
                 for name in GPU_VRAM_GB}


def parse_gpu_spec(spec):
    if not isinstance(spec, str):
        raise ValueError("GPU allocation must be a string")
    match = re.fullmatch(r"([A-Za-z0-9-]+)(?::([1-8]))?", spec.strip())
    if not match or match[1] not in GPU_VRAM_GB:
        raise ValueError(f"Unsupported GPU allocation: {spec!r}")
    name, count = match[1], int(match[2] or 1)
    if count > GPU_MAX_COUNT[name]:
        raise ValueError(f"{name} supports at most {GPU_MAX_COUNT[name]} GPU(s) in this bridge")
    return name, count


def normalize_gpu_spec(spec):
    name, count = parse_gpu_spec(spec)
    return name if count == 1 else f"{name}:{count}"


def per_device_vram_gb(spec):
    name, _ = parse_gpu_spec(spec)
    return GPU_VRAM_GB[name]


def allocation_candidates(spec, chain):
    name, count = parse_gpu_spec(spec)
    suffix = f":{count}" if count > 1 else ""
    return [candidate + suffix for candidate in chain.get(name, [name])]


def uses_b300(cfg):
    defaults = {"default_gpu": "H100", "cheap_gpu": "L40S", "top_gpu": "B200"}
    return any(parse_gpu_spec(cfg.get(key) or default)[0] == "B300"
               for key, default in defaults.items())
