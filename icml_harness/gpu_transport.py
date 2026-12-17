"""Safe multi-GPU tensor routing for gpu-server (no NVLink / P2P link verification).

Checks every inter-GPU CUDA copy pair before model loading and transparently
reroutes any numerically corrupted pair through host memory.
"""
from __future__ import annotations

from collections import Counter
from contextlib import nullcontext


FIXED_MODULES = (
    "model.visual",
    "model.language_model.embed_tokens",
    "model.language_model.norm",
    "model.language_model.rotary_emb",
    "lm_head",
)


def anchored_device_map(empty, sizes: dict[str, int], budgets: dict[int, int]) -> dict[str, int]:
    """Keep vision encoder + embeddings + lm_head on GPU 0 and pack decoder layers in order."""
    n_layers = empty.config.text_config.num_hidden_layers
    layers = [f"model.language_model.layers.{i}" for i in range(n_layers)]
    mapping = dict.fromkeys(FIXED_MODULES, 0)
    remaining = dict(budgets)
    remaining[0] -= sum(sizes.get(name, 0) for name in FIXED_MODULES)
    if remaining[0] < 0:
        raise RuntimeError("Vision + embedding + lm_head modules do not fit in GPU 0 memory budget")
    gpu_idx = 0
    for name in layers:
        layer_bytes = sizes.get(name, 0)
        while gpu_idx in remaining and layer_bytes > remaining[gpu_idx]:
            gpu_idx += 1
        if gpu_idx not in remaining:
            raise RuntimeError("Model weights do not fit within the configured CUDA memory budgets")
        mapping[name] = gpu_idx
        remaining[gpu_idx] -= layer_bytes
    return mapping


class ExplicitGPUTransport:
    """Forward pre-hook that moves tensors through host RAM on broken CUDA P2P pairs."""

    def __init__(self, model, mapping: dict[str, int], torch, broken: set[tuple[int, int]]) -> None:
        self.torch = torch
        self.broken = set(broken)
        self.counts: Counter = Counter()
        for name, idx in mapping.items():
            model.get_submodule(name).register_forward_pre_hook(
                self._hook(torch.device(f"cuda:{idx}")), with_kwargs=True
            )

    def transfer(self, tensor, target):
        src = tensor.device
        if src == target:
            return tensor
        if src.type == target.type == "cuda" and (src.index, target.index) in self.broken:
            self.counts[(src.index, target.index)] += 1
            return tensor.to("cpu", non_blocking=False).to(target, non_blocking=False)
        return tensor.to(target)

    def _hook(self, target):
        def relocate(val):
            if isinstance(val, self.torch.Tensor):
                return self.transfer(val, target)
            if isinstance(val, tuple):
                return tuple(relocate(x) for x in val)
            if isinstance(val, list):
                return [relocate(x) for x in val]
            if isinstance(val, dict):
                return {k: relocate(v) for k, v in val.items()}
            return val

        def pre_hook(_module, args, kwargs):
            return relocate(args), relocate(kwargs)

        return pre_hook


def copy_guard(torch, broken: set[tuple[int, int]], counts: Counter):
    """Context manager intercepting aten copy ops on broken CUDA links during weight load."""
    if not broken:
        return nullcontext()
    from torch.utils._python_dispatch import TorchDispatchMode

    to_copy = torch.ops.aten._to_copy.default
    copy_into = torch.ops.aten.copy_.default

    class _Guard(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            kw = kwargs or {}
            if func is to_copy:
                src = args[0]
                dst_dev = kw.get("device")
            elif func is copy_into:
                dst, src = args[:2]
                dst_dev = dst.device
            else:
                return func(*args, **kw)
            if dst_dev is not None and dst_dev.type == "cuda" and src.device.type == "cuda":
                dst_i = dst_dev.index if dst_dev.index is not None else torch.cuda.current_device()
                pair = (src.device.index, dst_i)
                if pair in broken:
                    counts[pair] += 1
                    host = src.to(device="cpu", non_blocking=False)
                    if func is copy_into:
                        return func(dst, host, False)
                    return func(host, **{**kw, "non_blocking": False})
            return func(*args, **kw)

    return _Guard()


def verify_gpu_routes(torch, devices: set[int]) -> set[tuple[int, int]]:
    """Probe every ordered GPU pair across dtypes, sizes, and copy ops; return broken pairs."""
    devs = sorted(devices)
    if len(devs) <= 1:
        return set()
    broken: set[tuple[int, int]] = set()
    dtypes = (torch.bfloat16, torch.float32, torch.int64)

    def _matches(i: int, j: int, dtype, inplace: bool, salt: int) -> bool:
        expected = ((torch.arange(65537) * 19 + salt * 47) % 251 - 125).to(dtype)
        src = expected.to(f"cuda:{i}")
        if inplace:
            dst = torch.full_like(src, -126, device=f"cuda:{j}")
            dst.copy_(src)
        else:
            dst = src.to(f"cuda:{j}")
        torch.cuda.synchronize(j)
        return bool(torch.equal(dst.cpu(), expected))

    salt = 1
    for a in devs:
        for b in devs:
            if a == b:
                continue
            for dtype in dtypes:
                for inplace in (False, True):
                    salt += 1
                    try:
                        ok = _matches(a, b, dtype, inplace, salt)
                    except RuntimeError:
                        ok = False
                    if not ok:
                        broken.add((a, b))
    # Verify host-staged routing fixes every broken pair
    if broken:
        counts: Counter = Counter()
        with copy_guard(torch, broken, counts):
            for a, b in sorted(broken):
                if not _matches(a, b, torch.bfloat16, False, 999):
                    raise RuntimeError(f"Host-staged CUDA transfer failed for pair {(a, b)}")
    return broken
