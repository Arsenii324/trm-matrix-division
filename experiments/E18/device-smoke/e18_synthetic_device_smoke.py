"""Synthetic hardware smoke only. No weights, labels, downloads, or accuracy claims."""
import json
import statistics
import sys
import time

import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

HORIZONS = (12, 24, 64)
WIDTH, HEADS = 32, 2
RTOL, ATOL = 3e-4, 3e-6
OPS = ("strm_mask", "energy_grad", "energy_grad_hvp")
GPU_MATRIX = ((8, 4), (32, 4), (8, 16))  # (batch, microstep window)
MIB = 1024 ** 2

def make_input(h, batch):
    assert h in HORIZONS and 1 <= batch <= 32
    # h free sites on one path and two supplied anchors; h ternary signed rows.
    ix = torch.tensor([[0, h, h + 1]] +
                      [[i - 1, i, h + 1] for i in range(1, h)])
    factor_to_var = torch.zeros(h, h + 2, dtype=torch.bool)
    factor_to_var.scatter_(1, ix, True)
    gen = torch.Generator(device="cpu").manual_seed(1812 + 19 * h + batch)
    planting = torch.randint(0, 2, (batch, h + 2), generator=gen)
    rhs = planting[:, ix].sum(-1).remainder(2)
    anchors = planting[:, h:].float()  # only these two values are supplied
    def rand(*shape):
        return torch.randn(*shape, generator=gen, dtype=torch.float32)
    x = rand(batch, h + 2, WIDTH) * 0.30
    x[:, :h, :2] = 0.
    x[:, h:, 0] = 1.
    x[:, h:, 1] = 2 * anchors - 1.
    factor = rand(batch, h, WIDTH) * 0.30
    factor[..., 0] = 2 * rhs.float() - 1.
    return (x, factor, factor_to_var, rand(batch, h + 2, WIDTH) * 0.1,
            rand(batch, h + 2, WIDTH))

def rms(x):
    return x * (x.square().mean(dim=-1, keepdim=True) + 1e-4).rsqrt()

def message(q, k, v, allowed):
    def heads(x):
        b, n, d = x.shape
        assert d == WIDTH
        return x.reshape(b, n, HEADS, d // HEADS).transpose(1, 2)
    # Force the math backend so both primal attention and double backward
    # are tested; a fused-kernel or BF16 performance claim would be separate.
    with sdpa_kernel(backends=[SDPBackend.MATH]):
        z = F.scaled_dot_product_attention(heads(q), heads(k), heads(v),
                                           attn_mask=allowed[None, None],
                                           dropout_p=0.)
    return z.transpose(1, 2).reshape(q.shape)

def strm_mask(state, x, f, mask, window):
    a = torch.linspace(1., 1 / 49, WIDTH, device=x.device)
    for _ in range(window):
        q = rms(state) + x
        f1 = message(f, q, q, mask)
        z = message(q, f1 + f, f1, mask.T)
        state = (1 - a) * state + a * z.tanh()
    return (state,)

def energy_loop(state, x, f, mask, probe, window, hessian):
    z = state
    for _ in range(window):
        z = z.detach().requires_grad_(True)
        a = message(f, rms(z) + x, z, mask)
        e = 0.5 * (a + f).square().mean() + 0.1 * z.square().mean()
        (g,) = torch.autograd.grad(e, z, create_graph=hessian)
        if hessian:
            (hv,) = torch.autograd.grad((g * probe).sum(), z)
        z = (z - 0.15 * g).detach()
    return (z, g.detach(), hv.detach()) if hessian else (z, g.detach())

def operation(data, window, name):
    assert name in OPS and 1 <= window <= 16
    x, f, mask, initial, probe = data
    if name == "strm_mask":
        return strm_mask(initial, x, f, mask, window)
    return energy_loop(initial, x, f, mask, probe, window,
                       hessian=name == "energy_grad_hvp")

def check_output(y, expected_device, name, shape):
    assert all(v.shape == shape and v.device == expected_device and
               v.dtype == torch.float32 and bool(torch.isfinite(v).all()) for v in y)
    if name != "strm_mask":
        assert bool(y[1].abs().sum() > 0), "zero gradient"
    if name == "energy_grad_hvp":
        assert bool(y[2].abs().sum() > 0), "zero Hessian-vector product"

def correctness(h, device):
    host = make_input(h, 2)
    device_data = tuple(x.to(device) for x in host)
    x, f, mask, _, _ = host
    assert mask.shape == (h, h + 2) and bool((mask.sum(1) == 3).all())
    assert bool(mask.any(dim=0).all())
    # Last factor is disconnected from free site 0. It must not leak there.
    pert = f.clone()
    pert[:, -1] += 19.
    torch.testing.assert_close(message(x, f, f, mask.T)[:, 0],
                               message(x, pert, pert, mask.T)[:, 0],
                               rtol=0., atol=0.)
    result = {}
    for name in OPS:
        a = operation(host, 2, name)
        b = operation(device_data, 2, name)
        check_output(a, torch.device("cpu"), name, x.shape)
        check_output(b, device, name, x.shape)
        for u, v in zip(a, b):
            torch.testing.assert_close(u, v.cpu(),
                                       rtol=RTOL if device.type == "cuda" else 0.,
                                       atol=ATOL if device.type == "cuda" else 0.)
        result[name] = max((u - v.cpu()).abs().max().item() for u, v in zip(a, b))
    return {"path_H": h, "vars": h + 2, "factors": h,
            "batch": 2, "window": 2, "max_abs_by_workload": result}

def timed_cuda(h, batch, window, device):
    data = tuple(x.to(device) for x in make_input(h, batch))
    assert all(x.device == device for x in data)
    ans = []
    for name in OPS:
        warm = operation(data, window, name)
        check_output(warm, device, name, data[0].shape)
        del warm
        events, wall, peak, extra = [], [], [], []
        for _ in range(2):
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
            baseline = torch.cuda.memory_allocated(device)
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            t0 = time.perf_counter()
            start.record()
            y = operation(data, window, name)
            end.record()
            end.synchronize()
            wall.append(1e3 * (time.perf_counter() - t0))
            events.append(start.elapsed_time(end))
            used = torch.cuda.max_memory_allocated(device)
            peak.append(used / MIB)
            extra.append(max(0, used - baseline) / MIB)
            assert all(x.is_cuda and x.device == device for x in y)
            del y
        ans.append({"path_H": h, "vars": h + 2, "factors": h,
                    "batch": batch, "window": window, "workload": name,
                    "cuda_event_ms_p50": round(statistics.median(events), 4),
                    "wall_ms_p50": round(statistics.median(wall), 4),
                    "peak_allocated_MiB": round(max(peak), 4),
                    "peak_above_resident_inputs_MiB": round(max(extra), 4)})
    return ans

def main(cpu_check=False):
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    out = {"label": "SYNTHETIC HARDWARE SMOKE ONLY; NOT MODEL ACCURACY OR REPRODUCTION",
           "torch": torch.__version__, "torch_cuda_build": torch.version.cuda,
           "width": WIDTH, "heads": HEADS, "dtype": "float32", "sdpa": "math",
           "cuda_exercised": False, "rtol": RTOL, "atol": ATOL}
    if cpu_check:
        device = torch.device("cpu")
        out["checked"] = [correctness(h, device) for h in HORIZONS]
        out["status"] = "CPU_FUNCTIONAL_PASS_ONLY"
    else:
        if not torch.cuda.is_available() or torch.cuda.device_count() == 0:
            raise RuntimeError("No real CUDA device. Enable a GPU runtime; no CPU fallback or timing claim.")
        device = torch.device("cuda:0")
        torch.cuda.set_device(device)
        assert torch.empty(1, device=device).is_cuda
        p = torch.cuda.get_device_properties(0)
        out["gpu"] = {"name": p.name, "capability": [p.major, p.minor],
                      "total_MiB": round(p.total_memory / MIB),
                      "torch_bf16_support": torch.cuda.is_bf16_supported()}
        out["checked"] = [correctness(h, device) for h in HORIZONS]
        out["timings"] = [r for h in HORIZONS for b, w in GPU_MATRIX
                           for r in timed_cuda(h, b, w, device)]
        assert all(r["cuda_event_ms_p50"] > 0 for r in out["timings"])
        out["cuda_exercised"] = True
        out["status"] = "CUDA_HARDWARE_SMOKE_PASS"
    print(json.dumps(out, indent=2))

if __name__ == "__main__":
    main(cpu_check="--cpu-check" in sys.argv)
