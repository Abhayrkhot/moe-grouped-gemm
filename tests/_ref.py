"""Float64 reference implementations and the error rule shared by the tests."""
import torch


def make_routing(counts, device="cuda"):
    counts = torch.as_tensor(counts, dtype=torch.int64)
    offsets = torch.zeros(len(counts) + 1, dtype=torch.int32)
    offsets[1:] = torch.cumsum(counts, 0).to(torch.int32)
    return offsets.to(device), int(counts.sum())


def ref_grouped(a, w, offsets, w_nk=True, a_rows=None):
    """float64 result in sorted-slot order: [slots, N]."""
    off = offsets.tolist()
    slots = off[-1]
    src = a.double() if a_rows is None else a.double()[a_rows[:slots].long()]
    n = w.shape[1] if w_nk else w.shape[2]
    out = torch.zeros(slots, n, dtype=torch.float64, device=a.device)
    for g in range(w.shape[0]):
        lo, hi = off[g], off[g + 1]
        if hi > lo:
            wg = w[g].double()
            out[lo:hi] = src[lo:hi] @ (wg.T if w_nk else wg)
    return out


def torch_grouped(a, w, offsets, w_nk=True):
    """Per-expert torch.mm in the input dtype: the error PyTorch itself makes."""
    off = offsets.tolist()
    n = w.shape[1] if w_nk else w.shape[2]
    out = torch.zeros(off[-1], n, dtype=a.dtype, device=a.device)
    for g in range(w.shape[0]):
        lo, hi = off[g], off[g + 1]
        if hi > lo:
            out[lo:hi] = a[lo:hi] @ (w[g].T if w_nk else w[g])
    return out


def assert_close(got, ref64, torch_out, what=""):
    """|got - ref| must stay within 2x PyTorch's own max error (plus a rounding floor)."""
    err = (got.double() - ref64).abs().max().item()
    base = (torch_out.double() - ref64).abs().max().item()
    floor = ref64.abs().max().item() * 2.0 ** -9
    assert err <= 2 * base + floor, f"{what}: max err {err:.4g} vs torch {base:.4g} (floor {floor:.4g})"
