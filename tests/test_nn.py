import pytest
import torch

from mgg import moe
from mgg.nn import MoEBlock


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_block_matches_float64_reference_including_router_gradient(dtype):
    torch.manual_seed(0)
    T, H, I, E, k = 96, 128, 160, 16, 4
    blk = MoEBlock(H, I, E, k, dtype=dtype, device="cuda")
    x = (torch.randn(2, T // 2, H, device="cuda") * 0.5).to(dtype).requires_grad_()
    dy = (torch.randn(2, T // 2, H, device="cuda") * 0.5).to(dtype)
    y = blk(x)
    y.backward(dy)
    assert y.shape == x.shape

    def ref(dt):
        r = blk.router.weight.detach().to(dt).clone().requires_grad_()
        xx = x.detach().reshape(-1, H).to(dt).clone().requires_grad_()
        probs = torch.softmax((xx @ r.T).float() if dt != torch.float64 else xx @ r.T, dim=-1)
        w, ids = probs.topk(k, dim=-1)
        w = w / w.sum(-1, keepdim=True)
        out = moe.moe_reference(xx, ids, w, blk.w_up.detach().to(dt), blk.w_down.detach().to(dt), dtype=dt)
        out.backward(dy.reshape(-1, H).to(dt))
        return out.detach().double(), xx.grad.double(), r.grad.double()

    y64, dx64, dr64 = ref(torch.float64)
    ye, dxe, dre = ref(dtype)
    got = [y.detach().reshape(-1, H).double(), x.grad.reshape(-1, H).double(), blk.router.weight.grad.double()]
    for name, g, r64, e in zip(("y", "dx", "d_router"), got, (y64, dx64, dr64), (ye, dxe, dre)):
        err, base = (g - r64).abs().max().item(), (e - r64).abs().max().item()
        assert err <= 2 * base + r64.abs().max().item() * 2.0**-6, f"{name}: err {err:.4g} vs eager {base:.4g}"
    assert blk.w_up.grad is not None and blk.w_down.grad is not None


def test_aux_loss_and_validation():
    blk = MoEBlock(64, 64, 8, 2, dtype=torch.float16, device="cuda")
    y, aux = blk(torch.randn(10, 64, device="cuda").half(), return_aux_loss=True)
    assert aux.ndim == 0 and aux.item() > 0
    with pytest.raises(ValueError):
        MoEBlock(60, 64, 8, 2)
    with pytest.raises(ValueError):
        MoEBlock(64, 64, 8, 9)
