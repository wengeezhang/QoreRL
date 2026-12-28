"""CPU tests cover TE dispatch. CUDA cases exercise real E2M1 operands on SM10.x."""

from contextlib import nullcontext
from importlib.metadata import PackageNotFoundError, version

import pytest
import torch
from torch.nn import functional as F

from qorerl.recipes import te_block_linear as native
from qorerl.recipes import te_nvfp4 as nvfp4


def test_nvfp4_quantizer_roles_layouts_and_rollout_weight_reuse(monkeypatch):
    packs, gemms = [], []

    class IdentityFP4Quantizer:
        def __init__(
            self,
            dtype,
            *,
            rowwise,
            columnwise,
            with_2d_quantization,
            with_random_sign_mask,
            stochastic_rounding=False,
        ):
            assert dtype == "E2M1" and rowwise and not with_random_sign_mask
            assert not (with_2d_quantization and stochastic_rounding)
            self.weight = with_2d_quantization
            self.columnwise = columnwise
            self.stochastic_rounding = stochastic_rounding

        def __call__(self, tensor):
            assert tensor.is_contiguous()
            packs.append((self.weight, self.columnwise, self.stochastic_rounding, tuple(tensor.shape)))
            return tensor.clone()

    def gemm(A, B, out_dtype, *, layout, grad=False, use_split_accumulator=False):
        gemms.append((layout, grad, use_split_accumulator))
        left = B.T if layout[1] == "T" else B
        right = A.T if layout[0] == "T" else A
        return ((left.float() @ right.float()).to(out_dtype),)

    backend = native._Backend("mock", IdentityFP4Quantizer, "E2M1", gemm, None, "nvfp4")

    def load_backend(precision):
        assert precision == "nvfp4"
        return backend

    for module in (native, nvfp4):
        monkeypatch.setattr(module, "_load_backend", load_backend)
        monkeypatch.setattr(module, "_cuda_device", lambda device, precision: torch.device("cpu"))
        monkeypatch.setattr(
            module, "_validate_device", lambda index, precision: ("2.18.0", "Mock B200", (10, 0))
        )
    monkeypatch.setattr(torch.cuda, "device", lambda device: nullcontext())

    generator = torch.Generator().manual_seed(413)
    x = torch.randn(3, 64, generator=generator, dtype=torch.bfloat16, requires_grad=True)
    weight = torch.randn(32, 64, generator=generator, dtype=torch.bfloat16, requires_grad=True)
    expected = F.linear(x, weight)
    actual = nvfp4.native_nvfp4_linear(x, weight)
    upstream = torch.randn(actual.shape, generator=generator, dtype=torch.bfloat16)
    dx, dw = torch.autograd.grad(actual, (x, weight), upstream)
    ref_dx, ref_dw = torch.autograd.grad(expected, (x, weight), upstream)
    for result, reference in ((actual, expected), (dx, ref_dx), (dw, ref_dw)):
        torch.testing.assert_close(result, reference)

    packed_weight = nvfp4.pack_nvfp4_weight(weight)
    for rows in (1, 3):
        result = nvfp4.nvfp4_linear_from_packed(x[:rows], packed_weight)
        torch.testing.assert_close(result, expected[:rows])

    assert packs == [
        (False, True, False, (32, 64)),  # learner activation, deterministic rowwise + columnwise
        (True, True, False, (32, 64)),  # learner weight, deterministic 2D 16x16 scales
        (False, True, True, (32, 32)),  # upstream gradient dY, stochastic rounding for Dgrad + Wgrad
        (True, False, False, (32, 64)),  # cached rollout weight, deterministic rowwise only
        (False, False, False, (32, 64)),  # rollout activation per forward, deterministic
        (False, False, False, (32, 64)),
    ]
    assert gemms == [
        ("TN", False, False),
        ("NN", True, True),
        ("NT", True, True),
        ("TN", False, False),
        ("TN", False, False),
    ]


@pytest.mark.parametrize("rows", [1, 33])
def test_native_cuda_nvfp4_cached_rollout_and_training_gradients(rows):
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 10:
        pytest.skip("Native NVFP4 smoke requires an SM10.x CUDA GPU")
    try:
        te_version = version("transformer-engine")
    except PackageNotFoundError:
        pytest.skip("Native NVFP4 smoke requires Transformer Engine 2.18.x")
    if te_version.split(".")[:2] != ["2", "18"]:
        pytest.skip(f"Native NVFP4 smoke requires Transformer Engine 2.18.x, found {te_version}")
    assert nvfp4.validate_native_nvfp4()["operand_format"] == "e2m1"

    generator = torch.Generator(device="cuda").manual_seed(721 + rows)
    x = torch.randn(rows, 64, generator=generator, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    weight = torch.randn(96, 64, generator=generator, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    reference = F.linear(x, weight)
    training = nvfp4.native_nvfp4_linear(x, weight)
    for saved in training.grad_fn.saved_tensors:
        metadata = saved.get_metadata()
        assert metadata["rowwise_data"] is not None and metadata["columnwise_data"] is not None

    packed = nvfp4.pack_nvfp4_weight(weight)
    packed_metadata = packed.get_metadata()
    assert packed_metadata["rowwise_data"].nbytes == weight.numel() // 2
    assert packed_metadata["rowwise_scale_inv"] is not None and packed_metadata["columnwise_data"] is None
    assert nvfp4.nvfp4_packed_nbytes(packed) > packed_metadata["rowwise_data"].nbytes
    inference = nvfp4.nvfp4_linear_from_packed(x, packed)
    upstream = torch.randn(training.shape, generator=generator, device="cuda", dtype=torch.bfloat16)
    dx, dw = torch.autograd.grad(training, (x, weight), upstream)
    ref_dx, ref_dw = torch.autograd.grad(reference, (x, weight), upstream)

    for actual, expected in ((training, reference), (inference, reference), (dx, ref_dx), (dw, ref_dw)):
        assert actual.shape == expected.shape and actual.dtype == torch.bfloat16
        assert torch.isfinite(actual).all()
        # A relative norm check tolerates FP4 rounding near zero while catching
        # missing or transposed contributions in each GEMM independently.
        assert (actual.float() - expected.float()).norm() / expected.float().norm() < 0.45
    # Both engines use deterministic rowwise activation and 2D weight casts for FPROP.
    assert (inference.float() - training.float()).norm() / training.float().norm() < 0.02


def test_nvfp4_backward_stochastic_rounding_eliminates_small_gradient_zero_bias(monkeypatch):
    """Backward SR recovers sub-grid small gradients without perturbing forward determinism."""
    e2m1_levels = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=torch.float32)
    rng = torch.Generator().manual_seed(2026)

    class SimulatedE2M1Quantizer:
        def __init__(
            self,
            dtype,
            *,
            rowwise,
            columnwise,
            with_2d_quantization,
            with_random_sign_mask,
            stochastic_rounding=False,
        ):
            assert dtype == "E2M1" and rowwise and not with_random_sign_mask
            self.weight = with_2d_quantization
            self.sr = stochastic_rounding

        def __call__(self, tensor):
            x = tensor.float()
            orig_shape = x.shape
            blocks = (
                x.reshape(orig_shape[0] // 16, 16, orig_shape[1] // 16, 16)
                if self.weight
                else x.reshape(-1, 16)
            )
            dims = (1, 3) if self.weight else (-1,)
            scale = (blocks.abs().amax(dim=dims, keepdim=True) / 6.0).clamp_min(1e-12)
            scaled = (blocks.abs() / scale).clamp(0.0, 6.0)
            idx_hi = torch.searchsorted(e2m1_levels, scaled).clamp(1, len(e2m1_levels) - 1)
            lo = e2m1_levels[idx_hi - 1]
            hi = e2m1_levels[idx_hi]
            if self.sr:
                prob_hi = ((scaled - lo) / (hi - lo).clamp_min(1e-12)).clamp(0.0, 1.0)
                u = torch.rand(scaled.shape, generator=rng, dtype=torch.float32)
                q_mag = torch.where(u < prob_hi, hi, lo)
            else:
                q_mag = torch.where((scaled - lo) <= (hi - scaled), lo, hi)
            dequant = torch.copysign(q_mag * scale, blocks).reshape(orig_shape)
            return dequant.to(tensor.dtype)

    def gemm(A, B, out_dtype, *, layout, grad=False, use_split_accumulator=False):
        left = B.T if layout[1] == "T" else B
        right = A.T if layout[0] == "T" else A
        return ((left.float() @ right.float()).to(out_dtype),)

    backend = native._Backend("mock", SimulatedE2M1Quantizer, "E2M1", gemm, None, "nvfp4")
    for module in (native, nvfp4):
        monkeypatch.setattr(module, "_load_backend", lambda p: backend)
        monkeypatch.setattr(module, "_cuda_device", lambda device, precision: torch.device("cpu"))
        monkeypatch.setattr(
            module, "_validate_device", lambda index, precision: ("2.18.0", "Mock B200", (10, 0))
        )
    monkeypatch.setattr(torch.cuda, "device", lambda device: nullcontext())

    with pytest.raises(ValueError, match="Stochastic rounding"):
        backend.pack(torch.ones(32, 32, dtype=torch.bfloat16), weight=True, stochastic_rounding=True)
    mxfp8_backend = native._Backend("mock", SimulatedE2M1Quantizer, "E4M3", gemm, None, "mxfp8")
    with pytest.raises(ValueError, match="Stochastic rounding"):
        mxfp8_backend.pack(torch.ones(32, 32, dtype=torch.bfloat16), stochastic_rounding=True)

    meta_on = nvfp4.validate_native_nvfp4()
    meta_off = nvfp4.validate_native_nvfp4(stochastic_rounding=False)
    assert meta_on["stochastic_rounding"] is True
    assert meta_on["stochastic_rounding_scope"] == "backward_gradients"
    assert meta_off["stochastic_rounding"] is False
    assert meta_off["stochastic_rounding_scope"] == "none"

    x = torch.ones(256, 32, dtype=torch.bfloat16)
    weight = torch.ones(32, 32, dtype=torch.bfloat16)
    # Block 0 of dY has col 0 = 6.0 (fixing block scale = 1.0, smallest nonzero level = 0.5, midpoint = 0.25)
    # and cols 1..15 = 0.20 (< 0.25). RTN crushes cols 1..15 to 0; SR rounds to 0.5 with p=0.4 (E=0.20)!
    dy = torch.zeros(256, 32, dtype=torch.bfloat16)
    dy[:, 0] = 6.0
    dy[:, 1:16] = 0.20

    x_rtn = x.clone().requires_grad_(True)
    w_rtn = weight.clone().requires_grad_(True)
    y_rtn = nvfp4.native_nvfp4_linear(x_rtn, w_rtn, backward_stochastic_rounding=False)
    _, dw_rtn = torch.autograd.grad(y_rtn, (x_rtn, w_rtn), dy)

    x_sr = x.clone().requires_grad_(True)
    w_sr = weight.clone().requires_grad_(True)
    y_sr1 = nvfp4.native_nvfp4_linear(x_sr, w_sr, backward_stochastic_rounding=True)
    y_sr2 = nvfp4.native_nvfp4_linear(x_sr, w_sr, backward_stochastic_rounding=True)
    # Forward Fprop must remain 100% deterministic even with backward SR enabled!
    torch.testing.assert_close(y_sr1, y_sr2, rtol=0, atol=0)
    torch.testing.assert_close(y_sr1, y_rtn, rtol=0, atol=0)

    _, dw_sr = torch.autograd.grad(y_sr1, (x_sr, w_sr), dy)
    ref_dw = dy.float().T @ x.float()

    # Deterministic RTN completely wipes out all small gradient rows on outputs 1..15!
    assert (dw_rtn[1:16] == 0).all().item()
    # Stochastic rounding preserves the unbiased gradient signal (~256 * 0.20 = 51.2)!
    torch.testing.assert_close(dw_sr[1:16].float(), ref_dw[1:16], rtol=0.15, atol=6.0)
