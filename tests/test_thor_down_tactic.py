"""Contract test: Thor encoder down-projection uses CUTLASS routes only.

FLASHRT_THOR_BATCH_ENCODER_DOWN_TACTIC=cublaslt was measured to produce
non-bitwise-identical gripper actions on Thor1 (max_abs_diff=1.946); that
branch is removed. auto/plain/wide/t1/t2/sq CUTLASS routes remain valid.
"""
import inspect

from flash_rt.hardware.thor import shared_primitives_batched as spb
from flash_rt.hardware.thor.shared_primitives_batched import (
    _select_encoder_down_gemm,
)


class _FakeFvk:
    def __getattr__(self, name):
        if name.startswith("cutlass_fp8_"):
            return lambda *a, **k: name
        raise AttributeError(name)


def test_selector_resolves_all_cutlass_tactics(monkeypatch):
    fvk = _FakeFvk()
    for tactic in ("auto", "", "plain", "wide", "sq", "t1", "t2"):
        monkeypatch.setenv("FLASHRT_THOR_BATCH_ENCODER_DOWN_TACTIC", tactic)
        chosen = _select_encoder_down_gemm(fvk, B=8)
        assert callable(chosen), f"tactic {tactic!r} did not resolve to a callable"


def test_removed_cublaslt_value_falls_back_to_cutlass(monkeypatch):
    fvk = _FakeFvk()
    monkeypatch.setenv("FLASHRT_THOR_BATCH_ENCODER_DOWN_TACTIC", "cublaslt")
    chosen = _select_encoder_down_gemm(fvk, B=8)
    assert callable(chosen), "cublaslt value must fall back to a CUTLASS route"


def test_no_cublaslt_branch_in_encoder_source():
    src = inspect.getsource(spb)
    assert "use_lt_down" not in src
    assert "fp8_gemm_descale_fp16" not in src
