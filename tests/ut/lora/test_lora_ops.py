# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# This file is a part of the vllm-ascend project.

from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, patch

import pytest
import torch

from vllm_ascend.lora import lora_ops


def _patch_c_ascend(**ops):
    fake = SimpleNamespace(**ops)
    return patch.object(torch.ops, "_C_ascend", fake, create=True)


def test_bgmv_shrink_forwards_scale_in_kernel_order() -> None:
    shrink = Mock(return_value="shrink")
    inputs = torch.ones(2, 4)
    weights = torch.ones(3, 8, 4)
    output = torch.zeros(2, 8)
    indices = torch.tensor([0, -1])
    with _patch_c_ascend(bgmv_shrink=shrink):
        assert lora_ops.bgmv_shrink(inputs, weights, output, indices, scaling=0.5) == "shrink"
    shrink.assert_called_once_with(inputs, weights, indices, output, 0.5)


def test_bgmv_expand_uses_full_output_width_and_drops_add_inputs() -> None:
    expand = Mock(return_value=None)
    inputs = torch.ones(2, 8)
    weights = torch.ones(3, 16, 8)
    output = torch.zeros(2, 16)
    indices = torch.tensor([1, 0])
    with _patch_c_ascend(bgmv_expand=expand):
        assert lora_ops.bgmv_expand(inputs, weights, output, indices, add_inputs=False) is output
    expand.assert_called_once_with(inputs, weights, indices, output, 0, 16)


def test_bgmv_expand_slice_forwards_offset_and_size() -> None:
    expand = Mock(return_value=None)
    inputs = torch.ones(2, 8)
    weights = torch.ones(3, 4, 8)
    output = torch.zeros(2, 12)
    indices = torch.tensor([0, 1])
    with _patch_c_ascend(bgmv_expand=expand):
        assert (
            lora_ops.bgmv_expand_slice(inputs, weights, output, indices, slice_offset=4, slice_size=4, add_inputs=False)
            is output
        )
    expand.assert_called_once_with(inputs, weights, indices, output, 4, 4)


def test_sgmv_wrappers_drop_unused_batch_metadata() -> None:
    shrink = Mock(return_value="sgmv_shrink")
    expand = Mock(return_value=None)
    inputs = torch.ones(4, 8)
    a_weights = torch.ones(2, 16, 8)
    b_weights = torch.ones(2, 32, 16)
    output = torch.zeros(4, 16)
    expand_out = torch.zeros(4, 32)
    seq_len = torch.tensor([2, 2])
    indices = torch.tensor([0, 1])
    unused = torch.tensor([0, 2])
    with _patch_c_ascend(sgmv_shrink=shrink, sgmv_expand=expand):
        assert lora_ops.sgmv_shrink(inputs, a_weights, output, unused, seq_len, indices, 2, 2, 4, 0.25) == "sgmv_shrink"
        assert (
            lora_ops.sgmv_expand(
                inputs,
                b_weights,
                expand_out,
                unused,
                seq_len,
                indices,
                2,
                2,
                4,
                add_inputs=True,
            )
            is expand_out
        )
        assert (
            lora_ops.sgmv_expand_slice(
                inputs,
                b_weights,
                expand_out,
                unused,
                seq_len,
                indices,
                2,
                2,
                4,
                slice_offset=8,
                slice_size=16,
                add_inputs=True,
            )
            is expand_out
        )
    shrink.assert_called_once_with(inputs, a_weights, indices, seq_len, output, 0.25)
    assert expand.call_args_list[0].args == (inputs, b_weights, indices, seq_len, expand_out, 0, 32)
    assert expand.call_args_list[1].args == (inputs, b_weights, indices, seq_len, expand_out, 8, 16)


def test_lora_is_capturing_v1_forward_context() -> None:
    fake_npu = SimpleNamespace(is_current_stream_capturing=lambda: False)
    with (
        patch.object(lora_ops, "is_forward_context_available", return_value=True),
        patch.object(lora_ops, "get_forward_context", return_value=SimpleNamespace(capturing=True)),
        patch.object(lora_ops, "_EXTRA_CTX", SimpleNamespace(capturing=None)),
        patch.object(torch, "npu", fake_npu, create=True),
    ):
        assert lora_ops._lora_is_capturing() is True

    with (
        patch.object(lora_ops, "is_forward_context_available", return_value=True),
        patch.object(lora_ops, "get_forward_context", return_value=SimpleNamespace(capturing=False)),
        patch.object(lora_ops, "_EXTRA_CTX", SimpleNamespace(capturing=False)),
        patch.object(torch, "npu", fake_npu, create=True),
    ):
        assert lora_ops._lora_is_capturing() is False


def test_lora_is_capturing_v2_forward_context_without_capturing_attr() -> None:
    # V2 ForwardContext does not define a `.capturing` attribute; `_lora_is_capturing()`
    # must not short-circuit on AttributeError before checking `_EXTRA_CTX` or stream capture.
    v2_fc = SimpleNamespace(additional_kwargs={})
    fake_npu_idle = SimpleNamespace(is_current_stream_capturing=lambda: False)
    fake_npu_capturing = SimpleNamespace(is_current_stream_capturing=lambda: True)

    with (
        patch.object(lora_ops, "is_forward_context_available", return_value=True),
        patch.object(lora_ops, "get_forward_context", return_value=v2_fc),
        patch.object(lora_ops, "_EXTRA_CTX", SimpleNamespace(capturing=True)),
        patch.object(torch, "npu", fake_npu_idle, create=True),
    ):
        assert lora_ops._lora_is_capturing() is True

    with (
        patch.object(lora_ops, "is_forward_context_available", return_value=True),
        patch.object(lora_ops, "get_forward_context", return_value=v2_fc),
        patch.object(lora_ops, "_EXTRA_CTX", SimpleNamespace(capturing=False)),
        patch.object(torch, "npu", fake_npu_capturing, create=True),
    ):
        assert lora_ops._lora_is_capturing() is True

    with (
        patch.object(lora_ops, "is_forward_context_available", return_value=True),
        patch.object(lora_ops, "get_forward_context", return_value=v2_fc),
        patch.object(lora_ops, "_EXTRA_CTX", SimpleNamespace(capturing=None)),
        patch.object(torch, "npu", fake_npu_idle, create=True),
    ):
        assert lora_ops._lora_is_capturing() is False


@pytest.mark.parametrize("single_lora_slot", [True, False])
def test_lora_linear_skips_when_wrapper_no_lora(single_lora_slot: bool) -> None:
    class _DummyWrapper:
        def __init__(self) -> None:
            self.no_lora = True
            self._single_lora_slot = single_lora_slot
            self._lora_linear_kernel = Mock()
            self._lora_linear_matmul = Mock()

    wrapper = _DummyWrapper()
    wrapper_id = next(lora_ops._LORA_WRAPPER_IDS)
    lora_ops._LORA_WRAPPERS[wrapper_id] = wrapper
    y = torch.full((4, 8), 3.0, dtype=torch.bfloat16)
    expected = y.clone()
    x = torch.ones((4, 8), dtype=torch.bfloat16)
    a = [torch.ones((1, 1, 2, 8), dtype=torch.bfloat16)]
    b = [torch.ones((1, 1, 8, 2), dtype=torch.bfloat16)]

    try:
        with patch.object(lora_ops, "_try_lora_linear_triton", return_value=True) as mock_triton:
            lora_ops.lora_linear(wrapper_id, y, x, a, b, 1.0, [8], None, None, True)
        mock_triton.assert_not_called()
        wrapper._lora_linear_matmul.assert_not_called()
        wrapper._lora_linear_kernel.assert_not_called()
        torch.testing.assert_close(y, expected, rtol=0, atol=0)
    finally:
        lora_ops._LORA_WRAPPERS.pop(wrapper_id, None)


@pytest.mark.parametrize(
    ("x_dtype", "w_dtype", "y_dtype", "x_val", "rank", "output_slices", "packed", "add_inputs"),
    [
        # 1 + 2^-10 is exact in FP32/FP16 but rounds to 1.0 in BF16, catching premature downcasting.
        (torch.float32, torch.bfloat16, torch.float32, 1.0009765625, 4, [8], False, True),
        (torch.bfloat16, torch.bfloat16, torch.bfloat16, 1.0, 16, [8], False, True),
        (torch.float16, torch.bfloat16, torch.bfloat16, 1.0, 4, [4, 4], True, False),
        (torch.float32, torch.bfloat16, torch.float32, 1.0009765625, 16, [4, 4], False, True),
    ],
)
def test_single_slot_linear_matmul_handles_padding_mixed_dtype_and_large_rank(
    x_dtype: torch.dtype,
    w_dtype: torch.dtype,
    y_dtype: torch.dtype,
    x_val: float,
    rank: int,
    output_slices: list[int],
    packed: bool,
    add_inputs: bool,
) -> None:
    from vllm_ascend.lora.punica_npu import PunicaWrapperNPU

    wrapper = object.__new__(PunicaWrapperNPU)
    wrapper.no_lora = False
    wrapper._single_lora_slot = True
    wrapper._use_triton_lora = False
    wrapper._single_lora_mask = torch.tensor([[1.0], [0.0]], dtype=w_dtype)
    wrapper._lora_linear_kernel = Mock()
    wrapper_id = next(lora_ops._LORA_WRAPPER_IDS)
    lora_ops._LORA_WRAPPERS[wrapper_id] = wrapper

    total_out = sum(output_slices)
    y = torch.full((2, total_out + 3), 2.0, dtype=y_dtype)
    x = torch.full((2, 4), x_val, dtype=x_dtype)
    a = [torch.full((1, 1, rank, 4), 0.5, dtype=w_dtype) for _ in output_slices]
    b = [torch.full((1, 1, s, rank), 0.25, dtype=w_dtype) for s in output_slices]
    packed_a = torch.full((1, 1, len(output_slices) * rank, 4), 0.5, dtype=w_dtype) if packed else None
    packed_b = torch.zeros((1, 1, len(output_slices) * rank, total_out), dtype=w_dtype) if packed else None
    if packed_b is not None:
        offset = 0
        for idx, s in enumerate(output_slices):
            packed_b[0, 0, idx * rank : (idx + 1) * rank, offset : offset + s] = 0.25
            offset += s

    expected_delta = 4 * x_val * 0.5 * rank * 0.25 * 0.5
    expected = y.clone()
    if add_inputs:
        expected[0, :total_out] += expected_delta
    else:
        expected[0, :total_out] = expected_delta
        expected[1, :total_out] = 0.0

    try:
        with patch.object(lora_ops, "_try_lora_linear_triton", return_value=False):
            lora_ops.lora_linear(wrapper_id, y, x, a, b, 0.5, output_slices, packed_a, packed_b, add_inputs)
        wrapper._lora_linear_kernel.assert_not_called()
        torch.testing.assert_close(y, expected, rtol=0, atol=0)
    finally:
        lora_ops._LORA_WRAPPERS.pop(wrapper_id, None)


@pytest.mark.parametrize(("output_width", "expected"), [(8, True), (11, False)])
def test_try_lora_linear_triton_checks_single_slice_output_width(output_width: int, expected: bool) -> None:
    wrapper = SimpleNamespace(
        _single_lora_mask=torch.ones(2, 1, dtype=torch.bfloat16),
        _lora_triton_workspaces={},
    )
    x = torch.ones(2, 8, dtype=torch.bfloat16)
    y = torch.zeros(2, output_width, dtype=torch.bfloat16)
    a = [torch.ones(1, 1, 8, 8, dtype=torch.bfloat16)]
    b = [torch.ones(1, 1, 8, 8, dtype=torch.bfloat16)]
    fake_triton = SimpleNamespace(cdiv=lambda n, d: (n + d - 1) // d)
    shrink_kernel = MagicMock()
    expand_kernel = MagicMock()

    with (
        patch.object(lora_ops, "_HAS_TRITON", True),
        patch.object(lora_ops, "_lora_is_capturing", return_value=True),
        patch.object(lora_ops, "triton", fake_triton, create=True),
        patch.object(lora_ops, "_lora_shrink_splitk_kernel", shrink_kernel, create=True),
        patch.object(lora_ops, "_lora_expand_kernel", expand_kernel, create=True),
    ):
        assert lora_ops._try_lora_linear_triton(wrapper, y, x, a, b, 1.0, [8], None, None) is expected
    assert shrink_kernel.__getitem__.call_count == int(expected)
    assert expand_kernel.__getitem__.call_count == int(expected)
