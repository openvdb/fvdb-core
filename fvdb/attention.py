# Copyright Contributors to the OpenVDB Project
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import functools
import inspect
from typing import cast

import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend

from .jagged_tensor import JaggedTensor

_SDP_FLASH = SDPBackend.FLASH_ATTENTION.value
_SDP_MATH = SDPBackend.MATH.value


def _make_nested_view(jt: JaggedTensor) -> torch.Tensor:
    """Create a zero-copy nested tensor view from a JaggedTensor.

    Constructs a PyTorch nested tensor that shares storage with the JaggedTensor's
    underlying ``jdata`` buffer. This avoids any data copy and is intended for
    use with attention backends that support nested tensors (for example,
    the memory-efficient and cuDNN scaled dot product attention backends).

    Args:
        jt: A JaggedTensor with ``ldim == 1`` and ``jdata`` of shape ``(Total, H, D)``.

    Returns:
        A nested tensor whose *i*-th component has shape ``(L_i, H, D)``.
    """
    # The view reads the flat buffer, so the data must be contiguous.
    data = jt.jdata.contiguous()  # (Total, H, D)
    H = data.size(1)
    D = data.size(2)
    stride_L = H * D
    num_tensors = jt.num_tensors
    lsizes = cast(list[int], jt.lshape)

    lengths = torch.tensor(lsizes, dtype=torch.long)

    # nested_size: (N, 3) -> [L_i, H, D]
    nested_size = torch.empty(num_tensors, 3, dtype=torch.long)
    nested_size[:, 0] = lengths
    nested_size[:, 1] = H
    nested_size[:, 2] = D

    # nested_strides: (N, 3) -> [H*D, D, 1]
    nested_strides = torch.empty(num_tensors, 3, dtype=torch.long)
    nested_strides[:, 0] = stride_L
    nested_strides[:, 1] = D
    nested_strides[:, 2] = 1

    # storage_offsets from cumulative sum of lengths * stride
    offsets = torch.zeros(num_tensors, dtype=torch.long)
    if num_tensors > 1:
        offsets[1:] = torch.cumsum(lengths[:-1], dim=0) * stride_L

    return torch._nested_view_from_buffer(data.view(-1), nested_size, nested_strides, offsets)


def _make_nested_tensor(jt: JaggedTensor) -> torch.Tensor:
    """Create a nested tensor by copying slices from a JaggedTensor.

    Each sub-tensor is sliced from ``jdata`` and made contiguous, then packed
    into a PyTorch nested tensor.  This is required by the flash-attention and
    math backends, which cannot operate on the zero-copy buffer view.

    Args:
        jt: A JaggedTensor with ``ldim == 1`` and ``jdata`` of shape ``(Total, H, D)``.

    Returns:
        A nested tensor whose *i*-th component has shape ``(L_i, H, D)``.
    """
    data = jt.jdata
    lsizes = cast(list[int], jt.lshape)

    tensor_list = []
    start = 0
    for length in lsizes:
        tensor_list.append(data[start : start + length])
        start += length

    return torch._nested_tensor_from_tensor_list(tensor_list)


_HALF_DTYPES = (torch.float16, torch.bfloat16)
_INT32_MAX = 2**31 - 1
# Head dimensions the flash kernel behind varlen_attn accepts. It does not pad, unlike SDPA.
_FLASH_MAX_HEAD_DIM = 256
_FLASH_HEAD_DIM_MULTIPLE = 8


@functools.cache
def _varlen_attn_has_scale() -> bool:
    """True when torch provides ``varlen_attn`` with a ``scale`` argument (PyTorch 2.11+).

    PyTorch 2.10 already has ``varlen_attn``, but without ``scale``. Checked on first use,
    because importing ``torch.nn.attention.varlen`` loads ``torch._dynamo`` (about a second).
    """
    try:
        from torch.nn.attention.varlen import varlen_attn
    except ImportError:
        return False
    return "scale" in inspect.signature(varlen_attn).parameters


def _same_offsets(a: JaggedTensor, b: JaggedTensor) -> bool:
    """True when two jagged tensors have the same sequence lengths.

    Tensors made with :meth:`JaggedTensor.jagged_like` share one offsets buffer, which this
    recognizes without reading the offsets. Only other pairs pay a device sync.
    """
    return _shares_offsets(a, b) or torch.equal(a.joffsets, b.joffsets)


def _shares_offsets(a: JaggedTensor, b: JaggedTensor) -> bool:
    """True when two jagged tensors use the same offsets buffer."""
    oa, ob = a.joffsets, b.joffsets
    return oa.data_ptr() == ob.data_ptr() and oa.shape == ob.shape


def _global_varlen_available(query: JaggedTensor, key: JaggedTensor, value: JaggedTensor) -> bool:
    """True when global attention can run on ``varlen_attn``.

    That needs CUDA half-precision inputs on SM80+, one head dimension for query, key and
    value that the flash kernel accepts, ``varlen_attn`` with a ``scale`` argument, and a :func:`torch.nn.attention.sdpa_kernel` context that allows flash. Other
    inputs run on the nested-tensor path, which SDPA pads and validates itself.
    """
    q = query.jdata
    if q.device.type != "cuda" or q.dtype not in _HALF_DTYPES:
        return False
    if key.jdata.dtype != q.dtype or value.jdata.dtype != q.dtype:
        return False
    head_dim = q.size(-1)
    if key.jdata.size(-1) != head_dim or value.jdata.size(-1) != head_dim or key.jdata.size(1) != q.size(1):
        return False
    if head_dim > _FLASH_MAX_HEAD_DIM or head_dim % _FLASH_HEAD_DIM_MULTIPLE != 0:
        return False
    if not _varlen_attn_has_scale():
        return False
    # varlen_attn may run flash whatever the sdpa_kernel context (PyTorch 2.11-2.14), or raise
    # when neither flash nor cuDNN is enabled (2.15+). A context without flash therefore keeps
    # the nested-tensor path, which honours it.
    if not torch.backends.cuda.flash_sdp_enabled():
        return False
    return torch.cuda.get_device_capability(q.device)[0] >= 8


def _global_varlen_attention(query: JaggedTensor, key: JaggedTensor, value: JaggedTensor, scale: float) -> JaggedTensor:
    """Global attention with ``varlen_attn``. Query and key may have different sequence lengths.

    Sequence lengths come from ``lshape`` and the output reuses the query's offsets. Reading
    ``lshape`` copies the offsets to the host the first time, unless the tensor was made with
    ``jagged_like`` from one that had already read it; after that the call queues its kernels
    without waiting for the device.
    """
    from torch.nn.attention.varlen import varlen_attn

    shared = _shares_offsets(query, key)
    q_lens = cast(list[int], query.lshape)
    k_lens = q_lens if shared else cast(list[int], key.lshape)
    if sum(q_lens) == 0:
        return query.jagged_like(value.jdata.new_empty((0, value.jdata.size(1), value.jdata.size(2))))
    if max(sum(q_lens), sum(k_lens)) > _INT32_MAX:
        raise ValueError("Token count exceeds the int32 range of cu_seqlens")

    cu_q = query.joffsets.to(torch.int32)
    cu_k = cu_q if shared else key.joffsets.to(torch.int32)
    out = varlen_attn(
        query.jdata.contiguous(),
        key.jdata.contiguous(),
        value.jdata.contiguous(),
        cu_q,
        cu_k,
        max(q_lens),
        max(k_lens),
        scale=scale,
    )
    return query.jagged_like(cast(torch.Tensor, out))


def scaled_dot_product_attention(
    query: JaggedTensor, key: JaggedTensor, value: JaggedTensor, scale: float
) -> JaggedTensor:
    """Compute scaled dot-product attention over jagged sequences.

    Wraps :func:`torch.nn.functional.scaled_dot_product_attention` so that it
    operates on :class:`JaggedTensor` inputs, where each batch element may have
    a different sequence length.  Internally the jagged tensors are converted to
    PyTorch nested tensors, attention is computed, and the result is converted
    back to a :class:`JaggedTensor`.

    Float16 and bfloat16 inputs on SM80+ GPUs run ``torch.nn.attention.varlen.varlen_attn``
    (PyTorch 2.11+) directly on the flat ``jdata`` buffers, when query, key and value share one
    head dimension that is a multiple of 8 and at most 256, and the
    :func:`torch.nn.attention.sdpa_kernel` context allows flash attention.
    This path makes no nested tensors. It waits for the device only to read sequence lengths
    that have not been read yet: once ``lshape`` has been read on the inputs, or on the tensor
    they were made from with :meth:`JaggedTensor.jagged_like`, the host keeps queuing work.

    Otherwise, the SDP backend (flash, memory-efficient, math, or cuDNN) is chosen
    automatically based on the context set by
    :func:`torch.nn.attention.sdpa_kernel`.  Each backend has different nested
    tensor requirements, so this function probes the actual backend selection
    via ``_fused_sdp_choice`` and constructs the nested tensors accordingly:

    - **Efficient / cuDNN**: zero-copy view into the JaggedTensor buffer
    - **Flash**: copy-based nested tensor (required by the kernel)
    - **Math**: copy-based nested tensor, made contiguous after transpose

    See `PyTorch SDPA documentation
    <https://pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html>`_
    for details on the underlying attention computation.

    Args:
        query: Query JaggedTensor of shape ``[B, -1, H, E]`` where *B* is the
            batch size (number of jagged sequences), *H* is the number of
            attention heads, and *E* is the embedding dimension.
        key: Key JaggedTensor of shape ``[B, -1, H, E]``.
        value: Value JaggedTensor of shape ``[B, -1, H, V]`` where *V* is the
            value dimension.  Key and value must share the same sequence
            lengths.
        scale: Scaling factor applied to the dot products before softmax.
            Must be greater than 0.

    Returns:
        A JaggedTensor of shape ``[B, -1, H, V]`` containing the attention
        output, with the same jagged structure as the query.

    Raises:
        ValueError: If ``scale`` is not greater than 0, or the inputs do not
            have matching batch sizes, sequence lengths, or shapes.
    """

    for name, jt in [("query", query), ("key", key), ("value", value)]:
        if jt.ldim != 1:
            raise ValueError(
                f"{name} must have ldim == 1 (a flat list of tensors), got ldim == {jt.ldim}. "
                f"Nested jagged structures (list of lists) are not supported by SDPA."
            )
        if jt.jdata.ndim != 3:
            raise ValueError(f"{name}.jdata must be 3-dimensional (Total, H, D), got shape {tuple(jt.jdata.shape)}")

    if query.num_tensors != key.num_tensors or query.num_tensors != value.num_tensors:
        raise ValueError(
            f"query, key, and value must have the same batch size (num_tensors), "
            f"got {query.num_tensors}, {key.num_tensors}, {value.num_tensors}"
        )
    # The flash kernel returns NaN for a scale that is not positive, on nested tensors and in
    # varlen_attn alike, and PyTorch 2.15's varlen_attn rejects it; reject it on every path.
    if not scale > 0:
        raise ValueError(f"scale must be greater than 0, got {scale}")
    if not _same_offsets(key, value):
        raise ValueError("key and value must have matching sequence lengths (joffsets differ)")

    if _global_varlen_available(query, key, value):
        return _global_varlen_attention(query, key, value, scale)

    # Build zero-copy views first (cheap metadata, no data copy), then probe
    # which backend PyTorch will actually select for the given inputs.
    q_nested = _make_nested_view(query).transpose(1, 2)
    k_nested = _make_nested_view(key).transpose(1, 2)
    v_nested = _make_nested_view(value).transpose(1, 2)

    backend = torch._fused_sdp_choice(q_nested, k_nested, v_nested, None, 0.0, False, scale=scale)

    if backend == _SDP_FLASH:
        q_nested = _make_nested_tensor(query).transpose(1, 2)
        k_nested = _make_nested_tensor(key).transpose(1, 2)
        v_nested = _make_nested_tensor(value).transpose(1, 2)
    elif backend == _SDP_MATH:
        q_nested = _make_nested_tensor(query).transpose(1, 2).contiguous()
        k_nested = _make_nested_tensor(key).transpose(1, 2).contiguous()
        v_nested = _make_nested_tensor(value).transpose(1, 2).contiguous()

    out_nested = F.scaled_dot_product_attention(q_nested, k_nested, v_nested, scale=scale)

    # out_nested components have shape (H, L_i, D) -- convert back to (L_i, H, D)
    out_data = torch.cat([t.permute(1, 0, 2) for t in out_nested.unbind()], dim=0)

    return query.jagged_like(out_data)
