# Copyright Contributors to the OpenVDB Project
# SPDX-License-Identifier: Apache-2.0
#
"""
Test the varlen path of fvdb.scaled_dot_product_attention.

Float16 and bfloat16 inputs on SM80+ GPUs run torch's varlen_attn on the flat jdata
buffers. These tests check it against per-sequence dense attention in float32, for
forward and backward, with query and key lengths that differ, non-contiguous inputs,
and an empty batch element. They also check that a call on tensors sharing offsets
queues its work without a device sync, and that a sdpa_kernel context without flash
keeps the nested-tensor path.
"""

import subprocess
import sys
import unittest

import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

import fvdb
from fvdb import attention as fvdb_attention


def _varlen_runs() -> bool:
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 8:
        return False
    return fvdb_attention._varlen_attn_has_scale()


def _reference(q_list, k_list, v_list, scale):
    """Dense attention per sequence in float32. Each tensor is (L, H, D)."""
    out = []
    for q, k, v in zip(q_list, k_list, v_list):
        o = F.scaled_dot_product_attention(
            q.float().transpose(0, 1), k.float().transpose(0, 1), v.float().transpose(0, 1), scale=scale
        )
        out.append(o.transpose(0, 1))
    return torch.cat(out, 0)


@unittest.skipUnless(_varlen_runs(), "needs CUDA SM80+ and varlen_attn with scale (PyTorch 2.11+)")
class TestSDPAVarlen(unittest.TestCase):
    """fvdb.scaled_dot_product_attention on its varlen path, against dense attention per sequence."""

    H, D = 4, 64

    def setUp(self):
        """Seed the random inputs."""
        torch.random.manual_seed(0)

    def _lists(self, lengths, dtype):
        return [torch.randn(n, self.H, self.D, device="cuda", dtype=dtype) for n in lengths]

    def _check(self, dtype, q_lens, k_lens):
        scale = self.D**-0.5
        q_list = self._lists(q_lens, dtype)
        k_list = self._lists(k_lens, dtype)
        v_list = self._lists(k_lens, dtype)
        jq, jk = fvdb.JaggedTensor(q_list), fvdb.JaggedTensor(k_list)
        jv = jk.jagged_like(torch.cat(v_list, 0))
        self.assertTrue(fvdb_attention._global_varlen_available(jq, jk, jv))

        out = fvdb.scaled_dot_product_attention(jq, jk, jv, scale=scale)
        ref = _reference(q_list, k_list, v_list, scale)
        self.assertEqual(out.jdata.dtype, dtype)
        self.assertTrue(torch.equal(out.joffsets, jq.joffsets))
        tol = 2e-2 if dtype == torch.bfloat16 else 3e-3
        torch.testing.assert_close(out.jdata.float(), ref, atol=tol, rtol=tol)

    def test_forward_self_attention_fp16(self):
        """Self-attention in float16."""
        self._check(torch.float16, [37, 128, 5], [37, 128, 5])

    def test_forward_self_attention_bf16(self):
        """Self-attention in bfloat16."""
        self._check(torch.bfloat16, [37, 128, 5], [37, 128, 5])

    def test_forward_cross_attention_lengths_differ(self):
        """Cross-attention where each query sequence and its key sequence differ in length."""
        self._check(torch.bfloat16, [300, 17], [1029, 4])

    def test_forward_empty_sequence(self):
        """A batch element with no queries returns no rows and leaves the others correct."""
        self._check(torch.float16, [64, 0, 9], [64, 3, 9])

    def test_non_contiguous_inputs(self):
        """Slices of a packed qkv buffer, the usual layout in a transformer block."""
        scale = self.D**-0.5
        lens = [50, 70]
        qkv = torch.randn(sum(lens), 3, self.H, self.D, device="cuda", dtype=torch.bfloat16)
        q, k, v = qkv.unbind(1)
        self.assertFalse(q.is_contiguous())
        jt = fvdb.JaggedTensor([t for t in torch.split(q, lens)])
        out = fvdb.scaled_dot_product_attention(jt, jt.jagged_like(k), jt.jagged_like(v), scale=scale)
        ref = _reference(torch.split(q, lens), torch.split(k, lens), torch.split(v, lens), scale)
        torch.testing.assert_close(out.jdata.float(), ref, atol=2e-2, rtol=2e-2)

    def test_backward_matches_reference(self):
        """Gradients for q, k and v match dense attention."""
        scale = self.D**-0.5
        q_lens, k_lens = [40, 90], [60, 33]
        q_list = [t.requires_grad_() for t in self._lists(q_lens, torch.float16)]
        k_list = [t.requires_grad_() for t in self._lists(k_lens, torch.float16)]
        v_list = [t.requires_grad_() for t in self._lists(k_lens, torch.float16)]
        jq, jk, jv = (fvdb.JaggedTensor(x) for x in (q_list, k_list, v_list))
        grad = torch.randn(sum(q_lens), self.H, self.D, device="cuda")

        out = fvdb.scaled_dot_product_attention(jq, jk, jv, scale=scale)
        out.jdata.float().backward(grad)
        got = [t.grad.float() for t in q_list + k_list + v_list]

        for t in q_list + k_list + v_list:
            t.grad = None
        _reference(q_list, k_list, v_list, scale).backward(grad)
        want = [t.grad.float() for t in q_list + k_list + v_list]
        for g, w in zip(got, want):
            torch.testing.assert_close(g, w, atol=3e-2, rtol=3e-2)

    def test_no_device_sync_with_shared_offsets(self):
        """A call on tensors that share offsets queues its work without waiting for the device."""
        scale = self.D**-0.5
        jq = fvdb.JaggedTensor(self._lists([300, 120], torch.bfloat16))
        jk, jv = jq.jagged_like(torch.randn_like(jq.jdata)), jq.jagged_like(torch.randn_like(jq.jdata))
        fvdb.scaled_dot_product_attention(jq, jk, jv, scale=scale)  # warm up imports and kernels
        torch.cuda.synchronize()
        torch.cuda.set_sync_debug_mode("error")
        try:
            fvdb.scaled_dot_product_attention(jq, jk, jv, scale=scale)
        finally:
            torch.cuda.set_sync_debug_mode("default")

    def test_derived_from_warm_source_does_not_sync(self):
        """Fresh q, k and v made with jagged_like from a tensor whose lshape was read do not sync."""
        scale = self.D**-0.5
        x = fvdb.JaggedTensor(self._lists([300, 120], torch.bfloat16))
        _ = x.lshape  # one host copy of the offsets; tensors made from x inherit the lengths
        fvdb.scaled_dot_product_attention(x, x, x, scale=scale)  # warm up imports and kernels
        torch.cuda.synchronize()
        torch.cuda.set_sync_debug_mode("error")
        try:
            for _ in range(2):
                q, k, v = (x.jagged_like(torch.randn_like(x.jdata)) for _ in range(3))
                fvdb.scaled_dot_product_attention(q, k, v, scale=scale)
        finally:
            torch.cuda.set_sync_debug_mode("default")

    def test_sdpa_kernel_without_flash_keeps_nested_path(self):
        """A MATH- or EFFICIENT-only context keeps the nested-tensor path and matches dense attention."""
        scale = self.D**-0.5
        lens = [37, 128, 5]
        q_list, k_list, v_list = (self._lists(lens, torch.float16) for _ in range(3))
        jq = fvdb.JaggedTensor(q_list)
        jk, jv = jq.jagged_like(torch.cat(k_list, 0)), jq.jagged_like(torch.cat(v_list, 0))
        ref = _reference(q_list, k_list, v_list, scale)
        for backend in (SDPBackend.MATH, SDPBackend.EFFICIENT_ATTENTION):
            with self.subTest(backend=backend), sdpa_kernel([backend]):
                self.assertFalse(fvdb_attention._global_varlen_available(jq, jk, jv))
                out = fvdb.scaled_dot_product_attention(jq, jk, jv, scale=scale)
                torch.testing.assert_close(out.jdata.float(), ref, atol=3e-3, rtol=3e-3)

    def test_float32_keeps_nested_path(self):
        """Float32 inputs stay on the nested-tensor path."""
        jq = fvdb.JaggedTensor(self._lists([10, 20], torch.float32))
        self.assertFalse(fvdb_attention._global_varlen_available(jq, jq, jq))

    def _check_nested_fallback(self, head_dim, scale, tol):
        lens = [37, 128, 5]
        q_list, k_list, v_list = (
            [torch.randn(n, self.H, head_dim, device="cuda", dtype=torch.float16) for n in lens] for _ in range(3)
        )
        jq = fvdb.JaggedTensor(q_list)
        jk, jv = jq.jagged_like(torch.cat(k_list, 0)), jq.jagged_like(torch.cat(v_list, 0))
        self.assertFalse(fvdb_attention._global_varlen_available(jq, jk, jv))
        out = fvdb.scaled_dot_product_attention(jq, jk, jv, scale=scale)
        torch.testing.assert_close(out.jdata.float(), _reference(q_list, k_list, v_list, scale), atol=tol, rtol=tol)

    def test_head_dim_flash_rejects_keeps_nested_path(self):
        """Head dimensions flash cannot run (over 256, or not a multiple of 8) use SDPA, which pads."""
        for head_dim in (288, 60, 4):
            with self.subTest(head_dim=head_dim):
                self._check_nested_fallback(head_dim, head_dim**-0.5, 3e-3)

    def test_non_positive_scale_raises(self):
        """Flash returns NaN for a scale that is not positive, so every path rejects it."""
        for dtype in (torch.float16, torch.float32):
            jq = fvdb.JaggedTensor(self._lists([10, 20], dtype))
            for scale in (0.0, -0.125, float("nan")):
                with self.subTest(dtype=dtype, scale=scale), self.assertRaisesRegex(ValueError, "scale"):
                    fvdb.scaled_dot_product_attention(jq, jq, jq, scale=scale)


class TestSDPAImport(unittest.TestCase):
    """Importing fvdb stays cheap."""

    def test_import_does_not_load_varlen(self):
        """torch.nn.attention.varlen loads torch._dynamo (about a second), so fvdb imports it on first use."""
        code = "import sys, fvdb; sys.exit('torch.nn.attention.varlen' in sys.modules)"
        self.assertEqual(subprocess.run([sys.executable, "-c", code]).returncode, 0)


if __name__ == "__main__":
    unittest.main()
