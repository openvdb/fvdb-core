# Copyright Contributors to the OpenVDB Project
# SPDX-License-Identifier: Apache-2.0
#
import itertools
import os
import pickle
import tempfile
import unittest
from typing import List

import numpy as np
import torch
from parameterized import parameterized

import fvdb
from fvdb.types import (
    ListOfListsOfTensors,
    ListOfTensors,
    LShapeRank1,
    LShapeRank2,
    LShapeSpec,
    RShapeSpec,
    is_ListOfListsOfTensors,
    is_ListOfTensors,
    is_LShapeRank1,
    is_LShapeRank2,
    is_LShapeSpec,
    is_RShapeSpec,
)
from fvdb.utils.tests import get_fvdb_test_data_path, probabilistic_test

from . import expand_tests


def _scatter_reduce_ref(src, index, dim_size, reduce):
    idx = index.view(-1, *([1] * (src.dim() - 1))).expand_as(src) if src.dim() > 1 else index
    if reduce == "sum":
        out = torch.zeros(dim_size, *src.shape[1:], dtype=src.dtype, device=src.device)
        out.scatter_reduce_(0, idx, src, reduce="sum", include_self=True)
    elif reduce == "amin":
        fill = float("inf") if src.is_floating_point() else torch.iinfo(src.dtype).max
        out = torch.full((dim_size, *src.shape[1:]), fill, dtype=src.dtype, device=src.device)
        out.scatter_reduce_(0, idx, src, reduce="amin", include_self=False)
    elif reduce == "amax":
        fill = float("-inf") if src.is_floating_point() else torch.iinfo(src.dtype).min
        out = torch.full((dim_size, *src.shape[1:]), fill, dtype=src.dtype, device=src.device)
        out.scatter_reduce_(0, idx, src, reduce="amax", include_self=False)
    return out


all_device_dtype_combos = [
    ["cuda", torch.float16],
    ["cuda", torch.bfloat16],
    ["cpu", torch.bfloat16],
    ["cpu", torch.float32],
    ["cuda", torch.float32],
    ["cpu", torch.float64],
    ["cuda", torch.float64],
]

NVOX = 10_000


class TestJaggedTensor(unittest.TestCase):
    def setUp(self):
        torch.random.manual_seed(2024)
        np.random.seed(2024)

    def mklol(
        self,
        num_outer,
        num_inner_min,
        num_inner_max,
        device,
        dtype,
        last_dims=(3, 4),
        base_num=1000,
        vary_num=10,
        empty_prob=0.0,
    ):
        pts_list = []
        for _ in range(num_outer):
            pts_list_i = []
            while len(pts_list_i) == 0:
                size = base_num + (np.random.randint(vary_num) if vary_num > 0 else 0)
                if np.random.rand() < empty_prob:
                    size = 0
                pts_list_i = [
                    torch.rand(size, *last_dims, device=device, dtype=dtype)
                    for _ in range(np.random.randint(num_inner_min, num_inner_max))
                ]
            pts_list.append(pts_list_i)
        ret = fvdb.JaggedTensor(pts_list), pts_list
        self.assertTrue(ret[0].eshape == [s for s in ret[0].jdata.shape[1:]])
        return ret

    def mklol_like(self, lol, vary_dim_1=False, vary_dim_2=False):
        res = []
        shape_1 = lol[0][0].shape[1] + np.random.randint(0, 5) if vary_dim_2 else lol[0][0].shape[1]
        for loli in lol:
            res_i = []
            for lolij in loli:
                shape_0 = lolij.shape[0] + np.random.randint(0, 5) if vary_dim_1 else lolij.shape[0]
                res_i.append(torch.rand(shape_0, shape_1, device=lolij.device, dtype=lolij.dtype))
            res.append(res_i)
        return fvdb.JaggedTensor(res), res

    def check_lshape(self, jt: fvdb.JaggedTensor, lt: ListOfTensors | ListOfListsOfTensors):
        self.assertEqual(len(jt), len(lt))
        if jt.ldim == 1:
            assert is_ListOfTensors(lt)
            for i in range(len(jt)):
                self.assertEqual(jt.lshape[i], lt[i].shape[0])
        elif jt.ldim == 2:
            assert is_ListOfListsOfTensors(lt)
            for i, jti in enumerate(jt):
                self.assertEqual(len(jti), len(lt[i]))
                assert is_LShapeRank2(jt.lshape)
                assert is_LShapeRank1(jti.lshape)
                for j in range(len(jti)):
                    assert isinstance(jt.lshape[i], list)
                    self.assertEqual(jt.lshape[i][j], lt[i][j].shape[0])
        else:
            assert False, "jagged tensor ldim should be 1 or 2"

    @expand_tests(all_device_dtype_combos)
    def test_jsqueeze_noop(self, device, dtype):
        tensor_list = [torch.rand(100 + np.random.randint(10), 3, device=device, dtype=dtype) for _ in range(7)]
        jt = fvdb.JaggedTensor(tensor_list)

        jt_squeezed = jt.jsqueeze()

        self.assertEqual(jt_squeezed.lshape, jt.lshape)
        self.assertEqual(jt_squeezed.jdata.shape, jt.jdata.shape)
        self.assertTrue(torch.equal(jt_squeezed.jdata, jt.jdata))
        self.assertTrue(torch.equal(jt_squeezed.joffsets, jt.joffsets))
        self.assertTrue(torch.equal(jt_squeezed.jidx, jt.jidx))
        self.assertEqual(jt_squeezed.joffsets.shape, jt.joffsets.shape)
        self.assertEqual(jt_squeezed.jidx.shape, jt.jidx.shape)
        self.assertEqual(jt_squeezed.device, jt.device)
        self.assertEqual(jt_squeezed.dtype, jt.dtype)
        self.assertEqual(jt_squeezed.ldim, jt.ldim)
        self.assertEqual(jt_squeezed.eshape, jt.eshape)

    @expand_tests(all_device_dtype_combos)
    def test_jsqueeze_noop_list_of_lists(self, device, dtype):
        tensor_list = [torch.rand(100 + np.random.randint(10), 3, device=device, dtype=dtype) for _ in range(7)]
        jt = fvdb.JaggedTensor([tensor_list, tensor_list])

        jt_squeezed = jt.jsqueeze()

        self.assertEqual(jt_squeezed.lshape, jt.lshape)
        self.assertEqual(jt_squeezed.jdata.shape, jt.jdata.shape)
        self.assertTrue(torch.equal(jt_squeezed.jdata, jt.jdata))
        self.assertTrue(torch.equal(jt_squeezed.joffsets, jt.joffsets))
        self.assertTrue(torch.equal(jt_squeezed.jidx, jt.jidx))
        self.assertEqual(jt_squeezed.joffsets.shape, jt.joffsets.shape)
        self.assertEqual(jt_squeezed.jidx.shape, jt.jidx.shape)
        self.assertEqual(jt_squeezed.device, jt.device)
        self.assertEqual(jt_squeezed.dtype, jt.dtype)
        self.assertEqual(jt_squeezed.ldim, jt.ldim)
        self.assertEqual(jt_squeezed.eshape, jt.eshape)

    @expand_tests(all_device_dtype_combos)
    def test_jsqueeze_empty_list(self, device, dtype):
        tensor_list = [torch.rand(0, 1, 3, device=device, dtype=dtype) for _ in range(7)]
        jt = fvdb.JaggedTensor(tensor_list)

        jt_squeezed = jt.jsqueeze()

        self.assertEqual(jt_squeezed.lshape, jt.lshape)
        self.assertNotEqual(jt_squeezed.jdata.shape, jt.jdata.shape)
        self.assertTrue(torch.equal(jt_squeezed.jdata.unsqueeze(1), jt.jdata))
        self.assertTrue(torch.equal(jt_squeezed.jdata, jt.jdata.squeeze()))
        self.assertTrue(torch.equal(jt_squeezed.joffsets, jt.joffsets))
        self.assertTrue(torch.equal(jt_squeezed.jidx, jt.jidx))
        self.assertEqual(jt_squeezed.joffsets.shape, jt.joffsets.shape)
        self.assertEqual(jt_squeezed.jidx.shape, jt.jidx.shape)
        self.assertEqual(jt_squeezed.device, jt.device)
        self.assertEqual(jt_squeezed.dtype, jt.dtype)
        self.assertEqual(jt_squeezed.ldim, jt.ldim)
        self.assertNotEqual(jt_squeezed.eshape, jt.eshape)

    @expand_tests(all_device_dtype_combos)
    def test_jsqueeze_empty_list_of_lists(self, device, dtype):
        tensor_list = [torch.rand(0, 1, 3, device=device, dtype=dtype) for _ in range(7)]
        jt = fvdb.JaggedTensor([tensor_list, tensor_list])

        jt_squeezed = jt.jsqueeze()

        self.assertEqual(jt_squeezed.lshape, jt.lshape)
        self.assertNotEqual(jt_squeezed.jdata.shape, jt.jdata.shape)
        self.assertTrue(torch.equal(jt_squeezed.jdata.unsqueeze(1), jt.jdata))
        self.assertTrue(torch.equal(jt_squeezed.jdata, jt.jdata.squeeze()))
        self.assertTrue(torch.equal(jt_squeezed.joffsets, jt.joffsets))
        self.assertTrue(torch.equal(jt_squeezed.jidx, jt.jidx))
        self.assertEqual(jt_squeezed.joffsets.shape, jt.joffsets.shape)
        self.assertEqual(jt_squeezed.jidx.shape, jt.jidx.shape)
        self.assertEqual(jt_squeezed.device, jt.device)
        self.assertEqual(jt_squeezed.dtype, jt.dtype)
        self.assertEqual(jt_squeezed.ldim, jt.ldim)
        self.assertNotEqual(jt_squeezed.eshape, jt.eshape)

    @expand_tests(all_device_dtype_combos)
    def test_jsqueeze_simple(self, device, dtype):
        tensor_list = [torch.rand(100 + np.random.randint(10), 1, 3, device=device, dtype=dtype) for _ in range(7)]
        jt = fvdb.JaggedTensor(tensor_list)

        jt_squeezed = jt.jsqueeze()

        self.assertEqual(jt_squeezed.lshape, jt.lshape)
        self.assertNotEqual(jt_squeezed.jdata.shape, jt.jdata.shape)
        self.assertTrue(torch.equal(jt_squeezed.jdata.unsqueeze(1), jt.jdata))
        self.assertTrue(torch.equal(jt_squeezed.jdata, jt.jdata.squeeze()))
        self.assertTrue(torch.equal(jt_squeezed.joffsets, jt.joffsets))
        self.assertTrue(torch.equal(jt_squeezed.jidx, jt.jidx))
        self.assertEqual(jt_squeezed.joffsets.shape, jt.joffsets.shape)
        self.assertEqual(jt_squeezed.jidx.shape, jt.jidx.shape)
        self.assertEqual(jt_squeezed.device, jt.device)
        self.assertEqual(jt_squeezed.dtype, jt.dtype)
        self.assertEqual(jt_squeezed.ldim, jt.ldim)
        self.assertNotEqual(jt_squeezed.eshape, jt.eshape)

    @expand_tests(all_device_dtype_combos)
    def test_jsqueeze_simple_list_of_lists(self, device, dtype):
        tensor_list = [torch.rand(100 + np.random.randint(10), 1, 3, device=device, dtype=dtype) for _ in range(7)]
        jt = fvdb.JaggedTensor([tensor_list, tensor_list])

        jt_squeezed = jt.jsqueeze()

        self.assertEqual(jt_squeezed.lshape, jt.lshape)
        self.assertNotEqual(jt_squeezed.jdata.shape, jt.jdata.shape)
        self.assertTrue(torch.equal(jt_squeezed.jdata.unsqueeze(1), jt.jdata))
        self.assertTrue(torch.equal(jt_squeezed.jdata, jt.jdata.squeeze()))
        self.assertTrue(torch.equal(jt_squeezed.joffsets, jt.joffsets))
        self.assertTrue(torch.equal(jt_squeezed.jidx, jt.jidx))
        self.assertEqual(jt_squeezed.joffsets.shape, jt.joffsets.shape)
        self.assertEqual(jt_squeezed.jidx.shape, jt.jidx.shape)
        self.assertEqual(jt_squeezed.device, jt.device)
        self.assertEqual(jt_squeezed.dtype, jt.dtype)
        self.assertEqual(jt_squeezed.ldim, jt.ldim)
        self.assertNotEqual(jt_squeezed.eshape, jt.eshape)

    @expand_tests(all_device_dtype_combos)
    def test_jsqueeze_empty_tensors(self, device, dtype):
        tensor_list = [torch.rand(100 + np.random.randint(10), 1, 3, device=device, dtype=dtype) for _ in range(3)]
        tensor_list += [torch.empty(0, 1, 3, device=device, dtype=dtype) for _ in range(4)]
        tensor_list += [torch.rand(100 + np.random.randint(10), 1, 3, device=device, dtype=dtype) for _ in range(3)]
        tensor_list += [torch.empty(0, 1, 3, device=device, dtype=dtype) for _ in range(4)]
        tensor_list += [torch.rand(100 + np.random.randint(10), 1, 3, device=device, dtype=dtype) for _ in range(3)]
        tensor_list += [torch.empty(0, 1, 3, device=device, dtype=dtype) for _ in range(4)]
        tensor_list += [torch.empty(0, 1, 3, device=device, dtype=dtype) for _ in range(4)]
        tensor_list += [torch.empty(0, 1, 3, device=device, dtype=dtype) for _ in range(4)]
        tensor_list = [torch.rand(100 + np.random.randint(10), 1, 3, device=device, dtype=dtype) for _ in range(3)]

        jt = fvdb.JaggedTensor(tensor_list)

        jt_squeezed = jt.jsqueeze()

        self.assertEqual(jt_squeezed.lshape, jt.lshape)
        self.assertNotEqual(jt_squeezed.jdata.shape, jt.jdata.shape)
        self.assertTrue(torch.equal(jt_squeezed.jdata.unsqueeze(1), jt.jdata))
        self.assertTrue(torch.equal(jt_squeezed.jdata, jt.jdata.squeeze()))
        self.assertTrue(torch.equal(jt_squeezed.joffsets, jt.joffsets))
        self.assertTrue(torch.equal(jt_squeezed.jidx, jt.jidx))
        self.assertEqual(jt_squeezed.joffsets.shape, jt.joffsets.shape)
        self.assertEqual(jt_squeezed.jidx.shape, jt.jidx.shape)
        self.assertEqual(jt_squeezed.device, jt.device)
        self.assertEqual(jt_squeezed.dtype, jt.dtype)
        self.assertEqual(jt_squeezed.ldim, jt.ldim)
        self.assertNotEqual(jt_squeezed.eshape, jt.eshape)

    @expand_tests(all_device_dtype_combos)
    def test_jsqueeze_empty_tensors_list_of_lists(self, device, dtype):
        tensor_list = [torch.rand(100 + np.random.randint(10), 1, 3, device=device, dtype=dtype) for _ in range(3)]
        tensor_list += [torch.empty(0, 1, 3, device=device, dtype=dtype) for _ in range(4)]
        tensor_list += [torch.rand(100 + np.random.randint(10), 1, 3, device=device, dtype=dtype) for _ in range(3)]
        tensor_list += [torch.empty(0, 1, 3, device=device, dtype=dtype) for _ in range(4)]
        tensor_list += [torch.rand(100 + np.random.randint(10), 1, 3, device=device, dtype=dtype) for _ in range(3)]
        tensor_list += [torch.empty(0, 1, 3, device=device, dtype=dtype) for _ in range(4)]
        tensor_list += [torch.empty(0, 1, 3, device=device, dtype=dtype) for _ in range(4)]
        tensor_list += [torch.empty(0, 1, 3, device=device, dtype=dtype) for _ in range(4)]
        tensor_list = [torch.rand(100 + np.random.randint(10), 1, 3, device=device, dtype=dtype) for _ in range(3)]

        jt = fvdb.JaggedTensor([tensor_list, tensor_list])

        jt_squeezed = jt.jsqueeze()

        self.assertEqual(jt_squeezed.lshape, jt.lshape)
        self.assertNotEqual(jt_squeezed.jdata.shape, jt.jdata.shape)
        self.assertTrue(torch.equal(jt_squeezed.jdata.unsqueeze(1), jt.jdata))
        self.assertTrue(torch.equal(jt_squeezed.jdata, jt.jdata.squeeze()))
        self.assertTrue(torch.equal(jt_squeezed.joffsets, jt.joffsets))
        self.assertTrue(torch.equal(jt_squeezed.jidx, jt.jidx))
        self.assertEqual(jt_squeezed.joffsets.shape, jt.joffsets.shape)
        self.assertEqual(jt_squeezed.jidx.shape, jt.jidx.shape)
        self.assertEqual(jt_squeezed.device, jt.device)
        self.assertEqual(jt_squeezed.dtype, jt.dtype)
        self.assertEqual(jt_squeezed.ldim, jt.ldim)
        self.assertNotEqual(jt_squeezed.eshape, jt.eshape)

    @expand_tests(all_device_dtype_combos)
    def test_jcat_along_dim_0_with_one_tensor(self, device, dtype):
        batch_size = 1

        # Make a point cloud with a random number of points
        def get_pc(num_pc_list: list):
            pc_list = []
            for num_pc in num_pc_list:
                pc_list.append(torch.rand((num_pc, 3)).to(device))
            return pc_list

        num_pc_list = torch.randint(low=50, high=1000, size=(batch_size,), device=device).cpu().tolist()

        pc1_tensor_list = get_pc(num_pc_list)
        pc2_tensor_list = get_pc(num_pc_list)

        pc1_jagged = fvdb.JaggedTensor(pc1_tensor_list)
        pc2_jagged = fvdb.JaggedTensor(pc2_tensor_list)

        cat_dim = 0
        concat_tensor_list = [
            torch.cat([pc1_tensor_list[i], pc2_tensor_list[i]], dim=cat_dim) for i in range(batch_size)
        ]

        jagged_from_concat_list = fvdb.JaggedTensor(concat_tensor_list)
        jcat_result = fvdb.jcat([pc1_jagged, pc2_jagged], dim=cat_dim)

        self.assertTrue(torch.equal(jagged_from_concat_list.jdata, jcat_result.jdata))

    @expand_tests(all_device_dtype_combos)
    def test_pickle(self, device, dtype):
        jt, _ = self.mklol(7, 4, 8, device, dtype)
        with tempfile.NamedTemporaryFile() as tmp:
            torch.save(jt, tmp.name)
            jt2 = fvdb.JaggedTensor(impl=torch.load(tmp.name, weights_only=False))
            self.assertTrue(torch.all(jt.jdata == jt2.jdata))
            self.assertTrue(torch.all(jt.joffsets == jt2.joffsets))
            self.assertTrue(torch.all(jt.jidx == jt2.jidx))
            self.assertTrue(jt.device == jt2.device)
            self.assertTrue(jt.dtype == jt2.dtype)
            self.assertEqual(jt.lshape, jt2.lshape)

        jt = fvdb.JaggedTensor([torch.randn(100 + np.random.randint(10), 3, 2).to(device).to(dtype) for _ in range(10)])
        with tempfile.NamedTemporaryFile() as tmp:
            torch.save(jt, tmp.name)
            jt2 = fvdb.JaggedTensor(impl=torch.load(tmp.name, weights_only=False))
            self.assertTrue(torch.all(jt.jdata == jt2.jdata))
            self.assertTrue(torch.all(jt.joffsets == jt2.joffsets))
            self.assertTrue(torch.all(jt.jidx == jt2.jidx))
            self.assertTrue(jt.device == jt2.device)
            self.assertTrue(jt.dtype == jt2.dtype)
            self.assertEqual(jt.lshape, jt2.lshape)

        jt = fvdb.JaggedTensor([torch.rand(1024, 9, 9, 9)])
        with tempfile.NamedTemporaryFile() as tmp:
            torch.save(jt, tmp.name)
            jt2 = fvdb.JaggedTensor(impl=torch.load(tmp.name, weights_only=False))
            self.assertTrue(torch.all(jt.jdata == jt2.jdata))
            self.assertTrue(torch.all(jt.joffsets == jt2.joffsets))
            self.assertTrue(torch.all(jt.jidx == jt2.jidx))
            self.assertTrue(jt.device == jt2.device)
            self.assertTrue(jt.dtype == jt2.dtype)
            self.assertEqual(jt.lshape, jt2.lshape)

    @expand_tests(all_device_dtype_combos)
    def test_jflatten_list_of_lists(self, device, dtype):
        jt1, l1 = self.mklol(7, 4, 8, device, dtype)
        jt2, l2 = self.mklol(3, 7, 11, device, dtype)

        self.check_lshape(jt1, l1)
        self.check_lshape(jt2, l2)

        jt3 = jt1.jflatten(dim=0)
        lshape1 = jt1.lshape
        assert is_LShapeRank2(lshape1)
        lshape3 = jt3.lshape
        assert is_LShapeRank1(lshape3)
        count = 0
        for i, inner1 in enumerate(jt1):
            for j, inner2 in enumerate(inner1):
                self.assertTrue(torch.all(jt3[count].jdata == inner2.jdata))
                self.assertEqual(lshape1[i][j], lshape3[count])
                count += 1

        jt3 = jt1.jflatten(dim=-2)
        lshape1 = jt1.lshape
        assert is_LShapeRank2(lshape1)
        lshape3 = jt3.lshape
        assert is_LShapeRank1(lshape3)
        count = 0
        for i, inner1 in enumerate(jt1):
            for j, inner2 in enumerate(inner1):
                self.assertTrue(torch.all(jt3[count].jdata == inner2.jdata))
                self.assertEqual(lshape1[i][j], lshape3[count])
                count += 1

        jt4 = jt2.jflatten(dim=1)
        lshape2 = jt2.lshape
        assert is_LShapeRank2(lshape2)
        lshape4 = jt4.lshape
        assert is_LShapeRank1(lshape4)
        for i, inner1 in enumerate(jt2):
            unbound = inner1.unbind()
            assert is_ListOfTensors(unbound)
            data1 = torch.cat(tuple(unbound), dim=0)
            data2 = jt4[i].jdata
            self.assertTrue(torch.all(data1 == data2))
            self.assertEqual(lshape4[i], np.sum(lshape2[i]))

        jt4 = jt2.jflatten(dim=-1)
        lshape2 = jt2.lshape
        lshape4 = jt4.lshape
        for i, inner1 in enumerate(jt2):
            unbound = inner1.unbind()
            assert is_ListOfTensors(unbound)
            data1 = torch.cat(unbound, dim=0)
            data2 = jt4[i].jdata
            self.assertTrue(torch.all(data1 == data2))
            self.assertEqual(lshape4[i], np.sum(lshape2[i]))

        with self.assertRaises(IndexError):
            jt4 = jt2.jflatten(dim=2)

        with self.assertRaises(IndexError):
            jt4 = jt2.jflatten(dim=-3)

    @expand_tests(all_device_dtype_combos)
    def test_jflatten_list(self, device, dtype):
        jt1 = fvdb.JaggedTensor.from_rand([100, 200, 300, 400, 500, 600, 700, 800], [2, 3, 4])

        jt3 = jt1.jflatten(dim=0)
        self.assertEqual(len(jt3.lshape), 1)
        self.assertEqual(jt3.lshape[0], np.sum(jt1.lshape))
        unbound = jt3.unbind()
        assert is_ListOfTensors(unbound)
        self.assertTrue(torch.all(unbound[0] == jt1.jdata))

        jt3 = jt1.jflatten(dim=-1)
        self.assertEqual(len(jt3.lshape), 1)
        self.assertEqual(jt3.lshape[0], np.sum(jt1.lshape))
        unbound = jt3.unbind()
        assert is_ListOfTensors(unbound)
        self.assertTrue(torch.all(unbound[0] == jt1.jdata))

        with self.assertRaises(IndexError):
            jt3 = jt1.jflatten(dim=1)

        with self.assertRaises(IndexError):
            jt3 = jt1.jflatten(dim=-2)

        with self.assertRaises(IndexError):
            jt3 = jt1.jflatten(dim=2)

    @expand_tests(all_device_dtype_combos)
    def test_concatenation(self, device, dtype):
        jt1, l1 = self.mklol(
            7,
            2,
            5,
            device,
            dtype,
            last_dims=(3,),
            base_num=100_000 if device == "cuda" else 1000,
            vary_num=100,
            empty_prob=0.0,
        )
        jt2, _ = self.mklol(
            3,
            3,
            5,
            device,
            dtype,
            last_dims=(3,),
            base_num=100_000 if device == "cuda" else 1000,
            vary_num=100,
            empty_prob=0.0,
        )
        jt3, l3 = self.mklol_like(l1, vary_dim_1=True, vary_dim_2=False)
        jt4, l4 = self.mklol_like(l1, vary_dim_1=False, vary_dim_2=True)

        self.check_lshape(jt1, l1)
        self.check_lshape(jt3, l3)
        self.check_lshape(jt4, l4)

        with self.assertRaises(Exception):
            jtcat = fvdb.jcat([jt1, jt2], dim=0)

        with self.assertRaises(Exception):
            jtcat = fvdb.jcat([], dim=0)

        for dim in [-1, 0, 1]:
            jtcat = fvdb.jcat([jt1, jt1], dim=dim)
            lcatted = []
            for i, jtcati in enumerate(jtcat):
                lcatted.append([])
                for j, jtcatij in enumerate(jtcati):
                    cat_ij = torch.cat([l1[i][j], l1[i][j]], dim=dim)  # meow
                    lcatted[-1].append(cat_ij)
                    self.assertTrue(torch.all(jtcatij.jdata == cat_ij))

            jt_to_cat = jt3 if dim == 0 else jt4
            jtcat = fvdb.jcat([jt1, jt1, jt_to_cat, jt1, jt_to_cat, jt1], dim=dim)
            lcatted = []
            for i, jtcati in enumerate(jtcat):
                lcatted.append([])
                for j, jtcatij in enumerate(jtcati):
                    t_test = (l3 if dim == 0 else l4)[i][j]
                    t1ij = l1[i][j]
                    cat_ij = torch.cat([t1ij, t1ij, t_test, t1ij, t_test, t1ij], dim=dim)  # meow
                    lcatted[-1].append(cat_ij)
                    self.assertTrue(torch.all(jtcatij.jdata == cat_ij))

            jtcat = fvdb.jcat([jt1, jt3 if dim == 0 else jt4, jt1], dim=dim)
            lcatted = []
            for i, jtcati in enumerate(jtcat):
                lcatted.append([])
                for j, jtcatij in enumerate(jtcati):
                    cat_ij = torch.cat([l1[i][j], (l3 if dim == 0 else l4)[i][j], l1[i][j]], dim=dim)
                    lcatted[-1].append(cat_ij)
                    self.assertTrue(torch.all(jtcatij.jdata == cat_ij))
            self.check_lshape(jtcat, lcatted)

        jtcat = fvdb.jcat([jt1, jt1], dim=1)
        lcatted = []
        for i, jtcati in enumerate(jtcat):
            lcatted.append([])
            for j, jtcatij in enumerate(jtcati):
                cat_ij = torch.cat([l1[i][j], l1[i][j]], dim=1)
                lcatted[-1].append(cat_ij)
                self.assertTrue(torch.all(jtcatij.jdata == cat_ij))
        jtcat = fvdb.jcat([jt1, jt4, jt1], dim=1)
        lcatted = []
        for i, jtcati in enumerate(jtcat):
            lcatted.append([])
            for j, jtcatij in enumerate(jtcati):
                cat_ij = torch.cat([l1[i][j], l4[i][j], l1[i][j]], dim=1)
                lcatted[-1].append(cat_ij)
                self.assertTrue(torch.all(jtcatij.jdata == cat_ij))

        with self.assertRaises(Exception):
            jtcat = fvdb.jcat([jt1, jt1], dim=-2)
        with self.assertRaises(Exception):
            jtcat = fvdb.jcat([jt1, jt1], dim=2)
        with self.assertRaises(IndexError):
            jtcat = fvdb.jcat([jt1, jt1], dim=-3)
        with self.assertRaises(IndexError):
            jtcat = fvdb.jcat([jt1, jt1], dim=3)

    @expand_tests(all_device_dtype_combos)
    def test_jagged_concatenation(self, device, dtype):
        jt1, list1 = self.mklol(7, 4, 8, device, dtype)
        jt2, list2 = self.mklol(3, 7, 11, device, dtype)

        self.check_lshape(jt1, list1)
        self.check_lshape(jt2, list2)

        jt3 = fvdb.jcat([jt1, jt2], dim=None)
        list3 = list1 + list2
        self.check_lshape(jt3, list3)
        for i, jt3i in enumerate(jt3):
            for j, jt3ij in enumerate(jt3i):
                self.assertTrue(torch.all(jt3ij.jdata == list3[i][j]))

        multi = [self.mklol(np.random.randint(3, 7), 4, 8, device, dtype) for _ in range(10)]
        multi_jt = [a[0] for a in multi]
        multi_list = [a[1] for a in multi]
        ll = []
        for l in multi_list:
            ll += l

        jtl = fvdb.jcat(multi_jt, dim=None)
        self.check_lshape(jtl, ll)

        for i, jtli in enumerate(jtl):
            for j, jtlij in enumerate(jtli):
                self.assertTrue(torch.all(jtlij.jdata == ll[i][j]))

        # Nesting dimension mismatch
        jt4 = fvdb.JaggedTensor([torch.randn(np.random.randint(4, 100), 4, device=device, dtype=dtype)] * 7)
        with self.assertRaises(Exception):
            _ = fvdb.jcat([jt1, jt4], dim=None)

        # Device dimension mismatch
        other_device = "cpu" if device == "cuda" else "cuda"
        jt4 = jt1.to(other_device)
        with self.assertRaises(Exception):
            _ = fvdb.jcat([jt1, jt4], dim=None)

        # Dtype dimension mismatch
        other_dtype = torch.float32 if dtype != torch.float32 else torch.float64
        jt4 = jt1.to(other_dtype)
        with self.assertRaises(Exception):
            _ = fvdb.jcat([jt1, jt4], dim=None)

        # Empty list
        with self.assertRaises(Exception):
            _ = fvdb.jcat([], dim=None)

    @parameterized.expand(
        [[*l1, *l2] for l1, l2 in itertools.product(all_device_dtype_combos, all_device_dtype_combos)]
    )
    def test_jagged_like(self, from_device, from_dtype, to_device, to_dtype):
        num_grids = np.random.randint(1, 128)
        nvox_per_grid = NVOX if from_device == "cuda" else 100
        nrand = 10_000 if from_device == "cuda" else 100
        pts_list = [
            torch.rand(nvox_per_grid + np.random.randint(nrand), 3, device=from_device, dtype=from_dtype)
            for _ in range(num_grids)
        ]
        randpts = fvdb.JaggedTensor(pts_list)
        featdata = torch.randn(randpts.jdata.shape[0], 32, dtype=to_dtype, device=to_device)

        randfeats = randpts.jagged_like(featdata)
        self.check_lshape(randpts, pts_list)
        self.check_lshape(randfeats, pts_list)
        self.assertEqual(randfeats.jdata.shape[0], randpts.jdata.shape[0])
        self.assertEqual(randfeats.jdata.shape[0], randpts.jdata.shape[0])
        self.assertEqual(randfeats.device, randpts.device)  # jagged_like ignore device
        self.assertEqual(randpts.dtype, from_dtype)
        self.assertEqual(randfeats.dtype, to_dtype)

    @expand_tests(all_device_dtype_combos)
    def test_rmask(self, device, dtype):
        num_grids = np.random.randint(1, 128)
        nvox_per_grid = NVOX if device == "cuda" else 100
        nrand = 10_000 if device == "cuda" else 100
        pts_list = [
            torch.rand(nvox_per_grid + np.random.randint(nrand), 3, device=device, dtype=dtype)
            for _ in range(num_grids)
        ]
        randpts = fvdb.JaggedTensor(pts_list)
        self.check_lshape(randpts, pts_list)

        mask = torch.rand(randpts.jdata.shape[0], device=device) < 0.5
        masked_randpts = randpts.rmask(mask)
        masked_list = []
        for i, pts in enumerate(pts_list):
            maski = mask[randpts.joffsets[i] : randpts.joffsets[i + 1]]
            masked_list.append(pts[maski])
            self.assertTrue(torch.all(masked_randpts[i].jdata == masked_list[-1]))
        self.check_lshape(masked_randpts, masked_list)
        self.assertEqual(masked_randpts.jdata.shape[0], mask.sum().item())

    @expand_tests(all_device_dtype_combos)
    def test_jagged_tensor_one_element(self, device, dtype):
        if dtype == torch.bfloat16:
            self.skipTest("GridBatch.from_points does not support bfloat16")
        # Make sure we can pass in JaggedTensors with a single thing explicitly
        pts_list = []
        while len(pts_list) == 0:
            pts_list = [torch.rand(1000 + np.random.randint(10), 3, device=device, dtype=dtype) for _ in range(4)]
        randpts = fvdb.JaggedTensor(pts_list)
        self.check_lshape(randpts, pts_list)
        gridbatch = fvdb.GridBatch.from_points(randpts, voxel_sizes=0.1)

        grid = gridbatch[0]

        data_path = get_fvdb_test_data_path()
        ray_o_path = data_path / "jagged_tensor" / "ray_orig.pt"
        ray_d_path = data_path / "jagged_tensor" / "ray_dir.pt"
        ray_o = torch.load(ray_o_path, weights_only=True).to(device=device, dtype=dtype)
        ray_d = torch.load(ray_d_path, weights_only=True).to(device=device, dtype=dtype)
        ray_orig = fvdb.JaggedTensor([ray_o])
        ray_dir = fvdb.JaggedTensor([ray_d])
        self.check_lshape(ray_orig, [ray_o])
        self.check_lshape(ray_dir, [ray_d])
        grid.voxels_along_rays(ray_orig, ray_dir, 1)

    @expand_tests(all_device_dtype_combos)
    def test_indexing(self, device, dtype):
        if dtype == torch.bfloat16:
            self.skipTest("GridBatch.from_points does not support bfloat16")
        pts_list: List[torch.Tensor] = []
        ijk_list: List[torch.Tensor] = []
        while len(pts_list) == 0:
            for _ in range(17):
                pts = torch.rand(1000 + np.random.randint(10), 3, device=device, dtype=dtype) * 10.0
                ijk = fvdb.GridBatch.from_points(fvdb.JaggedTensor([pts]), voxel_sizes=0.5).ijk.jdata
                ijk_list.append(ijk)
                pts_list.append(pts)
        randpts = fvdb.JaggedTensor(pts_list)
        gridbatch = fvdb.GridBatch.from_points(randpts, voxel_sizes=0.5)

        idx = np.random.randint(len(gridbatch))

        self.assertTrue(torch.equal(gridbatch[idx].ijk.jdata, gridbatch.ijk[idx].jdata))
        self.check_lshape(gridbatch[idx].ijk, [ijk_list[idx]])
        self.check_lshape(gridbatch.ijk[idx], [ijk_list[idx]])

        self.assertTrue(torch.equal(gridbatch[-4:-2].ijk.jdata, gridbatch.ijk[-4:-2].jdata))
        self.check_lshape(gridbatch[-4:-2].ijk, ijk_list[-4:-2])
        self.check_lshape(gridbatch.ijk[-4:-2], ijk_list[-4:-2])

        self.assertTrue(torch.equal(gridbatch[4:-3].ijk.jdata, gridbatch.ijk[4:-3].jdata))
        self.check_lshape(gridbatch[4:-3].ijk, ijk_list[4:-3])
        self.check_lshape(gridbatch.ijk[4:-3], ijk_list[4:-3])

        self.assertTrue(torch.equal(gridbatch[-13:8].ijk.jdata, gridbatch.ijk[-13:8].jdata))
        self.check_lshape(gridbatch[-13:8].ijk, ijk_list[-13:8])
        self.check_lshape(gridbatch.ijk[-13:8], ijk_list[-13:8])

        self.assertTrue(torch.equal(gridbatch[-13:8:1].ijk.jdata, gridbatch.ijk[-13:8:1].jdata))
        self.check_lshape(gridbatch[-13:8:1].ijk, ijk_list[-13:8:1])
        self.check_lshape(gridbatch.ijk[-13:8:1], ijk_list[-13:8:1])

        self.assertTrue(torch.equal(gridbatch[9:8:1].ijk.jdata, gridbatch.ijk[9:8:1].jdata))
        # An empty grid returns an ijk JaggedTensor with one thing in it so we can't quite compare!
        # self.check_lshape(gridbatch[9:8:1].ijk, ijk_list[9:8:1])
        self.check_lshape(gridbatch.ijk[9:8:1], ijk_list[9:8:1])

        self.assertTrue(torch.equal(gridbatch[9:8:2].ijk.jdata, gridbatch.ijk[9:8:1].jdata))
        # An empty grid returns an ijk JaggedTensor with one thing in it so we can't quite compare!
        # self.check_lshape(gridbatch[9:8:1].ijk, ijk_list[9:8:1])
        self.check_lshape(gridbatch.ijk[9:8:2], ijk_list[9:8:2])

        self.assertTrue(torch.equal(gridbatch[-13:8:2].ijk.jdata, gridbatch.ijk[-13:8:2].jdata))
        self.check_lshape(gridbatch[-13:8:2].ijk, ijk_list[-13:8:2])
        self.check_lshape(gridbatch.ijk[-13:8:2], ijk_list[-13:8:2])

        self.assertTrue(torch.equal(gridbatch[4:17:3].ijk.jdata, gridbatch.ijk[4:17:3].jdata))
        self.check_lshape(gridbatch[4:17:3].ijk, ijk_list[4:17:3])
        self.check_lshape(gridbatch.ijk[4:17:3], ijk_list[4:17:3])

        self.assertTrue(torch.equal(gridbatch[4:15:4].ijk.jdata, gridbatch.ijk[4:15:4].jdata))
        self.check_lshape(gridbatch[4:15:4].ijk, ijk_list[4:15:4])
        self.check_lshape(gridbatch.ijk[4:15:4], ijk_list[4:15:4])

        self.assertTrue(torch.equal(gridbatch.ijk.jdata, gridbatch.ijk[...].jdata))
        self.check_lshape(gridbatch.ijk, ijk_list)
        self.check_lshape(gridbatch.ijk[...], ijk_list)

        self.assertTrue(torch.equal(gridbatch[-900:800].ijk.jdata, gridbatch.ijk[-900:800].jdata))
        self.check_lshape(gridbatch[-900:800].ijk, ijk_list[-900:800])
        self.check_lshape(gridbatch.ijk[-900:800], ijk_list[-900:800])

        self.assertTrue(torch.equal(gridbatch[::].ijk.jdata, gridbatch.ijk[::].jdata))
        self.check_lshape(gridbatch[::].ijk, ijk_list[::])
        self.check_lshape(gridbatch.ijk[::], ijk_list[::])

        with self.assertRaises(Exception):
            print(gridbatch.ijk[9:8:0])

        with self.assertRaises(Exception):
            print(gridbatch.ijk[9:8:-1])

        with self.assertRaises(Exception):
            print(gridbatch.ijk[None])

        with self.assertRaises(Exception):
            print(gridbatch.ijk[9:8:-1])

        with self.assertRaises(Exception):
            print(gridbatch.ijk[::-1])

        with self.assertRaises(Exception):
            print(gridbatch.ijk[::-3])

    @expand_tests(all_device_dtype_combos)
    def test_arithmetic_operators(self, device, dtype):
        pts_list = []
        while len(pts_list) == 0:
            pts_list = [torch.rand(1000 + np.random.randint(10), 3, device=device, dtype=dtype) for _ in range(17)]
        randpts = fvdb.JaggedTensor(pts_list)
        randpts_b = fvdb.JaggedTensor([torch.rand_like(x) + 1e-5 for x in pts_list])

        pts_list_2 = [pts_list[i] for i in torch.randperm(len(pts_list)).tolist()]
        randpts_c = fvdb.JaggedTensor(pts_list_2)

        self.check_lshape(randpts, pts_list)
        self.check_lshape(randpts_b, pts_list)
        self.check_lshape(randpts_c, pts_list_2)

        # ------------
        # Neg
        # ------------
        res = -randpts
        self.assertTrue(torch.allclose(res.jdata, -randpts.jdata))
        self.check_lshape(res, pts_list)

        # ------------
        # Add
        # ------------
        res = randpts + 2
        self.assertTrue(torch.allclose(res.jdata, randpts.jdata + 2))
        self.check_lshape(res, pts_list)

        res = randpts + 3.14
        self.assertTrue(torch.allclose(res.jdata, randpts.jdata + 3.14))
        self.check_lshape(res, pts_list)

        res = randpts + randpts_b
        self.assertTrue(torch.allclose(res.jdata, randpts.jdata + randpts_b.jdata))
        self.check_lshape(res, pts_list)

        res2 = randpts_b + randpts_c
        self.assertTrue(torch.allclose(res2.jdata, randpts_b.jdata + randpts_c.jdata))
        self.check_lshape(res2, pts_list)
        fvdb.config.pedantic_error_checking = True
        with self.assertRaises(Exception):
            res = randpts_b + randpts_c
        fvdb.config.pedantic_error_checking = False

        # ------------
        # Subtract
        # ------------
        res = randpts - 3
        self.assertTrue(torch.allclose(res.jdata, randpts.jdata - 3))
        self.check_lshape(res, pts_list)

        res = randpts - randpts_b
        self.assertTrue(torch.allclose(res.jdata, randpts.jdata - randpts_b.jdata))
        self.check_lshape(res, pts_list)

        res2 = randpts_b - randpts_c
        self.assertTrue(torch.allclose(res2.jdata, randpts_b.jdata - randpts_c.jdata))
        self.check_lshape(res2, pts_list)
        fvdb.config.pedantic_error_checking = True
        with self.assertRaises(Exception):
            res = randpts_b - randpts_c
        fvdb.config.pedantic_error_checking = False

        # ------------
        # Multiply
        # ------------
        res = randpts * 4
        self.assertTrue(torch.allclose(res.jdata, randpts.jdata * 4))
        self.check_lshape(res, pts_list)

        res = randpts * randpts_b
        self.assertTrue(torch.allclose(res.jdata, randpts.jdata * randpts_b.jdata))
        self.check_lshape(res, pts_list)

        res2 = randpts_b * randpts_c
        self.assertTrue(torch.allclose(res2.jdata, randpts_b.jdata * randpts_c.jdata))
        self.check_lshape(res2, pts_list)
        fvdb.config.pedantic_error_checking = True
        with self.assertRaises(Exception):
            res = randpts_b * randpts_c
        fvdb.config.pedantic_error_checking = False

        # ------------
        # Divide
        # ------------
        res = randpts / randpts_b
        self.assertTrue(torch.allclose(res.jdata, randpts.jdata / randpts_b.jdata))
        self.check_lshape(res, pts_list)

        res2 = randpts_b / randpts_c
        self.assertTrue(torch.allclose(res2.jdata, randpts_b.jdata / randpts_c.jdata))
        self.check_lshape(res2, pts_list)
        fvdb.config.pedantic_error_checking = True
        with self.assertRaises(Exception):
            res = randpts_b / randpts_c
        fvdb.config.pedantic_error_checking = False

        res = randpts / 5
        self.assertTrue(torch.allclose(res.jdata, randpts.jdata / 5))
        self.check_lshape(res, pts_list)

        # ------------
        # Pow
        # ------------
        res = randpts**randpts_b
        self.assertTrue(torch.allclose(res.jdata, randpts.jdata**randpts_b.jdata))
        self.check_lshape(res, pts_list)

        res2 = randpts_b**randpts_c
        self.assertTrue(torch.allclose(res2.jdata, randpts_b.jdata**randpts_c.jdata))
        self.check_lshape(res2, pts_list)
        fvdb.config.pedantic_error_checking = True
        with self.assertRaises(Exception):
            res = randpts_b**randpts_c
        fvdb.config.pedantic_error_checking = False

        res = randpts**5
        self.assertTrue(torch.allclose(res.jdata, randpts.jdata**5))
        self.check_lshape(res, pts_list)

        # ------------
        # Floor divide
        # ------------
        res = randpts // randpts_b
        self.assertTrue(torch.allclose(res.jdata, randpts.jdata // randpts_b.jdata))
        self.check_lshape(res, pts_list)

        res2 = randpts_b // randpts_c
        self.assertTrue(torch.allclose(res2.jdata, randpts_b.jdata // randpts_c.jdata))
        self.check_lshape(res2, pts_list)
        fvdb.config.pedantic_error_checking = True
        with self.assertRaises(Exception):
            res = randpts_b // randpts_c
        fvdb.config.pedantic_error_checking = False

        res = randpts // 6
        self.assertTrue(torch.allclose(res.jdata, randpts.jdata // 6))
        self.check_lshape(res, pts_list)

        # ------------
        # Modulo
        # ------------
        res = randpts % randpts_b
        self.assertTrue(torch.allclose(res.jdata, randpts.jdata % randpts_b.jdata))
        self.check_lshape(res, pts_list)

        res2 = randpts_b % randpts_c
        if dtype not in (
            torch.float16,
            torch.bfloat16,
        ):  # Not stable in reduced precision, but not important for this test
            self.assertTrue(torch.allclose(res2.jdata, randpts_b.jdata % randpts_c.jdata))
            self.check_lshape(res2, pts_list)
            fvdb.config.pedantic_error_checking = True
            with self.assertRaises(Exception):
                res = randpts_b % randpts_c
            fvdb.config.pedantic_error_checking = False

        res = randpts % 5
        self.assertTrue(torch.allclose(res.jdata, randpts.jdata % 5))
        self.check_lshape(res, pts_list)

        # ------------
        # Greater than
        # ------------
        res = randpts > randpts_b
        self.assertTrue(torch.allclose(res.jdata, randpts.jdata > randpts_b.jdata))
        self.check_lshape(res, pts_list)

        res2 = randpts_b > randpts_c
        self.assertTrue(torch.allclose(res2.jdata, randpts_b.jdata > randpts_c.jdata))
        self.check_lshape(res2, pts_list)
        fvdb.config.pedantic_error_checking = True
        with self.assertRaises(Exception):
            res = randpts_b > randpts_c
        fvdb.config.pedantic_error_checking = False

        res = randpts > 2
        self.assertTrue(torch.allclose(res.jdata, randpts.jdata > 2))
        self.check_lshape(res, pts_list)

        res = randpts > 3.14
        self.assertTrue(torch.allclose(res.jdata, randpts.jdata > 3.14))
        self.check_lshape(res, pts_list)

        # ----------------
        # Greater or equal
        # ----------------
        res = randpts >= randpts_b
        self.assertTrue(torch.allclose(res.jdata, randpts.jdata >= randpts_b.jdata))
        self.check_lshape(res, pts_list)

        res2 = randpts_b >= randpts_c
        self.assertTrue(torch.allclose(res2.jdata, randpts_b.jdata >= randpts_c.jdata))
        self.check_lshape(res2, pts_list)
        fvdb.config.pedantic_error_checking = True
        with self.assertRaises(Exception):
            res = randpts_b >= randpts_c
        fvdb.config.pedantic_error_checking = False

        res = randpts >= 2
        self.assertTrue(torch.allclose(res.jdata, randpts.jdata >= 2))
        self.check_lshape(res, pts_list)

        res = randpts >= 3.14
        self.assertTrue(torch.allclose(res.jdata, randpts.jdata >= 3.14))
        self.check_lshape(res, pts_list)

        # ------------
        # Less than
        # ------------
        res = randpts < randpts_b
        self.assertTrue(torch.allclose(res.jdata, randpts.jdata < randpts_b.jdata))
        self.check_lshape(res, pts_list)

        res2 = randpts_b < randpts_c
        self.assertTrue(torch.allclose(res2.jdata, randpts_b.jdata < randpts_c.jdata))
        self.check_lshape(res2, pts_list)
        fvdb.config.pedantic_error_checking = True
        with self.assertRaises(Exception):
            res = randpts_b < randpts_c
        fvdb.config.pedantic_error_checking = False

        res = randpts < 2
        self.assertTrue(torch.allclose(res.jdata, randpts.jdata < 2))
        self.check_lshape(res, pts_list)

        res = randpts < 3.14
        self.assertTrue(torch.allclose(res.jdata, randpts.jdata < 3.14))
        self.check_lshape(res, pts_list)

        # ------------------
        # Less than or equal
        # ------------------
        res = randpts <= randpts_b
        self.assertTrue(torch.allclose(res.jdata, randpts.jdata <= randpts_b.jdata))
        self.check_lshape(res, pts_list)

        res2 = randpts_b <= randpts_c
        self.assertTrue(torch.allclose(res2.jdata, randpts_b.jdata <= randpts_c.jdata))
        self.check_lshape(res2, pts_list)
        fvdb.config.pedantic_error_checking = True
        with self.assertRaises(Exception):
            res = randpts_b <= randpts_c
        fvdb.config.pedantic_error_checking = False

        res = randpts <= 2
        self.assertTrue(torch.allclose(res.jdata, randpts.jdata <= 2))
        self.check_lshape(res, pts_list)

        res = randpts <= 3.14
        self.assertTrue(torch.allclose(res.jdata, randpts.jdata <= 3.14))
        self.check_lshape(res, pts_list)

        # ------------
        # Equals
        # ------------
        res = randpts == randpts_b
        self.assertTrue(torch.allclose(res.jdata, randpts.jdata == randpts_b.jdata))
        self.check_lshape(res, pts_list)

        res2 = randpts_b == randpts_c
        self.assertTrue(torch.allclose(res2.jdata, randpts_b.jdata == randpts_c.jdata))
        self.check_lshape(res2, pts_list)
        fvdb.config.pedantic_error_checking = True
        with self.assertRaises(Exception):
            res = randpts_b == randpts_c
        fvdb.config.pedantic_error_checking = False

        res = randpts == 2
        self.assertTrue(torch.allclose(res.jdata, randpts.jdata == 2))
        self.check_lshape(res, pts_list)

        res = randpts == 3.14
        self.assertTrue(torch.allclose(res.jdata, randpts.jdata == 3.14))
        self.check_lshape(res, pts_list)

        # ------------
        # Not equals
        # ------------
        res = randpts != randpts_b
        self.assertTrue(torch.allclose(res.jdata, randpts.jdata != randpts_b.jdata))
        self.check_lshape(res, pts_list)

        res2 = randpts_b != randpts_c
        self.assertTrue(torch.allclose(res2.jdata, randpts_b.jdata != randpts_c.jdata))
        self.check_lshape(res2, pts_list)
        fvdb.config.pedantic_error_checking = True
        with self.assertRaises(Exception):
            res = randpts_b != randpts_c
        fvdb.config.pedantic_error_checking = False

        res = randpts != 2
        self.assertTrue(torch.allclose(res.jdata, randpts.jdata != 2))
        self.check_lshape(res, pts_list)

        res = randpts != 3.14
        self.assertTrue(torch.allclose(res.jdata, randpts.jdata != 3.14))
        self.check_lshape(res, pts_list)

    @expand_tests(all_device_dtype_combos)
    def test_jreshape(self, device, dtype):
        pts_list_a = []
        for _ in range(4):
            pts_list_i = []
            while len(pts_list_i) == 0:
                pts_list_i = [
                    torch.rand(1000 + np.random.randint(10), 3, device=device, dtype=dtype)
                    for _ in range(np.random.randint(3, 7))
                ]
            pts_list_a.append(pts_list_i)
        pts_list_b = [[torch.rand_like(x) + 1e-5 for x in pts_list_i] for pts_list_i in pts_list_a]
        randpts_a = fvdb.JaggedTensor(pts_list_a)
        self.check_lshape(randpts_a, pts_list_a)

        lshape_a = randpts_a.lshape
        assert is_LShapeRank2(lshape_a)
        lshape_b = []
        for l in lshape_a:
            lshape_b.extend(l)
        randpts_c = randpts_a.jreshape(lshape_b)
        self.check_lshape(randpts_c, randpts_c.unbind())
        self.assertEqual(randpts_c.lshape, lshape_b)
        self.assertTrue(torch.all(randpts_c.jdata == randpts_a.jdata))
        randpts_a.jdata += 1.0
        self.assertTrue(torch.all(randpts_c.jdata == randpts_a.jdata))

        lshape_a = randpts_a.lshape
        lshape_b = [lshape_a[i] for i in torch.randperm(len(lshape_a)).tolist()]
        randpts_c = randpts_a.jreshape(lshape_b)
        self.check_lshape(randpts_c, randpts_c.unbind())
        self.assertEqual(randpts_c.lshape, lshape_b)
        self.assertTrue(torch.all(randpts_c.jdata == randpts_a.jdata))

    @expand_tests(all_device_dtype_combos)
    def test_arithmetic_operators_list_of_lists(self, device, dtype):
        pts_list = []
        for _ in range(4):
            pts_list_i = []
            while len(pts_list_i) == 0:
                pts_list_i = [
                    torch.rand(1000 + np.random.randint(10), 3, device=device, dtype=dtype)
                    for _ in range(np.random.randint(3, 7))
                ]
            pts_list.append(pts_list_i)
        pts_list_b = [[torch.rand_like(x) + 1e-5 for x in pts_list_i] for pts_list_i in pts_list]
        randpts = fvdb.JaggedTensor(pts_list)
        randpts_b = fvdb.JaggedTensor(pts_list_b)

        pts_list_c = []
        for l in pts_list:
            pts_list_c.extend(l)
        randpts_c = fvdb.JaggedTensor(pts_list_c)
        self.check_lshape(randpts_c, pts_list_c)
        self.assertTrue(torch.all(randpts_c.joffsets == randpts.joffsets))

        res = -randpts
        self.assertTrue(torch.allclose(res.jdata, -randpts.jdata))
        self.check_lshape(res, pts_list)

        res = randpts + randpts_b
        self.assertTrue(torch.allclose(res.jdata, randpts.jdata + randpts_b.jdata))
        self.check_lshape(res, pts_list)

        res2 = randpts + randpts_c
        self.assertTrue(torch.allclose(res2.jdata, randpts.jdata + randpts_c.jdata))
        self.check_lshape(res2, pts_list)
        fvdb.config.pedantic_error_checking = True
        with self.assertRaises(Exception):
            res2 = randpts + randpts_c
        fvdb.config.pedantic_error_checking = False

        res = randpts + 2
        self.assertTrue(torch.allclose(res.jdata, randpts.jdata + 2))
        self.check_lshape(res, pts_list)

        res = randpts + 3.14
        self.assertTrue(torch.allclose(res.jdata, randpts.jdata + 3.14))
        self.check_lshape(res, pts_list)

        res = randpts - randpts_b
        self.assertTrue(torch.allclose(res.jdata, randpts.jdata - randpts_b.jdata))
        self.check_lshape(res, pts_list)

        res2 = randpts - randpts_c
        self.assertTrue(torch.allclose(res2.jdata, randpts.jdata - randpts_c.jdata))
        self.check_lshape(res2, pts_list)
        fvdb.config.pedantic_error_checking = True
        with self.assertRaises(Exception):
            res2 = randpts - randpts_c
        fvdb.config.pedantic_error_checking = False

        res = randpts - 3
        self.assertTrue(torch.allclose(res.jdata, randpts.jdata - 3))
        self.check_lshape(res, pts_list)

        res = randpts * randpts_b
        self.assertTrue(torch.allclose(res.jdata, randpts.jdata * randpts_b.jdata))
        self.check_lshape(res, pts_list)

        res2 = randpts * randpts_c
        self.assertTrue(torch.allclose(res2.jdata, randpts.jdata * randpts_c.jdata))
        self.check_lshape(res2, pts_list)
        fvdb.config.pedantic_error_checking = True
        with self.assertRaises(Exception):
            res2 = randpts * randpts_c
        fvdb.config.pedantic_error_checking = False

        res = randpts * 4
        self.assertTrue(torch.allclose(res.jdata, randpts.jdata * 4))
        self.check_lshape(res, pts_list)

        res = randpts / randpts_b
        self.assertTrue(torch.allclose(res.jdata, randpts.jdata / randpts_b.jdata))
        self.check_lshape(res, pts_list)

        if dtype not in (
            torch.float16,
            torch.bfloat16,
        ):  # Not stable in reduced precision, but not important for this test
            res2 = randpts / randpts_c
            self.assertTrue(torch.allclose(res2.jdata, randpts.jdata / randpts_c.jdata))
            self.check_lshape(res2, pts_list)
            fvdb.config.pedantic_error_checking = True
            with self.assertRaises(Exception):
                res2 = randpts / randpts_c
            fvdb.config.pedantic_error_checking = False

        res = randpts / 5
        self.assertTrue(torch.allclose(res.jdata, randpts.jdata / 5))
        self.check_lshape(res, pts_list)

        res = randpts // randpts_b
        self.assertTrue(torch.allclose(res.jdata, randpts.jdata // randpts_b.jdata))
        self.check_lshape(res, pts_list)

        if dtype not in (
            torch.float16,
            torch.bfloat16,
        ):  # Not stable in reduced precision, but not important for this test
            res2 = randpts // randpts_c
            self.assertTrue(torch.allclose(res2.jdata, randpts.jdata // randpts_c.jdata))
            self.check_lshape(res2, pts_list)
            fvdb.config.pedantic_error_checking = True
            with self.assertRaises(Exception):
                res2 = randpts // randpts_c
            fvdb.config.pedantic_error_checking = False

        res = randpts // 6
        self.assertTrue(torch.allclose(res.jdata, randpts.jdata // 6))
        self.check_lshape(res, pts_list)

        res = randpts % randpts_b
        self.assertTrue(torch.allclose(res.jdata, randpts.jdata % randpts_b.jdata))
        self.check_lshape(res, pts_list)

        res = randpts % 5
        self.assertTrue(torch.allclose(res.jdata, randpts.jdata % 5))
        self.check_lshape(res, pts_list)

        res = randpts > randpts_b
        self.assertTrue(torch.all(res.jdata == (randpts.jdata > randpts_b.jdata)))
        self.check_lshape(res, pts_list)

        res2 = randpts > randpts_c
        self.assertTrue(torch.allclose(res2.jdata, randpts.jdata > randpts_c.jdata))
        self.check_lshape(res2, pts_list)
        fvdb.config.pedantic_error_checking = True
        with self.assertRaises(Exception):
            res2 = randpts > randpts_c
        fvdb.config.pedantic_error_checking = False

        res = randpts >= randpts_b
        self.assertTrue(torch.all(res.jdata == (randpts.jdata >= randpts_b.jdata)))
        self.check_lshape(res, pts_list)

        res2 = randpts >= randpts_c
        self.assertTrue(torch.allclose(res2.jdata, randpts.jdata >= randpts_c.jdata))
        self.check_lshape(res2, pts_list)
        fvdb.config.pedantic_error_checking = True
        with self.assertRaises(Exception):
            res2 = randpts >= randpts_c
        fvdb.config.pedantic_error_checking = False

        res = randpts < randpts_b
        self.assertTrue(torch.all(res.jdata == (randpts.jdata < randpts_b.jdata)))
        self.check_lshape(res, pts_list)

        res2 = randpts < randpts_c
        self.assertTrue(torch.allclose(res2.jdata, randpts.jdata < randpts_c.jdata))
        self.check_lshape(res2, pts_list)
        fvdb.config.pedantic_error_checking = True
        with self.assertRaises(Exception):
            res2 = randpts < randpts_c
        fvdb.config.pedantic_error_checking = False

        res = randpts <= randpts_b
        self.assertTrue(torch.all(res.jdata == (randpts.jdata <= randpts_b.jdata)))
        self.check_lshape(res, pts_list)

        res2 = randpts <= randpts_c
        self.assertTrue(torch.allclose(res2.jdata, randpts.jdata <= randpts_c.jdata))
        self.check_lshape(res2, pts_list)
        fvdb.config.pedantic_error_checking = True
        with self.assertRaises(Exception):
            res2 = randpts <= randpts_c
        fvdb.config.pedantic_error_checking = False

        res = randpts == randpts_b
        self.assertTrue(torch.all(res.jdata == (randpts.jdata == randpts_b.jdata)))
        self.check_lshape(res, pts_list)

        res2 = randpts == randpts_c
        self.assertTrue(torch.allclose(res2.jdata, randpts.jdata == randpts_c.jdata))
        self.check_lshape(res2, pts_list)
        fvdb.config.pedantic_error_checking = True
        with self.assertRaises(Exception):
            res2 = randpts == randpts_c
        fvdb.config.pedantic_error_checking = False

        res = randpts != randpts_b
        self.assertTrue(torch.all(res.jdata == (randpts.jdata != randpts_b.jdata)))
        self.check_lshape(res, pts_list)

        res2 = randpts != randpts_c
        self.assertTrue(torch.allclose(res2.jdata, randpts.jdata != randpts_c.jdata))
        self.check_lshape(res2, pts_list)
        fvdb.config.pedantic_error_checking = True
        with self.assertRaises(Exception):
            res2 = randpts != randpts_c
        fvdb.config.pedantic_error_checking = False

        for i, rpi in enumerate(randpts):
            for j, _ in enumerate(rpi):
                self.assertTrue(torch.allclose((randpts + randpts_b)[i][j].jdata, pts_list[i][j] + pts_list_b[i][j]))
                self.assertTrue(torch.allclose((randpts + 2)[i][j].jdata, pts_list[i][j] + 2))
                self.assertTrue(torch.allclose((randpts + 3.14)[i][j].jdata, pts_list[i][j] + 3.14))

                self.assertTrue(torch.allclose((randpts - randpts_b)[i][j].jdata, pts_list[i][j] - pts_list_b[i][j]))
                self.assertTrue(torch.allclose((randpts - 2)[i][j].jdata, pts_list[i][j] - 2))
                self.assertTrue(torch.allclose((randpts - 3.14)[i][j].jdata, pts_list[i][j] - 3.14))

                self.assertTrue(torch.allclose((randpts * randpts_b)[i][j].jdata, pts_list[i][j] * pts_list_b[i][j]))
                self.assertTrue(torch.allclose((randpts * 2)[i][j].jdata, pts_list[i][j] * 2))
                self.assertTrue(torch.allclose((randpts * 3.14)[i][j].jdata, pts_list[i][j] * 3.14))

                self.assertTrue(torch.allclose((randpts / randpts_b)[i][j].jdata, pts_list[i][j] / pts_list_b[i][j]))
                self.assertTrue(torch.allclose((randpts / 2)[i][j].jdata, pts_list[i][j] / 2))
                self.assertTrue(torch.allclose((randpts / 3.14)[i][j].jdata, pts_list[i][j] / 3.14))

                self.assertTrue(torch.allclose((randpts // randpts_b)[i][j].jdata, pts_list[i][j] // pts_list_b[i][j]))
                self.assertTrue(torch.allclose((randpts // 2)[i][j].jdata, pts_list[i][j] // 2))
                self.assertTrue(torch.allclose((randpts // 3.14)[i][j].jdata, pts_list[i][j] // 3.14))

                self.assertTrue(torch.allclose((randpts % randpts_b)[i][j].jdata, pts_list[i][j] % pts_list_b[i][j]))
                self.assertTrue(torch.allclose((randpts % 2)[i][j].jdata, pts_list[i][j] % 2))
                self.assertTrue(torch.allclose((randpts % 3.14)[i][j].jdata, pts_list[i][j] % 3.14))

                self.assertTrue(torch.allclose((randpts > randpts_b)[i][j].jdata, pts_list[i][j] > pts_list_b[i][j]))
                self.assertTrue(torch.allclose((randpts > 2)[i][j].jdata, pts_list[i][j] > 2))
                self.assertTrue(torch.allclose((randpts > 3.14)[i][j].jdata, pts_list[i][j] > 3.14))

                self.assertTrue(torch.allclose((randpts >= randpts_b)[i][j].jdata, pts_list[i][j] >= pts_list_b[i][j]))
                self.assertTrue(torch.allclose((randpts >= 2)[i][j].jdata, pts_list[i][j] >= 2))
                self.assertTrue(torch.allclose((randpts >= 3.14)[i][j].jdata, pts_list[i][j] >= 3.14))

                self.assertTrue(torch.allclose((randpts < randpts_b)[i][j].jdata, pts_list[i][j] < pts_list_b[i][j]))
                self.assertTrue(torch.allclose((randpts < 2)[i][j].jdata, pts_list[i][j] < 2))
                self.assertTrue(torch.allclose((randpts < 3.14)[i][j].jdata, pts_list[i][j] < 3.14))

                self.assertTrue(torch.allclose((randpts <= randpts_b)[i][j].jdata, pts_list[i][j] <= pts_list_b[i][j]))
                self.assertTrue(torch.allclose((randpts <= 2)[i][j].jdata, pts_list[i][j] <= 2))
                self.assertTrue(torch.allclose((randpts <= 3.14)[i][j].jdata, pts_list[i][j] <= 3.14))

                self.assertTrue(torch.allclose((randpts == randpts_b)[i][j].jdata, pts_list[i][j] == pts_list_b[i][j]))
                self.assertTrue(torch.allclose((randpts == 2)[i][j].jdata, pts_list[i][j] == 2))
                self.assertTrue(torch.allclose((randpts == 3.14)[i][j].jdata, pts_list[i][j] == 3.14))

                self.assertTrue(torch.allclose((randpts != randpts_b)[i][j].jdata, pts_list[i][j] != pts_list_b[i][j]))
                self.assertTrue(torch.allclose((randpts != 2)[i][j].jdata, pts_list[i][j] != 2))
                self.assertTrue(torch.allclose((randpts != 3.14)[i][j].jdata, pts_list[i][j] != 3.14))

    @expand_tests(all_device_dtype_combos)
    def test_to_devices(self, device, dtype):
        create_device = "cpu" if device == "cuda" else "cuda"
        pts_list = [torch.rand(1000 + np.random.randint(10), 3, device=create_device, dtype=dtype) for _ in range(17)]
        randpts = fvdb.JaggedTensor(pts_list)
        self.check_lshape(randpts, pts_list)
        self.assertTrue(randpts.to(device).device, device)
        self.check_lshape(randpts.to(device), pts_list)

        self.assertTrue(randpts.to(randpts.device).device, randpts.device)
        self.check_lshape(randpts.to(randpts.device), pts_list)

    @expand_tests(all_device_dtype_combos)
    def test_batch_size_one(self, device, dtype):
        # Check for issue #181 fixes
        jlist = [torch.Tensor([1.0, 2.0, 3.0]).to(device=device, dtype=dtype)]
        jt = fvdb.JaggedTensor(jlist)
        self.check_lshape(jt, jlist)
        jt = jt.jagged_like(jt.jdata)
        self.check_lshape(jt, jlist)
        self.assertEqual(jt.joffsets.shape, torch.Size([2]))

    @expand_tests(all_device_dtype_combos)
    @probabilistic_test(
        iterations=20,
        pass_percentage=80,
        conditional_args=[
            ["cuda"],
            [torch.float16, torch.bfloat16, torch.float32],
        ],
    )
    def test_jsum(self, device, dtype):
        torch.random.manual_seed(111)
        np.random.seed(111)
        if dtype == torch.bfloat16:
            min_num = 50
        elif dtype == torch.float16:
            min_num = 100
        else:
            min_num = 1000
        data_list = []
        for _ in range(10):
            datum = torch.randn(min_num + np.random.randint(10), 3, 4, device=device, dtype=dtype)
            data_list.append(datum)

        for dim in [-2, -1, 0, 1, 2]:
            keepdim = np.random.rand() > 0.5
            jt = fvdb.JaggedTensor(data_list)
            self.check_lshape(jt, data_list)

            jt.requires_grad_(True)
            sum_res = jt.jsum(dim=dim, keepdim=keepdim)
            sum_res_ours = sum_res.jdata
            sum_list = [l.sum(dim=dim, keepdim=True if dim == 0 else keepdim) for l in data_list]
            self.check_lshape(sum_res, sum_list)

            grad_out = torch.rand_like(sum_res_ours)
            # (sum_res_ours * grad_out).sum().backward()
            sum_res_ours.backward(grad_out)
            assert jt.jdata.grad is not None
            grad_ours = jt.jdata.grad.clone()

            jt.jdata.grad = None
            if dim == 0:
                sum_res_ptscatter = _scatter_reduce_ref(jt.jdata, jt.jidx.long(), len(jt), "sum")
            else:
                sum_res_ptscatter = jt.jdata.sum(dim=dim, keepdim=keepdim)
            # (sum_res_ptscatter * grad_out).sum().backward()
            sum_res_ptscatter.backward(grad_out)
            assert jt.jdata.grad is not None
            grad_ptscatter = jt.jdata.grad.clone()

            tol = {}
            if dtype == torch.bfloat16:
                tol["rtol"] = 2e-1
                tol["atol"] = 2e-1
            elif dtype == torch.float16:
                tol["rtol"] = 1e-1
                tol["atol"] = 1e-1
            elif dtype == torch.float32:
                tol["rtol"] = 1e-4
                tol["atol"] = 1e-5
            _ = torch.where(~torch.isclose(sum_res_ours, sum_res_ptscatter, **tol))
            self.assertTrue(torch.allclose(sum_res_ours, sum_res_ptscatter, **tol))
            self.assertTrue(torch.allclose(grad_ours, grad_ptscatter, **tol))

        with self.assertRaises(IndexError):
            sum_res_ours = jt.jsum(dim=-3)
        with self.assertRaises(IndexError):
            sum_res_ours = jt.jsum(dim=3)
        with self.assertRaises(IndexError):
            sum_res_ours = jt.jsum(dim=-4)
        with self.assertRaises(IndexError):
            sum_res_ours = jt.jsum(dim=4)

    @expand_tests(all_device_dtype_combos)
    def test_jmin(self, device, dtype):
        if dtype in (torch.float16, torch.bfloat16):
            min_num = 100
        else:
            min_num = 1000
        data_list = []
        for _ in range(10):
            datum = torch.randn(min_num + np.random.randint(10), 3, 4, device=device, dtype=dtype)
            data_list.append(datum)

        for dim in [-2, -1, 0, 1, 2]:
            keepdim = np.random.rand() > 0.5
            jt = fvdb.JaggedTensor(data_list)
            jt.requires_grad_(True)

            jt.jdata.grad = None
            min_res_ours, min_idx_ours = jt.jmin(dim=dim, keepdim=keepdim)
            min_list = [l.min(dim=dim, keepdim=True if dim == 0 else keepdim)[0] for l in data_list]
            self.check_lshape(min_res_ours, min_list)
            if dim == 0:
                for k, dl in enumerate(data_list):
                    idx_k = min_idx_ours[k].jdata.squeeze(0)
                    val_k = min_res_ours[k].jdata.squeeze(0)
                    gathered = dl.gather(0, idx_k.unsqueeze(0)).squeeze(0)
                    self.assertTrue(torch.equal(gathered, val_k), "argmin index does not point to min value")
            min_res_ours = min_res_ours.jdata
            grad_out = torch.rand_like(min_res_ours)
            min_res_ours.backward(grad_out)
            assert jt.jdata.grad is not None
            grad_ours = jt.jdata.grad.clone()

            jt.jdata.grad = None
            min_res_ptscatter = None

            if dim == 0:
                min_res_ptscatter = _scatter_reduce_ref(jt.jdata, jt.jidx.long(), len(jt), "amin")
            else:
                min_res_ptscatter = torch.min(jt.jdata, dim=dim, keepdim=keepdim)[0]
            min_res_ptscatter.backward(grad_out)
            assert jt.jdata.grad is not None
            grad_ptscatter = jt.jdata.grad.clone()

            self.assertTrue(torch.allclose(min_res_ours, min_res_ptscatter))
            # In the case of multiple identical minima, we may backprop through different values.
            # Compare the sorted non-zero gradient elements.
            if not torch.allclose(grad_ours, grad_ptscatter):
                zgours = torch.sort(grad_ours[grad_ours != 0.0])[0]
                zgcmp = torch.sort(grad_ptscatter[grad_ptscatter != 0.0])[0]
                self.assertEqual(zgours.shape, zgcmp.shape, "gradient non-zero element count mismatch")
                self.assertTrue(torch.allclose(zgours, zgcmp))

        with self.assertRaises(IndexError):
            _ = jt.jmin(dim=-3)
        with self.assertRaises(IndexError):
            _ = jt.jmin(dim=3)
        with self.assertRaises(IndexError):
            _ = jt.jmin(dim=-4)
        with self.assertRaises(IndexError):
            _ = jt.jmin(dim=4)

    @expand_tests(all_device_dtype_combos)
    def test_jmax(self, device, dtype):
        if dtype in (torch.float16, torch.bfloat16):
            min_num = 100
        else:
            min_num = 1000
        data_list = []
        for _ in range(10):
            datum = torch.randn(min_num + np.random.randint(10), 3, 4, device=device, dtype=dtype)
            data_list.append(datum)

        for dim in [-2, -1, 0, 1, 2]:
            keepdim = np.random.rand() > 0.5
            jt = fvdb.JaggedTensor(data_list)
            jt.requires_grad_(True)

            jt.jdata.grad = None
            max_res_ours, max_idx_ours = jt.jmax(dim=dim, keepdim=keepdim)
            max_list = [l.max(dim=dim, keepdim=True if dim == 0 else keepdim)[0] for l in data_list]
            self.check_lshape(max_res_ours, max_list)
            if dim == 0:
                for k, dl in enumerate(data_list):
                    idx_k = max_idx_ours[k].jdata.squeeze(0)
                    val_k = max_res_ours[k].jdata.squeeze(0)
                    gathered = dl.gather(0, idx_k.unsqueeze(0)).squeeze(0)
                    self.assertTrue(torch.equal(gathered, val_k), "argmax index does not point to max value")
            max_res_ours = max_res_ours.jdata

            grad_out = torch.rand_like(max_res_ours)
            max_res_ours.backward(grad_out)
            assert jt.jdata.grad is not None
            grad_ours = jt.jdata.grad.clone()

            jt.jdata.grad = None
            if dim == 0:
                max_res_ptscatter = _scatter_reduce_ref(jt.jdata, jt.jidx.long(), len(jt), "amax")
            else:
                max_res_ptscatter = torch.max(jt.jdata, dim=dim, keepdim=keepdim)[0]
            max_res_ptscatter.backward(grad_out)
            assert jt.jdata.grad is not None
            grad_ptscatter = jt.jdata.grad.clone()

            self.assertTrue(torch.allclose(max_res_ours, max_res_ptscatter))
            if not torch.allclose(grad_ours, grad_ptscatter):
                zgours = torch.sort(grad_ours[grad_ours != 0.0])[0]
                zgcmp = torch.sort(grad_ptscatter[grad_ptscatter != 0.0])[0]
                self.assertEqual(zgours.shape, zgcmp.shape, "gradient non-zero element count mismatch")
                self.assertTrue(torch.allclose(zgours, zgcmp))
        with self.assertRaises(IndexError):
            _ = jt.jmax(dim=-3)
        with self.assertRaises(IndexError):
            _ = jt.jmax(dim=3)
        with self.assertRaises(IndexError):
            _ = jt.jmax(dim=-4)
        with self.assertRaises(IndexError):
            _ = jt.jmax(dim=4)

    @expand_tests(all_device_dtype_combos)
    def test_jmin_list_of_lists(self, device, dtype):
        if dtype in (torch.float16, torch.bfloat16):
            min_num = 100
        else:
            min_num = 1000
        data_list = []
        count = 0
        for b in range(10):
            data_list.append([])
            num_inner_lists_i = np.random.randint(3, 7)
            for _ in range(num_inner_lists_i):
                datum = torch.randn(min_num + np.random.randint(10), 3, 4, device=device, dtype=dtype)
                data_list[-1].append(datum)
                count += 1
        jt = fvdb.JaggedTensor(data_list)
        jt.requires_grad_(True)

        jt.jdata.grad = None
        min_val_ours, min_idx_ours = jt.jmin()
        min_list = [[l.min().unsqueeze(0) for l in dl] for dl in data_list]
        self.check_lshape(min_val_ours, min_list)
        index_mismatch = False
        catted_min_idx = []
        for i, mvoi in enumerate(min_val_ours):
            for j, mvoij in enumerate(mvoi):
                min_res_i, min_idx_i = data_list[i][j].min(0)
                self.assertTrue(torch.all(mvoij.jdata.squeeze() == min_res_i.squeeze()))
                self.assertTrue(torch.all(min_idx_ours.jdata >= 0), str(min_idx_ours.jdata.min()))
                catted_min_idx.append(min_idx_i)
                if not torch.all(min_idx_ours[i][j].jdata == min_idx_i).item():
                    index_mismatch = True
                    assert len(min_idx_i.shape) == 2
                    # This is a bit of kludge but sometimes the indices mismatch if there are multiple maximum values.
                    # So we check that when this happens that the indices are still validly referring to the minimum
                    # values in the tensor.
                    for a in range(min_idx_i.shape[0]):
                        for b in range(min_idx_i.shape[1]):
                            if min_idx_ours[i][j].jdata[0][a][b] != min_idx_i[a][b]:
                                idx_ours = min_idx_ours[i][j].jdata[0][a][b].item()
                                idx_i = min_idx_i[a][b].item()
                                self.assertEqual(jt[i][j].jdata[idx_i, a, b], data_list[i][j][idx_i, a, b])
                                self.assertEqual(jt[i][j].jdata[idx_ours, a, b], data_list[i][j][idx_ours, a, b])  # type: ignore
                                self.assertEqual(jt[i][j].jdata[idx_i, a, b], data_list[i][j][idx_ours, a, b])
                                self.assertEqual(jt[i][j].jdata[idx_ours, a, b], data_list[i][j][idx_i, a, b])  # type: ignore
                else:
                    self.assertTrue(
                        torch.all(min_idx_ours[i][j].jdata == min_idx_i).item(),
                        str(min_idx_ours[i][j].jdata) + " vs " + str(min_idx_i),
                    )
        catted_min_idx = torch.stack(catted_min_idx, dim=0)

        min_res_jdata = min_val_ours.jdata
        grad_out = torch.rand_like(min_res_jdata)
        min_res_jdata.backward(grad_out)
        assert jt.jdata.grad is not None
        grad_ours = jt.jdata.grad.clone()

        jt.jdata.grad = None
        min_res_ptscatter = _scatter_reduce_ref(jt.jdata, jt.jidx.long(), jt.num_tensors, "amin")
        min_res_ptscatter.backward(grad_out)
        assert jt.jdata.grad is not None
        grad_ptscatter = jt.jdata.grad.clone()

        self.assertTrue(torch.allclose(min_res_jdata, min_res_ptscatter))
        if not index_mismatch:
            zgours = torch.sort(grad_ours[grad_ours != 0.0])[0]
            zgcmp = torch.sort(grad_ptscatter[grad_ptscatter != 0.0])[0]
            if zgours.shape == zgcmp.shape:
                self.assertTrue(torch.allclose(zgours, zgcmp))
                self.assertTrue(
                    torch.allclose(grad_ours, grad_ptscatter),
                    str((grad_ours[grad_ours != 0] - grad_ptscatter[grad_ptscatter != 0]).max()),
                )
        else:
            zgours = torch.sort(grad_ours[grad_ours != 0.0])[0]
            zgcmp = torch.sort(grad_ptscatter[grad_ptscatter != 0.0])[0]
            if zgours.shape == zgcmp.shape:
                self.assertTrue(torch.allclose(zgours, zgcmp))

    @expand_tests(all_device_dtype_combos)
    def test_jmax_list_of_lists(self, device, dtype):
        if dtype in (torch.float16, torch.bfloat16):
            min_num = 100
        else:
            min_num = 1000
        data_list = []
        count = 0
        for b in range(10):
            data_list.append([])
            num_inner_lists_i = np.random.randint(3, 7)
            for _ in range(num_inner_lists_i):
                datum = torch.randn(min_num + np.random.randint(10), 3, 4, device=device, dtype=dtype)
                data_list[-1].append(datum)
                count += 1
        jt = fvdb.JaggedTensor(data_list)
        jt.requires_grad_(True)
        jt.jdata.grad = None
        max_val_ours, max_idx_ours = jt.jmax()
        max_list = [[l.max().unsqueeze(0) for l in dl] for dl in data_list]
        self.check_lshape(max_val_ours, max_list)
        index_mismatch = False
        for i, mvoi in enumerate(max_val_ours):
            for j, mvoij in enumerate(mvoi):
                max_res_i, max_idx_i = data_list[i][j].max(0)
                self.assertTrue(torch.allclose(mvoij.jdata, max_res_i))
                if not torch.all(max_idx_ours[i][j].jdata == max_idx_i).item():
                    index_mismatch = True
                    assert len(max_idx_i.shape) == 2
                    # This is a bit of kludge but sometimes the indices mismatch if there are multiple maximum values.
                    # So we check that when this happens that the indices are still validly referring to the maximum
                    # values in the tensor.
                    for a in range(max_idx_i.shape[0]):
                        for b in range(max_idx_i.shape[1]):
                            if max_idx_ours[i][j].jdata[0][a][b] != max_idx_i[a][b]:
                                idx_ours = max_idx_ours[i][j].jdata[0][a][b].item()
                                idx_i = max_idx_i[a][b].item()
                                self.assertEqual(jt[i][j].jdata[idx_i, a, b], data_list[i][j][idx_i, a, b])
                                self.assertEqual(jt[i][j].jdata[idx_ours, a, b], data_list[i][j][idx_ours, a, b])  # type: ignore
                                self.assertEqual(jt[i][j].jdata[idx_i, a, b], data_list[i][j][idx_ours, a, b])
                                self.assertEqual(jt[i][j].jdata[idx_ours, a, b], data_list[i][j][idx_i, a, b])  # type: ignore
                else:
                    self.assertTrue(
                        torch.all(max_idx_ours[i][j].jdata == max_idx_i).item(),
                        str(max_idx_ours[i][j].jdata) + " vs " + str(max_idx_i),
                    )

        max_res_jdata = max_val_ours.jdata
        grad_out = torch.rand_like(max_res_jdata)
        max_res_jdata.backward(grad_out)
        assert jt.jdata.grad is not None
        grad_ours = jt.jdata.grad.clone()

        jt.jdata.grad = None
        max_res_ptscatter = _scatter_reduce_ref(jt.jdata, jt.jidx.long(), jt.num_tensors, "amax")
        max_res_ptscatter.backward(grad_out)
        assert jt.jdata.grad is not None
        grad_ptscatter = jt.jdata.grad.clone()

        self.assertTrue(torch.allclose(max_res_jdata, max_res_ptscatter))
        if not index_mismatch:
            self.assertTrue(torch.allclose(grad_ours, grad_ptscatter))
        else:
            zgours = torch.sort(grad_ours[grad_ours != 0.0])[0]
            zgcmp = torch.sort(grad_ptscatter[grad_ptscatter != 0.0])[0]
            if zgours.shape == zgcmp.shape:
                self.assertTrue(torch.allclose(zgours, zgcmp))

    @expand_tests(all_device_dtype_combos)
    @probabilistic_test(
        iterations=20,
        pass_percentage=80,
        conditional_args=[
            ["cuda"],
            [torch.float16, torch.bfloat16, torch.float32],
        ],
    )
    def test_jsum_list_of_lists(self, device, dtype):
        torch.random.manual_seed(111)
        np.random.seed(111)
        tol = {}
        if dtype == torch.bfloat16:
            tol["rtol"] = 2e-1
            tol["atol"] = 2e-1
        elif dtype == torch.float16:
            tol["rtol"] = 1e-1
            tol["atol"] = 1e-1
        elif dtype == torch.float32:
            tol["rtol"] = 1e-3
            tol["atol"] = 1e-4

        if dtype == torch.bfloat16:
            min_num = 50
        elif dtype == torch.float16:
            min_num = 100
        else:
            min_num = 1000
        data_list = []
        count = 0
        for _ in range(10):
            data_list.append([])
            num_inner_lists_i = np.random.randint(3, 7)
            for _ in range(num_inner_lists_i):
                datum = torch.randn(min_num + np.random.randint(10), 3, 4, device=device, dtype=dtype)
                data_list[-1].append(datum)
                count += 1
        jt = fvdb.JaggedTensor(data_list)
        jt.requires_grad_(True)

        sum_ours = jt.jsum()
        sum_list = [[l.sum().unsqueeze(0) for l in dl] for dl in data_list]
        self.check_lshape(sum_ours, sum_list)
        for i, soi in enumerate(sum_ours):
            for j, soij in enumerate(soi):
                self.assertTrue(
                    torch.allclose(soij.jdata, data_list[i][j].sum(0), **tol),
                    str(soij.jdata) + " vs " + str(data_list[i][j].sum(0)),
                )

        sum_ours_jdata = jt.jsum().jdata
        grad_out = torch.rand_like(sum_ours_jdata)
        # (sum_ours_jdata * grad_out).sum().backward()
        sum_ours_jdata.backward(grad_out)
        assert jt.jdata.grad is not None
        grad_ours = jt.jdata.grad.clone()

        jt.jdata.grad = None
        sum_res_ptscatter = _scatter_reduce_ref(jt.jdata, jt.jidx.long(), jt.num_tensors, "sum")
        # (sum_res_ptscatter * grad_out).sum().backward()
        sum_res_ptscatter.backward(grad_out)
        assert jt.jdata.grad is not None
        grad_ptscatter = jt.jdata.grad.clone()

        _ = torch.where(~torch.isclose(sum_ours_jdata, sum_res_ptscatter, **tol))
        self.assertTrue(torch.allclose(sum_ours_jdata, sum_res_ptscatter, **tol))
        self.assertTrue(torch.allclose(grad_ours, grad_ptscatter, **tol))

    @parameterized.expand([("cpu",), ("cuda",)])
    def test_reduce_single_tensor(self, device):
        """jsum/jmin/jmax on a single-tensor JaggedTensor (mBatchIdx.size(0)==0 fallback)."""
        data = torch.randn(20, 3, 4, device=device, dtype=torch.float32, requires_grad=True)
        jt = fvdb.JaggedTensor([data])
        self.assertEqual(jt.num_tensors, 1)

        # jsum
        s = jt.jsum(dim=0)
        expected_sum = data.sum(0).unsqueeze(0)
        self.assertTrue(torch.allclose(s.jdata, expected_sum))

        grad_out = torch.rand_like(s.jdata)
        s.jdata.backward(grad_out)
        assert jt.jdata.grad is not None
        grad_sum = jt.jdata.grad.clone()
        data_ref = data.clone().detach().requires_grad_(True)
        data_ref.sum(0).unsqueeze(0).backward(grad_out)
        assert data_ref.grad is not None
        self.assertTrue(torch.allclose(grad_sum, data_ref.grad))

        # jmin
        jt2 = fvdb.JaggedTensor([data.detach().clone().requires_grad_(True)])
        min_vals, min_idxs = jt2.jmin(dim=0)
        expected_min_vals, expected_min_idxs = data.detach().min(0)
        self.assertTrue(torch.allclose(min_vals.jdata, expected_min_vals.unsqueeze(0)))
        self.assertTrue(torch.equal(min_idxs.jdata, expected_min_idxs.unsqueeze(0)))

        # jmax
        jt3 = fvdb.JaggedTensor([data.detach().clone().requires_grad_(True)])
        max_vals, max_idxs = jt3.jmax(dim=0)
        expected_max_vals, expected_max_idxs = data.detach().max(0)
        self.assertTrue(torch.allclose(max_vals.jdata, expected_max_vals.unsqueeze(0)))
        self.assertTrue(torch.equal(max_idxs.jdata, expected_max_idxs.unsqueeze(0)))

    @parameterized.expand([("cpu",), ("cuda",)])
    def test_reduce_1d_data(self, device):
        """jsum/jmin/jmax with 1-D jdata (scalar elements, no trailing dims)."""
        data_list = [torch.randn(n, device=device, dtype=torch.float32) for n in [10, 15, 5]]
        jt = fvdb.JaggedTensor(data_list)
        jt.requires_grad_(True)

        # jsum dim=0
        s = jt.jsum(dim=0)
        ref = _scatter_reduce_ref(jt.jdata, jt.jidx.long(), len(jt), "sum")
        self.assertTrue(torch.allclose(s.jdata, ref))

        # jmin dim=0
        min_vals, min_idxs = jt.jmin(dim=0)
        ref_min = _scatter_reduce_ref(jt.jdata, jt.jidx.long(), len(jt), "amin")
        self.assertTrue(torch.allclose(min_vals.jdata, ref_min))
        for k, dl in enumerate(data_list):
            idx_k = min_idxs[k].jdata.squeeze(0)
            val_k = min_vals[k].jdata.squeeze(0)
            self.assertEqual(dl[idx_k], val_k)

        # jmax dim=0
        max_vals, max_idxs = jt.jmax(dim=0)
        ref_max = _scatter_reduce_ref(jt.jdata, jt.jidx.long(), len(jt), "amax")
        self.assertTrue(torch.allclose(max_vals.jdata, ref_max))
        for k, dl in enumerate(data_list):
            idx_k = max_idxs[k].jdata.squeeze(0)
            val_k = max_vals[k].jdata.squeeze(0)
            self.assertEqual(dl[idx_k], val_k)

    @parameterized.expand([("cpu",), ("cuda",)])
    def test_reduce_empty_groups(self, device):
        """jsum/jmin/jmax with some zero-length groups."""
        d0 = torch.randn(5, 3, device=device, dtype=torch.float32)
        d1 = torch.randn(0, 3, device=device, dtype=torch.float32)
        d2 = torch.randn(8, 3, device=device, dtype=torch.float32)
        data_list = [d0, d1, d2]
        jt = fvdb.JaggedTensor(data_list)

        # jsum -- empty group should produce 0
        s = jt.jsum(dim=0)
        ref = _scatter_reduce_ref(jt.jdata, jt.jidx.long(), len(jt), "sum")
        self.assertTrue(torch.allclose(s.jdata, ref))
        self.assertTrue(torch.all(s[1].jdata == 0))

        # jmin -- empty group: value should be 0, index should be -1
        min_vals, min_idxs = jt.jmin(dim=0)
        ref_min = _scatter_reduce_ref(jt.jdata, jt.jidx.long(), len(jt), "amin")
        ref_min[1] = 0  # empty group zeroed
        self.assertTrue(torch.allclose(min_vals.jdata, ref_min))
        self.assertTrue(torch.all(min_vals[1].jdata == 0))
        self.assertTrue(torch.all(min_idxs[1].jdata == -1))

        # jmax -- empty group: value should be 0, index should be -1
        max_vals, max_idxs = jt.jmax(dim=0)
        ref_max = _scatter_reduce_ref(jt.jdata, jt.jidx.long(), len(jt), "amax")
        ref_max[1] = 0  # empty group zeroed
        self.assertTrue(torch.allclose(max_vals.jdata, ref_max))
        self.assertTrue(torch.all(max_vals[1].jdata == 0))
        self.assertTrue(torch.all(max_idxs[1].jdata == -1))

    @parameterized.expand([("cpu", torch.int32), ("cpu", torch.int64), ("cuda", torch.int32), ("cuda", torch.int64)])
    def test_jmin_jmax_integral_dtypes(self, device, dtype):
        """jmin/jmax with integral dtypes and the scatter_reduce dim=0 path."""
        data_list = [torch.randint(-100, 100, (n, 3), device=device, dtype=dtype) for n in [10, 15, 5]]
        jt = fvdb.JaggedTensor(data_list)

        min_vals, min_idxs = jt.jmin(dim=0)
        max_vals, max_idxs = jt.jmax(dim=0)

        for k, dl in enumerate(data_list):
            expected_min, expected_min_idx = dl.min(dim=0)
            expected_max, expected_max_idx = dl.max(dim=0)
            self.assertTrue(torch.equal(min_vals[k].jdata.squeeze(0), expected_min))
            self.assertTrue(torch.equal(max_vals[k].jdata.squeeze(0), expected_max))

    @parameterized.expand([("cpu", torch.int32), ("cpu", torch.int64), ("cuda", torch.int32), ("cuda", torch.int64)])
    def test_reduce_empty_groups_integral(self, device, dtype):
        """jmin/jmax with empty groups and integral dtypes."""
        d0 = torch.randint(-50, 50, (5, 3), device=device, dtype=dtype)
        d1 = torch.empty(0, 3, device=device, dtype=dtype)
        d2 = torch.randint(-50, 50, (8, 3), device=device, dtype=dtype)
        jt = fvdb.JaggedTensor([d0, d1, d2])

        min_vals, min_idxs = jt.jmin(dim=0)
        self.assertTrue(torch.all(min_vals[1].jdata == 0))
        self.assertTrue(torch.all(min_idxs[1].jdata == -1))
        self.assertTrue(torch.equal(min_vals[0].jdata.squeeze(0), d0.min(dim=0)[0]))
        self.assertTrue(torch.equal(min_vals[2].jdata.squeeze(0), d2.min(dim=0)[0]))

        max_vals, max_idxs = jt.jmax(dim=0)
        self.assertTrue(torch.all(max_vals[1].jdata == 0))
        self.assertTrue(torch.all(max_idxs[1].jdata == -1))
        self.assertTrue(torch.equal(max_vals[0].jdata.squeeze(0), d0.max(dim=0)[0]))
        self.assertTrue(torch.equal(max_vals[2].jdata.squeeze(0), d2.max(dim=0)[0]))

    @parameterized.expand([("cpu",), ("cuda",)])
    def test_jmin_jmax_preserves_inf(self, device):
        """Legitimate inf values in inputs should be preserved, not masked to zero."""
        d0 = torch.tensor([[1.0, float("inf"), -1.0], [2.0, 3.0, float("-inf")]], device=device)
        d1 = torch.tensor([[float("inf"), 0.0, 5.0]], device=device)
        jt = fvdb.JaggedTensor([d0, d1])

        min_vals, _ = jt.jmin(dim=0)
        max_vals, _ = jt.jmax(dim=0)

        self.assertTrue(torch.equal(min_vals[0].jdata.squeeze(0), d0.min(dim=0)[0]))
        self.assertTrue(torch.equal(max_vals[0].jdata.squeeze(0), d0.max(dim=0)[0]))
        self.assertTrue(torch.equal(min_vals[1].jdata.squeeze(0), d1.min(dim=0)[0]))
        self.assertTrue(torch.equal(max_vals[1].jdata.squeeze(0), d1.max(dim=0)[0]))

    @parameterized.expand([("cpu",), ("cuda",)])
    def test_jmin_jmax_bool_rejected(self, device):
        """jmin/jmax should reject bool dtype."""
        jt = fvdb.JaggedTensor([torch.ones(5, 3, device=device, dtype=torch.bool)])
        with self.assertRaises(RuntimeError):
            jt.jmin(dim=0)
        with self.assertRaises(RuntimeError):
            jt.jmax(dim=0)

    @parameterized.expand(
        [
            # Flash Attention - only supports float16/bfloat16
            (torch.float16, torch.nn.attention.SDPBackend.FLASH_ATTENTION),
            (torch.bfloat16, torch.nn.attention.SDPBackend.FLASH_ATTENTION),
            # Efficient Attention - only supports float16/bfloat16/float32
            (torch.float16, torch.nn.attention.SDPBackend.EFFICIENT_ATTENTION),
            (torch.bfloat16, torch.nn.attention.SDPBackend.EFFICIENT_ATTENTION),
            (torch.float32, torch.nn.attention.SDPBackend.EFFICIENT_ATTENTION),
            # Math - supports all dtypes
            (torch.float16, torch.nn.attention.SDPBackend.MATH),
            (torch.bfloat16, torch.nn.attention.SDPBackend.MATH),
            (torch.float32, torch.nn.attention.SDPBackend.MATH),
            (torch.float64, torch.nn.attention.SDPBackend.MATH),
        ]
    )
    def test_sdpa(self, dtype, backend):
        torch.random.manual_seed(0)

        # Dimension key:
        #   N = batch size (1 when processing individual jagged elements)
        #   L = query sequence length (varies per batch element)
        #   S = key/value sequence length (varies per batch element)
        #   H = number of attention heads
        #   E = embedding dimension for queries and keys
        #   V = value dimension (may differ from E except for Flash Attention)
        # Dimensions:
        #   query = L_i, H, E
        #   key   = S_i, H, E
        #   value = S_i, H, V
        num_heads = 4
        seqlen_q = [10, 20, 30]
        seqlen_kv = [15, 25, 35]
        dim_qk = 64
        # Flash Attention requires q, k, v to all have the same last dimension
        dim_v = dim_qk if backend == torch.nn.attention.SDPBackend.FLASH_ATTENTION else 128
        scale = 0.5
        device = "cuda"

        batch_size = len(seqlen_q)
        q_list = [torch.rand(sq, num_heads, dim_qk, device=device, dtype=dtype) for sq in seqlen_q]
        k_list = [torch.rand(sk, num_heads, dim_qk, device=device, dtype=dtype) for sk in seqlen_kv]
        v_list = [torch.rand(sk, num_heads, dim_v, device=device, dtype=dtype) for sk in seqlen_kv]
        q_jagged = fvdb.JaggedTensor(q_list)
        k_jagged = fvdb.JaggedTensor(k_list)
        v_jagged = fvdb.JaggedTensor(v_list)
        self.check_lshape(q_jagged, q_list)
        self.check_lshape(k_jagged, k_list)
        self.check_lshape(v_jagged, v_list)

        # Torch -- For-loop approach (always use MATH for reference to ensure consistency)
        out_jagged_torch_forloop_list = []
        for b in range(batch_size):
            # (L_i, H, E) -> (1, H, L_i, E) for SDPA's expected (N, H, L_i, E) layout
            q = q_jagged[b].jdata.transpose(0, 1).unsqueeze(0)
            k = k_jagged[b].jdata.transpose(0, 1).unsqueeze(0)
            v = v_jagged[b].jdata.transpose(0, 1).unsqueeze(0)

            with torch.nn.attention.sdpa_kernel([torch.nn.attention.SDPBackend.MATH]):
                out = torch.nn.functional.scaled_dot_product_attention(q, k, v, scale=scale)

            # (1, H, L_i, V) -> (L_i, H, V)
            out = out.squeeze(0).transpose(0, 1)
            out_jagged_torch_forloop_list.append(out)
        out_jagged_torch_forloop = fvdb.JaggedTensor(out_jagged_torch_forloop_list)
        self.check_lshape(out_jagged_torch_forloop, out_jagged_torch_forloop_list)

        # fVDB - test with the specified backend
        with torch.nn.attention.sdpa_kernel([backend]):
            out_jagged_fvdb = fvdb.scaled_dot_product_attention(q_jagged, k_jagged, v_jagged, scale=scale)
            self.check_lshape(out_jagged_fvdb, out_jagged_torch_forloop_list)

        atol = 1e-8
        rtol = 1e-5
        if dtype == torch.bfloat16:
            atol = 1e-2
            rtol = 1e-2
        elif dtype == torch.float16:
            atol = 1e-3
            rtol = 1e-3
        self.assertTrue(torch.allclose(out_jagged_torch_forloop.jdata, out_jagged_fvdb.jdata, atol=atol, rtol=rtol))
        self.assertTrue(torch.all(out_jagged_torch_forloop.joffsets == out_jagged_fvdb.joffsets))

    def test_datatype_caster(self):
        feature = torch.randn((120, 32), device="cpu")
        jagged_feature = fvdb.JaggedTensor([feature])
        self.check_lshape(jagged_feature, [feature])

        for _ in range(100):
            if jagged_feature.dtype == "torch.float32":
                pass

    def test_unbind(self):
        lt = [torch.randn(np.random.randint(100, 200), 7) for _ in range(11)]
        jt = fvdb.JaggedTensor(lt)
        self.check_lshape(jt, lt)

        lt2 = jt.unbind()
        assert is_ListOfTensors(lt2)
        self.check_lshape(jt, lt2)
        self.assertEqual(len(lt), len(lt2))
        for i, lti in enumerate(lt):
            self.assertTrue(torch.all(lti == lt2[i]).item())

        lt = [[torch.randn(np.random.randint(100, 200), 7) for _ in range(11)] for _ in range(11)]
        jt = fvdb.JaggedTensor(lt)
        self.check_lshape(jt, lt)
        lt2 = jt.unbind()
        self.check_lshape(jt, lt2)
        self.assertEqual(len(lt), len(lt2))
        for i, lti in enumerate(lt):
            self.assertEqual(len(lti), len(lt2[i]))
            for j, ltij in enumerate(lti):
                self.assertTrue(torch.all(ltij == lt2[i][j]).item())

    def test_list_of_lists_indexing(self):
        lt = [
            [torch.randn(np.random.randint(100, 200), 7) for _ in range(int(l.item()))]
            for l in torch.randint(3, 17, (7,))
        ]
        jt = fvdb.JaggedTensor(lt)
        self.check_lshape(jt, lt)
        lt2 = jt.unbind()
        self.check_lshape(jt, lt2)
        self.assertEqual(len(lt), len(lt2))
        for i, li in enumerate(lt):
            self.assertEqual(len(li), len(lt2[i]))
            for j, lij in enumerate(li):
                self.assertTrue(torch.all(lij == lt2[i][j]).item())
                self.assertTrue(torch.all(jt[i][j].jdata == lt2[i][j]).item())

    @parameterized.expand(["cuda", "cpu"])
    def test_list_of_lists_slicing(self, device):
        lt = [
            [torch.randn(np.random.randint(100, 200), 7).to(device) for _ in range(int(l.item()))]
            for l in torch.randint(3, 5, (10,))
        ]
        jt = fvdb.JaggedTensor(lt)
        self.check_lshape(jt, lt)

        def check_eq(jt_, lt_):
            for i, li in enumerate(lt_):
                self.assertEqual(len(li), len(jt_[i].unbind()))
                for j, lij in enumerate(li):
                    self.assertTrue(torch.all(lij == jt_[i][j].jdata).item())

        lt2 = jt.unbind()
        self.check_lshape(jt, lt2)
        self.assertEqual(len(lt), len(lt2))
        for i, li in enumerate(lt):
            self.assertEqual(len(li), len(lt2[i]))
            for j, lij in enumerate(li):
                self.assertTrue(torch.all(lij == lt2[i][j]).item())
                self.assertTrue(torch.all(jt[i][j].jdata == lt2[i][j]).item())

        jt2 = jt[2:3]
        lt2 = lt[2:3]
        self.check_lshape(jt2, lt2)
        check_eq(jt2, lt2)

        jt2 = jt[:4]
        lt2 = lt[:4]
        self.check_lshape(jt2, lt2)
        check_eq(jt2, lt2)

        jt2 = jt[:]
        lt2 = lt[:]
        self.check_lshape(jt2, lt2)
        check_eq(jt2, lt2)

        jt2 = jt[:-1]
        lt2 = lt[:-1]
        self.check_lshape(jt2, lt2)
        check_eq(jt2, lt2)

        jt2 = jt[-5:]
        lt2 = lt[-5:]
        self.check_lshape(jt2, lt2)
        check_eq(jt2, lt2)

        jt2 = jt[-1]
        lt2 = lt[-1]
        self.check_lshape(jt2, lt2)
        self.assertEqual(jt2.ldim, 1)
        for i, li in enumerate(lt2):
            self.assertEqual(len(li), len(jt2[i].unbind()[0]))
            self.assertTrue(torch.all(li == jt2[i].jdata).item())

        jt2 = jt[1:1]
        lt2 = lt[1:1]
        self.check_lshape(jt2, lt2)
        check_eq(jt2, lt2)

        jt2 = jt[-1:1]
        lt2 = lt[-1:1]
        self.check_lshape(jt2, lt2)
        check_eq(jt2, lt2)

        jt2 = jt[-5:-1]
        lt2 = lt[-5:-1]
        self.check_lshape(jt2, lt2)
        check_eq(jt2, lt2)

        jt2 = jt[-5000:-1]
        lt2 = lt[-5000:-1]
        self.check_lshape(jt2, lt2)
        check_eq(jt2, lt2)

        jt2 = jt[-5000:5000]
        lt2 = lt[-5000:5000]
        self.check_lshape(jt2, lt2)
        check_eq(jt2, lt2)

        jt2 = jt[2:8:2]
        lt2 = lt[2:8:2]
        self.check_lshape(jt2, lt2)
        check_eq(jt2, lt2)

        jt2 = jt[3:-1:3]
        lt2 = lt[3:-1:3]
        self.check_lshape(jt2, lt2)
        check_eq(jt2, lt2)

        jt2 = jt[3:11:4]
        lt2 = lt[3:11:4]
        self.check_lshape(jt2, lt2)
        check_eq(jt2, lt2)

        jt2 = jt[3:2:4]
        lt2 = lt[3:2:4]
        self.check_lshape(jt2, lt2)
        check_eq(jt2, lt2)

    @parameterized.expand(["cuda", "cpu"])
    def test_slicing_list_of_lists_small(self, device):
        lt = [
            [torch.randn(0, 7, device=device), torch.randn(2, 7, device=device), torch.randn(0, 7, device=device)],
            [torch.randn(0, 7, device=device), torch.randn(1, 7, device=device)],
            [torch.randn(0, 7, device=device), torch.randn(1, 7, device=device), torch.randn(0, 7, device=device)],
            [torch.randn(0, 7, device=device), torch.randn(0, 7, device=device), torch.randn(0, 7, device=device)],
            [torch.randn(0, 7, device=device)],
            [torch.randn(0, 7, device=device), torch.randn(0, 7, device=device), torch.randn(0, 7, device=device)],
            [torch.randn(0, 7, device=device), torch.randn(0, 7, device=device)],
            [torch.randn(0, 7, device=device), torch.randn(0, 7, device=device), torch.randn(0, 7, device=device)],
            [torch.randn(0, 7, device=device), torch.randn(0, 7, device=device)],
            [torch.randn(0, 7, device=device), torch.randn(1, 7, device=device)],
            [torch.randn(0, 7, device=device), torch.randn(0, 7, device=device), torch.randn(0, 7, device=device)],
            [torch.randn(0, 7, device=device), torch.randn(0, 7, device=device)],
            [torch.randn(0, 7, device=device), torch.randn(1, 7, device=device), torch.randn(0, 7, device=device)],
        ]
        jt = fvdb.JaggedTensor(lt)

        def check_eq(jt_, lt_):
            for i, li in enumerate(lt_):
                self.assertEqual(len(li), len(jt_[i].unbind()))
                for j, lij in enumerate(li):
                    self.assertTrue(torch.all(lij == jt_[i][j].jdata).item())

        jt2 = jt[2:3]
        lt2 = lt[2:3]
        self.check_lshape(jt2, lt2)
        check_eq(jt2, lt2)

        jt2 = jt[2:4]
        lt2 = lt[2:4]
        self.check_lshape(jt2, lt2)
        check_eq(jt2, lt2)

        jt2 = jt[:4]
        lt2 = lt[:4]
        self.check_lshape(jt2, lt2)
        check_eq(jt2, lt2)

        jt2 = jt[:]
        lt2 = lt[:]
        self.check_lshape(jt2, lt2)
        check_eq(jt2, lt2)

        jt2 = jt[:-1]
        lt2 = lt[:-1]
        self.check_lshape(jt2, lt2)
        check_eq(jt2, lt2)

        jt2 = jt[-5:]
        lt2 = lt[-5:]
        self.check_lshape(jt2, lt2)
        check_eq(jt2, lt2)

        jt2 = jt[1:1]
        lt2 = lt[1:1]
        self.check_lshape(jt2, lt2)
        check_eq(jt2, lt2)

        jt2 = jt[-1:1]
        lt2 = lt[-1:1]
        self.check_lshape(jt2, lt2)
        check_eq(jt2, lt2)

        jt2 = jt[-5:-1]
        lt2 = lt[-5:-1]
        self.check_lshape(jt2, lt2)
        check_eq(jt2, lt2)

        jt2 = jt[-5000:-1]
        lt2 = lt[-5000:-1]
        self.check_lshape(jt2, lt2)
        check_eq(jt2, lt2)

        jt2 = jt[-5000:5000]
        lt2 = lt[-5000:5000]
        self.check_lshape(jt2, lt2)
        check_eq(jt2, lt2)

        jt2 = jt[2:8:2]
        lt2 = lt[2:8:2]
        self.check_lshape(jt2, lt2)
        check_eq(jt2, lt2)

        jt2 = jt[3:-1:3]
        lt2 = lt[3:-1:3]
        self.check_lshape(jt2, lt2)
        check_eq(jt2, lt2)

        jt2 = jt[3:11:4]
        lt2 = lt[3:11:4]
        self.check_lshape(jt2, lt2)
        check_eq(jt2, lt2)

        jt2 = jt[3:2:4]
        lt2 = lt[3:2:4]
        self.check_lshape(jt2, lt2)
        check_eq(jt2, lt2)

    @parameterized.expand(["cuda", "cpu"])
    def test_jagged_tensor_jagged_tensor_indexing_single_tensor_list(self, device):
        t1 = torch.randn(100, 3, device=device)
        l1 = [t1]
        jt1 = fvdb.JaggedTensor(l1)
        pmt1 = torch.randperm(100, device=device)
        lpmt1 = [pmt1]
        jpmt1 = fvdb.JaggedTensor(lpmt1)
        jt_permuted = jt1[jpmt1]
        self.assertTrue(torch.all(jt_permuted.jdata == t1[pmt1]).item())

        t1 = torch.randn(100, 3, device=device)
        l1 = [[t1]]
        jt1 = fvdb.JaggedTensor(l1)
        pmt1 = torch.randperm(100, device=device)
        lpmt1 = [[pmt1]]
        jpmt1 = fvdb.JaggedTensor(lpmt1)
        jt_permuted = jt1[jpmt1]
        self.assertTrue(torch.all(jt_permuted.jdata == t1[pmt1]).item())

        t1 = torch.randn(10, 3, device=device)
        l1 = [torch.zeros(0, 3, device=device), t1, torch.zeros(0, 3, device=device)]
        jt1 = fvdb.JaggedTensor(l1)
        pmt1 = torch.randperm(10, device=device)
        empty_idx = torch.zeros(0, dtype=pmt1.dtype, device=device)
        lpmt1 = [empty_idx, pmt1, empty_idx]
        jpmt1 = fvdb.JaggedTensor(lpmt1)
        jt_permuted = jt1[jpmt1]
        self.assertEqual(jt_permuted.lshape, [0, 10, 0])
        self.assertTrue(torch.all(jt_permuted.jdata == t1[pmt1]).item())

        t1 = torch.randn(10, 3, device=device)
        empty_data = torch.zeros(0, 3, device=device)
        l1 = [
            [empty_data, t1, empty_data],
            [t1, empty_data],
            [empty_data],
            [empty_data, empty_data, t1, empty_data],
            [t1],
        ]
        jt1 = fvdb.JaggedTensor(l1)
        pmt1 = torch.randperm(10, device=device)
        empty_idx = torch.zeros(0, dtype=pmt1.dtype, device=device)
        lpmt1 = [
            [empty_idx, pmt1, empty_idx],
            [pmt1, empty_idx],
            [empty_idx],
            [empty_idx, empty_idx, pmt1, empty_idx],
            [pmt1],
        ]
        jpmt1 = fvdb.JaggedTensor(lpmt1)
        jt_permuted = jt1[jpmt1]
        self.assertEqual(jt_permuted.lshape, [[0, 10, 0], [10, 0], [0], [0, 0, 10, 0], [10]])
        for i, jtpi in enumerate(jt_permuted):
            for j, jtpij in enumerate(jtpi):
                self.assertTrue(torch.all(jt1[i][j].jdata[jpmt1[i][j].jdata] == jtpij.jdata).item())

    @parameterized.expand(["cuda", "cpu"])
    def test_jagged_tensor_integer_indexing(self, device):
        jt1, l1 = self.mklol(7, 4, 8, device, torch.float32)
        self.check_lshape(jt1, l1)

        # Randomly permute the data
        permlist = []
        for jti in jt1:
            pli = []
            for jtij in jti:
                pmtij = torch.randperm(jtij.rshape[0]).to(device)
                pli.append(pmtij)
            permlist.append(pli)
        permjt = fvdb.JaggedTensor(permlist)
        jt_permuted = jt1[permjt]
        self.check_lshape(jt_permuted, l1)
        self.check_lshape(jt_permuted, permlist)
        self.check_lshape(permjt, permlist)
        for i, jtpi in enumerate(jt_permuted):
            for j, jtpij in enumerate(jtpi):
                self.assertTrue(torch.all(jt1[i][j].jdata[permjt[i][j].jdata] == jtpij.jdata).item())

        # Subsample the data
        permlist = []
        for jti in jt1:
            pli = []
            for jtij in jti:
                pmtij = torch.randperm(jtij.rshape[0]).to(device)[: np.random.randint(1, 5)]
                pli.append(pmtij)
            permlist.append(pli)
        permjt = fvdb.JaggedTensor(permlist)
        jt_permuted = jt1[permjt]
        self.check_lshape(jt_permuted, permlist)
        self.check_lshape(permjt, permlist)
        for i, jtpi in enumerate(jt_permuted):
            for j, jtpij in enumerate(jtpi):
                self.assertTrue(torch.all(jt1[i][j].jdata[permjt[i][j].jdata] == jtpij.jdata).item())

        # Extend
        permlist = []
        for jti in jt1:
            pli = []
            for jtij in jti:
                pmtij = torch.randperm(jtij.rshape[0]).to(device)[: jtij.rshape[0] // 2]
                pmtij = torch.cat([pmtij, pmtij, pmtij, pmtij])
                pli.append(pmtij)
            permlist.append(pli)
        permjt = fvdb.JaggedTensor(permlist)
        jt_permuted = jt1[permjt]
        self.check_lshape(jt_permuted, permlist)
        self.check_lshape(permjt, permlist)
        for i, jtpi in enumerate(jt_permuted):
            for j, jtpij in enumerate(jtpi):
                self.assertTrue(torch.all(jt1[i][j].jdata[permjt[i][j].jdata] == jtpij.jdata).item())

        # Errors:
        # Wrong type
        with self.assertRaises(IndexError):
            _ = jt1[torch.randint(0, 10, (11,)).to(device)]
        # Wrong dtype
        idx = self.mklol(5, 2, 3, device, torch.float32)[0]
        with self.assertRaises(IndexError):
            _ = jt1[idx]
        # Wrong list shape
        randintegers = []
        for li in idx:
            randintegers.append([])
            for _ in li:
                randintegers[-1].append(torch.randint(0, 10, size=(10,)).to(device))
        randintegers = fvdb.JaggedTensor(randintegers)
        with self.assertRaises(IndexError):
            _ = jt1[randintegers]

    @parameterized.expand(["cuda", "cpu"])
    def test_jagged_tensor_integer_indexing_multidim(self, device):
        jt1, _ = self.mklol(7, 4, 8, device, torch.float32)

        # Randomly permute the data
        permlist = []
        permdata = []
        for jti in jt1:
            pli = []
            pdi = []
            for jtij in jti:
                pmtij = torch.randperm(jtij.rshape[0]).to(device)
                pmtij = torch.stack([pmtij, pmtij], dim=-1)
                pli.append(pmtij)
                pdi.append(jtij.jdata[pmtij])
            permlist.append(pli)
            permdata.append(pdi)
        permjt = fvdb.JaggedTensor(permlist)
        jt_permuted = jt1[permjt]
        self.check_lshape(jt_permuted, permdata)
        self.check_lshape(permjt, permlist)
        self.check_lshape(jt1, permlist)
        for i, jtpi in enumerate(jt_permuted):
            for j, jtpij in enumerate(jtpi):
                self.assertTrue(torch.all(jt1[i][j].jdata[permjt[i][j].jdata] == jtpij.jdata).item())

        # Subsample the data
        permlist = []
        permdata = []
        for jti in jt1:
            pli = []
            pdi = []
            for jtij in jti:
                pmtij = torch.randperm(jtij.rshape[0]).to(device)[: np.random.randint(1, 5)]
                pmtij = torch.stack([pmtij, pmtij], dim=-1)
                pli.append(pmtij)
                pdi.append(jtij.jdata[pmtij])
            permlist.append(pli)
            permdata.append(pdi)
        permjt = fvdb.JaggedTensor(permlist)
        jt_permuted = jt1[permjt]
        self.check_lshape(jt_permuted, permdata)
        self.check_lshape(permjt, permlist)
        for i, jtpi in enumerate(jt_permuted):
            for j, jtpij in enumerate(jtpi):
                self.assertTrue(torch.all(jt1[i][j].jdata[permjt[i][j].jdata] == jtpij.jdata).item())

        # Extend
        permlist = []
        permdata = []
        for jti in jt1:
            pli = []
            pdi = []
            for jtij in jti:
                pmtij = torch.randperm(jtij.rshape[0]).to(device)[: jtij.rshape[0] // 2]
                pmtij = torch.cat([pmtij, pmtij, pmtij, pmtij])
                pmtij = torch.stack([pmtij, pmtij], dim=-1)
                pli.append(pmtij)
                pdi.append(jtij.jdata[pmtij])
            permlist.append(pli)
            permdata.append(pdi)
        permjt = fvdb.JaggedTensor(permlist)
        jt_permuted = jt1[permjt]
        self.check_lshape(jt_permuted, permdata)
        self.check_lshape(permjt, permlist)
        for i, jtpi in enumerate(jt_permuted):
            for j, jtpij in enumerate(jtpi):
                self.assertTrue(torch.all(jt1[i][j].jdata[permjt[i][j].jdata] == jtpij.jdata).item())

        # Many dimensions
        permlist = []
        permdata = []
        for jti in jt1:
            pli = []
            pdi = []
            for jtij in jti:
                pmtij = torch.randperm(jtij.rshape[0]).to(device)  # [N]
                pmtij = torch.stack([pmtij, pmtij], dim=-1)  # [N, 2]
                pmtij = pmtij.unsqueeze(-1).unsqueeze(-1).repeat(1, 1, 3, 4)  # [N, 2, 3, 4]
                pli.append(pmtij)
                pdi.append(jtij.jdata[pmtij])
            permlist.append(pli)
            permdata.append(pdi)
        permjt = fvdb.JaggedTensor(permlist)
        jt_permuted = jt1[permjt]
        self.check_lshape(jt_permuted, permdata)
        self.check_lshape(permjt, permlist)
        for i, jtpi in enumerate(jt_permuted):
            for j, jtpij in enumerate(jtpi):
                self.assertTrue(torch.all(jt1[i][j].jdata[permjt[i][j].jdata] == jtpij.jdata).item())

    @parameterized.expand(["cuda", "cpu"])
    def test_jagged_tensor_boolean_indexing(self, device):
        jt1, l1 = self.mklol(7, 4, 8, device, torch.float32)
        self.check_lshape(jt1, l1)

        # Randomly permute the data
        permlist = []
        permdata = []
        for jti in jt1:
            pli = []
            pdi = []
            for jtij in jti:
                pmtij = torch.randn(jtij.rshape[0]).to(device) > 0.5
                pli.append(pmtij)
                pdi.append(jtij.jdata[pmtij])
            permlist.append(pli)
            permdata.append(pdi)
        permjt = fvdb.JaggedTensor(permlist)
        jt_permuted = jt1[permjt]
        self.check_lshape(jt_permuted, permdata)
        self.check_lshape(permjt, permlist)
        for i, jtpi in enumerate(jt_permuted):
            for j, jtpij in enumerate(jtpi):
                self.assertTrue(torch.all(jt1[i][j].jdata[permjt[i][j].jdata] == jtpij.jdata).item())
                self.assertTrue(torch.all(jt1[i][j].jdata[permjt[i][j].jdata] == permdata[i][j]).item())

    def test_edim(self):
        jt, lt = self.mklol(7, 4, 8, "cuda", torch.float32)
        self.check_lshape(jt, lt)
        self.assertEqual(jt.edim, 2)
        self.assertEqual(jt.eshape[0], 3)
        self.assertEqual(jt.eshape[1], 4)

        jt2 = jt.jagged_like(torch.zeros(jt.jdata.shape[0], device=jt.device))
        self.assertEqual(jt2.edim, 0)
        self.assertEqual(len(jt2.eshape), 0)

        jt = fvdb.JaggedTensor(torch.randn(100))
        self.assertEqual(jt.edim, 0)
        self.assertEqual(len(jt.eshape), 0)

    @expand_tests(all_device_dtype_combos)
    def test_empty_tensors_and_scalars(self, device, dtype):
        tscalar = torch.tensor([54]).to(device).to(dtype)
        jt1 = fvdb.JaggedTensor([tscalar])
        self.check_lshape(jt1, [tscalar])
        self.assertEqual([s for s in jt1.rshape], [s for s in tscalar.shape])
        self.assertEqual(jt1.eshape, [])

        jt2 = fvdb.JaggedTensor([[tscalar]])
        self.check_lshape(jt2, [[tscalar]])
        self.assertEqual([s for s in jt2.rshape], [s for s in tscalar.shape])
        self.assertEqual(jt2.eshape, [])

        jt3 = jt2[0]
        self.check_lshape(jt3, [tscalar])
        self.assertEqual([s for s in jt3.rshape], [s for s in tscalar.shape])
        self.assertEqual(jt3.eshape, [])

        jt3 = jt2[0:1]
        self.check_lshape(jt3, [[tscalar]])
        self.assertEqual([s for s in jt3.rshape], [s for s in tscalar.shape])
        self.assertEqual(jt3.eshape, [])

        jt3 = jt2[0:0]
        self.check_lshape(jt3, [])

        with self.assertRaises(IndexError):
            jt3 = jt2[1]

        tempty = torch.tensor([]).to(device).to(dtype)
        jt4 = fvdb.JaggedTensor([tempty])
        self.assertEqual([s for s in jt4.rshape], [s for s in tempty.shape])
        self.check_lshape(jt4, [tempty])
        self.assertEqual(jt4.eshape, [])

        jt5 = fvdb.JaggedTensor([[tempty]])
        self.check_lshape(jt5, [[tempty]])
        self.assertEqual([s for s in jt5.rshape], [s for s in tempty.shape])
        self.assertEqual(jt5.eshape, [])

        ts2 = tscalar.unsqueeze(0)
        jt6 = fvdb.JaggedTensor([ts2])
        self.check_lshape(jt6, [ts2])
        self.assertEqual(jt6.eshape, [1])

    @expand_tests(all_device_dtype_combos)
    def test_jagged_create(self, device, dtype):
        def buildit1(lsizes, eshape):
            ts = []
            for s in lsizes:
                tshape = [s] + list(eshape)
                ts.append(torch.randn(tshape, device=device, dtype=dtype))
            return ts, fvdb.JaggedTensor(ts)

        def buildit2(lsizes, eshape):
            ts = []
            for li in lsizes:
                ts.append([])
                for s in li:
                    tshape = [s] + list(eshape)
                    ts[-1].append(torch.randn(tshape, device=device, dtype=dtype))
            return ts, fvdb.JaggedTensor(ts)

        lsizes = [10, 20, 30, 40, 50]
        esizes = [(), (3,), (3, 4), (3, 4, 5)]
        funcs = [
            fvdb.JaggedTensor.from_rand,
            fvdb.JaggedTensor.from_randn,
            fvdb.JaggedTensor.from_zeros,
            fvdb.JaggedTensor.from_ones,
            fvdb.JaggedTensor.from_empty,
        ]
        for func in funcs:
            for eshape in esizes:
                for rgrad in [True, False]:
                    jt = func(lsizes, eshape, device=device, dtype=dtype, requires_grad=rgrad)
                    self.assertEqual(rgrad, jt.requires_grad)
                    l2, jt2 = buildit1(lsizes, eshape)
                    self.check_lshape(jt2, l2)
                    self.check_lshape(jt, l2)
                    self.assertEqual(jt.device.type, torch.device(device).type)
                    self.assertEqual(jt.dtype, dtype)
                    self.assertEqual(jt.lshape, lsizes)
                    self.assertEqual(tuple(jt.eshape), eshape)

        lsizes = [[10, 20, 30, 40, 50], [100, 200], [1], [0, 0, 4]]
        esizes = [(), (3,), (3, 4), (3, 4, 5)]
        for func in funcs:
            for eshape in esizes:
                for rgrad in [True, False]:
                    jt = func(lsizes, eshape, device=device, dtype=dtype, requires_grad=rgrad)
                    self.assertEqual(rgrad, jt.requires_grad)
                    l2, jt2 = buildit2(lsizes, eshape)
                    self.check_lshape(jt2, l2)
                    self.check_lshape(jt, l2)
                    self.assertEqual(jt.device.type, torch.device(device).type)
                    self.assertEqual(jt.dtype, dtype)
                    self.assertEqual(jt.lshape, lsizes)
                    self.assertEqual(tuple(jt.eshape), eshape)

        # Empty structures keep their element shape, device, and dtype
        eshape = (3, 4)
        for func in funcs:
            for lsizes, ldim in [([], 1), ([[]], 2), ([[], []], 2), ([[], [2, 0], []], 2)]:
                jt = func(lsizes, eshape, device=device, dtype=dtype)
                self.assertEqual(len(jt), len(lsizes))
                self.assertEqual(jt.ldim, ldim)
                self.assertEqual(jt.lshape, lsizes)
                self.assertEqual(tuple(jt.eshape), eshape)
                self.assertEqual(jt.device.type, torch.device(device).type)
                self.assertEqual(jt.dtype, dtype)

    @expand_tests(all_device_dtype_combos)
    def test_assignment(self, device, dtype):
        if dtype == torch.bfloat16 and device == "cpu":
            self.skipTest("PyTorch in-place division not truly in-place for bfloat16 on CPU")
        jt1 = fvdb.JaggedTensor.from_randn(
            [[10, 20, 30], [40, 50, 60, 70], [80, 90]], (3, 4), device=device, dtype=dtype
        )
        jt2 = jt1
        jt3 = jt1.clone()
        self.assertTrue(torch.all(jt1.jdata == jt2.jdata).item())
        jt1 = jt1 + 1.0
        self.assertTrue(not torch.all(jt1.jdata == jt2.jdata).item())

        jt2 = jt1
        self.assertTrue(torch.all(jt1.jdata == jt2.jdata).item())

        jt1 += 1.0
        self.assertTrue(torch.all(jt1.jdata == jt2.jdata).item())
        self.assertTrue(not torch.all(jt1.jdata == jt3.jdata).item())
        jt1 += 1
        self.assertTrue(torch.all(jt1.jdata == jt2.jdata).item())
        self.assertTrue(not torch.all(jt1.jdata == jt3.jdata).item())
        jt1 += jt3
        self.assertTrue(torch.all(jt1.jdata == jt2.jdata).item())
        self.assertTrue(not torch.all(jt1.jdata == jt3.jdata).item())

        jt1 = fvdb.JaggedTensor.from_randn(
            [[10, 20, 30], [40, 50, 60, 70], [80, 90]], (3, 4), device=device, dtype=dtype
        )
        jt2 = jt1
        jt3 = jt1.clone()
        self.assertTrue(torch.all(jt1.jdata == jt2.jdata).item())
        jt2 = jt1
        self.assertTrue(torch.all(jt1.jdata == jt2.jdata).item())

        jt1 -= 1.0
        self.assertTrue(torch.all(jt1.jdata == jt2.jdata).item())
        self.assertTrue(not torch.all(jt1.jdata == jt3.jdata).item())
        jt1 -= 1
        self.assertTrue(torch.all(jt1.jdata == jt2.jdata).item())
        self.assertTrue(not torch.all(jt1.jdata == jt3.jdata).item())
        jt1 -= jt3
        self.assertTrue(torch.all(jt1.jdata == jt2.jdata).item())
        self.assertTrue(not torch.all(jt1.jdata == jt3.jdata).item())

        jt1 = fvdb.JaggedTensor.from_randn(
            [[10, 20, 30], [40, 50, 60, 70], [80, 90]], (3, 4), device=device, dtype=dtype
        )
        jt2 = jt1
        jt3 = jt1.clone()
        self.assertTrue(torch.all(jt1.jdata == jt2.jdata).item())
        jt2 = jt1
        self.assertTrue(torch.all(jt1.jdata == jt2.jdata).item())

        jt1 *= 3.0
        self.assertTrue(torch.all(jt1.jdata == jt2.jdata).item())
        self.assertTrue(not torch.all(jt1.jdata == jt3.jdata).item())
        jt1 *= 3
        self.assertTrue(torch.all(jt1.jdata == jt2.jdata).item())
        self.assertTrue(not torch.all(jt1.jdata == jt3.jdata).item())
        jt1 *= jt3
        self.assertTrue(torch.all(jt1.jdata == jt2.jdata).item())
        self.assertTrue(not torch.all(jt1.jdata == jt3.jdata).item())

        jt1 = fvdb.JaggedTensor.from_randn(
            [[10, 20, 30], [40, 50, 60, 70], [80, 90]], (3, 4), device=device, dtype=dtype
        )
        jt2 = jt1
        jt3 = jt1.clone()
        self.assertTrue(torch.all(jt1.jdata == jt2.jdata).item())
        jt2 = jt1
        self.assertTrue(torch.all(jt1.jdata == jt2.jdata).item())

        jt1 /= 2.0
        self.assertTrue(torch.all(jt1.jdata == jt2.jdata).item())
        self.assertTrue(not torch.all(jt1.jdata == jt3.jdata).item())
        jt1 /= 2
        self.assertTrue(torch.all(jt1.jdata == jt2.jdata).item())
        self.assertTrue(not torch.all(jt1.jdata == jt3.jdata).item())
        jt1 /= jt3
        self.assertTrue(torch.all(jt1.jdata == jt2.jdata).item())
        self.assertTrue(not torch.all(jt1.jdata == jt3.jdata).item())

        jt1 = fvdb.JaggedTensor.from_randn(
            [[10, 20, 30], [40, 50, 60, 70], [80, 90]], (3, 4), device=device, dtype=dtype
        )
        jt2 = jt1
        jt3 = jt1.clone()
        self.assertTrue(torch.all(jt1.jdata == jt2.jdata).item())
        jt2 = jt1
        self.assertTrue(torch.all(jt1.jdata == jt2.jdata).item())

        jt1 %= 2.0
        self.assertTrue(torch.all(jt1.jdata == jt2.jdata).item())
        self.assertTrue(not torch.all(jt1.jdata == jt3.jdata).item())
        jt1 //= 2
        self.assertTrue(torch.all(jt1.jdata == jt2.jdata).item())
        self.assertTrue(not torch.all(jt1.jdata == jt3.jdata).item())
        jt1 //= jt3
        self.assertTrue(torch.all(jt1.jdata == jt2.jdata).item())
        self.assertTrue(not torch.all(jt1.jdata == jt3.jdata).item())

        jt1 = fvdb.JaggedTensor.from_randn(
            [[10, 20, 30], [40, 50, 60, 70], [80, 90]], (3, 4), device=device, dtype=dtype
        )
        jt2 = jt1
        jt3 = jt1.clone()
        self.assertTrue(torch.all(jt1.jdata == jt2.jdata).item())
        jt2 = jt1
        self.assertTrue(torch.all(jt1.jdata == jt2.jdata).item())

        jt1 //= 2.0
        self.assertTrue(torch.all(jt1.jdata == jt2.jdata).item())
        self.assertTrue(not torch.all(jt1.jdata == jt3.jdata).item())
        jt1 //= 2
        self.assertTrue(torch.all(jt1.jdata == jt2.jdata).item())
        self.assertTrue(not torch.all(jt1.jdata == jt3.jdata).item())
        jt1 //= jt3
        self.assertTrue(torch.all(jt1.jdata == jt2.jdata).item())
        self.assertTrue(not torch.all(jt1.jdata == jt3.jdata).item())

        jt1 = fvdb.JaggedTensor.from_randn(
            [[10, 20, 30], [40, 50, 60, 70], [80, 90]], (3, 4), device=device, dtype=dtype
        )
        jt2 = jt1
        jt3 = jt1.clone()
        self.assertTrue(torch.all(jt1.jdata == jt2.jdata).item())
        jt2 = jt1
        self.assertTrue(torch.all(jt1.jdata == jt2.jdata).item())

        jt1 %= 3.0
        self.assertTrue(torch.all(jt1.jdata == jt2.jdata).item())
        self.assertTrue(not torch.all(jt1.jdata == jt3.jdata).item())
        jt1 %= 3
        self.assertTrue(torch.all(jt1.jdata == jt2.jdata).item())
        self.assertTrue(not torch.all(jt1.jdata == jt3.jdata).item())
        jt1 %= jt3
        self.assertTrue(torch.all(jt1.jdata == jt2.jdata).item())
        self.assertTrue(not torch.all(jt1.jdata == jt3.jdata).item())

        jt1 = fvdb.JaggedTensor.from_randn(
            [[10, 20, 30], [40, 50, 60, 70], [80, 90]], (3, 4), device=device, dtype=dtype
        )
        jt2 = jt1
        jt3 = jt1.clone()
        self.assertTrue(torch.all(jt1.jdata == jt2.jdata).item())
        jt2 = jt1
        self.assertTrue(torch.all(jt1.jdata == jt2.jdata).item())

        jt1 **= 2.0
        self.assertTrue(torch.all(jt1.jdata == jt2.jdata).item())
        self.assertTrue(not torch.all(jt1.jdata == jt3.jdata).item())
        jt1 **= 2
        self.assertTrue(torch.all(jt1.jdata == jt2.jdata).item())
        self.assertTrue(not torch.all(jt1.jdata == jt3.jdata).item())

        jt1.jdata = jt1.jdata.abs()
        self.assertTrue(torch.all(jt1.jdata == jt2.jdata).item())
        self.assertTrue(not torch.all(jt1.jdata == jt3.jdata).item())

        jt1 **= jt3.jdata.abs()  # Because NaN
        self.assertTrue(torch.all(jt1.jdata == jt2.jdata).item())
        self.assertTrue(not torch.all(jt1.jdata == jt3.jdata).item())

    @expand_tests(all_device_dtype_combos)
    def test_sqrt(self, device, dtype):
        jt1 = fvdb.JaggedTensor.from_randn(
            [[10, 20, 30], [40, 50, 60, 70], [80, 90]], (3, 4), device=device, dtype=dtype
        )
        jt1 = jt1.abs()
        jt2 = jt1.sqrt()
        self.assertTrue(torch.allclose(jt2.jdata, jt1.jdata.sqrt()))

        jt1 = fvdb.JaggedTensor.from_randn(
            [[10, 20, 30], [40, 50, 60, 70], [80, 90]], (3, 4), device=device, dtype=dtype
        )
        jt1.abs_()
        jt2 = jt1.sqrt()
        jt1.sqrt_()
        self.assertTrue(torch.allclose(jt2.jdata, jt1.jdata))

    @expand_tests(all_device_dtype_combos)
    def test_floor(self, device, dtype):
        jt1 = fvdb.JaggedTensor.from_randn(
            [[10, 20, 30], [40, 50, 60, 70], [80, 90]], (3, 4), device=device, dtype=dtype
        )
        jt2 = jt1.floor()
        self.assertTrue(torch.allclose(jt2.jdata, jt1.jdata.floor()))

        jt1 = fvdb.JaggedTensor.from_randn(
            [[10, 20, 30], [40, 50, 60, 70], [80, 90]], (3, 4), device=device, dtype=dtype
        )
        jt1.abs_()
        jt2 = jt1.floor()
        jt1.floor_()
        self.assertTrue(torch.allclose(jt2.jdata, jt1.jdata))

    @expand_tests(all_device_dtype_combos)
    def test_ceil(self, device, dtype):
        jt1 = fvdb.JaggedTensor.from_randn(
            [[10, 20, 30], [40, 50, 60, 70], [80, 90]], (3, 4), device=device, dtype=dtype
        )
        jt2 = jt1.ceil()
        self.assertTrue(torch.allclose(jt2.jdata, jt1.jdata.ceil()))

        jt1 = fvdb.JaggedTensor.from_randn(
            [[10, 20, 30], [40, 50, 60, 70], [80, 90]], (3, 4), device=device, dtype=dtype
        )
        jt1.abs_()
        jt2 = jt1.ceil()
        jt1.ceil_()
        self.assertTrue(torch.allclose(jt2.jdata, jt1.jdata))

    @expand_tests(all_device_dtype_combos)
    def test_abs(self, device, dtype):
        jt1 = fvdb.JaggedTensor.from_randn(
            [[10, 20, 30], [40, 50, 60, 70], [80, 90]], (3, 4), device=device, dtype=dtype
        )
        jt2 = jt1.abs()
        self.assertTrue(torch.all(jt2.jdata == jt1.jdata.abs()).item())

        jt1 = fvdb.JaggedTensor.from_randn(
            [[10, 20, 30], [40, 50, 60, 70], [80, 90]], (3, 4), device=device, dtype=dtype
        )
        jt2 = jt1.abs()
        jt1.abs_()
        self.assertTrue(torch.allclose(jt2.jdata, jt1.jdata))

    @expand_tests(all_device_dtype_combos)
    def test_round(self, device, dtype):
        jt1 = fvdb.JaggedTensor.from_randn(
            [[10, 20, 30], [40, 50, 60, 70], [80, 90]], (3, 4), device=device, dtype=dtype
        )
        jt2 = jt1.round()
        self.assertTrue(torch.all(jt2.jdata == jt1.jdata.round()).item())

        jt1 = fvdb.JaggedTensor.from_randn(
            [[10, 20, 30], [40, 50, 60, 70], [80, 90]], (3, 4), device=device, dtype=dtype
        )
        jt2 = jt1.round()
        jt1.round_()
        self.assertTrue(torch.allclose(jt2.jdata, jt1.jdata))

    @expand_tests(all_device_dtype_combos)
    def test_jidxforjoffsets(self, device, dtype):
        jt1 = fvdb.JaggedTensor.from_randn(
            [[10, 20, 30], [40, 50, 60, 70], [80, 90]], (3, 4), device=device, dtype=dtype
        )
        joffsets = jt1.joffsets
        jidx = jt1.jidx
        torch_jidx = torch.arange(joffsets.size(0) - 1, device=jidx.device, dtype=jidx.dtype)
        torch_jidx = torch_jidx.repeat_interleave(joffsets[1:] - joffsets[:-1])
        self.assertTrue(torch.allclose(jidx, torch_jidx))

        jt1 = fvdb.JaggedTensor.from_randn([[0, 0, 30], [40, 0, 0, 70], [80, 90]], (3, 4), device=device, dtype=dtype)
        joffsets = jt1.joffsets
        jidx = jt1.jidx
        torch_jidx = torch.arange(joffsets.size(0) - 1, device=jidx.device, dtype=jidx.dtype)
        torch_jidx = torch_jidx.repeat_interleave(joffsets[1:] - joffsets[:-1])
        self.assertTrue(torch.allclose(jidx, torch_jidx))

    @expand_tests(all_device_dtype_combos)
    def test_from_data_offsets_and_list_ids(self, device, dtype):
        # Regression test for https://github.com/openvdb/fvdb-core/issues/356
        for ldim in [1, 2]:
            # Generate random JaggedTensor
            data = []
            if ldim == 1:
                num_tensors = np.random.randint(1, 10)
                for _ in range(num_tensors):
                    size = np.random.randint(0, 20)
                    data.append(torch.rand(size, 1, device=device, dtype=dtype))
                num_outer = num_tensors
            else:
                num_outer = np.random.randint(2, 10)
                for _ in range(num_outer):
                    inner = []
                    num_inner = np.random.randint(0, 10)  # Allow empty outer lists
                    for _ in range(num_inner):
                        # Random size for each tensor
                        size = np.random.randint(0, 20)
                        inner.append(torch.rand(size, 1, device=device, dtype=dtype))
                    data.append(inner)

            jt = fvdb.JaggedTensor(data)

            self.assertEqual(len(jt), num_outer)
            self.assertEqual(jt.ldim, ldim)

            # Test from_data_offsets_and_list_ids
            jt_offsets = fvdb.JaggedTensor.from_data_offsets_and_list_ids(
                jt.jdata, jt.joffsets, jt.jlidx, num_outer_lists=len(jt)
            )
            self.assertEqual(len(jt_offsets), num_outer)
            self.assertEqual(jt_offsets.ldim, ldim)
            # Check that structure is preserved
            self.assertTrue(torch.equal(jt_offsets.joffsets, jt.joffsets))
            self.assertTrue(torch.equal(jt_offsets.jlidx, jt.jlidx))
            self.assertEqual(jt_offsets.lshape, jt.lshape)

    @expand_tests(all_device_dtype_combos)
    def test_from_data_indices_and_list_ids(self, device, dtype):
        # Regression test for https://github.com/openvdb/fvdb-core/issues/356
        for ldim in [1, 2]:
            # Generate random JaggedTensor
            data = []
            if ldim == 1:
                num_tensors = np.random.randint(1, 10)
                for _ in range(num_tensors):
                    size = np.random.randint(0, 20)
                    data.append(torch.rand(size, 1, device=device, dtype=dtype))
                num_outer = num_tensors
            else:
                num_outer = np.random.randint(2, 10)
                for _ in range(num_outer):
                    inner = []
                    num_inner = np.random.randint(0, 10)  # Allow empty outer lists
                    for _ in range(num_inner):
                        # Random size for each tensor
                        size = np.random.randint(0, 20)
                        inner.append(torch.rand(size, 1, device=device, dtype=dtype))
                    data.append(inner)

            jt = fvdb.JaggedTensor(data)

            self.assertEqual(len(jt), num_outer)
            self.assertEqual(jt.ldim, ldim)

            # Test from_data_indices_and_list_ids
            num_tensors = jt.joffsets.size(0) - 1
            jt_indices = fvdb.JaggedTensor.from_data_indices_and_list_ids(
                jt.jdata, jt.jidx, jt.jlidx, num_tensors, num_outer_lists=len(jt)
            )
            self.assertEqual(len(jt_indices), num_outer)
            self.assertEqual(jt_indices.ldim, ldim)
            # Check that structure is preserved
            self.assertTrue(torch.equal(jt_indices.joffsets, jt.joffsets))
            self.assertTrue(torch.equal(jt_indices.jlidx, jt.jlidx))
            self.assertEqual(jt_indices.lshape, jt.lshape)

    # def test_argsort(self):
    #     data = [torch.randn(np.random.randint(1024, 2048),) for _ in range(7)]
    #     jt = fvdb.JaggedTensor(data)
    #     idx = jt.jagged_argsort()

    #     pmt = jt.jdata[idx.jdata]
    #     jt_s = jt.jagged_like(pmt)
    #     for i in range(len(jt)):
    #         data_sorted, _ = torch.sort(data[i])
    #         self.assertTrue(torch.all(data_sorted == jt_s[i].jdata).item())
    #         self.assertTrue(torch.all(data_sorted == jt[i].jdata[idx[i].jdata]).item())

    def test_cpu_single_element_no_cuda_init(self):
        """Test that constructing a single-element CPU JaggedTensor does not use pinned memory.

        Pinned memory allocation triggers CUDA runtime initialization, which causes crashes
        in forked DataLoader worker processes. This test verifies the fix for issue #467.
        """
        # Test the list-of-tensors constructor (single element)
        cpu_tensor = torch.randn(5, 3)
        jt = fvdb.JaggedTensor([cpu_tensor])
        self.assertFalse(jt.joffsets.is_pinned(), "CPU single-element JaggedTensor offsets should not be pinned")
        self.assertEqual(jt.joffsets.device.type, "cpu")
        self.assertEqual(jt.jdata.shape, torch.Size([5, 3]))
        self.assertTrue(torch.equal(jt.jdata, cpu_tensor))

        # Test the bare-tensor constructor (dispatches through joffsetsFromJIdx)
        cpu_tensor2 = torch.randn(10)
        jt2 = fvdb.JaggedTensor(cpu_tensor2)
        self.assertFalse(jt2.joffsets.is_pinned(), "CPU bare-tensor JaggedTensor offsets should not be pinned")
        self.assertEqual(jt2.joffsets.device.type, "cpu")
        self.assertEqual(jt2.jdata.shape, torch.Size([10]))
        self.assertTrue(torch.equal(jt2.jdata, cpu_tensor2))


class TestEmptyStructures(unittest.TestCase):
    """JaggedTensors with zero tensors, zero elements, or empty outer lists."""

    devices = [["cpu"], ["cuda"]]

    @staticmethod
    def _t(device, *values):
        return torch.tensor(values, dtype=torch.float32, device=device)

    def _check_structure(self, jt, lshape, ldim):
        self.assertEqual(len(jt), len(lshape))
        self.assertEqual(jt.ldim, ldim)
        self.assertEqual(jt.lshape, lshape)
        unbound = jt.unbind()
        self.assertEqual(len(unbound), len(lshape))
        if ldim == 2:
            self.assertEqual([[t.shape[0] for t in inner] for inner in unbound], lshape)
            for i, inner in enumerate(lshape):
                self.assertEqual(jt[i].lshape, inner)
                self.assertEqual(jt[i].num_tensors, len(inner))

    def test_empty_list(self):
        # Issue 89
        jt = fvdb.JaggedTensor([])
        self.assertEqual(len(jt), 0)
        self.assertEqual(jt.num_tensors, 0)
        self.assertEqual(jt.ldim, 1)
        self.assertEqual(jt.edim, 0)
        self.assertEqual(jt.eshape, [])
        self.assertEqual(jt.lshape, [])
        self.assertEqual(jt.unbind(), [])
        self.assertEqual(jt.joffsets.tolist(), [0])
        self.assertEqual(jt.jdata.numel(), 0)

    @parameterized.expand(devices)
    def test_nested_constructor(self, device):
        a, b, c = self._t(device, 1, 2), self._t(device, 3), self._t(device, 4)
        cases = [
            ([[]], [[]]),
            ([[], []], [[], []]),
            ([[a], []], [[2], []]),
            ([[], [a]], [[], [2]]),
            ([[a, b], [], [c]], [[2, 1], [], [1]]),
            ([[a, b], [c], []], [[2, 1], [1], []]),
            ([[], [a, b], [], [c], []], [[], [2, 1], [], [1], []]),
        ]
        for tensors, lshape in cases:
            with self.subTest(lshape=lshape):
                self._check_structure(fvdb.JaggedTensor(tensors), lshape, 2)

    @parameterized.expand(devices)
    def test_index_empty_outer_list(self, device):
        # Issue 802: CPU raised and CUDA read uninitialized memory
        jt = fvdb.JaggedTensor([[self._t(device, 1, 2), self._t(device, 3)], [], [self._t(device, 4)]])
        empty = jt[1]
        self.assertEqual(len(empty), 0)
        self.assertEqual(empty.num_tensors, 0)
        self.assertEqual(empty.ldim, 1)
        self.assertEqual(empty.device.type, device)
        self.assertEqual(empty.jdata.numel(), 0)
        self.assertEqual(jt[2].jdata.tolist(), [4.0])
        self.assertEqual(jt[-1].jdata.tolist(), [4.0])
        self.assertEqual(jt[0].lshape, [2, 1])

    @parameterized.expand(devices)
    def test_slice_keeps_empty_outer_lists(self, device):
        jt = fvdb.JaggedTensor(
            [[self._t(device, 1, 2)], [], [self._t(device, 3)], [], [self._t(device, 4), self._t(device, 5)]]
        )
        self.assertEqual(jt[0:3].lshape, [[2], [], [1]])
        self.assertEqual(jt[1:2].lshape, [[]])
        self.assertEqual(jt[0:5:2].lshape, [[2], [1], [1, 1]])
        self.assertEqual(jt[1:5:2].lshape, [[], []])
        self.assertEqual(jt[1:4:2].lshape, [[], []])
        self.assertEqual(jt[3:3].lshape, [])

    @parameterized.expand(devices)
    def test_index_and_slice_zero_tensors(self, device):
        jt1 = fvdb.JaggedTensor.from_data_and_offsets(
            torch.empty(0, 3, device=device), torch.zeros(1, dtype=torch.int64, device=device)
        )
        self.assertEqual(len(jt1), 0)
        self.assertEqual(jt1[0:0].lshape, [])
        with self.assertRaises(IndexError):
            jt1[0]

        jt2 = fvdb.JaggedTensor.from_data_offsets_and_list_ids(
            torch.empty(0, 3, device=device),
            torch.zeros(1, dtype=torch.int64, device=device),
            torch.empty(0, 2, dtype=torch.int32, device=device),
            num_outer_lists=3,
        )
        self._check_structure(jt2, [[], [], []], 2)
        self.assertEqual(jt2[0:3:2].lshape, [[], []])
        self.assertEqual(tuple(jt2.eshape), (3,))

    @parameterized.expand(devices)
    def test_from_data_offsets_num_outer_lists(self, device):
        # Issue 802: a trailing empty outer list needs an explicit count
        data = torch.tensor([1, 2, 3, 4], dtype=torch.int32, device=device)
        offsets = torch.tensor([0, 2, 3, 4], device=device)
        list_ids = torch.tensor([[0, 0], [0, 1], [1, 0]], dtype=torch.int32, device=device)
        inferred = fvdb.JaggedTensor.from_data_offsets_and_list_ids(data, offsets, list_ids)
        self._check_structure(inferred, [[2, 1], [1]], 2)
        explicit = fvdb.JaggedTensor.from_data_offsets_and_list_ids(data, offsets, list_ids, num_outer_lists=3)
        self._check_structure(explicit, [[2, 1], [1], []], 2)

        # A leading empty outer list is expressed by the outer ids
        list_ids = torch.tensor([[1, 0], [1, 1], [2, 0]], dtype=torch.int32, device=device)
        leading = fvdb.JaggedTensor.from_data_offsets_and_list_ids(data, offsets, list_ids)
        self._check_structure(leading, [[], [2, 1], [1]], 2)

        # int64 list ids are accepted and cast
        jt = fvdb.JaggedTensor.from_data_offsets_and_list_ids(data, offsets, list_ids.long(), num_outer_lists=4)
        self._check_structure(jt, [[], [2, 1], [1], []], 2)

    @parameterized.expand(devices)
    def test_from_data_indices_num_outer_lists(self, device):
        data = torch.tensor([1.0, 2.0, 3.0], device=device)
        indices = torch.tensor([0, 0, 1], dtype=torch.int32, device=device)
        list_ids = torch.tensor([[0, 0], [2, 0]], dtype=torch.int32, device=device)
        jt = fvdb.JaggedTensor.from_data_indices_and_list_ids(data, indices, list_ids, 2, num_outer_lists=4)
        self._check_structure(jt, [[2], [], [1], []], 2)

        # Issue 805: zero list-id rows with num_tensors > 0 used to segfault in lshape
        with self.assertRaisesRegex(ValueError, "rows"):
            fvdb.JaggedTensor.from_data_indices_and_list_ids(
                torch.empty(0, device=device),
                torch.empty(0, dtype=torch.int32, device=device),
                torch.empty(0, 2, dtype=torch.int32, device=device),
                2,
            )

    @parameterized.expand(devices)
    def test_rejects_malformed_structure(self, device):
        # Issue 722
        data = torch.randn(100, 3, device=device)
        lids = torch.empty(0, 1, dtype=torch.int32, device=device)
        bad_offsets = {
            "non-decreasing": [0, 80, 20, 100],
            "non-decreasing ": [0, -50, 100],
            "end at": [0, 50, 10_000_000],
            "start at 0": [5, 50, 100],
        }
        for message, offsets in bad_offsets.items():
            with self.subTest(offsets=offsets):
                with self.assertRaisesRegex(ValueError, message.strip()):
                    fvdb.JaggedTensor.from_data_offsets_and_list_ids(
                        data, torch.tensor(offsets, dtype=torch.int64, device=device), lids
                    )

        offsets = torch.tensor([0, 50, 100], device=device)
        bad_list_ids = {
            "non-decreasing": [[1, 0], [0, 0]],
            "non-negative": [[-1, 0], [0, 0]],
            "count 0, 1": [[0, 0], [0, 2]],
            "less than num_outer_lists": [[0, 0], [3, 0]],
        }
        for message, list_ids in bad_list_ids.items():
            with self.subTest(list_ids=list_ids):
                with self.assertRaisesRegex(ValueError, message):
                    fvdb.JaggedTensor.from_data_offsets_and_list_ids(
                        data,
                        offsets,
                        torch.tensor(list_ids, dtype=torch.int32, device=device),
                        num_outer_lists=2,
                    )

        with self.assertRaisesRegex(ValueError, "must equal num_tensors"):
            fvdb.JaggedTensor.from_data_offsets_and_list_ids(data, offsets, lids, num_outer_lists=3)
        with self.assertRaisesRegex(ValueError, "integer dtype"):
            fvdb.JaggedTensor.from_data_offsets_and_list_ids(data, offsets.float(), lids)

        indices = torch.zeros(100, dtype=torch.int32, device=device)
        indices[50:] = 1
        with self.assertRaisesRegex(ValueError, "less than num_tensors"):
            fvdb.JaggedTensor.from_data_indices_and_list_ids(data, indices + 1, lids, 2)
        with self.assertRaisesRegex(ValueError, "non-decreasing"):
            fvdb.JaggedTensor.from_data_indices_and_list_ids(data, indices.flip(0), lids, 2)
        with self.assertRaisesRegex(ValueError, "one entry per element"):
            fvdb.JaggedTensor.from_data_indices_and_list_ids(data, indices[:10], lids, 2)

        # Malformed input is rejected before an op consumes it
        with self.assertRaises(ValueError):
            jt = fvdb.JaggedTensor.from_data_offsets_and_list_ids(
                data, torch.tensor([0, 50, 10_000_000], device=device), lids
            )
            fvdb.GridBatch.from_points(jt, voxel_sizes=0.1, origins=0.0)

    @parameterized.expand(devices)
    def test_reductions_on_empty_data(self, device):
        jt = fvdb.JaggedTensor([torch.empty(0, 3, device=device) for _ in range(3)])
        self.assertEqual(tuple(jt.jsum().jdata.shape), (3, 3))
        self.assertTrue(torch.equal(jt.jsum().jdata, torch.zeros(3, 3, device=device)))
        for vals, idxs in [jt.jmin(), jt.jmax()]:
            self.assertEqual(tuple(vals.jdata.shape), (3, 3))
            self.assertTrue(torch.all(idxs.jdata == -1))

        nested = fvdb.JaggedTensor.from_data_offsets_and_list_ids(
            torch.empty(0, 2, device=device),
            torch.zeros(3, dtype=torch.int64, device=device),
            torch.tensor([[0, 0], [2, 0]], dtype=torch.int32, device=device),
            num_outer_lists=3,
        )
        summed = nested.jsum()
        self.assertEqual(summed.lshape, [[1], [], [1]])
        self.assertEqual(len(summed), 3)

    @parameterized.expand(devices)
    def test_jcat_with_empty_inputs(self, device):
        empty = fvdb.JaggedTensor([torch.empty(0, 3, device=device), torch.empty(0, 3, device=device)])
        full = fvdb.JaggedTensor([torch.randn(2, 3, device=device), torch.randn(4, 3, device=device)])
        cat0 = fvdb.jcat([empty, full, empty], dim=0)
        self.assertEqual(cat0.lshape, [2, 4])
        self.assertTrue(torch.equal(cat0.jdata, full.jdata))

        zero = fvdb.JaggedTensor.from_data_and_offsets(
            torch.empty(0, 3, device=device), torch.zeros(1, dtype=torch.int64, device=device)
        )
        self.assertEqual(fvdb.jcat([zero, zero], dim=0).lshape, [])
        self.assertEqual(fvdb.jcat([zero, full, zero], dim=None).lshape, [2, 4])

        nested_empty = fvdb.JaggedTensor([[], []])
        nested = fvdb.JaggedTensor([[torch.randn(2, device=device)], []])
        cat_none = fvdb.jcat([nested.to(device), nested_empty.to(device)], dim=None)
        self._check_structure(cat_none, [[2], [], [], []], 2)

    @parameterized.expand(devices)
    def test_jflatten_keeps_empty_outer_lists(self, device):
        a, b = self._t(device, 1, 2), self._t(device, 3)
        for tensors, expected in [
            ([[a, b], [], [b]], [3, 0, 1]),
            ([[], [a], []], [0, 2, 0]),
            ([[], []], [0, 0]),
        ]:
            with self.subTest(expected=expected):
                flat = fvdb.JaggedTensor(tensors).to(device).jflatten(dim=1)
                self.assertEqual(flat.lshape, expected)
                self.assertEqual(len(flat), len(expected))

    @parameterized.expand(devices)
    def test_set_jdata_on_empty_nested(self, device):
        jt = fvdb.JaggedTensor([[torch.empty(0, device=device), torch.empty(0, device=device)]])
        jt.jdata = torch.empty(0, device=device)
        self.assertEqual(jt.lshape, [[0, 0]])

        jt = fvdb.JaggedTensor([[self._t(device, 1, 2)], []])
        jt.jdata = self._t(device, 5, 6)
        self.assertEqual(jt.jdata.tolist(), [5.0, 6.0])
        self.assertEqual(jt.lshape, [[2], []])

    @parameterized.expand(devices)
    def test_pickle_keeps_empty_outer_lists(self, device):
        a, b = self._t(device, 1, 2), self._t(device, 3)
        for tensors in [[[a, b], [b], []], [[], [a], []], [[], []]]:
            jt = fvdb.JaggedTensor(tensors)
            restored = pickle.loads(pickle.dumps(jt))
            self.assertEqual(len(restored), len(jt))
            self.assertEqual(restored.lshape, jt.lshape)

        flat = fvdb.JaggedTensor([a, b])
        self.assertEqual(pickle.loads(pickle.dumps(flat)).lshape, [2, 1])

    @parameterized.expand(devices)
    def test_single_tensor_structures_are_interchangeable(self, device):
        # Every way of building one tensor must store the same structure
        t = self._t(device, 1, 2, 3)
        nested = fvdb.JaggedTensor([[], [t]])
        from_offsets = fvdb.JaggedTensor.from_data_offsets_and_list_ids(
            t,
            torch.tensor([0, 3], device=device),
            torch.tensor([[1, 0]], dtype=torch.int32, device=device),
            num_outer_lists=2,
        )
        restored = pickle.loads(pickle.dumps(nested))
        for other in (from_offsets, restored):
            self.assertEqual((nested + other).jdata.tolist(), [2.0, 4.0, 6.0])

        flat = fvdb.JaggedTensor([t])
        from_indices = fvdb.JaggedTensor.from_data_and_indices(t, torch.zeros(3, dtype=torch.int32, device=device), 1)
        self.assertEqual((flat + from_indices).jdata.tolist(), [2.0, 4.0, 6.0])

    @parameterized.expand(devices)
    def test_jcat_single_mask_preserves_indexing(self, device):
        # Explicit ldim-1 list ids and the empty form must index the same tensor
        x = fvdb.JaggedTensor.from_data_offsets_and_list_ids(
            torch.tensor([10.0, 20.0], device=device),
            torch.tensor([0, 1, 2], device=device),
            torch.tensor([[0], [1]], dtype=torch.int32, device=device),
        )
        mask = x.jagged_like(torch.tensor([True, True], device=device))
        expected = x[mask]
        actual = x[fvdb.jcat([mask], dim=None)]
        self.assertEqual(actual.lshape, expected.lshape)
        self.assertTrue(torch.equal(actual.jdata, expected.jdata))
        self.assertEqual(x.jlidx.shape, (0, 1))

    @parameterized.expand(devices)
    def test_jcat_dim0_result_and_indices_roundtrip(self, device):
        # jcat along dim 0 writes a full jidx, which must not leak into a single-tensor result
        a = fvdb.JaggedTensor.from_tensor(torch.tensor([1.0, 2.0], device=device))
        concatenated = fvdb.jcat([a, a], dim=0)
        rebuilt = fvdb.JaggedTensor.from_data_and_indices(
            concatenated.jdata, concatenated.jidx, num_tensors=concatenated.num_tensors
        )
        actual = concatenated + rebuilt
        self.assertEqual(actual.lshape, concatenated.lshape)
        self.assertTrue(torch.equal(actual.jdata, 2 * concatenated.jdata))

    def test_structure_tensors_move_to_data_device(self):
        if not torch.cuda.is_available():
            self.skipTest("CUDA is required")
        data = torch.arange(5.0, device="cuda")
        jt = fvdb.JaggedTensor.from_data_and_offsets(data, torch.tensor([0, 3, 5]))
        self.assertEqual(jt.lshape, [3, 2])
        self.assertEqual(jt.joffsets.device.type, "cuda")
        jt = fvdb.JaggedTensor.from_data_and_indices(data, torch.tensor([0, 0, 0, 1, 1], dtype=torch.int32), 2)
        self.assertEqual(jt.lshape, [3, 2])
        jt = fvdb.JaggedTensor.from_data_offsets_and_list_ids(
            data, torch.tensor([0, 3, 5]), torch.tensor([[0, 0], [2, 0]]), num_outer_lists=3
        )
        self.assertEqual(jt.lshape, [[3], [], [2]])

    def test_rejects_malformed_host_structure_for_cuda_data(self):
        # Host-built structure is validated on the host before it moves to the data device
        if not torch.cuda.is_available():
            self.skipTest("CUDA is required")
        data = torch.randn(100, 3, device="cuda")
        with self.assertRaisesRegex(ValueError, "non-decreasing"):
            fvdb.JaggedTensor.from_data_and_offsets(data, torch.tensor([0, 80, 20, 100]))
        with self.assertRaisesRegex(ValueError, "end at"):
            fvdb.JaggedTensor.from_data_and_offsets(data, torch.tensor([0, 50, 10_000_000]))
        with self.assertRaisesRegex(ValueError, "less than num_outer_lists"):
            fvdb.JaggedTensor.from_data_offsets_and_list_ids(
                data, torch.tensor([0, 50, 100]), torch.tensor([[0, 0], [3, 0]]), num_outer_lists=2
            )

    @parameterized.expand(devices)
    def test_validates_large_structures(self, device):
        # More entries than one block checks, so CUDA takes the multi-block path
        n = 200_000
        data = torch.randn(n, device=device)
        indices = torch.repeat_interleave(torch.arange(4, device=device, dtype=torch.int32), n // 4)
        self.assertEqual(fvdb.JaggedTensor.from_data_and_indices(data, indices, 4).lshape, [n // 4] * 4)
        bad = indices.clone()
        bad[n - 10] = 0
        with self.assertRaisesRegex(ValueError, "non-decreasing"):
            fvdb.JaggedTensor.from_data_and_indices(data, bad, 4)

        offsets = torch.arange(0, n + 1, 2, device=device, dtype=torch.int64)
        self.assertEqual(fvdb.JaggedTensor.from_data_and_offsets(data, offsets).num_tensors, n // 2)
        bad_offsets = offsets.clone()
        bad_offsets[-2] = n + 5
        with self.assertRaisesRegex(ValueError, "non-decreasing"):
            fvdb.JaggedTensor.from_data_and_offsets(data, bad_offsets)

    @parameterized.expand(devices)
    def test_from_indices_with_empty_tensors(self, device):
        data = torch.arange(4.0, device=device)
        indices = torch.tensor([0, 0, 2, 2], dtype=torch.int32, device=device)
        jt = fvdb.JaggedTensor.from_data_and_indices(data, indices, 4)
        self.assertEqual(jt.joffsets.tolist(), [0, 2, 2, 4, 4])
        self.assertEqual(jt.lshape, [2, 0, 2, 0])

        empty = fvdb.JaggedTensor.from_data_and_indices(
            torch.empty(0, 3, device=device), torch.empty(0, dtype=torch.int32, device=device), 3
        )
        self.assertEqual(empty.lshape, [0, 0, 0])

    @parameterized.expand(devices)
    def test_ldim1_list_ids_values_are_not_checked(self, device):
        # Older slicing kept un-rebased ldim-1 list ids, which old pickles may still contain
        jt = fvdb.JaggedTensor.from_data_offsets_and_list_ids(
            self._t(device, 1, 2, 3),
            torch.tensor([0, 1, 3], device=device),
            torch.tensor([[4], [5]], dtype=torch.int32, device=device),
        )
        self.assertEqual(jt.lshape, [1, 2])

    @parameterized.expand(devices)
    def test_rejects_structure_values_that_overflow_int32(self, device):
        # int64 values past the int32 range must not wrap into valid ones
        data = torch.zeros(2, device=device)
        with self.assertRaisesRegex(ValueError, "must fit"):
            fvdb.JaggedTensor.from_data_and_indices(data, torch.tensor([0, 2**32 + 1], device=device), 2)
        with self.assertRaisesRegex(ValueError, "must fit"):
            fvdb.JaggedTensor.from_data_offsets_and_list_ids(
                data,
                torch.tensor([0, 1, 2], device=device),
                torch.tensor([[0, 0], [2**32, 0]], device=device),
                num_outer_lists=2,
            )
        jt = fvdb.JaggedTensor.from_data_and_indices(data, torch.tensor([0, 1], device=device), 2)
        self.assertEqual(jt.lshape, [1, 1])

    @parameterized.expand(devices)
    def test_strided_structure_tensors_are_stored_contiguous(self, device):
        data = torch.arange(3.0, device=device)
        offsets = torch.tensor([0, 9, 1, 9, 3, 9], device=device)[::2]
        jt = fvdb.JaggedTensor.from_data_and_offsets(data, offsets)
        self.assertTrue(jt.joffsets.is_contiguous())
        self.assertEqual(fvdb.jcat([jt, jt], dim=0).lshape, [2, 4])

    def test_from_offsets_inside_cuda_graph_capture(self):
        # Graph capture cannot sync, so validation is skipped there
        if not torch.cuda.is_available():
            self.skipTest("CUDA is required")
        if os.environ.get("PYTORCH_NO_CUDA_MEMORY_CACHING", "0") != "0":
            self.skipTest("CUDA graph capture needs the caching allocator")
        data = torch.arange(5.0, device="cuda")
        offsets = torch.tensor([0, 3, 5], device="cuda")
        list_ids = torch.tensor([[0, 0], [1, 0]], dtype=torch.int32, device="cuda")
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            fvdb.JaggedTensor.from_data_and_offsets(data, offsets)
        torch.cuda.current_stream().wait_stream(stream)

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            jt = fvdb.JaggedTensor.from_data_and_offsets(data, offsets)
            out = jt.jdata * 2
        graph.replay()
        torch.cuda.synchronize()
        self.assertEqual(out.tolist(), [0.0, 2.0, 4.0, 6.0, 8.0])
        self.assertEqual(jt.lshape, [3, 2])

        with self.assertRaisesRegex(ValueError, "num_outer_lists is required"):
            with torch.cuda.graph(torch.cuda.CUDAGraph()):
                fvdb.JaggedTensor.from_data_offsets_and_list_ids(data, offsets, list_ids)

    def test_jcat_dim0_jidx(self):
        # Issue 811: CUDA wrote jidx at the wrong position
        if not torch.cuda.is_available():
            self.skipTest("CUDA is required")
        a = fvdb.JaggedTensor([torch.arange(3.0).cuda(), torch.arange(2.0).cuda()])
        b = fvdb.JaggedTensor([torch.arange(1.0).cuda(), torch.arange(4.0).cuda()])
        c = fvdb.jcat([a, b], dim=0)
        self.assertEqual(c.joffsets.tolist(), [0, 4, 10])
        self.assertEqual(c.jidx.tolist(), [0] * 4 + [1] * 6)
        self.assertEqual(c.jdata.tolist(), [0.0, 1.0, 2.0, 0.0, 0.0, 1.0, 0.0, 1.0, 2.0, 3.0])


class TestLShapeKnownOnHost(unittest.TestCase):
    """Constructors that hold the list sizes on the host fill the lshape cache (issue #914), so
    reading lshape, on the result or on a jagged_like of it, costs no device-to-host copy."""

    def setUp(self):
        if not torch.cuda.is_available():
            self.skipTest("CUDA is required")
        self.device = torch.device("cuda")

    def _assert_lshape_without_sync(self, jt, expected):
        derived = jt.jagged_like(jt.jdata + 1)
        torch.cuda.synchronize()
        torch.cuda.set_sync_debug_mode("error")
        try:
            lshape = jt.lshape
            derived_lshape = derived.jagged_like(derived.jdata).lshape
        finally:
            torch.cuda.set_sync_debug_mode("default")
        self.assertEqual(lshape, expected)
        self.assertEqual(derived_lshape, expected)

    def _rand(self, n):
        return torch.rand(n, 3, device=self.device)

    def test_single_tensor(self):
        self._assert_lshape_without_sync(fvdb.JaggedTensor(self._rand(5)), [5])

    def test_list_of_tensors(self):
        self._assert_lshape_without_sync(fvdb.JaggedTensor([self._rand(4)]), [4])
        self._assert_lshape_without_sync(fvdb.JaggedTensor([self._rand(4), self._rand(0), self._rand(2)]), [4, 0, 2])

    def test_list_of_lists_of_tensors(self):
        self._assert_lshape_without_sync(fvdb.JaggedTensor([[self._rand(3)]]), [[3]])
        jt = fvdb.JaggedTensor([[self._rand(3), self._rand(1)], [], [self._rand(2)]])
        self._assert_lshape_without_sync(jt, [[3, 1], [], [2]])

    def test_lsizes(self):
        self._assert_lshape_without_sync(fvdb.JaggedTensor.from_ones([6], [2], device=self.device), [6])
        self._assert_lshape_without_sync(fvdb.JaggedTensor.from_zeros([2, 0, 5], [2], device=self.device), [2, 0, 5])
        self._assert_lshape_without_sync(fvdb.JaggedTensor.from_ones([[6]], [2], device=self.device), [[6]])
        jt = fvdb.JaggedTensor.from_rand([[2, 3], [], [1]], [2], device=self.device)
        self._assert_lshape_without_sync(jt, [[2, 3], [], [1]])

    def test_grid_jagged_like(self):
        points = fvdb.JaggedTensor([torch.randn(n, 3, device=self.device) for n in (200, 50, 120)])
        grid = fvdb.GridBatch.from_points(points, voxel_sizes=0.1)
        feats = grid.jagged_like(torch.rand(grid.total_voxels, 8, device=self.device))
        expected = torch.diff(feats.joffsets).tolist()
        self.assertEqual(expected, grid.num_voxels.tolist())
        self._assert_lshape_without_sync(feats, expected)

        data = torch.rand(grid.total_voxels, device=self.device)
        torch.cuda.synchronize()
        torch.cuda.set_sync_debug_mode("error")
        try:
            lshape = grid.jagged_like(data).lshape
        finally:
            torch.cuda.set_sync_debug_mode("default")
        self.assertEqual(lshape, expected)


class TestLShapeMatchesOffsets(unittest.TestCase):
    """The lshape that constructors store from host sizes (issue #914) equals the lshape computed
    from the offsets and list ids of the same JaggedTensor, including empty structures."""

    devices = [["cpu"], ["cuda"]]

    def _assert_matches_offsets(self, jt, num_outer_lists, expected):
        # from_data_offsets_and_list_ids starts with no stored sizes, so its lshape is computed from
        # the structure tensors.
        cold = fvdb.JaggedTensor.from_data_offsets_and_list_ids(
            jt.jdata, jt.joffsets, jt.jlidx, num_outer_lists=num_outer_lists
        )
        self.assertEqual(cold.lshape, expected)
        self.assertEqual(jt.lshape, expected)

    def _rand(self, device, n):
        return torch.rand(n, 2, device=device)

    def test_empty_list(self):
        self._assert_matches_offsets(fvdb.JaggedTensor([]), 0, [])

    @parameterized.expand(devices)
    def test_constructors(self, device):
        if device == "cuda" and not torch.cuda.is_available():
            self.skipTest("CUDA is required")
        r = lambda n: self._rand(device, n)
        self._assert_matches_offsets(fvdb.JaggedTensor(r(4)), 1, [4])
        self._assert_matches_offsets(fvdb.JaggedTensor([r(0)]), 1, [0])
        self._assert_matches_offsets(fvdb.JaggedTensor([r(3), r(0), r(2)]), 3, [3, 0, 2])
        self._assert_matches_offsets(fvdb.JaggedTensor([[], []]), 2, [[], []])
        self._assert_matches_offsets(fvdb.JaggedTensor([[r(2)]]), 1, [[2]])
        self._assert_matches_offsets(fvdb.JaggedTensor([[r(1)], [], [r(2), r(0)]]), 3, [[1], [], [2, 0]])
        self._assert_matches_offsets(fvdb.JaggedTensor([[r(1)], []]), 2, [[1], []])
        self._assert_matches_offsets(fvdb.JaggedTensor.from_zeros([], device=device), 0, [])
        self._assert_matches_offsets(fvdb.JaggedTensor.from_zeros([5], device=device), 1, [5])
        self._assert_matches_offsets(fvdb.JaggedTensor.from_zeros([2, 0, 3], device=device), 3, [2, 0, 3])
        self._assert_matches_offsets(fvdb.JaggedTensor.from_zeros([[4]], device=device), 1, [[4]])
        self._assert_matches_offsets(
            fvdb.JaggedTensor.from_zeros([[2, 1], [], [3]], device=device), 3, [[2, 1], [], [3]]
        )

    @parameterized.expand(devices)
    def test_grid_views(self, device):
        if device == "cuda" and not torch.cuda.is_available():
            self.skipTest("CUDA is required")
        gen = torch.Generator(device="cpu").manual_seed(0)
        points = fvdb.JaggedTensor([torch.randn(n, 3, generator=gen).to(device) for n in (200, 50, 120)])
        grid = fvdb.GridBatch.from_points(points, voxel_sizes=0.1)
        for view in (grid, grid[1:], grid[[2, 0]], grid[1]):
            jt = view.jagged_like(torch.rand(view.total_voxels, device=device))
            self._assert_matches_offsets(jt, view.grid_count, view.num_voxels.tolist())

    def test_zero_dim_tensor_matches_list_form(self):
        scalar = torch.tensor(3.0)
        jt = fvdb.JaggedTensor(scalar)
        self.assertEqual(jt.jdata.shape, fvdb.JaggedTensor([scalar]).jdata.shape)
        self._assert_matches_offsets(jt, 1, [1])

    @parameterized.expand(devices)
    def test_negative_lsizes_raise_value_error(self, device):
        if device == "cuda" and not torch.cuda.is_available():
            self.skipTest("CUDA is required")
        with self.assertRaises(ValueError):
            fvdb.JaggedTensor.from_zeros([5, -2], device=device)
        with self.assertRaises(ValueError):
            fvdb.JaggedTensor.from_zeros([[5], [-2]], device=device)


if __name__ == "__main__":
    unittest.main()
