# Copyright Contributors to the OpenVDB Project
# SPDX-License-Identifier: Apache-2.0
#
import itertools
import math
import pickle
import unittest

import numpy as np
import torch
from parameterized import parameterized

import fvdb
from fvdb import GridBatch, JaggedTensor
from fvdb.utils.tests import (
    dtype_to_atol,
    make_dense_grid_batch_and_jagged_point_data,
    make_grid_batch_and_jagged_point_data,
)

from . import expand_tests

all_device_dtype_combos = [
    ["cuda", torch.float16],
    ["cpu", torch.float32],
    ["cuda", torch.float32],
    ["cpu", torch.float64],
    ["cuda", torch.float64],
]

bfloat16_combos = [["cuda", torch.bfloat16]]


class TestBasicOps(unittest.TestCase):
    def setUp(self):
        torch.random.manual_seed(0)
        np.random.seed(0)

    @parameterized.expand(["cpu", "cuda"])
    def test_dilate_grid(self, device):
        def get_point_list(npc: list, device: torch.device | str) -> list[torch.Tensor]:
            batch_size = len(npc)
            plist = []
            for i in range(batch_size):
                ni = npc[i]
                plist.append(torch.randn((ni, 3), dtype=torch.float32, device=device, requires_grad=False))
            return plist

        batch_size = 2
        vxl_size = 0.4
        npc = torch.randint(low=0, high=1000, size=(batch_size,), device=device).tolist()
        plist = get_point_list(npc, device)
        pc_jagged = fvdb.JaggedTensor(plist)
        grid_batch = fvdb.GridBatch.from_points(pc_jagged, voxel_sizes=[[vxl_size] * 3] * batch_size)

        d_amt = 2
        dilated_grid_batch = grid_batch.dilated_grid(d_amt)
        expected_ijk = []
        for i in range(batch_size):
            ijk_i = grid_batch.ijk[i].jdata
            if ijk_i.numel() == 0:
                expected_ijk.append(ijk_i)
            else:
                dilated_ijk_i = torch.cat(
                    [
                        ijk_i + torch.tensor([[a, b, c]]).to(ijk_i)
                        for (a, b, c) in itertools.product(range(-d_amt, d_amt + 1), repeat=3)
                    ],
                    dim=0,
                )
                expected_ijk.append(dilated_ijk_i)
        expected_ijk = fvdb.JaggedTensor(expected_ijk)

        expected_grid = fvdb.GridBatch.from_ijk(
            expected_ijk, voxel_sizes=grid_batch.voxel_sizes, origins=grid_batch.origins
        )

        self.assertTrue(torch.equal(dilated_grid_batch.ijk.jdata, expected_grid.ijk.jdata))

    @parameterized.expand(["cpu", "cuda"])
    def test_dilate_grid_zero(self, device):
        pts = torch.randn(500, 3, device=device, dtype=torch.float32)
        grid = fvdb.GridBatch.from_points(fvdb.JaggedTensor(pts), voxel_sizes=0.3)
        dilated_grid = grid.dilated_grid(0)
        self.assertTrue(torch.equal(grid.ijk.jdata, dilated_grid.ijk.jdata))

    @parameterized.expand(["cpu", "cuda"])
    def test_merge_grids(self, device):
        def get_point_list(npc: list, device: torch.device | str) -> list[torch.Tensor]:
            batch_size = len(npc)
            plist = []
            for i in range(batch_size):
                ni = npc[i]
                plist.append(torch.randn((ni, 3), dtype=torch.float32, device=device, requires_grad=False))
            return plist

        batch_size = 2
        vxl_size = 0.4
        npc = torch.randint(low=0, high=1000, size=(batch_size,), device=device).tolist()
        plist = get_point_list(npc, device)
        pc_jagged = fvdb.JaggedTensor(plist)
        grid_batch1 = fvdb.GridBatch.from_points(pc_jagged, voxel_sizes=[[vxl_size] * 3] * batch_size)
        npc = torch.randint(low=0, high=1000, size=(batch_size,), device=device).tolist()
        plist = get_point_list(npc, device)
        pc_jagged = fvdb.JaggedTensor(plist)
        grid_batch2 = fvdb.GridBatch.from_points(pc_jagged, voxel_sizes=[[vxl_size] * 3] * batch_size)

        merged_grid_batch = grid_batch1.merged_grid(grid_batch2)
        expected_ijk = []
        for i in range(batch_size):
            ijk1_i = grid_batch1.ijk[i].jdata
            ijk2_i = grid_batch2.ijk[i].jdata
            ijk_union = torch.cat([ijk1_i, ijk2_i])
            expected_ijk.append(ijk_union)
        expected_ijk = fvdb.JaggedTensor(expected_ijk)

        expected_grid = fvdb.GridBatch.from_ijk(
            expected_ijk, voxel_sizes=grid_batch1.voxel_sizes, origins=grid_batch1.origins
        )

        self.assertTrue(torch.equal(merged_grid_batch.ijk.jdata, expected_grid.ijk.jdata))

    @parameterized.expand(["cpu", "cuda"])
    def test_merge_empty_grids(self, device):
        def get_point_list(npc: list, device: torch.device | str) -> list[torch.Tensor]:
            batch_size = len(npc)
            plist = []
            for i in range(batch_size):
                ni = npc[i]
                plist.append(torch.randn((ni, 3), dtype=torch.float32, device=device, requires_grad=False))
            return plist

        batch_size = 2
        vxl_size = 0.4
        npc = torch.randint(low=0, high=1000, size=(batch_size,), device=device).tolist()
        plist = get_point_list(npc, device)
        pc_jagged = fvdb.JaggedTensor(plist)
        grid_batch1 = fvdb.GridBatch.from_points(pc_jagged, voxel_sizes=[[vxl_size] * 3] * batch_size)
        npc = torch.zeros(size=(batch_size,), dtype=torch.int32, device=device).tolist()
        plist = get_point_list(npc, device)
        pc_jagged = fvdb.JaggedTensor(plist)
        grid_batch2 = fvdb.GridBatch.from_points(pc_jagged, voxel_sizes=[[vxl_size] * 3] * batch_size)

        # Merge non-empty gridbatch against an empty one
        merged_grid_batch = grid_batch1.merged_grid(grid_batch2)
        self.assertTrue(torch.equal(merged_grid_batch.ijk.jdata, grid_batch1.ijk.jdata))

        # Merge empty gridbatch against a non-empty one
        merged_grid_batch = grid_batch2.merged_grid(grid_batch1)
        self.assertTrue(torch.equal(merged_grid_batch.ijk.jdata, grid_batch1.ijk.jdata))

        # Merge empty gridbatch against a non-empty one
        merged_grid_batch = grid_batch2.merged_grid(grid_batch2)
        self.assertTrue(torch.equal(merged_grid_batch.ijk.jdata, grid_batch2.ijk.jdata))

    @parameterized.expand(["cpu", "cuda"])
    def test_prune_grids(self, device):
        def get_point_list(npc: list, device: torch.device | str) -> list[torch.Tensor]:
            batch_size = len(npc)
            plist = []
            for i in range(batch_size):
                ni = npc[i]
                plist.append(torch.randn((ni, 3), dtype=torch.float32, device=device, requires_grad=False))
            return plist

        batch_size = 2
        vxl_size = 0.4
        npc = torch.randint(low=0, high=1000, size=(batch_size,), device=device).tolist()
        plist = get_point_list(npc, device)
        pc_jagged = fvdb.JaggedTensor(plist)
        grid_batch = fvdb.GridBatch.from_points(pc_jagged, voxel_sizes=[[vxl_size] * 3] * batch_size)

        mask = grid_batch.jagged_like(torch.rand(grid_batch.total_voxels, device=device) > 0.5)

        pruned_grid_batch = grid_batch.pruned_grid(mask)
        expected_ijk = []
        for i in range(batch_size):
            ijk_i = grid_batch.ijk[i].jdata
            ijk_pruned = ijk_i[mask[i].jdata]
            expected_ijk.append(ijk_pruned)
        expected_ijk = fvdb.JaggedTensor(expected_ijk)

        expected_grid = fvdb.GridBatch.from_ijk(
            expected_ijk, voxel_sizes=grid_batch.voxel_sizes, origins=grid_batch.origins
        )

        self.assertTrue(torch.equal(pruned_grid_batch.ijk.jdata, expected_grid.ijk.jdata))

    @parameterized.expand(["cpu", "cuda"])
    def test_prune_grids_empty(self, device):
        def get_point_list(npc: list, device: torch.device | str) -> list[torch.Tensor]:
            batch_size = len(npc)
            plist = []
            for i in range(batch_size):
                ni = npc[i]
                plist.append(torch.randn((ni, 3), dtype=torch.float32, device=device, requires_grad=False))
            return plist

        batch_size = 2
        vxl_size = 0.4
        npc = torch.randint(low=0, high=1000, size=(batch_size,), device=device).tolist()
        plist = get_point_list(npc, device)
        pc_jagged = fvdb.JaggedTensor(plist)
        grid_batch = fvdb.GridBatch.from_points(pc_jagged, voxel_sizes=[[vxl_size] * 3] * batch_size)

        # Case 1: one tensor is empty
        mask = grid_batch.jagged_like(torch.rand(grid_batch.total_voxels, device=device) > 0.5)
        mask[0].jdata = torch.zeros_like(mask[0].jdata, dtype=torch.bool)
        pruned_grid_batch = grid_batch.pruned_grid(mask)
        expected_ijk = []
        for i in range(batch_size):
            ijk_i = grid_batch.ijk[i].jdata
            ijk_pruned = ijk_i[mask[i].jdata]
            expected_ijk.append(ijk_pruned)
        expected_ijk = fvdb.JaggedTensor(expected_ijk)
        expected_grid = fvdb.GridBatch.from_ijk(
            expected_ijk, voxel_sizes=grid_batch.voxel_sizes, origins=grid_batch.origins
        )
        self.assertTrue(torch.equal(pruned_grid_batch.ijk.jdata, expected_grid.ijk.jdata))

        # Case 2: the other tensor is empty
        mask = grid_batch.jagged_like(torch.rand(grid_batch.total_voxels, device=device) > 0.5)
        mask[1].jdata = torch.zeros_like(mask[1].jdata, dtype=torch.bool)
        pruned_grid_batch = grid_batch.pruned_grid(mask)
        expected_ijk = []
        for i in range(batch_size):
            ijk_i = grid_batch.ijk[i].jdata
            ijk_pruned = ijk_i[mask[i].jdata]
            expected_ijk.append(ijk_pruned)
        expected_ijk = fvdb.JaggedTensor(expected_ijk)
        expected_grid = fvdb.GridBatch.from_ijk(
            expected_ijk, voxel_sizes=grid_batch.voxel_sizes, origins=grid_batch.origins
        )
        self.assertTrue(torch.equal(pruned_grid_batch.ijk.jdata, expected_grid.ijk.jdata))

        # Case 3: both tensors are empty
        mask = grid_batch.jagged_like(torch.zeros(grid_batch.total_voxels, device=device, dtype=torch.bool))
        pruned_grid_batch = grid_batch.pruned_grid(mask)
        expected_ijk = []
        for i in range(batch_size):
            ijk_i = grid_batch.ijk[i].jdata
            ijk_pruned = ijk_i[mask[i].jdata]
            expected_ijk.append(ijk_pruned)
        expected_ijk = fvdb.JaggedTensor(expected_ijk)
        expected_grid = fvdb.GridBatch.from_ijk(
            expected_ijk, voxel_sizes=grid_batch.voxel_sizes, origins=grid_batch.origins
        )
        self.assertTrue(torch.equal(pruned_grid_batch.ijk.jdata, expected_grid.ijk.jdata))

    @expand_tests(all_device_dtype_combos)
    def test_refine_1x_with_mask(self, device, dtype):
        def get_point_list(npc: list, device: torch.device | str) -> list[torch.Tensor]:
            batch_size = len(npc)
            plist = []
            for i in range(batch_size):
                ni = npc[i]
                plist.append(torch.randn((ni, 3), dtype=torch.float32, device=device, requires_grad=False))
            return plist

        batch_size = 5
        vxl_size = 0.4
        npc = torch.randint(low=0, high=100, size=(batch_size,), device=device).tolist()
        plist = get_point_list(npc, device)
        pc_jagged = fvdb.JaggedTensor(plist)
        grid_batch = fvdb.GridBatch.from_points(pc_jagged, voxel_sizes=[[vxl_size] * 3] * batch_size)

        random_mask = (
            torch.randn(grid_batch.total_voxels, device=device)
        ) > 0.5  # random mask that selects voxels randomly from different grids
        random_mask = grid_batch.jagged_like(random_mask)
        filtered_grid_batch = grid_batch.refined_grid(1, random_mask)
        sum = 0
        for i in range(batch_size):
            si = grid_batch.joffsets[i]
            ei = grid_batch.joffsets[i + 1]
            ri = random_mask.jdata[si:ei]
            self.assertEqual(ri.sum().item(), filtered_grid_batch.num_voxels_at(i))
            sum += torch.sum(ri)

        self.assertEqual(sum, torch.sum(random_mask.jdata))
        self.assertEqual(torch.sum(random_mask.jdata), filtered_grid_batch.total_voxels)
        print(f"Random mask unbound: {random_mask.unbind()}")
        print(f"Random mask: {random_mask.int().jdata}")
        print(f"Filtered grid batch: {filtered_grid_batch.num_voxels.int()}")

        self.assertTrue(
            torch.all(random_mask.int().jsum().jdata == filtered_grid_batch.num_voxels.int()).item(),
        )

    @parameterized.expand(["cpu", "cuda"])
    def test_is_same(self, device):
        grid = GridBatch.from_dense(3, [16, 16, 16], [0, 0, 0], voxel_sizes=1.0 / 16, origins=[0, 0, 0], device=device)
        self.assertTrue(grid.total_voxels == 3 * 16**3)

        grid2 = GridBatch.from_dense(3, [16, 16, 16], [0, 0, 0], voxel_sizes=1.0 / 16, origins=[0, 0, 0], device=device)
        self.assertFalse(grid.is_same(grid2))
        self.assertNotEqual(grid.address, grid2.address)

    @expand_tests(all_device_dtype_combos)
    def test_voxel_neighborhood(self, device, dtype):
        randvox = torch.randint(0, 256, size=(10_000, 3), dtype=torch.int32).to(device)
        randvox = torch.cat(
            [randvox, randvox + torch.ones(1, 3).to(randvox)], dim=0
        )  # Ensure there are always neighbors

        grid = GridBatch.from_ijk(fvdb.JaggedTensor(randvox))

        gt_nhood = torch.zeros((randvox.shape[0], 3, 3, 3), dtype=torch.int32).to(device)
        for i in range(3):
            for j in range(3):
                for k in range(3):
                    off = torch.tensor([[i - 1, j - 1, k - 1]]).to(randvox)
                    nh_ijk = randvox + off
                    idx = grid.ijk_to_index(fvdb.JaggedTensor(nh_ijk)).jdata
                    mask = grid.coords_in_grid(fvdb.JaggedTensor(nh_ijk)).jdata
                    gt_nhood[:, i, j, k] = torch.where(mask, idx, -torch.ones_like(idx))

        nhood = grid.neighbor_indexes(fvdb.JaggedTensor(randvox), 1, 0).jdata

        self.assertTrue(torch.equal(nhood, gt_nhood))

    @expand_tests(all_device_dtype_combos)
    def test_world_to_dual(self, device, dtype):
        vox_size = np.random.rand() * 0.1 + 0.05
        vox_origin = torch.rand(3).to(device).to(dtype)

        pts = torch.randn(10000, 3).to(device=device, dtype=dtype)

        grid = GridBatch.from_points(fvdb.JaggedTensor(pts), voxel_sizes=vox_size, origins=vox_origin)
        grid = grid.dilated_grid(1)
        grid = grid.dual_grid()

        target_dual_coordinates = ((pts - vox_origin) / vox_size) + 0.5
        pred_dual_coordinates = grid.world_to_voxel(fvdb.JaggedTensor(pts)).jdata

        self.assertTrue(
            torch.allclose(pred_dual_coordinates, target_dual_coordinates, atol=dtype_to_atol(dtype)),
            f"max_diff = {torch.abs(pred_dual_coordinates - target_dual_coordinates).max()}",
        )

    @expand_tests(all_device_dtype_combos)
    def test_world_to_primal(self, device, dtype):
        vox_size = np.random.rand() * 0.1 + 0.05
        vox_origin = torch.rand(3).to(device).to(dtype)

        pts = torch.randn(10000, 3).to(device=device, dtype=dtype)

        grid = GridBatch.from_points(fvdb.JaggedTensor(pts), voxel_sizes=vox_size, origins=vox_origin)
        grid = grid.dilated_grid(1)

        target_primal_coordinates = (pts - vox_origin) / vox_size
        pred_primal_coordinates = grid.world_to_voxel(fvdb.JaggedTensor(pts)).jdata

        self.assertTrue(torch.allclose(target_primal_coordinates, pred_primal_coordinates, atol=dtype_to_atol(dtype)))

    @expand_tests(all_device_dtype_combos)
    def test_world_to_dual_grad(self, device, dtype):
        vox_size = np.random.rand() * 0.1 + 0.05
        vox_origin = torch.rand(3).to(device).to(dtype)

        pts = torch.randn(10000, 3).to(device=device, dtype=dtype)
        pts.requires_grad = True

        grid = GridBatch.from_points(fvdb.JaggedTensor(pts), voxel_sizes=vox_size, origins=vox_origin)
        grid = grid.dilated_grid(1)
        grid = grid.dual_grid()

        pred_dual_coordinates = grid.world_to_voxel(fvdb.JaggedTensor(pts)).jdata
        grad_out = torch.rand_like(pred_dual_coordinates)
        pred_dual_coordinates.backward(grad_out)

        assert pts.grad is not None  # Removes type errors with .grad
        pred_grad = pts.grad.clone()

        pts.grad.zero_()
        self.assertFalse(torch.equal(pred_grad, torch.zeros_like(pred_grad)))
        self.assertTrue(torch.equal(pts.grad, torch.zeros_like(pts.grad)))

        target_dual_coordinates = ((pts - vox_origin) / vox_size) + 0.5
        target_dual_coordinates.backward(grad_out)

        self.assertTrue(torch.allclose(pred_dual_coordinates, target_dual_coordinates, atol=dtype_to_atol(dtype)))
        self.assertTrue(torch.allclose(pts.grad, pred_grad, atol=dtype_to_atol(dtype)))

    @expand_tests(all_device_dtype_combos)
    def test_world_to_primal_grad(self, device, dtype):
        vox_size = np.random.rand() * 0.1 + 0.05
        vox_origin = torch.rand(3).to(device).to(dtype)

        pts = torch.randn(10000, 3).to(device=device, dtype=dtype)
        pts.requires_grad = True

        grid = GridBatch.from_points(fvdb.JaggedTensor(pts), voxel_sizes=vox_size, origins=vox_origin)
        grid = grid.dilated_grid(1)

        pred_primal_coordinates = grid.world_to_voxel(fvdb.JaggedTensor(pts)).jdata
        grad_out = torch.rand_like(pred_primal_coordinates)
        pred_primal_coordinates.backward(grad_out)

        assert pts.grad is not None  # Removes type errors with .grad
        pred_grad = pts.grad.clone()

        pts.grad.zero_()
        self.assertTrue(not torch.equal(pred_grad, torch.zeros_like(pred_grad)))
        self.assertTrue(torch.equal(pts.grad, torch.zeros_like(pts.grad)))

        target_primal_coordinates = (pts - vox_origin) / vox_size
        target_primal_coordinates.backward(grad_out)

        self.assertTrue(torch.allclose(target_primal_coordinates, pred_primal_coordinates, atol=dtype_to_atol(dtype)))
        # diff_idxs = torch.where(~torch.isclose(pts.grad, pred_grad, atol=dtype_to_atol(dtype)))
        self.assertTrue(torch.allclose(pts.grad, pred_grad, atol=dtype_to_atol(dtype)))

    @expand_tests(all_device_dtype_combos)
    def test_to_primal_to_world(self, device, dtype):
        vox_size = np.random.rand() * 0.1 + 0.05
        vox_origin = torch.rand(3).to(device).to(dtype)

        pts = torch.randn(10000, 3).to(device=device, dtype=dtype)
        grid_pts = torch.randint_like(pts, -100, 100).to(dtype) + torch.randn_like(pts)

        grid = GridBatch.from_points(fvdb.JaggedTensor(pts), voxel_sizes=vox_size, origins=vox_origin)
        grid = grid.dilated_grid(1)

        target_world_pts = (grid_pts * vox_size) + vox_origin
        pred_world_pts = grid.voxel_to_world(fvdb.JaggedTensor(grid_pts)).jdata

        self.assertTrue(torch.allclose(target_world_pts, pred_world_pts, atol=dtype_to_atol(dtype)))

    @expand_tests(all_device_dtype_combos)
    def test_to_dual_to_world(self, device, dtype):
        vox_size = np.random.rand() * 0.1 + 0.05
        vox_origin = torch.rand(3).to(device).to(dtype)

        pts = torch.randn(10000, 3).to(device=device, dtype=dtype)
        grid_pts = torch.randint_like(pts, -100, 100).to(dtype) + torch.randn_like(pts)

        grid = GridBatch.from_points(fvdb.JaggedTensor(pts), voxel_sizes=vox_size, origins=vox_origin)
        grid = grid.dilated_grid(1)
        grid = grid.dual_grid()

        target_world_pts = ((grid_pts - 0.5) * vox_size) + vox_origin
        pred_world_pts = grid.voxel_to_world(fvdb.JaggedTensor(grid_pts)).jdata

        self.assertTrue(torch.allclose(target_world_pts, pred_world_pts, atol=dtype_to_atol(dtype)))

    @expand_tests(all_device_dtype_combos)
    def test_to_primal_to_world_grad(self, device, dtype):
        vox_size = np.random.rand() * 0.1 + 0.05
        vox_origin = torch.rand(3).to(device).to(dtype)

        pts = torch.randn(10000, 3).to(device=device, dtype=dtype)
        grid_pts = torch.randint_like(pts, -100, 100).to(dtype) + torch.randn_like(pts)
        grid_pts.requires_grad = True

        grid = GridBatch.from_points(fvdb.JaggedTensor(pts), voxel_sizes=vox_size, origins=vox_origin)
        grid = grid.dilated_grid(1)

        pred_world_pts = grid.voxel_to_world(fvdb.JaggedTensor(grid_pts)).jdata
        grad_out = torch.rand_like(pred_world_pts)
        pred_world_pts.backward(grad_out)

        assert grid_pts.grad is not None  # Removes type errors with .grad
        pred_grad = grid_pts.grad.clone()

        grid_pts.grad.zero_()
        self.assertTrue(not torch.equal(pred_grad, torch.zeros_like(pred_grad)))
        self.assertTrue(torch.equal(grid_pts.grad, torch.zeros_like(grid_pts.grad)))

        target_world_pts = (grid_pts * vox_size) + vox_origin
        target_world_pts.backward(grad_out)

        self.assertTrue(torch.allclose(target_world_pts, pred_world_pts, atol=dtype_to_atol(dtype)))
        self.assertTrue(torch.allclose(grid_pts.grad, pred_grad, atol=dtype_to_atol(dtype)))

    @expand_tests(all_device_dtype_combos)
    def test_to_dual_to_world_grad(self, device, dtype):
        vox_size = np.random.rand() * 0.1 + 0.05
        vox_origin = torch.rand(3).to(device).to(dtype)

        pts = torch.randn(10000, 3).to(device=device, dtype=dtype)
        grid_pts = torch.randint_like(pts, -100, 100).to(dtype) + torch.randn_like(pts)
        grid_pts.requires_grad = True

        grid = GridBatch.from_points(fvdb.JaggedTensor(pts), voxel_sizes=vox_size, origins=vox_origin)
        grid = grid.dilated_grid(1)
        grid = grid.dual_grid()

        pred_world_pts = grid.voxel_to_world(fvdb.JaggedTensor(grid_pts)).jdata
        grad_out = torch.rand_like(pred_world_pts)
        pred_world_pts.backward(grad_out)

        assert grid_pts.grad is not None  # Removes type errors with .grad
        pred_grad = grid_pts.grad.clone()

        grid_pts.grad.zero_()
        self.assertTrue(not torch.equal(pred_grad, torch.zeros_like(pred_grad)))
        self.assertTrue(torch.equal(grid_pts.grad, torch.zeros_like(grid_pts.grad)))

        target_world_pts = ((grid_pts - 0.5) * vox_size) + vox_origin
        target_world_pts.backward(grad_out)

        self.assertTrue(torch.allclose(target_world_pts, pred_world_pts, atol=dtype_to_atol(dtype)))
        self.assertTrue(torch.allclose(grid_pts.grad, pred_grad, atol=dtype_to_atol(dtype)))

    @expand_tests(all_device_dtype_combos)
    def test_dual_of_dual_is_primal(self, device, dtype):
        torch.random.manual_seed(0)
        vox_size = np.random.rand() * 0.1 + 0.05
        vox_origin = torch.rand(3).to(dtype).to(device)

        pts = torch.randn(10000, 3).to(device=device, dtype=dtype)

        grid = GridBatch.from_points(fvdb.JaggedTensor(pts), voxel_sizes=vox_size, origins=vox_origin)
        grid = grid.dilated_grid(1)
        grid_d = grid.dual_grid()
        grid_dd = grid_d.dual_grid()

        primal_origin = grid.origins[0]
        dual_origin = grid_d.origins[0]

        self.assertFalse(torch.allclose(primal_origin, dual_origin))
        self.assertTrue(torch.all(primal_origin == grid_dd.origins[0]))
        self.assertTrue(torch.all(dual_origin == grid_dd.dual_grid().origins[0]))

        target_primal_coordinates = (pts - vox_origin) / vox_size
        pred_primal_coordinates = grid.world_to_voxel(fvdb.JaggedTensor(pts)).jdata

        self.assertTrue(
            torch.allclose(target_primal_coordinates, pred_primal_coordinates, atol=dtype_to_atol(dtype)),
            f"Max diff = {torch.max(torch.abs(target_primal_coordinates - pred_primal_coordinates)).item()}",
        )

        target_dual_coordinates = ((pts - vox_origin) / vox_size) + 0.5
        pred_dual_coordinates = grid_d.world_to_voxel(fvdb.JaggedTensor(pts)).jdata
        self.assertTrue(torch.allclose(pred_dual_coordinates, target_dual_coordinates, atol=dtype_to_atol(dtype)))

        pred_primal_coordinates_dd = grid_dd.world_to_voxel(fvdb.JaggedTensor(pts)).jdata
        self.assertTrue(
            torch.allclose(target_primal_coordinates, pred_primal_coordinates_dd, atol=dtype_to_atol(dtype))
        )

    @expand_tests(all_device_dtype_combos)
    def test_ijk_to_index(self, device, dtype):
        gsize = 7

        grid_p, grid_d, _ = make_dense_grid_batch_and_jagged_point_data(gsize, device, dtype)

        pijk = grid_p.ijk.jdata
        dijk = grid_d.ijk.jdata

        for in_dtype in [torch.int8, torch.int16, torch.int32, torch.int64]:
            pijk, dijk = pijk.to(in_dtype), dijk.to(in_dtype)
            pidx = grid_p.ijk_to_index(fvdb.JaggedTensor(pijk)).jdata
            didx = grid_d.ijk_to_index(fvdb.JaggedTensor(dijk)).jdata

            target_pidx = torch.arange(pidx.shape[0]).to(pidx)
            target_didx = torch.arange(didx.shape[0]).to(didx)

            self.assertTrue(torch.all(pidx == target_pidx))
            self.assertTrue(torch.all(didx == target_didx))

            ppmt = torch.randperm(pidx.shape[0])
            dpmt = torch.randperm(pidx.shape[0])

            pidx = grid_p.ijk_to_index(fvdb.JaggedTensor(pijk[ppmt])).jdata
            didx = grid_d.ijk_to_index(fvdb.JaggedTensor(dijk[dpmt])).jdata
            target_pidx = torch.arange(pidx.shape[0]).to(pidx)
            target_didx = torch.arange(didx.shape[0]).to(didx)

            self.assertTrue(torch.all(pidx == target_pidx[ppmt]))
            self.assertTrue(torch.all(didx == target_didx[dpmt]))

    @expand_tests(all_device_dtype_combos)
    def test_ijk_to_index_batched(self, device, dtype):
        gsize = 7

        grid_p1, grid_d1, _ = make_dense_grid_batch_and_jagged_point_data(gsize, device, dtype)
        grid_p2, grid_d2, _ = make_dense_grid_batch_and_jagged_point_data(gsize - 2, device, dtype)

        grid_p, grid_d = fvdb.GridBatch.from_cat([grid_p1, grid_p2]), fvdb.GridBatch.from_cat([grid_d1, grid_d2])

        pijk = grid_p.ijk
        dijk = grid_d.ijk

        for in_dtype in [torch.int8, torch.int16, torch.int32, torch.int64]:
            pijk, dijk = pijk.to(in_dtype), dijk.to(in_dtype)
            pidx = grid_p.ijk_to_index(grid_p.ijk)
            didx = grid_d.ijk_to_index(grid_d.ijk)

            target_pidx = fvdb.JaggedTensor(
                [torch.arange(n.item()).to(device=pidx.device, dtype=pidx.dtype) for n in grid_p.num_voxels]
            )
            target_didx = fvdb.JaggedTensor(
                [torch.arange(n.item()).to(device=pidx.device, dtype=didx.dtype) for n in grid_d.num_voxels]
            )

            self.assertTrue(torch.all(pidx.jdata == target_pidx.jdata))
            self.assertTrue(torch.all(didx.jdata == target_didx.jdata))

            ppmt = fvdb.JaggedTensor([torch.randperm(pidx_i.rshape[0]).to(pidx.device) for pidx_i in pidx])
            dpmt = fvdb.JaggedTensor([torch.randperm(didx_i.rshape[0]).to(pidx.device) for didx_i in didx])

            pidx = grid_p.ijk_to_index(pijk[ppmt])
            didx = grid_d.ijk_to_index(dijk[dpmt])
            # target_pidx = torch.arange(pidx.shape[0]).to(pidx)
            # target_didx = torch.arange(didx.shape[0]).to(didx)
            target_pidx = fvdb.JaggedTensor(
                [torch.arange(n.item()).to(device=pidx.device, dtype=pidx.dtype) for n in grid_p.num_voxels]
            )
            target_didx = fvdb.JaggedTensor(
                [torch.arange(n.item()).to(device=pidx.device, dtype=didx.dtype) for n in grid_d.num_voxels]
            )

            self.assertTrue(torch.all(pidx.jdata == target_pidx[ppmt].jdata))
            self.assertTrue(torch.all(didx.jdata == target_didx[dpmt].jdata))

    @expand_tests(all_device_dtype_combos)
    def test_coords_in_grid(self, device, _):
        num_inside = 1000 if device == "cpu" else 100_000
        random_coords = torch.randint(-1024, 1024, (num_inside, 3), dtype=torch.int32).to(device)
        grid = GridBatch.from_ijk(fvdb.JaggedTensor(random_coords))

        enabled_coords = grid.ijk.jdata
        num_outside = 1000 if device == "cpu" else 10_000

        outside_random_coords = torch.randint(2048, 4096, (num_outside, 3), dtype=torch.int32).to(device)
        inside_coords = enabled_coords[:num_inside]

        all_coords = torch.cat([outside_random_coords, inside_coords])

        pred_mask = grid.coords_in_grid(fvdb.JaggedTensor(all_coords)).jdata
        target_mask = torch.ones(all_coords.shape[0], dtype=torch.bool).to(device)
        target_mask[:num_outside] = False

        self.assertTrue(torch.all(pred_mask == target_mask))

    @expand_tests(all_device_dtype_combos)
    def test_points_in_grid(self, device, dtype):
        num_inside = 1000 if device == "cpu" else 100_000
        random_coords = torch.randint(-1024, 1024, (num_inside, 3), dtype=torch.int32).to(device)
        grid = GridBatch.from_ijk(fvdb.JaggedTensor(random_coords))

        enabled_coords = grid.ijk.jdata
        num_outside = 1000 if device == "cpu" else 10_000
        outside_random_coords = torch.randint(2048, 4096, (num_outside, 3), dtype=torch.int32).to(device)
        inside_coords = enabled_coords[:num_inside]

        all_coords = torch.cat([outside_random_coords, inside_coords])

        all_world_points = grid.voxel_to_world(fvdb.JaggedTensor(all_coords.to(dtype))).jdata

        pred_mask = grid.points_in_grid(fvdb.JaggedTensor(all_world_points)).jdata
        target_mask = torch.ones(all_coords.shape[0], dtype=torch.bool).to(device)
        target_mask[:num_outside] = False

        self.assertTrue(torch.all(pred_mask == target_mask))

    @expand_tests(all_device_dtype_combos)
    def test_cubes_intersect_grid(self, device, dtype):
        # TODO: (@Caenorst) tests are a bit too light, should test on more variety of range
        # import random
        torch.random.manual_seed(0)
        # random.seed(0)
        # np.random.seed(0)

        grid, grid_d, p = make_grid_batch_and_jagged_point_data(device, dtype, include_boundary_points=True)
        voxel_size = grid.voxel_size_at(0)

        primal_mask = grid.cubes_in_grid(p).jdata
        dual_mask = grid_d.cubes_in_grid(p, -voxel_size / 2, voxel_size / 2).jdata
        # # Here: Note that dual_mask != primal_mask because their connectivities could be different!
        # #   Instead, we can only ensure that dual_mask is always true where primal_mask is true!
        #
        # from pycg import vis
        # vis.show_3d([vis.wireframe_bbox(grid.grid_to_world(grid.ijk - 0.5),
        #                                 grid.grid_to_world(grid.ijk + 0.5), solid=True),
        #              vis.wireframe_bbox(grid_d.grid_to_world(grid_d.ijk - 0.5),
        #                                 grid_d.grid_to_world(grid_d.ijk + 0.5), ucid=1),
        #              vis.pointcloud(p[primal_mask != dual_mask])])
        #
        self.assertTrue(torch.all(dual_mask[primal_mask]))

        primal_mask = grid.cubes_intersect_grid(p, -voxel_size / 2, voxel_size / 2).jdata
        dual_mask = grid_d.cubes_intersect_grid(p).jdata
        # gt_dual_mask = grid_d.points_in_grid(p).jdata
        self.assertTrue(torch.all(primal_mask == dual_mask))

        # # TODO: (@Caenorst) not sure what we are testing here
        # # We should probably replace that by comparison to pytorch implementation

        # # This is to avoid points on voxel faces, that have ambiguous values
        # # cubes_intersect_grid uses ceil() while sample_trilinear use floor()
        # # TODO: (@Caenorst) this is a bit too strong modification as it doesn't test
        # # points on faces inside the volume (although previous tests are testing it)
        # dual_grid_p = grid_d.world_to_grid(p).jdata
        # p[dual_grid_p == dual_grid_p.int()] += 1e-3
        # # dummy_features = torch.rand((grid_d.total_voxels, 4), device=device, dtype=dtype)
        # _ = grid_d.cubes_intersect_grid(p, -0.5, 0.5).jdata

        # # This is to avoid points on voxel faces, that have ambiguous values
        # # cubes_intersect_grid uses ceil() while sample_bezier use floor()
        # # TODO: (@Caenorst) this is a bit too strong modification as it doesn't test
        # # points on faces inside the volume (although previous tests are testing it)
        # grid_p = grid.world_to_grid(p).jdata
        # p[grid_p == grid_p.int()] += 1e-3
        # # dummy_features = torch.rand(grid_d.total_voxels, 4).to(device).to(dtype)
        # _ = grid_d.cubes_intersect_grid(p, -1, 1).jdata

    @parameterized.expand(all_device_dtype_combos + bfloat16_combos)
    def test_refined_grid(self, device, dtype):
        p = torch.randn(100, 3, device=device, dtype=torch.float)
        vox_size = 0.1
        grid = GridBatch.from_points(fvdb.JaggedTensor(p), voxel_sizes=vox_size, origins=(0.0, 0.0, 0.0))
        grid = grid.dilated_grid(1)

        grids = [grid]
        for i in range(2):
            subdiv_factor = i + 2
            mask = torch.rand(grids[i].total_voxels, device=device) > 0.5

            grids.append(grids[-1].refined_grid(subdiv_factor, fvdb.JaggedTensor(mask)))
            self.assertEqual(int(mask.sum().item()) * subdiv_factor**3, grids[-1].total_voxels)

        grids = [grid]
        for i, subdiv_factor in enumerate([(2, 2, 1), (3, 2, 2), (1, 1, 3)]):
            mask = torch.rand(grids[i].total_voxels, device=device) > 0.5

            nsubvox = subdiv_factor[0] * subdiv_factor[1] * subdiv_factor[2]
            grids.append(grids[-1].refined_grid(subdiv_factor, fvdb.JaggedTensor(mask)))
            self.assertEqual(int(mask.sum().item()) * nsubvox, grids[-1].total_voxels)
        if device == "cuda":
            torch.cuda.synchronize()

    @expand_tests(all_device_dtype_combos)
    def test_build_from_pointcloud_nearest_voxels(self, device, dtype):
        p = torch.randn((100, 3), device=device, dtype=dtype)

        vox_size = 0.01
        grid = GridBatch.from_nearest_voxels_to_points(fvdb.JaggedTensor(p), voxel_sizes=vox_size)

        if p.dtype == torch.half:
            p = p.float()

        expected_ijk = torch.floor(grid.world_to_voxel(fvdb.JaggedTensor(p)).jdata)
        offsets = torch.tensor(
            [
                [0, 0, 0],
                [0, 0, 1],
                [0, 1, 0],
                [0, 1, 1],
                [1, 0, 0],
                [1, 0, 1],
                [1, 1, 0],
                [1, 1, 1],
            ],
            device=device,
            dtype=torch.long,
        )
        expected_ijk = expected_ijk.unsqueeze(1) + offsets.unsqueeze(0)
        expected_ijk = expected_ijk.view(-1, 3).to(torch.int32)

        expected_ijk_set = set(
            {
                (expected_ijk[i, 0].item(), expected_ijk[i, 1].item(), expected_ijk[i, 2].item())
                for i in range(expected_ijk.shape[0])
            }
        )

        predicted_ijk = grid.ijk.jdata

        predicted_ijk_set = set(
            {
                (predicted_ijk[i, 0].item(), predicted_ijk[i, 1].item(), predicted_ijk[i, 2].item())
                for i in range(predicted_ijk.shape[0])
            }
        )

        self.assertEqual(predicted_ijk_set, expected_ijk_set)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_nearest_voxels_to_points_peak_memory(self):
        # from_nearest_voxels_to_points now builds one voxel per point and pads by {0,1}^3 via
        # leaf-mask morphology, instead of materializing 8 candidate coordinates per point (plus
        # two 8N int32 batch-index arrays) and radix-sorting them. Verify the torch-visible peak
        # is a small fraction of the old ~160 B/point.
        n = 2_000_000
        pts = torch.randn(n, 3, device="cuda", dtype=torch.float32)
        torch.cuda.synchronize()
        base = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        grid = GridBatch.from_nearest_voxels_to_points(fvdb.JaggedTensor(pts), voxel_sizes=0.05)
        torch.cuda.synchronize()
        peak_extra = torch.cuda.max_memory_allocated() - base
        # The old path peaked at > 300 MiB of torch tensors for 2M points (8N int32 coords + two
        # 8N int32 jidx arrays); the mask path allocates ~one N-coord list plus the output grid.
        #
        # The threshold accounts for nanoVDB builder scratch being torch-visible: the pad step's
        # TopologyBuilder scratch goes through TorchResource (torch's caching allocator), not
        # nanoVDB's separate cudaMallocAsync pool, so ~78 MiB that this measurement could not see
        # before that routing change is counted here. Measured 158.9 MiB both with the per-grid
        # PadGrid pad and with the batched BoxDilate pass that replaced it (one grid, so the same
        # root tiles and scratch); 200 MiB keeps the guard against a return to the >300 MiB path.
        self.assertGreater(grid.total_voxels, 0)
        self.assertLess(
            peak_extra,
            200 * 1024 * 1024,
            f"from_nearest_voxels_to_points torch peak {peak_extra / 1024 / 1024:.1f} MiB too large",
        )

    @parameterized.expand(all_device_dtype_combos + bfloat16_combos)
    def test_refine(self, device, dtype):
        p = torch.randn(100, 3, device=device, dtype=torch.float)
        vox_size = 0.01

        for subdiv_factor in (4, (4, 3, 2)):
            if isinstance(subdiv_factor, tuple):
                nvoxsub = subdiv_factor[0] * subdiv_factor[1] * subdiv_factor[2]
                fac_sub_one = torch.tensor([subdiv_factor]).to(device) - 1
                subvec = torch.tensor(subdiv_factor).to(device)
            else:
                nvoxsub = subdiv_factor**3
                fac_sub_one = subdiv_factor - 1
                subvec = subdiv_factor

            vox_size = 0.01
            grid = GridBatch.from_nearest_voxels_to_points(fvdb.JaggedTensor(p), voxel_sizes=vox_size, origins=0)

            feats = torch.randn(grid.total_voxels, 32).to(p)
            feats.requires_grad = True

            mask = torch.ones(grid.total_voxels, dtype=torch.bool).to(device)

            feats_fine, grid_fine = grid.refine(subdiv_factor, fvdb.JaggedTensor(feats), mask=fvdb.JaggedTensor(mask))
            self.assertTrue(torch.allclose(grid_fine.voxel_sizes[0], grid.voxel_sizes[0] / subvec))
            self.assertTrue(
                torch.allclose(grid_fine.origins[0], grid.origins[0] - 0.5 * grid_fine.voxel_sizes[0] * fac_sub_one)
            )

            fine_to_coarse_ijk = (grid_fine.ijk.jdata / subvec).floor()
            fine_to_coarse_idx = grid.ijk_to_index(fvdb.JaggedTensor(fine_to_coarse_ijk.to(torch.int32))).jdata

            self.assertTrue(torch.all(feats_fine.jdata == feats[fine_to_coarse_idx]))

            loss = feats_fine.jdata.pow(3).sum()
            loss.backward()

            assert feats.grad is not None  # Removes type errors with .grad
            feats_grad_thru_subdiv = feats.grad.clone()

            feats.grad.zero_()
            self.assertTrue(torch.all(feats.grad == torch.zeros_like(feats.grad)))
            self.assertTrue(not torch.all(feats.grad == feats_grad_thru_subdiv))

            loss = (torch.cat([feats] * (nvoxsub)).pow(3)).sum()
            loss.backward()

            self.assertTrue(torch.all(feats_grad_thru_subdiv == feats.grad))

    @parameterized.expand(all_device_dtype_combos + bfloat16_combos)
    def test_refine_with_mask(self, device, dtype):
        p = torch.randn(100, 3, device=device, dtype=torch.float)
        vox_size = 0.01
        subdiv_factor = 4

        for subdiv_factor in (4, (4, 3, 2)):
            if isinstance(subdiv_factor, tuple):
                nvoxsub = subdiv_factor[0] * subdiv_factor[1] * subdiv_factor[2]
                fac_sub_one = torch.tensor([subdiv_factor]).to(device) - 1
                subvec = torch.tensor(subdiv_factor).to(device)
            else:
                nvoxsub = subdiv_factor**3
                fac_sub_one = subdiv_factor - 1
                subvec = subdiv_factor

            grid = GridBatch.from_nearest_voxels_to_points(fvdb.JaggedTensor(p), voxel_sizes=vox_size, origins=0)

            feats = torch.randn(grid.total_voxels, 32).to(p)
            feats.requires_grad = True

            mask = torch.rand(grid.total_voxels).to(device) > 0.5

            feats_fine, grid_fine = grid.refine(subdiv_factor, fvdb.JaggedTensor(feats), mask=fvdb.JaggedTensor(mask))
            self.assertTrue(torch.allclose(grid_fine.voxel_sizes[0], grid.voxel_sizes[0] / subvec))
            self.assertTrue(
                torch.allclose(grid_fine.origins[0], grid.origins[0] - 0.5 * grid_fine.voxel_sizes[0] * fac_sub_one)
            )

            fine_to_coarse_ijk = (grid_fine.ijk.jdata / subvec).floor()
            fine_to_coarse_idx = grid.ijk_to_index(fvdb.JaggedTensor(fine_to_coarse_ijk.to(torch.int32))).jdata

            self.assertTrue(torch.all(feats_fine.jdata == feats[fine_to_coarse_idx]))

            loss = feats_fine.jdata.pow(3).sum()
            loss.backward()

            assert feats.grad is not None  # Removes type errors with .grad

            feats_grad_thru_subdiv = feats.grad.clone()
            masked_gradients = feats_grad_thru_subdiv[~mask]
            self.assertTrue(torch.all(masked_gradients == torch.zeros_like(masked_gradients)))

            feats.grad.zero_()
            self.assertTrue(torch.all(feats.grad == torch.zeros_like(feats.grad)))
            self.assertTrue(not torch.all(feats.grad == feats_grad_thru_subdiv))

            loss = (torch.cat([feats[mask]] * nvoxsub).pow(3)).sum()
            loss.backward()

            self.assertTrue(torch.all(feats_grad_thru_subdiv == feats.grad))

            masked_gradients = feats.grad[~mask]
            self.assertTrue(torch.all(masked_gradients == torch.zeros_like(masked_gradients)))

    @parameterized.expand(all_device_dtype_combos + bfloat16_combos)
    def test_max_pool(self, device, dtype):
        vox_size = 0.05
        vox_origin = (0.0, 0.0, 0.0)
        gsize = int(1 / vox_size)
        grid = GridBatch.from_dense(1, [20, 20, 20], voxel_sizes=vox_size, origins=vox_origin, device=device)
        assert grid.total_voxels == 20**3
        grid_vals = torch.randn(grid.total_voxels, 3).to(device).to(dtype)

        for pool_factor in ((2, 3, 1), 1, 2, 3, 4, 5, 7, 15, 10):
            grid_vals_coarse, grid_coarse = grid.max_pool(pool_factor, fvdb.JaggedTensor(grid_vals))
            grid_vals_coarse = grid_vals_coarse.jdata
            if isinstance(pool_factor, int):
                self.assertTrue(torch.allclose(grid_coarse.voxel_sizes[0], grid.voxel_sizes[0] * pool_factor))
                self.assertTrue(
                    torch.allclose(
                        grid_coarse.origins[0], grid.origins[0] + 0.5 * grid.voxel_sizes[0] * (pool_factor - 1)
                    )
                )
            else:
                self.assertTrue(
                    torch.allclose(
                        grid_coarse.voxel_sizes[0], grid.voxel_sizes[0] * torch.tensor(pool_factor).to(device)
                    )
                )
                self.assertTrue(
                    torch.allclose(
                        grid_coarse.origins[0],
                        grid.origins[0] + 0.5 * grid.voxel_sizes[0] * (torch.tensor(pool_factor) - 1).to(device),
                    )
                )

            # Pytorch pooling
            torch_pool_op = torch.nn.MaxPool3d(pool_factor, pool_factor, ceil_mode=True)
            # We compy everything to the CPU because it's noticeably faster to iterate and copy this way
            grid_vals_t = torch.zeros(gsize, gsize, gsize, 3).to(device="cpu", dtype=dtype)
            grid_ijk_cpu = grid.ijk.jdata.cpu()
            grid_vals_cpu = grid_vals.cpu()
            for i, coord in enumerate(grid_ijk_cpu):
                grid_vals_t[coord[0], coord[1], coord[2]] = grid_vals_cpu[i]
            grid_vals_t = grid_vals_t.to(device)
            grid_vals_t = grid_vals_t.permute(3, 0, 1, 2).contiguous()
            grid_vals_t_coarse = torch_pool_op(grid_vals_t.unsqueeze(0)).squeeze()

            grid_vals_coarse_t_flat = torch.zeros_like(grid_vals_coarse, device="cpu")
            grid_coarse_ijk_cpu = grid_coarse.ijk.jdata.cpu()
            for i, coord in enumerate(grid_coarse_ijk_cpu):
                grid_vals_coarse_t_flat[i] = grid_vals_t_coarse[:, coord[0], coord[1], coord[2]]
            grid_vals_coarse_t_flat = grid_vals_coarse_t_flat.to(device)
            self.assertTrue(torch.all(grid_vals_coarse == grid_vals_coarse_t_flat))

    @parameterized.expand(all_device_dtype_combos + bfloat16_combos)
    def test_strided_max_pool(self, device, dtype):
        vox_size = 0.05
        vox_origin = (0.0, 0.0, 0.0)
        gsize = int(1 / vox_size)
        grid = GridBatch.from_dense(1, [20, 20, 20], voxel_sizes=vox_size, origins=vox_origin, device=device)
        assert grid.total_voxels == 20**3
        grid_vals = torch.randn(grid.total_voxels, 3).to(device).to(dtype)

        for pool_factor in ((2, 3, 4), 2, 4, 5, 10):
            # Our behavior differs slightly from PyTorch when pool_factor < stride, so only test this.
            if isinstance(pool_factor, int):
                pools = (pool_factor, pool_factor + 1, pool_factor + 2, pool_factor + 5)
            else:
                assert isinstance(pool_factor, tuple)

                def addit(pf, val_):
                    assert isinstance(pf, tuple)
                    return (pf[0] + val_, pf[1] + val_, pf[2] + val_)

                pools = (pool_factor, addit(pool_factor, 1), addit(pool_factor, 2), addit(pool_factor, 5))
            for stride in pools:
                grid_vals_coarse, grid_coarse = grid.max_pool(pool_factor, fvdb.JaggedTensor(grid_vals), stride=stride)
                grid_vals_coarse = grid_vals_coarse.jdata
                if isinstance(stride, int):
                    self.assertTrue(torch.allclose(grid_coarse.voxel_sizes[0], grid.voxel_sizes[0] * stride))
                    self.assertTrue(
                        torch.allclose(
                            grid_coarse.origins[0], grid.origins[0] + 0.5 * grid.voxel_sizes[0] * (stride - 1)
                        )
                    )
                else:
                    self.assertTrue(
                        torch.allclose(
                            grid_coarse.voxel_sizes[0], grid.voxel_sizes[0] * torch.tensor(stride).to(device)
                        )
                    )
                    self.assertTrue(
                        torch.allclose(
                            grid_coarse.origins[0],
                            grid.origins[0] + 0.5 * grid.voxel_sizes[0] * (torch.tensor(stride) - 1).to(device),
                        )
                    )

                # Pytorch pooling
                torch_pool_op = torch.nn.MaxPool3d(pool_factor, stride=stride, ceil_mode=True)
                # We compy everything to the CPU because it's noticeably faster to iterate and copy this way
                grid_vals_t = torch.zeros(gsize, gsize, gsize, 3).to(device="cpu", dtype=dtype)
                grid_ijk_cpu = grid.ijk.jdata.cpu()
                grid_vals_cpu = grid_vals.cpu()
                for i, coord in enumerate(grid_ijk_cpu):
                    grid_vals_t[coord[0], coord[1], coord[2]] = grid_vals_cpu[i]
                grid_vals_t = grid_vals_t.to(device)
                grid_vals_t = grid_vals_t.permute(3, 0, 1, 2).contiguous()
                grid_vals_t_coarse = torch_pool_op(grid_vals_t.unsqueeze(0)).squeeze()

                grid_vals_coarse_t_flat = torch.zeros_like(grid_vals_coarse, device="cpu")
                grid_coarse_ijk_cpu = grid_coarse.ijk.jdata.cpu()
                for i, coord in enumerate(grid_coarse_ijk_cpu):
                    grid_vals_coarse_t_flat[i] = grid_vals_t_coarse[:, coord[0], coord[1], coord[2]]
                grid_vals_coarse_t_flat = grid_vals_coarse_t_flat.to(device)
                self.assertTrue(torch.all(grid_vals_coarse == grid_vals_coarse_t_flat))

    @parameterized.expand(all_device_dtype_combos + bfloat16_combos)
    def test_max_pool_grad(self, device, dtype):
        vox_size = 0.05
        vox_origin = (0.0, 0.0, 0.0)
        gsize = int(1 / vox_size)
        grid = GridBatch.from_dense(1, [20, 20, 20], voxel_sizes=vox_size, origins=vox_origin, device=device)
        assert grid.total_voxels == 20**3
        for pool_factor in ((2, 3, 1), 1, 2, 3, 4, 5, 7, 15, 10):
            grid_vals = torch.rand(grid.total_voxels, 3).to(device).to(dtype) + 0.5
            grid_vals.requires_grad = True

            grid_vals_coarse, grid_coarse = grid.max_pool(pool_factor, fvdb.JaggedTensor(grid_vals))
            grid_vals_coarse = grid_vals_coarse.jdata
            if isinstance(pool_factor, int):
                self.assertTrue(torch.allclose(grid_coarse.voxel_sizes[0], grid.voxel_sizes[0] * pool_factor))
                self.assertTrue(
                    torch.allclose(
                        grid_coarse.origins[0], grid.origins[0] + 0.5 * grid.voxel_sizes[0] * (pool_factor - 1)
                    )
                )
            else:
                self.assertTrue(
                    torch.allclose(
                        grid_coarse.voxel_sizes[0], grid.voxel_sizes[0] * torch.tensor(pool_factor).to(device)
                    )
                )
                self.assertTrue(
                    torch.allclose(
                        grid_coarse.origins[0],
                        grid.origins[0] + 0.5 * grid.voxel_sizes[0] * (torch.tensor(pool_factor) - 1).to(device),
                    )
                )

            loss = (grid_vals_coarse.pow(3) * -1.111).sum()
            loss.backward()

            assert grid_vals.grad is not None  # Removes type errors with .grad

            grid_vals_grad = grid_vals.grad.clone()
            self.assertEqual(
                (grid_vals_grad.abs() > 0).sum().to(torch.int32).item(),
                grid_vals_coarse.shape[0] * grid_vals_coarse.shape[1],
            )

            mask = grid_vals_grad.abs() > 0
            a = torch.sort(torch.tensor([x.item() for x in grid_vals[mask[:, 0]][:, 0]]))[0]
            b = torch.sort(torch.tensor([x.item() for x in grid_vals_coarse[:, 0]]))[0]
            self.assertEqual(torch.max(a - b).max().item(), 0)

            grid_vals.grad.zero_()

            # Pytorch pooling
            torch_pool_op = torch.nn.MaxPool3d(pool_factor, pool_factor, ceil_mode=True)
            dense_grid = torch.zeros((gsize, gsize, gsize, 3), dtype=dtype, device=device)
            ijk = grid.ijk.jdata
            dense_grid[ijk[:, 0], ijk[:, 1], ijk[:, 2]] = grid_vals.detach()
            grid_vals_t = dense_grid.permute(3, 0, 1, 2)

            grid_vals_t.requires_grad = True

            grid_vals_t_coarse = torch_pool_op(grid_vals_t.unsqueeze(0)).squeeze()

            grid_vals_coarse_t_flat = torch.zeros_like(grid_vals_coarse)
            for i, coord in enumerate(grid_coarse.ijk.jdata):
                grid_vals_coarse_t_flat[i] = grid_vals_t_coarse[:, coord[0], coord[1], coord[2]]

            self.assertTrue(torch.all(grid_vals_coarse == grid_vals_coarse_t_flat))

            loss = (grid_vals_t_coarse.pow(3) * -1.111).sum()
            loss.backward()

            assert grid_vals_t.grad is not None  # Removes type errors with .grad

            grid_vals_grad_t_flat = torch.zeros_like(grid_vals_grad, device="cpu")
            grid_ijk_cpu = grid.ijk.jdata.cpu()
            grid_vals_t_cpu_grad = grid_vals_t.grad.cpu()
            for i, coord in enumerate(grid_ijk_cpu):
                grid_vals_grad_t_flat[i] = grid_vals_t_cpu_grad[:, coord[0], coord[1], coord[2]]
            grid_vals_grad_t_flat = grid_vals_grad_t_flat.to(device)

            expected_nnz = (
                grid_vals_t_coarse.shape[1]
                * grid_vals_t_coarse.shape[2]
                * grid_vals_t_coarse.shape[3]
                * grid_vals_t_coarse.shape[0]
            )
            self.assertEqual((grid_vals_grad_t_flat.abs() > 0).to(torch.int32).sum().item(), expected_nnz)

            self.assertEqual(torch.abs(grid_vals_grad_t_flat - grid_vals_grad).max().item(), 0.0)

    @parameterized.expand(all_device_dtype_combos + bfloat16_combos)
    def test_avg_pool_grad(self, device, dtype):
        vox_size = 0.05
        vox_origin = (0.0, 0.0, 0.0)
        gsize = int(1 / vox_size)
        grid = GridBatch.from_dense(1, [20, 20, 20], voxel_sizes=vox_size, origins=vox_origin, device=device)
        assert grid.total_voxels == 20**3
        for pool_factor in ((2, 4, 5), 1, 2, 4, 5, 10):
            grid_vals = torch.randn(grid.total_voxels, 3, device=device, dtype=dtype) + 0.5
            grid_vals.requires_grad = True

            grid_vals_coarse, grid_coarse = grid.avg_pool(pool_factor, fvdb.JaggedTensor(grid_vals))
            grid_vals_coarse = grid_vals_coarse.jdata

            if isinstance(pool_factor, int):
                self.assertTrue(torch.allclose(grid_coarse.voxel_sizes[0], grid.voxel_sizes[0] * pool_factor))
                self.assertTrue(
                    torch.allclose(
                        grid_coarse.origins[0], grid.origins[0] + 0.5 * grid.voxel_sizes[0] * (pool_factor - 1)
                    )
                )
                npool_vox = pool_factor**3
            else:
                self.assertTrue(
                    torch.allclose(
                        grid_coarse.voxel_sizes[0], grid.voxel_sizes[0] * torch.tensor(pool_factor).to(device)
                    )
                )
                self.assertTrue(
                    torch.allclose(
                        grid_coarse.origins[0],
                        grid.origins[0] + 0.5 * grid.voxel_sizes[0] * (torch.tensor(pool_factor) - 1).to(device),
                    )
                )
                npool_vox = pool_factor[0] * pool_factor[1] * pool_factor[2]
            # self.assertTrue(torch.allclose(grid_coarse.voxel_sizes[0], grid.voxel_sizes[0] * pool_factor))
            # self.assertTrue(torch.allclose(grid_coarse.origins[0], grid.origins[0] + 0.5 * grid.voxel_sizes[0] * (pool_factor - 1)))

            loss = (grid_vals_coarse.pow(3) * -1.111).sum()
            loss.backward()

            assert grid_vals.grad is not None  # Removes type errors with .grad

            grid_vals_grad = grid_vals.grad.clone()
            self.assertLessEqual(
                (grid_vals_grad.abs() > 0).sum().to(torch.int32).item(),
                grid_vals_coarse.shape[0] * grid_vals_coarse.shape[1] * npool_vox,
            )

            grid_vals.grad.zero_()

            # Pytorch pooling
            torch_pool_op = torch.nn.AvgPool3d(pool_factor, pool_factor, ceil_mode=True)
            dense_grid = torch.zeros((gsize, gsize, gsize, 3), dtype=dtype, device=device)
            ijk = grid.ijk.jdata
            dense_grid[ijk[:, 0], ijk[:, 1], ijk[:, 2]] = grid_vals.detach()
            grid_vals_t = dense_grid.permute(3, 0, 1, 2)

            grid_vals_t.requires_grad = True

            grid_vals_t_coarse = torch_pool_op(grid_vals_t.unsqueeze(0)).squeeze()

            x, y, z = torch.split(grid_coarse.ijk.jdata, 1, dim=-1)
            grid_vals_coarse_t_flat = grid_vals_t_coarse[:, x.squeeze(), y.squeeze(), z.squeeze()].permute(1, 0)

            diff_idxs = torch.where(
                ~torch.isclose(
                    grid_vals_coarse, grid_vals_coarse_t_flat, atol=dtype_to_atol(dtype), rtol=dtype_to_atol(dtype)
                )
            )
            self.assertTrue(
                torch.allclose(
                    grid_vals_coarse, grid_vals_coarse_t_flat, atol=dtype_to_atol(dtype), rtol=dtype_to_atol(dtype)
                ),
                f"({pool_factor}) Exceed at {diff_idxs}:\n{grid_vals_coarse[diff_idxs][:10]}\nvs\n{grid_vals_coarse_t_flat[diff_idxs][:10]}",
            )

            loss = (grid_vals_t_coarse.pow(3) * -1.111).sum()
            loss.backward()

            assert grid_vals_t.grad is not None  # Removes type errors with .grad

            grid_vals_grad_t_flat = torch.zeros_like(grid_vals_grad, device="cpu")
            grid_ijk_cpu = grid.ijk.jdata.cpu()
            grid_vals_t_cpu_grad = grid_vals_t.grad.cpu()
            for i, coord in enumerate(grid_ijk_cpu):
                grid_vals_grad_t_flat[i] = grid_vals_t_cpu_grad[:, coord[0], coord[1], coord[2]]
            grid_vals_grad_t_flat = grid_vals_grad_t_flat.to(device)

            expected_nnz_ub = (
                grid_vals_t_coarse.shape[1]
                * grid_vals_t_coarse.shape[2]
                * grid_vals_t_coarse.shape[3]
                * grid_vals_t_coarse.shape[0]
                * npool_vox
            )
            self.assertLessEqual((grid_vals_grad_t_flat.abs() > 0).to(torch.int32).sum().item(), expected_nnz_ub)

            self.assertTrue(torch.abs(grid_vals_grad_t_flat - grid_vals_grad).max().item() < dtype_to_atol(dtype))

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_to_indexless_cuda_device(self):
        # torch.device("cuda") carries no index; it means the current CUDA device, both when the
        # batch already lives there (a no-op move) and when it comes from the CPU.
        grid = GridBatch.from_points(fvdb.JaggedTensor(torch.randn(100, 3, device="cuda:0")), voxel_sizes=0.1)
        same = grid.to(torch.device("cuda"))
        self.assertEqual(same.device, torch.device("cuda", torch.cuda.current_device()))
        self.assertEqual(same.total_voxels, grid.total_voxels)
        moved = grid.to("cpu").to(torch.device("cuda"))
        self.assertEqual(moved.device, torch.device("cuda", torch.cuda.current_device()))
        self.assertEqual(moved.total_voxels, grid.total_voxels)

    @parameterized.expand(all_device_dtype_combos + bfloat16_combos)
    def test_strided_max_pool_grad(self, device, dtype):
        vox_size = 0.05
        vox_origin = (0.0, 0.0, 0.0)
        gsize = int(1 / vox_size)
        grid = GridBatch.from_dense(1, [20, 20, 20], voxel_sizes=vox_size, origins=vox_origin, device=device)
        assert grid.total_voxels == 20**3
        for pool_factor in (2, 4, 5, 10):
            for stride in (pool_factor, pool_factor + 1, pool_factor + 2, pool_factor + 5):
                grid_vals = torch.rand(grid.total_voxels, 3).to(device).to(dtype) + 0.5
                grid_vals.requires_grad = True

                grid_vals_coarse, grid_coarse = grid.max_pool(pool_factor, fvdb.JaggedTensor(grid_vals), stride=stride)
                grid_vals_coarse = grid_vals_coarse.jdata
                self.assertTrue(torch.allclose(grid_coarse.voxel_sizes[0], grid.voxel_sizes[0] * stride))
                self.assertTrue(
                    torch.allclose(grid_coarse.origins[0], grid.origins[0] + 0.5 * grid.voxel_sizes[0] * (stride - 1))
                )

                loss = (grid_vals_coarse.pow(3) * -1.111).sum()
                loss.backward()

                assert grid_vals.grad is not None  # Removes type errors with .grad

                grid_vals_grad = grid_vals.grad.clone()
                self.assertEqual(
                    (grid_vals_grad.abs() > 0).sum().to(torch.int32).item(),
                    grid_vals_coarse.shape[0] * grid_vals_coarse.shape[1],
                )

                mask = grid_vals_grad.abs() > 0
                a = torch.sort(torch.tensor([x.item() for x in grid_vals[mask[:, 0]][:, 0]]))[0]
                b = torch.sort(torch.tensor([x.item() for x in grid_vals_coarse[:, 0]]))[0]
                self.assertEqual(torch.max(a - b).max().item(), 0)

                grid_vals.grad.zero_()

                # Pytorch pooling
                torch_pool_op = torch.nn.MaxPool3d(pool_factor, stride=stride, ceil_mode=True)
                dense_grid = torch.zeros((gsize, gsize, gsize, 3), dtype=dtype, device=device)
                ijk = grid.ijk.jdata
                dense_grid[ijk[:, 0], ijk[:, 1], ijk[:, 2]] = grid_vals.detach()
                grid_vals_t = dense_grid.permute(3, 0, 1, 2)

                grid_vals_t.requires_grad = True

                grid_vals_t_coarse = torch_pool_op(grid_vals_t.unsqueeze(0)).squeeze()

                grid_vals_coarse_t_flat = torch.zeros_like(grid_vals_coarse)
                for i, coord in enumerate(grid_coarse.ijk.jdata):
                    grid_vals_coarse_t_flat[i] = grid_vals_t_coarse[:, coord[0], coord[1], coord[2]]

                self.assertTrue(torch.all(grid_vals_coarse == grid_vals_coarse_t_flat))

                loss = (grid_vals_t_coarse.pow(3) * -1.111).sum()
                loss.backward()

                assert grid_vals_t.grad is not None  # Removes type errors with .grad

                grid_vals_grad_t_flat = torch.zeros_like(grid_vals_grad, device="cpu")
                grid_ijk_cpu = grid.ijk.jdata.cpu()
                grid_vals_t_cpu_grad = grid_vals_t.grad.cpu()
                for i, coord in enumerate(grid_ijk_cpu):
                    grid_vals_grad_t_flat[i] = grid_vals_t_cpu_grad[:, coord[0], coord[1], coord[2]]
                grid_vals_grad_t_flat = grid_vals_grad_t_flat.to(device)

                expected_nnz = (
                    grid_vals_t_coarse.shape[1]
                    * grid_vals_t_coarse.shape[2]
                    * grid_vals_t_coarse.shape[3]
                    * grid_vals_t_coarse.shape[0]
                )
                self.assertEqual((grid_vals_grad_t_flat.abs() > 0).to(torch.int32).sum().item(), expected_nnz)

                self.assertEqual(torch.abs(grid_vals_grad_t_flat - grid_vals_grad).max().item(), 0.0)

    @expand_tests(all_device_dtype_combos)
    def test_pickle(self, device, dtype):
        grid, _, _ = make_grid_batch_and_jagged_point_data(device, dtype)
        pkl_str = pickle.dumps(grid)
        grid_2 = pickle.loads(pkl_str)
        self.assertTrue(torch.all(grid.ijk.jdata == grid_2.ijk.jdata))
        self.assertEqual(grid.device, grid_2.device)
        self.assertTrue(torch.all(grid.voxel_sizes[0] == grid_2.voxel_sizes[0]))
        self.assertTrue(torch.all(grid.origins[0] == grid_2.origins[0]))

    @expand_tests(all_device_dtype_combos)
    def test_to_device(self, device, dtype):
        vox_size = np.random.rand() * 0.1 + 0.05
        vox_origin = torch.rand(3).to(device).to(dtype)

        pts = torch.randn(10000, 3).to(device=device, dtype=dtype)
        grid = GridBatch.from_points(fvdb.JaggedTensor(pts), voxel_sizes=vox_size, origins=vox_origin)
        grid = grid.dilated_grid(1)
        grid = grid.dual_grid()

        target_dual_coordinates = ((pts - vox_origin) / vox_size) + 0.5
        pred_dual_coordinates = grid.world_to_voxel(fvdb.JaggedTensor(pts)).jdata
        self.assertTrue(torch.allclose(pred_dual_coordinates, target_dual_coordinates, atol=dtype_to_atol(dtype)))
        self.assertEqual(grid.device.type, torch.device(device).type)

        to_device = torch.device("cpu")
        grid2 = grid.to(to_device)
        target_dual_coordinates = ((pts - vox_origin) / vox_size) + 0.5
        if torch.device(device).type != to_device.type:
            with self.assertRaises(Exception):
                pred_dual_coordinates = grid2.world_to_voxel(fvdb.JaggedTensor(pts)).jdata
        pred_dual_coordinates = grid2.world_to_voxel(fvdb.JaggedTensor(pts.to(to_device))).jdata
        self.assertTrue(
            torch.allclose(pred_dual_coordinates, target_dual_coordinates.to(to_device), atol=dtype_to_atol(dtype))
        )
        self.assertEqual(grid2.device, to_device)

        to_device = torch.device("cuda:0")
        grid2 = grid.to(to_device)
        target_dual_coordinates = ((pts - vox_origin) / vox_size) + 0.5
        if torch.device(device).type != to_device.type:
            with self.assertRaises(Exception):
                pred_dual_coordinates = grid2.world_to_voxel(fvdb.JaggedTensor(pts)).jdata
        pred_dual_coordinates = grid2.world_to_voxel(fvdb.JaggedTensor(pts.to(to_device))).jdata
        self.assertTrue(
            torch.allclose(pred_dual_coordinates, target_dual_coordinates.to(to_device), atol=dtype_to_atol(dtype))
        )
        self.assertEqual(grid2.device, to_device)

    @expand_tests(all_device_dtype_combos)
    def test_grid_construction(self, device, dtype):
        rand_ijk = torch.randint(-100, 100, (1000, 3), device=device)
        rand_pts = torch.randn(1000, 3, device=device, dtype=dtype)

        def build_from_ijk(vsize, vorigin):
            grid = GridBatch.from_ijk(fvdb.JaggedTensor(rand_ijk), vsize, vorigin)
            return grid

        def build_from_pts(vsize, vorigin):
            grid = GridBatch.from_points(fvdb.JaggedTensor(rand_pts), voxel_sizes=vsize, origins=vorigin)
            return grid

        def build_from_pts_nn(vsize, vorigin):
            grid = GridBatch.from_nearest_voxels_to_points(
                fvdb.JaggedTensor(rand_pts), voxel_sizes=vsize, origins=vorigin
            )
            return grid

        def build_from_dense(vsize, vorigin):
            grid = GridBatch.from_dense(1, [10, 10, 10], [0, 0, 0], vsize, vorigin, device=device)
            return grid

        vox_size = np.random.rand(3) * 0.2 + 0.05
        vox_origin = torch.rand(3).to(device).to(dtype)

        pts = torch.randn(10000, 3).to(device=device, dtype=dtype)
        grid = GridBatch.from_points(fvdb.JaggedTensor(pts), voxel_sizes=vox_size, origins=vox_origin)
        grid = grid.dilated_grid(1)

        for builder in [build_from_ijk, build_from_pts, build_from_pts_nn, build_from_dense]:
            with self.assertRaises(ValueError):
                grid = builder(-vox_size, [0.01] * 3)

            with self.assertRaises(ValueError):
                grid = builder(-1.0, [0.01] * 3)

            with self.assertRaises(ValueError):
                grid = builder(vox_size * 0.0, [0.01] * 3)

            with self.assertRaises(ValueError):
                grid = builder(0.0, [0.01] * 3)

            with self.assertRaises(ValueError):
                grid = builder(vox_size, [0.01] * 4)

            with self.assertRaises(ValueError):
                grid = builder(vox_size, [0.01] * 2)

    @expand_tests(all_device_dtype_combos)
    def test_inverting_grid_indices(self, device, dtype):
        vox_size = 0.1

        # Unique IJK since for duplicates the permutation is non-bijective
        ijk = list(set([tuple([a for a in (np.random.randn(3) / vox_size).astype(np.int32)]) for _ in range(10000)]))
        ijk = torch.from_numpy(np.array([list(a) for a in ijk])).to(torch.int32).to(device)

        grid = GridBatch.from_ijk(fvdb.JaggedTensor(ijk), voxel_sizes=vox_size, origins=[0.0] * 3)

        inv_index = grid.inject_from_ijk(
            grid.jagged_like(ijk), grid.jagged_like(torch.arange(len(ijk), device=grid.device)), default_value=-1
        ).jdata

        target_inv_index = torch.full_like(grid.ijk.jdata[:, 0], -1)
        idx = grid.ijk_to_index(fvdb.JaggedTensor(ijk)).jdata
        for i in range(ijk.shape[0]):
            target_inv_index[idx[i]] = i

        self.assertTrue(torch.all(inv_index == target_inv_index))

        # Test functionality where size of inverse index's argument != len(grid.ijk)
        # Pick random ijk subset
        rand_ijks = []
        for i in range(grid.grid_count):
            ijks = grid.ijk.jdata[grid.ijk.jidx == i]
            rand_ijks.append(torch.unique(ijks[torch.randint(len(ijks), (50,), device=ijks.device)], dim=0))

        rand_ijks = fvdb.JaggedTensor(rand_ijks)

        # valid ijk indices
        rand_ijk_inv_indices = grid.inject_from_ijk(
            rand_ijks, rand_ijks.jagged_like(torch.arange(len(rand_ijks.jdata))), default_value=-1
        )
        inv_rand_ijk = grid.ijk.jdata[rand_ijk_inv_indices.jdata != -1]
        assert len(inv_rand_ijk) == len(rand_ijks.jdata)
        inv_rand_ijk = rand_ijks.jagged_like(inv_rand_ijk)

        def check_order(t1: torch.Tensor, t2: torch.Tensor):
            t1_list = t1.tolist()
            t2_list = t2.tolist()

            last_index = -1
            for elem in t2_list:
                try:
                    current_index = t1_list.index(elem)
                    # Check if the current index is greater than the last index
                    if current_index > last_index:
                        last_index = current_index
                    else:
                        return False
                except Exception:
                    return False
            return True

        for i, (inv_ijks, ijks) in enumerate(zip(inv_rand_ijk, rand_ijks)):
            # ensure output of inverse_index is a permutation of the input
            inv_ijks_sorted, _ = torch.sort(inv_ijks.jdata, dim=0)
            ijks_sorted, _ = torch.sort(ijks.jdata, dim=0)
            assert torch.equal(inv_ijks_sorted, ijks_sorted)

            # ensure output of inverse_index appears in ascending order in ijks
            assert check_order(grid.ijk.jdata[grid.ijk.jidx == i], inv_ijks.jdata)

    @expand_tests(all_device_dtype_combos)
    def test_inverting_grid_indices_batched(self, device, dtype):
        vox_size = 0.1

        # Unique IJK since for duplicates the permutation is non-bijective
        ijk = [
            list(
                set(
                    [
                        tuple([a for a in (np.random.randn(3) / vox_size).astype(np.int32)])
                        for _ in range(100 + np.random.randint(10))
                    ]
                )
            )
            for _ in range(3)
        ]
        ijk = [torch.from_numpy(np.array([list(a) for a in ijk_i])).to(torch.int32).to(device) for ijk_i in ijk]
        ijk = fvdb.JaggedTensor(ijk)

        grid = GridBatch.from_ijk(ijk, voxel_sizes=vox_size, origins=[0.0] * 3)

        unsorted_indices = fvdb.JaggedTensor([torch.arange(x.shape[0], device=grid.device) for x in ijk.unbind()])  # type: ignore
        inv_index = grid.inject_from_ijk(ijk, unsorted_indices, default_value=-1).jdata

        target_inv_index = torch.full_like(grid.ijk.jdata[:, 0], -1)
        idx = grid.ijk_to_index(ijk, cumulative=True)

        for i, ijk_i in enumerate(ijk):
            for j in range(ijk_i.rshape[0]):
                target_inv_index[idx[i].jdata[j]] = j

        self.assertTrue(torch.all(inv_index == target_inv_index))

        # Test functionality where size of inv_index's argument != len(grid.ijk)
        # Pick random ijk subset
        rand_ijks = []
        for i in range(grid.grid_count):
            ijks = grid[i].ijk.jdata
            rand_ijks.append(torch.unique(ijks[torch.randint(len(ijks), (50,), device=ijks.device)], dim=0))

        rand_ijks = fvdb.JaggedTensor(rand_ijks)
        unsorted_indices = fvdb.JaggedTensor([torch.arange(x.shape[0], device=grid.device) for x in rand_ijks.unbind()])  # type: ignore
        rand_ijk_inv_indices = grid.inject_from_ijk(rand_ijks, unsorted_indices, default_value=-1).jdata

        # # valid ijk indices
        inv_rand_ijk = grid.ijk[rand_ijk_inv_indices != -1]
        assert len(inv_rand_ijk.jdata) == len(rand_ijks.jdata)

        def check_order(t1: torch.Tensor, t2: torch.Tensor):
            t1_list = t1.tolist()
            t2_list = t2.tolist()

            last_index = -1
            for elem in t2_list:
                try:
                    current_index = t1_list.index(elem)
                    # Check if the current index is greater than the last index
                    if current_index > last_index:
                        last_index = current_index
                    else:
                        return False
                except ValueError:
                    return False
            return True

        for i, (inv_ijks, ijks) in enumerate(zip(inv_rand_ijk, rand_ijks)):
            # ensure output of inverse_index is a permutation of the input
            inv_ijks_sorted, _ = torch.sort(inv_ijks.jdata, dim=0)
            ijks_sorted, _ = torch.sort(ijks.jdata, dim=0)
            assert torch.equal(inv_ijks_sorted, ijks_sorted)

            # ensure output of inverse_index appears in ascending order in ijks
            assert check_order(grid.ijk.jdata[grid.ijk.jidx == i], inv_ijks.jdata)

    @expand_tests(all_device_dtype_combos)
    def test_invert_grid_indices_batched_noncumulative(self, device, dtype):
        batch_size = 5

        ijks = [torch.randint(-10, 10, (int(torch.randint(1_000, 10_000, (1,))), 3)) for i in range(batch_size)]
        ijks = fvdb.JaggedTensor([i.to(device) for i in ijks])
        unsorted_idxs = fvdb.JaggedTensor([torch.arange(i.shape[0], device=device) for i in ijks.unbind()])  # type: ignore
        gridbatch = fvdb.GridBatch.from_ijk(ijks)

        inv_idx = gridbatch.inject_from_ijk(ijks, unsorted_idxs, default_value=-1)

        assert torch.equal(ijks[inv_idx].jdata, gridbatch.ijk.jdata)

        # Test whether when the ijks > grid.ijks, and duplicate entries appear in the ijks, result is still valid
        ijks_unbound = ijks.unbind()
        assert all(isinstance(i, torch.Tensor) for i in ijks_unbound)
        double_ijks = fvdb.JaggedTensor([torch.cat([i, i]) for i in ijks_unbound])  # type: ignore
        unsorted_idxs = fvdb.JaggedTensor([torch.arange(i.shape[0], device=device) for i in double_ijks.unbind()])  # type: ignore
        d_inv_idx = gridbatch.inject_from_ijk(double_ijks, unsorted_idxs, default_value=-1)
        assert torch.equal(double_ijks[d_inv_idx].jdata, gridbatch.ijk.jdata)

    @expand_tests(all_device_dtype_combos)
    def test_ijk_to_index_batched_noncumulative(self, device, dtype):
        batch_size = 5

        ijks = [torch.randint(-10, 10, (int(torch.randint(1_000, 10_000, (1,))), 3)) for i in range(batch_size)]
        ijks = fvdb.JaggedTensor([i.to(device) for i in ijks])

        gridbatch = fvdb.GridBatch.from_ijk(ijks)

        idx = gridbatch.ijk_to_index(ijks, cumulative=False)

        assert torch.equal(ijks.jdata, gridbatch.ijk[idx].jdata)

        # Test whether when the ijks > grid.ijks, and duplicate entries appear in the ijks, result is still valid
        ijks_unbound = ijks.unbind()
        assert all(isinstance(i, torch.Tensor) for i in ijks_unbound)
        double_ijks = fvdb.JaggedTensor([torch.cat([i, i]) for i in ijks_unbound])  # type: ignore
        d_idx = gridbatch.ijk_to_index(double_ijks, cumulative=False)
        assert torch.equal(double_ijks.jdata, gridbatch.ijk[d_idx].jdata)

    @expand_tests(all_device_dtype_combos)
    def test_no_use_after_free_on_backward(self, device, dtype):

        grid, grid_d, p = make_grid_batch_and_jagged_point_data(device, dtype)

        # Primal
        primal_features = torch.rand((grid.total_voxels, 4), device=device, dtype=dtype)
        primal_features.requires_grad = True
        fv = grid.sample_trilinear(p, fvdb.JaggedTensor(primal_features)).jdata
        grad_out = torch.rand_like(fv.squeeze()) + 0.1
        del grid, grid_d
        fv.backward(grad_out)

    @expand_tests(all_device_dtype_combos)
    def test_ray_implicit_intersection(self, device, dtype):
        # Generate the SDF for a sphere on a grid
        N = 32
        sphere_rad = 0.35
        (
            ii,
            jj,
            kk,
        ) = torch.meshgrid([torch.arange(N)] * 3, indexing="ij")
        xx, yy, zz = (
            ii.float() / (float(N) - 1) - 0.5,
            jj.float() / (float(N) - 1) - 0.5,
            kk.float() / (float(N) - 1) - 0.5,
        )
        sphere_sdf = torch.sqrt(xx**2 + yy**2 + zz**2) - sphere_rad

        # Generate a bunch of points on the sphere which we'll send rays to
        cam_o = torch.tensor([0.0, 0.0, -2.0]).unsqueeze(0).repeat(100, 1)
        cam_targets = torch.randn(100, 3)
        cam_targets /= torch.norm(cam_targets, dim=-1, keepdim=True)
        cam_targets *= sphere_rad
        cam_targets += 0.5 - 0.5 / N
        cam_d = cam_targets - cam_o
        cam_d /= torch.norm(cam_d, dim=-1, keepdim=True)

        sphere_sdf, cam_o, cam_d = sphere_sdf.to(device), cam_o.to(device), cam_d.to(device)
        sphere_sdf, cam_o, cam_d = sphere_sdf.to(dtype), cam_o.to(dtype), cam_d.to(dtype)

        # Build a grid with the SDF
        grid = GridBatch.from_dense(
            1, [sphere_sdf.shape[i] for i in range(3)], [0] * 3, voxel_sizes=1.0 / N, origins=[0] * 3, device=device
        )
        sdf_p = grid.inject_from_dense_cminor(
            sphere_sdf.unsqueeze(-1).unsqueeze(0)
        ).jdata.squeeze()  # permuted sdf values

        # Intersect rays with the SDF
        isect = grid.ray_implicit_intersection(
            fvdb.JaggedTensor(cam_o), fvdb.JaggedTensor(cam_d), fvdb.JaggedTensor(sdf_p.squeeze())
        ).jdata
        hit_mask = isect >= 0.0
        self.assertTrue(hit_mask.sum().item() > 25)
        hit_pts = cam_o[hit_mask] + isect[hit_mask, None] * cam_d[hit_mask]

        # Sample intersected values and make sure they're within a half voxel from the true intersection
        sdf_samp = grid.sample_trilinear(fvdb.JaggedTensor(hit_pts), fvdb.JaggedTensor(sdf_p.unsqueeze(1))).jdata
        self.assertLess(sdf_samp.max().item(), 0.5 * torch.norm(grid.voxel_sizes[0]).item())

        # import polyscope as ps
        # ps.init()
        # xyz = grid.grid_to_world(grid.ijk.to(dtype))
        # pc = ps.register_point_cloud("sdf_p", xyz.cpu().numpy())
        # pc.add_scalar_quantity("sdf", sdf_p.cpu().numpy(), enabled=True)
        # pc.add_scalar_quantity("occ", sdf_p.cpu().numpy() <= 0.0, enabled=True)
        # ps.register_point_cloud("cam_target", cam_targets.numpy())
        # ps.register_point_cloud("cam_o", cam_o.cpu().numpy())
        # ps.register_point_cloud("hits", hit_pts.cpu().numpy())
        # ps.show()

    @expand_tests(all_device_dtype_combos)
    def test_ray_implicit_intersection_starts_inside_surface(self, device, dtype):
        # Regression test: a ray whose origin is INSIDE the surface should
        # report a hit at the EXIT crossing (where SDF flips back from
        # negative to positive), not -1 and not the bracket-entry of the
        # very first active voxel. This matches nanovdb::ZeroCrossing
        # semantics, which seeds the sign reference from the first valid
        # voxel and reports the first subsequent sign flip.
        N = 32
        sphere_rad = 0.35
        ii, jj, kk = torch.meshgrid([torch.arange(N)] * 3, indexing="ij")
        xx, yy, zz = (
            ii.float() / (float(N) - 1) - 0.5,
            jj.float() / (float(N) - 1) - 0.5,
            kk.float() / (float(N) - 1) - 0.5,
        )
        sphere_sdf = torch.sqrt(xx**2 + yy**2 + zz**2) - sphere_rad

        # Origin sits at the sphere center (in world coords this is
        # (0.5, 0.5, 0.5) since voxel_sizes=1/N and origins=[0,0,0]) so the
        # ray starts well inside the surface.
        origin_world = torch.tensor([0.5, 0.5, 0.5], dtype=torch.float32)

        # Six axis-aligned rays leaving the center should each hit the
        # sphere surface at distance ~ sphere_rad.
        directions = torch.tensor(
            [
                [1.0, 0.0, 0.0],
                [-1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, -1.0, 0.0],
                [0.0, 0.0, 1.0],
                [0.0, 0.0, -1.0],
            ],
            dtype=torch.float32,
        )
        ray_o = origin_world.unsqueeze(0).repeat(directions.shape[0], 1)
        ray_d = directions

        sphere_sdf = sphere_sdf.to(device).to(dtype)
        ray_o = ray_o.to(device).to(dtype)
        ray_d = ray_d.to(device).to(dtype)

        grid = GridBatch.from_dense(
            1, [sphere_sdf.shape[i] for i in range(3)], [0] * 3, voxel_sizes=1.0 / N, origins=[0] * 3, device=device
        )
        sdf_p = grid.inject_from_dense_cminor(sphere_sdf.unsqueeze(-1).unsqueeze(0)).jdata.squeeze()

        isect = grid.ray_implicit_intersection(
            fvdb.JaggedTensor(ray_o), fvdb.JaggedTensor(ray_d), fvdb.JaggedTensor(sdf_p.squeeze())
        ).jdata

        # Every ray must report a hit (no -1).
        self.assertTrue(torch.all(isect >= 0).item(), f"unexpected misses, isect={isect}")

        # The hit point should sit on the sphere surface within a voxel of
        # tolerance — bracket-entry precision is the worst case here.
        hit_pts = ray_o + isect.unsqueeze(-1) * ray_d
        sdf_samp = grid.sample_trilinear(fvdb.JaggedTensor(hit_pts), fvdb.JaggedTensor(sdf_p.unsqueeze(1))).jdata
        voxel_diag = torch.norm(grid.voxel_sizes[0]).item()
        self.assertLess(abs(sdf_samp).max().item(), voxel_diag)

    @expand_tests(all_device_dtype_combos)
    def test_ray_implicit_intersection_two_disjoint_regions(self, device, dtype):
        # Regression test: when a ray crosses two disjoint narrow-band
        # regions (here two separate spheres along +x), the reported hit
        # must lie on the surface of the FIRST region. Before band
        # continuity was tracked the algorithm could linearly interpolate
        # across the empty gap between bands and produce a hit time inside
        # that gap (i.e. nowhere near either surface).
        N = 64
        sphere_rad = 0.07
        ii, jj, kk = torch.meshgrid([torch.arange(N)] * 3, indexing="ij")
        xx, yy, zz = (
            ii.float() / (float(N) - 1) - 0.5,
            jj.float() / (float(N) - 1) - 0.5,
            kk.float() / (float(N) - 1) - 0.5,
        )
        # Two spheres, centered at (-0.25, 0, 0) and (+0.25, 0, 0) in
        # normalized [-0.5, 0.5] coords (so world coords (0.25, 0.5, 0.5)
        # and (0.75, 0.5, 0.5)). SDF is the min of the two per-sphere SDFs.
        sdf_a = torch.sqrt((xx + 0.25) ** 2 + yy**2 + zz**2) - sphere_rad
        sdf_b = torch.sqrt((xx - 0.25) ** 2 + yy**2 + zz**2) - sphere_rad
        scene_sdf = torch.minimum(sdf_a, sdf_b)

        # Ray starts at world x = -1 (well outside the bbox), aimed in +x.
        # World y, z = 0.5 to pass through both sphere centers.
        ray_o = torch.tensor([[-1.0, 0.5, 0.5]], dtype=torch.float32)
        ray_d = torch.tensor([[1.0, 0.0, 0.0]], dtype=torch.float32)

        scene_sdf = scene_sdf.to(device).to(dtype)
        ray_o = ray_o.to(device).to(dtype)
        ray_d = ray_d.to(device).to(dtype)

        grid = GridBatch.from_dense(
            1, [scene_sdf.shape[i] for i in range(3)], [0] * 3, voxel_sizes=1.0 / N, origins=[0] * 3, device=device
        )
        sdf_p = grid.inject_from_dense_cminor(scene_sdf.unsqueeze(-1).unsqueeze(0)).jdata.squeeze()

        isect = grid.ray_implicit_intersection(
            fvdb.JaggedTensor(ray_o), fvdb.JaggedTensor(ray_d), fvdb.JaggedTensor(sdf_p.squeeze())
        ).jdata

        self.assertTrue(torch.all(isect >= 0).item(), f"unexpected miss, isect={isect}")

        # Expected first-surface entry x-coord (world) ~ 0.25 - sphere_rad =
        # 0.18. Hit time along this ray equals the world-space distance
        # because |ray_d| == 1. The reported t must therefore be near
        # ray_o.x + 0.25 - sphere_rad - ray_o.x = 1 + 0.25 - 0.07 = 1.18,
        # i.e. far away from the gap region between the two spheres
        # (around x=0.5, t=1.5). One voxel of slack covers bracket-entry
        # precision.
        expected_t = (0.25 - sphere_rad) - (-1.0)
        gap_t = 0.5 - (-1.0)
        voxel_size = 1.0 / N
        self.assertLess(abs(isect.item() - expected_t), 2.0 * voxel_size)
        self.assertGreater(abs(isect.item() - gap_t), 5.0 * voxel_size)

    @expand_tests(all_device_dtype_combos)
    def test_ray_implicit_intersection_sign_of_zero(self, device, dtype):
        # Regression test (cf. nanovdb HDDA's "+-0" issue exercised in
        # TestNanoVDB.cc:1520-1552 and the paired-direction cases in
        # OpenVDB's TestLevelSetRayIntersector.cc:71-215). A ray with
        # direction (1, +0, +0) must produce the exact same hit time as
        # one with (1, -0, -0) (and likewise for y, z and negative
        # directions). This guards against sign-of-zero divergence in
        # the HDDA initialisation, where an unhandled `-0` axis would
        # produce a different stepping schedule from `+0`.
        N = 32
        sphere_rad = 0.3
        voxel_size = 1.0 / N
        sphere_center = torch.tensor([0.5, 0.5, 0.5])

        ii, jj, kk = torch.meshgrid([torch.arange(N, dtype=torch.float)] * 3, indexing="ij")
        xx = ii / N - sphere_center[0]
        yy = jj / N - sphere_center[1]
        zz = kk / N - sphere_center[2]
        sphere_sdf = (torch.sqrt(xx**2 + yy**2 + zz**2) - sphere_rad).to(device).to(dtype)

        grid = GridBatch.from_dense(1, [N, N, N], [0, 0, 0], voxel_sizes=voxel_size, origins=[0, 0, 0], device=device)
        sdf_p = grid.inject_from_dense_cminor(sphere_sdf.unsqueeze(-1).unsqueeze(0)).jdata.squeeze()

        # For each axis-aligned principal direction, the two listed
        # directions differ ONLY by the sign of the zeroed components.
        paired_dirs = [
            ([1.0, 0.0, 0.0], [1.0, -0.0, -0.0]),
            ([-1.0, 0.0, 0.0], [-1.0, -0.0, -0.0]),
            ([0.0, 1.0, 0.0], [-0.0, 1.0, -0.0]),
            ([0.0, -1.0, 0.0], [-0.0, -1.0, -0.0]),
            ([0.0, 0.0, 1.0], [-0.0, -0.0, 1.0]),
            ([0.0, 0.0, -1.0], [-0.0, -0.0, -1.0]),
        ]

        # Origin at the sphere centre so every axis-aligned ray must hit.
        ray_o = sphere_center.unsqueeze(0).to(device).to(dtype)

        for d_pos, d_neg in paired_dirs:
            d_pos_t = torch.tensor([d_pos], dtype=torch.float32).to(device).to(dtype)
            d_neg_t = torch.tensor([d_neg], dtype=torch.float32).to(device).to(dtype)

            isect_pos = grid.ray_implicit_intersection(
                fvdb.JaggedTensor(ray_o), fvdb.JaggedTensor(d_pos_t), fvdb.JaggedTensor(sdf_p)
            ).jdata
            isect_neg = grid.ray_implicit_intersection(
                fvdb.JaggedTensor(ray_o), fvdb.JaggedTensor(d_neg_t), fvdb.JaggedTensor(sdf_p)
            ).jdata

            self.assertTrue((isect_pos >= 0).all().item(), f"+0 dir miss: {d_pos}")
            self.assertTrue((isect_neg >= 0).all().item(), f"-0 dir miss: {d_neg}")
            self.assertTrue(
                torch.equal(isect_pos, isect_neg),
                f"sign-of-zero divergence: dir {d_pos} vs {d_neg}, isect {isect_pos.tolist()} vs {isect_neg.tolist()}",
            )

    @expand_tests(all_device_dtype_combos)
    def test_ray_implicit_intersection_axis_aligned_analytic(self, device, dtype):
        # Adapted from TestLevelSetRayIntersector.cc:43-247: axis-aligned
        # rays through the sphere centre should report a hit time within
        # a voxel diagonal of the analytic ray-sphere intersection root.
        # All six principal directions are exercised, which also catches
        # negative-axis HDDA back-stepping bugs (the "Jan@GitHub" case
        # in TestVolumeRayIntersector.cc:213-232).
        N = 64 if device == "cuda" else 32
        sphere_rad = 0.3
        voxel_size = 1.0 / N
        sphere_center = torch.tensor([0.5, 0.5, 0.5])

        ii, jj, kk = torch.meshgrid([torch.arange(N, dtype=torch.float)] * 3, indexing="ij")
        xx = ii / N - sphere_center[0]
        yy = jj / N - sphere_center[1]
        zz = kk / N - sphere_center[2]
        sphere_sdf = (torch.sqrt(xx**2 + yy**2 + zz**2) - sphere_rad).to(device).to(dtype)

        grid = GridBatch.from_dense(1, [N, N, N], [0, 0, 0], voxel_sizes=voxel_size, origins=[0, 0, 0], device=device)
        sdf_p = grid.inject_from_dense_cminor(sphere_sdf.unsqueeze(-1).unsqueeze(0)).jdata.squeeze()

        # Ray origin sits 0.5 world units outside the bbox along the
        # ±axis, aimed at the sphere centre. Analytic hit time is the
        # distance from origin to the nearest sphere surface point.
        cases = [
            (torch.tensor([-0.5, 0.5, 0.5]), torch.tensor([1.0, 0.0, 0.0])),
            (torch.tensor([1.5, 0.5, 0.5]), torch.tensor([-1.0, 0.0, 0.0])),
            (torch.tensor([0.5, -0.5, 0.5]), torch.tensor([0.0, 1.0, 0.0])),
            (torch.tensor([0.5, 1.5, 0.5]), torch.tensor([0.0, -1.0, 0.0])),
            (torch.tensor([0.5, 0.5, -0.5]), torch.tensor([0.0, 0.0, 1.0])),
            (torch.tensor([0.5, 0.5, 1.5]), torch.tensor([0.0, 0.0, -1.0])),
        ]
        expected_t = 1.0 - sphere_rad
        voxel_diag = (3.0**0.5) * voxel_size

        for ray_o, ray_d in cases:
            ray_o_t = ray_o.unsqueeze(0).to(device).to(dtype)
            ray_d_t = ray_d.unsqueeze(0).to(device).to(dtype)
            isect = grid.ray_implicit_intersection(
                fvdb.JaggedTensor(ray_o_t), fvdb.JaggedTensor(ray_d_t), fvdb.JaggedTensor(sdf_p)
            ).jdata
            self.assertTrue(
                (isect >= 0).all().item(),
                f"miss: o={ray_o.tolist()} d={ray_d.tolist()}",
            )
            err = abs(isect.item() - expected_t)
            self.assertLess(
                err,
                voxel_diag,
                f"hit-time {isect.item()} expected {expected_t} (err {err}), voxel_diag {voxel_diag} "
                f"for o={ray_o.tolist()} d={ray_d.tolist()}",
            )

    @expand_tests(all_device_dtype_combos)
    def test_ray_implicit_intersection_diagonal_analytic(self, device, dtype):
        # Adapted from TestLevelSetRayIntersector.cc:249-278: a diagonal
        # ray hitting the sphere surface should report a hit time within
        # a voxel diagonal of the analytic root. Unlike the axis-aligned
        # cases this exercises HDDA stepping along all three axes
        # simultaneously.
        N = 64 if device == "cuda" else 32
        sphere_rad = 0.3
        voxel_size = 1.0 / N
        sphere_center = torch.tensor([0.5, 0.5, 0.5])

        ii, jj, kk = torch.meshgrid([torch.arange(N, dtype=torch.float)] * 3, indexing="ij")
        xx = ii / N - sphere_center[0]
        yy = jj / N - sphere_center[1]
        zz = kk / N - sphere_center[2]
        sphere_sdf = (torch.sqrt(xx**2 + yy**2 + zz**2) - sphere_rad).to(device).to(dtype)

        grid = GridBatch.from_dense(1, [N, N, N], [0, 0, 0], voxel_sizes=voxel_size, origins=[0, 0, 0], device=device)
        sdf_p = grid.inject_from_dense_cminor(sphere_sdf.unsqueeze(-1).unsqueeze(0)).jdata.squeeze()

        # Ray from a corner of the bbox aimed at the sphere centre.
        ray_o_world = torch.tensor([-0.2, -0.2, -0.2])
        diff = sphere_center - ray_o_world
        ray_d_world = diff / diff.norm()  # unit-length toward centre
        analytic_t0 = diff.norm().item() - sphere_rad

        ray_o_t = ray_o_world.unsqueeze(0).to(device).to(dtype)
        ray_d_t = ray_d_world.unsqueeze(0).to(device).to(dtype)
        isect = grid.ray_implicit_intersection(
            fvdb.JaggedTensor(ray_o_t), fvdb.JaggedTensor(ray_d_t), fvdb.JaggedTensor(sdf_p)
        ).jdata

        voxel_diag = (3.0**0.5) * voxel_size
        self.assertTrue((isect >= 0).all().item(), f"miss: o={ray_o_world.tolist()} d={ray_d_world.tolist()}")
        err = abs(isect.item() - analytic_t0)
        self.assertLess(
            err,
            voxel_diag,
            f"hit-time {isect.item()} expected {analytic_t0} (err {err}), voxel_diag {voxel_diag}",
        )

    @expand_tests(all_device_dtype_combos)
    def test_ray_implicit_intersection_explicit_misses(self, device, dtype):
        # Adapted from TestLevelSetRayIntersector.cc:311-389
        # (testMissedIntersections): rays that miss the surface must
        # return -1, both for rays that completely miss the grid bbox
        # AND for rays that traverse the bbox but never cross the zero
        # level set. The existing fvdb ray_implicit_intersection tests
        # only assert positive hits; the miss path was unguarded.
        N = 32
        sphere_rad = 0.3
        voxel_size = 1.0 / N
        sphere_center = torch.tensor([0.5, 0.5, 0.5])

        ii, jj, kk = torch.meshgrid([torch.arange(N, dtype=torch.float)] * 3, indexing="ij")
        xx = ii / N - sphere_center[0]
        yy = jj / N - sphere_center[1]
        zz = kk / N - sphere_center[2]
        sphere_sdf = (torch.sqrt(xx**2 + yy**2 + zz**2) - sphere_rad).to(device).to(dtype)

        grid = GridBatch.from_dense(1, [N, N, N], [0, 0, 0], voxel_sizes=voxel_size, origins=[0, 0, 0], device=device)
        sdf_p = grid.inject_from_dense_cminor(sphere_sdf.unsqueeze(-1).unsqueeze(0)).jdata.squeeze()

        miss_cases = [
            # Ray bypasses the bbox entirely (y stays at 5.0, well outside [0, 1]).
            (torch.tensor([-0.5, 5.0, 0.5]), torch.tensor([1.0, 0.0, 0.0])),
            # Ray clips a corner of the bbox at (y=0.05, z=0.05); along
            # this line the SDF stays well above zero (min distance to
            # sphere centre ~0.636, so SDF >= 0.336 throughout).
            (torch.tensor([-0.5, 0.05, 0.05]), torch.tensor([1.0, 0.0, 0.0])),
            # Ray points away from the bbox and never enters it.
            (torch.tensor([-0.5, -0.5, -0.5]), torch.tensor([0.0, 0.0, -1.0])),
            # Ray traverses the bbox along a face-aligned path that
            # grazes outside the sphere on +y.
            (torch.tensor([-0.5, 0.95, 0.5]), torch.tensor([1.0, 0.0, 0.0])),
        ]
        for ray_o, ray_d in miss_cases:
            ray_o_t = ray_o.unsqueeze(0).to(device).to(dtype)
            ray_d_t = ray_d.unsqueeze(0).to(device).to(dtype)
            isect = grid.ray_implicit_intersection(
                fvdb.JaggedTensor(ray_o_t), fvdb.JaggedTensor(ray_d_t), fvdb.JaggedTensor(sdf_p)
            ).jdata
            self.assertEqual(
                isect.item(),
                -1.0,
                f"expected miss (-1), got {isect.item()} for o={ray_o.tolist()} d={ray_d.tolist()}",
            )

    @expand_tests(all_device_dtype_combos)
    def test_ray_implicit_intersection_non_trivial_transform(self, device, dtype):
        # Adapted from TestLevelSetRayIntersector.cc:99-216 (which uses
        # `s = 0.5, 1.5, 1.0` voxel sizes and sphere centres at
        # (20, 0, 0), (0, 20, 0), (0, 0, 20)). Every existing fvdb
        # ray_implicit_intersection test runs with `voxel_sizes=1/N,
        # origins=[0,0,0]`, leaving `transform.applyToRay` (in
        # RayImplicitIntersection.cu) unexercised for non-identity
        # transforms.
        N = 32
        voxel_size = 0.25
        grid_origin = (10.0, 20.0, 30.0)
        sphere_rad = 2.0

        # Sphere centred in world space at the centre of the grid bbox.
        sphere_center = torch.tensor(
            [
                grid_origin[0] + N * voxel_size / 2,
                grid_origin[1] + N * voxel_size / 2,
                grid_origin[2] + N * voxel_size / 2,
            ]
        )

        ii, jj, kk = torch.meshgrid([torch.arange(N, dtype=torch.float)] * 3, indexing="ij")
        xx = ii * voxel_size + grid_origin[0] - sphere_center[0]
        yy = jj * voxel_size + grid_origin[1] - sphere_center[1]
        zz = kk * voxel_size + grid_origin[2] - sphere_center[2]
        sphere_sdf = (torch.sqrt(xx**2 + yy**2 + zz**2) - sphere_rad).to(device).to(dtype)

        grid = GridBatch.from_dense(
            1, [N, N, N], [0, 0, 0], voxel_sizes=voxel_size, origins=list(grid_origin), device=device
        )
        sdf_p = grid.inject_from_dense_cminor(sphere_sdf.unsqueeze(-1).unsqueeze(0)).jdata.squeeze()

        # Ray fired along +x toward the sphere centre, originating
        # 1 world unit before the bbox.
        ray_o_world = torch.tensor([grid_origin[0] - 1.0, sphere_center[1].item(), sphere_center[2].item()])
        ray_d_world = torch.tensor([1.0, 0.0, 0.0])
        ray_o_t = ray_o_world.unsqueeze(0).to(device).to(dtype)
        ray_d_t = ray_d_world.unsqueeze(0).to(device).to(dtype)

        isect = grid.ray_implicit_intersection(
            fvdb.JaggedTensor(ray_o_t), fvdb.JaggedTensor(ray_d_t), fvdb.JaggedTensor(sdf_p)
        ).jdata

        expected_t = sphere_center[0].item() - sphere_rad - ray_o_world[0].item()
        voxel_diag = (3.0**0.5) * voxel_size
        self.assertTrue((isect >= 0).all().item())
        self.assertLess(
            abs(isect.item() - expected_t),
            voxel_diag,
            f"hit-time {isect.item()} expected {expected_t}, voxel_diag {voxel_diag}",
        )

    @expand_tests(all_device_dtype_combos)
    def test_ray_implicit_intersection_high_resolution_sweep(self, device, dtype):
        # Stress test adapted from TestLevelSetRayIntersector.cc:280-308:
        # fire a 2-D grid of axis-aligned rays at an SDF sphere and
        # verify every reported hit lands on the sphere surface within
        # one voxel diagonal. This exercises the linear-interpolation
        # branch (lines 121-136 of RayImplicitIntersection.cu) over
        # thousands of rays — a uniform half-voxel bias would slip
        # past the existing 3 tests but get caught here.
        if dtype == torch.float16:
            self.skipTest("fp16 sweep precision insufficient for voxel-diagonal tolerance")
        N = 64 if device == "cuda" else 32
        width = 64 if device == "cuda" else 32
        sphere_rad = 0.3
        voxel_size = 1.0 / N
        sphere_center = torch.tensor([0.5, 0.5, 0.5])

        ii, jj, kk = torch.meshgrid([torch.arange(N, dtype=torch.float)] * 3, indexing="ij")
        xx = ii / N - sphere_center[0]
        yy = jj / N - sphere_center[1]
        zz = kk / N - sphere_center[2]
        sphere_sdf = (torch.sqrt(xx**2 + yy**2 + zz**2) - sphere_rad).to(device).to(dtype)

        grid = GridBatch.from_dense(1, [N, N, N], [0, 0, 0], voxel_sizes=voxel_size, origins=[0, 0, 0], device=device)
        sdf_p = grid.inject_from_dense_cminor(sphere_sdf.unsqueeze(-1).unsqueeze(0)).jdata.squeeze()

        # Sweep ray origins on a 2-D grid in the xy plane at z = -0.5,
        # all firing along +z. Origins span the full bbox in xy plus a
        # 0.05 world-unit margin so the rays at the edges of the sweep
        # also cleanly miss.
        margin = 0.05
        coords = torch.linspace(-margin, 1.0 + margin, width)
        gx, gy = torch.meshgrid(coords, coords, indexing="ij")
        rays_o = torch.stack([gx.flatten(), gy.flatten(), torch.full((width * width,), -0.5)], dim=-1)
        rays_d = torch.tensor([0.0, 0.0, 1.0]).expand(width * width, 3).contiguous()
        rays_o_t = rays_o.to(device).to(dtype)
        rays_d_t = rays_d.to(device).to(dtype)

        isect = grid.ray_implicit_intersection(
            fvdb.JaggedTensor(rays_o_t), fvdb.JaggedTensor(rays_d_t), fvdb.JaggedTensor(sdf_p)
        ).jdata
        hit_mask = isect >= 0.0

        # The sphere covers a known fraction of the swept square. The
        # area of the analytic shadow disk (radius 0.3) divided by the
        # window area (1.1 x 1.1) is ~0.234. Require at least 70% of
        # that as a sanity floor.
        sphere_xy_area_frac = 3.14159265 * sphere_rad**2 / ((1.0 + 2 * margin) ** 2)
        expected_hits_low = int(0.7 * sphere_xy_area_frac * width**2)
        self.assertGreater(
            hit_mask.sum().item(),
            expected_hits_low,
            f"only {hit_mask.sum().item()} hits, expected at least {expected_hits_low}",
        )

        # Each hit point must lie on the sphere surface within a voxel
        # diagonal of slack (matches the bracket-entry precision the
        # interp branch can guarantee).
        o_hits = rays_o_t[hit_mask]
        d_hits = rays_d_t[hit_mask]
        t_hits = isect[hit_mask]
        hit_pts = o_hits + t_hits.unsqueeze(-1) * d_hits
        # Promote to fp32 for the geometric distance calculation so
        # this check stays meaningful for fp16 ray data (skipped above
        # but kept robust here).
        sc_f32 = sphere_center.to(device).to(torch.float32)
        hit_pts_f32 = hit_pts.to(torch.float32)
        hit_dists = (hit_pts_f32 - sc_f32.unsqueeze(0)).norm(dim=-1)
        position_err = (hit_dists - sphere_rad).abs()
        voxel_diag = (3.0**0.5) * voxel_size
        max_err = position_err.max().item()
        self.assertLess(
            max_err,
            voxel_diag,
            f"max sphere-surface position err {max_err} exceeds voxel diag {voxel_diag} "
            f"over {hit_mask.sum().item()} hits",
        )

    @expand_tests(all_device_dtype_combos)
    def test_ray_implicit_intersection_single_voxel_bracket_entry(self, device, dtype):
        # Pin down the linear-interpolation branch on
        # RayImplicitIntersection.cu:121-136.
        #
        # fvdb stores values at primal voxel positions (world coord
        # i * voxel_size + origin). The trilinear sampler treats those
        # as 8 corners of an interpolation cube around a query point
        # (uses primalTransform; see SampleTrilinear.cu:43 + the
        # `xyz.floor()` in TrilinearStencil.h). The ray-marching
        # kernels — including this one — use dualTransform (see
        # RayImplicitIntersection.cu:79), which shifts the ray by half
        # a voxel in voxel space so that the HDDA's voxel-space cells
        # [i, i+1] map back to world-space cells of width voxel_size
        # CENTERED at the primal voxel position. Equivalently: a value
        # stored at primal voxel `i` is the cell-centered sample for
        # the cell that spans world x in [(i-0.5)*w + origin,
        # (i+0.5)*w + origin]. These are the same world positions
        # described two different ways; the kernel's linear interp
        # between two adjacent cell centers equals the linear interp
        # between two adjacent corner samples spaced one voxel apart.
        #
        # Test setup: SDF = +1 for i < 4, -1 for i >= 4, voxel_size=1,
        # origin=0. The two bracketing samples sit at world x=3 (+1)
        # and x=4 (-1). A symmetric +1/-1 step puts the linearly
        # interpolated zero at world x=3.5 exactly, so a ray from
        # world x=-1 along +x reports hit time t=4.5.
        N = 8
        voxel_size = 1.0
        sdf_dense = torch.full((N, N, N), 1.0)
        sdf_dense[4:, :, :] = -1.0
        sdf_dense = sdf_dense.to(device).to(dtype)

        grid = GridBatch.from_dense(1, [N, N, N], [0, 0, 0], voxel_sizes=voxel_size, origins=[0, 0, 0], device=device)
        sdf_p = grid.inject_from_dense_cminor(sdf_dense.unsqueeze(-1).unsqueeze(0)).jdata.squeeze()

        ray_o = torch.tensor([[-1.0, 4.0, 4.0]]).to(device).to(dtype)
        ray_d = torch.tensor([[1.0, 0.0, 0.0]]).to(device).to(dtype)
        isect = grid.ray_implicit_intersection(
            fvdb.JaggedTensor(ray_o), fvdb.JaggedTensor(ray_d), fvdb.JaggedTensor(sdf_p)
        ).jdata
        self.assertTrue((isect >= 0).all().item())
        # Quarter-voxel tolerance covers numerical noise around the
        # exact analytic answer of t=4.5.
        self.assertLess(
            abs(isect.item() - 4.5),
            0.25 * voxel_size,
            f"hit-time {isect.item()} expected ~4.5 (linear-interp zero crossing) within quarter voxel",
        )

    @expand_tests(all_device_dtype_combos)
    def test_ray_implicit_intersection_no_data_zero_prefix(self, device, dtype):
        # Regression test for issue #692: a ray that starts far from the
        # surface band must report the FIRST genuine sign change, not a
        # spurious crossing seeded by the no-data prefix.
        #
        # Sparse fvdb SDFs (e.g. integrate_tsdf + reinitialize_sdf) leave
        # active-but-unobserved voxels at exactly 0: reinitialize_sdf gives
        # an exactly-0 voxel a zero frozen sign and never moves it.
        # Mathematically sgn(0) == 0, so if the kernel treated 0 as a
        # real sign it would latch the very first 0 voxel as its reference
        # and flag a "sign change" the instant the ray reached the first
        # signed (+/-) voxel — collapsing the hit to ~a voxel from the
        # origin regardless of where the real surface is. The kernel must
        # instead treat 0 as a gap (like NaN): it neither seeds the sign
        # reference nor triggers a hit.
        #
        # Setup along +x (voxel_size=1, origin=0): i in [0,3] = 0 (no-data
        # prefix), i in [4,5] = +1 (outside band), i in [6,7] = -1 (inside).
        # The only true crossing is the +1 -> -1 step bracketed by the
        # samples at world x=5 and x=6, whose symmetric interpolated zero
        # sits at world x=5.5. A ray from world x=-1 along +x therefore hits
        # at t=6.5. The buggy kernel instead reported ~t=4.5 (a bogus 0->+1
        # "crossing" near the start of the signed band).
        N = 8
        voxel_size = 1.0
        sdf_dense = torch.zeros((N, N, N))
        sdf_dense[4:6, :, :] = 1.0
        sdf_dense[6:, :, :] = -1.0
        sdf_dense = sdf_dense.to(device).to(dtype)

        grid = GridBatch.from_dense(1, [N, N, N], [0, 0, 0], voxel_sizes=voxel_size, origins=[0, 0, 0], device=device)
        sdf_p = grid.inject_from_dense_cminor(sdf_dense.unsqueeze(-1).unsqueeze(0)).jdata.squeeze()

        ray_o = torch.tensor([[-1.0, 4.0, 4.0]]).to(device).to(dtype)
        ray_d = torch.tensor([[1.0, 0.0, 0.0]]).to(device).to(dtype)
        isect = grid.ray_implicit_intersection(
            fvdb.JaggedTensor(ray_o), fvdb.JaggedTensor(ray_d), fvdb.JaggedTensor(sdf_p)
        ).jdata
        self.assertTrue((isect >= 0).all().item(), f"unexpected miss, isect={isect}")
        self.assertLess(
            abs(isect.item() - 6.5),
            0.25 * voxel_size,
            f"hit-time {isect.item()} expected ~6.5 (true +1->-1 crossing); a value near 4.5 means "
            f"the no-data (0) prefix spuriously seeded the sign reference (issue #692)",
        )

    @parameterized.expand(["cpu", "cuda"])
    def test_ray_implicit_intersection_wrong_scalar_count_errors(self, device):
        # ray_implicit_intersection iterates leaf voxels (HDDALeafVoxelIterator)
        # and indexes gridScalars by getValue(ijk)-1, which is only valid with
        # exactly one scalar per active voxel. A mismatched count must raise an
        # error that points at the iterator contract rather than a generic
        # shape complaint, so a caller with per-active-value data knows to use
        # HDDAActiveValueIterator instead.
        N = 8
        grid = GridBatch.from_dense(1, [N, N, N], [0, 0, 0], voxel_sizes=1.0 / N, origins=[0, 0, 0], device=device)
        num_voxels = int(grid.total_voxels)
        bad_scalars = torch.zeros(num_voxels - 1, device=device, dtype=torch.float32)  # one too few
        ray_o = torch.tensor([[-1.0, 0.5, 0.5]], device=device, dtype=torch.float32)
        ray_d = torch.tensor([[1.0, 0.0, 0.0]], device=device, dtype=torch.float32)
        with self.assertRaisesRegex(RuntimeError, "HDDALeafVoxelIterator"):
            grid.ray_implicit_intersection(
                fvdb.JaggedTensor(ray_o), fvdb.JaggedTensor(ray_d), fvdb.JaggedTensor(bad_scalars)
            )

    @expand_tests(list(itertools.product(["cpu", "cuda"], [torch.float16, torch.float32, torch.float64])))
    def test_marching_cubes(self, device, dtype):
        # Generate the SDF for a sphere on a grid
        N = 32 if device == "cpu" else 64
        sphere_rads = [0.5, 0.33, 0.3, 0.28, 0.25]
        for batch_size in [1, 3, 5]:
            # Build a dense tensor of SDF values
            (
                ii,
                jj,
                kk,
            ) = torch.meshgrid([torch.arange(N, device=device)] * 3, indexing="ij")  # index space [0, N-1]
            xx, yy, zz = (
                ii.float() / (float(N) - 1) - 0.5,
                jj.float() / (float(N) - 1) - 0.5,
                kk.float() / (float(N) - 1) - 0.5,
            )  # normalize to [-1, 1]
            sphere_sdf = torch.stack(
                [-torch.sqrt(xx**2 + yy**2 + zz**2) + sphere_rad for sphere_rad in sphere_rads[:batch_size]]
            ).unsqueeze(-1)  # [B, N, N, N, 1] sdf
            # Cast to the parameterized dtype so the test exercises each
            # marching-cubes path (CUDA fp32/fp16 -> fast, CUDA fp64 and
            # CPU -> legacy).
            sphere_sdf = sphere_sdf.to(dtype)

            # Build a grid with the SDF
            grid = GridBatch.from_dense(
                batch_size,
                [sphere_sdf[0].shape[i] for i in range(3)],
                [0] * 3,
                voxel_sizes=1.0 / N,
                origins=[0] * 3,
                device=device,
            )
            sdf_p = grid.inject_from_dense_cminor(sphere_sdf)  # permuted sdf values

            for level in [0.0, 0.2, -0.2]:
                v, f, _ = grid.marching_cubes(sdf_p, level)

                # Output vertex dtype should match input SDF dtype. The fast
                # path keeps this by downcasting retVertices at the end.
                self.assertEqual(v[0].jdata.dtype, dtype)

                for bi in range(batch_size):
                    mesh_radius = torch.linalg.norm(
                        v[bi].jdata.float() - torch.tensor([[0.5] * 3], device=device), axis=1
                    )
                    vox_size = torch.norm(grid.voxel_sizes[bi])
                    self.assertTrue(torch.all(mesh_radius - sphere_rads[bi] < vox_size / 2.0 - level))
                    self.assertTrue(torch.all(torch.logical_and(f[bi].jdata >= 0, f[bi].jdata < v[bi].jdata.shape[0])))
                # import polyscope as ps
                # ps.init()
                # ps.register_surface_mesh("marching_cubes", v.cpu()[0].jdata.numpy(), f.cpu()[0].jdata.numpy())
                # ps.show()

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required for fp16 MC fast path")
    def test_marching_cubes_fp16_matches_fp32(self):
        """
        The CUDA fp16 path in `marchingCubes` uses the fast path with kernel-
        side `fp16 -> fp32` per-load casts (no transient fp32 buffer). This
        test pins that the fp16 output is numerically close to fp32 (within
        fp16's resolution) and that the topology matches exactly.
        """
        device = "cuda"
        N = 64
        ii, jj, kk = torch.meshgrid([torch.arange(N, device=device)] * 3, indexing="ij")
        xx = ii.float() / (N - 1) - 0.5
        yy = jj.float() / (N - 1) - 0.5
        zz = kk.float() / (N - 1) - 0.5
        sphere_sdf_fp32 = (-torch.sqrt(xx**2 + yy**2 + zz**2) + 0.5).unsqueeze(-1).unsqueeze(0)

        grid = GridBatch.from_dense(
            1,
            list(sphere_sdf_fp32[0].shape[:3]),
            [0] * 3,
            voxel_sizes=1.0 / N,
            origins=[0] * 3,
            device=device,
        )
        sdf_fp32 = grid.inject_from_dense_cminor(sphere_sdf_fp32)
        sdf_fp16 = grid.inject_from_dense_cminor(sphere_sdf_fp32.half())

        v32, f32, _ = grid.marching_cubes(sdf_fp32, 0.0)
        v16, f16, _ = grid.marching_cubes(sdf_fp16, 0.0)

        # Topology must be identical: fp32 and fp16 input run the same
        # kernel logic; only the per-load cast differs.
        self.assertEqual(v32[0].jdata.shape, v16[0].jdata.shape)
        self.assertEqual(f32[0].jdata.shape, f16[0].jdata.shape)

        # Output dtypes preserved per legacy contract.
        self.assertEqual(v32[0].jdata.dtype, torch.float32)
        self.assertEqual(v16[0].jdata.dtype, torch.float16)

        # Vertices agree to fp16 precision (~2^-10 at unit range).
        max_dev = (v32[0].jdata - v16[0].jdata.float()).abs().max().item()
        self.assertLess(max_dev, 1.0e-3, f"fp16 vs fp32 MC vertex deviation {max_dev:.2e} exceeds fp16 resolution")

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required for the marching cubes fast path")
    def test_marching_cubes_sparse_leaves_avoid_per_leaf_buffers(self):
        """
        A grid with one active voxel per leaf allocates per active voxel, not
        per leaf slot: a per-leaf-slot classify buffer would need 512 bytes for
        every active voxel here.
        """
        import fvdb as fv

        device = "cuda"
        n = 64  # 262144 leaves; the per-leaf-slot buffer alone would be 128 MiB
        r = torch.arange(n, device=device) * 8
        ijk = torch.stack(torch.meshgrid(r, r, r, indexing="ij"), dim=-1).reshape(-1, 3).to(torch.int32)
        grid = fv.Grid.from_ijk(ijk, voxel_size=1.0)
        self.assertEqual(grid.num_voxels, n**3)
        field = torch.randn(grid.num_voxels, device=device)

        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        base = torch.cuda.memory_allocated()
        grid.marching_cubes(field, 0.0)
        torch.cuda.synchronize()
        peak = torch.cuda.max_memory_allocated() - base
        self.assertLess(peak, 32 * 1024 * 1024)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required for the marching cubes fast path")
    def test_marching_cubes_cuda_matches_cpu_on_sparse_leaves(self):
        """
        The CUDA fast path meshes grids with sparsely occupied leaves (a 3^3
        blob per 8^3 leaf, 27 active voxels per leaf) exactly as the CPU
        implementation does: for one grid, and for a batch that holds an empty
        grid and blobs whose cubes cross leaf boundaries.
        """
        leaf = 8  # NanoVDB leaf edge in voxels
        inside, straddle = 3, leaf - 1  # blob-centre offsets within a leaf; the second crosses into the next leaf
        radius = 0.8
        gen = torch.Generator().manual_seed(0)
        offsets = torch.stack(torch.meshgrid(*[torch.arange(-1, 2)] * 3, indexing="ij"), dim=-1).reshape(-1, 3)
        blob_field = offsets.float().norm(dim=1) - radius

        def blobs(count):
            leaves = torch.randint(-20, 20, (count, 3), generator=gen).unique(dim=0)
            # Every fourth blob straddles a leaf boundary.
            centre_offset = torch.where((torch.arange(leaves.shape[0]) % 4 == 0)[:, None], straddle, inside)
            centres = leaves * leaf + centre_offset
            ijk = (centres[:, None, :] + offsets[None]).reshape(-1, 3).to(torch.int32)
            return ijk, blob_field.repeat(centres.shape[0])

        empty = (torch.zeros(0, 3, dtype=torch.int32), torch.zeros(0))
        parts = [blobs(400), empty, blobs(100)]
        for batch in (parts[:1], parts):
            ijk = JaggedTensor([p[0] for p in batch])
            grid = GridBatch.from_ijk(ijk, voxel_sizes=0.1, origins=0.0)
            # Blobs are disjoint, so each voxel takes its own blob's distance.
            field = torch.empty(grid.total_voxels)
            field[grid.ijk_to_index(ijk, cumulative=True).jdata] = torch.cat([p[1] for p in batch])
            field = grid.jagged_like(field)

            v_cpu, f_cpu, _ = grid.marching_cubes(field, 0.0)
            v_cuda, f_cuda, _ = grid.to("cuda").marching_cubes(field.to("cuda"), 0.0)
            for i, part in enumerate(batch):
                self.assertEqual(f_cpu[i].jdata.shape[0] > 0, part[0].shape[0] > 0)
                torch.testing.assert_close(v_cuda[i].jdata.cpu(), v_cpu[i].jdata, atol=1e-6, rtol=0)
                self.assertTrue(torch.equal(f_cuda[i].jdata.cpu(), f_cpu[i].jdata), f"B={len(batch)} grid {i} faces")

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_marching_cubes_large_batches_match_per_grid(self):
        """
        Each grid of a batch meshes the same as on its own, including batches
        past the fast path's 8-grid packed-key limit, which fall back to the
        legacy implementation.
        """
        device = "cuda"
        N = 16
        ii, jj, kk = torch.meshgrid([torch.arange(N, device=device)] * 3, indexing="ij")
        xx, yy, zz = (t.float() / (N - 1) - 0.5 for t in (ii, jj, kk))
        dist = torch.sqrt(xx**2 + yy**2 + zz**2)

        def sphere_sdfs(count):
            radii = torch.linspace(0.2, 0.45, count, device=device)
            return [(r - dist).unsqueeze(-1).unsqueeze(0) for r in radii]

        def mesh(sdfs):
            grid = GridBatch.from_dense(
                len(sdfs), [N, N, N], [0] * 3, voxel_sizes=1.0 / N, origins=[0] * 3, device=device
            )
            field = grid.inject_from_dense_cminor(torch.cat(sdfs))
            return grid.marching_cubes(field, 0.0)

        for batch_size in (8, 12, 17):
            sdfs = sphere_sdfs(batch_size)
            verts, faces, _ = mesh(sdfs)
            for i in range(batch_size):
                ref_verts, ref_faces, _ = mesh(sdfs[i : i + 1])
                # Shared edge vertices may be interpolated from either side, so
                # positions can differ by an ulp between calls.
                torch.testing.assert_close(verts[i].jdata, ref_verts[0].jdata, atol=1e-6, rtol=0)
                self.assertTrue(torch.equal(faces[i].jdata, ref_faces[0].jdata), f"B={batch_size} grid {i} faces")

    @expand_tests(list(itertools.product(["cuda"], [torch.float32, torch.float64])))
    def test_integrate_tsdf_pixel_weight_blending(self, device, dtype):
        """Verify that per-pixel weights are applied to *new* samples during TSDF integration."""
        N = 8
        voxel_size = 0.1
        trunc_dist = 0.4
        depth1 = 1.2
        depth2 = 1.0
        pw = 3.0

        origin = torch.tensor([-N * voxel_size / 2, -N * voxel_size / 2, 1.0], device=device, dtype=dtype)
        grid = GridBatch.from_dense(
            1,
            [N, N, N],
            [0, 0, 0],
            voxel_sizes=voxel_size,
            origins=origin.tolist(),
            device=device,
        )

        cam_to_world = torch.eye(4, device=device, dtype=dtype).unsqueeze(0)
        img_h, img_w = 100, 100
        proj = torch.tensor(
            [
                [100.0, 0, 50.0],
                [0, 100.0, 50.0],
                [0, 0, 1],
            ],
            device=device,
            dtype=dtype,
        ).unsqueeze(0)

        depth_img1 = torch.full((1, img_h, img_w), depth1, device=device, dtype=dtype)
        depth_img2 = torch.full((1, img_h, img_w), depth2, device=device, dtype=dtype)

        tsdf_init = fvdb.JaggedTensor(torch.zeros(grid.total_voxels, device=device, dtype=dtype))
        weights_init = fvdb.JaggedTensor(torch.zeros(grid.total_voxels, device=device, dtype=dtype))

        grid1, tsdf1, w1 = grid.integrate_tsdf(
            trunc_dist,
            proj,
            cam_to_world,
            tsdf_init,
            weights_init,
            depth_img1,
            weight_images=None,
        )

        weight_img = torch.full((1, img_h, img_w), pw, device=device, dtype=dtype)
        grid2_w, tsdf2_w, w2_w = grid1.integrate_tsdf(
            trunc_dist,
            proj,
            cam_to_world,
            tsdf1,
            w1,
            depth_img2,
            weight_images=weight_img,
        )
        grid2_u, tsdf2_u, w2_u = grid1.integrate_tsdf(
            trunc_dist,
            proj,
            cam_to_world,
            tsdf1,
            w1,
            depth_img2,
            weight_images=None,
        )

        atol = dtype_to_atol(dtype)

        self.assertEqual(grid2_w.total_voxels, grid2_u.total_voxels)

        m = w2_w.jdata.flatten() != w2_u.jdata.flatten()
        self.assertTrue(m.any(), "Some voxels should have been updated")

        # Weights must accumulate pw (not 1): w2_w - w2_u == pw - 1
        torch.testing.assert_close(
            w2_w.jdata.flatten()[m] - w2_u.jdata.flatten()[m],
            torch.full_like(w2_w.jdata.flatten()[m], pw - 1.0),
            atol=atol,
            rtol=0,
        )

        # Sample TSDF at known points and verify against the weighted-average formula:
        #   expected = (1 * s1 + pw * s2) / (1 + pw),  where s = clamp((depth - z) / trunc, max=1)
        query_world = torch.tensor(
            [[0.0, 0.0, 1.0], [0.0, 0.0, 1.1], [0.0, 0.0, 1.2]],
            device=device,
            dtype=dtype,
        )
        query_z = query_world[:, 2]

        s1 = torch.clamp((depth1 - query_z) / trunc_dist, max=1.0)
        s2 = torch.clamp((depth2 - query_z) / trunc_dist, max=1.0)
        expected_tsdf = (1.0 * s1 + pw * s2) / (1.0 + pw)

        pts = fvdb.JaggedTensor(query_world)
        tsdf2_w_2d = fvdb.JaggedTensor(tsdf2_w.jdata.unsqueeze(-1))
        sampled = grid2_w.sample_trilinear(pts, tsdf2_w_2d).jdata.flatten()
        torch.testing.assert_close(sampled, expected_tsdf, atol=atol, rtol=0)

        # Same check for the uniform run (implicit weight_images=1)
        expected_tsdf_u = (1.0 * s1 + 1.0 * s2) / (1.0 + 1.0)
        tsdf2_u_2d = fvdb.JaggedTensor(tsdf2_u.jdata.unsqueeze(-1))
        sampled_u = grid2_u.sample_trilinear(pts, tsdf2_u_2d).jdata.flatten()
        torch.testing.assert_close(sampled_u, expected_tsdf_u, atol=atol, rtol=0)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required for integrate_tsdf_from_points")
    def test_integrate_tsdf_from_points_single_ray_is_exact(self):
        """
        For a single LiDAR ray from origin to (R, 0, 0), the per-voxel
        TSDF along the ray direction should be exactly
        (R - voxel_x) / truncation, clamped to [-1, 1]. This pins the
        running-sum kernel's core signed-distance arithmetic.
        """
        import fvdb as fv

        device = "cuda"
        voxel_size = 0.05
        trunc = 3 * voxel_size
        R = 1.0
        points = torch.tensor([[R, 0.0, 0.0]], device=device, dtype=torch.float32)
        sensor_origin = torch.zeros(3, device=device, dtype=torch.float32)

        grid = fv.Grid.from_dense(
            dense_dims=[64, 64, 32],
            ijk_min=[-32, -32, -16],
            voxel_size=voxel_size,
            origin=[0, 0, 0],
            device=device,
        )
        tsdf = torch.zeros(grid.num_voxels, device=device, dtype=torch.float32)
        weights = torch.zeros(grid.num_voxels, device=device, dtype=torch.float32)

        new_grid, new_tsdf, new_weights = grid.integrate_tsdf_from_points(
            truncation_distance=trunc,
            points=points,
            sensor_origin=sensor_origin,
            tsdf=tsdf,
            weights=weights,
            carve_free_space=True,
        )

        # Find voxels at y=z=0 along +x, in the truncation band around R.
        # Index into the RETURNED grid (not the input grid) because
        # `integrate_tsdf_from_points` can grow the topology (e.g. when
        # the leaf-granularity shell builder in the incremental path
        # over-covers at sub-leaf scale -- the output grid is a
        # superset of the input).
        ijk = new_grid.ijk
        world = new_grid.voxel_to_world(ijk.float())
        on_axis = (ijk[:, 1] == 0) & (ijk[:, 2] == 0)
        x = world[:, 0]
        in_band = on_axis & (x - R).abs().le(trunc + 0.5 * voxel_size)

        sdf_norm = (R - x[in_band]) / trunc
        expected = sdf_norm.clamp(-1.0, 1.0)
        actual = new_tsdf[in_band]
        self.assertTrue(
            (new_weights[in_band] > 0).all(),
            "all in-band on-axis voxels should have been updated",
        )
        torch.testing.assert_close(actual, expected, atol=1e-4, rtol=0)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required for integrate_tsdf_from_points")
    def test_integrate_tsdf_from_points_carries_untouched_voxels_forward(self):
        """
        Voxels that no ray touches come back bit-identical, as the depth
        integrator's carry-forward does: arbitrary fp32 TSDF values with
        non-integer weights, uint8 features, and a zero-weight voxel with a
        non-zero stored TSDF. Voxels the ray does touch blend this call's
        sample into the old running average.
        """
        import fvdb as fv

        device = "cuda"
        voxel_size = 0.05
        trunc = 3 * voxel_size
        R = 0.3
        grid = fv.Grid.from_dense(
            dense_dims=[16, 16, 16], ijk_min=[-8, -8, -8], voxel_size=voxel_size, origin=0.0, device=device
        )
        gen = torch.Generator(device=device).manual_seed(0)
        n = grid.num_voxels
        tsdf = torch.rand(n, device=device, generator=gen) * 2 - 1
        weights = torch.randint(1, 501, (n,), device=device, generator=gen).float() * 0.95
        features = torch.randint(0, 256, (n, 3), device=device, generator=gen).to(torch.uint8)
        corner = int(grid.ijk_to_index(torch.tensor([[-8, -8, -8]], device=device)).item())
        tsdf[corner] = 1.0
        weights[corner] = 0.0

        new_grid, new_tsdf, new_weights, new_features = grid.integrate_tsdf_from_points(
            truncation_distance=trunc,
            points=torch.tensor([[R, 0.0, 0.0]], device=device),
            sensor_origin=torch.zeros(3, device=device),
            tsdf=tsdf,
            weights=weights,
            point_features=torch.tensor([[10, 20, 30]], device=device, dtype=torch.uint8),
            features=features,
            carve_free_space=True,
        )

        idx = new_grid.ijk_to_index(grid.ijk)
        self.assertTrue(bool((idx >= 0).all()))
        untouched = new_weights[idx] == weights
        self.assertGreater(int(untouched.sum()), n // 2)
        self.assertLess(int(untouched.sum()), n)
        self.assertTrue(torch.equal(new_tsdf[idx][untouched], tsdf[untouched]))
        self.assertTrue(torch.equal(new_features[idx][untouched], features[untouched]))
        self.assertEqual(float(new_tsdf[idx[corner]]), 1.0)

        # Carved free-space voxels on the ray each get one sample of +1.
        ijk = grid.ijk
        x = grid.voxel_to_world(ijk.float())[:, 0]
        carved = (ijk[:, 1] == 0) & (ijk[:, 2] == 0) & (x >= 0) & (x < R - trunc - voxel_size)
        self.assertGreater(int(carved.sum()), 0)
        torch.testing.assert_close(new_weights[idx[carved]], weights[carved] + 1)
        expected = (tsdf[carved] * weights[carved] + 1) / (weights[carved] + 1)
        torch.testing.assert_close(new_tsdf[idx[carved]], expected)

        # A negative input weight that cancels this call's samples leaves
        # the voxel as it was instead of dividing by zero.
        neg_weights = torch.full_like(weights, -1.0)
        _, neg_tsdf, neg_w = grid.integrate_tsdf_from_points(
            truncation_distance=trunc,
            points=torch.tensor([[R, 0.0, 0.0]], device=device),
            sensor_origin=torch.zeros(3, device=device),
            tsdf=tsdf,
            weights=neg_weights,
            carve_free_space=True,
        )
        self.assertTrue(bool(torch.isfinite(neg_tsdf).all()))
        torch.testing.assert_close(neg_tsdf[idx[carved]], tsdf[carved], atol=0, rtol=0)
        torch.testing.assert_close(neg_w[idx[carved]], neg_weights[carved], atol=0, rtol=0)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required for integrate_*_from_points")
    def test_integrate_from_points_accepts_float32_points_with_float16_sidecars(self):
        """
        float16 sidecars take float32 points and origins, so LiDAR-range
        endpoints are not rounded to float16's coarse lattice (3.1 cm at
        32-64 m) before the shell build and ray walk. The result matches the
        float32-sidecar run up to float16 rounding of the stored values.
        """
        import fvdb as fv

        device = "cuda"
        voxel_size = 0.05
        trunc = 3 * voxel_size
        gen = torch.Generator(device=device).manual_seed(0)
        dirs = torch.cat(
            [torch.ones(2000, 1, device=device), 0.05 * torch.randn(2000, 2, device=device, generator=gen)], 1
        )
        points = 40.0 * dirs / dirs.norm(dim=1, keepdim=True)
        origin = torch.zeros(3, device=device)
        grid = fv.Grid.from_dense(
            dense_dims=[1, 1, 1], ijk_min=[0, 0, 0], voxel_size=voxel_size, origin=0.0, device=device
        )

        results = {}
        for dtype in (torch.float32, torch.float16):
            zeros = torch.zeros(grid.num_voxels, device=device, dtype=dtype)
            results[dtype] = grid.integrate_tsdf_from_points(trunc, points, origin, zeros, zeros.clone())
        g32, t32, w32 = results[torch.float32]
        g16, t16, w16 = results[torch.float16]
        self.assertEqual(t16.dtype, torch.float16)
        self.assertTrue(torch.equal(g16.ijk, g32.ijk))
        torch.testing.assert_close(w16.float(), w32, atol=0, rtol=0)
        torch.testing.assert_close(t16.float(), t32, atol=1e-3, rtol=0)

        log16 = torch.zeros(grid.num_voxels, device=device, dtype=torch.float16)
        log32 = torch.zeros(grid.num_voxels, device=device, dtype=torch.float32)
        go16, lo16 = grid.integrate_occupancy_from_points(trunc, points, origin, log16)
        go32, lo32 = grid.integrate_occupancy_from_points(trunc, points, origin, log32)
        self.assertEqual(lo16.dtype, torch.float16)
        self.assertTrue(torch.equal(go16.ijk, go32.ijk))
        torch.testing.assert_close(lo16.float(), lo32, atol=4e-3, rtol=0)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required for integrate_tsdf_from_points")
    def test_integrate_tsdf_from_points_off_axis_ray_hits_its_voxels(self):
        """
        fvdb voxels are centred on integer ijk, so voxel j spans
        y in [(j - 0.5) * vs, (j + 0.5) * vs). A ray at y = -0.3 * vs
        crosses only j = 0. The walk used to floor positions in the primal
        frame, which put this ray in row j = -1 and left j = 0 untouched;
        a ray exactly on y = 0 (as in the single-ray test) hides that.
        """
        import fvdb as fv

        device = "cuda"
        voxel_size = 0.05
        trunc = 3 * voxel_size
        R = 1.0
        y = -0.3 * voxel_size
        points = torch.tensor([[R, y, 0.0]], device=device, dtype=torch.float32)
        sensor_origin = torch.tensor([0.0, y, 0.0], device=device, dtype=torch.float32)

        grid = fv.Grid.from_dense(
            dense_dims=[64, 8, 8],
            ijk_min=[-32, -4, -4],
            voxel_size=voxel_size,
            origin=[0, 0, 0],
            device=device,
        )
        tsdf = torch.zeros(grid.num_voxels, device=device, dtype=torch.float32)
        weights = torch.zeros(grid.num_voxels, device=device, dtype=torch.float32)

        new_grid, new_tsdf, new_weights = grid.integrate_tsdf_from_points(
            truncation_distance=trunc,
            points=points,
            sensor_origin=sensor_origin,
            tsdf=tsdf,
            weights=weights,
            carve_free_space=True,
        )

        ijk = new_grid.ijk
        updated = new_weights > 0
        self.assertTrue(bool(updated.any()), "the ray should update some voxels")
        self.assertTrue(
            bool(((ijk[updated, 1] == 0) & (ijk[updated, 2] == 0)).all()),
            f"updated voxels off the ray's row: {ijk[updated & (ijk[:, 1] != 0)][:5].tolist()}",
        )
        # Every voxel of row j = k = 0 between the sensor and the far edge of
        # the truncation band is crossed, so all of them must be updated.
        x = new_grid.voxel_to_world(ijk.float())[:, 0]
        crossed = (ijk[:, 1] == 0) & (ijk[:, 2] == 0) & (x > voxel_size) & (x < R + trunc - voxel_size)
        self.assertTrue(bool(crossed.any()))
        self.assertTrue(bool(updated[crossed].all()), "voxels the ray crosses were skipped")

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required for integrate_tsdf_from_points")
    def test_integrate_tsdf_from_points_rejects_misaligned_point_features(self):
        """
        The kernel reads point features by the points' flat index, so each
        batch item's feature rows must match its own points, not just the
        total; [3, 5] points with [5, 3] feature rows used to pass.
        """
        import fvdb as fv
        import fvdb.functional as fvf

        device = "cuda"
        batch = fv.GridBatch.from_dense(
            2, dense_dims=[8, 8, 8], ijk_min=[-4, -4, -4], voxel_sizes=0.05, origins=0.0, device=device
        )
        points = fv.JaggedTensor([torch.rand(3, 3, device=device) * 0.1, torch.rand(5, 3, device=device) * 0.1])
        point_features = fv.JaggedTensor([torch.rand(5, 3, device=device), torch.rand(3, 3, device=device)])
        zeros = batch.jagged_like(torch.zeros(batch.total_voxels, device=device))
        features = batch.jagged_like(torch.zeros(batch.total_voxels, 3, device=device))
        with self.assertRaisesRegex(ValueError, "per-grid point counts"):
            fvf.integrate_tsdf_from_points_with_features_batch(
                batch, 0.15, points, torch.zeros(2, 3, device=device), zeros, features, zeros.clone(), point_features
            )

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required for integrate_tsdf_from_points")
    def test_integrate_tsdf_from_points_batch_with_empty_items(self):
        """
        Batch items whose points are all filtered out (NaN) or absent keep
        their slot and their topology; the populated item matches a
        single-grid integration of the same ray.
        """
        import fvdb as fv
        import fvdb.functional as fvf

        device = "cuda"
        voxel_size = 0.05
        trunc = 3 * voxel_size
        dense_kwargs = dict(dense_dims=[64, 64, 32], ijk_min=[-32, -32, -16], device=device)
        ray = torch.tensor([[1.0, 0.0, 0.0]], device=device)

        batch = fv.GridBatch.from_dense(3, voxel_sizes=voxel_size, origins=0.0, **dense_kwargs)
        points = fv.JaggedTensor(
            [ray, torch.full((4, 3), float("nan"), device=device), torch.empty((0, 3), device=device)]
        )
        zeros = batch.jagged_like(torch.zeros(batch.total_voxels, device=device))
        new_batch, new_tsdf, new_weights = fvf.integrate_tsdf_from_points_batch(
            batch, trunc, points, torch.zeros(3, 3, device=device), zeros, zeros.clone()
        )

        self.assertEqual(new_batch.grid_count, 3)
        for i in (1, 2):
            self.assertEqual(new_batch.num_voxels_at(i), batch.num_voxels_at(i))
            self.assertEqual(new_weights[i].jdata.count_nonzero().item(), 0)

        grid = fv.Grid.from_dense(voxel_size=voxel_size, origin=0.0, **dense_kwargs)
        ref_grid, ref_tsdf, ref_weights = grid.integrate_tsdf_from_points(
            truncation_distance=trunc,
            points=ray,
            sensor_origin=torch.zeros(3, device=device),
            tsdf=torch.zeros(grid.num_voxels, device=device),
            weights=torch.zeros(grid.num_voxels, device=device),
        )
        self.assertEqual(new_batch.num_voxels_at(0), ref_grid.num_voxels)
        torch.testing.assert_close(new_tsdf[0].jdata, ref_tsdf)
        torch.testing.assert_close(new_weights[0].jdata, ref_weights)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required for integrate_*_from_points")
    def test_integrate_from_points_accumulates_in_op_math(self):
        """
        Many rays through one voxel in a single frame accumulate in the op-math
        type, so fp16 matches fp32 to fp16 resolution and fp64 is exact.
        """
        import fvdb as fv

        device = "cuda"
        voxel_size = 0.05
        trunc = 3 * voxel_size
        rays = 5000

        def make(dtype):
            grid = fv.Grid.from_dense(
                dense_dims=[64, 16, 16], ijk_min=[-8, -8, -8], voxel_size=voxel_size, origin=0.0, device=device
            )
            return grid, torch.zeros(grid.num_voxels, device=device, dtype=dtype)

        # Every ray ends at the same point, so each on-axis voxel sees `rays` updates.
        points = torch.tensor([[1.0, 0.0, 0.0]], device=device).repeat(rays, 1)
        origin = torch.zeros(3, device=device)

        results = {}
        for dtype in (torch.float16, torch.float32, torch.float64):
            grid, zeros = make(dtype)
            results[dtype] = grid.integrate_tsdf_from_points(
                trunc, points.to(dtype), origin.to(dtype), zeros, zeros.clone()
            )
        _, t16, w16 = results[torch.float16]
        _, t32, w32 = results[torch.float32]
        g64, t64, w64 = results[torch.float64]

        self.assertEqual(w32.max().item(), rays)
        torch.testing.assert_close(w16.float(), w32, atol=0, rtol=0)
        torch.testing.assert_close(t16.float(), t32, atol=1e-3, rtol=0)

        world = g64.voxel_to_world(g64.ijk.double())
        on_axis = (g64.ijk[:, 1] == 0) & (g64.ijk[:, 2] == 0) & ((world[:, 0] - 1.0).abs() <= trunc)
        expected = ((1.0 - world[on_axis, 0]) / trunc).clamp(-1.0, 1.0)
        torch.testing.assert_close(t64[on_axis], expected, atol=1e-12, rtol=0)

        # Occupancy: each on-axis voxel in front of the far endpoint gets `rays` misses,
        # and voxels near the near endpoint get `rays` hits. Wide bounds expose the sums.
        both = torch.cat([points, 0.5 * points])
        log_odds = {}
        for dtype in (torch.float16, torch.float32):
            grid, zeros = make(dtype)
            _, log_odds[dtype] = grid.integrate_occupancy_from_points(
                trunc, both.to(dtype), origin.to(dtype), zeros, log_odds_min=-1e4, log_odds_max=1e4
            )
        # fp16 can only round the final sums (|sum| < 4096, ulp <= 2).
        torch.testing.assert_close(log_odds[torch.float16].float(), log_odds[torch.float32], atol=2.0, rtol=0)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required for integrate_tsdf_frames")
    def test_integrate_tsdf_frames_validation_and_empty_start(self):
        """
        ``integrate_tsdf_frames`` rejects image shapes the single-frame path
        rejects, and keeps the feature channel when starting from an empty grid,
        in both carving modes.
        """
        import fvdb as fv

        device = "cuda"
        H, W, N, C = 16, 16, 2, 3
        K = torch.tensor([[8.0, 0.0, W / 2], [0.0, 8.0, H / 2], [0.0, 0.0, 1.0]], device=device).repeat(N, 1, 1)
        E = torch.eye(4, device=device).repeat(N, 1, 1)
        depth = torch.full((N, H, W), 0.5, device=device)
        feature_images = torch.rand(N, H, W, C, device=device)

        grid = fv.Grid.from_zero_voxels(device=device, voxel_size=0.05)
        empty = torch.zeros(0, device=device)
        for carve in (True, False):
            g, t, w, f = grid.integrate_tsdf_frames(
                0.1,
                K,
                E,
                empty,
                empty.clone(),
                depth,
                features=torch.zeros(0, C, device=device),
                feature_images=feature_images,
                carve_free_space=carve,
            )
            self.assertGreater(g.num_voxels, 0)
            self.assertEqual(tuple(f.shape), (g.num_voxels, C))

        dense = fv.Grid.from_dense([8, 8, 8], [-4, -4, -4], voxel_size=0.05, device=device)
        zeros = torch.zeros(dense.num_voxels, device=device)
        with self.assertRaises((ValueError, RuntimeError)):
            dense.integrate_tsdf_frames(0.1, K, E, zeros, zeros.clone(), depth, weight_images=torch.ones(N, H // 2, W))
        with self.assertRaises((ValueError, RuntimeError)):
            dense.integrate_tsdf_frames(
                0.1,
                K,
                E,
                zeros,
                zeros.clone(),
                depth,
                features=torch.zeros(dense.num_voxels, C, device=device),
                feature_images=feature_images[..., :1],
            )

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required for integrate_tsdf")
    def test_integrate_tsdf_rejects_inputs_on_other_devices(self):
        """
        Depth integration rejects any input that is not on the grid's device
        instead of handing a host pointer to a CUDA kernel, in the single-frame
        path and in both carving modes of the multi-frame path.
        """
        import fvdb as fv

        device = "cuda"
        H, W, N, C = 16, 16, 2, 3
        K = torch.tensor([[8.0, 0.0, W / 2], [0.0, 8.0, H / 2], [0.0, 0.0, 1.0]], device=device).repeat(N, 1, 1)
        E = torch.eye(4, device=device).repeat(N, 1, 1)
        depth = torch.full((N, H, W), 0.5, device=device)
        dense = fv.Grid.from_dense([8, 8, 8], [-4, -4, -4], voxel_size=0.05, device=device)
        zeros = torch.zeros(dense.num_voxels, device=device)

        with self.assertRaisesRegex(ValueError, "weight_images must be on the grid's device"):
            dense.integrate_tsdf(0.1, K[:1], E[:1], zeros, zeros.clone(), depth[:1], weight_images=torch.ones(1, H, W))
        with self.assertRaisesRegex(ValueError, "projection_matrices must be on the grid's device"):
            dense.integrate_tsdf(0.1, K[:1].cpu(), E[:1], zeros, zeros.clone(), depth[:1])
        for carve in (True, False):
            with self.assertRaisesRegex(ValueError, "weight_images must be on the grid's device"):
                dense.integrate_tsdf_frames(
                    0.1, K, E, zeros, zeros.clone(), depth, weight_images=torch.ones(N, H, W), carve_free_space=carve
                )
            with self.assertRaisesRegex(ValueError, "feature_images must be on the grid's device"):
                dense.integrate_tsdf_frames(
                    0.1,
                    K,
                    E,
                    zeros,
                    zeros.clone(),
                    depth,
                    features=torch.zeros(dense.num_voxels, C, device=device),
                    feature_images=torch.rand(N, H, W, C),
                    carve_free_space=carve,
                )

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required for integrate_tsdf_from_points")
    def test_integrate_tsdf_from_points_edge_cases(self):
        """
        Without carving, a point closer than the truncation distance does not
        update voxels behind the sensor. fp16 weights saturate at the largest
        finite value instead of overflowing, so later frames stay finite.
        """
        import fvdb as fv

        device = "cuda"
        voxel_size = 0.05
        trunc = 3 * voxel_size
        grid = fv.Grid.from_dense(
            dense_dims=[32, 8, 8], ijk_min=[-16, -4, -4], voxel_size=voxel_size, origin=0.0, device=device
        )
        origin = torch.zeros(3, device=device)
        zeros = torch.zeros(grid.num_voxels, device=device)

        near = torch.tensor([[0.06, 0.0, 0.0]], device=device)
        g, _, w = grid.integrate_tsdf_from_points(trunc, near, origin, zeros, zeros.clone(), carve_free_space=False)
        behind = g.voxel_to_world(g.ijk.float())[:, 0] < -0.5 * voxel_size
        self.assertEqual(w[behind].count_nonzero().item(), 0)
        self.assertGreater(w[~behind].count_nonzero().item(), 0)

        many = torch.tensor([[0.5, 0.0, 0.0]], device=device).repeat(70000, 1)
        zeros16 = zeros.half()
        g, t, w = grid.integrate_tsdf_from_points(trunc, many.half(), origin.half(), zeros16, zeros16.clone())
        self.assertTrue(torch.isfinite(w).all())
        self.assertEqual(w.max().item(), torch.finfo(torch.float16).max)
        g, t, w = g.integrate_tsdf_from_points(trunc, many[:1].half(), origin.half(), t, w)
        self.assertTrue(torch.isfinite(t).all())
        self.assertTrue(torch.isfinite(w).all())

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required for integrate_*_from_points")
    def test_integrate_from_points_empty_union(self):
        """
        Integrating only non-finite points (or none) into an empty grid
        returns an empty result instead of launching zero-block kernels.
        """
        import fvdb as fv

        device = "cuda"
        grid = fv.Grid.from_zero_voxels(device=device, voxel_size=0.05)
        empty = torch.zeros(0, device=device)
        origin = torch.zeros(3, device=device)
        for points in (torch.full((4, 3), float("nan"), device=device), torch.zeros(0, 3, device=device)):
            g, t, w = grid.integrate_tsdf_from_points(0.15, points, origin, empty, empty.clone())
            self.assertEqual((g.num_voxels, t.numel(), w.numel()), (0, 0, 0))
            g, t, w, f = grid.integrate_tsdf_from_points(
                0.15,
                points,
                origin,
                empty,
                empty.clone(),
                point_features=torch.zeros(points.shape[0], 3, device=device),
                features=torch.zeros(0, 3, device=device),
            )
            self.assertEqual(tuple(f.shape), (0, 3))
            g, lo = grid.integrate_occupancy_from_points(0.15, points, origin, empty.clone())
            self.assertEqual((g.num_voxels, lo.numel()), (0, 0))

        dense = fv.Grid.from_dense([8, 8, 8], [-4, -4, -4], voxel_size=0.05, device=device)
        zeros = torch.zeros(dense.num_voxels, device=device)
        points = torch.tensor([[0.1, 0.0, 0.0]], device=device)
        with self.assertRaises(ValueError):
            dense.integrate_tsdf_from_points(
                0.15,
                points,
                origin,
                zeros,
                zeros.clone(),
                point_features=torch.zeros(1, 3),
                features=torch.zeros(dense.num_voxels, 3, device=device),
            )

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required for integrate_*_from_points")
    def test_integrate_from_points_rejects_bad_inputs(self):
        """
        Inputs on the wrong device or with the wrong size raise ``ValueError``
        instead of reaching the kernels.
        """
        import fvdb as fv

        device = "cuda"
        voxel_size = 0.05
        trunc = 3 * voxel_size
        grid = fv.Grid.from_dense(
            dense_dims=[16, 16, 16], ijk_min=[-8, -8, -8], voxel_size=voxel_size, origin=0.0, device=device
        )
        points = torch.tensor([[0.2, 0.0, 0.0]], device=device)
        zeros = torch.zeros(grid.num_voxels, device=device)
        short = torch.zeros(grid.num_voxels - 1, device=device)

        with self.assertRaises(ValueError):
            grid.integrate_tsdf_from_points(trunc, points, torch.zeros(3), zeros, zeros.clone())
        with self.assertRaises(ValueError):
            grid.integrate_occupancy_from_points(trunc, points, torch.zeros(3), zeros.clone())
        with self.assertRaises(ValueError):
            grid.integrate_tsdf_from_points_frames(
                trunc, [points, points], torch.zeros(2, 3, device=device), short, short.clone()
            )
        with self.assertRaises(ValueError):
            grid.integrate_tsdf_from_points_frames(
                trunc, [points, points.cpu()], torch.zeros(2, 3, device=device), zeros, zeros.clone()
            )
        with self.assertRaises(ValueError):
            grid.integrate_occupancy_from_points_frames(trunc, [points], torch.zeros(1, 3, device=device), short)
        # Points and origins may be fp16 / fp32 / fp64; other float dtypes are
        # rejected up front rather than failing in the shell builder.
        with self.assertRaises(TypeError):
            grid.integrate_tsdf_from_points(
                trunc, points.bfloat16(), torch.zeros(3, device=device), zeros, zeros.clone()
            )
        with self.assertRaises(TypeError):
            grid.integrate_occupancy_from_points(trunc, points.bfloat16(), torch.zeros(3, device=device), zeros.clone())

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required for integrate_*_from_points")
    def test_integrate_from_points_skips_non_finite_points(self):
        """
        NaN and Inf points are skipped by the TSDF and occupancy ray walks
        instead of writing non-finite values or walking unbounded rays.
        """
        import fvdb as fv

        device = "cuda"
        voxel_size = 0.05
        trunc = 3 * voxel_size
        grid = fv.Grid.from_dense(
            dense_dims=[64, 64, 32], ijk_min=[-32, -32, -16], voxel_size=voxel_size, origin=0.0, device=device
        )
        origin = torch.zeros(3, device=device)
        ray = torch.tensor([[1.0, 0.0, 0.0]], device=device)
        bad = torch.tensor(
            [[float("nan"), 0.0, 0.0], [float("inf"), 0.0, 0.0], [0.0, float("-inf"), 1.0]], device=device
        )
        zeros = torch.zeros(grid.num_voxels, device=device)

        def tsdf(points):
            return grid.integrate_tsdf_from_points(
                truncation_distance=trunc, points=points, sensor_origin=origin, tsdf=zeros, weights=zeros.clone()
            )

        def occupancy(points):
            return grid.integrate_occupancy_from_points(
                truncation_distance=trunc, points=points, sensor_origin=origin, log_odds=zeros.clone()
            )

        _, bad_tsdf, bad_weights = tsdf(bad)
        self.assertEqual(bad_weights.count_nonzero().item(), 0)
        self.assertTrue(torch.isfinite(bad_tsdf).all())
        _, bad_log_odds = occupancy(bad)
        self.assertEqual(bad_log_odds.count_nonzero().item(), 0)

        _, mixed_tsdf, mixed_weights = tsdf(torch.cat([ray, bad]))
        _, ref_tsdf, ref_weights = tsdf(ray)
        torch.testing.assert_close(mixed_tsdf, ref_tsdf)
        torch.testing.assert_close(mixed_weights, ref_weights)
        torch.testing.assert_close(occupancy(torch.cat([ray, bad]))[1], occupancy(ray)[1])

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required for integrate_tsdf_from_points")
    def test_integrate_tsdf_from_points_sphere_reconstruction(self):
        """
        Integrating a dense sphere of points should reconstruct a mesh
        whose vertex radii match the source radius to within a fraction
        of a voxel. This exercises the full ray-walk + HDDA path and the
        Euclidean-range SDF formula (an along-ray-projection formula
        would bias the reconstruction outward by ~1.5 voxels).
        """
        import fvdb as fv

        device = "cuda"
        voxel_size = 0.05
        trunc = 3 * voxel_size
        R = 1.0

        # Rays must land at most about a voxel apart at radius R, or the
        # observed voxels near the surface (one line per ray) never form
        # the complete 2x2x2 cubes marching cubes needs. 32 x 64 rays are
        # about two voxels apart at R = 1 and only produced a mesh while the
        # ray walk was off by half a voxel.
        n_theta, n_phi = 64, 128
        theta = torch.linspace(0, math.pi, n_theta, device=device)
        phi = torch.linspace(0, 2 * math.pi, n_phi + 1, device=device)[:-1]
        tt, pp = torch.meshgrid(theta, phi, indexing="ij")
        pts = (
            torch.stack(
                [
                    R * torch.sin(tt) * torch.cos(pp),
                    R * torch.sin(tt) * torch.sin(pp),
                    R * torch.cos(tt),
                ],
                -1,
            )
            .reshape(-1, 3)
            .float()
        )
        sensor_origin = torch.zeros(3, device=device, dtype=torch.float32)

        grid = fv.Grid.from_dense(
            dense_dims=[64, 64, 64],
            ijk_min=[-32, -32, -32],
            voxel_size=voxel_size,
            origin=[0, 0, 0],
            device=device,
        )
        tsdf = torch.zeros(grid.num_voxels, device=device, dtype=torch.float32)
        weights = torch.zeros(grid.num_voxels, device=device, dtype=torch.float32)

        new_grid, new_tsdf, new_weights = grid.integrate_tsdf_from_points(
            truncation_distance=trunc,
            points=pts,
            sensor_origin=sensor_origin,
            tsdf=tsdf,
            weights=weights,
            carve_free_space=True,
        )

        # MC only makes sense where we have observations; prune to the
        # observed-voxel subgrid before extraction.
        observed = new_weights > 0
        pruned = new_grid.pruned_grid(observed)
        pruned_tsdf = new_tsdf[observed]

        v, _, _ = pruned.marching_cubes(pruned_tsdf, 0.0)
        self.assertGreater(v.shape[0], 0, "expected a non-empty mesh")

        radii = v.norm(dim=1)
        # Tolerate up to 1 voxel of mean error + per-vertex resolution.
        self.assertLess(
            (radii.mean() - R).abs().item(),
            0.5 * voxel_size,
            f"sphere mesh mean radius off by >0.5 voxels: {radii.mean().item()}",
        )
        self.assertLess(
            radii.std().item(),
            voxel_size,
            f"sphere mesh radial std too wide: {radii.std().item()}",
        )

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required for integrate_tsdf_frames")
    def test_integrate_tsdf_frames_matches_sequential(self):
        """
        With the default ``carve_free_space=True``, ``Grid.integrate_tsdf_frames``
        produces the same (grid, tsdf, weights) as N sequential
        ``Grid.integrate_tsdf`` calls, bit for bit.
        """
        import fvdb as fv

        device = "cuda"
        N = 5
        H, W = 64, 64
        voxel_size = 0.05
        trunc = 0.1

        grid = fv.Grid.from_dense([32, 32, 32], [-16, -16, -16], voxel_size=voxel_size, device=device)
        tsdf0 = torch.zeros(grid.num_voxels, device=device)
        weights0 = torch.zeros(grid.num_voxels, device=device)

        K = torch.eye(3, device=device).unsqueeze(0).repeat(N, 1, 1)
        K[:, 0, 0] = K[:, 1, 1] = 32.0
        K[:, 0, 2] = W / 2
        K[:, 1, 2] = H / 2
        # N viewpoints along +z with small translations so the truncation
        # shell actually grows across frames (exercises the copy-forward
        # path for iterations > 0, where base = unionGrid).
        E = torch.eye(4, device=device).unsqueeze(0).repeat(N, 1, 1)
        for i in range(N):
            E[i, 0, 3] = 0.05 * (i - N / 2)
            E[i, 2, 3] = -1.0 - 0.02 * i
        depth = 0.5 + 0.01 * torch.randn(N, H, W, device=device)

        # --- Batched path ---
        g_bat, t_bat, w_bat = grid.integrate_tsdf_frames(
            truncation_distance=trunc,
            projection_matrices=K,
            cam_to_world_matrices=E,
            tsdf=tsdf0,
            weights=weights0,
            depth_images=depth,
        )

        # --- Sequential reference ---
        g_ref, t_ref, w_ref = grid, tsdf0, weights0
        for i in range(N):
            g_ref, t_ref, w_ref = g_ref.integrate_tsdf(
                truncation_distance=trunc,
                projection_matrices=K[i : i + 1],
                cam_to_world_matrices=E[i : i + 1],
                tsdf=t_ref,
                weights=w_ref,
                depth_images=depth[i : i + 1],
            )

        # Topology must match exactly (same union over all frames'
        # truncation shells).
        self.assertEqual(g_bat.num_voxels, g_ref.num_voxels)
        self.assertTrue(torch.equal(g_bat.ijk, g_ref.ijk))

        # TSDF and weights must match bit-identically (both paths feed
        # the same floating-point operations through the same kernel, in
        # the same order, over the same voxel set).
        torch.testing.assert_close(t_bat, t_ref, atol=0.0, rtol=0.0)
        torch.testing.assert_close(w_bat, w_ref, atol=0.0, rtol=0.0)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required for integrate_tsdf")
    def test_integrate_tsdf_carves_free_space(self):
        """
        A surface that moves away from the camera is carved: voxels at the old
        surface, now in front of the new one by more than the truncation
        distance, blend toward +1. ``integrate_tsdf`` and the default
        ``integrate_tsdf_frames`` carve; ``carve_free_space=False`` does not.
        """
        import fvdb as fv

        device = "cuda"
        voxel_size = 0.05
        trunc = 0.1
        H, W = 32, 32
        grid = fv.Grid.from_dense([32, 32, 32], [-16, -16, -16], voxel_size=voxel_size, device=device)
        zeros = torch.zeros(grid.num_voxels, device=device)

        K = torch.tensor([[16.0, 0.0, W / 2], [0.0, 16.0, H / 2], [0.0, 0.0, 1.0]], device=device)
        K = K.unsqueeze(0).repeat(2, 1, 1)
        E = torch.eye(4, device=device).unsqueeze(0).repeat(2, 1, 1)
        E[:, 2, 3] = -1.0
        # Frame 0 sees a plane at world z = -0.5, frame 1 sees it at z = -0.1.
        depth = torch.stack([torch.full((H, W), 0.5, device=device), torch.full((H, W), 0.9, device=device)])

        def tsdf_at(g, tsdf, ijk):
            idx = g.ijk_to_index(torch.tensor([ijk], dtype=torch.int32, device=device))
            return tsdf[idx].item()

        old_surface = [0, 0, -10]  # world z = -0.5

        g, t, w = grid, zeros, zeros.clone()
        for i in range(2):
            g, t, w = g.integrate_tsdf(trunc, K[i : i + 1], E[i : i + 1], t, w, depth[i : i + 1])
        self.assertAlmostEqual(tsdf_at(g, t, old_surface), 0.5, places=5)

        g_c, t_c, _ = grid.integrate_tsdf_frames(trunc, K, E, zeros, zeros.clone(), depth)
        self.assertAlmostEqual(tsdf_at(g_c, t_c, old_surface), 0.5, places=5)

        g_s, t_s, _ = grid.integrate_tsdf_frames(trunc, K, E, zeros, zeros.clone(), depth, carve_free_space=False)
        self.assertAlmostEqual(tsdf_at(g_s, t_s, old_surface), 0.0, places=5)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_integrate_tsdf_frames_skips_nan_depth(self):
        """
        A NaN depth pixel means "no data", so it must leave the voxels it covers alone, exactly
        like a pixel with zero weight, whether or not free space is carved.
        """
        import fvdb as fv

        device = "cuda"
        voxel_size = 0.05
        trunc = 0.15
        H, W = 32, 32
        grid = fv.Grid.from_zero_voxels(device, voxel_size=voxel_size)
        empty = torch.zeros(0, device=device)

        K = torch.tensor([[16.0, 0.0, W / 2], [0.0, 16.0, H / 2], [0.0, 0.0, 1.0]], device=device)
        K = K.unsqueeze(0).repeat(2, 1, 1)
        E = torch.eye(4, device=device).unsqueeze(0).repeat(2, 1, 1)

        # Frame 1 has no data on its left half: NaN depth in one run, zero weight in the other.
        # NaN points and zero-weight points are both dropped before the shell is built, so both
        # runs touch the same voxels, and the shell voxels at the hole's border project onto it.
        depth_nan = torch.full((2, H, W), 0.5, device=device)
        depth_nan[1, :, : W // 2] = float("nan")
        weights_nan = torch.ones(2, H, W, device=device)
        depth_masked = torch.full((2, H, W), 0.5, device=device)
        weights_masked = torch.ones(2, H, W, device=device)
        weights_masked[1, :, : W // 2] = 0.0

        for carve in (True, False):
            g_n, t_n, w_n = grid.integrate_tsdf_frames(
                trunc, K, E, empty, empty.clone(), depth_nan, weight_images=weights_nan, carve_free_space=carve
            )
            g_m, t_m, w_m = grid.integrate_tsdf_frames(
                trunc, K, E, empty, empty.clone(), depth_masked, weight_images=weights_masked, carve_free_space=carve
            )
            self.assertEqual(g_n.num_voxels, g_m.num_voxels, f"carve={carve}")
            self.assertTrue(torch.equal(g_n.ijk, g_m.ijk), f"carve={carve}")
            self.assertFalse(torch.isnan(t_n).any().item(), f"carve={carve}")
            torch.testing.assert_close(t_n, t_m, atol=0, rtol=0, msg=f"carve={carve}: tsdf")
            torch.testing.assert_close(w_n, w_m, atol=0, rtol=0, msg=f"carve={carve}: weights")

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_integrate_tsdf_from_points_frames_matches_sequential(self):
        """
        ``Grid.integrate_tsdf_from_points_frames`` runs N LiDAR sweeps
        in one C++ call; the result must agree with N sequential
        ``integrate_tsdf_from_points`` calls.

        Unlike the depth-image integrator (which writes to each voxel
        exactly once per frame and is therefore bit-deterministic),
        the LiDAR ray-walk kernel accumulates per-voxel TSDF/weight
        contributions via ``atomicAdd`` across threads walking
        overlapping rays. Atomic ordering is non-deterministic in
        CUDA, so two back-to-back calls to the *same* single-frame
        API don't produce bit-identical TSDF tensors either: we
        measured ~0.4% of voxels diverge by exactly 1 ULP of fp32
        between two runs of the sequential reference. Consequently
        we assert agreement within a small tolerance (``atol=2e-6``,
        ~10x the observed 1-ULP atomic-noise floor) rather than
        bit-identity.

        Weights *are* bit-deterministic (``+= 1.0`` per contribution
        is exact) so we pin those at ``atol=rtol=0``.
        """
        import fvdb as fv

        device = "cuda"
        N = 5
        voxel_size = 0.2
        trunc = 0.6

        grid = fv.Grid.from_dense(
            [10, 10, 10],
            [-5, -5, -5],
            voxel_size=voxel_size,
            origin=[0, 0, 0],
            device=device,
        )
        tsdf0 = torch.zeros(grid.num_voxels, device=device)
        weights0 = torch.zeros(grid.num_voxels, device=device)

        torch.manual_seed(0)
        pts_per_frame = [
            torch.randn(1000, 3, device=device) + torch.tensor([float(i) * 0.5, 0.0, 0.0], device=device)
            for i in range(N)
        ]
        sensor_origins = torch.stack([torch.tensor([float(i) * 0.5, 0.0, 0.0], device=device) for i in range(N)])

        # --- Batched path ---
        g_bat, t_bat, w_bat = grid.integrate_tsdf_from_points_frames(
            truncation_distance=trunc,
            points_per_frame=pts_per_frame,
            sensor_origins=sensor_origins,
            tsdf=tsdf0,
            weights=weights0,
            carve_free_space=True,
        )

        # --- Sequential reference ---
        g_ref, t_ref, w_ref = grid, tsdf0, weights0
        for i in range(N):
            g_ref, t_ref, w_ref = g_ref.integrate_tsdf_from_points(
                truncation_distance=trunc,
                points=pts_per_frame[i],
                sensor_origin=sensor_origins[i],
                tsdf=t_ref,
                weights=w_ref,
                carve_free_space=True,
            )

        # Topology must match bit-identically (same N shells unioned
        # in the same order via the same mergeGrids calls).
        self.assertEqual(g_bat.num_voxels, g_ref.num_voxels)
        self.assertTrue(torch.equal(g_bat.ijk, g_ref.ijk))

        # Weights are deterministic (sum of +1 contributions).
        torch.testing.assert_close(w_bat, w_ref, atol=0.0, rtol=0.0)

        # TSDF is not bit-deterministic due to atomic-add reorder in
        # `rayWalkIntegrateKernel`; assert within a 10-ULP tolerance.
        torch.testing.assert_close(t_bat, t_ref, atol=2e-6, rtol=1e-5)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_integrate_tsdf_frames_fp16(self):
        """
        Verify the fp16 integrate_tsdf_frames path produces a valid
        output -- same ijk topology contract, tsdf/weights tensors in
        fp16, and results within fp16 precision of an fp32 run on the
        same fp16-rounded inputs.
        This is the headline "halves accumulated-grid memory" path
        that reality-capture pipelines rely on; we want to catch
        regressions of its dispatch.
        """
        import fvdb as fv

        device = "cuda"
        N = 4
        H, W = 48, 48
        voxel_size = 0.05
        trunc = 0.15
        dense_dims = [24, 24, 24]
        ijk_min = [-12, -12, -12]

        K = torch.eye(3, device=device).unsqueeze(0).repeat(N, 1, 1)
        K[:, 0, 0] = K[:, 1, 1] = 24.0
        K[:, 0, 2] = W / 2
        K[:, 1, 2] = H / 2
        E = torch.eye(4, device=device).unsqueeze(0).repeat(N, 1, 1)
        for i in range(N):
            E[i, 0, 3] = 0.04 * (i - N / 2)
            E[i, 2, 3] = -1.2 - 0.02 * i
        depth = 0.6 + 0.01 * torch.randn(N, H, W, device=device)

        outputs = {}
        for dtype in (torch.float32, torch.float16):
            grid = fv.Grid.from_dense(
                dense_dims,
                ijk_min,
                voxel_size=voxel_size,
                device=device,
            )
            t0 = torch.zeros(grid.num_voxels, device=device, dtype=dtype)
            w0 = torch.zeros(grid.num_voxels, device=device, dtype=dtype)
            g, t, w = grid.integrate_tsdf_frames(
                truncation_distance=trunc,
                projection_matrices=K.to(dtype),
                cam_to_world_matrices=E.to(dtype),
                tsdf=t0,
                weights=w0,
                depth_images=depth.to(dtype),
            )
            outputs[dtype] = (g, t, w)

        g32, t32, w32 = outputs[torch.float32]
        g16, t16, w16 = outputs[torch.float16]

        self.assertEqual(t16.dtype, torch.float16)
        self.assertEqual(w16.dtype, torch.float16)

        # Topology sizes should be within 10% of each other (fp16
        # unprojection produces slightly different quantised boundary
        # voxels but the bulk of the surface is identical at this
        # voxel size / scene scale).
        vox_ratio = g16.num_voxels / max(g32.num_voxels, 1)
        self.assertGreater(vox_ratio, 0.9)
        self.assertLess(vox_ratio, 1.2)

        # Both tsdf fields should lie in [-1, 1] after normalisation by
        # the truncation margin (the kernel clamps with
        # `Min(1, zDiff/trunc)`).
        self.assertTrue((t16.abs() <= 1.0 + 1e-2).all())
        self.assertTrue((t32.abs() <= 1.0 + 1e-6).all())

        # Weights should be non-negative.
        self.assertTrue((w16 >= 0).all())
        self.assertTrue((w32 >= 0).all())

        # Compare with an fp32 run on the same inputs rounded to fp16. That
        # isolates the fp16 dispatch: rounding the depth and poses alone moves
        # some voxel projections into a neighbouring pixel, so a few percent
        # of voxels differ from the unrounded fp32 run by up to the full band.
        g = fv.Grid.from_dense(dense_dims, ijk_min, voxel_size=voxel_size, device=device)
        zeros = torch.zeros(g.num_voxels, device=device)
        g_ref, t_ref, w_ref = g.integrate_tsdf_frames(
            truncation_distance=trunc,
            projection_matrices=K.half().float(),
            cam_to_world_matrices=E.half().float(),
            tsdf=zeros,
            weights=zeros.clone(),
            depth_images=depth.half().float(),
        )
        idx = g16.ijk_to_index(g_ref.ijk)
        shared = idx >= 0
        self.assertGreater(shared.float().mean().item(), 0.99)
        torch.testing.assert_close(w16[idx[shared]].float(), w_ref[shared], atol=0, rtol=0)
        # fp16 stores values in [-1, 1] to within 2**-11.
        torch.testing.assert_close(t16[idx[shared]].float(), t_ref[shared], atol=1e-3, rtol=0)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required for integrate_tsdf_from_points")
    def test_integrate_tsdf_from_points_return_contract_matches_depth(self):
        """
        The LiDAR and depth TSDF integrators must return structurally
        identical tuples: the no-features path returns (Grid, Tensor[N],
        Tensor[N]) and the with-features path returns (Grid, Tensor[N],
        Tensor[N], Tensor[N, D]), with consistent dtypes. This pins the
        API contract so future refactors cannot silently diverge.
        """
        import fvdb as fv

        device = "cuda"
        grid = fv.Grid.from_dense([32, 32, 32], [0, 0, 0], voxel_size=1.0 / 32, device=device)
        tsdf = torch.zeros(grid.num_voxels, device=device, dtype=torch.float32)
        weights = torch.zeros(grid.num_voxels, device=device, dtype=torch.float32)

        K = torch.eye(3, device=device, dtype=torch.float32).unsqueeze(0)
        E = torch.eye(4, device=device, dtype=torch.float32).unsqueeze(0)
        depth = 0.5 * torch.ones(1, 16, 16, device=device, dtype=torch.float32)

        pts = torch.tensor([[0.5, 0.0, 0.0]], device=device, dtype=torch.float32)
        origin = torch.zeros(3, device=device, dtype=torch.float32)

        # No-features: both paths should return a 3-tuple with identical
        # output types/shapes up to num_voxels (which differs because the
        # two integrators produce different union grids).
        d_grid, d_tsdf, d_weights = grid.integrate_tsdf(
            truncation_distance=0.1,
            projection_matrices=K,
            cam_to_world_matrices=E,
            tsdf=tsdf,
            weights=weights,
            depth_images=depth,
        )
        l_grid, l_tsdf, l_weights = grid.integrate_tsdf_from_points(
            truncation_distance=0.1,
            points=pts,
            sensor_origin=origin,
            tsdf=tsdf,
            weights=weights,
            carve_free_space=True,
        )

        self.assertIs(type(d_grid), type(l_grid))
        self.assertIs(type(d_tsdf), type(l_tsdf))
        self.assertIs(type(d_weights), type(l_weights))
        self.assertEqual(d_tsdf.dtype, l_tsdf.dtype)
        self.assertEqual(d_weights.dtype, l_weights.dtype)
        self.assertEqual(d_tsdf.shape, (d_grid.num_voxels,))
        self.assertEqual(l_tsdf.shape, (l_grid.num_voxels,))
        self.assertEqual(d_weights.shape, (d_grid.num_voxels,))
        self.assertEqual(l_weights.shape, (l_grid.num_voxels,))

        # With-features: both paths should return a 4-tuple with
        # identical output types/shapes (up to num_voxels).
        features = torch.zeros(grid.num_voxels, 3, device=device, dtype=torch.uint8)
        feat_images = torch.zeros(1, 16, 16, 3, device=device, dtype=torch.uint8)
        d_grid_f, d_tsdf_f, d_weights_f, d_feat_f = grid.integrate_tsdf_with_features(
            truncation_distance=0.1,
            projection_matrices=K,
            cam_to_world_matrices=E,
            tsdf=tsdf,
            features=features,
            weights=weights,
            depth_images=depth,
            feature_images=feat_images,
        )
        point_colours = torch.tensor([[255, 0, 0]], device=device, dtype=torch.uint8)
        l_grid_f, l_tsdf_f, l_weights_f, l_feat_f = grid.integrate_tsdf_from_points(
            truncation_distance=0.1,
            points=pts,
            sensor_origin=origin,
            tsdf=tsdf,
            weights=weights,
            point_features=point_colours,
            features=features,
            carve_free_space=True,
        )

        self.assertEqual(d_feat_f.shape, (d_grid_f.num_voxels, 3))
        self.assertEqual(l_feat_f.shape, (l_grid_f.num_voxels, 3))
        self.assertEqual(d_feat_f.dtype, l_feat_f.dtype)
        self.assertEqual(d_feat_f.dtype, torch.uint8)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required for integrate_tsdf_from_points")
    def test_integrate_tsdf_from_points_colour_propagation(self):
        """
        Colouring half the sphere red and half blue, then integrating
        with `point_features`, should produce a voxel feature field that
        samples (within fp precision) to the nearest-input-colour at
        voxels within the truncation band. Uint8 colours must round-trip
        through the fp32 running-sum accumulator without precision loss
        for the uniform-colour regions.
        """
        import fvdb as fv

        device = "cuda"
        voxel_size = 0.05
        trunc = 3 * voxel_size
        R = 1.0

        n_theta, n_phi = 32, 64
        theta = torch.linspace(0, math.pi, n_theta, device=device)
        phi = torch.linspace(0, 2 * math.pi, n_phi + 1, device=device)[:-1]
        tt, pp = torch.meshgrid(theta, phi, indexing="ij")
        pts = (
            torch.stack(
                [
                    R * torch.sin(tt) * torch.cos(pp),
                    R * torch.sin(tt) * torch.sin(pp),
                    R * torch.cos(tt),
                ],
                -1,
            )
            .reshape(-1, 3)
            .float()
        )
        # Hemisphere split by sign of x:
        red = torch.tensor([255, 0, 0], device=device, dtype=torch.uint8)
        blue = torch.tensor([0, 0, 255], device=device, dtype=torch.uint8)
        point_colors = torch.where(
            pts[:, 0:1] > 0,
            red.unsqueeze(0).expand(pts.shape[0], -1),
            blue.unsqueeze(0).expand(pts.shape[0], -1),
        ).contiguous()

        sensor_origin = torch.zeros(3, device=device, dtype=torch.float32)
        grid = fv.Grid.from_dense(
            dense_dims=[64, 64, 64],
            ijk_min=[-32, -32, -32],
            voxel_size=voxel_size,
            origin=[0, 0, 0],
            device=device,
        )
        tsdf = torch.zeros(grid.num_voxels, device=device, dtype=torch.float32)
        weights = torch.zeros(grid.num_voxels, device=device, dtype=torch.float32)
        features = torch.zeros(grid.num_voxels, 3, device=device, dtype=torch.uint8)

        new_grid, _, new_weights, new_features = grid.integrate_tsdf_from_points(
            truncation_distance=trunc,
            points=pts,
            sensor_origin=sensor_origin,
            tsdf=tsdf,
            weights=weights,
            point_features=point_colors,
            features=features,
            carve_free_space=False,  # keep only truncation-band voxels for colour check
        )

        # Colour must match the input hemisphere at observed voxels well
        # away from the x=0 seam. We sample a few known-hemisphere
        # voxels via world -> ijk lookup.
        ijk = new_grid.ijk
        world = new_grid.voxel_to_world(ijk.float())
        observed = new_weights > 0

        # Voxels on the +x hemisphere within truncation of the sphere.
        dist_to_sphere = (world.norm(dim=1) - R).abs()
        on_red_hemi = (world[:, 0] > 0.5) & (dist_to_sphere < trunc) & observed
        on_blue_hemi = (world[:, 0] < -0.5) & (dist_to_sphere < trunc) & observed

        self.assertGreater(on_red_hemi.sum().item(), 10, "expected red-hemi observations")
        self.assertGreater(on_blue_hemi.sum().item(), 10, "expected blue-hemi observations")

        red_r = new_features[on_red_hemi, 0].float().mean().item()
        red_b = new_features[on_red_hemi, 2].float().mean().item()
        blue_r = new_features[on_blue_hemi, 0].float().mean().item()
        blue_b = new_features[on_blue_hemi, 2].float().mean().item()

        # Away from the seam, each hemisphere should pick up ~pure colour.
        self.assertGreater(red_r, 200, f"red hemi red channel too low: {red_r}")
        self.assertLess(red_b, 50, f"red hemi blue leak too high: {red_b}")
        self.assertGreater(blue_b, 200, f"blue hemi blue channel too low: {blue_b}")
        self.assertLess(blue_r, 50, f"blue hemi red leak too high: {blue_r}")

    @expand_tests(list(itertools.product(["cuda"], [torch.float32, torch.float64])))
    def test_integrate_tsdf_zero_weight_pixels_add_no_voxels(self, device, dtype):
        """Pixels with zero weight must not add voxels: not at their (untrusted) depth, and not at the camera."""
        voxel_size = 0.1
        trunc_dist = 0.3
        img_h, img_w = 20, 20
        depth = 1.0

        # Three grids: half the image masked out with a huge depth behind it, every pixel masked
        # out, and no pixel masked out. The middle one checks that compaction keeps the batch
        # offsets right.
        grid = GridBatch.from_zero_voxels(device, voxel_sizes=[[voxel_size] * 3] * 3, origins=[[0.0, 0.0, 0.0]] * 3)
        tsdf = grid.jagged_like(torch.zeros(0, device=device, dtype=dtype))
        weights = grid.jagged_like(torch.zeros(0, device=device, dtype=dtype))

        cam_to_world = torch.eye(4, device=device, dtype=dtype).unsqueeze(0).repeat(3, 1, 1)
        proj = (
            torch.tensor([[20.0, 0, img_w / 2], [0, 20.0, img_h / 2], [0, 0, 1]], device=device, dtype=dtype)
            .unsqueeze(0)
            .repeat(3, 1, 1)
        )

        depth_imgs = torch.full((3, img_h, img_w), depth, device=device, dtype=dtype)
        weight_imgs = torch.ones((3, img_h, img_w), device=device, dtype=dtype)
        depth_imgs[0, :, img_w // 2 :] = 1.0e6
        weight_imgs[0, :, img_w // 2 :] = 0.0
        depth_imgs[1] = 1.0e6
        weight_imgs[1] = 0.0

        out_grid, _, _ = grid.integrate_tsdf(
            trunc_dist, proj, cam_to_world, tsdf, weights, depth_imgs, weight_images=weight_imgs
        )

        self.assertGreater(out_grid.num_voxels_at(0), 0)
        self.assertEqual(out_grid.num_voxels_at(1), 0)
        self.assertGreater(out_grid.num_voxels_at(2), 0)

        # Every voxel lies within the truncation band (plus rounding) of the trusted surface, so
        # none sits at the far depth or around the camera at the origin.
        slack = trunc_dist + 2 * voxel_size
        world = out_grid.voxel_to_world(out_grid.ijk.float())
        for bi in (0, 2):
            z = world[bi].jdata[:, 2]
            self.assertTrue(
                torch.all((z > depth - slack) & (z < depth + slack)), f"grid {bi}: z in {z.min()}..{z.max()}"
            )

        # Masking out half the image only removes voxels; it never adds any.
        self.assertLess(out_grid.num_voxels_at(0), out_grid.num_voxels_at(2))

    @parameterized.expand(all_device_dtype_combos + bfloat16_combos)
    def test_refine_empty_grid(self, device, dtype):
        grid = GridBatch.from_dense(1, [32, 32, 32], [0, 0, 0], voxel_sizes=1.0 / 32, origins=[0, 0, 0], device=device)
        values = torch.randn(grid.total_voxels, 17, device=device, dtype=dtype)
        values, subgrid = grid.refine(
            1,
            fvdb.JaggedTensor(values),
            mask=fvdb.JaggedTensor(torch.zeros(grid.total_voxels, dtype=torch.bool, device=device)),
        )
        self.assertTrue(subgrid.total_voxels == 0)
        self.assertTrue(values.rshape[0] == 0)
        self.assertTrue(values.rshape[1] == 17)

    @expand_tests(all_device_dtype_combos)
    def test_bbox_attrs(self, device, dtype):
        grid = GridBatch.from_zero_voxels(device=device)
        self.assertTrue(torch.equal(grid.bboxes, torch.tensor([[[0, 0, 0], [0, 0, 0]]], device=device)))
        self.assertTrue(torch.equal(grid.total_bbox, torch.tensor([[0, 0, 0], [0, 0, 0]], device=device)))
        grid = GridBatch.from_dense(1, [32, 32, 32], [0, 0, 0], voxel_sizes=1.0 / 32, origins=[0, 0, 0], device=device)
        self.assertTrue(torch.equal(grid.bboxes, torch.tensor([[[0, 0, 0], [31, 31, 31]]], device=device)))
        self.assertTrue(torch.equal(grid.dual_bboxes, torch.tensor([[[0, 0, 0], [32, 32, 32]]], device=device)))
        self.assertTrue(torch.equal(grid.total_bbox, torch.tensor([[0, 0, 0], [31, 31, 31]], device=device)))

    @expand_tests(all_device_dtype_combos)
    def test_clip_grid(self, device, dtype):

        grid = GridBatch.from_dense(1, [32, 32, 32], [0, 0, 0], voxel_sizes=1.0 / 32, origins=[0, 0, 0], device=device)
        values_in = torch.randn(grid.total_voxels, 17, device=device, dtype=dtype)
        clipped_data, clipped_grid = grid.clip(fvdb.JaggedTensor(values_in), [[0, 0, 0]], [[5, 5, 5]])
        self.assertTrue(clipped_grid.num_voxels == 6**3)
        self.assertTrue(clipped_data.jdata.shape[0] == 6**3)
        self.assertTrue(torch.equal(clipped_data.joffsets, clipped_grid.joffsets))

        grid = GridBatch.from_dense(
            1, [32, 32, 32], [-2, -2, -2], voxel_sizes=1.0 / 32, origins=[0, 0, 0], device=device
        )
        values_in = torch.randn(grid.total_voxels, 17, device=device, dtype=dtype)
        clipped_data, clipped_grid = grid.clip(fvdb.JaggedTensor(values_in), [[-2, -2, -2]], [[5, 5, 5]])
        self.assertTrue(clipped_grid.num_voxels == 8**3)
        self.assertTrue(clipped_data.jdata.shape[0] == 8**3)
        self.assertTrue(torch.equal(clipped_data.joffsets, clipped_grid.joffsets))

        # Test gradients through clip
        num_features = 17
        grid = GridBatch.from_dense(1, [32, 32, 32], [0, 0, 0], voxel_sizes=1.0 / 32, origins=[0, 0, 0], device=device)
        features = torch.randn(grid.total_voxels, num_features, device=device, dtype=dtype, requires_grad=True)

        clipped_features, clipped_grid = grid.clip(fvdb.JaggedTensor(features), [[0, 0, 0]], [[5, 5, 5]])

        loss = clipped_features.jdata.pow(3).sum()
        loss.backward()

        assert features.grad is not None  # Removes type errors with .grad
        clipped_features_grad = features.grad.clone()

        features.grad.zero_()
        self.assertTrue(torch.all(features.grad == torch.zeros_like(features.grad)))
        self.assertTrue(not torch.all(features.grad == clipped_features_grad))

        ijk_clip_mask = torch.all(grid.ijk.jdata <= 5, 1)

        loss = (features[ijk_clip_mask.repeat(num_features, 1).swapaxes(0, 1)].pow(3)).sum()
        loss.backward()
        self.assertTrue(torch.equal(clipped_features_grad, features.grad))

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_clip_grid_mask_based_parity(self):
        # clipGrid now prunes the source grid to the in-bounds mask (leaf-mask morphology) rather
        # than rebuilding from a coordinate list. Verify on a non-dense grid that (a) clipped
        # features stay row-aligned with the clipped grid, and (b) CUDA and CPU produce the
        # identical clipped grid in identical (canonical) order.
        torch.manual_seed(0)
        ijk = torch.randint(-16, 16, (5000, 3), dtype=torch.int32)
        bmin, bmax = [[-4, -4, -4]], [[8, 8, 8]]

        clipped = {}
        for device in ("cpu", "cuda"):
            grid = GridBatch.from_ijk(JaggedTensor([ijk.to(device)]))
            # Use each voxel's own ijk as its feature, so row-alignment is directly checkable
            # without assuming any ordering.
            feats = JaggedTensor([grid.ijk.jdata.to(torch.float64)])
            clipped_feats, clipped_grid = grid.clip(feats, bmin, bmax)
            # Every clipped feature row must equal the ijk of the corresponding clipped voxel.
            self.assertTrue(torch.equal(clipped_feats.jdata, clipped_grid.ijk.jdata.to(torch.float64)))
            # Every clipped voxel lies inside the clip box.
            lo = torch.tensor([-4, -4, -4], device=clipped_grid.ijk.jdata.device)
            hi = torch.tensor([8, 8, 8], device=clipped_grid.ijk.jdata.device)
            self.assertTrue(torch.all(clipped_grid.ijk.jdata >= lo) and torch.all(clipped_grid.ijk.jdata <= hi))
            clipped[device] = (clipped_feats, clipped_grid)

        self.assertTrue(torch.equal(clipped["cpu"][1].ijk.jdata, clipped["cuda"][1].ijk.jdata.cpu()))
        self.assertTrue(torch.equal(clipped["cpu"][0].jdata, clipped["cuda"][0].jdata.cpu()))

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_conv_grid_fast_path_parity(self):
        # conv_grid uses leaf-mask morphology on CUDA for the fast paths: stride-1 uniform odd
        # kernels (symmetric dilation), stride-1 uniform even kernels (phase-aware one-sided pads),
        # and the unshifted K=S={1,2} coarsening short circuit. Verify the output topology matches
        # the CPU geometry reference across those combos and the shifted/fallback cases.
        torch.manual_seed(0)
        ijk = torch.randint(-20, 20, (4000, 3), dtype=torch.int32)
        # (kernel, stride): 3/5 s1 -> dilate; 2/4 s1 -> phase-aware pads; 2 s2 ->
        # leaf coarsen; 4 s4 -> shifted quotient; 1 s1 -> identity; 1 s3 and 3 s2 -> fallback.
        combos = [(3, 1), (5, 1), (2, 1), (4, 1), (2, 2), (4, 4), (1, 1), (1, 3), (3, 2)]
        for ksize, stride in combos:
            g_cpu = GridBatch.from_ijk(JaggedTensor([ijk]))
            g_cuda = GridBatch.from_ijk(JaggedTensor([ijk.cuda()]))
            s_cpu = set(map(tuple, g_cpu.conv_grid(ksize, stride).ijk.jdata.tolist()))
            s_cuda = set(map(tuple, g_cuda.conv_grid(ksize, stride).ijk.jdata.cpu().tolist()))
            self.assertEqual(s_cpu, s_cuda, f"conv_grid mismatch for kernel={ksize} stride={stride}")

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_conv_transpose_grid_fast_path_parity(self):
        # conv_transpose_grid uses leaf-mask morphology on CUDA for unshifted K=S={1,2}, stride-1
        # uniform kernels, and stride-2 kernel-3 upsampling. Verify those and the shifted/fallback
        # cases against the CPU geometry reference.
        torch.manual_seed(0)
        ijk = torch.randint(-16, 16, (3000, 3), dtype=torch.int32)
        # (kernel, stride): 1 s1 & 2 s2 -> leaf subdivision; 3 s3 & 4 s4 -> shifted fallback;
        # 3 s1 -> dilate; 2/4 s1 -> phase-aware pads; 3 s2 -> refine+negpad; 1/5 s2 -> fallback.
        combos = [(1, 1), (2, 2), (4, 4), (3, 3), (3, 1), (2, 1), (4, 1), (3, 2), (1, 2), (5, 2)]
        for ksize, stride in combos:
            g_cpu = GridBatch.from_ijk(JaggedTensor([ijk]))
            g_cuda = GridBatch.from_ijk(JaggedTensor([ijk.cuda()]))
            s_cpu = set(map(tuple, g_cpu.conv_transpose_grid(ksize, stride).ijk.jdata.tolist()))
            s_cuda = set(map(tuple, g_cuda.conv_transpose_grid(ksize, stride).ijk.jdata.cpu().tolist()))
            self.assertEqual(s_cpu, s_cuda, f"conv_transpose_grid mismatch kernel={ksize} stride={stride}")

    @expand_tests(all_device_dtype_combos)
    def test_dual_without_border(self, device, dtype):
        vox_size = np.random.rand() * 0.1 + 0.05
        vox_origin = torch.rand(3).to(dtype).to(device)
        for b in [1, 3]:
            pts = JaggedTensor([torch.randn(np.random.randint(100_000, 300_000), 3).to(device=device, dtype=dtype)] * b)
            grid = fvdb.GridBatch.from_points(pts, vox_size, vox_origin)
            dual_grid = grid.dual_grid()

            neighbors = grid.neighbor_indexes(dual_grid.ijk, 1)
            inner_mask = torch.all(neighbors.jdata[:, 1:, 1:, 1:].reshape(-1, 8) != -1, dim=-1)
            inner_ijk = dual_grid.ijk.rmask(inner_mask)
            dual_inner = fvdb.GridBatch.from_ijk(inner_ijk, voxel_sizes=vox_size, origins=vox_origin)

            dual_outer_with_skip = grid.dual_grid(exclude_border=True)
            for i in range(b):
                ijk1 = dual_inner.ijk[i].jdata
                ijk2 = dual_outer_with_skip.ijk[i].jdata
                ijk1_i = set([tuple(ijk1[j].cpu().numpy().tolist()) for j in range(ijk1.shape[0])])
                ijk2_i = set([tuple(ijk2[j].cpu().numpy().tolist()) for j in range(ijk2.shape[0])])
                self.assertTrue(ijk1_i == ijk2_i)

    @parameterized.expand(["cuda", "cpu"])
    def test_max_grids(self, device):
        dtype = torch.float32
        VAL_BIG = fvdb.GridBatch.max_grids_per_batch + 1
        VAL_OKAY = fvdb.GridBatch.max_grids_per_batch
        pts_too_big = fvdb.JaggedTensor([torch.randn(2, 3).to(device=device, dtype=dtype)] * VAL_BIG)
        ijk_too_big = fvdb.JaggedTensor([(torch.randn(2, 3).to(device=device, dtype=dtype) * 100.0).int()] * VAL_BIG)
        faces_too_big = fvdb.JaggedTensor([torch.randint(2, (2, 3)).to(device=device)] * VAL_BIG)

        with self.assertRaises(ValueError):
            fvdb.GridBatch.from_points(pts_too_big, 1.0, [0] * 3)

        with self.assertRaises(ValueError):
            fvdb.GridBatch.from_ijk(ijk_too_big, voxel_sizes=1.0, origins=[0] * 3)

        with self.assertRaises(ValueError):
            fvdb.GridBatch.from_mesh(pts_too_big, faces_too_big, voxel_sizes=1.0, origins=[0] * 3)

        with self.assertRaises(ValueError):
            fvdb.GridBatch.from_nearest_voxels_to_points(pts_too_big, voxel_sizes=1.0, origins=[0] * 3)

        with self.assertRaises(ValueError):
            fvdb.GridBatch.from_dense(VAL_BIG, [4, 4, 4], [0, 0, 0], 1.0, [0] * 3)

        fvdb.GridBatch.from_points(pts_too_big[:-1], 1.0, [0] * 3)
        fvdb.GridBatch.from_ijk(ijk_too_big[:-1], voxel_sizes=1.0, origins=[0] * 3)
        fvdb.GridBatch.from_mesh(pts_too_big[:-1], faces_too_big[:-1], voxel_sizes=1.0, origins=[0] * 3)
        fvdb.GridBatch.from_nearest_voxels_to_points(pts_too_big[:-1], voxel_sizes=1.0, origins=[0] * 3)
        fvdb.GridBatch.from_dense(VAL_OKAY, [4, 4, 4], [0, 0, 0], 1.0, [0] * 3, device=device)


if __name__ == "__main__":
    unittest.main()
