# Copyright Contributors to the OpenVDB Project
# SPDX-License-Identifier: Apache-2.0
#
import struct
import unittest

import torch
from parameterized import parameterized

import fvdb
from fvdb import GridBatch, JaggedTensor, _fvdb_cpp

_FACE_OFFSETS = [(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)]

_DEVICES = ["cpu", "cuda"]


def reference_components(grid: fvdb.Grid, mask: torch.Tensor | None = None) -> tuple[torch.Tensor, int]:
    """Label propagation: every selected voxel takes the minimum index over its selected face
    neighbours until nothing changes, which leaves each voxel holding its component's lowest index;
    numbering those in increasing order numbers components by their first voxel."""
    n = grid.num_voxels
    device = grid.device
    selected = torch.ones(n, dtype=torch.bool, device=device) if mask is None else mask.to(device)
    ijk = grid.ijk
    neighbours = []
    for o in _FACE_OFFSETS:
        nb = grid.ijk_to_index(ijk + torch.tensor(o, device=device, dtype=ijk.dtype)).long()
        ok = (nb >= 0) & selected & selected[nb.clamp_min(0)]
        neighbours.append((ok, nb))
    root = torch.arange(n, device=device)
    while True:
        new = root.clone()
        for ok, nb in neighbours:
            new[ok] = torch.minimum(new[ok], root[nb[ok]])
        if torch.equal(new, root):
            break
        root = new
    labels = torch.full((n,), -1, dtype=torch.int64, device=device)
    if bool(selected.any()):
        uniq, inv = torch.unique(root[selected], return_inverse=True)
        labels[selected] = inv
        return labels, int(uniq.numel())
    return labels, 0


def random_grid(device, seed: int, size: int = 24, density: float = 0.35, offset=(0, 0, 0)) -> fvdb.Grid:
    g = torch.Generator().manual_seed(seed)
    occ = torch.rand((size, size, size), generator=g) < density
    ijk = (torch.nonzero(occ).int() + torch.tensor(offset, dtype=torch.int32)).contiguous()
    return fvdb.Grid.from_ijk(ijk.to(device), voxel_size=0.1, origin=0.0)


_LEAF_BYTES = 96  # sizeof(nanovdb::LeafNode<ValueOnIndex>)
_LEAF_OFFSET_FIELD = 80  # byte offset of a leaf's first value index (LeafData::mOffset)
_LOWER_TABLE = 1088  # byte offset of a lower internal node's child table (InternalData::mTable)


def grid_with_reversed_leaves(a: tuple[int, int, int], b: tuple[int, int, int]) -> fvdb.Grid:
    """A valid grid of voxels ``a`` and ``b`` (separate leaves of one lower node, ``a`` < ``b``)
    whose leaves are stored in reverse order, so ``b`` has voxel index 0. fVDB's builders always
    store leaves in coordinate order; a NanoVDB grid loaded from elsewhere need not."""
    grid = fvdb.Grid.from_ijk(torch.tensor([a, b], dtype=torch.int32), voxel_size=1.0)
    raw = bytearray(_fvdb_cpp.serialize_grid(grid.data).numpy().tobytes())
    i64 = lambda pos: struct.unpack_from("<q", raw, pos)[0]

    def leaf_at(c):
        key = struct.pack("<3i", *c)
        hits = [
            i
            for i in range(0, len(raw) - _LEAF_BYTES + 1, 8)
            if raw[i : i + 12] == key and i64(i + _LEAF_OFFSET_FIELD) in (1, 2)
        ]
        assert len(hits) == 1, hits
        return hits[0]

    leaf_a, leaf_b = leaf_at(a), leaf_at(b)
    assert leaf_b == leaf_a + _LEAF_BYTES
    # The lower node's child slots hold each leaf's byte offset from the node.
    slot = lambda c: (((c[0] >> 3) & 15) << 8) | (((c[1] >> 3) & 15) << 4) | ((c[2] >> 3) & 15)
    gap = 8 * (slot(b) - slot(a))
    slots = [
        i
        for i in range(0, len(raw) - gap - 7, 8)
        if 0 < i64(i) <= leaf_a
        and i64(i + gap) - i64(i) == _LEAF_BYTES
        and i - (leaf_a - i64(i)) == _LOWER_TABLE + 8 * slot(a)
    ]
    assert len(slots) == 1, slots
    slot_a = slots[0]
    child_a = i64(slot_a)
    struct.pack_into("<q", raw, slot_a, child_a + _LEAF_BYTES)
    struct.pack_into("<q", raw, slot_a + gap, child_a)
    raw[leaf_a:leaf_b], raw[leaf_b : leaf_b + _LEAF_BYTES] = raw[leaf_b : leaf_b + _LEAF_BYTES], raw[leaf_a:leaf_b]
    struct.pack_into("<Q", raw, leaf_a + _LEAF_OFFSET_FIELD, 1)
    struct.pack_into("<Q", raw, leaf_b + _LEAF_OFFSET_FIELD, 2)
    serialized = torch.frombuffer(raw, dtype=torch.int8).clone()
    return fvdb.Grid(data=_fvdb_cpp.deserialize_grid(serialized))


class ConnectedComponentsTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)

    def _device(self, device: str) -> torch.device:
        if device == "cuda" and not torch.cuda.is_available():
            self.skipTest("requires a CUDA device")
        return torch.device(device)

    @parameterized.expand(_DEVICES)
    def test_matches_reference(self, device):
        dev = self._device(device)
        # Densities around the percolation threshold give many components, some spanning leaves.
        for seed, density in [(0, 0.2), (1, 0.3), (2, 0.4), (3, 0.6)]:
            grid = random_grid(dev, seed, density=density, offset=(-13, 5, -2))
            labels, count = grid.connected_components()
            ref, ref_count = reference_components(grid)
            self.assertEqual(labels.dtype, torch.int64)
            self.assertEqual(labels.device.type, dev.type)
            self.assertEqual(count, ref_count)
            self.assertTrue(torch.equal(labels, ref), f"seed {seed}")
            self.assertGreater(count, 1)

    @parameterized.expand(_DEVICES)
    def test_masked_matches_reference(self, device):
        dev = self._device(device)
        grid = random_grid(dev, 4, density=0.7)
        g = torch.Generator().manual_seed(5)
        mask = (torch.rand(grid.num_voxels, generator=g) < 0.5).to(dev)
        labels, count = grid.connected_components(mask)
        ref, ref_count = reference_components(grid, mask)
        self.assertEqual(count, ref_count)
        self.assertTrue(torch.equal(labels, ref))
        self.assertTrue(bool((labels[~mask] == -1).all()))
        self.assertTrue(bool((labels[mask] >= 0).all()))

    def test_cpu_and_cuda_agree(self):
        self._device("cuda")
        for seed in range(3):
            cpu = random_grid("cpu", seed + 10, density=0.3)
            cuda = random_grid("cuda", seed + 10, density=0.3)
            lc, nc = cpu.connected_components()
            lg, ng = cuda.connected_components()
            self.assertEqual(nc, ng)
            self.assertTrue(torch.equal(lc, lg.cpu()))

    @parameterized.expand(_DEVICES)
    def test_six_connectivity(self, device):
        """Voxels that share only an edge or a corner are separate components."""
        dev = self._device(device)
        ijk = torch.tensor([[0, 0, 0], [1, 1, 0], [2, 2, 2], [3, 2, 2]], dtype=torch.int32, device=dev)
        grid = fvdb.Grid.from_ijk(ijk, voxel_size=1.0, origin=0.0)
        labels, count = grid.connected_components()
        self.assertEqual(count, 3)
        idx = grid.ijk_to_index(ijk).long()
        lab = labels[idx].tolist()
        self.assertEqual(lab[2], lab[3])
        self.assertEqual(len({lab[0], lab[1], lab[2]}), 3)

    @parameterized.expand(_DEVICES)
    def test_component_spanning_many_leaves(self, device):
        dev = self._device(device)
        r = torch.arange(-10, 30, device=dev)
        ijk = torch.stack(torch.meshgrid(r, r, r, indexing="ij"), -1).reshape(-1, 3).int()
        grid = fvdb.Grid.from_ijk(ijk, voxel_size=1.0, origin=0.0)
        labels, count = grid.connected_components()
        self.assertEqual(count, 1)
        self.assertTrue(bool((labels == 0).all()))
        # Cutting the cube with an unselected slab splits it in two.
        mask = grid.ijk[:, 1] != 7
        labels, count = grid.connected_components(mask)
        self.assertEqual(count, 2)
        below, above = labels[grid.ijk[:, 1] < 7], labels[grid.ijk[:, 1] > 7]
        self.assertTrue(bool((below == 0).all()) and bool((above == 1).all()))

    @parameterized.expand(_DEVICES)
    def test_empty_mask(self, device):
        dev = self._device(device)
        grid = random_grid(dev, 6)
        labels, count = grid.connected_components(torch.zeros(grid.num_voxels, dtype=torch.bool, device=dev))
        self.assertEqual(count, 0)
        self.assertTrue(bool((labels == -1).all()))
        self.assertEqual(labels.shape, (grid.num_voxels,))

    @parameterized.expand(_DEVICES)
    def test_empty_inputs(self, device):
        """Grids with no voxels and batches with no grids, unmasked and with an empty mask."""
        dev = self._device(device)
        no_voxels = torch.zeros(0, dtype=torch.bool, device=dev)
        grid = fvdb.Grid.from_zero_voxels(device=dev)
        for mask in (None, no_voxels):
            labels, count = grid.connected_components(mask)
            self.assertEqual(count, 0)
            self.assertEqual(labels.shape, (0,))
            self.assertEqual(labels.dtype, torch.int64)
            self.assertEqual(labels.device, grid.device)

        # A batch whose middle grid has no voxels.
        ijk = torch.tensor([[0, 0, 0], [5, 5, 5]], dtype=torch.int32, device=dev)
        batch = GridBatch.from_ijk(JaggedTensor([ijk, torch.zeros((0, 3), dtype=torch.int32, device=dev), ijk]))
        for mask in (None, torch.ones(batch.total_voxels, dtype=torch.bool, device=dev)):
            labels, counts = batch.connected_components(mask)
            self.assertEqual(labels.joffsets.tolist(), [0, 2, 2, 4])
            self.assertEqual(labels.jdata.tolist(), [0, 1, 0, 1])
            self.assertEqual(counts.tolist(), [2, 0, 2])

        batch = GridBatch.from_zero_grids(device=dev)
        for mask in (None, no_voxels):
            labels, counts = batch.connected_components(mask)
            self.assertEqual(counts.shape, (0,))
            self.assertEqual(labels.jdata.shape, (0,))
            self.assertEqual(labels.joffsets.tolist(), [0])

    @parameterized.expand(_DEVICES)
    def test_batch_matches_single_grids(self, device):
        dev = self._device(device)
        grids = [random_grid(dev, s, size=s * 4 + 8, density=0.3) for s in range(1, 4)]
        batch = GridBatch.from_ijk(JaggedTensor([g.ijk for g in grids]), voxel_sizes=0.1, origins=0.0)
        labels, counts = batch.connected_components()
        self.assertEqual(counts.device, torch.device("cpu"))
        self.assertEqual(counts.dtype, torch.int64)
        self.assertEqual(labels.jdata.shape, (batch.total_voxels,))
        masks = [torch.rand(g.num_voxels, device=dev) < 0.6 for g in grids]
        mlabels, mcounts = batch.connected_components(batch.jagged_like(torch.cat(masks)))
        for b, g in enumerate(grids):
            single, n = g.connected_components()
            self.assertEqual(int(counts[b]), n)
            self.assertTrue(torch.equal(labels[b].jdata, single))
            msingle, mn = g.connected_components(masks[b])
            self.assertEqual(int(mcounts[b]), mn)
            self.assertTrue(torch.equal(mlabels[b].jdata, msingle))

    @parameterized.expand(_DEVICES)
    def test_sliced_batch(self, device):
        dev = self._device(device)
        grids = [random_grid(dev, s, size=12, density=0.3) for s in range(20, 23)]
        batch = GridBatch.from_ijk(JaggedTensor([g.ijk for g in grids]), voxel_sizes=0.1, origins=0.0)
        labels, counts = batch[1:].connected_components()
        for b, g in enumerate(grids[1:]):
            single, n = g.connected_components()
            self.assertEqual(int(counts[b]), n)
            self.assertTrue(torch.equal(labels[b].jdata, single))

    @parameterized.expand(_DEVICES)
    def test_functional_matches_methods(self, device):
        dev = self._device(device)
        grid = random_grid(dev, 7)
        mask = grid.ijk[:, 0] % 3 != 0
        a, na = grid.connected_components(mask)
        b, nb = fvdb.functional.connected_components_single(grid, mask)
        self.assertEqual(na, nb)
        self.assertTrue(torch.equal(a, b))

    @parameterized.expand(_DEVICES)
    def test_bad_mask(self, device):
        dev = self._device(device)
        grid = random_grid(dev, 8)
        with self.assertRaises(ValueError):
            grid.connected_components(torch.ones(grid.num_voxels + 1, dtype=torch.bool, device=dev))
        with self.assertRaises(ValueError):
            grid.connected_components(torch.ones(grid.num_voxels, dtype=torch.float32, device=dev))
        with self.assertRaises(ValueError):
            grid.connected_components(torch.tensor(True, device=dev))
        with self.assertRaises(TypeError):
            grid.connected_components([True] * grid.num_voxels)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):  # the single-grid API takes a tensor, not a JaggedTensor
            grid.connected_components(JaggedTensor([torch.ones(grid.num_voxels, dtype=torch.bool, device=dev)]))  # type: ignore[arg-type]
        batch = GridBatch.from_ijk(JaggedTensor([grid.ijk, grid.ijk]), voxel_sizes=0.1, origins=0.0)
        with self.assertRaises(ValueError):
            batch.connected_components(torch.ones(batch.total_voxels + 1, dtype=torch.bool, device=dev))
        with self.assertRaises(ValueError):  # right total, wrong per-grid split
            batch.connected_components(JaggedTensor([torch.ones(batch.total_voxels, dtype=torch.bool, device=dev)]))
        with self.assertRaises(TypeError):
            batch.connected_components([True] * batch.total_voxels)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            batch.connected_components(torch.tensor(True, device=dev))

    def test_mask_on_wrong_device(self):
        self._device("cuda")
        grid = random_grid("cuda", 9)
        batch = GridBatch.from_ijk(JaggedTensor([grid.ijk, grid.ijk]), voxel_sizes=0.1, origins=0.0)
        for target, n in ((grid, grid.num_voxels), (batch, batch.total_voxels)):
            with self.assertRaisesRegex(ValueError, "is on cpu"):
                target.connected_components(torch.ones(n, dtype=torch.bool))

    @parameterized.expand(_DEVICES)
    def test_batch_plain_tensor_mask(self, device):
        """A plain tensor mask on a multi-grid batch is split like the batch."""
        dev = self._device(device)
        grids = [random_grid(dev, s, size=10, density=0.4) for s in range(30, 33)]
        batch = GridBatch.from_ijk(JaggedTensor([g.ijk for g in grids]), voxel_sizes=0.1, origins=0.0)
        mask = torch.rand(batch.total_voxels, device=dev) < 0.6
        plain, plain_counts = batch.connected_components(mask)
        jagged, jagged_counts = batch.connected_components(batch.jagged_like(mask))
        self.assertTrue(torch.equal(plain.jdata, jagged.jdata))
        self.assertTrue(torch.equal(plain_counts, jagged_counts))

    @parameterized.expand(_DEVICES)
    def test_numbering_follows_source_voxel_order(self, device):
        # Pruning rebuilds the grid in coordinate order, which differs from this grid's.
        grid = grid_with_reversed_leaves((3, 5, 7), (19, 5, 7)).to(self._device(device))
        self.assertEqual(grid.ijk.tolist(), [[19, 5, 7], [3, 5, 7]])
        everything = torch.ones(2, dtype=torch.bool, device=grid.device)
        for mask in (None, everything):
            labels, count = grid.connected_components(mask)
            self.assertEqual(labels.tolist(), [0, 1])
            self.assertEqual(count, 2)
        # In a batch, with a middle grid that has no selected voxels and so no components.
        middle = random_grid(grid.device, seed=3, size=6)
        batch = GridBatch.from_cat([grid, middle, grid])
        self.assertEqual(batch.ijk.jdata[[0, 1, -2, -1], 0].tolist(), [19, 3, 19, 3])
        mask = torch.ones(batch.total_voxels, dtype=torch.bool, device=grid.device)
        mask[2:-2] = False
        batch_labels, counts = batch.connected_components(mask)
        self.assertEqual(batch_labels.jdata.tolist(), [0, 1] + [-1] * middle.num_voxels + [0, 1])
        self.assertEqual(counts.tolist(), [2, 0, 2])

    @parameterized.expand(_DEVICES)
    def test_coordinate_limits(self, device):
        dev = self._device(device)
        hi, lo = 2**31 - 1, -(2**31)
        make = lambda xs: fvdb.Grid.from_ijk(
            torch.tensor([[x, 0, 0] for x in xs], dtype=torch.int32, device=dev), voxel_size=1.0
        )
        # A +1 step past the top of index space wraps to the bottom and would join these voxels.
        for xs in ([hi, lo], [hi - 7, lo]):
            grid = make(xs)
            with self.assertRaises(ValueError):
                grid.connected_components()
            with self.assertRaises(ValueError):
                grid.connected_components(torch.ones(2, dtype=torch.bool, device=dev))
        # The bottom of index space is only reached by such a wrap, so it is allowed.
        for mask in (None, torch.ones(2, dtype=torch.bool, device=dev)):
            labels, count = make([hi - 8, lo]).connected_components(mask)
            self.assertEqual(count, 2)
            self.assertEqual(sorted(labels.tolist()), [0, 1])


if __name__ == "__main__":
    unittest.main()
