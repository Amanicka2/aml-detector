"""Neighbor sampler tests. Skipped automatically when PyTorch isn't installed (e.g. in CI)."""
import pytest

torch = pytest.importorskip("torch")
from src.gnn.sampler import IncidenceCSR, sample_subgraph  # noqa: E402


def small_graph():
    # 0->1, 0->2, 0->3, 3->0, 4->1  (5 accounts, 5 transactions)
    src = torch.tensor([0, 0, 0, 3, 4])
    dst = torch.tensor([1, 2, 3, 0, 1])
    return src, dst


def test_csr_sees_both_directions():
    src, dst = small_graph()
    csr = IncidenceCSR(src, dst, torch.arange(5), num_nodes=5)
    deg = csr.ptr[1:] - csr.ptr[:-1]
    # node 0 touches 4 transactions (3 out, 1 in); node 1 touches 2 (both in)
    assert deg.tolist() == [4, 2, 1, 2, 1]
    assert int(csr.rev.sum()) == 5  # exactly one reverse entry per transaction


def test_sample_respects_fanout_and_returns_valid_edges():
    src, dst = small_graph()
    csr = IncidenceCSR(src, dst, torch.arange(5), num_nodes=5)
    gen = torch.Generator().manual_seed(0)
    center, nbr, eid, rev = csr.sample(torch.tensor([0]), k=2, gen=gen)
    assert 1 <= len(eid) <= 2
    assert (center == 0).all()
    for n, e, r in zip(nbr.tolist(), eid.tolist(), rev.tolist()):
        assert n == (src[e] if r == 0 else dst[e]).item()  # neighbor is the other end of that transaction


def test_subgraph_local_ids_point_at_target_endpoints():
    src, dst = small_graph()
    csr = IncidenceCSR(src, dst, torch.arange(5), num_nodes=5)
    n, edge_index, eids, revs, ts, td = sample_subgraph(torch.tensor([0, 4]), src, dst, csr, fanouts=(3, 3))
    assert edge_index.max() < n and len(eids) == edge_index.shape[1] == len(revs)
    assert len(ts) == len(td) == 2
