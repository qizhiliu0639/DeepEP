"""Prepare-only adapter tests; poison tails must never reach cpu()."""
from types import SimpleNamespace
import pytest
from deep_ep.ep16_wave_dispatch import extract_local

class Tensor:
    def __init__(self, data, shape=None, valid=None):
        self.data = data
        self.shape = shape or ((len(data), len(data[0])) if data and isinstance(data[0], list) else (len(data),))
        self.valid = len(data) if valid is None else valid
    def detach(self):
        return self
    def cpu(self):
        assert self.shape[0] <= self.valid, 'uninitialized metadata tail read'
        return self
    def tolist(self):
        return [list(x) if isinstance(x, list) else x for x in self.data]
    def narrow(self, dim, begin, length):
        assert dim == 0 and begin == 0 and length <= self.valid
        return Tensor(self.data[:length], (length,) + self.shape[1:])


def handle(bs=1, triples=None):
    triples = [[0, 0, 0]] if triples is None else triples
    n = len(triples)
    return SimpleNamespace(ep16_wave_handle_version=1, rank=0, world_size=16,
        num_experts=384, num_topk=8, expert_alignment=1, num_tokens=bs,
        num_max_tokens_per_rank=512,
        original_topk_indices=Tensor([list(range(8)) for _ in range(bs)]),
        original_topk_weights=Tensor([[1., -1., 0., 2., 3., 4., 5., 6.] for _ in range(bs)]),
        expert_recv_counts=Tensor([n] + [0]*23),
        token_type=Tensor([1]*n, (65536,), n),
        destination_index=Tensor(triples, (65536, 3), n))


def test_only_initialized_prefix_and_independent_snapshot():
    h = handle(triples=[[0,0,0],[1,0,7]])
    result = extract_local(h)
    assert result['expanded_rows'] == [(0,0,0,0),(1,0,7,1)]
    assert result['expert_ranks'] == [[0]*8]
    h.original_topk_weights.data[0][0] = 999.
    assert result['original_weights'][0][0] == 1.


def test_empty_receiver_does_not_copy_metadata():
    h = handle(triples=[])
    assert extract_local(h)['expanded_rows'] == []


def test_full_65536_domain_not_2048_per_core_limit():
    triples = [[s,t,k] for s in range(16) for t in range(512) for k in range(8)]
    result = extract_local(handle(512, triples))
    assert len(result['expanded_rows']) == 65536
    assert result['expanded_rows'][-1] == (15,511,7,65535)

@pytest.mark.parametrize('field,value,match', [
    ('ep16_wave_handle_version',0,'v1'),
    ('expert_recv_counts',Tensor([65537]+[0]*23),'domain'),
    ('expert_recv_counts',Tensor([-1]+[0]*23),'counts'),
    ('token_type',Tensor([2],(65536,),1),'type1'),
    ('destination_index',Tensor([[16,0,0]],(65536,3),1),'domain'),
])
def test_bad_handle_rejected(field, value, match):
    h = handle(); setattr(h, field, value)
    with pytest.raises(ValueError, match=match):
        extract_local(h)


def test_duplicate_rows_rejected():
    with pytest.raises(ValueError, match='duplicate source'):
        extract_local(handle(triples=[[0,0,0],[0,0,0]]))


def test_invalid_slot_and_multi_expert_same_rank():
    h = handle(); h.original_topk_indices.data[0] = [0,1,2,3,24,25,-1,383]
    assert extract_local(h)['expert_ranks'][0] == [0,0,0,0,1,1,-1,15]
