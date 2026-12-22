"""Host-side (gloo) copies of Megatron's small per-step reductions (OV_2_5_OPT_HOST_SYNC_FREE=1).

Upstream reduces a few Python scalars per step (update_successful, grad norm, learning rate) across the model-
parallel group through NCCL: torch.tensor(..., device=cuda) -> all_reduce -> .item(), i.e. two synchronizations of
the host with the GPU right after the optimizer step has been enqueued, so the host cannot start the next iteration
while the GPU runs the optimizer. The same reductions over a gloo group of the same ranks give the same values
(MIN of 0/1 ints, MAX of float32 values) without touching the GPU.
"""
import torch
import torch.distributed as dist

_GROUPS = {}


def gloo_like(group, name):
    """A gloo process group with the same ranks as `group` (created collectively on first use, on every rank)."""
    if name in _GROUPS:
        return _GROUPS[name]
    mine = tuple(dist.get_process_group_ranks(group))
    every = [None] * dist.get_world_size()
    dist.all_gather_object(every, mine)
    made = {}
    for ranks in sorted(set(every)):
        made[ranks] = dist.new_group(list(ranks), backend="gloo")
    _GROUPS[name] = made[mine]
    return _GROUPS[name]


def _mp_group():
    from megatron.core import mpu
    return gloo_like(mpu.get_model_parallel_group(), "model_parallel")


def logical_and_across_model_parallel_group(flag: bool) -> bool:
    t = torch.tensor([1 if flag is True else 0], dtype=torch.int)
    dist.all_reduce(t, op=dist.ReduceOp.MIN, group=_mp_group())
    return bool(t.item())


def reduce_max_stat_across_model_parallel_group(stat):
    if stat is None:
        stat = -1.0
    t = torch.tensor([stat], dtype=torch.float32)
    dist.all_reduce(t, op=dist.ReduceOp.MAX, group=_mp_group())
    if t.item() == -1.0:
        return None
    return t.item()
