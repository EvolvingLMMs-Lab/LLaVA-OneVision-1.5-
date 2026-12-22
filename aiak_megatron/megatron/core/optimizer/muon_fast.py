"""Muon step without redundant work across data-parallel ranks (OV_2_5_OPT_MUON_FAST=1).

Upstream's distributed Muon step all-gathers the Newton-Schulz inputs over the data-parallel group and then every
data-parallel rank orthogonalizes every matrix, although it applies only its own shard of each update. Here:

- the momentum update, the Nesterov input and its bf16 cast run as multi-tensor (foreach) ops;
- every Muon matrix gets one owner among the data-parallel ranks (balanced by Newton-Schulz FLOPs, the same
  assignment on every rank); only the owner orthogonalizes it, with upstream's math (distributed-Gram NS over the
  tensor-parallel shards for MUON_DIST_GRAM=1, the full-matrix NS otherwise), batched over matrices of one shape;
- the owners' updates are put back in the buffer layout (every other element -0.0, so the sum is exact) and one
  reduce-scatter over the data-parallel group hands every rank exactly its shard of every update;
- the update is applied per learning-rate scale with foreach ops; AdamW for the other parameters runs as foreach ops
  with upstream's formula.
"""
import math
import os
from collections import defaultdict

import torch
import torch.distributed as dist

_A, _B, _C = (3.4445, -4.7750, 2.0315)

# OV_2_5_OPT_MUON_LEAN=1 (with MUON_FAST + MUON_A2A): the same step with bounded transient memory. The batched
# Newton-Schulz of one shape runs in chunks of at most _CHUNK_BYTES of bf16 input (upstream: all matrices of a shape
# at once, ~25 GB of temporaries for the 1280 expert fc1 matrices), every chunk's updates are written to their
# destination as soon as they are computed (no list of all results), and a data-parallel group of size 1 (the expert
# optimizer at expert-DP 1) skips the identity all-to-alls and their receive / update / return buffers (the updates
# are written back into the send buffer, whose slices the next chunks do not read). With the device full, the
# upstream transients made the caching allocator release and re-map memory inside the step
# (avoiding allocator thrashing and 0.5-2.4 s optimizer-step spikes under high HBM utilization).
_LEAN = os.environ.get('OV_2_5_OPT_MUON_LEAN') == '1'
_CHUNK_BYTES = 1 << 30


def _ns_batch_distgram(X, steps, tp_group):
    """X: [k, m, n_loc] bf16, the oriented (m <= n) tensor-parallel column blocks of k matrices."""
    sq = X.float().pow(2).sum(dim=(1, 2))
    dist.all_reduce(sq, group=tp_group)
    X = X / (sq.sqrt().bfloat16() + 1e-7).view(-1, 1, 1)
    for _ in range(steps):
        G = torch.bmm(X, X.transpose(1, 2))
        dist.all_reduce(G, group=tp_group)
        B = _B * G + _C * torch.bmm(G, G)
        X = _A * X + torch.bmm(B, X)
    return X


def _ns_batch_full(X, steps):
    """X: [k, m, n] bf16, oriented (m <= n) full matrices; upstream zeropower_via_newtonschulz5 per matrix."""
    nrm = torch.linalg.vector_norm(X, dim=(1, 2))
    X = X / (nrm + 1e-7).view(-1, 1, 1)
    for _ in range(steps):
        A = torch.bmm(X, X.transpose(1, 2))
        B = _B * A + _C * torch.bmm(A, A)
        X = _A * X + torch.bmm(B, X)
    return X


class _Plan:
    pass


def _build_plan(opt):
    """Owner of every Muon matrix of the model (not only of this rank's shards: a data-parallel rank's optimizer
    holds only the parameters that intersect its buffer range), identical on every rank."""
    plan = _Plan()
    dp = dist.get_world_size(opt.dist_group)
    me = dist.get_rank(opt.dist_group)
    tp = dist.get_world_size(opt.tp_group)
    distgram = os.environ.get('MUON_DIST_GRAM') == '1'
    local = []
    for gi, group in enumerate(opt.param_groups):
        if not group.get('use_muon', False):
            continue
        for p in group['params']:
            m = opt.dist_metas[p]
            local.append(dict(p=p, gi=gi, meta=m, key=(m.buffer_idx, m.bucket_idx, m.global_range[0],
                                                        m.global_range[1], tuple(m.shape), m.tp_split_dim)))
    keys = [e['key'] for e in local]
    every = [None] * dp
    dist.all_gather_object(every, keys, group=opt.dist_group)
    union = sorted(set(k for ks in every for k in ks))
    glob = []
    for key in union:
        bi, bk, g0, g1, shape, split = key
        full = list(shape)
        if split != -1:
            full[split] *= tp
        rows, cols = full
        transposed = rows > cols
        mode = 'full'
        if split != -1:
            w_split = (1 - split) if transposed else split
            mode = 'distgram' if (distgram and w_split == 1) else 'gather'
        a_, b_ = min(rows, cols), max(rows, cols)
        cost = (4.0 * a_ * a_ * (b_ / tp) if mode == 'distgram' else 4.0 * a_ * a_ * b_) + 2.0 * a_ ** 3
        off = opt.global_buffer_sizes[bi][bk][1]
        glob.append(dict(key=key, bi=bi, bk=bk, shape=shape, split=split, full=tuple(full),
                         transposed=transposed, mode=mode, cost=cost, global_slice=(g0 - off, g1 - off)))
    order = sorted(range(len(glob)), key=lambda i: (-glob[i]['cost'], i))
    load = [0.0] * dp
    for i in order:
        o = min(range(dp), key=lambda r: (load[r], r))
        glob[i]['owner'] = o
        load[o] += glob[i]['cost']
    batches = defaultdict(list)
    for e in glob:
        if e['owner'] == me:
            batches[(e['mode'], e['shape'], e['split'], e['transposed'])].append(e)
    full_by_key = {e['key']: e['full'] for e in glob}
    for e in local:
        m = e['meta']
        lstart = opt.local_buffer_ranges[m.buffer_idx][m.bucket_idx][0]
        e['local_slice'] = (m.local_range[0] - lstart, m.local_range[1] - lstart)
        e['full'] = full_by_key[e['key']]
    plan.local = local
    plan.batches = list(batches.items())
    plan.dp, plan.me, plan.tp = dp, me, tp
    plan.tp_rank = dist.get_rank(opt.tp_group)
    plan.ns_steps = next(g['ns_steps'] for g in opt.param_groups if g.get('use_muon', False))
    plan.load = load
    _build_a2a(opt, plan, glob, local)
    return plan


def _build_a2a(opt, plan, glob, local):
    """All-to-all layout (OV_2_5_OPT_MUON_A2A=1): per buffer bucket, every rank sends each owner only the pieces of the
    owner's matrices that lie in its own shard range (grouped by owner, in buffer order), and receives the pieces of
    its own matrices from every rank: concatenated in rank order they are exactly its matrices' flat data in buffer
    order (a matrix spanning ranks r..r' ends rank r's range and starts rank r+1's)."""
    dp, me = plan.dp, plan.me
    by_bucket = defaultdict(list)
    for e in glob:
        by_bucket[(e['bi'], e['bk'])].append(e)
    plan.a2a = {}
    send_slice = {}
    for (bi, bk), ents in by_bucket.items():
        ls = opt.global_buffer_sizes[bi][bk][0] // dp
        ents = sorted(ents, key=lambda e: e['global_slice'][0])
        send_splits, recv_splits = [0] * dp, [0] * dp
        off = 0
        for o in range(dp):
            for e in ents:
                if e['owner'] != o:
                    continue
                a, b = max(e['global_slice'][0], me * ls), min(e['global_slice'][1], (me + 1) * ls)
                if a < b:
                    send_slice[e['key']] = (off, off + b - a)
                    off += b - a
                    send_splits[o] += b - a
        send_size = off
        for r in range(dp):
            for e in ents:
                if e['owner'] != me:
                    continue
                a, b = max(e['global_slice'][0], r * ls), min(e['global_slice'][1], (r + 1) * ls)
                if a < b:
                    recv_splits[r] += b - a
        off = 0
        for e in ents:
            if e['owner'] == me:
                n = e['global_slice'][1] - e['global_slice'][0]
                e['recv_slice'] = (off, off + n)
                off += n
        assert off == sum(recv_splits), (off, recv_splits)
        plan.a2a[(bi, bk)] = dict(send_size=send_size, recv_size=off, send_splits=send_splits,
                                  recv_splits=recv_splits)
    for e in local:
        e['send_slice'] = send_slice[e['key']]
        assert e['send_slice'][1] - e['send_slice'][0] == e['local_slice'][1] - e['local_slice'][0], e['key']


@torch.no_grad()
def muon_step(opt):
    """Drop-in for Muon.step() in distributed mode without CPU offload."""
    plan = getattr(opt, '_fast_plan', None)
    if plan is None:
        plan = opt._fast_plan = _build_plan(opt)
        if dist.get_rank() == 0:
            print(f'[OV_2_5_OPT_MUON_FAST] dp {plan.dp} tp {plan.tp}: {sum(len(b) for _, b in plan.batches)} matrices in '
                  f'{len(plan.batches)} batches on this rank, {len(plan.local)} local shards, '
                  f'NS load per rank (GFLOP) {[round(x / 1e9) for x in plan.load]}', flush=True)
    dtype = torch.bfloat16
    device = torch.cuda.current_device()

    # ---- momentum + Nesterov input, written into the local bf16 buffers
    local_bufs = [[torch.empty((n,), device=device, dtype=dtype) for n in sizes] for sizes in opt.local_buffer_sizes]
    by_group = defaultdict(list)
    for e in plan.local:
        by_group[e['gi']].append(e)
    for gi, ents in by_group.items():
        group = opt.param_groups[gi]
        momentum = group['momentum']
        ps = [e['p'] for e in ents]
        grads = [p.grad for p in ps]
        bufs = []
        for p in ps:
            st = opt.state[p]
            if 'muon_buffer' not in st:
                st['muon_buffer'] = torch.zeros_like(p.grad)
            bufs.append(st['muon_buffer'])
        torch._foreach_mul_(bufs, momentum)
        torch._foreach_add_(bufs, grads)
        if group['nesterov']:
            ns_in = torch._foreach_add(grads, bufs, alpha=momentum)
        else:
            ns_in = bufs
        dsts = []
        for e in ents:
            m = e['meta']
            s0, s1 = e['local_slice']
            dsts.append(local_bufs[m.buffer_idx][m.bucket_idx][s0:s1])
        torch._foreach_copy_(dsts, [t.view(-1) for t in ns_in])
        del ns_in

    # ---- all-gather the inputs over the data-parallel group
    global_bufs = [[torch.empty((n,), device=device, dtype=dtype) for (n, _) in sizes]
                   for sizes in opt.global_buffer_sizes]
    for gb, lb in zip(global_bufs, local_bufs):
        for g_, l_ in zip(gb, lb):
            dist.all_gather_into_tensor(g_, l_, group=opt.dist_group)

    # ---- orthogonalize the matrices this rank owns
    results = []
    for (mode, local_shape, split_dim, transposed), ents in plan.batches:
        steps = plan.ns_steps
        views = []
        for e in ents:
            g0, g1 = e['global_slice']
            views.append(global_bufs[e['bi']][e['bk']][g0:g1].view(local_shape))
        if mode == 'distgram':
            X = torch.stack([v.T if transposed else v for v in views])
            X = _ns_batch_distgram(X, steps, opt.tp_group)
            outs = [x.T if transposed else x for x in X.unbind(0)]
        elif mode == 'full':
            X = torch.stack([v.T if transposed else v for v in views])
            X = _ns_batch_full(X, steps)
            outs = [x.T if transposed else x for x in X.unbind(0)]
        else:  # 'gather': upstream fallback, full matrix from the tensor-parallel shards
            outs = []
            for v in views:
                shards = [torch.empty_like(v) for _ in range(plan.tp)]
                dist.all_gather(shards, v.contiguous(), group=opt.tp_group)
                full = torch.cat(shards, dim=split_dim)
                X = full.T if transposed else full
                X = _ns_batch_full(X.unsqueeze(0).contiguous(), steps)[0]
                upd = X.T if transposed else X
                outs.append(upd.chunk(plan.tp, dim=split_dim)[plan.tp_rank])
        for e, u in zip(ents, outs):
            results.append((e, u))
    # gathered by the owners; collectives above are matched across the tensor-parallel group because the
    # tensor-parallel ranks of one data-parallel rank own the same matrices in the same order.

    # ---- updates back in the buffer layout (-0.0 elsewhere: x + -0.0 == x), reduce-scatter to the shards
    for gb in global_bufs:
        for g_ in gb:
            g_.fill_(-0.0)
    if results:
        dsts, srcs = [], []
        for e, u in results:
            g0, g1 = e['global_slice']
            dsts.append(global_bufs[e['bi']][e['bk']][g0:g1])
            srcs.append(u.reshape(-1))
        torch._foreach_copy_(dsts, srcs)
    del results
    for gb, lb in zip(global_bufs, local_bufs):
        for g_, l_ in zip(gb, lb):
            dist.reduce_scatter_tensor(l_, g_, group=opt.dist_group)
    del global_bufs

    # ---- apply: p -= adjusted_lr * update (grouped by scale)
    from .muon import adjust_lr_wd_for_muon
    scaled = defaultdict(lambda: ([], []))
    for e in plan.local:
        group = opt.param_groups[e['gi']]
        lr, wd = group['lr'], group['weight_decay']
        p = e['p']
        if wd != 0:
            p.data.mul_(1 - lr * wd)
        alr = adjust_lr_wd_for_muon(lr, group['matched_adamw_rms'], e['full'])
        m = e['meta']
        s0, s1 = e['local_slice']
        lst = scaled[alr]
        lst[0].append(p.data)
        lst[1].append(local_bufs[m.buffer_idx][m.bucket_idx][s0:s1].view_as(p.data))
    for alr, (ps, us) in scaled.items():
        torch._foreach_add_(ps, us, alpha=-alr)
    del local_bufs

    _adamw_step(opt)


def _adamw_step(opt):
    """AdamW for the non-Muon parameters (upstream formula, multi-tensor)."""
    for group in opt.param_groups:
        if group.get('use_muon', False):
            continue
        group['step'] = group.get('step', 0) + 1
        step = group['step']
        lr, wd = group['lr'], group['weight_decay']
        beta1, beta2 = group['adamw_betas']
        eps = group['adamw_eps']
        ps = [p for p in group['params']]
        if not ps:
            continue
        grads = [p.grad for p in ps]
        m1, m2 = [], []
        for p in ps:
            st = opt.state[p]
            if len(st) == 0:
                st['adamw_exp_avg'] = torch.zeros_like(p.grad)
                st['adamw_exp_avg_sq'] = torch.zeros_like(p.grad)
            m1.append(st['adamw_exp_avg'])
            m2.append(st['adamw_exp_avg_sq'])
        torch._foreach_lerp_(m1, grads, 1 - beta1)
        sq = torch._foreach_mul(grads, grads)
        torch._foreach_lerp_(m2, sq, 1 - beta2)
        del sq
        den = torch._foreach_sqrt(m2)
        torch._foreach_add_(den, eps)
        upd = torch._foreach_div(m1, den)
        del den
        bias_correction1 = 1 - beta1 ** step
        bias_correction2 = 1 - beta2 ** step
        scale = bias_correction1 / bias_correction2 ** 0.5
        if wd != 0:
            torch._foreach_mul_([p.data for p in ps], 1 - lr * wd)
        torch._foreach_add_([p.data for p in ps], upd, alpha=-lr / scale)


def _orthogonalize_owned(opt, plan, view_of, sink=None):
    """NS for this rank's matrices (upstream math, batched by shape); view_of(e) -> its bf16 TP-local input.
    With sink (OV_2_5_OPT_MUON_LEAN): chunked batches, every result handed to sink(e, update) right away."""
    if sink is not None:
        for (mode, local_shape, split_dim, transposed), ents in plan.batches:
            per = 2 * math.prod(local_shape)
            step = len(ents) if mode != 'full' else max(1, _CHUNK_BYTES // per)
            for c0 in range(0, len(ents), step):
                sub = [((mode, local_shape, split_dim, transposed), ents[c0:c0 + step])]
                for e, u in _orthogonalize_batches(opt, plan, view_of, sub):
                    sink(e, u)
        return None
    return _orthogonalize_batches(opt, plan, view_of, plan.batches)


def _orthogonalize_batches(opt, plan, view_of, batches):
    results = []
    for (mode, local_shape, split_dim, transposed), ents in batches:
        steps = plan.ns_steps
        views = [view_of(e).view(local_shape) for e in ents]
        if mode == 'distgram':
            X = torch.stack([v.T if transposed else v for v in views])
            X = _ns_batch_distgram(X, steps, opt.tp_group)
            outs = [x.T if transposed else x for x in X.unbind(0)]
        elif mode == 'full':
            X = torch.stack([v.T if transposed else v for v in views])
            X = _ns_batch_full(X, steps)
            outs = [x.T if transposed else x for x in X.unbind(0)]
        else:
            outs = []
            for v in views:
                shards = [torch.empty_like(v) for _ in range(plan.tp)]
                dist.all_gather(shards, v.contiguous(), group=opt.tp_group)
                full = torch.cat(shards, dim=split_dim)
                X = full.T if transposed else full
                X = _ns_batch_full(X.unsqueeze(0).contiguous(), steps)[0]
                upd = X.T if transposed else X
                outs.append(upd.chunk(plan.tp, dim=split_dim)[plan.tp_rank])
        results.extend(zip(ents, outs))
    return results


@torch.no_grad()
def muon_step_a2a(opt):
    """muon_step with all-to-all exchanges of only the pieces each owner needs (OV_2_5_OPT_MUON_A2A=1) instead of the
    all-gather of the whole buffer and the reduce-scatter of the whole update buffer."""
    plan = getattr(opt, '_fast_plan', None)
    if plan is None:
        plan = opt._fast_plan = _build_plan(opt)
        if dist.get_rank() == 0:
            print(f'[OV_2_5_OPT_MUON_A2A] dp {plan.dp} tp {plan.tp}: {sum(len(b) for _, b in plan.batches)} matrices in '
                  f'{len(plan.batches)} batches, buckets {len(plan.a2a)}, send/recv elements '
                  f'{[(v["send_size"], v["recv_size"]) for v in plan.a2a.values()]}', flush=True)
    dtype = torch.bfloat16
    device = torch.cuda.current_device()
    send = {k: torch.empty((v['send_size'],), device=device, dtype=dtype) for k, v in plan.a2a.items()}

    # momentum + Nesterov input, written straight into the send layout
    by_group = defaultdict(list)
    for e in plan.local:
        by_group[e['gi']].append(e)
    for gi, ents in by_group.items():
        group = opt.param_groups[gi]
        momentum = group['momentum']
        ps = [e['p'] for e in ents]
        grads = [p.grad for p in ps]
        bufs = []
        for p in ps:
            st = opt.state[p]
            if 'muon_buffer' not in st:
                st['muon_buffer'] = torch.zeros_like(p.grad)
            bufs.append(st['muon_buffer'])
        torch._foreach_mul_(bufs, momentum)
        torch._foreach_add_(bufs, grads)
        ns_in = torch._foreach_add(grads, bufs, alpha=momentum) if group['nesterov'] else bufs
        dsts = []
        for e in ents:
            m = e['meta']
            s0, s1 = e['send_slice']
            dsts.append(send[(m.buffer_idx, m.bucket_idx)][s0:s1])
        torch._foreach_copy_(dsts, [t.view(-1) for t in ns_in])
        del ns_in

    if _LEAN and plan.dp == 1:
        # one rank: the all-to-alls are identities and recv == send; updates go back into send (as `back`)
        recv = send

        def sink(e, u):
            r0, r1 = e['recv_slice']
            recv[(e['bi'], e['bk'])][r0:r1].copy_(u.reshape(-1))
        _orthogonalize_owned(opt, plan, lambda e: recv[(e['bi'], e['bk'])][e['recv_slice'][0]:e['recv_slice'][1]],
                             sink)
        back = send
        del recv, send
    else:
        recv = {}
        for k, v in plan.a2a.items():
            recv[k] = torch.empty((v['recv_size'],), device=device, dtype=dtype)
            dist.all_to_all_single(recv[k], send[k], v['recv_splits'], v['send_splits'], group=opt.dist_group)
        if _LEAN:
            del send
            upd = {k: torch.empty_like(t) for k, t in recv.items()}

            def sink(e, u):
                r0, r1 = e['recv_slice']
                upd[(e['bi'], e['bk'])][r0:r1].copy_(u.reshape(-1))
            _orthogonalize_owned(
                opt, plan, lambda e: recv[(e['bi'], e['bk'])][e['recv_slice'][0]:e['recv_slice'][1]], sink)
            del recv
        else:
            results = _orthogonalize_owned(
                opt, plan, lambda e: recv[(e['bi'], e['bk'])][e['recv_slice'][0]:e['recv_slice'][1]])
            upd = {k: torch.empty_like(t) for k, t in recv.items()}
            if results:
                dsts, srcs = [], []
                for e, u in results:
                    r0, r1 = e['recv_slice']
                    dsts.append(upd[(e['bi'], e['bk'])][r0:r1])
                    srcs.append(u.reshape(-1))
                torch._foreach_copy_(dsts, srcs)
            del results, recv, send
        back = {}
        for k, v in plan.a2a.items():
            back[k] = torch.empty((v['send_size'],), device=device, dtype=dtype)
            dist.all_to_all_single(back[k], upd[k], v['send_splits'], v['recv_splits'], group=opt.dist_group)
        del upd

    from .muon import adjust_lr_wd_for_muon
    scaled = defaultdict(lambda: ([], []))
    for e in plan.local:
        group = opt.param_groups[e['gi']]
        lr, wd = group['lr'], group['weight_decay']
        p = e['p']
        if wd != 0:
            p.data.mul_(1 - lr * wd)
        alr = adjust_lr_wd_for_muon(lr, group['matched_adamw_rms'], e['full'])
        m = e['meta']
        s0, s1 = e['send_slice']
        lst = scaled[alr]
        lst[0].append(p.data)
        lst[1].append(back[(m.buffer_idx, m.bucket_idx)][s0:s1].view_as(p.data))
    for alr, (ps, us) in scaled.items():
        torch._foreach_add_(ps, us, alpha=-alr)
    del back
    _adamw_step(opt)
