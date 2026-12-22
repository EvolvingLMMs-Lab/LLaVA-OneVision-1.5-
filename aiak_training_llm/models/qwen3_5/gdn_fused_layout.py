"""Fused GDN QKVZ/conv/gate-beta layout kernels (OV_2_5_OPT_GDN_FUSED_LAYOUT=1).

Parameterized over (HK, HV = 2 * HK, D = 128) so it supports both 4B TP4
(HK=4, HV=8) and 35B TP1 (HK=16, HV=32).

Replaces strided direct_copy reshapes + 3 separate causal_conv1d calls + 2
repeat_interleave copies + 7 gate/beta elementwise launches in GatedDeltaNet._gdn_core
with coalesced Triton kernels and a single causal_conv1d call.
"""

import torch
import triton
import triton.language as tl

_TILE_T = 16


@triton.jit(do_not_specialize=["N"])
def _gdn_split_qkvz_kernel(
    In_ptr, QKV_ptr, Z_ptr,
    N,
    HK: tl.constexpr,
    TILE_T: tl.constexpr,
):
    pid_t = tl.program_id(0)
    h = tl.program_id(1)  # 0..HK-1
    t0 = pid_t * TILE_T
    if t0 >= N:
        return
    offs_d = tl.arange(0, 128)
    n_rows = tl.minimum(TILE_T, N - t0)
    h64 = h.to(tl.int64)
    QK_DIM: tl.constexpr = HK * 128
    V_DIM: tl.constexpr = HK * 256
    QKV_DIM: tl.constexpr = QK_DIM * 2 + V_DIM
    for dt in range(n_rows):
        t = (t0 + dt).to(tl.int64)
        in_base = (t * HK + h64) * 768 + offs_d
        q = tl.load(In_ptr + in_base)
        k = tl.load(In_ptr + in_base + 128)
        v0 = tl.load(In_ptr + in_base + 256)
        v1 = tl.load(In_ptr + in_base + 384)
        z0 = tl.load(In_ptr + in_base + 512)
        z1 = tl.load(In_ptr + in_base + 640)

        qkv_base = t * QKV_DIM + offs_d
        tl.store(QKV_ptr + qkv_base + h64 * 128, q)
        tl.store(QKV_ptr + qkv_base + QK_DIM + h64 * 128, k)
        tl.store(QKV_ptr + qkv_base + QK_DIM * 2 + h64 * 256, v0)
        tl.store(QKV_ptr + qkv_base + QK_DIM * 2 + h64 * 256 + 128, v1)

        z_base = t * V_DIM + h64 * 256 + offs_d
        tl.store(Z_ptr + z_base, z0)
        tl.store(Z_ptr + z_base + 128, z1)


@triton.jit(do_not_specialize=["N"])
def _gdn_merge_dqkvz_kernel(
    dQKV_ptr, dZ_ptr, dIn_ptr,
    N,
    HK: tl.constexpr,
    TILE_T: tl.constexpr,
):
    pid_t = tl.program_id(0)
    h = tl.program_id(1)
    t0 = pid_t * TILE_T
    if t0 >= N:
        return
    offs_d = tl.arange(0, 128)
    n_rows = tl.minimum(TILE_T, N - t0)
    h64 = h.to(tl.int64)
    QK_DIM: tl.constexpr = HK * 128
    V_DIM: tl.constexpr = HK * 256
    QKV_DIM: tl.constexpr = QK_DIM * 2 + V_DIM
    for dt in range(n_rows):
        t = (t0 + dt).to(tl.int64)
        qkv_base = t * QKV_DIM + offs_d
        q = tl.load(dQKV_ptr + qkv_base + h64 * 128)
        k = tl.load(dQKV_ptr + qkv_base + QK_DIM + h64 * 128)
        v0 = tl.load(dQKV_ptr + qkv_base + QK_DIM * 2 + h64 * 256)
        v1 = tl.load(dQKV_ptr + qkv_base + QK_DIM * 2 + h64 * 256 + 128)

        z_base = t * V_DIM + h64 * 256 + offs_d
        z0 = tl.load(dZ_ptr + z_base)
        z1 = tl.load(dZ_ptr + z_base + 128)

        in_base = (t * HK + h64) * 768 + offs_d
        tl.store(dIn_ptr + in_base, q)
        tl.store(dIn_ptr + in_base + 128, k)
        tl.store(dIn_ptr + in_base + 256, v0)
        tl.store(dIn_ptr + in_base + 384, v1)
        tl.store(dIn_ptr + in_base + 512, z0)
        tl.store(dIn_ptr + in_base + 640, z1)


@triton.jit(do_not_specialize=["N"])
def _gdn_unpack_conv_qkv_kernel(
    Conv_ptr, Q_ptr, K_ptr, V_ptr,
    N,
    HK: tl.constexpr,
    TILE_T: tl.constexpr,
):
    pid_t = tl.program_id(0)
    h = tl.program_id(1)
    t0 = pid_t * TILE_T
    if t0 >= N:
        return
    offs_d = tl.arange(0, 128)
    n_rows = tl.minimum(TILE_T, N - t0)
    h64 = h.to(tl.int64)
    HV: tl.constexpr = HK * 2
    QK_DIM: tl.constexpr = HK * 128
    QKV_DIM: tl.constexpr = HK * 512
    for dt in range(n_rows):
        t = (t0 + dt).to(tl.int64)
        c_base = t * QKV_DIM + offs_d
        q = tl.load(Conv_ptr + c_base + h64 * 128)
        k = tl.load(Conv_ptr + c_base + QK_DIM + h64 * 128)
        v0 = tl.load(Conv_ptr + c_base + QK_DIM * 2 + h64 * 256)
        v1 = tl.load(Conv_ptr + c_base + QK_DIM * 2 + h64 * 256 + 128)

        out_base = (t * HV + h64 * 2) * 128 + offs_d
        tl.store(Q_ptr + out_base, q)
        tl.store(Q_ptr + out_base + 128, q)
        tl.store(K_ptr + out_base, k)
        tl.store(K_ptr + out_base + 128, k)
        tl.store(V_ptr + out_base, v0)
        tl.store(V_ptr + out_base + 128, v1)


@triton.jit(do_not_specialize=["N"])
def _gdn_pack_conv_dqkv_kernel(
    dQ_ptr, dK_ptr, dV_ptr, dConv_ptr,
    N,
    HK: tl.constexpr,
    TILE_T: tl.constexpr,
):
    pid_t = tl.program_id(0)
    h = tl.program_id(1)
    t0 = pid_t * TILE_T
    if t0 >= N:
        return
    offs_d = tl.arange(0, 128)
    n_rows = tl.minimum(TILE_T, N - t0)
    h64 = h.to(tl.int64)
    HV: tl.constexpr = HK * 2
    QK_DIM: tl.constexpr = HK * 128
    QKV_DIM: tl.constexpr = HK * 512
    for dt in range(n_rows):
        t = (t0 + dt).to(tl.int64)
        in_base = (t * HV + h64 * 2) * 128 + offs_d
        dq0 = tl.load(dQ_ptr + in_base).to(tl.float32)
        dq1 = tl.load(dQ_ptr + in_base + 128).to(tl.float32)
        dk0 = tl.load(dK_ptr + in_base).to(tl.float32)
        dk1 = tl.load(dK_ptr + in_base + 128).to(tl.float32)
        dv0 = tl.load(dV_ptr + in_base)
        dv1 = tl.load(dV_ptr + in_base + 128)

        c_base = t * QKV_DIM + offs_d
        tl.store(dConv_ptr + c_base + h64 * 128, (dq0 + dq1).to(tl.bfloat16))
        tl.store(dConv_ptr + c_base + QK_DIM + h64 * 128, (dk0 + dk1).to(tl.bfloat16))
        tl.store(dConv_ptr + c_base + QK_DIM * 2 + h64 * 256, dv0)
        tl.store(dConv_ptr + c_base + QK_DIM * 2 + h64 * 256 + 128, dv1)


@triton.jit(do_not_specialize=["N"])
def _gdn_gate_beta_fwd_kernel(
    BA_ptr, Alog_ptr, Dtbias_ptr, G_ptr, Beta_ptr,
    N,
    HV: tl.constexpr,
    TILE_T: tl.constexpr,
):
    pid = tl.program_id(0)
    t0 = pid * TILE_T
    if t0 >= N:
        return
    offs_h = tl.arange(0, HV)
    b_col = (offs_h >> 1) * 4 + (offs_h & 1)
    a_col = b_col + 2
    BA_STRIDE: tl.constexpr = HV * 2

    alog = tl.load(Alog_ptr + offs_h).to(tl.float32)
    neg_exp_alog = -tl.exp(alog)
    dtbias = tl.load(Dtbias_ptr + offs_h).to(tl.float32)

    n_rows = tl.minimum(TILE_T, N - t0)
    for dt in range(n_rows):
        t = (t0 + dt).to(tl.int64)
        b_val = tl.load(BA_ptr + t * BA_STRIDE + b_col).to(tl.float32)
        a_val = tl.load(BA_ptr + t * BA_STRIDE + a_col).to(tl.float32)
        beta_val = tl.sigmoid(b_val).to(tl.bfloat16)
        x = a_val + dtbias
        sp = tl.where(x > 20.0, x, tl.log(1.0 + tl.exp(x)))
        g_val = neg_exp_alog * sp
        tl.store(Beta_ptr + t * HV + offs_h, beta_val)
        tl.store(G_ptr + t * HV + offs_h, g_val)


@triton.jit(do_not_specialize=["N"])
def _gdn_gate_beta_bwd_kernel(
    BA_ptr, Alog_ptr, Dtbias_ptr, G_ptr, Beta_ptr,
    dG_ptr, dBeta_ptr,
    dBA_ptr, dA_f32_ptr, dAlog_tok_ptr,
    N,
    HV: tl.constexpr,
    TILE_T: tl.constexpr,
):
    pid = tl.program_id(0)
    t0 = pid * TILE_T
    if t0 >= N:
        return
    offs_h = tl.arange(0, HV)
    b_col = (offs_h >> 1) * 4 + (offs_h & 1)
    a_col = b_col + 2
    BA_STRIDE: tl.constexpr = HV * 2

    alog = tl.load(Alog_ptr + offs_h).to(tl.float32)
    neg_exp_alog = -tl.exp(alog)
    dtbias = tl.load(Dtbias_ptr + offs_h).to(tl.float32)

    n_rows = tl.minimum(TILE_T, N - t0)
    for dt in range(n_rows):
        t = (t0 + dt).to(tl.int64)
        a_val = tl.load(BA_ptr + t * BA_STRIDE + a_col).to(tl.float32)
        g_val = tl.load(G_ptr + t * HV + offs_h)
        beta_val = tl.load(Beta_ptr + t * HV + offs_h).to(tl.float32)
        dg = tl.load(dG_ptr + t * HV + offs_h).to(tl.float32)
        dbeta = tl.load(dBeta_ptr + t * HV + offs_h).to(tl.float32)

        x = a_val + dtbias
        sig_x = tl.sigmoid(x)
        da = dg * neg_exp_alog * sig_x
        db = dbeta * beta_val * (1.0 - beta_val)

        tl.store(dBA_ptr + t * BA_STRIDE + b_col, db.to(tl.bfloat16))
        tl.store(dBA_ptr + t * BA_STRIDE + a_col, da.to(tl.bfloat16))
        tl.store(dA_f32_ptr + t * HV + offs_h, da)
        tl.store(dAlog_tok_ptr + t * HV + offs_h, dg * g_val)


class _GdnSplitQKVZFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, mixed_qkvz, hk):
        B, S = mixed_qkvz.shape[0], mixed_qkvz.shape[1]
        N = B * S
        x = mixed_qkvz.contiguous()
        qkv = torch.empty((B, S, hk * 512), device=x.device, dtype=x.dtype)
        z = torch.empty((B, S, hk * 2, 128), device=x.device, dtype=x.dtype)
        if N > 0:
            _gdn_split_qkvz_kernel[(triton.cdiv(N, _TILE_T), hk)](
                x, qkv, z, N, HK=hk, TILE_T=_TILE_T, num_warps=4,
            )
        ctx.hk = hk
        return qkv, z

    @staticmethod
    def backward(ctx, dqkv, dz):
        B, S = dqkv.shape[0], dqkv.shape[1]
        N = B * S
        hk = ctx.hk
        dqkv_c = dqkv.contiguous()
        dz_c = dz.contiguous()
        d_in = torch.empty((B, S, hk * 768), device=dqkv_c.device, dtype=dqkv_c.dtype)
        if N > 0:
            _gdn_merge_dqkvz_kernel[(triton.cdiv(N, _TILE_T), hk)](
                dqkv_c, dz_c, d_in, N, HK=hk, TILE_T=_TILE_T, num_warps=4,
            )
        return d_in, None


class _GdnUnpackConvQKVFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, conv_out, hk):
        B, S = conv_out.shape[0], conv_out.shape[1]
        N = B * S
        c = conv_out.contiguous()
        hv = hk * 2
        q = torch.empty((B, S, hv, 128), device=c.device, dtype=c.dtype)
        k = torch.empty((B, S, hv, 128), device=c.device, dtype=c.dtype)
        v = torch.empty((B, S, hv, 128), device=c.device, dtype=c.dtype)
        if N > 0:
            _gdn_unpack_conv_qkv_kernel[(triton.cdiv(N, _TILE_T), hk)](
                c, q, k, v, N, HK=hk, TILE_T=_TILE_T, num_warps=4,
            )
        ctx.hk = hk
        return q, k, v

    @staticmethod
    def backward(ctx, dq, dk, dv):
        B, S = dq.shape[0], dq.shape[1]
        N = B * S
        hk = ctx.hk
        dq_c, dk_c, dv_c = dq.contiguous(), dk.contiguous(), dv.contiguous()
        d_conv = torch.empty((B, S, hk * 512), device=dq_c.device, dtype=dq_c.dtype)
        if N > 0:
            _gdn_pack_conv_dqkv_kernel[(triton.cdiv(N, _TILE_T), hk)](
                dq_c, dk_c, dv_c, d_conv, N, HK=hk, TILE_T=_TILE_T, num_warps=4,
            )
        return d_conv, None


class _GdnGateBetaFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, mixed_ba, A_log, dt_bias, hv):
        B, S = mixed_ba.shape[0], mixed_ba.shape[1]
        N = B * S
        ba = mixed_ba.contiguous()
        g = torch.empty((B, S, hv), device=ba.device, dtype=torch.float32)
        beta = torch.empty((B, S, hv), device=ba.device, dtype=ba.dtype)
        if N > 0:
            _gdn_gate_beta_fwd_kernel[(triton.cdiv(N, 64),)](
                ba, A_log, dt_bias, g, beta, N, HV=hv, TILE_T=64, num_warps=4,
            )
        ctx.save_for_backward(ba, A_log, dt_bias, g, beta)
        ctx.hv = hv
        return g, beta

    @staticmethod
    def backward(ctx, dg, dbeta):
        ba, A_log, dt_bias, g, beta = ctx.saved_tensors
        B, S = ba.shape[0], ba.shape[1]
        N = B * S
        hv = ctx.hv
        dg_c = dg.contiguous()
        dbeta_c = dbeta.contiguous()
        d_ba = torch.empty_like(ba)
        d_a_f32 = torch.empty((N, hv), device=ba.device, dtype=torch.float32)
        d_alog_tok = torch.empty((N, hv), device=ba.device, dtype=torch.float32)
        if N > 0:
            _gdn_gate_beta_bwd_kernel[(triton.cdiv(N, 64),)](
                ba, A_log, dt_bias, g, beta,
                dg_c, dbeta_c, d_ba, d_a_f32, d_alog_tok,
                N, HV=hv, TILE_T=64, num_warps=4,
            )
        d_alog = d_alog_tok.sum(dim=0).to(A_log.dtype)
        d_dtbias = d_a_f32.sum(dim=0).to(dt_bias.dtype)
        return d_ba, d_alog, d_dtbias, None


def gdn_split_qkvz(mixed_qkvz, num_key_heads: int = 4):
    return _GdnSplitQKVZFn.apply(mixed_qkvz, num_key_heads)


def gdn_unpack_conv_qkv(conv_out, num_key_heads: int = 4):
    return _GdnUnpackConvQKVFn.apply(conv_out, num_key_heads)


def gdn_gate_beta(mixed_ba, A_log, dt_bias, num_value_heads: int = 8):
    return _GdnGateBetaFn.apply(mixed_ba, A_log, dt_bias, num_value_heads)
