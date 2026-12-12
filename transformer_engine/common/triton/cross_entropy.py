# Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# See LICENSE for license information.

"""Efficient Cross Entropy kernels written with OpenAI Triton."""

import triton
import triton.language as tl


@triton.jit
def _is_nan(x):
    """NaN test that works on Triton tensors and scalars: NaN is the only value unequal to itself."""
    return x != x  # pylint: disable=comparison-with-itself


@triton.jit
def _fold_block_argmax(x, offsets, n_cols, run_max, run_idx, run_nan):
    """Fold one block of a row into a running argmax with torch.argmax's semantics: NaN counts
    as the maximum, and the first maximum (or the first NaN) wins.

    The maximum is taken over the non-NaN values and its first index is found with one
    min-reduction, which is cheaper than tl.max(..., return_indices=True) and, unlike it, safe
    with NaN. The position of a NaN is only searched for in the first block that has one.
    run_max is kept apart from the loss's running maximum, which is unchanged."""
    is_nan = _is_nan(x)
    x_no_nan = tl.where(is_nan, float("-inf"), x)
    block_max = tl.max(x_no_nan)
    if run_nan == 0:
        block_has_nan = tl.max(is_nan.to(tl.int32)) > 0
        if block_has_nan:
            run_idx = tl.min(tl.where(is_nan, offsets, n_cols))
            run_nan = 1
        elif block_max > run_max:
            # Only a strictly larger maximum replaces an earlier one: first index wins.
            run_idx = tl.min(tl.where(x_no_nan == block_max, offsets, n_cols))
            run_max = block_max
    return run_max, run_idx, run_nan


@triton.jit
def _softmax_shift(maximum):
    # With a -inf maximum, shifting by zero gives -inf logits zero mass and preserves NaNs.
    return tl.where(maximum == float("-inf"), 0.0, maximum)


@triton.jit
def _chain_argmax_update(x, block_start, lane_max, lane_idx, LANES: tl.constexpr):
    """Fold one block into per-lane running maxima: lane c takes positions 4c .. 4c + 3 of the
    block, in-thread for the default layout, and keeps the first of its maxima with a
    strict-greater compare chain (no reduction per block). NaN never wins a compare, so rows
    with a NaN are handled by _chain_argmax_finish."""
    xa, xb = tl.split(tl.reshape(x, (LANES, 2, 2)))  # positions 4c + {0, 2}, 4c + {1, 3}
    x0, x2 = tl.split(xa)
    x1, x3 = tl.split(xb)
    base = block_start + tl.arange(0, LANES) * 4
    update = x0 > lane_max
    lane_max = tl.where(update, x0, lane_max)
    lane_idx = tl.where(update, base, lane_idx)
    update = x1 > lane_max
    lane_max = tl.where(update, x1, lane_max)
    lane_idx = tl.where(update, base + 1, lane_idx)
    update = x2 > lane_max
    lane_max = tl.where(update, x2, lane_max)
    lane_idx = tl.where(update, base + 2, lane_idx)
    update = x3 > lane_max
    lane_max = tl.where(update, x3, lane_max)
    lane_idx = tl.where(update, base + 3, lane_idx)
    return lane_max, lane_idx


@triton.jit
def _chain_argmax_finish(
    lane_max, lane_idx, sum_exp, X_ptr, X_stride, n_cols, BLOCK_SIZE: tl.constexpr
):
    """Row argmax from the per-lane maxima of _chain_argmax_update: the first position of the
    row maximum. The sum of exponentials of the softmax is NaN exactly when the row has a NaN or
    +inf; such rows are scanned again with _fold_block_argmax, which has torch.argmax's
    semantics (the first NaN wins, else the first maximum). An all -inf row has a zero sum and
    gives position 0 here, as torch.argmax does."""
    row_max = tl.max(lane_max)
    argmax = tl.min(tl.where(lane_max == row_max, lane_idx, n_cols))
    if _is_nan(sum_exp):
        argmax = 0
        argmax_max = float("-inf")
        argmax_nan = 0
        for i in range(0, n_cols, BLOCK_SIZE):
            offsets = i + tl.arange(0, BLOCK_SIZE)
            x = tl.load(X_ptr + offsets * X_stride, mask=offsets < n_cols, other=float("-inf"))
            argmax_max, argmax, argmax_nan = _fold_block_argmax(
                x.to(tl.float32), offsets, n_cols, argmax_max, argmax, argmax_nan
            )
    return argmax


@triton.jit
def cross_entropy_forward_kernel(
    X_ptr,
    X_stride_0,
    X_stride_1,
    X_stride_2,
    saved_input_ptr,
    Y_ptr,
    loss_ptr,
    stats_ptr,
    argmax_ptr,
    n_non_ignore,
    n_cols,
    n_rows_1,
    ignore_idx,
    label_smoothing: tl.constexpr,
    COUNT_NON_IGNORE: tl.constexpr,
    COPY_INPUT: tl.constexpr,
    COMPUTE_ARGMAX: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    """Compute single-rank loss/statistics and optionally preserve the input and find the
    argmax of each row (BLOCK_SIZE must be a multiple of 4)."""

    row = tl.program_id(0).to(tl.int64)
    row_0 = row // n_rows_1
    row_1 = row - row_0 * n_rows_1
    X_ptr += row_0 * X_stride_0 + row_1 * X_stride_1
    saved_input_ptr += row * n_cols

    y = tl.load(Y_ptr + row)
    if COUNT_NON_IGNORE:
        if y != ignore_idx:
            tl.atomic_add(n_non_ignore, 1)

    m = float("-inf")
    d = 0.0
    x_sum = 0.0
    LANES: tl.constexpr = BLOCK_SIZE // 4
    lane_max = tl.full([LANES], float("-inf"), tl.float32)
    lane_idx = tl.zeros([LANES], dtype=tl.int32)
    for i in range(0, n_cols, BLOCK_SIZE):
        offsets = i + tl.arange(0, BLOCK_SIZE)
        mask = offsets < n_cols
        x = tl.load(X_ptr + offsets * X_stride_2, mask=mask, other=float("-inf"))
        if COPY_INPUT:
            tl.store(saved_input_ptr + offsets, x, mask=mask)
        x = x.to(tl.float32)
        if COMPUTE_ARGMAX:
            lane_max, lane_idx = _chain_argmax_update(x, i, lane_max, lane_idx, LANES)
        block_max = tl.max(x)
        m_new = tl.maximum(m, block_max)
        shift = _softmax_shift(m_new)
        d = d * tl.exp(m - shift) + tl.sum(tl.exp(x - shift))
        m = m_new
        if label_smoothing > 0:
            x_sum += tl.sum(tl.where(mask, x, 0.0))

    tl.store(stats_ptr + row * 2, m)
    tl.store(stats_ptr + row * 2 + 1, d)
    if COMPUTE_ARGMAX:
        argmax = _chain_argmax_finish(lane_max, lane_idx, d, X_ptr, X_stride_2, n_cols, BLOCK_SIZE)
        tl.store(argmax_ptr + row, argmax.to(tl.int64))

    if y == ignore_idx:
        tl.store(loss_ptr + row, 0.0)
        return

    x_y = float("-inf")
    if y >= 0:
        if y < n_cols:
            x_y = tl.load(X_ptr + y * X_stride_2).to(tl.float32)

    loss = -(x_y - m - tl.log(d))
    if label_smoothing > 0:
        eps = label_smoothing / n_cols
        smooth_loss = -eps * x_sum + label_smoothing * (m + tl.log(d))
        loss = loss * (1 - label_smoothing) + smooth_loss
    tl.store(loss_ptr + row, loss)


@triton.jit
def cross_entropy_tp_pre_kernel(
    X_ptr,
    X_stride_0,
    X_stride_1,
    X_stride_2,
    saved_input_ptr,
    Y_ptr,
    local_data_ptr,
    n_non_ignore,
    rank,
    n_cols,
    n_rows_1,
    ignore_idx,
    COUNT_NON_IGNORE: tl.constexpr,
    COMPUTE_X_SUM: tl.constexpr,
    COPY_INPUT: tl.constexpr,
    COMPUTE_ARGMAX: tl.constexpr,
    LOCAL_DATA_SIZE: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    """Compute the local statistics needed by tensor-parallel cross entropy."""

    row = tl.program_id(0).to(tl.int64)
    row_0 = row // n_rows_1
    row_1 = row - row_0 * n_rows_1
    X_ptr += row_0 * X_stride_0 + row_1 * X_stride_1
    saved_input_ptr += row * n_cols

    y = tl.load(Y_ptr + row)
    if COUNT_NON_IGNORE:
        if y != ignore_idx:
            tl.atomic_add(n_non_ignore, 1)

    vocab_start = rank * n_cols
    x_y = float("-inf")
    if y >= vocab_start:
        if y < vocab_start + n_cols:
            x_y = tl.load(X_ptr + (y - vocab_start) * X_stride_2).to(tl.float32)

    m = float("-inf")
    d = 0.0
    x_sum = 0.0
    argmax = 0
    argmax_max = float("-inf")
    argmax_nan = 0
    for i in range(0, n_cols, BLOCK_SIZE):
        offsets = i + tl.arange(0, BLOCK_SIZE)
        mask = offsets < n_cols
        x = tl.load(X_ptr + offsets * X_stride_2, mask=mask, other=float("-inf"))
        if COPY_INPUT:
            tl.store(saved_input_ptr + offsets, x, mask=mask)
        x = x.to(tl.float32)
        if COMPUTE_ARGMAX:
            argmax_max, argmax, argmax_nan = _fold_block_argmax(
                x, offsets, n_cols, argmax_max, argmax, argmax_nan
            )
        block_max = tl.max(x)
        m_new = tl.maximum(m, block_max)
        shift = _softmax_shift(m_new)
        d = d * tl.exp(m - shift) + tl.sum(tl.exp(x - shift))
        m = m_new
        if COMPUTE_X_SUM:
            x_sum += tl.sum(tl.where(mask, x, 0.0))

    local_data_ptr += row * LOCAL_DATA_SIZE
    tl.store(local_data_ptr, m)
    tl.store(local_data_ptr + 1, d)
    tl.store(local_data_ptr + 2, x_y)
    if COMPUTE_X_SUM:
        tl.store(local_data_ptr + 3, x_sum)
    if COMPUTE_ARGMAX:
        # The local index travels with the FP32 statistics as raw bits, followed by the local
        # maximum it belongs to, NaN if the shard holds a NaN.
        tl.store(local_data_ptr + 4, argmax.to(tl.float32, bitcast=True))
        tl.store(local_data_ptr + 5, tl.where(argmax_nan != 0, float("nan"), argmax_max))


@triton.jit
def cross_entropy_tp_post_kernel(
    gathered_data_ptr,
    Y_ptr,
    loss_ptr,
    stats_ptr,
    argmax_ptr,
    world_size,
    n_rows,
    n_cols,
    ignore_idx,
    label_smoothing: tl.constexpr,
    COMPUTE_ARGMAX: tl.constexpr,
    LOCAL_DATA_SIZE: tl.constexpr,
):
    """Combine tensor-parallel statistics and compute loss/global statistics."""

    row = tl.program_id(0).to(tl.int64)
    data_ptr = gathered_data_ptr + row * LOCAL_DATA_SIZE
    m = tl.load(data_ptr)
    d = tl.load(data_ptr + 1)
    x_y = tl.load(data_ptr + 2)
    x_sum = 0.0
    if label_smoothing > 0:
        x_sum = tl.load(data_ptr + 3)
    argmax = 0
    argmax_max = 0.0
    if COMPUTE_ARGMAX:
        argmax = tl.load(data_ptr + 4).to(tl.int32, bitcast=True).to(tl.int64)
        argmax_max = tl.load(data_ptr + 5)

    for rank_idx in range(1, world_size):
        rank_data_ptr = data_ptr + rank_idx * n_rows * LOCAL_DATA_SIZE
        m_new = tl.load(rank_data_ptr)
        d_new = tl.load(rank_data_ptr + 1)
        if COMPUTE_ARGMAX:
            # Ranks hold consecutive vocabulary shards, so the first rank with the largest
            # maximum (or with a NaN, which counts as the maximum) holds the global argmax.
            rank_argmax_max = tl.load(rank_data_ptr + 5)
            if not _is_nan(argmax_max):
                if _is_nan(rank_argmax_max) or (rank_argmax_max > argmax_max):
                    local_argmax = tl.load(rank_data_ptr + 4).to(tl.int32, bitcast=True)
                    argmax = rank_idx.to(tl.int64) * n_cols + local_argmax.to(tl.int64)
                    argmax_max = rank_argmax_max
        global_m = tl.maximum(m, m_new)
        shift = _softmax_shift(global_m)
        d = d * tl.exp(m - shift) + d_new * tl.exp(m_new - shift)
        m = global_m
        x_y = tl.maximum(x_y, tl.load(rank_data_ptr + 2))
        if label_smoothing > 0:
            x_sum += tl.load(rank_data_ptr + 3)

    tl.store(stats_ptr + row * 2, m)
    tl.store(stats_ptr + row * 2 + 1, d)
    if COMPUTE_ARGMAX:
        tl.store(argmax_ptr + row, argmax)

    y = tl.load(Y_ptr + row)
    if y == ignore_idx:
        tl.store(loss_ptr + row, 0.0)
        return

    loss = -(x_y - m - tl.log(d))
    if label_smoothing > 0:
        vocab_size = n_cols * world_size
        eps = label_smoothing / vocab_size
        smooth_loss = -eps * x_sum + label_smoothing * (m + tl.log(d))
        loss = loss * (1 - label_smoothing) + smooth_loss
    tl.store(loss_ptr + row, loss)


@triton.jit
def _cross_entropy_grad(x, m, d_rcp, eps, is_target, grad_output, label_smoothing: tl.constexpr):
    """FP32 derivative of the loss with respect to the logits x, given the row's maximum m and
    the correctly rounded reciprocal d_rcp of its sum of exponentials. Both backward kernels
    call it. Keep the explicit FMA: the compiler could fuse a separate multiply and add in one
    kernel but not the other, and the kernels would then round the derivative differently."""
    grad = tl.fma(tl.exp(x - m), d_rcp, -eps)
    grad -= tl.where(is_target, 1 - label_smoothing, 0.0)
    return grad * grad_output


@triton.jit
def cross_entropy_backward_kernel(
    saved_input_ptr,
    Y_ptr,
    stats_ptr,
    n_non_ignore_ptr,
    grad_output_ptr,
    grad_output_stride,
    rank,
    world_size,
    n_cols,
    ignore_idx,
    reduce_loss: tl.constexpr,
    label_smoothing: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    """Reconstruct the FP32 derivative and store it in the saved input buffer."""

    row = tl.program_id(0).to(tl.int64)
    saved_input_ptr += row * n_cols
    y = tl.load(Y_ptr + row)

    if y == ignore_idx:
        for i in range(0, n_cols, BLOCK_SIZE):
            offsets = i + tl.arange(0, BLOCK_SIZE)
            tl.store(saved_input_ptr + offsets, 0.0, mask=offsets < n_cols)
        return

    m = tl.load(stats_ptr + row * 2)
    d_rcp = tl.math.div_rn(1.0, tl.load(stats_ptr + row * 2 + 1))
    grad_output = tl.load(grad_output_ptr + row * grad_output_stride).to(tl.float32)
    if reduce_loss:
        grad_output /= tl.load(n_non_ignore_ptr)

    eps = label_smoothing / (n_cols * world_size)
    vocab_start = rank * n_cols
    target_col = y - vocab_start
    target_is_local = (y >= vocab_start) & (y < vocab_start + n_cols)

    for i in range(0, n_cols, BLOCK_SIZE):
        offsets = i + tl.arange(0, BLOCK_SIZE)
        mask = offsets < n_cols
        x = tl.load(saved_input_ptr + offsets, mask=mask, other=float("-inf")).to(tl.float32)
        is_target = target_is_local & (offsets == target_col)
        grad = _cross_entropy_grad(x, m, d_rcp, eps, is_target, grad_output, label_smoothing)
        tl.store(saved_input_ptr + offsets, grad, mask=mask)


@triton.jit
def _mxfp8_scale_exponent(amax, MAX_NORM_RCP: tl.constexpr):
    """E8M0 block scale of TE's MXFP8 cast: amax * (1 / max_norm) in FP32, rounded up to a power
    of two. Finite gradients give the bytes of TE's cast; non-finite ones are not special-cased."""
    val = amax * MAX_NORM_RCP
    bits = val.to(tl.int32, bitcast=True)
    exponent = (bits >> 23) & 0xFF
    mantissa = bits & 0x7FFFFF
    round_up = (mantissa > 0) & (exponent != 0xFE) & ~((exponent == 0) & (mantissa <= 0x400000))
    return tl.where(round_up, exponent + 1, exponent)


@triton.jit
def _mxfp8_scale_reciprocal(exponent):
    """2^-(exponent - 127) as FP32, as TE's exp2f_rcp<float> for finite scales."""
    bits = tl.where(exponent == 254, 0x00400000, (254 - exponent) << 23)
    return bits.to(tl.float32, bitcast=True)


@triton.jit
def _scale_offset(row, col, n_cols, SWIZZLED: tl.constexpr):
    """Offset of the scale at (row, col) of a scale matrix with n_cols columns: row-major, or
    swizzled for the GEMM into 128x4 tiles. Swizzled tiles are ordered row-major, and row i,
    column j of a tile is at byte (i % 32) * 16 + (i // 32) * 4 + j of its 512 bytes."""
    if SWIZZLED:
        tile = (row // 128) * (n_cols // 4) + col // 4
        offset = tile * 512 + (row % 32) * 16 + (row % 128) // 32 * 4 + col % 4
    else:
        offset = row * n_cols + col
    return offset


@triton.jit
def cross_entropy_backward_mxfp8_kernel(
    saved_input_ptr,
    Y_ptr,
    stats_ptr,
    n_non_ignore_ptr,
    grad_output_ptr,
    grad_output_stride,
    rowwise_data_ptr,
    rowwise_scale_ptr,
    rowwise_scale_cols,
    columnwise_data_ptr,
    columnwise_scale_ptr,
    columnwise_scale_rows,
    columnwise_scale_cols,
    rank,
    world_size,
    n_cols,
    ignore_idx,
    reduce_loss: tl.constexpr,
    label_smoothing: tl.constexpr,
    ROWWISE: tl.constexpr,
    COLUMNWISE: tl.constexpr,
    FP8_E5M2: tl.constexpr,
    SWIZZLED_SCALES: tl.constexpr,
    BLOCK_COLS: tl.constexpr,
):
    """Derivative of a 32-row x BLOCK_COLS tile of this rank's vocabulary shard, written as
    MXFP8.

    The derivative is computed by _cross_entropy_grad, as in cross_entropy_backward_kernel, and
    rounded to the input dtype (BF16), then quantized as TE's MXFP8 cast quantizes it: row-wise
    with 1x32 blocks along the vocabulary and column-wise with 32x1 blocks along the tokens. With
    SWIZZLED_SCALES, the scales are written in the GEMM-swizzled layout, where column-wise
    scales are swizzled as their transpose."""
    pid_r = tl.program_id(0)
    pid_c = tl.program_id(1)
    rows = (pid_r * 32 + tl.arange(0, 32)).to(tl.int64)
    cols = pid_c * BLOCK_COLS + tl.arange(0, BLOCK_COLS)
    offsets = rows[:, None] * n_cols + cols[None, :]

    y = tl.load(Y_ptr + rows)
    m = tl.load(stats_ptr + rows * 2)
    d_rcp = tl.math.div_rn(1.0, tl.load(stats_ptr + rows * 2 + 1))
    grad_output = tl.load(grad_output_ptr + rows * grad_output_stride).to(tl.float32)
    if reduce_loss:
        grad_output = grad_output / tl.load(n_non_ignore_ptr)

    eps = label_smoothing / (n_cols * world_size)
    # Local column of the target; outside [0, n_cols) if another rank holds it.
    target_col = y - rank * n_cols
    x = tl.load(saved_input_ptr + offsets).to(tl.float32)
    is_target = cols[None, :] == target_col[:, None]
    grad = _cross_entropy_grad(
        x, m[:, None], d_rcp[:, None], eps, is_target, grad_output[:, None], label_smoothing
    )
    grad = tl.where((y == ignore_idx)[:, None], 0.0, grad)
    grad = grad.to(saved_input_ptr.dtype.element_ty).to(tl.float32)
    grad_abs = tl.abs(grad)

    if FP8_E5M2:
        MAX_NORM_RCP: tl.constexpr = 1.0 / 57344.0
    else:
        MAX_NORM_RCP: tl.constexpr = 1.0 / 448.0

    if ROWWISE:
        N_BLOCKS: tl.constexpr = BLOCK_COLS // 32
        amax = tl.max(tl.reshape(grad_abs, (32, N_BLOCKS, 32)), axis=2)
        exponent = _mxfp8_scale_exponent(amax, MAX_NORM_RCP)
        scaled = tl.reshape(
            tl.reshape(grad, (32, N_BLOCKS, 32)) * _mxfp8_scale_reciprocal(exponent)[:, :, None],
            (32, BLOCK_COLS),
        )
        if FP8_E5M2:
            data = scaled.to(tl.float8e5)
        else:
            data = scaled.to(tl.float8e4nv)
        tl.store(rowwise_data_ptr + offsets, data.to(tl.uint8, bitcast=True))
        scale_cols = pid_c * N_BLOCKS + tl.arange(0, N_BLOCKS)
        scale_offsets = _scale_offset(
            rows[:, None], scale_cols[None, :], rowwise_scale_cols, SWIZZLED_SCALES
        )
        tl.store(rowwise_scale_ptr + scale_offsets, exponent.to(tl.uint8))

    if COLUMNWISE:
        exponent = _mxfp8_scale_exponent(tl.max(grad_abs, axis=0), MAX_NORM_RCP)
        scaled = grad * _mxfp8_scale_reciprocal(exponent)[None, :]
        if FP8_E5M2:
            data = scaled.to(tl.float8e5)
        else:
            data = scaled.to(tl.float8e4nv)
        tl.store(columnwise_data_ptr + offsets, data.to(tl.uint8, bitcast=True))
        # Scale row pid_r (one 32-token block), one scale per column
        if SWIZZLED_SCALES:
            scale_offsets = _scale_offset(
                cols.to(tl.int64), pid_r.to(tl.int64), columnwise_scale_rows, True
            )
        else:
            scale_offsets = _scale_offset(
                pid_r.to(tl.int64), cols.to(tl.int64), columnwise_scale_cols, False
            )
        tl.store(columnwise_scale_ptr + scale_offsets, exponent.to(tl.uint8))
