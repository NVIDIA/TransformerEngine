..
    Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.

    See LICENSE for license information.

.. _moe-overview:

Mixture of Experts
===================================

.. warning::

    MoE feature availability depends on the GPU, framework, Transformer Engine
    and dependency versions, and precision recipe. Not every operation or
    optimization works in every configuration. This guide explains the building
    blocks; consult the :doc:`PyTorch API reference </api/pytorch>` and
    :doc:`JAX API reference </api/jax>` for compatibility and input requirements.

    The integrated JAX MoE layer currently requires multiple GPUs (at least
    two). A single-GPU JAX MoE example is not available through the public API.

Introduction
------------

A Mixture of Experts (MoE) layer replaces a dense feed-forward network with a set
of expert networks and a router that sends each token to one or more experts.
A token passes through the layer in the following stages:

#. The **router** scores the experts for each token and selects the top-k of
   them.
#. **Token dispatch** gathers the tokens into expert-contiguous order.
#. The **grouped MLP** (the experts) runs a single batched computation over all
   expert blocks.
#. **Token combine** scatters the expert outputs back into the original token
   order, merging the contributions when a token was sent to more than one
   expert.

With expert parallelism the experts are sharded across ranks, and an
**all-to-all dispatch** and **all-to-all combine** take the place of token
dispatch and token combine: the dispatch takes the router output directly and
delivers each rank's tokens already grouped by local expert, and the combine
returns the outputs to the source rank in the original token order.

.. raw:: html
   :file: img/moe_layer_ep.svg

*Figure 1. The stages of an MoE layer on a single device and with expert
parallelism.*

Transformer Engine provides a building block for each stage. They are exposed as
standalone functions, so they can be assembled into a complete MoE layer or
dropped into an existing implementation one piece at a time:

* :ref:`Router <moe-router>`: fused score function and top-k selection, and a
  fused :ref:`load-balancing loss <moe-load-balancing>`.
* :ref:`Token permutation <moe-token-permutation>`: token dispatch and combine
  kernels that move tokens between their original order and the
  expert-contiguous layout.
* :ref:`Grouped GEMM <moe-grouped-gemm>`: the expert linear layers as one call
  over expert-contiguous blocks; the :ref:`grouped MLP <moe-grouped-mlp>` fuses
  activation and supported quantization steps into the expert GEMMs.
* :ref:`Expert parallelism <moe-expert-parallelism>`: all-to-all dispatch and
  combine for experts sharded across devices.

The :ref:`single-device example <moe-putting-it-together>` wires the blocks
into a complete MoE layer; :ref:`Expert parallelism <moe-expert-parallelism>`
covers the sharded case.

.. _moe-router:

Router
------

The router decides which experts each token is sent to. It applies a score
function to the gating logits, selects the top-k experts per token, and produces
the two tensors that drive the rest of the layer:

* ``routing_map`` - by default, a ``[num_tokens, num_experts]`` mask marking
  the selected experts. Token dispatch uses it to lay the tokens out by expert.
* ``probs`` - the routing weight of each selected expert. Token combine uses
  these as merging weights when a token was routed to more than one expert.

In PyTorch, passing a preallocated ``topk_indices`` buffer of shape
``[num_tokens, topk]`` to ``fused_topk_with_score_function`` selects a compact
list of expert indices instead. The buffer must be a contiguous CUDA tensor on
the same device as ``logits``, with dtype ``torch.int16``, ``torch.int32`` or
``torch.int64``. For example:

.. code-block:: python

   topk_indices = torch.empty(
       (num_tokens, topk), dtype=torch.int32, device=logits.device
   )

Pass this buffer as ``topk_indices=topk_indices`` and leave
``routing_map_format`` at its default value. The function fills the buffer and
returns it as its second output without materializing the routing mask. The
``probs`` output still has shape ``[num_tokens, num_experts]``. The JAX router
does not currently expose this index-output option. Both frontends also support
a bit-packed mask through ``routing_map_format="bitmap_u8"``. The examples and
figure below use the default mask format.

``fused_topk_with_score_function`` runs the score function and the top-k
selection in a single differentiable kernel. All internal math runs in FP32,
regardless of the logits dtype.

.. raw:: html
   :file: img/moe_router.svg

*Figure 2. The router scores the experts for each token and keeps the top-k.
The selected entries populate* ``routing_map`` *(a 0/1 mask) and* ``probs`` *(the
routing weights); all other entries are zero.*

Options:

* **Score function:** softmax, sigmoid or sqrtsoftplus. With softmax, ``use_pre_softmax``
  selects whether the softmax is applied before or after the top-k.
* **Grouped routing:** the experts are split into ``num_groups`` equal groups.
  Each group is scored by the sum of its best expert scores, the top
  ``group_topk`` groups are kept, and the top-k experts are chosen only from
  those groups.
* **Expert bias:** ``expert_bias`` is added to the scores before the top-k
  selection (see :ref:`Load balancing <moe-load-balancing>`).
* **Scaling:** ``scaling_factor`` rescales the returned probabilities.

.. tabs::

   .. tab:: PyTorch

      .. literalinclude:: router_pytorch.py
         :language: python
         :start-after: # START_ROUTER_PYTORCH
         :end-before: # END_ROUTER_PYTORCH

   .. tab:: JAX

      .. literalinclude:: router_jax.py
         :language: python
         :start-after: # START_ROUTER_JAX
         :end-before: # END_ROUTER_JAX

.. _moe-load-balancing:

Load balancing
~~~~~~~~~~~~~~

``fused_moe_aux_loss`` computes the auxiliary load-balancing loss that penalizes
uneven token counts across experts. It takes the per-expert token counts and the
*dense* routing scores (one value per expert, not only the selected top-k), so
the loss has a gradient with respect to every expert's logit. The dense scores
are returned by the router functions shown below; add the scaled loss to the
training loss.

Count tokens from the original router's ``routing_map``. The auxiliary-score
helpers ignore expert bias and grouped routing, so their returned maps can
select different experts. Use the same score function for routing and the
auxiliary scores.

``expert_bias`` balances the load without an extra loss term:

* with sigmoid or sqrtsoftplus it is added to the scores only for the top-k
  selection, so it changes which experts are picked but not the returned
  routing weights;
* update it between steps: lower it for overloaded experts, raise it for
  under-used ones.

.. tabs::

   .. tab:: PyTorch

      .. literalinclude:: router_pytorch.py
         :language: python
         :start-after: # START_ROUTER_AUX_PYTORCH
         :end-before: # END_ROUTER_AUX_PYTORCH

   .. tab:: JAX

      .. literalinclude:: router_jax.py
         :language: python
         :start-after: # START_ROUTER_AUX_JAX
         :end-before: # END_ROUTER_AUX_JAX

.. _moe-token-permutation:

Token permutation
-----------------

Token dispatch moves the tokens into the expert-contiguous layout expected by
the grouped GEMM, and token combine moves the expert outputs back.

* The PyTorch kernels shown below are differentiable.
* The PyTorch snippets below use the mask-map routing variant. Other variants
  (for example index-map routing) follow the same pattern, see the
  :doc:`PyTorch API reference </api/pytorch>`.

Token dispatch
~~~~~~~~~~~~~~

Token dispatch takes the token tensor and a routing map describing each
token's destination experts, and returns a permuted token buffer in which all
rows assigned to the same expert are stored contiguously. This is the layout the
grouped GEMM consumes, together with the per-expert token counts.

.. raw:: html
   :file: img/moe_permute.svg

*Figure 3. Token dispatch consumes the input token tensor together with the
routing map and produces an expert-contiguous token tensor; rows assigned to the
same expert are stored back-to-back.*

A typical call looks like:

.. tabs::

   .. tab:: PyTorch

      .. literalinclude:: moe_permute_pytorch.py
         :language: python
         :start-after: # START_MOE_PERMUTE_PYTORCH
         :end-before: # END_MOE_PERMUTE_PYTORCH

   .. tab:: JAX

      Standalone token permutation is currently unavailable through the public
      Transformer Engine JAX API.

The PyTorch call returns the permuted token buffer of shape
``[num_out_tokens, hidden_size]`` together with a ``row_id_map`` that token
combine uses to restore the original token order after the experts have run.

Token combine
~~~~~~~~~~~~~

Token combine is the inverse operation: it takes the expert-contiguous output
of the grouped GEMM and the ``row_id_map`` returned by token dispatch, and
returns a tensor of shape ``[num_tokens, hidden_size]`` with the rows written
back into the original token order.

Pass the routing weights as ``merging_probs``; the kernel then computes the
weighted sum of the per-expert contributions in the same fused pass. Without
them the contributions are summed unweighted. They may be omitted for top-1
only when the router guarantees that every selected weight is one, for example
post-top-k softmax with ``scaling_factor=1``. Pre-softmax, sigmoid,
sqrtsoftplus, or an additional scaling factor can produce non-unit top-1
weights that must still be applied.

.. raw:: html
   :file: img/moe_unpermute.svg

*Figure 4. Token combine reads the expert-contiguous output tensor and the*
``row_id_map``\ *, and writes each row back to its original token slot. With*
``merging_probs``\ *, contributions from multiple experts to the same token are
combined in the same fused kernel.*

A typical call looks like:

.. tabs::

   .. tab:: PyTorch

      .. literalinclude:: moe_unpermute_pytorch.py
         :language: python
         :start-after: # START_MOE_UNPERMUTE_PYTORCH
         :end-before: # END_MOE_UNPERMUTE_PYTORCH

   .. tab:: JAX

      Standalone token unpermutation is currently unavailable through the public
      Transformer Engine JAX API.

Token probabilities
~~~~~~~~~~~~~~~~~~~

The routing weights must be applied exactly once:

* **In token combine.** Pass the original routing weights as ``merging_probs``,
  as in the examples above.
* **Before token combine.** Pass the weights to token dispatch as ``probs`` to
  receive them in expert-contiguous order, multiply the completed expert
  outputs by the permuted weights, and call token combine without
  ``merging_probs``. An implementation may instead fold the weights into a
  mathematically equivalent point, such as immediately before the expert's
  final bias-free linear layer.

Token dispatch only permutes ``probs``; it does not apply them. In particular,
scaling the input to a nonlinear expert is not equivalent to weighting that
expert's output.

Padding and alignment
~~~~~~~~~~~~~~~~~~~~~

Grouped GEMM backends require or prefer each expert's token block to start at
an aligned offset (for example, a multiple of 128 rows). Token dispatch can pad
each block up to a multiple of ``align_size`` in the same kernel.

.. raw:: html
   :file: img/moe_padding.svg

*Figure 5. Each expert's block is rounded up to a multiple of* ``align_size``\ *.
The per-expert padding offsets are returned so that token combine can drop the
padding again.*

The padded dispatch returns the padded token buffer, the aligned per-expert
token counts to pass to the grouped GEMM, and the per-expert ``pad_offsets``
that token combine needs to remove the padding.

.. tabs::

   .. tab:: PyTorch

      .. literalinclude:: moe_permute_pad_pytorch.py
         :language: python
         :start-after: # START_MOE_PERMUTE_PAD_PYTORCH
         :end-before: # END_MOE_PERMUTE_PAD_PYTORCH

   .. tab:: JAX

      Standalone token permutation with padding is currently unavailable through
      the public Transformer Engine JAX API.

Reordering expert chunks
~~~~~~~~~~~~~~~~~~~~~~~~

``sort_chunks_by_index`` reorders whole blocks of rows:

* the input ``[num_tokens, hidden_size]`` is split along the first dimension
  into chunks of the given ``split_sizes``;
* the chunks are concatenated again in the order given by ``sorted_indices``:
  output chunk ``i`` is input chunk ``sorted_indices[i]``, rows inside a chunk
  keep their order;
* the operation is differentiable, and a ``_with_probs`` variant moves a
  per-row probability tensor along with the rows.

The typical use is expert parallelism over a generic all-to-all, where the
received buffer is ordered by source rank and then by expert, while the grouped
GEMM needs all rows of one expert together. With two source ranks and two local
experts:

* received chunks: ``(rank 0, E4)``, ``(rank 0, E5)``, ``(rank 1, E4)``,
  ``(rank 1, E5)``;
* ``sorted_indices = [0, 2, 1, 3]`` regroups them into ``E4, E4, E5, E5`` for
  the grouped GEMM;
* after the experts have run, the inverse permutation restores the rank-major
  order for the combine all-to-all.

.. _moe-grouped-gemm:

Grouped GEMM
------------

The grouped GEMM applies the per-expert linear layers in one call, replacing a
loop of one ``Linear`` call per expert and producing the same outputs.

Let ``G`` be the number of experts. For expert ``i``, ``X_i`` is the routed
token block, ``W_i`` is the expert weight, and ``b_i`` is the optional bias:

.. math::

   Y_i = X_i W_i^T + b_i,\quad i = 0, \ldots, G - 1

The full layer output is the concatenation of all expert outputs:

.. math::

   Y = \mathrm{concat}(Y_0, Y_1, \ldots, Y_{G-1})

The number of token rows belonging to each expert is passed as a per-expert
token-count argument.

.. raw:: html
   :file: img/grouped_linear.svg

*Figure 6. Both paths produce the same outputs from the same inputs. The
baseline launches one* ``Linear`` *per expert; the grouped GEMM replaces the
loop with one call.*

Grouped GEMMs can use :doc:`low-precision training recipes
</features/low_precision_training/index>`: the inputs are quantized per expert
and the expert GEMMs run in the recipe's precision.

The computation can be implemented in two ways:

* **Per-expert GEMMs.** The input is split by expert and each expert's matrix
  multiplication is launched separately.
* **Single grouped GEMM.** The experts run in one grouped operation. Keeping
  token counts on the device avoids a host synchronization and helps with
  CUDA graph capture.

The snippets assume the tokens have already been permuted into
expert-contiguous order.

.. tabs::

   .. tab:: PyTorch

      .. literalinclude:: grouped_linear_pytorch.py
         :language: python
         :start-after: # START_GROUPED_LINEAR_PYTORCH
         :end-before: # END_GROUPED_LINEAR_PYTORCH

   .. tab:: JAX

      .. literalinclude:: grouped_linear_jax.py
         :language: python
         :start-after: # START_GROUPED_LINEAR_JAX
         :end-before: # END_GROUPED_LINEAR_JAX

      With MXFP8, pad each expert's token block to a multiple of 128 rows and
      pass the padded counts in ``group_sizes``. Aligning only the total token
      buffer is insufficient. The high-level JAX ``moe`` API handles this
      per-expert padding during dispatch.

.. _moe-grouped-mlp:

Grouped MLP
-----------

An expert MLP is two grouped GEMMs with an activation between them. Transformer
Engine can fuse the activation and quantization into the expert GEMMs. In the
fused path illustrated below, FC1 includes the activation and FC2 runs as a
separate grouped GEMM, reading the intermediate tensor from device memory.

.. raw:: html
   :file: img/moe_grouped_mlp.svg

*Figure 7. The operation fuser replaces the two grouped GEMMs and the activation
between them with one grouped-MLP operation that launches separate FC1 and FC2
kernels.*

The fusion is applied by the :doc:`operation fuser </examples/op_fuser/op_fuser>`:
a grouped linear, a scaled GLU (or SReLU) activation and another grouped linear
in sequence are replaced with one fused grouped-MLP operation.
Fusion requires compatible layer dimensions, activation layout, and precision
recipe.

Fusion eligibility may change between releases; this guide summarizes the
requirements, while the implementation contains the current checks. For example,
see the `fusion eligibility checks in Transformer Engine v2.19
<https://github.com/NVIDIA/TransformerEngine/blob/5e52befd5262c06289106338c308079d6adb391f/transformer_engine/pytorch/ops/fused/grouped_mlp.py#L789-L868>`_.

SwiGLU fusion supports two layouts for the gate and up features:

* With ``glu_interleave_size=None``, gate features precede up features as
  usual. FC1 weights and biases can be split ``[gate | up]`` and loaded without
  interleaving.
* With ``glu_interleave_size=32``, gate and up features alternate in blocks of
  32, as do the FC1 weights and biases. To load an uninterleaved checkpoint,
  convert each expert's FC1 weight and bias with
  ``te.interleave_glu_tensor(tensor, 32)`` and apply the same conversion to
  corresponding optimizer state.

The activation setting must match the FC1 parameter layout. Changing the setting
does not convert an existing checkpoint: the training framework must keep model
parameters and optimizer state consistent when switching layouts.

FC1 can fuse GEMM with SwiGLU; MXFP8 also fuses quantization. Depending on the
recipe, NVFP4 can additionally fuse a randomized Hadamard transform (RHT) with
amax computation or quantization. Both GLU layouts support these fusions.
For non-distributed parameters, BF16 and MXFP8 support separate per-expert
weights or a single grouped weight; NVFP4 requires separate per-expert weights.

``ScaledClampedQGeGLU`` uses the interleaved layout. For ``ScaledSReLU``, FC1
produces ``ffn_hidden_size`` features, without the GLU's doubled width.

``ScaledSwiGLU`` multiplies the activation output by the routing weights before
FC2. To weight the entire expert output, FC2 must also scale its bias:

.. math::

   p\,(h W_2 + b_2) = (p\,h) W_2 + p\,b_2,

where :math:`h` is the activation output and :math:`p` is the routing weight.
Set ``scale_bias=True`` on FC2 and pass the same routing weights to both the
activation and FC2. With ``bias=False`` on FC2, bias scaling is unnecessary.

For grouped MLP fusion, set ``split_alignment=256`` on both ``GroupedLinear``
operations. Pad each expert's input token block to a multiple of 256 and pass
the corresponding padded counts as ``m_splits`` to both operations. For example,
``moe_permute_and_pad_with_probs`` with ``align_size=256`` produces the padded
input and counts; setting ``split_alignment`` alone does not pad them.

.. tabs::

   .. tab:: PyTorch

      .. literalinclude:: grouped_mlp_pytorch.py
         :language: python
         :start-after: # START_GROUPED_MLP_PYTORCH
         :end-before: # END_GROUPED_MLP_PYTORCH

The arguments after ``padded`` are consumed in operation order: FC1 takes the
padded per-expert token counts, the activation takes the routing weights, and
FC2 takes the counts and the same weights for its bias. ``expert_out`` is already
weighted; the subsequent combine must not apply the routing weights again.

The uninterleaved fused path requires an FFN dimension divisible by 128. With
a compatible cuDNN Frontend installation, it supports BF16, MXFP8 with E8M0
scales, and NVFP4 with E4M3 scales on SM100, SM103, and SM107; NVFP4 with UE5M3
scales is additionally supported on SM107. The standard TE hardware and library
requirements for each recipe still apply. TE selects available fusions
automatically and otherwise uses separate operations, without changing the
recipe's second-level scaling settings. Deterministic block-scaled fusion on
SM107 is not supported. Custom recipes must explicitly opt in to grouped MLP
fusion and provide compatible quantizers.

.. _moe-putting-it-together:

Example: MoE layer on a single device
-------------------------------------

The runnable PyTorch example below wires the blocks together for top-k routing
on a single supported NVIDIA GPU: route, dispatch, run the experts, combine.
To keep the example short, each expert is represented by one grouped linear
layer; a full expert MLP uses the same routing around two grouped linear layers
and an activation.

.. tabs::

   .. tab:: PyTorch

      .. literalinclude:: moe_layer_pytorch.py
         :language: python
         :start-after: # START_MOE_LAYER_PYTORCH
         :end-before: # END_MOE_LAYER_PYTORCH

   .. tab:: JAX

      The integrated JAX MoE layer currently requires at least two GPUs.
      Standalone token permutation and unpermutation are not exposed through
      the public JAX API, so a single-GPU example is currently unavailable. See
      :ref:`Expert parallelism <moe-expert-parallelism>`.

The example uses dropless routing (``num_out_tokens = num_tokens * top_k``), so
the dispatch buffer is sized statically rather than from a device-to-host sync.
Every stage is differentiable, so the assembled layer trains end to end.

.. _moe-expert-parallelism:

Expert parallelism
------------------

With expert parallelism (EP) the experts are sharded across ranks: every rank
keeps its own shard of the tokens and holds only a slice of the experts.

.. raw:: html
   :file: img/moe_expert_placement.svg

*Figure 8. Expert placement: each rank holds its token shard and a subset of the
experts. Tokens t1, t3 and t5 are routed to experts on the other rank.*

A token routed to an expert on another rank has to travel there and back. Two
all-to-all collectives wrap the local expert computation:

* **Dispatch** sends each token to the rank that owns its expert. It takes the
  router output (expert indices and weights) directly and delivers a receive
  buffer grouped by local expert.
* The local grouped GEMM runs on the receive buffer.
* **Combine** returns the results to the source rank and writes them back in the
  original token order.

No separate token dispatch or token combine is needed. Shared experts, which
every token passes through, are not part of the dispatch: they run as a regular
dense MLP on the local tokens on every rank.

.. raw:: html
   :file: img/moe_expert_parallel.svg

*Figure 9. Dispatch routes each token to the rank owning its expert, the local
experts run on the receive buffer, and combine returns the outputs to the source
rank.*

Transformer Engine provides dispatch and combine as ready, differentiable
operations built on the NCCL EP library (``libnccl_ep``, loaded at runtime), so
an MoE layer with expert parallelism is just router, dispatch, local experts and
combine.

**Communication and permutation in one step**

Over a generic all-to-all the tokens have to be permuted twice: sorted by
destination rank before the collective and regrouped by expert after it. The
NCCL EP kernels fold both permutations into the transfer:

* dispatch computes the destination slot of every token from the top-k indices
  and writes it there directly, so no permutation kernel runs before or after
  the communication;
* combine does the inverse in one pass: it returns each expert output to its
  source rank and sums it into the original token position.

.. raw:: html
   :file: img/moe_ep_one_step.svg

*Figure 10. Dispatch over a generic all-to-all needs a permutation on each side;
the NCCL EP dispatch writes every token straight into its expert slot.*

**Receive buffer**

The number of tokens a rank receives depends on the routing. Local expert
blocks are packed consecutively, with
each block optionally padded to the configured alignment. Their offsets are
the cumulative per-expert counts; any remaining capacity forms an unused tail.

* **Fixed capacity**, ``recv_capacity_per_rank`` (an integer): the total buffer
  size is fixed, while the expert block sizes and offsets depend on the routing.

  * Sizing needs no host synchronization, allowing CUDA graph capture when
    the expert operations also support it. The low-level zero-copy EP path
    additionally requires persistent caller-owned receive and gradient buffers.
  * Without per-expert padding, ``ep_size * max_tokens_per_rank * top_k`` is a
    dropless upper bound. With alignment enabled, capacity must also include
    padding for every local expert. For example, counts of 129 and 127 need
    384 rows at alignment 128, even though only 256 tokens arrive. JAX provides
    ``get_moe_recv_capacity_per_rank`` to compute an aligned bound.
  * With balanced routing, a rank receives about
    ``max_tokens_per_rank * top_k`` assignments. A smaller capacity based on
    this estimate saves memory but can overflow; include alignment padding
    when sizing it.
  * On overflow the dispatch fails with a device-side error. With
    ``drop_on_overflow=True`` it instead drops the tokens that do not fit; they
    are not sent, so their experts contribute nothing to the output, like
    token dropping in capacity-limited MoE. In JAX, at EP=1 the dispatch is
    local and sizes its receive buffer to the dropless bound of its own token
    count, so the bootstrap capacity and ``drop_on_overflow`` do not apply.
  * ``total_recv_tokens`` reports the required receive rows before dropping,
    including alignment padding; compare it with capacity after the step to
    detect an overflow.

* **Eager (PyTorch)**, no capacity given: the buffer is sized from the actual
  receive count each step.

  * This costs a host synchronization per step and is not CUDA-graph
    capturable; ``drop_on_overflow`` does not apply.

JAX requires a static receive capacity. In the high-level ``moe`` API,
``recv_capacity_per_rank=None`` selects an aligned dropless worst-case bound;
it does not size the buffer from each step's actual receive count. Pass the
same static capacity to ``ep_bootstrap``.

**Framework APIs**

.. tabs::

   .. tab:: PyTorch

      ``te.ops.MoeDispatch`` and ``te.ops.MoeCombine`` compose with the local
      expert MLP in one ``te.ops.Sequential``. The sequence runs dispatch,
      grouped linear, scaled activation, grouped linear, and combine, with
      autograd through both the tokens and routing weights.

      Initialize NCCL EP once per process with ``ep_bootstrap(ep_group, ...)``.
      Both operations take the same immutable ``EpConfig`` and ``EpBuffer``.
      Their settings must match the bootstrap configuration, including the
      process group, token limit, receive capacity, and overflow policy.
      ``EpBuffer`` stores the routing handle and per-expert counts until backward
      completes; use a separate buffer for each concurrently in-flight layer
      call, including overlapping pipeline microbatches.

      Dispatch produces two extra tensors: the per-expert row counts (including
      alignment padding) and the received routing weights. Named channels pass
      the counts to both grouped linear operations and the weights to the
      activation. Bind these channels before constructing or calling the
      sequence. ``output_to_caller=False`` keeps the metadata internal, so the
      sequence returns only the combined output.

      This assembly example assumes an initialized NCCL process group, the
      current CUDA device set for each rank, and router outputs for the local
      BF16 tokens. ``num_experts`` must be divisible by the EP group size, and
      ``max_tokens_per_rank`` must bound each rank's input token count. The
      expert MLP uses BF16 without bias or per-expert padding.

      The example uses eager sizing (``recv_capacity_per_rank=None``) so the
      receive buffer matches the actual per-expert counts. This synchronizes
      with the host each step and prevents CUDA graph capture.

      .. literalinclude:: moe_expert_parallel_pytorch.py
         :language: python
         :start-after: # START_MOE_EXPERT_PARALLEL_PYTORCH
         :end-before: # END_MOE_EXPERT_PARALLEL_PYTORCH

      The public extra arguments follow operation order: dispatch consumes
      ``topk_idx`` and ``topk_w``, and combine consumes ``topk_idx`` again. The
      grouped linear and activation inputs come from the internal channels.
      NCCL EP uses the shared buffer's routing state for combine, but the
      operation still requires the routing-index argument.

      ``ScaledSwiGLU`` applies the routing weights before the bias-free FC2, so
      combine only sums the already weighted expert outputs. For an FC2 with
      bias, set ``scale_bias=True`` and bind its second extra input to the same
      ``routing_weights`` channel, as described in :ref:`moe-grouped-mlp`.

      PyTorch dispatch can quantize tokens before sending them, reducing
      communication volume; expert GEMMs can consume the quantized groups.
      Communication precision is configured separately from the expert GEMMs:
      set ``dispatch_fwd_quant_recipe`` and ``combine_bwd_quant_recipe`` in both
      ``EpConfig`` and ``EpBuffer`` for the corresponding communication paths.
      Use ``te.autocast`` to select the expert-compute recipe, and choose an
      alignment and receive capacity compatible with both the communication and
      expert kernels. See the configurations in
      `tests/pytorch/distributed/run_ep.py <https://github.com/NVIDIA/TransformerEngine/blob/main/tests/pytorch/distributed/run_ep.py>`_.

      The lower-level ``ep_dispatch`` and ``ep_combine`` functions remain
      available for custom expert code or explicit receive-buffer management.
      ``ep_dispatch`` returns ``(recv_tokens, recv_topk_weights,
      tokens_per_expert)``; unlike the operation's extra outputs, the weights
      precede the counts. Weight the expert outputs before ``ep_combine``, which
      returns the summed results in the original token order. When operating on
      a full fixed-capacity buffer, clear unused tail rows and weights before
      multiplying so uninitialized values cannot introduce NaNs. NCCL EP zeroes
      alignment padding, and combine ignores slots without a routed token.

   .. tab:: JAX

      The integrated JAX MoE layer currently supports multi-GPU execution only
      and requires at least two GPUs.

      JAX EP sends BF16 tokens. Low-precision expert computation quantizes the
      received tokens after dispatch; it does not change communication precision.

      JAX offers two levels of API, both experimental:

      * ``transformer_engine.jax.moe.moe`` runs the whole MoE block (router,
        dispatch, expert MLPs, combine) as a single differentiable call. It is
        executed inside a ``Mesh``; ``MeshResource.ep_resource`` names the mesh
        axis the experts are sharded over and dispatch and combine become all-to-all
        collectives over that axis. It also returns the load-balancing loss when
        ``aux_loss_coeff`` is non-zero. Before the first call, initialize EP
        eagerly with ``ep_bootstrap`` and record the same configuration with
        ``record_ep_bootstrap_signature_for_moe``. The snippet below shows the
        required TE EP bootstrap sequence.
      * ``transformer_engine.jax.ep`` exposes the primitives separately. Unlike
        the PyTorch ``EpBuffer``, the routing state is not kept in an object:
        dispatch returns it as arrays and the caller passes them on to combine.

        * ``ep_bootstrap(world_size, rank, num_experts, max_tokens_per_rank,
          recv_capacity_per_rank, hidden_dim, ..., num_topk=0)`` initializes the EP group
          once per process. It runs inside the active ``Mesh`` and reads the EP
          axis (and the data-parallel axes) from ``MeshResource``. Multiple local
          devices per process require TE's support for borrowing the XLA NCCL
          communicator; the example below uses one process per device.
        * ``EpLayerConfig(top_k, ...)`` is a small per-layer configuration that
          every per-step call takes as its first argument.
        * ``ep_dispatch(cfg, topk_idx, tokens, topk_weights,
          recv_capacity_per_rank)`` scatters the tokens to the expert ranks and
          returns ``(recv_tokens, recv_topk_weights, handle_mem, token_counts,
          total_recv_tokens)``: the receive buffer grouped by local expert, the
          weights of the received tokens, the routing handle and per-expert
          token counts needed by combine, and the pre-drop receive total that can
          be used to detect overflow.
        * ``ep_combine(cfg, handle_mem, token_counts, expert_out,
          num_local_tokens)`` sums the expert outputs back on the source ranks in
          the original token order. It is unweighted: multiply ``expert_out`` by
          ``recv_topk_weights`` before calling it. NCCL EP zeroes alignment
          padding; combine ignores slots without a routed token.
          ``num_local_tokens`` must be static because it fixes the output shape.

      .. literalinclude:: moe_expert_parallel_jax.py
         :language: python
         :start-after: # START_MOE_EXPERT_PARALLEL_JAX
         :end-before: # END_MOE_EXPERT_PARALLEL_JAX

Complete runnable examples:
`examples/pytorch/ep <https://github.com/NVIDIA/TransformerEngine/tree/main/examples/pytorch/ep>`_
and `examples/jax/ep <https://github.com/NVIDIA/TransformerEngine/tree/main/examples/jax/ep>`_.

Clamped SwiGLU and SiTU with EP overlap
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Set ``swiglu_limit`` to a positive finite limit to clamp the gate from
above and the up branch symmetrically. The sigmoid uses unit scale and the up
branch has zero offset. SiTU uses 4*tanh(g/4)*sigmoid(g) times 25*tanh(u/25)
and rejects a hard clamp. FC1 computes either activation directly from FP32
accumulators and saves BF16 gate/up separately for backward.

For BF16 SiTU set ``activation="situglu"`` and ``probability_in_fc2=True`` on the dispatch GEMM.
Pass the returned ``recv_topk_weights`` to the combine GEMM to apply probabilities once
to its FP32 accumulators. Standard and clamped BF16 SwiGLU weight FC1 instead.
For MXFP8, leave the probability flag at its default. FC1 quantizes the
unweighted activation, FC2 applies the probability and backward emits the
columnwise weighted activation with scales. Use a cuDNN frontend supporting
the requested dGLU activation output on Blackwell.

BF16 backward can write the recomputed activation needed by the FC2 weight
gradient directly from its fused epilogue. Allocate BF16 ``pact`` with shape
``[receive_capacity, ffn]`` and pass it as both ``act_out`` and ``wgrad_input``
to ``ep_combine_gemm_bwd``, together with ``activation="situglu"``. The
operation computes the following saved-gate/up recipe:

* ``dA = dY @ W2`` retains its FP32 accumulator.
* ``dP = sum(dA * SiTU(saved_gate, saved_up))``.
* ``dGateUp = BF16(P * dA * SiTU'(saved_gate, saved_up))``.
* ``pact = BF16(P * SiTU(saved_gate, saved_up))``.
* ``dW2 = dY.T @ pact`` accumulates in FP32 when the caller supplies FP32
  weight-gradient storage.

The weight-gradient GEMM follows the epilogue that writes ``pact`` on the same
stream. The saved forward activation is not its input. This recipe deliberately
reconstructs SiTU from saved BF16 gate/up even though forward evaluates it from
FP32 accumulators. It also differs from rounding ``P*dY`` before GEMM.

Combine retains its existing local pre-reduction, intermediate BF16 storage
and reduction order. It does not promise bitwise agreement with a backend
that scales and reduces independent expert-output slots in FP32.

Local BF16 shared experts in the four overlap bindings
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The same four low-level PyTorch bindings can execute a local shared expert in
their native launch chains. They keep their existing return values and accept
the following optional caller-owned tensors. Supply every shared operand of a
stage together, or omit all of them to retain the routed-only behavior:

* ``ep_dispatch_gemm_fwd``: ``shared_x``, ``shared_weight``,
  ``shared_gate_up`` and ``shared_act``.
* ``ep_combine_gemm_fwd``: ``shared_act``, ``shared_weight`` and ``shared_out``.
* ``ep_combine_gemm_bwd``: ``shared_grad_out``, ``shared_weight``,
  ``shared_gate_up``, ``shared_act``, ``shared_grad_gate_up`` and
  ``shared_weight_grad``.
* ``ep_dispatch_gemm_bwd``: ``shared_x``, ``shared_weight``,
  ``shared_grad_gate_up``, ``shared_grad_x_gate``, ``shared_grad_x_up`` and
  ``shared_weight_grad``.

All shared operands are contiguous BF16 CUDA tensors. For local token count
``T``, hidden width ``H`` and shared FFN width ``F``, inputs, outputs and input
gradients have shape ``[T, H]``; activations have shape ``[T, F]``; gate/up and
their gradients have shape ``[T, 2*F]``. FC1 weights and their gradients are
``[1, 2*F, H]`` in whole gate-then-up order, and FC2 weights and their gradients
are ``[1, H, F]``. Backward receives the same forward weight orientation.
``T`` must be positive, and ``H`` and ``F`` must be positive multiples of 256.
Shared weights and source tokens remain local: they are never appended to the
routed expert group. Keep inputs and outputs alive until stream completion.
Read-only shared inputs may alias routed source inputs; shared outputs and
scratch must not overlap live inputs, each other, or the routed workspace.

Shared activation is SwiGLU with the call's ``swiglu_limit``. FC1 uses FP32
accumulators and saves BF16 gate/up. Backward evaluates the derivative
using these saved values and FC2's FP32 data gradient. It writes separate BF16 gate/up input gradients, and writes BF16 weight gradients
without accumulation. The caller owns their subsequent additions and optimizer
handling. Shared tensors carry no routing probabilities or routed scaling.
The final addition of routed and shared outputs also belongs to the caller.

Every binding accepts ``shared_use_pdl=True`` and
``shared_max_active_clusters=8``. The latter limits each shared kernel to that
many two-SM clusters, including its weight-gradient GEMM. The default is a
resource budget, not an automatically tuned performance choice. With PDL,
shared and routed kernels may compute concurrently; dependent grids join their
predecessors at exit to preserve completion dependencies. Their inputs must
already be ready independently of the routed chain. PDL does not guarantee
concurrent SM residency. ``shared_use_pdl=False`` provides the same numerical
path with ordinary serial launch ordering.

With PDL enabled, the forward dispatch binding launches shared FC1 after the
dispatch and before the routed FC1 head and tail. Routed FC1 still consumes the
dispatch's original row-readiness flags. Grid completion joins the immediate
predecessor, so the routed tail also joins shared FC1 and dispatch.
Its early-release setting remains valid because the original readiness
producer's CTAs have started or completed before the intervening shared FC1
can release routed FC1 through the same-stream PDL chain.
When shared FC1 runs in dispatch, forward combine retains the original
routed FC2 and combine chain, then launches shared FC2 as the final reduction's
PDL dependent. Shared FC2 reads activation completed by the previous binding;
it does not read combine output. It may compute while that reduction is still
running and joins it before grid completion. The caller's ordinary final
addition therefore observes both routed and shared outputs. The combine still
consumes routed FC2's original column-readiness flags.

In ``ep_combine_gemm_bwd`` with BF16 routed operands and PDL enabled, shared
dGLU and shared FC2 weight-gradient GEMMs run after reverse dispatch and before
routed dGLU. Their local gradient, saved activation and saved gate/up operands
are already ready; the shared weight gradient does not consume shared dGLU's
output. Routed dGLU retains its original dispatch-readiness flags, and grid
completion transitively joins reverse dispatch through the shared chain.
Routed weight gradients and any deterministic routing-gradient reduction retain
their existing order. Other routed precision recipes retain the prior trailing
shared launch; a deterministic routing-gradient reduction remains a completion
boundary for that trailing path. No-shared and serial calls retain their
original ordering.

In ``ep_dispatch_gemm_bwd`` with BF16 routed operands, a requested routed
weight gradient and shared PDL, the original routed dgrad, ordinary routed
weight-gradient launch and unsignaled backward push remain adjacent. The final
backward reduction remains an ordinary launch: it reads staging only after push
completion, which also joins the routed weight gradient. The reduction releases
independent shared input-gradient and weight-gradient GEMMs at entry. These run
after it in the same stream and join it before completing. No input-readiness
signal, extra reduction wait CTA or reduction arithmetic is introduced.
Without a routed weight gradient, the existing order remains: routed dgrad,
shared backward, then the signaled combine. Other routed precision recipes
retain their existing scheduling. No-shared and serial calls retain the original
ordering.

Shared kernels may use an elected full cluster for their final PDL join. Their
existing epilogue, store and cluster-scheduler cleanup still completes before
that join. Other clusters can retire after completing their work; the elected
cluster keeps the grid alive until the predecessor completes. This preserves
the grid-completion contract while avoiding an exit wait on every cluster.
It does not make an unfinished shared output ready for a consumer: a consumer
must still wait for grid completion before reading such an output.

The cluster limit is per kernel, not a joint reservation for the whole chain.
Each binding may use a different limit. All CTAs of a primary must either issue
the programmatic launch trigger or complete before its dependent can launch,
so a large shared grid can delay
communication even when its first CTAs are already running. Concurrent shared
GEMMs also consume separate resource budgets. Select limits together with the
routed GEMM and communication budgets for the workload; a small shared grid
can instead leave a long compute tail.

``ep_combine_gemm_fwd`` accepts ``combine_reduce_sms=0`` for the forward reduction.
Zero inherits the group default. A positive value sets the work CTA count for one
call and must fit the device SM count. A signaled reduction adds one waiting CTA.
Use consistent settings across ranks. Nonzero overrides require the V3 NCCL EP
combine configuration and the host preflight query. C callers initialize
``NVTEEpOverlapConfig`` with ``NVTE_EP_OVERLAP_CONFIG_INIT``. The 16-byte base
layout and 32-byte activation layout default absent budgets to zero.

``ep_dispatch_gemm_bwd`` separately accepts ``combine_bwd_reduce_sms=0`` for
its unsignaled backward reduction. Zero inherits the group default; a positive
value must not exceed the device SM count. This control requires a routed
weight gradient and does not affect forward or later calls. The BF16 shared
PDL suffix and nonzero backward budgets require NCCL EP combine-config V3.
TE requests the reduction's release-only mode internally for this suffix;
shared operands must be ready independently of the reduction. V3 is checked
before launching the routed chain. With an older runtime, disable shared PDL
for this stage and retain a zero backward budget. No-shared/default-zero and
serial/default-zero calls retain their existing compatibility. C callers use
``NVTEEpOverlapConfig.combine_bwd_reduce_sms``; the current 40-byte layout
includes that field at byte 36. No budget occupies the former tail padding
of the 32-byte activation layout.

The bindings allocate shared scratch before the routed launch chain. Common
code initializes its metadata and counters before dispatch/GEMM/combine; no
helper launch is inserted inside the shared/routed PDL chain.
The C API retains the original symbols and adds corresponding
``nvte_ep_*_gemm_*_with_shared`` variants accepting an
``NVTEEpSharedExpert`` descriptor. C callers own scratch sized by
``nvte_ep_shared_workspace_size`` and retain it until stream completion.

To run the two shared layers during forward combine, omit shared operands on
dispatch. Pass ``shared_fc1_x``, ``shared_fc1_weight`` and ``shared_fc1_gate_up``
alongside the usual shared activation and FC2 operands on combine. Set
``shared_fc1_use_pdl=True`` and ``shared_use_pdl=False``. Allocate separate
workspaces. ``shared_fc1_atomic_counter_claim=True`` selects the caller-initialized
scheduler counter. The single-stream launch order is::

    routed FC2 -> push -> shared FC1 -> shared FC2 -> reduce

The shared FC1 reads local inputs independently and joins push at exit. Shared
FC2 waits for the complete activation. At entry it releases reduction, which
retains the push readiness check and joins shared FC2 before completion.
An ordinary downstream launch can then consume both outputs. Actual overlap
depends on available SMs and cluster sizes.

This option requires a signaled, unsplit BF16 HT combine with DIRECT stores.
Leave ``NCCL_EP_HT_COMBINE_PUSH_LAST_CHUNK_SMS`` unset at group creation.
``ep_supports_shared_combine()`` checks the loaded NCCL EP capability.
TE also validates the bound handle and communication policy before enqueueing
the forward combine chain.
