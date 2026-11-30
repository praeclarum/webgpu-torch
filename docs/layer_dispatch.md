# Dispatch layer

Dispatch has one job: **given an op and its operands, select the fastest specialized kernel for their shapes and strides, and run it.** Ops and autograd functions say *what* to compute; dispatch decides *how*. Elementwise and reduction ops have migrated: `elementwise`, `elementwiseInplace` and `elementwiseGrad` serve every op-table unary and binary op; `reduce` and `reduceGrad` serve every op-table reduction, and `sumTo` sums broadcast gradients back to an operand's shape; `matmul` serves `matmul`, `mm` and `linear`; `gather`, `indexMap`, `scatter` and `indexAdd` serve `gather`, `indexSelect`, `embedding`, `flip`, `roll`, `scatter` and `scatterAdd` and their gradients. Other families still select kernels in older call sites; move that selection into dispatch when you touch it.

- **For migrated operations, only dispatch chooses kernels.** Ops, autograd functions and generated code do not build kernel names, assemble kernel params, or call `runKernel` for built-in kernels. Unmigrated operations still do so in existing call sites. `Tensor.runKernel` itself stays: it is the public, composable primitive for running any kernel, and dispatch is built on it.
- **The planned layout has four files, one per kernel family.** All four exist; do not create empty placeholders. Do not add a fifth family without the maintainer's agreement. The coverage below describes intended ownership, not implemented support.

  | File | Current status | Family | Intended coverage |
  | --- | --- | --- | --- |
  | `dispatch_elementwise.ts` | Op-table unary/binary ops and internal `copy` migrated | Each output element depends only on the same (broadcast) index of each operand | unary, binary and ternary ops (`where`, `clamp`, `lerp`), scalar forms, in-place, gradients, copy, `contiguous`, cast, fill, random fills, dropout, fused optimizer steps |
  | `dispatch_reduce.ts` | Op-table reductions over any set of dims, and `sumTo` | Combines or orders values along one or more dimensions | `sum`, `mean`, `max`, `argmax`, `var`, `norm`, `logsumexp`, reduce-to-shape for broadcast gradients, softmax, layer/batch/group norm, `cumsum`, sort, `topk` |
  | `dispatch_matmul.ts` | `matmul` (any ranks, strides and batch broadcasting) | Contractions and sliding windows | `mm`, `bmm`, `mv`, `dot`, `linear`, `addmm`, convolution (grouped, depthwise, transposed), pooling, `unfold`, attention |
  | `dispatch_index.ts` | `gather`, `indexSelect`, `embedding`, `flip`, `roll`, `scatter`, `scatterAdd` (any ranks and strides) and their gradients; `repeat`, `tile` and `repeatInterleave` are one elementwise `copy` of an expanded view | Output index maps to a computed input index | `gather`, `scatter`, `index_select`, `index_add`, `embedding`, `cat`, `stack`, `pad`, `flip`, `roll`, `repeat`, interpolation. `cat` and `stack` still copy through `copy_`; `pad` and interpolation are not implemented |

- **Few entry points, op name as data.** Each file exposes a handful of functions parameterized by the op name (for example, one binary forward and one binary gradient entry point serve every binary op). A new op adds no dispatch function. A new dispatch function is justified only by a new specialization rule.
- **Selection is data-driven and testable.** Variant names come from one naming function per family, shared by the kernel definitions and dispatch; never derive or parse kernel names with `slice` or suffix stripping. Layout analysis (broadcasting plus merging dimensions that are contiguous across *all* operands) lives in `shape.ts` and is shared by every family.
- **No semantics.** Dispatch holds no op math, no autograd, and no shape validation beyond what selection needs. Those belong to the op table, artisanal kernels, and autograd functions.
- **Cheap on the host.** Dispatch runs on every op call. Keep it allocation-light, and never read back from the GPU to decide.
- **Storage offsets are not dispatch's concern.** Kernels index every binding from a per-binding offset parameter that the graph fills from each tensor's view (see "Binding offsets" in `AGENTS.md`). Layout analysis ignores offsets, so a contiguous slice selects the contiguous kernel.

## Reductions

`reductionLayout` (`shape.ts`) drops size-1 dims, merges contiguous kept dims, and merges the reduced dims after ordering them by stride. That yields K kept and R reduced dims, which select `x_k{K}_r{R}`. `planReduction` then picks:

- **threads per output** (a power of two up to 256), sharing a 256-wide workgroup;
- **lane order**: lanes are adjacent when the reduced dims are contiguous. When the kept dim is contiguous instead, outputs are adjacent, so neighbouring threads still read neighbouring memory;
- **chunks**: when there are too few outputs to fill the GPU, each output is split across up to 1024 workgroups, and `x_partials` combines them.

The heuristic was only benchmarked on Apple silicon. Change it based on benchmarks, not guesswork.

## Matmul

`matmulLayout` (`shape.ts`) gives `m`, `n`, `k`, each operand's strides over its matrix dims, and the broadcast batch shape, merged like elementwise dims; B merged batch dims select `_b{B}`. A 1D operand is a matrix with a stride-0 dim. `matmul` broadcasts batch dims; `bmm` is the strict 3D API and requires matching batch sizes. Both use the same kernels. Then:

- **`mv_b{B}`** when `n` or `m` is 1, with the matrix operand transposed for the latter. It is laid out like a reduction over `k` and planned by `planReduction`, partials included.
- **`mm{T}_b{B}`** otherwise: a register-tiled GEMM computing a T×T output tile per workgroup. T is the largest of 64, 32 and 16 that still gives at least 32 workgroups. `aKFast`/`bNFast` config bakes in which dim of each operand is contiguous, so shared-memory loads coalesce for transposed operands too.

`ops_artisanal.matmul` folds batch dims into rows, as PyTorch does, when a batched operand meets an unbatched one and a view allows it, so `linear` and its gradients are single `mm`s. As with reductions, the thresholds were benchmarked only on Apple silicon.

## Index

Index kernels are named by `indexKernelName` (`kernels_artisanal.ts`). Every kernel takes a stride for every dim of every operand, up to rank 8, and indexes each binding from its offset, so transposed, permuted, expanded and sliced views, index tensors included, are read in place. Index tensors are int32. Out-of-range indices cannot be checked without a readback, so kernels stay memory-safe instead: gathers read 0 and scatters skip the element.

- **`gather`** walks the output with the input's stride along `dim` replaced by 0, merging dims with `elementwiseLayout`, and adds `index * dimStride`. `indexSelect` and `embedding` are gathers through an index view expanded (stride 0) along the other dims, and `embedding` reads the weight through a view expanded along the index's inner dims, so neither the index nor the weight is ever copied or flattened. When the innermost merged dim has input stride 1 and index stride 0 and at least 32 elements, each output row is a straight row copy: **`gather_rows_r{R}`**, with R outer dims on `global_id.y`, no per-element index math and one index read per row. Otherwise **`gather_r{R}`**.
- **`indexMap`** (`flip`, `roll`) maps each output coordinate to `start - p` (flip) or `(p + start) mod size` (roll). `indexMapLayout` drops size-1 dims and merges neighbouring dims that are both unmoved or both flipped and contiguous, so flipping every dim of a contiguous tensor is rank 1: **`index_map_r{R}`**. A roll with no dims shifts the flat index before splitting it over the input's merged dims: **`index_map_flat_r{R}`**. A map that moves nothing is an elementwise `copy`.
- **`scatter("scatter", ...)`** writes in place through the destination's strides, one invocation per index element: **`scatter[_scalar]_r{R}_`**. The out-of-place form copies the input first. Duplicate indices race, as in PyTorch.
- **`scatter("scatterAdd", ...)` and `indexAdd` are deterministic.** WGSL has no float atomics, and a compare-exchange loop on `atomic<u32>` bit patterns would sum in arrival order, so repeated runs would differ in the last bits. Instead one invocation per destination element sums its sources in a fixed order and writes the result once, so no zero fill or copy of the destination precedes it, and an expanded zero destination (as in gradients) costs no memory traffic:
  - **`scatter_add_loop_r{R}[_]`** scans every entry along `dim` that can reach each destination. One dispatch, chosen when there are at most 4 entries, or at most 1024 entries and destination elements times entries is at most 2³⁰ (`scatterAddTuning`), so that no invocation runs a long loop: neighbouring invocations read the same index entries, so the scan runs from cache.
  - **`scatter_add_sorted_r{R}[_]`** otherwise, reading its sources from the index entries sorted by destination key, equal keys in flat order. Up to 2048 entries sort in one workgroup with a bitonic network in shared memory (`scatter_sort_local_r{R}`); more are keyed in flat order (`scatter_sort_keys_r{R}`) and sorted by stable 8-bit radix passes, each a workgroup-atomic histogram per 1024 entries (`radix_histogram`), `index_scan` (plus `index_scan_add` per extra level) and a stable scatter (`radix_scatter`). `sort_bounds` then finds each key's first entry by binary search. Every step is linear in the entries however often an index repeats, and none depends on scheduling.
  - Keys are `row * dimSize + index` over the rows of the index's other dims (`limitedLayout` keeps coordinates outside a smaller index valid but empty). `indexAdd`, which serves the gradients of `indexSelect` and `embedding`, takes an index of any shape shared by every slice, so it sorts only the index entries (1024 for GPT-2's token embedding, not 1024 × 768): one sort dispatch, `sort_bounds` and the sum.
  - The thresholds come from benchmarks on CI's Apple GPU (#69): scanning 768 entries for each of 1024 × 768 destinations took 13 ms, against 27 ms for a compare-exchange loop and 131 ms sorted, while GPT-2's embedding gradient would scan 1024 entries for 50257 × 768 destinations.
