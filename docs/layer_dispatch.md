# Dispatch layer

Dispatch has one job: **given an op and its operands, select the fastest specialized kernel for their shapes and strides, and run it.** Ops and autograd functions say *what* to compute; dispatch decides *how*. Elementwise and reduction ops have migrated: `elementwise`, `elementwiseInplace` and `elementwiseGrad` serve every op-table unary and binary op; `reduce` and `reduceGrad` serve every op-table reduction, and `sumTo` sums broadcast gradients back to an operand's shape; `matmul` serves `matmul`, `mm` and `linear`. Other families still select kernels in older call sites; move that selection into dispatch when you touch it.

- **For migrated operations, only dispatch chooses kernels.** Ops, autograd functions and generated code do not build kernel names, assemble kernel params, or call `runKernel` for built-in kernels. Unmigrated operations still do so in existing call sites. `Tensor.runKernel` itself stays: it is the public, composable primitive for running any kernel, and dispatch is built on it.
- **The planned layout has four files, one per kernel family.** Only elementwise, reduce and matmul exist today; do not create empty placeholders. Do not add a fifth family without the maintainer's agreement. The coverage below describes intended ownership, not implemented support.

  | File | Current status | Family | Intended coverage |
  | --- | --- | --- | --- |
  | `dispatch_elementwise.ts` | Op-table unary/binary ops and internal `copy` migrated | Each output element depends only on the same (broadcast) index of each operand | unary, binary and ternary ops (`where`, `clamp`, `lerp`), scalar forms, in-place, gradients, copy, `contiguous`, cast, fill, random fills, dropout, fused optimizer steps |
  | `dispatch_reduce.ts` | Op-table reductions over any set of dims, and `sumTo` | Combines or orders values along one or more dimensions | `sum`, `mean`, `max`, `argmax`, `var`, `norm`, `logsumexp`, reduce-to-shape for broadcast gradients, softmax, layer/batch/group norm, `cumsum`, sort, `topk` |
  | `dispatch_matmul.ts` | `matmul` (any ranks, strides and batch broadcasting) | Contractions and sliding windows | `mm`, `bmm`, `mv`, `dot`, `linear`, `addmm`, convolution (grouped, depthwise, transposed), pooling, `unfold`, attention |
  | `dispatch_index.ts` | Planned; file not created | Output index maps to a computed input index | `gather`, `scatter`, `index_select`, `embedding`, `cat`, `stack`, `pad`, `flip`, `roll`, `repeat`, interpolation |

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
