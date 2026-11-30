# Dispatch layer

Dispatch has one job: **given an op and its operands, select the fastest specialized kernel for their shapes and strides, and run it.** Ops and autograd functions say *what* to compute; dispatch decides *how*. Elementwise ops have migrated: `elementwise`, `elementwiseInplace` and `elementwiseGrad` serve every op-table unary and binary op, and `sumTo` (`dispatch_reduce.ts`) sums broadcast gradients back to an operand's shape. Other families still select kernels in older call sites; move that selection into dispatch when you touch it.

- **Only dispatch chooses kernels.** Ops, autograd functions and generated code never build kernel names, assemble kernel params, or call `runKernel` for built-in kernels. `Tensor.runKernel` itself stays: it is the public, composable primitive for running any kernel, and dispatch is built on it.
- **Exactly four files, one per kernel family.** Do not add a fifth without the maintainer's agreement.

  | File | Family | Covers |
  | --- | --- | --- |
  | `dispatch_elementwise.ts` | Each output element depends only on the same (broadcast) index of each operand | unary, binary and ternary ops (`where`, `clamp`, `lerp`), scalar forms, in-place, gradients, copy, `contiguous`, cast, fill, random fills, dropout, fused optimizer steps |
  | `dispatch_reduce.ts` | Combines or orders values along one or more dimensions | `sum`, `mean`, `max`, `argmax`, `var`, `norm`, `logsumexp`, reduce-to-shape for broadcast gradients, softmax, layer/batch/group norm, `cumsum`, sort, `topk` |
  | `dispatch_matmul.ts` | Contractions and sliding windows | `mm`, `bmm`, `mv`, `dot`, `linear`, `addmm`, convolution (grouped, depthwise, transposed), pooling, `unfold`, attention |
  | `dispatch_index.ts` | Output index maps to a computed input index | `gather`, `scatter`, `index_select`, `embedding`, `cat`, `stack`, `pad`, `flip`, `roll`, `repeat`, interpolation |

- **Few entry points, op name as data.** Each file exposes a handful of functions parameterized by the op name (for example, one binary forward and one binary gradient entry point serve every binary op). A new op adds no dispatch function. A new dispatch function is justified only by a new specialization rule.
- **Selection is data-driven and testable.** Variant names come from one naming function shared by `opgen.ts` and dispatch; never derive or parse kernel names with `slice` or suffix stripping. Layout analysis (broadcasting plus merging dimensions that are contiguous across *all* operands) lives in `shape.ts` and is shared by every family.
- **No semantics.** Dispatch holds no op math, no autograd, and no shape validation beyond what selection needs. Those belong to the op table, artisanal kernels, and autograd functions.
- **Cheap on the host.** Dispatch runs on every op call. Keep it allocation-light, and never read back from the GPU to decide.
