# AGENTS.md

Guidance for coding agents working on webgpu-torch: a PyTorch-style tensor, autograd and `nn` library written in TypeScript that runs on WebGPU, with a CPU fallback.

**Speed is the point of this library.** It is meant for real workloads, not toy examples. Every kernel and graph change is judged on GPU performance. Never trade speed for implementation convenience: no hidden copies, no forced `contiguous()`, no extra dispatches where one would do.

## Commands

| Task | Command |
| --- | --- |
| Install | `npm ci` |
| Unit tests (CPU device) | `npx jest --coverage=false` |
| Single test file | `npx jest --coverage=false src/ops.test.ts` |
| Type check | `npx tsc --noEmit` |
| Browser tests on WebGPU (headless Chrome; needs a GPU) | `npx webpack --config webpack.config.tests.js && npm run test:browser` |
| Regenerate op code | `npx ts-node ./scripts/codegen.ts` |
| Full build (codegen, plots, tsc, webpack, typedoc) | `npm run build` |
| Regenerate PyTorch-derived tests + browser test bundle | `npm run build-tests` (needs `python3` with `torch`) |
| Regenerate ONNX protobuf bindings | `npm run build-onnx` |

Formatting is Prettier: 4 spaces, semicolons, double quotes.

## Architecture

Everything lives flat in `src/`. Data flows through these layers, top to bottom:

| Layer | Files | Role |
| --- | --- | --- |
| Public API | `index.ts`, `ops_opgen.ts`, `ops_artisanal.ts`, `factories.ts`, `tensor.ts` | `torch.add(a, b)` / `a.add(b)` style functions and `Tensor` methods |
| NN | `nn_module.ts`, `nn_*.ts`, `init.ts`, `optim.ts`, `serialization.ts` | `Module`, `Parameter`, layers, initializers, optimizers, safetensors, ONNX |
| Autograd | `autograd.ts`, `functions_opgen.ts`, `functions_artisanal.ts`, `ops_high.ts` | `AutoFunction` classes with `forward` / `setupContext` / `backward` |
| Dispatch | `dispatch_elementwise.ts`, `dispatch_reduce.ts`, `dispatch_matmul.ts` | Selects and runs specialized kernels; migration status and planned families: [docs/layer_dispatch.md](docs/layer_dispatch.md) |
| Lazy graph | `graph.ts` | `SourceNode`, `KernelNode`, `ViewNode`; deferred execution and buffer reuse |
| Kernels | `kernel.ts`, `kernels.ts`, `kernels_opgen.ts`, `kernels_artisanal.ts` | `KernelSpec` registry; WGSL and JavaScript emission |
| Op definitions | `op_spec.ts`, `op_table.ts`, `opgen.ts`, `expr.ts` | Declarative op table and the expression language behind it |
| Devices | `device*.ts`, `devices.ts`, `kernel_cpu.ts`, `kernel_webgpu.ts`, `storage.ts` | CPU and WebGPU backends, buffers, allocators |
| Basics | `shape.ts`, `dtype.ts` | Shapes, strides, broadcasting, dtypes |

"opgen" means generated from the op table. "artisanal" means hand-written. Use the op table whenever an op fits it; go artisanal only when it does not.

## Code generation

`src/op_table.ts` is the single source of truth for elementwise and reduction ops. Two stages consume it:

1. **At runtime**, `kernels_opgen.ts` calls `opSpecToKernelSpecs` (`opgen.ts`) to expand each op into its kernel variants. Kernels are not written to disk.
2. **At build time**, `scripts/codegen.ts` writes TypeScript that is committed to the repo:
   - `src/ops_opgen.ts` (global functions), `src/functions_opgen.ts` (autograd functions), `src/nn_opgen.ts` (`Module` wrappers) are fully generated.
   - `src/tensor.ts` is generated only between `// Codegen marker` and `// End codegen marker`. The rest of the file is hand-written.

Rules:

- Never hand-edit generated code. Change `op_table.ts`, `opgen.ts` or `scripts/codegen.ts`, rerun codegen, and commit the regenerated files.
- `scripts/codegen.ts` and `scripts/testgen.ts` iterate the op table, not kernels. Generated code calls dispatch with the op name and never names a kernel.
- Doc comments and the SVG plots in `web/plots/` (`scripts/plotgen.ts`) are also derived from the op table.

### Op spec fields

- `type`: `"unary"`, `"binary"` or `"reduction"`.
- `forward`, `backward`: expression code (see below). Omitting `backward` produces an op with no gradient kernels.
- `alpha: true`: adds an optional scalar `alpha` argument, as in `add(other, alpha)`.
- `aliases`: extra names emitted for the function and the tensor method.
- `nnOp: true` (with optional `nnName`): also emits an `nn.Module` class.
- `torchName`: the PyTorch callable the test generator should compare against when it is not `torch.<name>`.
- `precision`: decimal digits used when comparing against PyTorch (default 6).
- Reductions add `init`, `combineOp` (how per-thread partial results merge), and optional `reduce` (a final step such as dividing by the count).

### Expression language

Op bodies are strings in a small C-like language parsed by `expr.ts`. It is deliberately not WGSL and not JavaScript, so one definition can target both.

- Reserved identifiers: `input`, `other`, `output`, `inputGrad`, `otherGrad`, `outputGrad`, `alpha`, and `inputSize` (reductions). The generator substitutes each with the right buffer access for the variant being built.
- Statements are separated by `;`. `var x = ...`, `if/else`, blocks and assignment are supported.
- `cond ? a : b` is rewritten to WGSL `select(b, a, cond)`. Both branches are always evaluated, so neither may rely on short-circuiting.
- A literal with a decimal point or an `f` suffix is a float; a bare integer is an abstract integer. Write `1.0` or `1f` when a float is required.
- Any function called must exist in both WGSL and JavaScript. `Math.*` names are mapped automatically; `exp2`, `fract`, `select`, `f32`, `i32` and `u32` have JavaScript shims in `kernel.ts`. A new builtin needs a shim there.

### Kernel variants and names

| Op type | Kernels generated |
| --- | --- |
| unary and binary `x` | `x[_scalar][_strided{R}][_grad][_]` for R in 1..8 (`_scalar` binary only; `_grad` never with `_`) |
| reduction `x` | `x_k{K}_r{R}` (K kept, R reduced merged dims, K + R ≤ 8), `x_partials`, `x[_strided{R}]_grad` |

- Names come only from `elementwiseKernelName` and `reductionKernelName` (`opgen.ts`), which dispatch also uses.
- Trailing `_` means in-place, as in PyTorch. In-place and out-of-place variants of the same rank take identical parameters.
- `_scalar` takes `other` as an `f32` parameter instead of a buffer.
- `_strided{R}` takes the rank-R merged shape (`shape1..shape{R-1}`; dimension 0 is implied by `size`) and a stride per dimension for each operand (`inputStride{d}`, `otherStride{d}`, `outputGradStride{d}`). Broadcast dimensions have stride `0`. The output is always contiguous, except in-place, which writes through the input's strides.
- `_grad` of a binary op writes full-size (broadcast-shape) gradients for both operands; dispatch reduces them with `sumTo`.
- Every operand and output is indexed from its binding offset (see [Kernels](#kernels)), so offset views need no extra variant: a contiguous slice such as `x.narrow(0, 2, n)` runs the contiguous kernel.
- `kernels_opgen.ts` also registers internal elementwise ops that are not public API: `copy` (a strided-to-contiguous copy) and `assign` (`output = other`, whose in-place forms are `copy_` and `fill_`).
- A reduction combines any set of dims in one pass. `x_k{K}_r{R}` may split each output across workgroup chunks; `x_partials` then combines the chunks with `combineOp` and applies `reduce`. `_grad` is elementwise over the input with `output` and `outputGrad` broadcast along the reduced dims.

### Rank limit and stride variants

- **Every op must work on any strided input up to rank 8.** Reject higher ranks with a clear error; do not add ranks above 8.
- **Performance wins.** The baseline below is a starting point, not a ceiling. Add specialized kernels (per-rank, broadcast-only, transposed, vectorized, fused) whenever they are faster or make the code clearer. More kernels is fine.
- Baseline pattern for elementwise op-table kernels, with dispatch picking the cheapest variant that fits at call time:
  1. **contiguous**: every operand has the output's shape and natural strides. Flat index, only `size` is passed, no index math;
  2. **strided**, up to rank 8: output shape plus per-operand strides. Broadcast dimensions are stride `0`.
- Before choosing a variant, merge adjacent dimensions that are contiguous with each other in every operand, as PyTorch's TensorIterator does. Merging often reduces a strided call to rank 1 or 2, or to the contiguous variant.
- Variants differ only in index math and parameters. Op semantics (`forward`/`backward` in the op table) must not depend on the variant.
- Generate variants from a dimension count in code (`opgen.ts` or a kernel-building loop), not by hand-unrolling each rank.

### Advanced kernels

The baseline above is for elementwise kernels. Reductions over a dimension, matmul, convolution, pooling, normalization, attention, gather and scatter define their own parameters from what the op means, such as batch, channels, spatial sizes, kernel size, stride, padding and dilation.

- **Never require contiguous input.** Take a stride for every dimension of every operand, index every binding from its storage offset, and read views (transposed, sliced, permuted, broadcast) in place without a copy.
- Specialize freely where it pays off, but never by restricting inputs; a general strided path must still exist: tile for shared memory, vectorize loads, and bake layout facts known at dispatch (for example "innermost stride is 1") into `config` so the compiler drops dead index math.
- Design for the hard cases, not just the textbook one: depthwise and grouped convolution, 1×1 and strided convolution, batched and transposed matmul, and reductions over a non-innermost dimension. Many of these are bound by memory bandwidth, so access patterns matter more than arithmetic.
- Back performance claims with benchmarks on a real GPU (`web/benchmarks/`).

## Kernels

A `KernelSpec` describes one compute shader:

- **`config`** values are substituted into the shader text as `$$name$$` and form the kernel cache key. Each distinct config compiles a separate pipeline, cached per device. Use config for things that change the shader's shape (dtype, workgroup size, which dimension).
- **`parameters`** are runtime `u32`/`f32` values passed in a struct and read as `parameters.name`. Use parameters for sizes, strides and scalars so that one compiled pipeline serves all tensor shapes.
- **Binding offsets.** Every input and output binding `b` also gets a `u32` parameter `bOffset` (`bindingOffsetParameter`), appended after the spec's own parameters by `getKernelParameters`. The graph fills it with the bound tensor's storage offset (`Kernel.bindParameters`): kernel outputs start at 0, in-place destinations at their view's offset. Bodies must index every binding from it, as in `input[parameters.inputOffset + i]`; dispatch never passes offsets. Offsets are parameters rather than bind-group offsets, which must be 256-byte aligned, so they add nothing to the kernel cache key. A binding that a body indexes without reading its offset rejects views at a nonzero offset instead of reading the wrong elements; a test requires every built-in kernel to read them.
- **`workgroupSize`, `workgroupCount`, output `size`** are expression strings evaluated against config plus parameters. This evaluator supports only `+ - * /` and function calls; results are rounded up.
- `workgroupCount` may exceed the device's per-dimension limit (`device.workgroupMaxCount`, read from the device; lower it in tests to force this). Such grids are folded into several 1-D dispatches by a shader variant that recovers the logical `global_id`, so bodies never deal with the limit (`foldWorkgroupCounts` in `kernel.ts`).
- **`shader`** is only the body of `main`. The struct, bindings (inputs, then outputs, then `parameters`) and entry point are generated. `global_id` and `local_id` are declared only if the body mentions them.
- A dispatch covers more invocations than there are elements, so every body must bounds-check its index and return early. Bodies with barriers mask out-of-range work instead, because every invocation must reach each barrier.

### One shader source, two backends

The CPU device does not have separate kernels. `getKernelJavaScriptCode` (`kernel.ts`) translates the WGSL body to JavaScript with regex substitutions and `eval`s it, then loops over workgroups in plain JS. Consequences for anyone writing a kernel body:

- Stay inside the subset of WGSL that is also valid JavaScript after translation: `var`/`let`, `for`, `if`, arithmetic, array indexing, `parameters.x`. Avoid type annotations, vector constructors and swizzles beyond `global_id.x/y/z` and `local_id.x/y/z`.
- Numeric suffixes (`1u`, `1f`) are stripped, and `>>` becomes `>>>`.
- `workgroupBarrier()` / `storageBarrier()` become `yield`; the kernel becomes a generator and all invocations in a workgroup are advanced barrier by barrier. This is how parallel reductions run correctly on CPU.
- Integer atomics work on workgroup variables and outputs typed `array<atomic<u32>>` or `array<atomic<i32>>`: `atomicAdd(&a[i], v)` (and `Sub`, `Max`, `Min`, `Exchange`, `Load`, `Store`) becomes a shim call `atomicAdd(a, [i], v)`. Workgroup memory starts zeroed; kernel outputs start with whatever a recycled buffer held, so storage atomics need `runKernelInplace` on initialized storage. WGSL has no float atomics.
- The folded variant's prologue declares names starting with `folded`; do not name bindings or body variables that way.
- The CPU backend exists for debugging and for running tests under Node. It is not meant to be fast.

## Tensors, views and lazy execution

- A `Tensor` is a handle to a `GraphNodeOutputRef` plus `shape`, `strides`, `storageOffset`, `dtype` and `device`. It does not own a buffer directly.
- Shapes are host-side `number[]`, never tensors; dispatch must never need a GPU readback to learn a size. ONNX shape subgraphs (`Shape`, `Gather`, `Concat`, ...) are evaluated on the host in `nn_onnx.ts`. Decode int64 exactly (`BigInt`); values must be safe integers or saturate where the op clamps anyway, never silently clipped or rounded.
- Kernels currently compute in float32 only. Integer tensors may be stored, but ops on unsupported dtypes must throw rather than reinterpret bytes.
- `runKernel` does not execute anything. It creates a `KernelNode`. Work happens when storage is needed: `tensor.storage`, `toArrayAsync()`, or `eager()`.
- Execution (`run` in `graph.ts`) topologically sorts the pending subgraph, finds each node's last read in one backward pass, and recycles temporary buffers between nodes of equal byte size. Only requested outputs and nodes referenced more than once keep their storage.
- Views go through `Tensor.withView`, which creates a `ViewNode` sharing the input's storage. A view is described by a `StridedView` alone: shape, strides and storage offset, as in PyTorch. Any kernel receiving a tensor must therefore honour its strides and offset.
  - Views that keep every element (`reshape`, `view`, `squeeze`, `unsqueeze`, `t`, `transpose`, `expand`, `flatten`) use `withShape`.
  - Slicing views (`narrow`, `select`, `slice`, `index`, `split`, `chunk`, `unbind`, `tensorSplit`, `diagonal`, `asStrided`) compute their geometry with a pure function in `shape.ts` (`narrowView`, `selectView`, ...). Their gradient is `selectionBackward`: the same view of a zero tensor, written with `copy_`. A new slicing op needs only a geometry function.
  - JavaScript has no `x[a:b]` syntax, so `index` takes one `TensorIndex` per dimension (`shape.ts`): an integer selects, `null` inserts a dimension, `"..."` is an ellipsis, and a `Slice` is `[start, stop]` or `[start, stop, step]` with `null` for a part that is left out (`[]` is the whole dimension). `x.index("...", [null, 2])` is `x[..., :2]`, and `cache.index([], [], pos).copy_(k)` writes a KV cache in place. Index expressions are typed tuples, never strings to parse; `indexView` resolves them. The conventions are in [docs/slicing.md](docs/slicing.md).
- **In-place ops** (`runKernelInplace`) run now and always write the tensor's storage, so the base and every view of it see the write, as in PyTorch. `writeInPlace` (`graph.ts`) first runs every kernel that reads the storage and has not run yet, so lazy results created before the write keep the old values. Pending readers are held weakly; unreachable ones are skipped.
  - Storage identity is its `StorageState` (`GraphNodeOutputRef.storageState`), which every output using the storage shares: views and `detach()` alias storage through a `ViewNode`, and a source created from an existing storage (a `Parameter`) finds the state by storage. Readers and writes are therefore tracked through every alias. Keeping a view keeps its root's storage.
  - Each `StorageState` counts its storage's writes (`version`). A kernel that ran without keeping its result throws if it must run again after an input was written, rather than computing from the new values.
  - `runKernelInplace` rejects operands that share the destination's storage: WebGPU forbids binding a buffer range for writing and reading in one dispatch, and an overlapping operand would read elements already written. `elementwiseInplace` copies such an operand compactly first.
- In-place ops on a tensor that requires grad throw while grad mode is enabled. Optimizers and initializers wrap their updates in `noGrad`.

## Autograd

- Each differentiable op is a class extending `AutoFunction` with static `forward(inputs)`, `setupContext(ctx, inputs, output)` and `backward(ctx, outputGrad)`.
- Call `Fn.apply(...inputs)` to record a gradient. `apply` detaches the inputs, runs `forward`, and attaches the context and `backward` to the output.
- Public ops check `shouldCreateGradient(...)` and call `Fn.forward([...])` directly when no gradient is needed. The helpers in `ops_high.ts` do this for generated ops; artisanal ops must do it themselves.
- `backward` returns one entry per input, in input order. Use `ctx.needsInputGradient[i]` to skip unneeded work. Non-tensor inputs (numbers, dims) are stashed on `ctx` as plain properties in `setupContext`.
- `noGrad(fn)` and `enableGrad(fn)` scope the global grad mode.

## Devices and async

- `initWebGPUAsync()` must be awaited once before WebGPU tensors can exist. After that, `getDevice()` with no argument returns the WebGPU device; before it (or where WebGPU is absent) it returns the CPU device.
- The API is synchronous except for reading data back: `toArrayAsync()` and `storage.toTypedArrayAsync()`. Do not add async to op signatures.
- WGSL leaves a builtin's result outside its domain indeterminate, so where PyTorch gives NaN the GPU value depends on the browser: Chrome returns NaN, while Safari compiles with Metal's fast math functions, which clamp the domain (`log(-2)` is `-Inf`, `sqrt(-2)` is `0`, `acos(2)` is `π/2`). Infinities may be replaced with 0. The comparison helpers in `ops_opgen_test_support.ts` are device-aware for this reason; extend them rather than special-casing individual tests.

## Conventions

- The API mirrors PyTorch but uses camelCase: `requiresGrad`, `zeroGrad`, `kaimingUniform_`, `stateDict`. In-place methods keep the trailing underscore.
- Constructors and factories accept either positional arguments or a spec object (`tensor({ data, requiresGrad })`).
- `Tensor` sits at the centre of an import cycle. Modules below it import it with `import type`, and runtime `instanceof` checks use `TensorBase` (`tensor_base.ts`) instead.
- New public symbols must be re-exported from `src/index.ts` (or `src/nn.ts` for `torch.nn`).
- `src/onnx.js` and `src/onnx.d.ts` are generated from `external/onnx.proto`.

## Testing

Tests are `src/*.test.ts`, next to the code. The same files run in two places:

1. **Jest** (`ts-jest`, `jsdom`). There is no `navigator.gpu`, so everything runs on the CPU device through the WGSL-to-JS translation.
2. **A browser**, on the real GPU. `scripts/testgen.ts` regenerates `src/index_tests.ts` to re-export every test file, `webpack.config.tests.js` bundles it to `web/tests/tests.js`, and `web/tests/testfw.js` supplies `test` and `expect`. CI (`.github/workflows/test.yml`) runs both: Jest on Linux, and the browser suite in Chrome on a macOS runner's Metal adapter. Safari is not covered by CI; to check it, build the bundle, serve `web/` over HTTP and open `tests/index.html`.

Because of the second runner, test files must:

- Use only the global `test(name, fn)` and `expect`. No `describe`, hooks, mocks, snapshots or Jest imports.
- Use only the matchers `testfw.js` implements: `toBe`, `toBeCloseTo`, `toBeGreaterThan`, `toBeGreaterThanOrEqual`, `toBeLessThan`, `toBeLessThanOrEqual`, `toBeInstanceOf`, `toBeNaN`, `toBeNull`, `toEqual`, `toHaveLength`, `toThrow`, and `.not`. Add a matcher to `testfw.js` before using a new one.
- Not depend on Node-only APIs or on which device is active.

### PyTorch as ground truth

`src/ops_opgen.test.ts` is generated; do not edit it. `scripts/testgen.ts` writes a Python script covering every op-table kernel, runs it under real PyTorch to record outputs and gradients, and emits one forward and one gradient test per input value. `src/ops_opgen_test_support.ts` runs them and holds the comparison rules.

After changing the op table, run `npm run build-tests` in an environment with PyTorch and commit the regenerated tests. The intermediate `scripts/testgen_tests.py` and its JSON results are gitignored.

To update only selected ops without changing unrelated PyTorch expectations, run `npx ts-node ./scripts/testgen.ts add sub` (replace the op names as needed), then `npx webpack --config webpack.config.tests.js` to rebuild the browser bundle.

For hand-written tests of artisanal ops, take expected values from PyTorch rather than computing them by hand.

#### Installing PyTorch

`testgen.ts` runs `python3` from `PATH`, which must be able to import `torch` and `numpy`. Copilot cloud agent sessions have both preinstalled by `.github/workflows/copilot-setup-steps.yml`. Anywhere else, install the CPU build, which is much smaller than the default CUDA build on Linux; use a venv if your system Python refuses `pip install`:

```sh
pip install torch numpy --index-url https://download.pytorch.org/whl/cpu --extra-index-url https://pypi.org/simple
```

## Adding things

**An elementwise or reduction op:** add an entry to `op_table.ts`, run codegen, run `npm run build-tests` if PyTorch is available, commit the generated files.

**An op that does not fit the table:**

1. Add a `KernelSpec` (and any specialized variants) to `kernels_artisanal.ts`, indexing every binding from `parameters.{binding}Offset`.
2. Add its selection rule to the matching `dispatch_*.ts` family, reusing an existing entry point where one fits.
3. Add an `AutoFunction` to `functions_artisanal.ts` that calls dispatch.
4. Add the public function to `ops_artisanal.ts`, with the `shouldCreateGradient` branch.
5. Add the `Tensor` method in the hand-written part of `tensor.ts`.
6. Add tests with PyTorch-derived expectations.

**A layer:** extend `Module` in the appropriate `nn_*.ts`, hold weights as `Parameter` properties and child modules as properties (both are discovered by enumerating instance properties), use `registerBuffer` for non-trainable state, and export it from `nn.ts`.
