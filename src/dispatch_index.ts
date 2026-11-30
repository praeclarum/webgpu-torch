import type { Tensor } from "./tensor";
import type { KernelParamsInput } from "./kernel";
import {
    type IndexMapTransform,
    type Shape,
    type StridedShape,
    type Strides,
    defaultStrides,
    elementwiseLayout,
    indexMapLayout,
    limitedLayout,
    shapeSize,
    stridedShapeIsNonOverlapping,
} from "./shape";
import {
    gatherRowsWorkgroup,
    ignoreNothing,
    indexKernelName,
    localSortSize,
    radixBlockSize,
    radixDigits,
    scanBlockSize,
} from "./kernels_artisanal";
import { elementwise } from "./dispatch_elementwise";

const config = {};

/**
 * Below this many output elements per row, `gather` stays on the general
 * kernel: a `gatherRows` workgroup spans `gatherRowsWorkgroup[0]` columns.
 */
const minGatherRowSize = gatherRowsWorkgroup[0] / 2;
/**
 * How `scatterAdd` and `indexAdd` choose between scanning every index entry
 * along the scatter dim for each destination element, in one dispatch,
 * and sorting the entries by destination first: they scan when there are
 * at most `maxLoopEntries` entries, or at most `maxScanEntries` entries and
 * destination elements times entries is at most `maxLoopWork`. The second
 * bound keeps each invocation's loop short: a histogram of millions of
 * entries into a few bins must sort, not run a few very long loops. On CI's Apple GPU, scanning 768
 * entries for each of 1024 × 768 destinations took 13 ms, against 27 ms
 * for atomics and 131 ms sorted, while sorting wins for GPT-2's embedding
 * gradient, which would scan 1024 entries for 50257 × 768 destinations.
 * Tests lower these to cover the sorted path on small tensors.
 */
export const scatterAddTuning = { maxLoopEntries: 4, maxScanEntries: 1024, maxLoopWork: 2 ** 30 };

function scansEntries(destinationSize: number, entries: number): boolean {
    const { maxLoopEntries, maxScanEntries, maxLoopWork } = scatterAddTuning;
    return entries <= maxLoopEntries || (entries <= maxScanEntries && destinationSize * entries <= maxLoopWork);
}

function setParams(params: KernelParamsInput, prefix: string, values: readonly number[], from: number = 0): void {
    for (let dim = from; dim < values.length; dim++) {
        params[prefix + dim] = values[dim];
    }
}

/**
 * The merged shape and per-operand strides with which a kernel walks
 * `operands` over `shape`, of at least one dimension.
 */
function walk(shape: Shape, operands: StridedShape[]): [Shape, Strides[]] {
    const layout = elementwiseLayout(shape, operands);
    if (layout.contiguous) {
        return [[layout.size], operands.map(() => [1])];
    }
    return [layout.shape, layout.strides];
}

/** `strides` with `dim`'s replaced by 0, for an operand that a kernel indexes along `dim` itself. */
function withoutDim(strides: Strides, dim: number): Strides {
    return strides.map((stride, d) => (d === dim ? 0 : stride));
}

/**
 * `output[i] = input[i with dim replaced by index[i]]`, into a new contiguous
 * tensor of `index`'s shape: `gather`, and `indexSelect` and `embedding`
 * given an index view that is expanded along the other dims. `dim` must be
 * canonical, and `index` no larger than `input` along the other dims.
 * Indices outside `[0, input.shape[dim])` read 0.
 *
 * When the innermost merged dim reads contiguous input rows with one index
 * each, as `embedding` does, each output row is a straight row copy.
 */
export function gather(input: Tensor, dim: number, index: Tensor): Tensor {
    const shape = index.shape;
    const [walkShape, [inputStrides, indexStrides]] = walk(shape, [
        { shape, strides: withoutDim(input.strides, dim) },
        index,
    ]);
    const rank = walkShape.length;
    const params: KernelParamsInput = {
        size: shapeSize(shape),
        dimSize: input.shape[dim],
        dimStride: input.strides[dim],
    };
    const inner = rank - 1;
    if (inputStrides[inner] === 1 && indexStrides[inner] === 0 && walkShape[inner] >= minGatherRowSize) {
        params.rowSize = walkShape[inner];
        params.rows = params.size / params.rowSize;
        setParams(params, "shape", walkShape.slice(0, inner), 1);
        setParams(params, "inputStride", inputStrides.slice(0, inner));
        setParams(params, "indexStride", indexStrides.slice(0, inner));
        const name = indexKernelName({ kind: "gatherRows", rank: inner });
        return input.runKernel(name, config, params, [shape], index)[0];
    }
    setParams(params, "shape", walkShape, 1);
    setParams(params, "inputStride", inputStrides);
    setParams(params, "indexStride", indexStrides);
    return input.runKernel(indexKernelName({ kind: "gather", rank }), config, params, [shape], index)[0];
}

/**
 * Reads `input` into a new contiguous tensor through a per-dimension map of
 * output to input coordinates: `flip` reverses each of `dims`; `roll`
 * shifts each of `dims` by its entry in `shifts`, wrapping around, or with
 * no `dims` shifts the flattened tensor by `shifts[0]`. Dims must be
 * canonical. A map that moves nothing is a copy.
 */
export function indexMap(op: "flip" | "roll", input: Tensor, dims: readonly number[], shifts: readonly number[] = []): Tensor {
    const size = input.numel();
    const params: KernelParamsInput = { size };
    if (op === "roll" && dims.length === 0) {
        const shift = size === 0 ? 0 : ((shifts[0] % size) + size) % size;
        if (shift === 0) {
            return elementwise("copy", input);
        }
        const layout = indexMapLayout(input, input.shape.map(() => null));
        const shape = layout.shape.length > 0 ? layout.shape : [1];
        const strides = layout.shape.length > 0 ? layout.strides : [0];
        params.start = size - shift;
        setParams(params, "shape", shape, 1);
        setParams(params, "inputStride", strides);
        const name = indexKernelName({ kind: "map", rank: shape.length, flat: true });
        return input.runKernel(name, config, params, [input.shape])[0];
    }
    const transforms: IndexMapTransform[] = input.shape.map(() => null);
    dims.forEach((dim, i) => {
        if (op === "flip") {
            transforms[dim] = { flip: true };
        } else {
            const previous = transforms[dim];
            const shift = previous === null || previous.flip ? 0 : previous.shift;
            transforms[dim] = { flip: false, shift: shift + shifts[i] };
        }
    });
    const layout = indexMapLayout(input, transforms);
    if (layout.flips.every((flip) => !flip) && layout.starts.every((start) => start === 0)) {
        return elementwise("copy", input);
    }
    const rank = layout.shape.length;
    setParams(params, "shape", layout.shape);
    setParams(params, "inputStride", layout.strides);
    setParams(params, "start", layout.starts);
    setParams(params, "flip", layout.flips.map(Number));
    return input.runKernel(indexKernelName({ kind: "map", rank, flat: false }), config, params, [input.shape])[0];
}

/** Options of `scatter`. */
export interface ScatterOptions {
    /** Write `input`'s storage through its view instead of a new contiguous tensor. */
    inplace: boolean;
    /** Index entries equal to this are skipped, as `embedding`'s `paddingIdx` is. */
    ignoreIndex?: number;
}

/**
 * Scatters `src` along `dim` at `index` into `input` (or a copy of it):
 * for every position `i` of `index`, the destination element at `i` with
 * `dim` replaced by `index[i]` is set to `src[i]` (`"scatter"`) or has
 * `src[i]` added (`"scatterAdd"`). `src` is a tensor viewed to `index`'s
 * shape or, for `"scatter"`, a number. `dim` must be canonical and `index`
 * no larger than `input` along the other dims. Index entries outside
 * `[0, input.shape[dim])` are skipped.
 *
 * `"scatterAdd"` is deterministic: each destination element is computed
 * by one invocation that sums its sources in a fixed order, so repeated
 * indices give bitwise-identical results on every run. When that is
 * little work it scans every entry along `dim` (see `scatterAddTuning`);
 * otherwise the entries are sorted by destination first, in time linear in
 * the entries. For an index shared by
 * every position of the other dims, `indexAdd` sorts the entries once
 * rather than once per position.
 */
export function scatter(
    op: "scatter" | "scatterAdd",
    input: Tensor,
    dim: number,
    index: Tensor,
    src: Tensor | number,
    options: ScatterOptions
): Tensor {
    const { inplace } = options;
    if (inplace && !stridedShapeIsNonOverlapping(input)) {
        throw new Error(
            "unsupported operation: more than one element of the written-to tensor refers to a single memory location. Please clone() the tensor before performing the operation."
        );
    }
    if (index.numel() === 0) {
        return inplace ? input : elementwise("copy", input);
    }
    // An in-place kernel cannot read the storage it writes.
    if (inplace && typeof src === "object" && input.sharesStorageWith(src)) {
        src = elementwise("copy", src);
    }
    if (op === "scatter") {
        return scatterDirect(input, dim, index, src, inplace);
    }
    return scatterAdd(input, dim, index, src as Tensor, inplace, options.ignoreIndex ?? ignoreNothing);
}

function scatterDirect(input: Tensor, dim: number, index: Tensor, src: Tensor | number, inplace: boolean): Tensor {
    const output = inplace ? input : elementwise("copy", input);
    const shape = index.shape;
    const scalar = typeof src === "number";
    const operands: StridedShape[] = [index, { shape, strides: withoutDim(output.strides, dim) }];
    if (!scalar) {
        operands.push(src);
    }
    const [walkShape, [indexStrides, outputStrides, srcStrides]] = walk(shape, operands);
    const params: KernelParamsInput = {
        size: shapeSize(shape),
        dimSize: output.shape[dim],
        dimStride: output.strides[dim],
    };
    setParams(params, "shape", walkShape, 1);
    setParams(params, "indexStride", indexStrides);
    setParams(params, "outputStride", outputStrides);
    const name = indexKernelName({ kind: "scatter", rank: walkShape.length, scalar });
    if (scalar) {
        params.value = src;
        return output.runKernelInplace(name, config, params, index);
    }
    setParams(params, "srcStride", srcStrides);
    return output.runKernelInplace(name, config, params, index, src);
}

function scatterAdd(input: Tensor, dim: number, index: Tensor, src: Tensor, inplace: boolean, ignoreIndex: number): Tensor {
    const shape = input.shape;
    const entries = index.shape[dim];
    const dimSize = shape[dim];
    const limits = shape.map((size, d) => (d === dim ? size : index.shape[d]));
    if (scansEntries(shapeSize(shape), entries)) {
        return accumulate(input, dim, limits, inplace, withoutDim(src.strides, dim), {
            entries,
            indexStrides: withoutDim(index.strides, dim),
            indexDimStride: index.strides[dim],
            srcDimStride: src.strides[dim],
            index,
            src,
            ignoreIndex,
        });
    }
    // Keys number each destination element that the index can reach,
    // `row * dimSize + index[i]` over the rows of the index's other dims.
    const rowShape = index.shape.map((size, d) => (d === dim ? 1 : size));
    const keyStrides = withoutDim(defaultStrides(rowShape).map((stride) => stride * dimSize), dim);
    // Entries are `src` offsets, so the sum reads `src` at them directly.
    const sort = sortEntries(index, { shape: index.shape, strides: keyStrides }, src, (index.numel() / entries) * dimSize, dimSize, ignoreIndex);
    return accumulate(input, dim, limits, inplace, shape.map(() => 0), { keyStrides, entryStride: 1, src, ...sort });
}

/**
 * Adds `src` along `dim` at `index` into `input` (or a copy of it): like
 * `scatterAdd` with an index that is the same for every position of the
 * other dims, as in the gradients of `indexSelect` and `embedding`. `index`
 * may have any shape `S`, and `src` has `input`'s shape with `dim` replaced
 * by `S`: for every position `j` of `S`, `src`'s slice at `j` is added to
 * `input`'s slice at `index[j]` along `dim`. Entries outside
 * `[0, input.shape[dim])`, or equal to `options.ignoreIndex`, are skipped.
 *
 * Deterministic like `scatter("scatterAdd", ...)`, and sorts only the `S`
 * entries, not one copy per slice element.
 */
export function indexAdd(input: Tensor, dim: number, index: Tensor, src: Tensor, options: ScatterOptions): Tensor {
    const { inplace } = options;
    const ignoreIndex = options.ignoreIndex ?? ignoreNothing;
    if (inplace && !stridedShapeIsNonOverlapping(input)) {
        throw new Error(
            "unsupported operation: more than one element of the written-to tensor refers to a single memory location. Please clone() the tensor before performing the operation."
        );
    }
    if (index.numel() === 0) {
        return inplace ? input : elementwise("copy", input);
    }
    if (inplace && input.sharesStorageWith(src)) {
        src = elementwise("copy", src);
    }
    const shape = input.shape;
    const entryRank = index.ndim;
    // `src`'s strides over `input`'s dims, and over the dims of `index`.
    const srcStrides = shape.map((_, d) => (d < dim ? src.strides[d] : d === dim ? 0 : src.strides[d + entryRank - 1]));
    const entryStrides = src.strides.slice(dim, dim + entryRank);
    if (entryRank === 1 && scansEntries(shapeSize(shape), index.shape[0])) {
        return accumulate(input, dim, shape, inplace, srcStrides, {
            entries: index.shape[0],
            indexStrides: shape.map(() => 0),
            indexDimStride: index.strides[0],
            srcDimStride: entryStrides[0],
            index,
            src,
            ignoreIndex,
        });
    }
    // Every slice shares the index, so keys are just index values, and
    // entries are `src` offsets of a slice's elements relative to the slice.
    const zeros = index.shape.map(() => 0);
    const sort = sortEntries(index, { shape: index.shape, strides: zeros }, { shape: index.shape, strides: entryStrides }, shape[dim], shape[dim], ignoreIndex);
    return accumulate(input, dim, shape, inplace, srcStrides, { keyStrides: shape.map(() => 0), entryStride: 1, src, ...sort });
}

/** The operands that `accumulate` sums with the `loop` strategy. */
interface LoopSources {
    entries: number;
    indexStrides: Strides;
    indexDimStride: number;
    srcDimStride: number;
    index: Tensor;
    src: Tensor;
    ignoreIndex: number;
}

/** The operands that `accumulate` sums with the `sorted` strategy. */
interface SortedSources {
    keyStrides: Strides;
    entryStride: number;
    offsets: Tensor;
    entries: Tensor;
    src: Tensor;
}

/**
 * Runs a `scatterAdd` kernel over the destination `input` (in place, or
 * into a new contiguous tensor): each element adds the `src` elements at
 * `srcStrides` over its coordinates plus each of its sources' offsets.
 * Coordinates at or beyond `limits` receive nothing.
 */
function accumulate(
    input: Tensor,
    dim: number,
    limits: Shape,
    inplace: boolean,
    srcStrides: Strides,
    sources: LoopSources | SortedSources
): Tensor {
    const shape = input.shape;
    const sorted = "offsets" in sources;
    const third = sorted ? sources.keyStrides : sources.indexStrides;
    const layout = limitedLayout(shape, limits, [input.strides, srcStrides, third]);
    if (layout.shape.length === 0) {
        layout.shape.push(1);
        layout.limits.push(1);
        layout.strides.forEach((strides) => strides.push(0));
    }
    const [destinationStrides, walkSrcStrides, thirdStrides] = layout.strides;
    const params: KernelParamsInput = {
        size: shapeSize(shape),
        dimInner: shapeSize(shape.slice(dim + 1)),
        dimSize: shape[dim],
    };
    setParams(params, "shape", layout.shape, 1);
    setParams(params, "limit", layout.limits);
    setParams(params, inplace ? "outputStride" : "inputStride", destinationStrides);
    setParams(params, "srcStride", walkSrcStrides);
    let operands: Tensor[];
    if (sorted) {
        setParams(params, "keyStride", thirdStrides);
        params.entryStride = sources.entryStride;
        operands = [sources.offsets, sources.entries, sources.src];
    } else {
        setParams(params, "indexStride", thirdStrides);
        params.entries = sources.entries;
        params.indexDimStride = sources.indexDimStride;
        params.srcDimStride = sources.srcDimStride;
        params.ignoreIndex = sources.ignoreIndex;
        operands = [sources.index, sources.src];
    }
    const name = indexKernelName({ kind: "scatterAdd", rank: layout.shape.length, sorted, inplace });
    if (inplace) {
        return input.runKernelInplace(name, config, params, ...operands);
    }
    return input.runKernel(name, config, params, [shape], ...operands)[0];
}

/**
 * Sorts the entries of `index`, one per position, by key, keeping entries
 * with equal keys in flat order, so that the order never depends on
 * scheduling. An entry's key is `index` plus its `key` stride offset, and
 * its value its `entry` stride offset; entries outside `[0, dimSize)` or
 * equal to `ignoreIndex` sort after every key and are dropped. Up to
 * `localSortSize` entries sort in one workgroup; more take one stable radix
 * pass per 8 bits of key. Every step costs time linear in the entries,
 * however often an index repeats.
 * @returns the offset of each key's entries, then the total, and the sorted entry values
 */
function sortEntries(
    index: Tensor,
    key: StridedShape,
    entry: StridedShape,
    keyCount: number,
    dimSize: number,
    ignoreIndex: number
): { offsets: Tensor; entries: Tensor } {
    const shape = index.shape;
    const [walkShape, [indexStrides, keyStrides, entryStrides]] = walk(shape, [index, key, entry]);
    const size = shapeSize(shape);
    const rank = walkShape.length;
    const params: KernelParamsInput = { size, keyCount, dimSize, ignoreIndex };
    setParams(params, "shape", walkShape, 1);
    setParams(params, "indexStride", indexStrides);
    setParams(params, "keyStride", keyStrides);
    setParams(params, "entryStride", entryStrides);
    let keys: Tensor;
    let values: Tensor;
    if (size <= localSortSize) {
        [keys, values] = index.runKernel(indexKernelName({ kind: "sortLocal", rank }), config, params, [[size], [size]]);
    } else {
        [keys, values] = index.runKernel(indexKernelName({ kind: "sortKeys", rank }), config, params, [[size], [size]]);
        const blocks = Math.ceil(size / radixBlockSize);
        // Keys go up to `keyCount`, which marks dropped entries.
        const bits = 32 - Math.clz32(keyCount);
        for (let shift = 0; shift < bits; shift += 8) {
            const pass = { size, blocks, shift };
            const counts = keys.runKernel(indexKernelName({ kind: "radixHistogram" }), config, pass, [[blocks * radixDigits]])[0];
            [keys, values] = keys.runKernel(indexKernelName({ kind: "radixScatter" }), config, pass, [[size], [size]], values, prefixSums(counts));
        }
    }
    const offsets = keys.runKernel(indexKernelName({ kind: "bounds" }), config, { size, keyCount }, [[keyCount + 1]])[0];
    return { offsets, entries: values };
}

/** The exclusive prefix sums of the `n` uint32 `values`, followed by their total: `n + 1` values. */
export function prefixSums(values: Tensor): Tensor {
    const size = values.numel();
    const blocks = Math.ceil((size + 1) / scanBlockSize);
    const [prefix, sums] = values.runKernel(indexKernelName({ kind: "scan" }), config, { size, blocks }, [[size + 1], [blocks]]);
    if (blocks === 1) {
        return prefix;
    }
    return prefix.runKernel(indexKernelName({ kind: "scanAdd" }), config, { size: size + 1 }, [[size + 1]], prefixSums(sums))[0];
}
