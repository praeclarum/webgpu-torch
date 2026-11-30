export type Shape = number[];
export type Shapeish = Shape | number;
export type Strides = number[];

export function check(cond: boolean, msgGenerator: () => string) {
    if (!cond) {
        throw new Error(msgGenerator());
    }
}

export interface StridedShape {
    shape: Shape;
    strides: Strides;
}

/**
 * A strided view of storage, as in PyTorch: the element at index `i` is
 * stored `storageOffset + Σ i[d] * strides[d]` elements from the start of
 * the storage. Views share storage, so slicing only changes the geometry.
 */
export interface StridedView extends StridedShape {
    storageOffset: number;
}

/**
 * The first and last storage elements that `view` addresses, or null if it
 * has no elements.
 */
export function stridedViewExtent(view: StridedView): [number, number] | null {
    let first = view.storageOffset;
    let last = view.storageOffset;
    for (let dim = 0; dim < view.shape.length; dim++) {
        if (view.shape[dim] === 0) {
            return null;
        }
        const span = (view.shape[dim] - 1) * view.strides[dim];
        if (span < 0) {
            first += span;
        } else {
            last += span;
        }
    }
    return [first, last];
}

/**
 * The view of `length` elements of `dim` from `start`. Arguments must be
 * canonical: `0 <= start <= start + length <= view.shape[dim]`.
 */
export function narrowView(view: StridedView, dim: number, start: number, length: number): StridedView {
    return sliceView(view, dim, start, length, 1);
}

/** The view of every `step`th of `length` elements of `dim` from `start`. Arguments must be canonical. */
export function sliceView(view: StridedView, dim: number, start: number, length: number, step: number): StridedView {
    const shape = view.shape.slice();
    const strides = view.strides.slice();
    shape[dim] = length;
    strides[dim] *= step;
    return { shape, strides, storageOffset: view.storageOffset + start * view.strides[dim] };
}

/** The view of element `index` of `dim`, which is removed. Arguments must be canonical. */
export function selectView(view: StridedView, dim: number, index: number): StridedView {
    const shape = view.shape.slice();
    const strides = view.strides.slice();
    shape.splice(dim, 1);
    strides.splice(dim, 1);
    return { shape, strides, storageOffset: view.storageOffset + index * view.strides[dim] };
}

/** The view with a new size-1 dimension at `dim`, which must be in `[0, rank]`. */
export function unsqueezeView(view: StridedView, dim: number): StridedView {
    const shape = view.shape.slice();
    const strides = view.strides.slice();
    shape.splice(dim, 0, 1);
    strides.splice(dim, 0, dim < view.shape.length ? view.shape[dim] * view.strides[dim] : 1);
    return { shape, strides, storageOffset: view.storageOffset };
}

/** The view with dimension `i` taken from dimension `dims[i]`; `dims` must be a canonical permutation. */
export function permuteView(view: StridedView, dims: readonly number[]): StridedView {
    return {
        shape: dims.map((d) => view.shape[d]),
        strides: dims.map((d) => view.strides[d]),
        storageOffset: view.storageOffset,
    };
}

/**
 * The view with dimension `dim` split into dimensions of `sizes`, outermost
 * first, which must multiply to its size. Splitting never needs a copy.
 */
export function unflattenView(view: StridedView, dim: number, sizes: readonly number[]): StridedView {
    const strides: Strides = [];
    let stride = view.strides[dim];
    for (let i = sizes.length - 1; i >= 0; i--) {
        strides[i] = stride;
        stride *= sizes[i];
    }
    return {
        shape: [...view.shape.slice(0, dim), ...sizes, ...view.shape.slice(dim + 1)],
        strides: [...view.strides.slice(0, dim), ...strides, ...view.strides.slice(dim + 1)],
        storageOffset: view.storageOffset,
    };
}

/**
 * A range of a dimension, like the Python slice `start:stop:step`:
 * `[start, stop]` or `[start, stop, step]`, with `null` for a part that is
 * left out, or `[]` for the whole dimension. `[1, null]` is `1:`,
 * `[null, -1]` is `:-1`, `[1, 4]` is `1:4` and `[null, null, 2]` is `::2`.
 * Bounds may be negative to count from the end and are clamped to the
 * dimension; the step must be positive, as in PyTorch.
 */
export type Slice =
    | readonly []
    | readonly [start: number | null, stop: number | null]
    | readonly [start: number | null, stop: number | null, step: number | null];

/**
 * One entry of a basic index, like an entry of Python's `tensor[...]`: an
 * integer selects an element of its dimension, which is removed; a `Slice`
 * keeps a range of its dimension; `null` inserts a dimension of size 1; and
 * `"..."` stands for every dimension that no other entry indexes.
 */
export type TensorIndex = number | Slice | null | "...";

/**
 * Canonicalizes `index` into dimension `dim` of `size` elements, which may
 * be negative to count from the end.
 */
export function canonicalizeIndex(size: number, index: number, dim: number): number {
    check(Number.isInteger(index), () => `index must be an integer, got ${index}`);
    check(index >= -size && index < size, () => `index ${index} is out of bounds for dimension ${dim} with size ${size}`);
    return index < 0 ? index + size : index;
}

/**
 * The elements of a dimension of `size` that `slice` keeps, resolved like
 * Python's `slice.indices`: every `step`th of `length` elements from `start`.
 */
export function sliceRange(size: number, slice: Slice): { start: number; length: number; step: number } {
    const parts: readonly (number | null | undefined)[] = slice;
    check(
        [0, 2, 3].includes(parts.length) && parts.every((part) => part == null || Number.isInteger(part)),
        () => `Invalid slice ${describeIndex(slice)}: expected [], [start, stop] or [start, stop, step] of integers, with null for a part that is left out`
    );
    const step = parts[2] ?? 1;
    check(step > 0, () => "slice step must be positive");
    const bound = (part: number | null | undefined, missing: number, lowest: number) =>
        part == null ? missing : Math.min(Math.max(part < 0 ? part + size : part, lowest), size);
    const start = bound(parts[0], 0, 0);
    const stop = bound(parts[1], size, start);
    return { start, length: Math.ceil((stop - start) / step), step };
}

/**
 * The view that `indices` select from `view`, like Python's
 * `tensor[indices]` with basic indexing. Entries index the dimensions in
 * order; dimensions without an entry are kept whole.
 */
export function indexView(view: StridedView, indices: readonly TensorIndex[]): StridedView {
    const rank = view.shape.length;
    const ellipses = indices.filter((entry) => entry === "...").length;
    check(ellipses <= 1, () => "an index can only have a single ellipsis ('...')");
    const indexed = indices.filter((entry) => entry !== null && entry !== "...").length;
    check(indexed <= rank, () => `too many indices for tensor of dimension ${rank}`);
    // `dim` is the dimension of the view being built that the next entry
    // indexes, which is dimension `inputDim` of the input.
    let dim = 0;
    let inputDim = 0;
    for (const entry of indices) {
        if (entry === "...") {
            dim += rank - indexed;
            inputDim += rank - indexed;
        } else if (entry === null) {
            view = unsqueezeView(view, dim++);
        } else if (typeof entry === "number") {
            view = selectView(view, dim, canonicalizeIndex(view.shape[dim], entry, inputDim++));
        } else if (Array.isArray(entry)) {
            const { start, length, step } = sliceRange(view.shape[dim], entry);
            view = sliceView(view, dim++, start, length, step);
            inputDim++;
        } else {
            throw new Error(
                `Invalid index ${describeIndex(entry)}: expected an integer, a slice such as [1, null] or [null, -1, 2], null or "..."`
            );
        }
    }
    return view;
}

/** An index entry as it would be written, for error messages; the entry may be of any type. */
function describeIndex(entry: unknown): string {
    if (Array.isArray(entry)) {
        return `[${entry.map(describeIndex).join(", ")}]`;
    }
    return typeof entry === "string" ? `"${entry}"` : String(entry);
}

/**
 * True if no two indices of the shape address the same element: ordered by
 * stride, each dimension steps past everything the dimensions inside it span.
 */
export function stridedShapeIsNonOverlapping(stridedShape: StridedShape): boolean {
    const { shape, strides } = stridedShape;
    if (shape.some((size) => size === 0)) {
        return true;
    }
    const dims = shape.map((_, dim) => dim).filter((dim) => shape[dim] > 1);
    dims.sort((a, b) => strides[a] - strides[b]);
    let span = 0;
    for (const dim of dims) {
        if (strides[dim] <= span) {
            return false;
        }
        span += (shape[dim] - 1) * strides[dim];
    }
    return true;
}

/**
 * The view of the diagonal of the `dim1`, `dim2` planes, `offset` above the
 * main diagonal, as a new last dimension; both dimensions are removed.
 * Dimensions must be canonical and distinct.
 */
export function diagonalView(view: StridedView, offset: number, dim1: number, dim2: number): StridedView {
    const size1 = view.shape[dim1];
    const size2 = view.shape[dim2];
    const length = Math.max(0, offset >= 0 ? Math.min(size1, size2 - offset) : Math.min(size1 + offset, size2));
    let storageOffset = view.storageOffset;
    // As in PyTorch, an empty diagonal stays at the start of its input.
    if (length > 0) {
        storageOffset += offset >= 0 ? offset * view.strides[dim2] : -offset * view.strides[dim1];
    }
    const shape: Shape = [];
    const strides: Strides = [];
    for (let dim = 0; dim < view.shape.length; dim++) {
        if (dim !== dim1 && dim !== dim2) {
            shape.push(view.shape[dim]);
            strides.push(view.strides[dim]);
        }
    }
    shape.push(length);
    strides.push(view.strides[dim1] + view.strides[dim2]);
    return { shape, strides, storageOffset };
}

export function computeViewStrides(input: StridedShape, shape: Shape): Strides | null {
    if (shapeSize(input.shape) !== shapeSize(shape)) {
        return null;
    }
    if (shapeSize(input.shape) === 0 || input.shape.length === 0) {
        return defaultStrides(shape);
    }
    const strides = Array(shape.length).fill(0);
    let viewDim = shape.length - 1;
    let chunkStride = input.strides[input.shape.length - 1];
    let chunkSize = 1;
    let viewSize = 1;
    for (let dim = input.shape.length - 1; dim >= 0; dim--) {
        chunkSize *= input.shape[dim];
        if (dim === 0 || (input.shape[dim - 1] !== 1 &&
            input.strides[dim - 1] !== chunkSize * chunkStride)) {
            while (viewDim >= 0 && (viewSize < chunkSize || shape[viewDim] === 1)) {
                strides[viewDim] = viewSize * chunkStride;
                viewSize *= shape[viewDim];
                viewDim--;
            }
            if (viewSize !== chunkSize) {
                return null;
            }
            if (dim > 0) {
                chunkStride = input.strides[dim - 1];
                chunkSize = 1;
                viewSize = 1;
            }
        }
    }
    return viewDim === -1 ? strides : null;
}

export function getShape(shapeish: Shapeish): Shape {
    if (typeof shapeish === "number") {
        return [shapeish];
    } else {
        return shapeish;
    }
}

export function shapeSize(shape: Shape): number {
    if (shape.length === 0) {
        return 1;
    } else if (shape.length === 1) {
        return shape[0];
    } else {
        return shape.reduce((a, b) => a * b);
    }
}

export function shapesAreEqual(a: Shape, b: Shape): boolean {
    if (a.length !== b.length) {
        return false;
    }
    for (let i = 0; i < a.length; i++) {
        if (a[i] !== b[i]) {
            return false;
        }
    }
    return true;
}

export function defaultStrides(shape: Shape): Strides {
    const strides = [];
    let stride = 1;
    for (let i = shape.length - 1; i >= 0; i--) {
        strides[i] = stride;
        stride *= Math.max(1, shape[i]);
    }
    return strides;
}

export function contiguousStridedShape(shape: Shape): StridedShape {
    const strides = defaultStrides(shape);
    return { shape, strides };
}

export function stridedShapeIsContiguous(stridedShape: StridedShape): boolean {
    const { shape, strides } = stridedShape;
    let stride = 1;
    for (let i = shape.length - 1; i >= 0; i--) {
        if (strides[i] !== stride) {
            return false;
        }
        stride *= shape[i];
    }
    return true;
}

/**
 * True if the view addresses every element of a contiguous block of storage
 * exactly once, in any dimension order (a permutation of a contiguous layout).
 */
export function stridedShapeIsDense(stridedShape: StridedShape): boolean {
    const { shape, strides } = stridedShape;
    if (shape.some((size) => size === 0)) {
        return true;
    }
    const dims = shape.map((_, dim) => dim).filter((dim) => shape[dim] > 1);
    dims.sort((a, b) => strides[a] - strides[b]);
    let stride = 1;
    for (const dim of dims) {
        if (strides[dim] !== stride) {
            return false;
        }
        stride *= shape[dim];
    }
    return true;
}

/** The shape that `a` and `b` broadcast to, following PyTorch's rules. */
export function broadcastShape(a: Shape, b: Shape): Shape {
    const rank = Math.max(a.length, b.length);
    const shape: Shape = new Array(rank);
    for (let dim = 0; dim < rank; dim++) {
        const aDim = dim - rank + a.length;
        const bDim = dim - rank + b.length;
        const aSize = aDim < 0 ? 1 : a[aDim];
        const bSize = bDim < 0 ? 1 : b[bDim];
        if (aSize !== bSize && aSize !== 1 && bSize !== 1) {
            throw new Error(
                `The size of tensor a (${aSize}) must match the size of tensor b (${bSize}) at non-singleton dimension ${dim}`
            );
        }
        shape[dim] = aSize === 1 ? bSize : aSize;
    }
    return shape;
}

/** Maximum tensor rank supported by views and kernels. */
export const maxRank = 8;

/**
 * How an elementwise kernel walks its operands.
 *
 * Elements are visited in the row-major order of the (contiguous) output.
 * Size-1 dimensions are dropped and adjacent dimensions that are contiguous
 * with each other in every operand are merged, so most views collapse to a
 * low rank and fully contiguous operands collapse to a flat index.
 */
export interface ElementwiseLayout {
    /** Iteration shape after dropping and merging dimensions. */
    shape: Shape;
    /** Strides of each operand over `shape`. Broadcast dimensions have stride 0. */
    strides: Strides[];
    size: number;
    /** Every operand can be read at the flat output index. `shape` and `strides` are unused. */
    contiguous: boolean;
}

/**
 * Analyzes how `operands` are read when computing an elementwise result of
 * `shape`. Each operand must broadcast to `shape`; it may also have extra
 * leading dimensions of size 1.
 */
export function elementwiseLayout(shape: Shape, operands: StridedShape[]): ElementwiseLayout {
    const rank = shape.length;
    const size = shapeSize(shape);
    let contiguous = true;
    for (const operand of operands) {
        const offset = rank - operand.shape.length;
        for (let dim = 0; dim < operand.shape.length; dim++) {
            const extent = dim + offset < 0 ? 1 : shape[dim + offset];
            if (operand.shape[dim] !== extent) {
                contiguous = false;
                if (operand.shape[dim] !== 1) {
                    throw new Error(
                        `Shape [${operand.shape}] cannot be broadcast to [${shape}]`
                    );
                }
            }
        }
        contiguous = contiguous &&
            shapeSize(operand.shape) === size &&
            stridedShapeIsContiguous(operand);
    }
    if (contiguous || size === 0) {
        return { shape, strides: [], size, contiguous: true };
    }
    const [mergedShape, mergedStrides] = mergeBroadcastDims(shape, operands);
    if (mergedShape.length > maxRank) {
        throw new Error(
            `Elementwise operations support at most ${maxRank} dimensions; [${shape}] has ${mergedShape.length} that cannot be merged`
        );
    }
    contiguous = mergedShape.length === 0 ||
        (mergedShape.length === 1 && mergedStrides.every((s) => s[0] === 1));
    return { shape: mergedShape, strides: mergedStrides, size, contiguous };
}

/**
 * Drops the size-1 dimensions of `shape` and merges each dimension into the
 * one inside it when every operand steps over both seamlessly. Operands
 * broadcast to `shape`.
 * @returns the merged shape, outermost first, and each operand's strides over it
 */
function mergeBroadcastDims(shape: Shape, operands: StridedShape[]): [Shape, Strides[]] {
    const rank = shape.length;
    const mergedShape: number[] = [];
    const mergedStrides: number[][] = operands.map(() => []);
    for (let dim = rank - 1; dim >= 0; dim--) {
        const extent = shape[dim];
        if (extent === 1) {
            continue;
        }
        const inner = mergedShape.length - 1;
        let merge = inner >= 0;
        for (let i = 0; merge && i < operands.length; i++) {
            merge = operandStride(operands[i], rank, dim) ===
                mergedShape[inner] * mergedStrides[i][inner];
        }
        if (merge) {
            mergedShape[inner] *= extent;
        } else {
            mergedShape.push(extent);
            for (let i = 0; i < operands.length; i++) {
                mergedStrides[i].push(operandStride(operands[i], rank, dim));
            }
        }
    }
    mergedShape.reverse();
    for (const strides of mergedStrides) {
        strides.reverse();
    }
    return [mergedShape, mergedStrides];
}

/**
 * How a reduction kernel walks its input.
 *
 * Outputs are numbered in the row-major order of the kept dimensions, so the
 * output is contiguous whether or not reduced dimensions are kept. Size-1
 * dimensions are dropped and neighbouring dimensions that the input steps
 * over seamlessly are merged. Reduced dimensions are visited in order of
 * decreasing stride, which only affects the order of float accumulation.
 */
export interface ReductionLayout {
    /** Merged kept dimensions, outermost first. Empty when one value is produced. */
    keptShape: Shape;
    keptStrides: Strides;
    /** Merged reduced dimensions, outermost first. Never empty. */
    reduceShape: Shape;
    reduceStrides: Strides;
    outputSize: number;
    /** The number of input elements combined into each output. */
    reduceSize: number;
}

/**
 * Analyzes how `input` is read when reducing it over `dims`, which must be
 * distinct and in range.
 */
export function reductionLayout(input: StridedShape, dims: number[]): ReductionLayout {
    const reduced = input.shape.map(() => false);
    for (const dim of dims) {
        reduced[dim] = true;
    }
    const kept: [number, number][] = [];
    const reduce: [number, number][] = [];
    let outputSize = 1;
    let reduceSize = 1;
    for (let dim = 0; dim < input.shape.length; dim++) {
        const extent = input.shape[dim];
        if (reduced[dim]) {
            reduceSize *= extent;
        } else {
            outputSize *= extent;
        }
        if (extent !== 1) {
            (reduced[dim] ? reduce : kept).push([extent, input.strides[dim]]);
        }
    }
    reduce.sort((a, b) => b[1] - a[1]);
    const [keptShape, keptStrides] = mergeDims(kept);
    const [reduceShape, reduceStrides] = mergeDims(reduce);
    if (reduceShape.length === 0) {
        reduceShape.push(1);
        reduceStrides.push(0);
    }
    return { keptShape, keptStrides, reduceShape, reduceStrides, outputSize, reduceSize };
}

/** Merges each `[extent, stride]` dimension, outermost first, into the one inside it when it is seamless. */
function mergeDims(dims: [number, number][]): [Shape, Strides] {
    const shape: number[] = [];
    const strides: number[] = [];
    for (let i = dims.length - 1; i >= 0; i--) {
        const [extent, stride] = dims[i];
        const inner = shape.length - 1;
        if (inner >= 0 && stride === shape[inner] * strides[inner]) {
            shape[inner] *= extent;
        } else {
            shape.push(extent);
            strides.push(stride);
        }
    }
    return [shape.reverse(), strides.reverse()];
}

function operandStride(operand: StridedShape, rank: number, dim: number): number {
    const operandDim = dim - rank + operand.shape.length;
    return operandDim < 0 || operand.shape[operandDim] === 1 ? 0 : operand.strides[operandDim];
}

export function broadcastShapes(
    aInput: StridedShape,
    bInput: StridedShape
): {
    output: StridedShape;
    a: StridedShape;
    b: StridedShape;
} {
    const aShape = aInput.shape.slice();
    const bShape = bInput.shape.slice();
    const aStrides = aInput.strides.slice();
    const bStrides = bInput.strides.slice();

    const padFront = (shape: number[], strides: number[], length: number) => {
        while (shape.length < length) {
            shape.unshift(1);
            strides.unshift(0);
        }
    };

    // Pad shapes to the same length by putting 1's in front
    const maxLength = Math.max(aShape.length, bShape.length);
    padFront(aShape, aStrides, maxLength);
    padFront(bShape, bStrides, maxLength);

    const outputShape: number[] = [];
    for (let dim = 0; dim < maxLength; dim++) {
        if (aShape[dim] === 1 || bShape[dim] === 1) {
            outputShape[dim] = Math.max(aShape[dim], bShape[dim]);
            if (aShape[dim] === 1) {
                aStrides[dim] = 0;
            }
            if (bShape[dim] === 1) {
                bStrides[dim] = 0;
            }
        } else if (aShape[dim] === bShape[dim]) {
            outputShape[dim] = aShape[dim];
        } else {
            throw new Error(
                "The size of tensor a (" +
                    aShape[dim] +
                    ") must match the size of tensor b (" +
                    bShape[dim] +
                    ") at non-singleton dimension " +
                    dim
            );
        }
    }

    return {
        output: contiguousStridedShape(outputShape),
        a: { shape: aShape, strides: aStrides },
        b: { shape: bShape, strides: bStrides },
    };
}

/**
 * How `a @ b` is computed, following `torch.matmul`: a 1D `a` is a row
 * vector, a 1D `b` is a column vector, and batch dimensions broadcast.
 * Every product is a (possibly batched) `m`×`k` by `k`×`n` matrix product
 * written to a contiguous output.
 */
export interface MatmulLayout {
    /** Shape of the result. Dimensions added to 1D operands are removed. */
    outputShape: Shape;
    /** Broadcast batch dimensions after dropping and merging, outermost first. Empty for one product. */
    batchShape: Shape;
    /** Strides of `a` and `b` over `batchShape`. Broadcast dimensions have stride 0. */
    aBatchStrides: Strides;
    bBatchStrides: Strides;
    batchSize: number;
    m: number;
    n: number;
    k: number;
    /** Strides of `a` over `m` and `k`. */
    aStrides: [number, number];
    /** Strides of `b` over `k` and `n`. */
    bStrides: [number, number];
}

/** Analyzes `a @ b`. Throws if the shapes cannot be multiplied. */
export function matmulLayout(a: StridedShape, b: StridedShape): MatmulLayout {
    const aRank = a.shape.length;
    const bRank = b.shape.length;
    if (aRank === 0 || bRank === 0) {
        throw new Error(
            `both arguments to matmul need to be at least 1D, but they are ${aRank}D and ${bRank}D`
        );
    }
    const m = aRank === 1 ? 1 : a.shape[aRank - 2];
    const k = a.shape[aRank - 1];
    const bk = bRank === 1 ? b.shape[0] : b.shape[bRank - 2];
    const n = bRank === 1 ? 1 : b.shape[bRank - 1];
    if (k !== bk) {
        if (bRank === 1) {
            throw new Error(
                aRank === 1
                    ? `inconsistent tensor size, expected tensor [${k}] and src [${bk}] to have the same number of elements, but got ${k} and ${bk} elements respectively`
                    : `size mismatch, got input (${m}), mat (${m}x${k}), vec (${bk})`
            );
        }
        throw new Error(`mat1 and mat2 shapes cannot be multiplied (${m}x${k} and ${bk}x${n})`);
    }
    const aBatch = { shape: a.shape.slice(0, -2), strides: a.strides.slice(0, -2) };
    const bBatch = { shape: b.shape.slice(0, -2), strides: b.strides.slice(0, -2) };
    const broadcastBatch = broadcastShape(aBatch.shape, bBatch.shape);
    const [batchShape, [aBatchStrides, bBatchStrides]] = mergeBroadcastDims(broadcastBatch, [aBatch, bBatch]);
    const outputShape = broadcastBatch.slice();
    if (aRank > 1) {
        outputShape.push(m);
    }
    if (bRank > 1) {
        outputShape.push(n);
    }
    return {
        outputShape,
        batchShape,
        aBatchStrides,
        bBatchStrides,
        batchSize: shapeSize(broadcastBatch),
        m,
        n,
        k,
        aStrides: [aRank === 1 ? 0 : a.strides[aRank - 2], a.strides[aRank - 1]],
        bStrides: bRank === 1 ? [b.strides[0], 0] : [b.strides[bRank - 2], b.strides[bRank - 1]],
    };
}

/**
 * How an output index maps to an input index along one dimension of an
 * index-map kernel (`flip`, `roll`): input coordinate `start - p` when
 * `flip`, otherwise `(p + start) mod size`, for output coordinate `p`.
 */
export interface IndexMapLayout {
    /** Merged dimensions, outermost first. */
    shape: Shape;
    /** Input strides over `shape`. */
    strides: Strides;
    starts: number[];
    flips: boolean[];
}

/** One dimension's map for `indexMapLayout`: reversed, rolled by `shift`, or the identity (`null`). */
export type IndexMapTransform = { flip: true } | { flip: false; shift: number } | null;

/**
 * Analyzes how a contiguous output of `input`'s shape reads `input` when
 * each dimension is transformed by `transforms[dim]`. Size-1 dimensions are
 * dropped, rolls by a multiple of the size become the identity, and
 * neighbouring dimensions merge when the input steps over both seamlessly
 * and both are the identity or both are flipped.
 */
export function indexMapLayout(input: StridedShape, transforms: readonly IndexMapTransform[]): IndexMapLayout {
    const layout: IndexMapLayout = { shape: [], strides: [], starts: [], flips: [] };
    // Built innermost first, then reversed; `roll` marks dimensions that cannot merge.
    const rolls: boolean[] = [];
    for (let dim = input.shape.length - 1; dim >= 0; dim--) {
        const size = input.shape[dim];
        const stride = input.strides[dim];
        if (size === 1) {
            continue;
        }
        const transform = transforms[dim];
        const flip = transform !== null && transform.flip;
        const start = transform === null || transform.flip ? 0 : (size - (((transform.shift % size) + size) % size)) % size;
        const roll = !flip && start !== 0;
        const inner = layout.shape.length - 1;
        if (inner >= 0 && !roll && !rolls[inner] && flip === layout.flips[inner] &&
            stride === layout.shape[inner] * layout.strides[inner]) {
            layout.shape[inner] *= size;
        } else {
            layout.shape.push(size);
            layout.strides.push(stride);
            layout.starts.push(start);
            layout.flips.push(flip);
            rolls.push(roll);
        }
    }
    for (let i = 0; i < layout.shape.length; i++) {
        if (layout.flips[i]) {
            layout.starts[i] = layout.shape[i] - 1;
        }
    }
    layout.shape.reverse();
    layout.strides.reverse();
    layout.starts.reverse();
    layout.flips.reverse();
    return layout;
}

/**
 * How a kernel walks a row-major iteration space in which coordinates at or
 * beyond a limit are invalid, as when a scatter's index covers only part of
 * its destination.
 */
export interface LimitedLayout {
    /** Merged dimensions, outermost first. */
    shape: Shape;
    /** Strides of each operand over `shape`. */
    strides: Strides[];
    /** The first invalid coordinate of each dimension of `shape`. */
    limits: Shape;
}

/**
 * Drops the size-1 dimensions of `shape` and merges each dimension into the
 * one inside it when every operand steps over both seamlessly and the inner
 * one is valid throughout. `limits[dim]` must be in `[1, shape[dim]]`, and
 * `strides` holds each operand's strides over `shape`.
 */
export function limitedLayout(shape: Shape, limits: Shape, strides: Strides[]): LimitedLayout {
    const layout: LimitedLayout = { shape: [], strides: strides.map(() => []), limits: [] };
    for (let dim = shape.length - 1; dim >= 0; dim--) {
        const extent = shape[dim];
        if (extent === 1) {
            continue;
        }
        const inner = layout.shape.length - 1;
        let merge = inner >= 0 && layout.limits[inner] === layout.shape[inner];
        for (let i = 0; merge && i < strides.length; i++) {
            merge = strides[i][dim] === layout.shape[inner] * layout.strides[i][inner];
        }
        if (merge) {
            layout.limits[inner] = limits[dim] * layout.shape[inner];
            layout.shape[inner] *= extent;
        } else {
            layout.shape.push(extent);
            layout.limits.push(limits[dim]);
            for (let i = 0; i < strides.length; i++) {
                layout.strides[i].push(strides[i][dim]);
            }
        }
    }
    layout.shape.reverse();
    layout.limits.reverse();
    for (const s of layout.strides) {
        s.reverse();
    }
    return layout;
}

export function validateIdx(rank: number, idx: number): void {
    check(
        (idx >= 0 && idx < rank) || (idx === 0),
        () => `index ${idx} is out of bounds for dimension ${rank}`,
    );
}
export function validateDimLength(length: number): void {
    check(length >= 0, () => `dimension length ${length} must be non-negative`);
}

export function canonicalizeDim(rank: number, idx: number, wrapScalar: boolean = true): number {
    if (rank < 0) {
        throw new Error(`Rank must be non-negative, got ${rank}`);
    }
    if (rank === 0) {
        if (!wrapScalar) {
            throw new Error(`Dimension specified as ${idx} but tensor has no dimensions`);
        }
        rank = 1;
    }
    if (idx >0 && idx < rank) {
        return idx;
    }
    let _idx: number;
    if (idx < 0) {
        _idx = idx + rank;
    }
    else {
        _idx = idx;
    }
    if (_idx < 0 || _idx >= rank) {
        throw new Error(`Dimension out of range (expected to be in range of [${-rank}, ${rank}), but got ${idx})`);
    }
    return _idx;
}
