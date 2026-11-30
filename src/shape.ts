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
    // Walk from the innermost dimension, merging each dimension into the
    // one inside it when every operand steps over it seamlessly.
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

export function reshapeBatchedMatmul(tensor: StridedShape): StridedShape {
    const inputShape = tensor.shape;
    const inputStrides = tensor.strides;

    if (inputShape.length < 3) {
        throw new Error("Input tensor must be at least 3D");
    }

    let batchSize = 1;
    for (let i = 0; i < inputShape.length - 2; i++) {
        batchSize *= inputShape[i];
    }

    const newShape = [batchSize].concat(inputShape.slice(inputShape.length - 2));
    const newStrides = [
        inputStrides[inputStrides.length - 3],
        inputStrides[inputStrides.length - 2],
        inputStrides[inputStrides.length - 1],
    ];

    return {
        shape: newShape,
        strides: newStrides,
    };
}

/**
 * If the first argument is 1-dimensional,
 * a 1 is prepended to its dimension for the purpose of the batched matrix multiply and removed after.
 * If the second argument is 1-dimensional,
 * a 1 is appended to its dimension for the purpose of the batched matrix multiple and removed after.
 * The non-matrix (i.e. batch) dimensions are broadcasted (and thus must be broadcastable).
 *
 * For example,
 *
 * if input is a (j×1×n×n) tensor and other is a (k×n×n) tensor, out will be a (j×k×n×n) tensor.
 * Note that the broadcasting logic only looks at the batch dimensions when determining if the inputs are broadcastable,
 * and not the matrix dimensions.
 *
 * For example,
 *
 * if input is a (j×1×n×m) tensor and other is a (k×m×p) tensor,
 * these inputs are valid for broadcasting even though the final two dimensions (i.e. the matrix dimensions) are different.
 * out will be a (j×k×n×p) tensor.
 * @param input The first tensor to be multiplied
 * @param other The second tensor to be multiplied
 * @returns The shapes and strides of the inputs and the output
 */
export function broadcastBatchedMatmul(
    input: StridedShape,
    other: StridedShape
): {
    output: StridedShape;
    a: StridedShape;
    b: StridedShape;
} {
    const inputShape = input.shape.slice();
    const inputStrides = input.strides.slice();
    const otherShape = other.shape.slice();
    const otherStrides = other.strides.slice();

    if (inputShape.length < 2 && otherShape.length < 2) {
        throw new Error(
            `Expected at least 2D tensors for matmul broadcast, got ${inputShape} and ${otherShape}`
        );
    }

    const padFront = (shape: number[], strides: number[], length: number) => {
        while (shape.length < length) {
            shape.unshift(1);
            strides.unshift(0);
        }
    };

    let squeezeOutput: number | null = null;
    if (inputShape.length === 1) {
        inputShape.unshift(1);
        inputStrides.unshift(0);
        squeezeOutput = -2;
    } else if (otherShape.length === 1) {
        otherShape.push(1);
        otherStrides.push(0);
        squeezeOutput = -1;
    }

    // Pad shapes to the same length by putting 1's in front
    const maxLength = Math.max(inputShape.length, otherShape.length);
    padFront(inputShape, inputStrides, maxLength);
    padFront(otherShape, otherStrides, maxLength);

    const outputShape: number[] = [];
    for (let dim = 0; dim < inputShape.length - 2; dim++) {
        if (inputShape[dim] === 1 || otherShape[dim] === 1) {
            outputShape[dim] = Math.max(inputShape[dim], otherShape[dim]);
            if (inputShape[dim] === 1) {
                inputStrides[dim] = 0;
            }
            if (otherShape[dim] === 1) {
                otherStrides[dim] = 0;
            }
        } else if (inputShape[dim] === otherShape[dim]) {
            outputShape[dim] = inputShape[dim];
        } else {
            throw new Error(
                "The size of tensor a (" +
                    inputShape[dim] +
                    ") must match the size of tensor b (" +
                    otherShape[dim] +
                    ") at non-singleton dimension " +
                    dim
            );
        }
    }
    outputShape.push(inputShape[inputShape.length - 2]);
    outputShape.push(otherShape[otherShape.length - 1]);
    if (squeezeOutput !== null) {
        outputShape.splice(squeezeOutput, 1);
    }

    return {
        output: contiguousStridedShape(outputShape),
        a: { shape: inputShape, strides: inputStrides },
        b: { shape: otherShape, strides: otherStrides },
    };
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
