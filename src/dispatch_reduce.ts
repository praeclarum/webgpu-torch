import type { Tensor } from "./tensor";
import type { KernelParamsInput } from "./kernel";
import {
    ReductionLayout,
    Shape,
    StridedShape,
    canonicalizeDim,
    computeViewStrides,
    defaultStrides,
    elementwiseLayout,
    maxRank,
    reductionLayout,
    shapesAreEqual,
} from "./shape";
import { reductionKernelName, reductionWorkgroupSize } from "./opgen";
import { setLayoutParams } from "./dispatch_elementwise";
import { zeros } from "./factories";

// Reduction kernels are only generated for float32 (see #34).
const dtype = "float32";
const gradConfig = { dtype };
const gradOperands = ["input", "output", "outputGrad"];

const keptShapeKeys = paramKeys("keptShape");
const keptStrideKeys = paramKeys("keptStride");
const reduceShapeKeys = paramKeys("reduceShape");
const reduceStrideKeys = paramKeys("reduceStride");

function paramKeys(prefix: string): string[] {
    return Array.from({ length: maxRank }, (_, dim) => prefix + dim);
}

/** Enough invocations to keep a GPU busy; more parallelism only adds combining work. */
const targetInvocations = 65536;
/** Elements each invocation should combine before splitting the work further pays off. */
const minElementsPerInvocation = 16;
/** Lanes per output that read a unit-stride row in one coalesced access. */
const coalescedThreads = 32;
/**
 * Most lanes per output when adjacent invocations work on adjacent outputs,
 * leaving enough outputs per workgroup to coalesce.
 */
const maxOuterThreads = 16;
const maxChunks = 1024;
const maxWorkgroupCount = 65535;

/**
 * Reduces `input` with the reduction op named `op` (an op table name) over
 * `dim`: a dimension, a list of distinct dimensions, or all dimensions when
 * omitted or empty. Negative dimensions count from the end. `input` may have
 * any strides. Returns a new contiguous tensor.
 */
export function reduce(op: string, input: Tensor, dim?: number | number[], keepdim: boolean = false): Tensor {
    const dims = reductionDims(input.ndim, dim);
    const layout = reductionLayout(input, dims);
    const outputShape = reducedShape(input.shape, dims, keepdim);
    const { outputSize, reduceSize } = layout;
    const { threads, laneStride, chunks } = planReduction(layout);
    const params: KernelParamsInput = {
        outputSize,
        reduceSize,
        count: reduceSize,
        chunkSize: Math.ceil(reduceSize / chunks),
        chunks,
    };
    setDimParams(params, layout.keptShape, layout.keptStrides, keptShapeKeys, keptStrideKeys);
    setDimParams(params, layout.reduceShape, layout.reduceStrides, reduceShapeKeys, reduceStrideKeys);
    const name = reductionKernelName(op, {
        stage: "reduce",
        kept: layout.keptShape.length,
        reduced: layout.reduceShape.length,
    });
    const config = { dtype, threads, laneStride };
    if (chunks === 1) {
        return input.runKernel(name, config, params, [outputShape])[0];
    }
    const partials = input.runKernel(name, config, params, [[outputSize, chunks]])[0];
    const partialsConfig = { dtype, threads: floorPow2(clamp(chunks / 4, 1, reductionWorkgroupSize)), laneStride: 1 };
    const partialsParams: KernelParamsInput = {
        outputSize,
        reduceSize: chunks,
        count: reduceSize,
        chunkSize: chunks,
        chunks: 1,
        keptStride0: chunks,
        reduceStride0: 1,
    };
    const partialsName = reductionKernelName(op, { stage: "partials" });
    return partials.runKernel(partialsName, partialsConfig, partialsParams, [outputShape])[0];
}

/**
 * Computes the gradient of the reduction op named `op` with respect to
 * `input`, given `output = reduce(op, input, dim, keepdim)` and its gradient.
 */
export function reduceGrad(
    op: string,
    outputGrad: Tensor,
    input: Tensor,
    output: Tensor,
    dim?: number | number[],
    keepdim: boolean = false
): Tensor {
    const dims = reductionDims(input.ndim, dim);
    const keptShape = reducedShape(input.shape, dims, true);
    let count = 1;
    for (const d of dims) {
        count *= input.shape[d];
    }
    const layout = elementwiseLayout(input.shape, [
        input,
        withReducedDims(output, keptShape, dims, keepdim),
        withReducedDims(outputGrad, keptShape, dims, keepdim),
    ]);
    const params: KernelParamsInput = { size: layout.size, count };
    const rank = setLayoutParams(params, layout, gradOperands);
    const name = reductionKernelName(op, { stage: "grad", rank });
    return input.runKernel(name, gradConfig, params, [input.shape], output, outputGrad)[0];
}

/**
 * Sums `input` over the dimensions along which `shape` was broadcast to
 * `input.shape`, the inverse of broadcasting. `input` may have any strides.
 * Returns `input` when the shapes are equal and a view when only leading
 * size-1 dimensions differ.
 */
export function sumTo(input: Tensor, shape: Shape): Tensor {
    if (shapesAreEqual(input.shape, shape)) {
        return input;
    }
    const rank = input.ndim;
    const leadingDims = rank - shape.length;
    if (leadingDims < 0) {
        throw new Error(`Cannot sum [${input.shape}] to [${shape}]`);
    }
    const dims: number[] = [];
    for (let dim = 0; dim < rank; dim++) {
        const extent = dim < leadingDims ? 1 : shape[dim - leadingDims];
        if (extent !== input.shape[dim]) {
            if (extent !== 1) {
                throw new Error(`Cannot sum [${input.shape}] to [${shape}]`);
            }
            dims.push(dim);
        }
    }
    if (input.numel() === 0) {
        return zeros(shape, input.dtype, input.device);
    }
    if (dims.length === 0) {
        const strides = computeViewStrides(input, shape);
        if (strides === null) {
            throw new Error(`Cannot view [${input.shape}] as [${shape}]`);
        }
        return input.withShape(shape, strides);
    }
    return reduce("sum", input, dims, true).withShape(shape, defaultStrides(shape));
}

/** Canonicalizes the `dim` argument of a reduction of a rank-`rank` tensor. */
function reductionDims(rank: number, dim?: number | number[]): number[] {
    if (dim === undefined || (Array.isArray(dim) && dim.length === 0)) {
        return Array.from({ length: rank }, (_, d) => d);
    }
    const dims: number[] = [];
    for (const d of typeof dim === "number" ? [dim] : dim) {
        const canonical = canonicalizeDim(rank, d);
        if (dims.includes(canonical)) {
            throw new Error(`Dimension ${d} appears multiple times in the list of dimensions`);
        }
        dims.push(canonical);
    }
    // A scalar accepts dimension 0 or -1 but has no dimension to reduce.
    return rank === 0 ? [] : dims;
}

function reducedShape(shape: Shape, dims: number[], keepdim: boolean): Shape {
    if (keepdim) {
        return shape.map((extent, d) => (dims.includes(d) ? 1 : extent));
    }
    return shape.filter((_, d) => !dims.includes(d));
}

/** Views a reduction result as having size-1 `dims`, as when it was computed with `keepdim`. */
function withReducedDims(t: StridedShape, keptShape: Shape, dims: number[], keepdim: boolean): StridedShape {
    if (keepdim) {
        return t;
    }
    let i = 0;
    const strides = keptShape.map((_, d) => (dims.includes(d) ? 0 : t.strides[i++]));
    return { shape: keptShape, strides };
}

function setDimParams(
    params: KernelParamsInput,
    shape: Shape,
    strides: number[],
    shapeKeys: string[],
    strideKeys: string[]
): void {
    for (let d = 0; d < shape.length; d++) {
        if (d > 0) {
            params[shapeKeys[d]] = shape[d];
        }
        params[strideKeys[d]] = strides[d];
    }
}

export interface ReductionPlan {
    /** Lanes per output; a power of 2. */
    threads: number;
    /** 1 for adjacent lanes, or the outputs per workgroup for adjacent outputs. See `getReductionKernelSpec`. */
    laneStride: number;
    /** Workgroups per output, each combining a chunk of the reduced elements. */
    chunks: number;
}

/**
 * Picks how many invocations combine each output and how they are arranged
 * so that reads coalesce. Partial results are only produced when there are
 * too few outputs to fill the GPU.
 */
export function planReduction(layout: ReductionLayout): ReductionPlan {
    const { outputSize, reduceSize, keptStrides, reduceStrides } = layout;
    const innerReduceStride = reduceStrides[reduceStrides.length - 1];
    const innerKeptStride = keptStrides.length > 0 ? keptStrides[keptStrides.length - 1] : 0;
    const lanesOuter = innerKeptStride === 1 && innerReduceStride !== 1 && outputSize >= maxOuterThreads;
    const parallelism = clamp(
        Math.min(targetInvocations / outputSize, reduceSize / minElementsPerInvocation),
        1,
        reductionWorkgroupSize * maxChunks
    );
    let threads: number;
    if (lanesOuter) {
        threads = Math.min(maxOuterThreads, floorPow2(parallelism));
    } else {
        threads = floorPow2(parallelism);
        if (innerReduceStride === 1) {
            threads = Math.max(threads, Math.min(coalescedThreads, floorPow2(reduceSize)));
        }
        threads = Math.min(threads, reductionWorkgroupSize);
    }
    while (threads > 1 && Math.ceil((outputSize * threads) / reductionWorkgroupSize) > maxWorkgroupCount) {
        threads /= 2;
    }
    const chunks = Math.min(maxChunks, Math.ceil(parallelism / threads));
    const laneStride = lanesOuter ? reductionWorkgroupSize / threads : 1;
    return { threads, laneStride, chunks };
}

function clamp(x: number, min: number, max: number): number {
    return Math.max(min, Math.min(max, x));
}

function floorPow2(x: number): number {
    return 2 ** Math.floor(Math.log2(Math.max(1, x)));
}
