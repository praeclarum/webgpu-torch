import type { Tensor } from "./tensor";
import type { KernelParamsInput } from "./kernel";
import { Shape, computeViewStrides, maxRank, shapeSize, shapesAreEqual } from "./shape";
import { zeros } from "./factories";

const shapeKeys = paramKeys("shape");
const reduceShapeKeys = paramKeys("reduceShape");
const strideKeys = paramKeys("stride");
const noConfig = {};

function paramKeys(prefix: string): string[] {
    return Array.from({ length: maxRank }, (_, dim) => prefix + dim);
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
    if (leadingDims < 0 || rank > maxRank) {
        throw new Error(`Cannot sum [${input.shape}] to [${shape}]`);
    }
    if (input.numel() === 0) {
        return zeros(shape, input.dtype, input.device);
    }
    const params: KernelParamsInput = { size: shapeSize(shape) };
    let reduceSize = 1;
    for (let dim = 0; dim < rank; dim++) {
        const extent = dim < leadingDims ? 1 : shape[dim - leadingDims];
        const inputExtent = input.shape[dim];
        if (extent !== inputExtent && extent !== 1) {
            throw new Error(`Cannot sum [${input.shape}] to [${shape}]`);
        }
        const reduceExtent = extent === inputExtent ? 1 : inputExtent;
        params[shapeKeys[dim]] = extent;
        params[reduceShapeKeys[dim]] = reduceExtent;
        params[strideKeys[dim]] = input.strides[dim];
        reduceSize *= reduceExtent;
    }
    if (reduceSize === 1) {
        const strides = computeViewStrides(input, shape);
        if (strides !== null) {
            return input.withShape(shape, strides);
        }
    }
    params.reduceSize = reduceSize;
    return input.runKernel(`sum_to_${rank}`, noConfig, params, [shape])[0];
}
