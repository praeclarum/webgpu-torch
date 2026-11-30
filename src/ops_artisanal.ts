import { shouldCreateGradient } from "./autograd";
import { Tensor } from "./tensor";
import type { Deviceish } from "./device";
import type { Dtype } from "./dtype";
import {
    contiguousStridedShape,
    defaultStrides,
    shapesAreEqual,
    type Shape,
    type StridedShape,
    type Strides,
    shapeSize,
    check,
    validateIdx,
    validateDimLength,
    canonicalizeDim,
    computeViewStrides,
    stridedShapeIsDense,
} from "./shape";
import type { TensorData, TensorSpec, MemoryFormat } from "./tensor";
import { KernelParamsInput } from "./kernel";
import { GatherFunction, LinearFunction, MatmulFunction, transposeBackward } from "./functions_artisanal";
import { elementwise } from "./dispatch_elementwise";

export function cat(inputs: Tensor[], dim: number): Tensor {
    throw new Error("cat not implemented yet");
}

/**
 * Copies logical values to independent storage. `preserveFormat` keeps a
 * non-overlapping dense layout; other layouts and `contiguousFormat` produce
 * a contiguous result.
 */
export function clone(
    input: Tensor,
    memoryFormat: MemoryFormat = "preserveFormat"
): Tensor {
    if (shouldCreateGradient(input)) {
        throw new Error("clone gradient not supported yet");
        // return CloneFunction.apply(input);
    }
    if (input.dtype !== "float32") {
        throw new Error(`clone only supports float32 tensors, got ${input.dtype}`);
    }
    if (memoryFormat !== "preserveFormat" && memoryFormat !== "contiguousFormat") {
        throw new Error(`Unsupported clone memory format: ${memoryFormat}`);
    }
    const storageSize = shapeSize(input.shape);
    // Empty tensors count as contiguous whatever their strides, but preserveFormat keeps those strides.
    const fastPath = memoryFormat === "contiguousFormat" || (storageSize > 0 && input.isContiguous);
    if (fastPath || !stridedShapeIsDense(input)) {
        return elementwise("copy", input);
    }
    // Dense permuted and empty layouts are copied as flat storage and keep their strides.
    return elementwise("copy", input.withShape([storageSize], [1])).withShape(input.shape, input.strides);
}

/**
 * Applies a 2D convolution over an input image composed of several input planes.
 *
 * #### Forward
 * ```
 * output[b, o, y, x] = bias[o] + sum(c, ky, kx,
 *     input[b, c, y * sH + ky - padH, x * sW + kx - padW] * weight[o, c, ky, kx])
 * ```
 * Input positions outside the image (padding) contribute zero.
 * Input, weight and bias may be non-contiguous views; they are read in place.
 *
 * @param input input tensor of shape [B, inChannels, iH, iW]
 * @param weight filters of shape [outChannels, inChannels, kH, kW]
 * @param bias optional bias tensor of shape [outChannels]
 * @param stride the stride of the convolving kernel. Can be a single number or a tuple (sH, sW). Default: 1
 * @param padding implicit zero padding on both sides of the input. Can be a single number or a tuple (padH, padW). Default: 0
 *     `padding="valid"` is the same as no padding. `padding="same"` pads the input so the output has the shape as the input.
 *     However, this mode can only be used when `stride` is 1. As in PyTorch, when the total padding is odd
 *     the extra row/column is added at the bottom/right.
 * @returns output tensor of shape [B, outChannels, oH, oW] where
 *     `oH = floor((iH + 2 * padH - kH) / sH) + 1` and likewise for `oW`.
 */
export function conv2d(
    input: Tensor,
    weight: Tensor,
    bias?: Tensor,
    stride?: number | [number, number],
    padding?: number | [number, number] | "valid" | "same"
): Tensor {
    if (shouldCreateGradient(input, weight, bias)) {
        throw new Error("conv2d gradient not supported yet");
    }
    if (input.shape.length !== 4 || weight.shape.length !== 4) {
        throw new Error(
            `Expected image tensor, got ${input.shape} and kernel ${weight.shape}`
        );
    }
    if (input.shape[1] !== weight.shape[1]) {
        throw new Error(
            `Expected number of chennels in input image to match number of channels in kernel, got ${input.shape} and ${weight.shape}`
        );
    }
    const outputChannels = weight.shape[0];
    if (bias !== undefined) {
        if (bias.shape.length !== 1 || bias.shape[0] !== outputChannels) {
            throw new Error(
                `Expected conv2d bias of shape [${outputChannels}], got [${bias.shape}]`
            );
        }
    }
    const [strideY, strideX] = conv2dPair(stride ?? 1, "stride");
    if (strideY < 1 || strideX < 1) {
        throw new Error(
            `conv2d stride must be positive, got [${strideY}, ${strideX}]`
        );
    }
    const inputHeight = input.shape[2];
    const inputWidth = input.shape[3];
    const kernelHeight = weight.shape[2];
    const kernelWidth = weight.shape[3];
    let paddingY: number;
    let paddingX: number;
    if (padding === "same") {
        if (strideY !== 1 || strideX !== 1) {
            throw new Error(
                `conv2d padding="same" requires stride 1, got [${strideY}, ${strideX}]`
            );
        }
        // Extra padding for even kernels goes at the bottom/right, which the
        // kernel's bounds checks handle without an explicit parameter.
        paddingY = Math.floor((kernelHeight - 1) / 2);
        paddingX = Math.floor((kernelWidth - 1) / 2);
    } else if (padding === "valid" || padding === undefined) {
        paddingY = 0;
        paddingX = 0;
    } else if (typeof padding === "string") {
        throw new Error(
            `conv2d padding must be a number, a pair, "valid" or "same", got "${padding}"`
        );
    } else {
        [paddingY, paddingX] = conv2dPair(padding, "padding");
        if (paddingY < 0 || paddingX < 0) {
            throw new Error(
                `conv2d padding must be non-negative, got [${paddingY}, ${paddingX}]`
            );
        }
    }
    const outputHeight = padding === "same"
        ? inputHeight
        : Math.floor((inputHeight + 2 * paddingY - kernelHeight) / strideY) + 1;
    const outputWidth = padding === "same"
        ? inputWidth
        : Math.floor((inputWidth + 2 * paddingX - kernelWidth) / strideX) + 1;
    if (outputHeight < 1 || outputWidth < 1) {
        throw new Error(
            `conv2d kernel [${kernelHeight}, ${kernelWidth}] is larger than padded input [${inputHeight + 2 * paddingY}, ${inputWidth + 2 * paddingX}]`
        );
    }
    const params: KernelParamsInput = {
        batchSize: input.shape[0],
        inputChannels: input.shape[1],
        outputChannels,
        inputHeight,
        inputWidth,
        kernelHeight,
        kernelWidth,
        outputHeight,
        outputWidth,
        strideY,
        strideX,
        paddingY,
        paddingX,
        inputStrideBatch: input.strides[0],
        inputStrideChannel: input.strides[1],
        inputStrideY: input.strides[2],
        inputStrideX: input.strides[3],
        weightStrideOutputChannel: weight.strides[0],
        weightStrideInputChannel: weight.strides[1],
        weightStrideY: weight.strides[2],
        weightStrideX: weight.strides[3],
    };
    const outputShape = [
        input.shape[0],
        outputChannels,
        outputHeight,
        outputWidth,
    ];
    if (bias !== undefined) {
        params.biasStride = bias.strides[0];
        return input.runKernel(
            "conv2d_bias",
            { dtype: input.dtype },
            params,
            [outputShape],
            weight,
            bias
        )[0];
    }
    return input.runKernel(
        "conv2d",
        { dtype: input.dtype },
        params,
        [outputShape],
        weight
    )[0];
}

function conv2dPair(
    value: number | [number, number],
    name: string
): [number, number] {
    const pair: number[] = typeof value === "number" ? [value, value] : value;
    if (
        pair.length !== 2 ||
        !Number.isInteger(pair[0]) ||
        !Number.isInteger(pair[1])
    ) {
        throw new Error(
            `conv2d ${name} must be an integer or a pair of integers, got ${value}`
        );
    }
    return [pair[0], pair[1]];
}

function collapseView(a: Tensor, start: number, end: number): Tensor {
    const newShape = collapseViewHelper(a, start, end);
    if (newShape === null) {
        throw new Error("Attempting to view a collapsed tensor, but no such view exists!");
    }
    return a.withShape(newShape.shape, newShape.strides);
}

function collapse(a: Tensor, start: number, end: number): Tensor {
    // const newShape = collapsedShape(a, start, end);
    throw new Error("collapse not implemented yet");
}

/** Flattens a contiguous range of dims into a 1D tensor.
 *  
 * `flatten`, unlike other shape operators, returns the input tensor on a no-op
 * (unless a 0D tensor is flattened, in which case it's returned in 1D).
 * */
export function flatten(
    a: Tensor,
    startDim: number = 0,
    endDim: number = -1
): Tensor {
    startDim = canonicalizeDim(a.ndim, startDim);
    endDim = canonicalizeDim(a.ndim, endDim);
    // Short-circuits on no-op
    if (startDim == endDim && a.ndim != 0) {
        return a;
    }
    // Tries to take a view
    const newShape = collapseViewHelper(a, startDim, endDim);
    if (newShape !== null) {
        return collapseView(a, startDim, endDim);
    }
    return collapse(a, startDim, endDim);
}

/** Gathers values along an axis specified by dim. */
export function gather(input: Tensor, dim: number, index: Tensor): Tensor {
    if (shouldCreateGradient(input, index)) {
        return GatherFunction.apply(input, dim, index);
    }
    return GatherFunction.forward([input, dim, index]);
}

/**
 * Applies a linear transformation to the incoming data: `y = xA^T + b`.
 * @param input `(*, inFeatures)` where `*` means any number of additional dimensions, including none
 * @param weight `(outFeatures, inFeatures)` or `(inFeatures)`
 * @param bias `(outFeatures)` or `()`
 * @returns `(*, outFeatures)` or `(*)`, based on the shape of the weight
 */
export function linear(input: Tensor, weight: Tensor, bias?: Tensor): Tensor {
    if (input.ndim >= 3) {
        const rows = foldRows(input);
        if (rows !== null) {
            const shape = input.shape.slice(0, -1);
            if (weight.ndim === 2) {
                shape.push(weight.shape[0]);
            }
            return linear(rows, weight, bias).view(shape);
        }
    }
    if (shouldCreateGradient(input, weight, bias)) {
        return LinearFunction.apply(input, weight, bias);
    }
    return LinearFunction.forward([input, weight, bias]);
}

/**
 * Matrix product of two tensors, following `torch.matmul`: 1D operands are
 * vectors and batch dimensions broadcast.
 *
 * As in PyTorch, a batched operand times an unbatched one is computed as a
 * single matrix product of a view with the batch dimensions folded into the
 * rows, when such a view exists, so its gradient is a single product too.
 */
export function matmul(input: Tensor, other: Tensor): Tensor {
    if (input.ndim >= 3 && other.ndim >= 1 && other.ndim <= 2) {
        const rows = foldRows(input);
        if (rows !== null) {
            const shape = input.shape.slice(0, -1);
            if (other.ndim === 2) {
                shape.push(other.shape[1]);
            }
            return matmulUnfolded(rows, other).view(shape);
        }
    } else if (input.ndim === 1 && other.ndim >= 3) {
        const rows = foldRows(transpose(other, -2, -1));
        if (rows !== null) {
            return matmulUnfolded(rows, input).view(other.shape.slice(0, -2).concat(other.shape[other.ndim - 1]));
        }
    }
    return matmulUnfolded(input, other);
}

function matmulUnfolded(input: Tensor, other: Tensor): Tensor {
    if (shouldCreateGradient(input, other)) {
        return MatmulFunction.apply(input, other);
    }
    return MatmulFunction.forward([input, other]);
}

/** Views `input` as a matrix whose rows are all of its rows, or returns null if that needs a copy. */
function foldRows(input: Tensor): Tensor | null {
    const shape = [shapeSize(input.shape.slice(0, -1)), input.shape[input.ndim - 1]];
    const strides = computeViewStrides(input, shape);
    return strides === null ? null : input.withShape(shape, strides);
}

/** Matrix product of two 2D tensors. */
export function mm(input: Tensor, other: Tensor): Tensor {
    if (input.ndim !== 2 || other.ndim !== 2) {
        throw new Error(`Expected 2D tensors, got ${input.shape} and ${other.shape}`);
    }
    return matmulUnfolded(input, other);
}

/** Batched matrix product of 3D tensors with matching batch sizes. */
export function bmm(input: Tensor, other: Tensor): Tensor {
    if (input.ndim !== 3) {
        throw new Error("batch1 must be a 3D tensor");
    }
    if (other.ndim !== 3) {
        throw new Error("batch2 must be a 3D tensor");
    }
    if (input.shape[0] !== other.shape[0] || input.shape[2] !== other.shape[1]) {
        throw new Error(
            `Expected size for first two dimensions of batch2 tensor to be: [${input.shape[0]}, ${input.shape[2]}] but got: [${other.shape[0]}, ${other.shape[1]}].`
        );
    }
    return matmulUnfolded(input, other);
}

export function numel(input: Tensor): number {
    return shapeSize(input.shape);
}

function inferSize(shape: Shape, numel: number): Shape {
    let dim = null;
    let newsize = 1;
    for (let i = 0; i < shape.length; i++) {
        let d = shape[i];
        if (d == -1) {
            check(dim === null, () => "only one dimension can be inferred");
            dim = i;
        } else if (d >= 0) {
            newsize *= d;
        } else {
            check(false, () => `invalid shape dimension ${d}`);
        }
    }
    check(
        numel == newsize ||
            (dim !== null && newsize > 0 && numel % newsize == 0),
        () => `shape '[${shape}]' is invalid for input of size ${numel}`
    );
    if (dim !== null) {
        check(
            newsize != 0,
            () => `cannot reshape tensor of 0 elements into shape ${shape} because the unspecified dimension size -1 can be any 
value and is ambiguous`
        );
        shape[dim] = Math.floor(numel / newsize);
    }
    return shape;
}

function validateCollapseArgs(a: Tensor, start: number, end: number): void {
    const ndim = Math.max(1, a.ndim);
    validateIdx(ndim, start);
    validateIdx(ndim, end);
    check(
        end >= start,
        () =>
            `Attempting to collapse but end, ${end}, is less than start, ${start}`
    );
}
function collapseViewHelper(
    a: Tensor,
    start: number,
    end: number
): StridedShape | null {
    validateCollapseArgs(a, start, end);
    let shape: Shape;
    let strides: Strides;
    if (a.ndim === 0) {
        shape = [1];
        strides = [1];
    } else {
        shape = a.shape;
        strides = a.strides;
    }

    if (a.ndim === 0 || start === end) {
        return { shape, strides };
    }
    let length = shape[end];
    let stride = strides[end];
    for (let idx = end - 1; idx >= start; idx--) {
        if (shape[idx] === 0 || shape[idx + 1] === 0) {
            length = 0;
            stride = 0;
            break;
        }
        if (shape[idx] === 1) {
            continue;
        }
        length *= shape[idx];
        stride = Math.min(stride, strides[idx]);
        if (
            a.numel() > 0 &&
            shape[idx + 1] != 1 &&
            !(strides[idx] === strides[idx + 1] * shape[idx + 1])
        ) {
            return null;
        }
    }
    const newShape = shape
        .slice(0, start)
        .concat([length])
        .concat(shape.slice(end + 1));
    let newStrides = strides
        .slice(0, start)
        .concat([stride])
        .concat(strides.slice(end + 1));
    if (a.numel() === 0) {
        newStrides = defaultStrides(newShape);
    }
    return { shape: newShape, strides: newStrides };
}

function primitiveReshape(a: Tensor, shape: Shape): Tensor {
    throw new Error("Copying reshape not implemented");
}

function reshapeViewHelper(
    a: Tensor,
    shapeInput: Shape,
    allowCopy: boolean = false
): Tensor {
    const shape = inferSize(shapeInput, a.numel());
    const strides = shapesAreEqual(a.shape, shape)
        ? a.strides : computeViewStrides(a, shape);
    if (strides !== null) {
        return a.withShape(shape, strides);
    }
    if (allowCopy) {
        return primitiveReshape(a, shape);
    }
    throw new Error(
        `Cannot view a tensor with shape ${a.shape} and strides ${a.strides} as a tensor with shape ${shape}!`
    );
}

export function reshape(input: Tensor, shape: number[]): Tensor {
    return reshapeViewHelper(input, shape, true);
}

export function squeeze(input: Tensor, dim?: number | number[]): Tensor {
    let dims: number[];
    if (dim === undefined) {
        dims = [];
        for (let i = 0; i < input.shape.length; i++) {
            if (input.shape[i] === 1) {
                dims.push(i);
            }
        }
    } else if (typeof dim === "number") {
        dims = [dim];
    } else {
        dims = dim;
    }
    const inputRank = input.shape.length;
    const minDim = inputRank > 0 ? -inputRank : -1;
    const maxDim = inputRank > 0 ? inputRank - 1 : 0;
    for (let i in dims) {
        let d = dims[i];
        if (d < minDim || d > maxDim) {
            throw new Error(
                `Dimension out of range (expected to be in range of [${minDim}, ${maxDim}], but got ${d})`
            );
        }
        if (d < 0) {
            dims[i] = input.shape.length + d;
        }
    }
    dims.sort();
    const outputShape: Shape = [];
    const outputStrides: number[] = [];
    let j = 0;
    for (let i = 0; i < inputRank; i++) {
        if (j < dims.length && i === dims[j]) {
            if (input.shape[i] !== 1) {
                outputShape.push(input.shape[i]);
                outputStrides.push(input.strides[i]);
            }
            j++;
        } else {
            outputShape.push(input.shape[i]);
            outputStrides.push(input.strides[i]);
        }
    }
    return input.withShape(outputShape, outputStrides);
}

export function t(input: Tensor): Tensor {
    if (input.shape.length !== 2) {
        throw new Error(`Expected 2D tensor, got ${input.shape}`);
    }
    const newShape = input.shape.slice().reverse();
    const newStrides = input.strides.slice().reverse();
    return input.withShape(newShape, newStrides, transposeBackward);
}

/** Returns a view of `input` with dimensions `dim0` and `dim1` swapped. */
export function transpose(input: Tensor, dim0: number, dim1: number): Tensor {
    const d0 = canonicalizeDim(input.ndim, dim0);
    const d1 = canonicalizeDim(input.ndim, dim1);
    const shape = input.shape.slice();
    const strides = input.strides.slice();
    if (d0 !== d1) {
        [shape[d0], shape[d1]] = [shape[d1], shape[d0]];
        [strides[d0], strides[d1]] = [strides[d1], strides[d0]];
    }
    return input.withShape(shape, strides, (ctx, gradient) => [transpose(gradient, d0, d1)]);
}

export function tensor(spec: TensorSpec): Tensor;
export function tensor(
    array: TensorData,
    dtype?: Dtype,
    device?: Deviceish,
    requiresGrad?: boolean
): Tensor;
export function tensor(
    arrayOrSpec: TensorData | TensorSpec,
    dtype?: Dtype,
    device?: Deviceish,
    requiresGrad?: boolean
): Tensor {
    if (arrayOrSpec.hasOwnProperty("data")) {
        return new Tensor(arrayOrSpec as TensorSpec);
    }
    return new Tensor(arrayOrSpec as TensorData, dtype, device, requiresGrad);
}

export function unsqueeze(input: Tensor, dim?: number): Tensor {
    const inputRank = input.shape.length;
    const minDim = inputRank > 0 ? -inputRank - 1 : -2;
    const maxDim = inputRank > 0 ? inputRank + 1 : 2;
    let unsqueezeOutputDim: number;
    if (dim === undefined) {
        unsqueezeOutputDim = 0;
    } else if (dim < minDim || dim >= maxDim) {
        throw new Error(
            `Dimension out of range (expected to be in range of [${minDim}, ${
                maxDim - 1
            }], but got ${dim})`
        );
    } else if (dim < 0) {
        unsqueezeOutputDim = dim + inputRank + 1;
    } else {
        unsqueezeOutputDim = dim;
    }
    const outputShape: Shape = [];
    const outputStrides: number[] = [];
    let inputDim = 0;
    for (let outputDim = 0; outputDim < inputRank + 1; outputDim++) {
        if (outputDim === unsqueezeOutputDim) {
            outputShape.push(1);
            if (outputDim === 0) {
                outputStrides.push(inputRank === 0 ? 1 : input.strides[0] * input.shape[0]);
            } else {
                outputStrides.push(outputStrides[outputDim - 1]);
            }
        } else {
            outputShape.push(input.shape[inputDim]);
            outputStrides.push(input.strides[inputDim]);
            inputDim++;
        }
    }
    return input.withShape(outputShape, outputStrides);
}

export function view(input: Tensor, shape: number[]): Tensor {
    return reshapeViewHelper(input, shape, false);
}
