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
    type StridedView,
    diagonalView,
    narrowView,
    selectView,
    sliceView,
    stridedShapeIsContiguous,
    stridedShapeIsNonOverlapping,
    stridedViewExtent,
    unsqueezeView,
} from "./shape";
import type { TensorData, TensorSpec, MemoryFormat } from "./tensor";
import { KernelParamsInput } from "./kernel";
import {
    CatFunction,
    GatherFunction,
    LinearFunction,
    MatmulFunction,
    isSkippedByCat,
    selectionBackward,
    transposeBackward,
} from "./functions_artisanal";
import { elementwise } from "./dispatch_elementwise";
import { viewableStorageSize } from "./graph";

/**
 * Concatenates `tensors` along `dim`. They must have the same dtype and
 * device, and the same shape except along `dim`; as in PyTorch, 1D tensors
 * with no elements are ignored. Each tensor is copied into its slice of a
 * new contiguous output, with no other temporaries.
 */
export function cat(tensors: Tensor[], dim: number = 0): Tensor {
    check(tensors.length > 0, () => "cat(): expected a non-empty list of Tensors");
    const parts = tensors.filter((t) => !isSkippedByCat(t));
    const first = parts.length > 0 ? parts[0] : tensors[0];
    const d = canonicalizeDim(first.ndim, dim);
    for (let i = 0; i < tensors.length; i++) {
        const t = tensors[i];
        check(t.dtype === first.dtype, () => `cat(): expected all tensors to have dtype ${first.dtype}, but tensor ${i} has dtype ${t.dtype}`);
        check(t.device === first.device, () => `cat(): expected all tensors to be on the same device, but tensor ${i} is on ${t.device.id}`);
        if (isSkippedByCat(t)) {
            continue;
        }
        check(t.ndim === first.ndim, () => `Tensors must have same number of dimensions: got ${first.ndim} and ${t.ndim}`);
        for (let j = 0; j < t.ndim; j++) {
            check(
                j === d || t.shape[j] === first.shape[j],
                () => `Sizes of tensors must match except in dimension ${d}. Expected size ${first.shape[j]} but got size ${t.shape[j]} for tensor number ${i} in the list.`
            );
        }
    }
    if (shouldCreateGradient(...tensors)) {
        return CatFunction.apply(d, ...tensors);
    }
    return CatFunction.forward([d, ...tensors]);
}

/** Concatenates `tensors`, which must all have the same shape, along a new dimension `dim`. */
export function stack(tensors: Tensor[], dim: number = 0): Tensor {
    check(tensors.length > 0, () => "stack expects a non-empty TensorList");
    const shape = tensors[0].shape;
    for (let i = 1; i < tensors.length; i++) {
        check(
            shapesAreEqual(tensors[i].shape, shape),
            () => `stack expects each tensor to be equal size, but got [${shape}] at entry 0 and [${tensors[i].shape}] at entry ${i}`
        );
    }
    const d = canonicalizeDim(shape.length + 1, dim);
    return cat(tensors.map((t) => unsqueeze(t, d)), d);
}

/**
 * A view of `input` with the geometry that `select` computes from
 * `input`'s, keeping some of its elements. Its gradient flows back through
 * the same selection.
 */
function selection(input: Tensor, select: (view: StridedView) => StridedView): Tensor {
    return input.withView(select(input), selectionBackward(select));
}

function checkIntegers(op: string, values: { [name: string]: number }): void {
    for (const name in values) {
        check(Number.isInteger(values[name]), () => `${op}(): ${name} must be an integer, got ${values[name]}`);
    }
}

/**
 * The view of `length` elements of `dim` from `start`, which may be
 * negative to count from the end. Shares `input`'s storage.
 */
export function narrow(input: Tensor, dim: number, start: number, length: number): Tensor {
    check(input.ndim > 0, () => "narrow() cannot be applied to a 0-dim tensor.");
    checkIntegers("narrow", { start, length });
    const d = canonicalizeDim(input.ndim, dim);
    const size = input.shape[d];
    check(start >= -size && start <= size, () => `start out of range (expected to be in range of [${-size}, ${size}], but got ${start})`);
    check(length >= 0, () => "narrow(): length must be non-negative.");
    const s = start < 0 ? start + size : start;
    check(s + length <= size, () => `start (${s}) + length (${length}) exceeds dimension size (${size}).`);
    return selection(input, (view) => narrowView(view, d, s, length));
}

/**
 * The view of element `index` of `dim`, which may be negative to count
 * from the end, with `dim` removed. Shares `input`'s storage.
 */
export function select(input: Tensor, dim: number, index: number): Tensor {
    check(input.ndim > 0, () => "select() cannot be applied to a 0-dim tensor.");
    checkIntegers("select", { index });
    const d = canonicalizeDim(input.ndim, dim);
    const i = canonicalIndex(input.shape, d, index);
    return selection(input, (view) => selectView(view, d, i));
}

/**
 * The view of every `step`th element of `dim` from `start` up to, but not
 * including, `end`, like the Python slice `start:end:step`. Bounds may be
 * negative to count from the end, are clamped to the dimension, and
 * default to its whole length; `step` must be positive. Shares `input`'s
 * storage.
 */
export function slice(
    input: Tensor,
    dim: number = 0,
    start: number | null = null,
    end: number | null = null,
    step: number = 1
): Tensor {
    check(input.ndim > 0, () => "slice() cannot be applied to a 0-dim tensor.");
    const d = canonicalizeDim(input.ndim, dim);
    const [s, length] = sliceRange(input.shape[d], start, end, step);
    return selection(input, (view) => sliceView(view, d, s, length, step));
}

/**
 * One entry of `index`. An integer selects an element of its dimension and
 * removes it; a Python slice such as `":"`, `"1:"`, `":-1"` or `"::2"`
 * slices its dimension; `null` inserts a dimension of size 1; and `"..."`
 * stands for every dimension that no other entry indexes.
 */
export type TensorIndex = number | string | null;

/**
 * Indexes `input` like Python's `input[indices]` with basic indexing, which
 * JavaScript has no syntax for: `index(x, "...", ":2")` is `x[..., :2]` and
 * `index(cache, ":", ":", pos)` is `cache[:, :, pos]`. The result is a view
 * sharing `input`'s storage, so writing it in place, as in
 * `index(cache, ":", ":", pos).copy_(k)`, writes `input`.
 */
export function index(input: Tensor, ...indices: TensorIndex[]): Tensor {
    const ellipses = indices.filter((i) => i === "...").length;
    check(ellipses <= 1, () => "an index can only have a single ellipsis ('...')");
    const indexed = indices.filter((i) => i !== null && i !== "...").length;
    check(indexed <= input.ndim, () => `too many indices for tensor of dimension ${input.ndim}`);
    const steps: ((view: StridedView) => StridedView)[] = [];
    let view: StridedView = input;
    let dim = 0;
    for (const i of indices) {
        let step: (view: StridedView) => StridedView;
        if (i === "...") {
            dim += input.ndim - indexed;
            continue;
        } else if (i === null) {
            const d = dim++;
            step = (v) => unsqueezeView(v, d);
        } else if (typeof i === "number") {
            checkIntegers("index", { index: i });
            const d = dim;
            const k = canonicalIndex(view.shape, d, i);
            step = (v) => selectView(v, d, k);
        } else {
            const [start, end, stride] = parseSlice(i);
            const d = dim++;
            const [s, length] = sliceRange(view.shape[d], start, end, stride);
            step = (v) => sliceView(v, d, s, length, stride);
        }
        steps.push(step);
        view = step(view);
    }
    return selection(input, (v) => steps.reduce((w, step) => step(w), v));
}

/**
 * Splits `input` along `dim` into views: chunks of `splitSizeOrSections`
 * elements (the last may be smaller), or chunks of each of the sizes in
 * `splitSizeOrSections`, which must add up to the dimension's size.
 */
export function split(input: Tensor, splitSizeOrSections: number | number[], dim: number = 0): Tensor[] {
    check(input.ndim > 0, () => "split expects at least a 1-dimensional tensor");
    const d = canonicalizeDim(input.ndim, dim);
    const size = input.shape[d];
    let sizes: number[];
    if (typeof splitSizeOrSections === "number") {
        const splitSize = splitSizeOrSections;
        checkIntegers("split", { splitSize });
        check(splitSize >= 0, () => `split expects split_size be non-negative, but got split_size=${splitSize}`);
        check(splitSize > 0 || size === 0, () => `split_size can only be 0 if dimension size is 0, but got dimension size of ${size}`);
        const count = Math.max(1, Math.ceil(size / Math.max(1, splitSize)));
        sizes = Array.from({ length: count }, (_, i) => Math.min(splitSize, size - i * splitSize));
    } else {
        sizes = splitSizeOrSections;
        check(
            sizes.every((s) => Number.isInteger(s) && s >= 0) && sizes.reduce((a, b) => a + b, 0) === size,
            () => `split_with_sizes expects split_sizes to sum exactly to ${size} (input tensor's size at dimension ${d}), but got split_sizes=[${sizes}]`
        );
    }
    let start = 0;
    return sizes.map((length) => {
        const part = narrow(input, d, start, length);
        start += length;
        return part;
    });
}

/**
 * Splits `input` along `dim` into at most `chunks` views of equal size,
 * except that the last may be smaller.
 */
export function chunk(input: Tensor, chunks: number, dim: number = 0): Tensor[] {
    check(input.ndim > 0, () => "chunk expects at least a 1-dimensional tensor");
    checkIntegers("chunk", { chunks });
    check(chunks > 0, () => `chunk expects \`chunks\` to be greater than 0, got: ${chunks}`);
    const d = canonicalizeDim(input.ndim, dim);
    const size = input.shape[d];
    if (size === 0) {
        return split(input, Array(chunks).fill(0), d);
    }
    return split(input, Math.ceil(size / chunks), d);
}

/**
 * Splits `input` along `dim` into views: `indicesOrSections` sections of
 * sizes that differ by at most one, the larger first; or the slices
 * between each of the indices in `indicesOrSections`, which are clamped
 * like Python slice bounds.
 */
export function tensorSplit(input: Tensor, indicesOrSections: number | number[], dim: number = 0): Tensor[] {
    check(input.ndim > 0, () => "tensor_split expected at least a 1-dimensional tensor, but got a tensor with 0 dims");
    const d = canonicalizeDim(input.ndim, dim);
    const size = input.shape[d];
    if (typeof indicesOrSections === "number") {
        const sections = indicesOrSections;
        checkIntegers("tensorSplit", { sections });
        check(sections > 0, () => `number of sections must be larger than 0, got ${sections}`);
        const minSize = Math.floor(size / sections);
        const extra = size % sections;
        return split(input, Array.from({ length: sections }, (_, i) => minSize + (i < extra ? 1 : 0)), d);
    }
    const bounds = [null, ...indicesOrSections, null];
    return bounds.slice(1).map((end, i) => slice(input, d, bounds[i], end));
}

/** The views of each element of `dim`, with `dim` removed. */
export function unbind(input: Tensor, dim: number = 0): Tensor[] {
    check(input.ndim > 0, () => "Dimension specified as 0 but tensor has no dimensions");
    const d = canonicalizeDim(input.ndim, dim);
    return Array.from({ length: input.shape[d] }, (_, i) => select(input, d, i));
}

/**
 * The view of the diagonal of `input` with respect to `dim1` and `dim2`,
 * `offset` above the main diagonal (below if negative), appended as the
 * last dimension. Shares `input`'s storage.
 */
export function diagonal(input: Tensor, offset: number = 0, dim1: number = 0, dim2: number = 1): Tensor {
    check(input.ndim >= 2, () => `diagonal expects a tensor with at least 2 dimensions, but got ${input.ndim}`);
    checkIntegers("diagonal", { offset });
    const d1 = canonicalizeDim(input.ndim, dim1);
    const d2 = canonicalizeDim(input.ndim, dim2);
    check(d1 !== d2, () => `diagonal dimensions cannot be identical ${dim1}, ${dim2}`);
    return selection(input, (view) => diagonalView(view, offset, d1, d2));
}

/**
 * A view of `input`'s storage with any `size`, `stride` and
 * `storageOffset` (by default `input`'s). It must stay within the elements
 * that the tensor owning the storage addresses (see `viewableStorageSize`).
 * The gradient is supported for contiguous inputs and results within the
 * input that do not address an element twice.
 */
export function asStrided(input: Tensor, size: Shape, stride: Strides, storageOffset?: number): Tensor {
    const offset = storageOffset ?? input.storageOffset;
    check(size.length === stride.length, () => `mismatch in length of strides and shape`);
    check(
        [offset, ...size, ...stride].every((x) => Number.isInteger(x) && x >= 0),
        () => `asStrided: size, stride and storage offset must be non-negative integers, got [${size}], [${stride}] and ${offset}`
    );
    const view = { shape: size.slice(), strides: stride.slice(), storageOffset: offset };
    const extent = stridedViewExtent(view);
    const storageSize = viewableStorageSize(input.node);
    check(
        extent === null || extent[1] < storageSize,
        () => `asStrided: size [${size}], stride [${stride}] and storage offset ${offset} address element ${extent![1]}, out of bounds for storage of ${storageSize} elements`
    );
    const relative = (v: StridedView): StridedView => ({ ...view, storageOffset: v.storageOffset + offset - input.storageOffset });
    if (shouldCreateGradient(input)) {
        check(
            stridedShapeIsContiguous(input) && stridedShapeIsNonOverlapping(view),
            () => "asStrided: the gradient is only supported for contiguous inputs and results that do not address an element twice"
        );
        check(
            extent === null || (extent[0] >= input.storageOffset && extent[1] < input.storageOffset + input.numel()),
            () => "asStrided: the gradient is only supported for results within the input"
        );
    }
    return input.withView(view, selectionBackward(relative));
}

/** Canonicalizes an index into dimension `dim` of `shape`, which may be negative to count from the end. */
function canonicalIndex(shape: Shape, dim: number, index: number): number {
    const size = shape[dim];
    check(index >= -size && index < size, () => `index ${index} is out of bounds for dimension ${dim} with size ${size}`);
    return index < 0 ? index + size : index;
}

/** The start and length of the Python slice `start:end:step` of a dimension of `size`. */
function sliceRange(size: number, start: number | null, end: number | null, step: number): [number, number] {
    checkIntegers("slice", { start: start ?? 0, end: end ?? 0, step });
    check(step > 0, () => "slice step must be positive");
    let s = start ?? 0;
    let e = end ?? size;
    s = Math.min(Math.max(s < 0 ? s + size : s, 0), size);
    e = Math.min(Math.max(e < 0 ? e + size : e, s), size);
    return [s, Math.ceil((e - s) / step)];
}

/** Parses a Python slice such as `"1:-1"` or `"::2"` into its bounds and step. */
function parseSlice(text: string): [number | null, number | null, number] {
    const match = /^\s*(-?\d+)?\s*:\s*(-?\d+)?\s*(?::\s*(-?\d+)?\s*)?$/.exec(text);
    if (match === null) {
        throw new Error(`Invalid index "${text}": expected an integer, a slice such as "1:3" or "::2", "..." or null`);
    }
    const parse = (part: string | undefined) => (part === undefined ? null : parseInt(part, 10));
    return [parse(match[1]), parse(match[2]), parse(match[3]) ?? 1];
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
