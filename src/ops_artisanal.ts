import { shouldCreateGradient } from "./autograd";
import { Tensor } from "./tensor";
import type { Deviceish } from "./device";
import type { Dtype } from "./dtype";
import {
    contiguousStridedShape,
    defaultStrides,
    maxRank,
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
    type TensorIndex,
    canonicalizeIndex,
    diagonalView,
    indexView,
    narrowView,
    permuteView,
    selectView,
    unflattenView,
    sliceRange,
    sliceView,
    stridedShapeIsContiguous,
    stridedShapeIsNonOverlapping,
    stridedViewExtent,
} from "./shape";
import type { TensorData, TensorSpec, MemoryFormat } from "./tensor";
import { KernelParamsInput } from "./kernel";
import {
    CatFunction,
    ContiguousFunction,
    EmbeddingFunction,
    FlipFunction,
    GatherFunction,
    IndexSelectFunction,
    LinearFunction,
    MatmulFunction,
    RepeatFunction,
    type RepeatPlan,
    RollFunction,
    ScatterAddFunction,
    ScatterFunction,
    isSkippedByCat,
    prefixView,
    selectionBackward,
    transposeBackward,
    viewBackward,
} from "./functions_artisanal";
import { elementwise } from "./dispatch_elementwise";
import { scatter as dispatchScatter } from "./dispatch_index";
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
    const d = canonicalizeDim(input.ndim, dim);
    const i = canonicalizeIndex(input.shape[d], index, d);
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
    const range = sliceRange(input.shape[d], [start, end, step]);
    return selection(input, (view) => sliceView(view, d, range.start, range.length, range.step));
}

/**
 * Indexes `input` like Python's `x[indices]` with basic indexing, which
 * JavaScript has no syntax for. There is one entry per dimension, in order;
 * dimensions without an entry are kept whole. Entries are typed values,
 * never strings to parse:
 *
 * | Entry | Python | Effect on its dimension |
 * | --- | --- | --- |
 * | integer `i` | `i` | selects element `i` and removes the dimension |
 * | `[start, stop]` | `start:stop` | keeps the elements from `start` up to, but not including, `stop` |
 * | `[start, stop, step]` | `start:stop:step` | keeps every `step`th of those elements |
 * | `[]` | `:` | keeps the whole dimension |
 * | `null` | `None` | inserts a new dimension of size 1 |
 * | `"..."` | `...` | stands for every dimension that no other entry indexes; at most one |
 *
 * In a slice, `null` stands for a part that is left out: `[1, null]` is
 * `1:`, `[null, -1]` is `:-1` and `[null, null, 2]` is `::2`. Integers and
 * slice bounds may be negative to count from the end. Slice bounds are
 * clamped to the dimension, so a slice may be empty; an integer out of
 * range is an error. The step must be positive. A one-element `[n]` is
 * rejected, because it could mean `:n` or `n:`.
 *
 * ```ts
 * index(x, 0)                       // x[0]
 * index(x, [1, null])               // x[1:]
 * index(x, [], [null, -1])          // x[:, :-1]
 * index(x, "...", [null, null, 2])  // x[..., ::2]
 * index(x, 0, null, [1, 4])         // x[0, None, 1:4]
 * index(x, [], [], pos).copy_(k)    // x[:, :, pos] = k
 * ```
 *
 * The result is a view sharing `input`'s storage, so nothing is copied and
 * writing the result in place writes `input`, as in the last example.
 * Annotate an index kept in a variable as a `Slice` or a `TensorIndex`.
 * See `docs/slicing.md`.
 *
 * @param input the tensor to index
 * @param indices one `TensorIndex` for each dimension to index: an integer, a `Slice`, `null` or `"..."`
 * @returns a view of the indexed elements
 */
export function index(input: Tensor, ...indices: TensorIndex[]): Tensor {
    return selection(input, (view) => indexView(view, indices));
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

/** The dims of a variadic dims argument: integers, or a single array of them. */
function dimsArgument(dims: readonly (number | readonly number[])[]): number[] {
    if (dims.length === 1 && Array.isArray(dims[0])) {
        return (dims[0] as number[]).slice();
    }
    return dims as number[];
}

function toList(value: number | readonly number[]): number[] {
    return typeof value === "number" ? [value] : value.slice();
}

/**
 * A view of `input` with its dims reordered: dim `i` of the result is dim
 * `dims[i]` of `input`. `dims` is a permutation of all of `input`'s dims,
 * given as arguments or as one array; dims may be negative. Shares
 * `input`'s storage.
 */
export function permute(input: Tensor, dims: readonly number[]): Tensor;
export function permute(input: Tensor, ...dims: number[]): Tensor;
export function permute(input: Tensor, ...args: (number | readonly number[])[]): Tensor {
    const dims = dimsArgument(args);
    check(
        dims.length === input.ndim,
        () => `permute(): number of dimensions in the tensor input does not match the length of the desired ordering of dimensions i.e. input.dim() = ${input.ndim} is not equal to len(dims) = ${dims.length}`
    );
    const order = dims.map((d) => canonicalizeDim(input.ndim, d));
    check(new Set(order).size === order.length, () => "permute(): duplicate dims are not allowed.");
    const inverse: number[] = [];
    order.forEach((d, i) => (inverse[d] = i));
    return input.withView(permuteView(input, order), (ctx, grad) => [permute(grad, inverse)]);
}

/**
 * A view of `input` with the dims in `source` moved to the positions in
 * `destination`, and the other dims kept in order. Both may be one dim or
 * arrays of the same length, and may be negative. Shares `input`'s storage.
 */
export function movedim(input: Tensor, source: number | readonly number[], destination: number | readonly number[]): Tensor {
    const src = toList(source);
    const dst = toList(destination);
    check(
        src.length === dst.length,
        () => `movedim: Invalid source or destination dims: source ([${src}] dims) should contain the same number of dims as destination ([${dst}] dims)`
    );
    const from = src.map((d) => canonicalizeDim(input.ndim, d));
    const to = dst.map((d) => canonicalizeDim(input.ndim, d));
    check(new Set(from).size === from.length, () => `movedim: repeated dim in \`source\` ([${src}])`);
    check(new Set(to).size === to.length, () => `movedim: repeated dim in \`destination\` ([${dst}])`);
    const order: number[] = Array(input.ndim).fill(-1);
    from.forEach((d, i) => (order[to[i]] = d));
    const rest = order.map((_, d) => d).filter((d) => !from.includes(d));
    for (let i = 0, j = 0; i < order.length; i++) {
        if (order[i] === -1) {
            order[i] = rest[j++];
        }
    }
    return permute(input, order);
}

/** Alias of `movedim`. */
export function moveaxis(input: Tensor, source: number | readonly number[], destination: number | readonly number[]): Tensor {
    return movedim(input, source, destination);
}

/** Alias of `transpose`. */
export function swapaxes(input: Tensor, axis0: number, axis1: number): Tensor {
    return transpose(input, axis0, axis1);
}

/** Alias of `transpose`. */
export function swapdims(input: Tensor, dim0: number, dim1: number): Tensor {
    return transpose(input, dim0, dim1);
}

/**
 * A view of `input` with `dim` split into dims of `sizes`, which must
 * multiply to its size; one size may be -1 to be inferred. Shares
 * `input`'s storage.
 */
export function unflatten(input: Tensor, dim: number, sizes: readonly number[]): Tensor {
    check(sizes.length > 0, () => "unflatten: sizes must be non-empty");
    const d = canonicalizeDim(input.ndim, dim);
    const size = input.shape[d];
    const inferred = sizes.filter((s) => s === -1).length;
    check(inferred <= 1, () => "unflatten: only one dimension can be inferred");
    check(sizes.every((s) => Number.isInteger(s) && s >= -1), () => `unflatten: invalid sizes [${sizes}]`);
    const known = sizes.reduce((product, s) => (s === -1 ? product : product * s), 1);
    const resolved = sizes.map((s) => (s === -1 && known > 0 ? size / known : s));
    check(
        resolved.every((s) => Number.isInteger(s) && s >= 0) && shapeSize(resolved) === size,
        () => `unflatten: Provided sizes [${sizes}] don't multiply up to the size of dim ${dim} (${size}) in the input tensor`
    );
    return input.withView(unflattenView(input, d, resolved), viewBackward);
}

/** `input` expanded to `shape`, a view; see `Tensor.expand`. */
export function broadcastTo(input: Tensor, shape: Shape): Tensor {
    return input.expand(shape);
}

/** `input` expanded to `other`'s shape, a view; see `Tensor.expand`. */
export function expandAs(input: Tensor, other: Tensor): Tensor {
    return input.expand(other.shape);
}

/**
 * `input` itself when it is contiguous, at any storage offset, without a
 * dispatch; otherwise a contiguous copy, made in one strided copy. Only
 * `"contiguousFormat"` is supported. The gradient passes straight through.
 */
export function contiguous(input: Tensor, memoryFormat: MemoryFormat = "contiguousFormat"): Tensor {
    check(memoryFormat === "contiguousFormat", () => `contiguous(): unsupported memory format "${memoryFormat}"`);
    if (input.isContiguous) {
        return input;
    }
    if (shouldCreateGradient(input)) {
        return ContiguousFunction.apply(input);
    }
    return ContiguousFunction.forward([input]);
}

/** Index tensors must be int32, as kernels compute in 32 bits. */
function checkIndex(op: string, index: Tensor, name: string = "index"): void {
    check(index.dtype === "int32", () => `${op}(): Expected dtype int32 for ${name}, got ${index.dtype}`);
}

/** Checks the shapes of a scatter-like op, mirroring PyTorch, and returns the canonical dim. */
function checkScatterShapes(op: string, input: Tensor, dim: number, index: Tensor, src: Tensor | number): number {
    checkIndex(op, index);
    const d = canonicalizeDim(input.ndim, dim);
    check(index.ndim === input.ndim, () => "Index tensor must have the same number of dimensions as self tensor");
    if (typeof src === "number") {
        check(
            index.shape.every((size, k) => k === d || size <= input.shape[k]),
            () => `Expected index [${index.shape}] to be smaller than self [${input.shape}] apart from dimension ${d}`
        );
        return d;
    }
    check(src.dtype === input.dtype, () => `${op}(): Expected self.dtype to be equal to src.dtype`);
    check(src.ndim === input.ndim, () => "Index tensor must have the same number of dimensions as src tensor");
    check(
        index.shape.every((size, k) => (k === d || size <= input.shape[k]) && size <= src.shape[k]),
        () => `Expected index [${index.shape}] to be smaller than self [${input.shape}] apart from dimension ${d} and to be smaller size than src [${src.shape}]`
    );
    return d;
}

/**
 * Gathers values along `dim`: `output[i][j][k] = input[index[i][j][k]][j][k]`
 * for `dim` 0, and likewise for other dims. `index` must be int32, with
 * `input`'s number of dims and no larger along the others; the output has
 * `index`'s shape. Any operand may be a strided view; nothing is copied.
 *
 * Out-of-range indices cannot be checked without reading the index back
 * from the GPU, so they are not reported: they read 0.
 */
export function gather(input: Tensor, dim: number, index: Tensor): Tensor {
    checkIndex("gather", index);
    if (input.ndim === 0 && index.ndim === 0) {
        return gather(input.unsqueeze(0), 0, index.unsqueeze(0)).squeeze(0);
    }
    const d = canonicalizeDim(input.ndim, dim);
    check(index.ndim === input.ndim, () => "Index tensor must have the same number of dimensions as input tensor");
    for (let k = 0; k < input.ndim; k++) {
        check(
            k === d || index.shape[k] <= input.shape[k],
            () => `Size does not match at dimension ${k} expected index [${index.shape}] to be smaller than self [${input.shape}] apart from dimension ${d}`
        );
    }
    if (shouldCreateGradient(input)) {
        return GatherFunction.apply(input, d, index);
    }
    return GatherFunction.forward([input, d, index]);
}

/**
 * The slices of `input` along `dim` at each of the int32 `index`, a 1D (or
 * 0D) tensor: `output` has `input`'s shape with `dim` of `index`'s length.
 * Contiguous slices are copied as whole rows. The gradient adds each slice
 * back at its index, deterministically even when indices repeat.
 *
 * Out-of-range indices cannot be checked without reading the index back
 * from the GPU, so they are not reported: their slices read 0.
 */
export function indexSelect(input: Tensor, dim: number, index: Tensor): Tensor {
    checkIndex("indexSelect", index);
    check(index.ndim <= 1, () => "index_select(): Index is supposed to be a vector");
    check(input.ndim > 0, () => "indexSelect(): input must have at least one dimension");
    const d = canonicalizeDim(input.ndim, dim);
    const vector = index.ndim === 0 ? index.unsqueeze(0) : index;
    if (shouldCreateGradient(input)) {
        return IndexSelectFunction.apply(input, d, vector);
    }
    return IndexSelectFunction.forward([input, d, vector]);
}

/**
 * Looks up rows of `weight`, a `[numEmbeddings, embeddingDim]` table, at
 * the int32 `input` indices of any shape: the output has `input`'s shape
 * plus `embeddingDim`. Each row is a row copy, and neither `input` nor
 * `weight` is copied whatever their strides. Rows at `paddingIdx` (which
 * may be negative to count from the end) receive no gradient; the gradient
 * is deterministic even when indices repeat.
 *
 * Out-of-range indices cannot be checked without reading the index back
 * from the GPU, so they are not reported: they read zeros and receive no
 * gradient.
 */
export function embedding(input: Tensor, weight: Tensor, paddingIdx?: number | null): Tensor {
    checkIndex("embedding", input, "indices");
    check(weight.ndim === 2, () => "'weight' must be 2-D");
    let padding: number | undefined = undefined;
    if (paddingIdx !== undefined && paddingIdx !== null) {
        const n = weight.shape[0];
        check(Number.isInteger(paddingIdx) && paddingIdx < n && paddingIdx >= -n, () => "Padding_idx must be within num_embeddings");
        padding = paddingIdx < 0 ? paddingIdx + n : paddingIdx;
    }
    if (input.ndim === 0) {
        return embedding(input.unsqueeze(0), weight, padding).squeeze(0);
    }
    if (shouldCreateGradient(weight)) {
        return EmbeddingFunction.apply(weight, input, padding);
    }
    return EmbeddingFunction.forward([weight, input, padding]);
}

/**
 * Writes `src` into a copy of `input` along `dim` at the int32 `index`:
 * `output[index[i][j][k]][j][k] = src[i][j][k]` for `dim` 0, and likewise
 * for other dims. `src` is a tensor no smaller than `index`, or a number.
 * Indices should be unique: which duplicate wins is unspecified, as in
 * PyTorch.
 *
 * Out-of-range indices cannot be checked without reading the index back
 * from the GPU, so they are not reported: those elements are skipped.
 */
export function scatter(input: Tensor, dim: number, index: Tensor, src: Tensor | number): Tensor {
    const d = checkScatterShapes("scatter", input, dim, index, src);
    if (shouldCreateGradient(input, ...(typeof src === "number" ? [] : [src]))) {
        return ScatterFunction.apply(input, d, index, src);
    }
    return ScatterFunction.forward([input, d, index, src]);
}

/** `scatter` writing `input` in place; see `scatter`. Out-of-range indices are skipped. */
export function scatter_(input: Tensor, dim: number, index: Tensor, src: Tensor | number): Tensor {
    const d = checkScatterShapes("scatter", input, dim, index, src);
    const source = typeof src === "number" ? src : prefixView(src, index.shape);
    return dispatchScatter("scatter", input, d, index, source, { inplace: true });
}

/**
 * Adds `src` into a copy of `input` along `dim` at the int32 `index`:
 * `output[index[i][j][k]][j][k] += src[i][j][k]` for `dim` 0, and likewise
 * for other dims. `src` must be no smaller than `index`. Unlike PyTorch on
 * GPUs, the result is deterministic: repeated indices sum in a fixed order.
 *
 * Out-of-range indices cannot be checked without reading the index back
 * from the GPU, so they are not reported: those elements are skipped.
 */
export function scatterAdd(input: Tensor, dim: number, index: Tensor, src: Tensor): Tensor {
    const d = checkScatterShapes("scatterAdd", input, dim, index, src);
    if (shouldCreateGradient(input, src)) {
        return ScatterAddFunction.apply(input, d, index, src);
    }
    return ScatterAddFunction.forward([input, d, index, src]);
}

/** `scatterAdd` writing `input` in place; see `scatterAdd`. Out-of-range indices are skipped. */
export function scatterAdd_(input: Tensor, dim: number, index: Tensor, src: Tensor): Tensor {
    const d = checkScatterShapes("scatterAdd", input, dim, index, src);
    return dispatchScatter("scatterAdd", input, d, index, prefixView(src, index.shape), { inplace: true });
}

/** A copy of `input` reversed along each of `dims`, given as arguments or one array. */
export function flip(input: Tensor, dims: readonly number[]): Tensor;
export function flip(input: Tensor, ...dims: number[]): Tensor;
export function flip(input: Tensor, ...args: (number | readonly number[])[]): Tensor {
    const dims = dimsArgument(args).map((d) => canonicalizeDim(input.ndim, d));
    const seen = new Set<number>();
    for (const d of dims) {
        check(!seen.has(d), () => `dim ${d} appears multiple times in the list of dims`);
        seen.add(d);
    }
    if (shouldCreateGradient(input)) {
        return FlipFunction.apply(input, dims);
    }
    return FlipFunction.forward([input, dims]);
}

/**
 * A copy of `input` with elements shifted along each of `dims` by the
 * matching entry of `shifts`, wrapping around. With no `dims`, the
 * flattened tensor is shifted by the single shift and the shape restored.
 */
export function roll(input: Tensor, shifts: number | readonly number[], dims?: number | readonly number[]): Tensor {
    const shiftList = toList(shifts);
    const dimList = dims === undefined ? [] : toList(dims).map((d) => canonicalizeDim(input.ndim, d));
    check(shiftList.length > 0, () => "`shifts` required");
    check(
        dimList.length === 0 ? shiftList.length === 1 : shiftList.length === dimList.length,
        () => `shifts and dimensions must align. shifts: ${shiftList.length}, dims:${dimList.length}`
    );
    checkIntegers("roll", Object.fromEntries(shiftList.map((shift, i) => [`shifts[${i}]`, shift])));
    if (shouldCreateGradient(input)) {
        return RollFunction.apply(input, shiftList, dimList);
    }
    return RollFunction.forward([input, shiftList, dimList]);
}

function runRepeat(input: Tensor, plan: RepeatPlan): Tensor {
    check(plan.groups.flat().length <= maxRank, () => `repeat: the expanded view needs more than ${maxRank} dimensions`);
    if (shouldCreateGradient(input)) {
        return RepeatFunction.apply(input, plan);
    }
    return RepeatFunction.forward([input, plan]);
}

/**
 * `input` repeated `sizes[d]` times along each dim, given as arguments or
 * one array with at least `input`'s number of dims; extra leading sizes
 * add dims. Copied once from an expanded view of `input`.
 */
export function repeat(input: Tensor, sizes: readonly number[]): Tensor;
export function repeat(input: Tensor, ...sizes: number[]): Tensor;
export function repeat(input: Tensor, ...args: (number | readonly number[])[]): Tensor {
    const sizes = dimsArgument(args);
    check(
        sizes.length >= input.ndim,
        () => "Number of dimensions of repeat dims can not be smaller than number of dimensions of tensor"
    );
    check(sizes.every((r) => Number.isInteger(r) && r >= 0), () => `repeat(): repeats must be non-negative integers, got [${sizes}]`);
    const lead = sizes.length - input.ndim;
    // Each output dim is a repeat dim (stride 0) outside the input dim.
    // Either is left out when it has size 1.
    const groups: Shape[] = [];
    const sumDims: number[] = [];
    const parts: { size: number; dim: number | null }[] = [];
    sizes.forEach((r, i) => {
        const size = i < lead ? 1 : input.shape[i - lead];
        const group: number[] = [];
        if (r !== 1 || size === 1) {
            sumDims.push(parts.length);
            parts.push({ size: r, dim: null });
            group.push(r);
        }
        if (size !== 1) {
            parts.push({ size, dim: i - lead });
            group.push(size);
        }
        groups.push(group);
    });
    const view = (v: StridedView): StridedView => ({
        shape: parts.map((p) => p.size),
        strides: parts.map((p) => (p.dim === null ? 0 : v.strides[p.dim])),
        storageOffset: v.storageOffset,
    });
    return runRepeat(input, { view, groups, sumDims: sumDims.filter((d) => parts[d].size !== 1) });
}

/**
 * `input` repeated `dims[d]` times along each dim, like `repeat`, except
 * that fewer sizes than dims are padded with leading 1s.
 */
export function tile(input: Tensor, dims: readonly number[]): Tensor {
    const sizes = dims.length < input.ndim ? [...Array(input.ndim - dims.length).fill(1), ...dims] : dims;
    return repeat(input, sizes);
}

/**
 * `input` with each element repeated `repeats` times in place along `dim`,
 * or, with no `dim`, each element of the flattened tensor. Copied once
 * from an expanded view of `input`.
 */
export function repeatInterleave(input: Tensor, repeats: number, dim?: number): Tensor {
    check(Number.isInteger(repeats), () => `repeatInterleave(): repeats must be an integer, got ${repeats}`);
    check(repeats >= 0, () => "Repeats must be non-negative");
    const shape = input.shape;
    if (dim === undefined) {
        // The flattened output splits into the input's dims and the repeats.
        const view = (v: StridedView): StridedView => ({
            shape: [...v.shape, repeats],
            strides: [...v.strides, 0],
            storageOffset: v.storageOffset,
        });
        return runRepeat(input, { view, groups: [[...shape, repeats]], sumDims: [shape.length] });
    }
    const d = canonicalizeDim(input.ndim, dim);
    const view = (v: StridedView): StridedView => ({
        shape: [...v.shape.slice(0, d + 1), repeats, ...v.shape.slice(d + 1)],
        strides: [...v.strides.slice(0, d + 1), 0, ...v.strides.slice(d + 1)],
        storageOffset: v.storageOffset,
    });
    const groups = shape.map((size, k) => (k === d ? [size, repeats] : [size]));
    return runRepeat(input, { view, groups, sumDims: [d + 1] });
}
