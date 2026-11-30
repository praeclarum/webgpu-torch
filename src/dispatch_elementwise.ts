import type { MemoryFormat, Tensor } from "./tensor";
import type { KernelParamsInput } from "./kernel";
import { ElementwiseLayout, broadcastShape, elementwiseLayout, maxRank } from "./shape";
import { elementwiseKernelName } from "./opgen";
import { sumTo } from "./dispatch_reduce";

// Elementwise kernels are only generated for float32 (see #34).
const config = { dtype: "float32" };

const shapeKeys = paramKeys("shape");
const strideKeys: { [operand: string]: string[] } = {
    input: paramKeys("inputStride"),
    other: paramKeys("otherStride"),
    output: paramKeys("outputStride"),
    outputGrad: paramKeys("outputGradStride"),
};
const unaryOperands = ["input"];
const binaryOperands = ["input", "other"];
const unaryGradOperands = ["input", "outputGrad"];
const binaryGradOperands = ["input", "other", "outputGrad"];

function paramKeys(prefix: string): string[] {
    return Array.from({ length: maxRank }, (_, dim) => prefix + dim);
}

/**
 * Adds the `shape{dim}` and `{operand}Stride{dim}` parameters of a strided
 * elementwise kernel to `params`. `operands` names the operands of `layout`
 * in order.
 * @returns the kernel rank: 0 for contiguous kernels, which take no layout parameters
 */
export function setLayoutParams(params: KernelParamsInput, layout: ElementwiseLayout, operands: string[]): number {
    if (layout.contiguous) {
        return 0;
    }
    const rank = layout.shape.length;
    for (let dim = 1; dim < rank; dim++) {
        params[shapeKeys[dim]] = layout.shape[dim];
    }
    for (let i = 0; i < operands.length; i++) {
        const keys = strideKeys[operands[i]];
        const strides = layout.strides[i];
        for (let dim = 0; dim < rank; dim++) {
            params[keys[dim]] = strides[dim];
        }
    }
    return rank;
}

/**
 * Computes the elementwise op named `op` (an op table name) into a new
 * contiguous tensor. Unary ops take only `input`. Binary ops also take
 * `other`: a number, or a tensor that broadcasts with `input`. Operands may
 * have any strides. `alpha` defaults to 1 for ops that declare it.
 */
export function elementwise(op: string, input: Tensor, other?: Tensor | number, alpha?: number): Tensor {
    return runForward(op, input, other, alpha, false);
}

/** Copies once, preserving a non-overlapping dense layout when requested. */
export function copy(input: Tensor, memoryFormat: MemoryFormat): Tensor {
    if (input.dtype !== "float32") {
        throw new Error(`clone only supports float32 tensors, got ${input.dtype}`);
    }
    if (memoryFormat !== "preserveFormat" && memoryFormat !== "contiguousFormat") {
        throw new Error(`Unsupported clone memory format: ${memoryFormat}`);
    }
    if (memoryFormat === "contiguousFormat" || input.isContiguous) {
        return elementwise("copy", input);
    }
    if (input.shape.some((size) => size === 0)) {
        return elementwise("copy", input.withShape([0], [1])).withShape(input.shape, input.strides);
    }
    const dims = input.shape.map((_, dim) => dim).filter((dim) => input.shape[dim] > 1);
    dims.sort((a, b) => input.strides[a] - input.strides[b]);
    let stride = 1;
    for (const dim of dims) {
        if (input.strides[dim] !== stride) {
            return elementwise("copy", input);
        }
        stride *= input.shape[dim];
    }
    const physical = input.withShape([stride], [1]);
    return elementwise("copy", physical).withShape(input.shape, input.strides);
}

/**
 * Computes the elementwise op named `op` into `input`, which may be a strided
 * view. A tensor `other` must broadcast to `input`'s shape.
 */
export function elementwiseInplace(op: string, input: Tensor, other?: Tensor | number, alpha?: number): Tensor {
    return runForward(op, input, other, alpha, true);
}

function runForward(
    op: string,
    input: Tensor,
    other: Tensor | number | undefined,
    alpha: number | undefined,
    inplace: boolean
): Tensor {
    const scalar = typeof other === "number";
    const params: KernelParamsInput = { size: 0, alpha: alpha ?? 1.0 };
    let rank: number;
    const shape = other === undefined || scalar || inplace
        ? input.shape
        : broadcastShape(input.shape, other.shape);
    let layout: ElementwiseLayout;
    if (other === undefined || scalar) {
        if (scalar) {
            params.other = other;
        }
        layout = elementwiseLayout(shape, [input]);
        params.size = layout.size;
        rank = setLayoutParams(params, layout, unaryOperands);
    } else {
        layout = elementwiseLayout(shape, [input, other]);
        params.size = layout.size;
        rank = setLayoutParams(params, layout, binaryOperands);
    }
    // Size-1 dimensions are already dropped, so a zero stride means several
    // output elements share one memory location.
    if (inplace && rank > 0 && layout.strides[0].includes(0)) {
        throw new Error(
            "In-place operations cannot write to a tensor whose elements share memory (such as an expanded tensor); clone it first"
        );
    }
    const name = elementwiseKernelName(op, { grad: false, inplace, scalar, rank });
    const inputs = other === undefined || scalar ? [] : [other];
    if (inplace) {
        return input.runKernelInplace(name, config, params, ...inputs);
    }
    return input.runKernel(name, config, params, [shape], ...inputs)[0];
}

/**
 * Computes the gradients of the elementwise op named `op` with respect to
 * each tensor operand, given the gradient of its output. Gradients of
 * broadcast operands are summed back to the operand's shape.
 * @returns `[inputGrad]`, or `[inputGrad, otherGrad]` when `other` is a tensor
 */
export function elementwiseGrad(
    op: string,
    outputGrad: Tensor,
    input: Tensor,
    other?: Tensor | number,
    alpha?: number
): Tensor[] {
    const scalar = typeof other === "number";
    const params: KernelParamsInput = { size: 0, alpha: alpha ?? 1.0 };
    if (other === undefined || scalar) {
        if (scalar) {
            params.other = other;
        }
        const layout = elementwiseLayout(input.shape, [input, outputGrad]);
        params.size = layout.size;
        const rank = setLayoutParams(params, layout, unaryGradOperands);
        const name = elementwiseKernelName(op, { grad: true, inplace: false, scalar, rank });
        return input.runKernel(name, config, params, [input.shape], outputGrad);
    }
    const shape = broadcastShape(input.shape, other.shape);
    const layout = elementwiseLayout(shape, [input, other, outputGrad]);
    params.size = layout.size;
    const rank = setLayoutParams(params, layout, binaryGradOperands);
    const name = elementwiseKernelName(op, { grad: true, inplace: false, scalar: false, rank });
    const [inputGrad, otherGrad] = input.runKernel(name, config, params, [shape, shape], other, outputGrad);
    return [sumTo(inputGrad, input.shape), sumTo(otherGrad, other.shape)];
}
