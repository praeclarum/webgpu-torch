// High level ops

import { IAutoFunction, shouldCreateGradient } from "./autograd";
import { broadcastShapes, shapeSize, stridedShapeIsContiguous, Shape } from "./shape";
import { KernelConfigInput, KernelParamsInput } from "./kernel";
import type { Tensor } from "./tensor";

export function runElementwiseGradientKernel(
    input: Tensor,
    name: string,
    config: KernelConfigInput,
    params: KernelParamsInput,
    outputs: Shape[],
    outputGrad: Tensor,
    ...additionalInputs: Tensor[]
): Tensor[] {
    if (stridedShapeIsContiguous(outputGrad)) {
        return input.runKernel(name, config, params, outputs, ...additionalInputs, outputGrad);
    }
    if (outputGrad.ndim > 8) {
        throw new Error("Elementwise gradients support at most 8 dimensions");
    }
    const shape = outputGrad.shape.slice();
    const strides = outputGrad.strides.slice();
    for (let dim = shape.length - 1; dim > 0; dim--) {
        if (shape[dim] === 1 || shape[dim - 1] === 1 ||
            strides[dim - 1] === shape[dim] * strides[dim]) {
            if (shape[dim] !== 1) {
                strides[dim - 1] = strides[dim];
            }
            shape[dim - 1] *= shape[dim];
            shape.splice(dim, 1);
            strides.splice(dim, 1);
        }
    }
    const stridedParams = { ...params };
    for (let dim = 0; dim < shape.length; dim++) {
        stridedParams[`outputGradShape${dim}`] = shape[dim];
        stridedParams[`outputGradStride${dim}`] = strides[dim];
    }
    const stridedName = name.slice(0, -5) + `_strided${shape.length}_grad`;
    return input.runKernel(stridedName, config, stridedParams, outputs, ...additionalInputs, outputGrad);
}

export function unary(func: IAutoFunction, input: Tensor): Tensor {
    if (shouldCreateGradient(input)) {
        return func.apply(input);
    }
    return func.forward([input]);
}

export function unaryWithAlpha(
    func: IAutoFunction,
    input: Tensor,
    alpha?: number
): Tensor {
    if (shouldCreateGradient(input)) {
        return func.apply(input, alpha);
    }
    return func.forward([input, alpha]);
}

export function binary(
    func: IAutoFunction,
    input: Tensor,
    other: number | Tensor
): Tensor {
    if (typeof other === "number") {
        if (shouldCreateGradient(input)) {
            return func.apply(input, other);
        }
    } else {
        if (input.shape.length !== other.shape.length) {
            throw new Error(
                `Shape dimensions must match. Got ${input.shape} and ${other.shape}`
            );
        }
        if (shouldCreateGradient(input) || shouldCreateGradient(other)) {
            return func.apply(input, other);
        }
    }
    return func.forward([input, other]);
}

export function binaryWithAlpha(
    func: IAutoFunction,
    input: Tensor,
    other: number | Tensor,
    alpha?: number
): Tensor {
    if (typeof other === "number") {
        if (shouldCreateGradient(input)) {
            return func.apply(input, other, alpha);
        }
    } else {
        if (shouldCreateGradient(input, other)) {
            return func.apply(input, other, alpha);
        }
    }
    return func.forward([input, other, alpha]);
}

export function reduction(
    func: IAutoFunction,
    input: Tensor,
    dim?: number | number[],
    keepdim?: boolean
): Tensor {
    if (shouldCreateGradient(input)) {
        return func.apply(input, dim, keepdim);
    }
    return func.forward([input, dim, keepdim]);
}
