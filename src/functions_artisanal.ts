import {
    AutoFunction,
    FunctionInput,
    GradientContext,
    GradientFunctionOutput,
} from "./autograd";
import { matmul } from "./ops_artisanal";
import { sum } from "./ops_opgen";
import { Shape, shapeSize, shapesAreEqual, computeViewStrides } from "./shape";
import { KernelParamsInput } from "./kernel";
import { zeros } from "./factories";
import type { Tensor } from "./tensor";

function viewGradientParams(gradient: Tensor, shape: Shape): KernelParamsInput {
    if (gradient.dtype !== "float32") {
        throw new Error("View gradients only support float32 tensors");
    }
    if (shape.length > 8) {
        throw new Error("View gradients support at most 8 dimensions");
    }
    const params: KernelParamsInput = { size: shapeSize(shape) };
    for (let dim = 0; dim < shape.length; dim++) {
        params[`shape${dim}`] = shape[dim];
        params[`stride${dim}`] = gradient.strides[dim];
    }
    return params;
}

export function viewBackward(ctx: GradientContext, gradient: Tensor): Tensor[] {
    const shape: Shape = ctx.inputShape;
    const strides = computeViewStrides(gradient, shape);
    if (strides !== null) {
        return [gradient.withShape(shape, strides)];
    }
    // A transposed upstream gradient may not admit a storage-sharing reshape.
    return [gradient.runKernel(
        `view_copy_${gradient.ndim}`, {},
        viewGradientParams(gradient, gradient.shape), [shape]
    )[0]];
}

export function transposeBackward(ctx: GradientContext, gradient: Tensor): Tensor[] {
    return [gradient.t()];
}

export function expandBackward(ctx: GradientContext, gradient: Tensor): Tensor[] {
    const shape: Shape = ctx.inputShape;
    const leadingDims = gradient.ndim - shape.length;
    if (gradient.numel() === 0) {
        return [zeros(shape, gradient.dtype, gradient.device)];
    }
    const paddedShape = Array(leadingDims).fill(1).concat(shape);
    const params = viewGradientParams(gradient, paddedShape);
    let reduceSize = 1;
    for (let dim = 0; dim < gradient.ndim; dim++) {
        const reduceShape = paddedShape[dim] === 1 ? gradient.shape[dim] : 1;
        params[`reduceShape${dim}`] = reduceShape;
        reduceSize *= reduceShape;
    }
    if (reduceSize === 1) {
        return viewBackward(ctx, gradient);
    }
    params.reduceSize = reduceSize;
    return [gradient.runKernel(`view_expand_${gradient.ndim}`, {}, params, [shape])[0]];
}

export function addGradients(input: Tensor, other: Tensor): Tensor {
    if (input.numel() === 0) {
        return input;
    }
    if (input.isContiguous && other.isContiguous && shapesAreEqual(input.shape, other.shape)) {
        return input.add(other);
    }
    const params = viewGradientParams(input, input.shape);
    if (other.dtype !== input.dtype) {
        throw new Error("Gradient dtypes must match");
    }
    for (let dim = 0; dim < input.ndim; dim++) {
        params[`otherStride${dim}`] = other.strides[dim];
    }
    return input.runKernel(`view_add_${input.ndim}`, {}, params, [input.shape], other)[0];
}

export class GatherFunction extends AutoFunction {
    static forward(inputs: FunctionInput[]): Tensor {
        let [input, dim, index] = inputs as [Tensor, number, Tensor];
        if (dim < 0) {
            dim += input.shape.length;
        }
        const rank = input.shape.length;
        if (index.shape.length !== rank) {
            throw new Error(`Index shape ${index.shape} does not match input shape ${input.shape}`);
        }
        const outputShape = index.shape.slice();
        return input.runKernel("gather", {dtype: input.dtype}, {dim}, [outputShape], index)[0];
    }
    static setupContext(
        ctx: GradientContext,
        inputs: FunctionInput[],
        output: Tensor
    ) {
        const [input, dim, index] = inputs as [Tensor, number, Tensor];
        ctx.saveForBackward(input, index);
        ctx.dim = dim;
    }
    static backward(
        ctx: GradientContext,
        gradOutput: Tensor
    ): GradientFunctionOutput[] {
        const [input, index] = ctx.savedTensors;
        const dim: number = ctx.dim;
        throw new Error("Gather backward not implemented");
    }
}

function sumTo(tensor: Tensor, shape: Shape): Tensor {
    const sizes = tensor.shape;
    const reduceDims: number[] = [];
    const leadingDims = sizes.length - shape.length;
    for (let i = 0; i < leadingDims; i++) {
        reduceDims.push(i);
    }
    for (let i = leadingDims; i < sizes.length; i++) {
        if (shape[i - leadingDims] === 1 && sizes[i] !== 1) {
            reduceDims.push(i);
        }
    }
    if (reduceDims.length > 0) {
        tensor = tensor.sum(reduceDims, true);
    }
    return leadingDims > 0 ? tensor.view(shape) : tensor;
}

export class LinearFunction extends AutoFunction {
    static forward(inputs: FunctionInput[]): Tensor {
        const [input, weight, bias] = inputs as [Tensor, Tensor, Tensor?];
        const output = matmul(input, weight.t());
        if (bias) {
            output.add_(bias);
        }
        return output;
    }
    static setupContext(
        ctx: GradientContext,
        inputs: FunctionInput[],
        output: Tensor
    ) {
        const [input, weight, bias] = inputs as [Tensor, Tensor, Tensor];
        ctx.saveForBackward(input, weight, bias);
    }
    static backward(
        ctx: GradientContext,
        gradOutput: Tensor
    ): GradientFunctionOutput[] {
        const [input, weight, bias] = ctx.savedTensors;
        let inputGrad: Tensor | null = null;
        let weightGrad: Tensor | null = null;
        let biasGrad: Tensor | null = null;
        if (ctx.needsInputGradient[0]) {
            inputGrad = matmul(gradOutput, weight);
        }
        if (ctx.needsInputGradient[1]) {
            weightGrad = matmul(gradOutput.t(), input);
        }
        if (ctx.needsInputGradient[2]) {
            biasGrad = sumTo(gradOutput, bias.shape);
        }
        return [inputGrad, weightGrad, biasGrad];
    }
}
