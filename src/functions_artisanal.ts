import {
    AutoFunction,
    FunctionInput,
    GradientContext,
    GradientFunction,
    GradientFunctionOutput,
} from "./autograd";
import { matmul, narrow, transpose } from "./ops_artisanal";
import { Shape, StridedView, computeViewStrides, defaultStrides } from "./shape";
import { elementwise } from "./dispatch_elementwise";
import { matmul as dispatchMatmul } from "./dispatch_matmul";
import { sumTo } from "./dispatch_reduce";
import { empty, zeros } from "./factories";
import type { Tensor } from "./tensor";

export function viewBackward(ctx: GradientContext, gradient: Tensor): Tensor[] {
    const shape: Shape = ctx.inputShape;
    const strides = computeViewStrides(gradient, shape);
    if (strides !== null) {
        return [gradient.withShape(shape, strides)];
    }
    // A transposed upstream gradient may not admit a storage-sharing reshape.
    return [elementwise("copy", gradient).withShape(shape, defaultStrides(shape))];
}

export function transposeBackward(ctx: GradientContext, gradient: Tensor): Tensor[] {
    return [gradient.t()];
}

export function expandBackward(ctx: GradientContext, gradient: Tensor): Tensor[] {
    return [sumTo(gradient, ctx.inputShape)];
}

/**
 * The backward of a view that keeps some of its input's elements, such as
 * `narrow`, `select` or `diagonal`, where `select` computes the view's
 * geometry from its input's: the gradient is copied into zeros of the
 * input's shape through the same view, and is zero elsewhere.
 */
export function selectionBackward(select: (input: StridedView) => StridedView): GradientFunction {
    return (ctx, gradient) => {
        const inputGrad = zeros(ctx.inputShape, gradient.dtype, gradient.device);
        inputGrad.withView(select(inputGrad), viewBackward).copy_(gradient);
        return [inputGrad];
    };
}

/**
 * Concatenates tensors along a dimension by copying each into its slice of
 * the output. The gradient of each input is its slice of the output's
 * gradient, a view. Inputs are `[dim, ...tensors]`, already validated, with
 * a canonical `dim`; 1D empty tensors are skipped, as in PyTorch.
 */
export class CatFunction extends AutoFunction {
    static forward(inputs: FunctionInput[]): Tensor {
        const [dim, ...tensors] = inputs as [number, ...Tensor[]];
        const nonEmpty = tensors.filter((t) => !isSkippedByCat(t));
        const parts = nonEmpty.length > 0 ? nonEmpty : tensors.slice(0, 1);
        const shape = parts[0].shape.slice();
        shape[dim] = parts.reduce((size, t) => size + t.shape[dim], 0);
        const output = empty(shape, parts[0].dtype, parts[0].device);
        let start = 0;
        for (const part of parts) {
            narrow(output, dim, start, part.shape[dim]).copy_(part);
            start += part.shape[dim];
        }
        return output;
    }
    static setupContext(ctx: GradientContext, inputs: FunctionInput[], output: Tensor) {
        const [dim, ...tensors] = inputs as [number, ...Tensor[]];
        ctx.dim = dim;
        ctx.shapes = tensors.map((t) => t.shape);
    }
    static backward(ctx: GradientContext, outputGrad: Tensor): GradientFunctionOutput[] {
        const dim: number = ctx.dim;
        const shapes: Shape[] = ctx.shapes;
        let start = 0;
        const grads = shapes.map((shape, i) => {
            if (!ctx.needsInputGradient[i + 1]) {
                start += isShapeSkippedByCat(shape) ? 0 : shape[dim];
                return null;
            }
            if (isShapeSkippedByCat(shape)) {
                return zeros(shape, outputGrad.dtype, outputGrad.device);
            }
            const grad = narrow(outputGrad, dim, start, shape[dim]);
            start += shape[dim];
            return grad;
        });
        return [null, ...grads];
    }
}

/** PyTorch's `cat` ignores 1D tensors with no elements, whatever the other shapes. */
export function isSkippedByCat(t: Tensor): boolean {
    return isShapeSkippedByCat(t.shape);
}

function isShapeSkippedByCat(shape: Shape): boolean {
    return shape.length === 1 && shape[0] === 0;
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

export class LinearFunction extends AutoFunction {
    static forward(inputs: FunctionInput[]): Tensor {
        const [input, weight, bias] = inputs as [Tensor, Tensor, Tensor?];
        const output = dispatchMatmul(input, weight.ndim === 2 ? weight.t() : weight);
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
        const [inputGrad, weightGrad] = matmulGrads(
            gradOutput,
            input,
            weight.ndim === 2 ? weight.t() : weight,
            ctx.needsInputGradient,
            true
        );
        let biasGrad: Tensor | null = null;
        if (ctx.needsInputGradient[2]) {
            biasGrad = sumTo(gradOutput, bias.shape);
        }
        return [inputGrad, weightGrad, biasGrad];
    }
}

export class MatmulFunction extends AutoFunction {
    static forward(inputs: FunctionInput[]): Tensor {
        const [input, other] = inputs as [Tensor, Tensor];
        return dispatchMatmul(input, other);
    }
    static setupContext(
        ctx: GradientContext,
        inputs: FunctionInput[],
        output: Tensor
    ) {
        const [input, other] = inputs as [Tensor, Tensor];
        ctx.saveForBackward(input, other);
    }
    static backward(
        ctx: GradientContext,
        gradOutput: Tensor
    ): GradientFunctionOutput[] {
        const [input, other] = ctx.savedTensors;
        return matmulGrads(gradOutput, input, other, ctx.needsInputGradient, false);
    }
}

/**
 * Gradients of `input @ other` (see `matmul`) with respect to the operands
 * flagged in `needs`, given the gradient of the product.
 * @param transposeOtherGrad return the gradient of `other` with its last two dimensions swapped
 */
function matmulGrads(
    outputGrad: Tensor,
    input: Tensor,
    other: Tensor,
    needs: boolean[],
    transposeOtherGrad: boolean
): [Tensor | null, Tensor | null] {
    // Restore the dimensions that matmul adds to 1D operands and removes from the product.
    const a = input.ndim === 1 ? input.unsqueeze(0) : input;
    const b = other.ndim === 1 ? other.unsqueeze(1) : other;
    let grad = other.ndim === 1 ? outputGrad.unsqueeze(-1) : outputGrad;
    grad = input.ndim === 1 ? grad.unsqueeze(-2) : grad;
    let inputGrad: Tensor | null = null;
    let otherGrad: Tensor | null = null;
    if (needs[0]) {
        inputGrad = sumTo(matmul(grad, transpose(b, -2, -1)), a.shape).view(input.shape);
    }
    if (needs[1]) {
        if (transposeOtherGrad) {
            const bT = transpose(b, -2, -1);
            const otherShape = other.ndim === 1 ? other.shape : transpose(other, -2, -1).shape;
            otherGrad = sumTo(matmul(transpose(grad, -2, -1), a), bT.shape).view(otherShape);
        } else {
            otherGrad = sumTo(matmul(transpose(a, -2, -1), grad), b.shape).view(other.shape);
        }
    }
    return [inputGrad, otherGrad];
}
