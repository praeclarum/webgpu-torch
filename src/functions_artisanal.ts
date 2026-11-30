import {
    AutoFunction,
    FunctionInput,
    GradientContext,
    GradientFunctionOutput,
} from "./autograd";
import { matmul } from "./ops_artisanal";
import { Shape, computeViewStrides, defaultStrides } from "./shape";
import { elementwise } from "./dispatch_elementwise";
import { sumTo } from "./dispatch_reduce";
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
