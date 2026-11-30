import {
    AutoFunction,
    FunctionInput,
    GradientContext,
    GradientFunction,
    GradientFunctionOutput,
} from "./autograd";
import { matmul, narrow, transpose } from "./ops_artisanal";
import { Shape, StridedView, Strides, computeViewStrides, defaultStrides, shapeSize, shapesAreEqual } from "./shape";
import { elementwise } from "./dispatch_elementwise";
import { gather as dispatchGather, indexAdd, indexMap, scatter } from "./dispatch_index";
import { matmul as dispatchMatmul } from "./dispatch_matmul";
import { reduce, sumTo } from "./dispatch_reduce";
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

/** Zeros of `shape` as a view of a single zero, which kernels read through stride 0. */
function zerosView(shape: Shape, like: Tensor): Tensor {
    return zeros([], like.dtype, like.device).expand(shape);
}

/** `grad`, of a prefix of `shape` (as `narrow` from 0 along each dim takes), zero-padded to `shape`. */
function padTo(grad: Tensor, shape: Shape): Tensor {
    if (shapesAreEqual(grad.shape, shape)) {
        return grad;
    }
    const padded = zeros(shape, grad.dtype, grad.device);
    padded.withView({ shape: grad.shape, strides: padded.strides, storageOffset: 0 }, viewBackward).copy_(grad);
    return padded;
}

/** `src` viewed as its first elements of `shape` along each dim, which must fit. */
export function prefixView(src: Tensor, shape: Shape): Tensor {
    if (shapesAreEqual(src.shape, shape)) {
        return src;
    }
    return src.withView({ shape, strides: src.strides, storageOffset: src.storageOffset }, viewBackward);
}

/**
 * Inputs are `[input, dim, index]`, validated, with a canonical `dim`. The
 * gradient scatter-adds the output's gradient into zeros of the input's
 * shape.
 */
export class GatherFunction extends AutoFunction {
    static forward(inputs: FunctionInput[]): Tensor {
        const [input, dim, index] = inputs as [Tensor, number, Tensor];
        return dispatchGather(input, dim, index);
    }
    static setupContext(ctx: GradientContext, inputs: FunctionInput[], output: Tensor) {
        const [input, dim, index] = inputs as [Tensor, number, Tensor];
        ctx.saveForBackward(index);
        ctx.dim = dim;
        ctx.shape = input.shape;
    }
    static backward(ctx: GradientContext, outputGrad: Tensor): GradientFunctionOutput[] {
        const [index] = ctx.savedTensors;
        const inputGrad = scatter("scatterAdd", zerosView(ctx.shape, outputGrad), ctx.dim, index, outputGrad, { inplace: false });
        return [inputGrad, null, null];
    }
}

/**
 * `index` expanded to `input`'s shape with `dim` replaced by its length:
 * each slice along the other dims reads the same index entries.
 */
function expandIndex(index: Tensor, shape: Shape, dim: number): Tensor {
    const expandedShape = shape.slice();
    expandedShape[dim] = index.shape[0];
    const strides = shape.map((_, d) => (d === dim ? index.strides[0] : 0));
    return index.withView({ shape: expandedShape, strides, storageOffset: index.storageOffset }, viewBackward);
}

/**
 * Inputs are `[input, dim, index]` with a canonical `dim` and a 1D
 * `index`. Gathers through the index expanded along the other dims, so
 * contiguous slices are copied as rows; the gradient adds the output's
 * slices into zeros at the index.
 */
export class IndexSelectFunction extends AutoFunction {
    static forward(inputs: FunctionInput[]): Tensor {
        const [input, dim, index] = inputs as [Tensor, number, Tensor];
        return dispatchGather(input, dim, expandIndex(index, input.shape, dim));
    }
    static setupContext(ctx: GradientContext, inputs: FunctionInput[], output: Tensor) {
        const [input, dim, index] = inputs as [Tensor, number, Tensor];
        ctx.saveForBackward(index);
        ctx.dim = dim;
        ctx.shape = input.shape;
    }
    static backward(ctx: GradientContext, outputGrad: Tensor): GradientFunctionOutput[] {
        const [index] = ctx.savedTensors;
        const inputGrad = indexAdd(zerosView(ctx.shape, outputGrad), ctx.dim, index, outputGrad, { inplace: false });
        return [inputGrad, null, null];
    }
}

/**
 * Inputs are `[weight, index, paddingIdx]`: a 2D weight, an index of any
 * shape `S` with at least one dim, and a canonical padding index or
 * undefined. The output, of shape `S` plus the embedding dim, gathers rows
 * of the weight in place through a view of it expanded along `S`'s inner
 * dims, so the index is never copied whatever its strides, and each row
 * is a row copy. The gradient adds the output's rows into zeros at the
 * index, skipping `paddingIdx`.
 */
export class EmbeddingFunction extends AutoFunction {
    static forward(inputs: FunctionInput[]): Tensor {
        const [weight, index] = inputs as [Tensor, Tensor];
        const rank = index.ndim;
        const weightView = weight.withView({
            shape: [weight.shape[0], ...index.shape.slice(1), weight.shape[1]],
            strides: [weight.strides[0], ...Array(rank - 1).fill(0), weight.strides[1]],
            storageOffset: weight.storageOffset,
        }, viewBackward);
        const indexView = index.withView({
            shape: [...index.shape, weight.shape[1]],
            strides: [...index.strides, 0],
            storageOffset: index.storageOffset,
        }, viewBackward);
        return dispatchGather(weightView, 0, indexView);
    }
    static setupContext(ctx: GradientContext, inputs: FunctionInput[], output: Tensor) {
        const [weight, index, paddingIdx] = inputs as [Tensor, Tensor, number | undefined];
        ctx.saveForBackward(index);
        ctx.shape = weight.shape;
        ctx.paddingIdx = paddingIdx;
    }
    static backward(ctx: GradientContext, outputGrad: Tensor): GradientFunctionOutput[] {
        const [index] = ctx.savedTensors;
        const weightGrad = indexAdd(zerosView(ctx.shape, outputGrad), 0, index, outputGrad, {
            inplace: false,
            ignoreIndex: ctx.paddingIdx,
        });
        return [weightGrad, null, null];
    }
}

/**
 * Inputs are `[input, dim, index, src]`, validated, with a canonical `dim`;
 * `src` is a tensor or a number. The input's gradient is the output's with
 * the scattered positions zeroed; `src`'s gathers the output's gradient.
 * Indices must be unique for the gradient to be meaningful, as in PyTorch.
 */
export class ScatterFunction extends AutoFunction {
    static forward(inputs: FunctionInput[]): Tensor {
        const [input, dim, index, src] = inputs as [Tensor, number, Tensor, Tensor | number];
        const source = typeof src === "number" ? src : prefixView(src, index.shape);
        return scatter("scatter", input, dim, index, source, { inplace: false });
    }
    static setupContext(ctx: GradientContext, inputs: FunctionInput[], output: Tensor) {
        const [input, dim, index, src] = inputs as [Tensor, number, Tensor, Tensor | number];
        ctx.saveForBackward(index);
        ctx.dim = dim;
        ctx.srcShape = typeof src === "number" ? null : src.shape;
    }
    static backward(ctx: GradientContext, outputGrad: Tensor): GradientFunctionOutput[] {
        const [index] = ctx.savedTensors;
        const inputGrad = ctx.needsInputGradient[0]
            ? scatter("scatter", outputGrad, ctx.dim, index, 0, { inplace: false })
            : null;
        const srcGrad = ctx.needsInputGradient[3] && ctx.srcShape !== null
            ? padTo(dispatchGather(outputGrad, ctx.dim, index), ctx.srcShape)
            : null;
        return [inputGrad, null, null, srcGrad];
    }
}

/**
 * Inputs are `[input, dim, index, src]`, validated, with a canonical `dim`.
 * The input's gradient is the output's; `src`'s gathers the output's
 * gradient.
 */
export class ScatterAddFunction extends AutoFunction {
    static forward(inputs: FunctionInput[]): Tensor {
        const [input, dim, index, src] = inputs as [Tensor, number, Tensor, Tensor];
        return scatter("scatterAdd", input, dim, index, prefixView(src, index.shape), { inplace: false });
    }
    static setupContext(ctx: GradientContext, inputs: FunctionInput[], output: Tensor) {
        const [input, dim, index, src] = inputs as [Tensor, number, Tensor, Tensor];
        ctx.saveForBackward(index);
        ctx.dim = dim;
        ctx.srcShape = src.shape;
    }
    static backward(ctx: GradientContext, outputGrad: Tensor): GradientFunctionOutput[] {
        const [index] = ctx.savedTensors;
        const srcGrad = ctx.needsInputGradient[3]
            ? padTo(dispatchGather(outputGrad, ctx.dim, index), ctx.srcShape)
            : null;
        return [outputGrad, null, null, srcGrad];
    }
}

/** Inputs are `[input, dims]` with canonical, distinct dims. The gradient is flipped back. */
export class FlipFunction extends AutoFunction {
    static forward(inputs: FunctionInput[]): Tensor {
        const [input, dims] = inputs as [Tensor, number[]];
        return indexMap("flip", input, dims);
    }
    static setupContext(ctx: GradientContext, inputs: FunctionInput[], output: Tensor) {
        ctx.dims = inputs[1];
    }
    static backward(ctx: GradientContext, outputGrad: Tensor): GradientFunctionOutput[] {
        return [indexMap("flip", outputGrad, ctx.dims), null];
    }
}

/**
 * Inputs are `[input, shifts, dims]` with canonical dims, one shift per dim,
 * or no dims and one shift to roll the flattened tensor. The gradient is
 * rolled back.
 */
export class RollFunction extends AutoFunction {
    static forward(inputs: FunctionInput[]): Tensor {
        const [input, shifts, dims] = inputs as [Tensor, number[], number[]];
        return indexMap("roll", input, dims, shifts);
    }
    static setupContext(ctx: GradientContext, inputs: FunctionInput[], output: Tensor) {
        ctx.shifts = inputs[1];
        ctx.dims = inputs[2];
    }
    static backward(ctx: GradientContext, outputGrad: Tensor): GradientFunctionOutput[] {
        const shifts: number[] = ctx.shifts;
        return [indexMap("roll", outputGrad, ctx.dims, shifts.map((shift) => -shift)), null, null];
    }
}

/** A contiguous copy; the gradient passes straight through. */
export class ContiguousFunction extends AutoFunction {
    static forward(inputs: FunctionInput[]): Tensor {
        return elementwise("copy", inputs[0] as Tensor);
    }
    static setupContext(ctx: GradientContext, inputs: FunctionInput[], output: Tensor) {}
    static backward(ctx: GradientContext, outputGrad: Tensor): GradientFunctionOutput[] {
        return [outputGrad];
    }
}

/**
 * How `repeat` and `repeatInterleave` copy their input: `view` maps it to
 * an expanded view whose dims are `groups.flat()`, which is copied once and
 * viewed with each group merged into one output dim. The gradient splits
 * each of the output gradient's dims into its group (a view) and sums the
 * expanded dims, `sumDims` of `groups.flat()`, in one reduction.
 */
export interface RepeatPlan {
    view: (input: StridedView) => StridedView;
    groups: Shape[];
    sumDims: number[];
}

/** Inputs are `[input, plan]`, a `RepeatPlan`. */
export class RepeatFunction extends AutoFunction {
    static forward(inputs: FunctionInput[]): Tensor {
        const [input, plan] = inputs as [Tensor, RepeatPlan];
        const copy = elementwise("copy", input.withView(plan.view(input), viewBackward));
        const shape = plan.groups.map(shapeSize);
        return copy.withShape(shape, defaultStrides(shape));
    }
    static setupContext(ctx: GradientContext, inputs: FunctionInput[], output: Tensor) {
        ctx.plan = inputs[1];
        ctx.shape = (inputs[0] as Tensor).shape;
    }
    static backward(ctx: GradientContext, outputGrad: Tensor): GradientFunctionOutput[] {
        const plan: RepeatPlan = ctx.plan;
        const shape: Shape = ctx.shape;
        if (outputGrad.numel() === 0) {
            return [zeros(shape, outputGrad.dtype, outputGrad.device), null];
        }
        const grad = outputGrad.withView(splitView(outputGrad, plan.groups), viewBackward);
        if (plan.sumDims.length === 0) {
            const strides = computeViewStrides(grad, shape);
            return [strides !== null ? grad.withShape(shape, strides) : elementwise("copy", grad).withShape(shape, defaultStrides(shape)), null];
        }
        const summed = reduce("sum", grad, plan.sumDims);
        return [summed.withShape(shape, defaultStrides(shape)), null];
    }
}

/** The view of `input` with each dim split into the dims of its group, outermost first. */
function splitView(input: StridedView, groups: Shape[]): StridedView {
    const strides: Strides = [];
    groups.forEach((group, dim) => {
        let stride = input.strides[dim];
        const groupStrides: Strides = [];
        for (let i = group.length - 1; i >= 0; i--) {
            groupStrides[i] = stride;
            stride *= group[i];
        }
        strides.push(...groupStrides);
    });
    return { shape: groups.flat(), strides, storageOffset: input.storageOffset };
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
