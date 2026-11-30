import {
    AutoFunction,
    FunctionInput,
    GradientContext,
    GradientFunctionOutput,
} from "./autograd";
import type { Tensor } from "./tensor";
import { elementwise, elementwiseGrad } from "./dispatch_elementwise";
import { shapeSize, defaultStrides } from "./shape";
export class AbsFunction extends AutoFunction {
    static forward(inputs: FunctionInput[]): Tensor {
        const [input] = inputs as [Tensor];
        return elementwise("abs", input);
    }
    static setupContext(
        ctx: GradientContext,
        inputs: FunctionInput[],
        output: Tensor
    ): void {
        const [input] = inputs as [Tensor];
        ctx.saveForBackward(input);
    }
    static backward(ctx: GradientContext, outputGrad: Tensor): GradientFunctionOutput[] {
        const [input] = ctx.savedTensors as [Tensor];
        return elementwiseGrad("abs", outputGrad, input);
    }
}
export class AcosFunction extends AutoFunction {
    static forward(inputs: FunctionInput[]): Tensor {
        const [input] = inputs as [Tensor];
        return elementwise("acos", input);
    }
    static setupContext(
        ctx: GradientContext,
        inputs: FunctionInput[],
        output: Tensor
    ): void {
        const [input] = inputs as [Tensor];
        ctx.saveForBackward(input);
    }
    static backward(ctx: GradientContext, outputGrad: Tensor): GradientFunctionOutput[] {
        const [input] = ctx.savedTensors as [Tensor];
        return elementwiseGrad("acos", outputGrad, input);
    }
}
export class AcoshFunction extends AutoFunction {
    static forward(inputs: FunctionInput[]): Tensor {
        const [input] = inputs as [Tensor];
        return elementwise("acosh", input);
    }
    static setupContext(
        ctx: GradientContext,
        inputs: FunctionInput[],
        output: Tensor
    ): void {
        const [input] = inputs as [Tensor];
        ctx.saveForBackward(input);
    }
    static backward(ctx: GradientContext, outputGrad: Tensor): GradientFunctionOutput[] {
        const [input] = ctx.savedTensors as [Tensor];
        return elementwiseGrad("acosh", outputGrad, input);
    }
}
export class AddFunction extends AutoFunction {
    static forward(inputs: FunctionInput[]): Tensor {
        const [input, other, alpha] = inputs as [Tensor, Tensor, number | undefined];
        return elementwise("add", input, other, alpha);
    }
    static setupContext(
        ctx: GradientContext,
        inputs: FunctionInput[],
        output: Tensor
    ): void {
        const [input, other, alpha] = inputs as [Tensor, Tensor, number | undefined];
        ctx.alpha = alpha;
        ctx.saveForBackward(input, other);
    }
    static backward(ctx: GradientContext, outputGrad: Tensor): GradientFunctionOutput[] {
        const [input, other] = ctx.savedTensors as [Tensor, Tensor];
        return elementwiseGrad("add", outputGrad, input, other, ctx.alpha);
    }
}
export class AsinFunction extends AutoFunction {
    static forward(inputs: FunctionInput[]): Tensor {
        const [input] = inputs as [Tensor];
        return elementwise("asin", input);
    }
    static setupContext(
        ctx: GradientContext,
        inputs: FunctionInput[],
        output: Tensor
    ): void {
        const [input] = inputs as [Tensor];
        ctx.saveForBackward(input);
    }
    static backward(ctx: GradientContext, outputGrad: Tensor): GradientFunctionOutput[] {
        const [input] = ctx.savedTensors as [Tensor];
        return elementwiseGrad("asin", outputGrad, input);
    }
}
export class AsinhFunction extends AutoFunction {
    static forward(inputs: FunctionInput[]): Tensor {
        const [input] = inputs as [Tensor];
        return elementwise("asinh", input);
    }
    static setupContext(
        ctx: GradientContext,
        inputs: FunctionInput[],
        output: Tensor
    ): void {
        const [input] = inputs as [Tensor];
        ctx.saveForBackward(input);
    }
    static backward(ctx: GradientContext, outputGrad: Tensor): GradientFunctionOutput[] {
        const [input] = ctx.savedTensors as [Tensor];
        return elementwiseGrad("asinh", outputGrad, input);
    }
}
export class AtanFunction extends AutoFunction {
    static forward(inputs: FunctionInput[]): Tensor {
        const [input] = inputs as [Tensor];
        return elementwise("atan", input);
    }
    static setupContext(
        ctx: GradientContext,
        inputs: FunctionInput[],
        output: Tensor
    ): void {
        const [input] = inputs as [Tensor];
        ctx.saveForBackward(input);
    }
    static backward(ctx: GradientContext, outputGrad: Tensor): GradientFunctionOutput[] {
        const [input] = ctx.savedTensors as [Tensor];
        return elementwiseGrad("atan", outputGrad, input);
    }
}
export class Atan2Function extends AutoFunction {
    static forward(inputs: FunctionInput[]): Tensor {
        const [input, other] = inputs as [Tensor, Tensor];
        return elementwise("atan2", input, other);
    }
    static setupContext(
        ctx: GradientContext,
        inputs: FunctionInput[],
        output: Tensor
    ): void {
        const [input, other] = inputs as [Tensor, Tensor];
        ctx.saveForBackward(input, other);
    }
    static backward(ctx: GradientContext, outputGrad: Tensor): GradientFunctionOutput[] {
        const [input, other] = ctx.savedTensors as [Tensor, Tensor];
        return elementwiseGrad("atan2", outputGrad, input, other);
    }
}
export class CeilFunction extends AutoFunction {
    static forward(inputs: FunctionInput[]): Tensor {
        const [input] = inputs as [Tensor];
        return elementwise("ceil", input);
    }
    static setupContext(
        ctx: GradientContext,
        inputs: FunctionInput[],
        output: Tensor
    ): void {
        const [input] = inputs as [Tensor];
        ctx.saveForBackward(input);
    }
    static backward(ctx: GradientContext, outputGrad: Tensor): GradientFunctionOutput[] {
        const [input] = ctx.savedTensors as [Tensor];
        return elementwiseGrad("ceil", outputGrad, input);
    }
}
export class CopysignFunction extends AutoFunction {
    static forward(inputs: FunctionInput[]): Tensor {
        const [input, other] = inputs as [Tensor, Tensor];
        return elementwise("copysign", input, other);
    }
    static setupContext(
        ctx: GradientContext,
        inputs: FunctionInput[],
        output: Tensor
    ): void {
        const [input, other] = inputs as [Tensor, Tensor];
        ctx.saveForBackward(input, other);
    }
    static backward(ctx: GradientContext, outputGrad: Tensor): GradientFunctionOutput[] {
        const [input, other] = ctx.savedTensors as [Tensor, Tensor];
        return elementwiseGrad("copysign", outputGrad, input, other);
    }
}
export class CosFunction extends AutoFunction {
    static forward(inputs: FunctionInput[]): Tensor {
        const [input] = inputs as [Tensor];
        return elementwise("cos", input);
    }
    static setupContext(
        ctx: GradientContext,
        inputs: FunctionInput[],
        output: Tensor
    ): void {
        const [input] = inputs as [Tensor];
        ctx.saveForBackward(input);
    }
    static backward(ctx: GradientContext, outputGrad: Tensor): GradientFunctionOutput[] {
        const [input] = ctx.savedTensors as [Tensor];
        return elementwiseGrad("cos", outputGrad, input);
    }
}
export class CoshFunction extends AutoFunction {
    static forward(inputs: FunctionInput[]): Tensor {
        const [input] = inputs as [Tensor];
        return elementwise("cosh", input);
    }
    static setupContext(
        ctx: GradientContext,
        inputs: FunctionInput[],
        output: Tensor
    ): void {
        const [input] = inputs as [Tensor];
        ctx.saveForBackward(input);
    }
    static backward(ctx: GradientContext, outputGrad: Tensor): GradientFunctionOutput[] {
        const [input] = ctx.savedTensors as [Tensor];
        return elementwiseGrad("cosh", outputGrad, input);
    }
}
export class Deg2radFunction extends AutoFunction {
    static forward(inputs: FunctionInput[]): Tensor {
        const [input] = inputs as [Tensor];
        return elementwise("deg2rad", input);
    }
    static setupContext(
        ctx: GradientContext,
        inputs: FunctionInput[],
        output: Tensor
    ): void {
        const [input] = inputs as [Tensor];
        ctx.saveForBackward(input);
    }
    static backward(ctx: GradientContext, outputGrad: Tensor): GradientFunctionOutput[] {
        const [input] = ctx.savedTensors as [Tensor];
        return elementwiseGrad("deg2rad", outputGrad, input);
    }
}
export class DivFunction extends AutoFunction {
    static forward(inputs: FunctionInput[]): Tensor {
        const [input, other] = inputs as [Tensor, Tensor];
        return elementwise("div", input, other);
    }
    static setupContext(
        ctx: GradientContext,
        inputs: FunctionInput[],
        output: Tensor
    ): void {
        const [input, other] = inputs as [Tensor, Tensor];
        ctx.saveForBackward(input, other);
    }
    static backward(ctx: GradientContext, outputGrad: Tensor): GradientFunctionOutput[] {
        const [input, other] = ctx.savedTensors as [Tensor, Tensor];
        return elementwiseGrad("div", outputGrad, input, other);
    }
}
export class ExpFunction extends AutoFunction {
    static forward(inputs: FunctionInput[]): Tensor {
        const [input] = inputs as [Tensor];
        return elementwise("exp", input);
    }
    static setupContext(
        ctx: GradientContext,
        inputs: FunctionInput[],
        output: Tensor
    ): void {
        const [input] = inputs as [Tensor];
        ctx.saveForBackward(input);
    }
    static backward(ctx: GradientContext, outputGrad: Tensor): GradientFunctionOutput[] {
        const [input] = ctx.savedTensors as [Tensor];
        return elementwiseGrad("exp", outputGrad, input);
    }
}
export class Exp2Function extends AutoFunction {
    static forward(inputs: FunctionInput[]): Tensor {
        const [input] = inputs as [Tensor];
        return elementwise("exp2", input);
    }
    static setupContext(
        ctx: GradientContext,
        inputs: FunctionInput[],
        output: Tensor
    ): void {
        const [input] = inputs as [Tensor];
        ctx.saveForBackward(input);
    }
    static backward(ctx: GradientContext, outputGrad: Tensor): GradientFunctionOutput[] {
        const [input] = ctx.savedTensors as [Tensor];
        return elementwiseGrad("exp2", outputGrad, input);
    }
}
export class Expm1Function extends AutoFunction {
    static forward(inputs: FunctionInput[]): Tensor {
        const [input] = inputs as [Tensor];
        return elementwise("expm1", input);
    }
    static setupContext(
        ctx: GradientContext,
        inputs: FunctionInput[],
        output: Tensor
    ): void {
        const [input] = inputs as [Tensor];
        ctx.saveForBackward(input);
    }
    static backward(ctx: GradientContext, outputGrad: Tensor): GradientFunctionOutput[] {
        const [input] = ctx.savedTensors as [Tensor];
        return elementwiseGrad("expm1", outputGrad, input);
    }
}
export class FloorFunction extends AutoFunction {
    static forward(inputs: FunctionInput[]): Tensor {
        const [input] = inputs as [Tensor];
        return elementwise("floor", input);
    }
    static setupContext(
        ctx: GradientContext,
        inputs: FunctionInput[],
        output: Tensor
    ): void {
        const [input] = inputs as [Tensor];
        ctx.saveForBackward(input);
    }
    static backward(ctx: GradientContext, outputGrad: Tensor): GradientFunctionOutput[] {
        const [input] = ctx.savedTensors as [Tensor];
        return elementwiseGrad("floor", outputGrad, input);
    }
}
export class FracFunction extends AutoFunction {
    static forward(inputs: FunctionInput[]): Tensor {
        const [input] = inputs as [Tensor];
        return elementwise("frac", input);
    }
    static setupContext(
        ctx: GradientContext,
        inputs: FunctionInput[],
        output: Tensor
    ): void {
        const [input] = inputs as [Tensor];
        ctx.saveForBackward(input);
    }
    static backward(ctx: GradientContext, outputGrad: Tensor): GradientFunctionOutput[] {
        const [input] = ctx.savedTensors as [Tensor];
        return elementwiseGrad("frac", outputGrad, input);
    }
}
export class HypotFunction extends AutoFunction {
    static forward(inputs: FunctionInput[]): Tensor {
        const [input, other] = inputs as [Tensor, Tensor];
        return elementwise("hypot", input, other);
    }
    static setupContext(
        ctx: GradientContext,
        inputs: FunctionInput[],
        output: Tensor
    ): void {
        const [input, other] = inputs as [Tensor, Tensor];
        ctx.saveForBackward(input, other);
    }
    static backward(ctx: GradientContext, outputGrad: Tensor): GradientFunctionOutput[] {
        const [input, other] = ctx.savedTensors as [Tensor, Tensor];
        return elementwiseGrad("hypot", outputGrad, input, other);
    }
}
export class LdexpFunction extends AutoFunction {
    static forward(inputs: FunctionInput[]): Tensor {
        const [input, other] = inputs as [Tensor, Tensor];
        return elementwise("ldexp", input, other);
    }
    static setupContext(
        ctx: GradientContext,
        inputs: FunctionInput[],
        output: Tensor
    ): void {
        const [input, other] = inputs as [Tensor, Tensor];
        ctx.saveForBackward(input, other);
    }
    static backward(ctx: GradientContext, outputGrad: Tensor): GradientFunctionOutput[] {
        const [input, other] = ctx.savedTensors as [Tensor, Tensor];
        return elementwiseGrad("ldexp", outputGrad, input, other);
    }
}
export class LogFunction extends AutoFunction {
    static forward(inputs: FunctionInput[]): Tensor {
        const [input] = inputs as [Tensor];
        return elementwise("log", input);
    }
    static setupContext(
        ctx: GradientContext,
        inputs: FunctionInput[],
        output: Tensor
    ): void {
        const [input] = inputs as [Tensor];
        ctx.saveForBackward(input);
    }
    static backward(ctx: GradientContext, outputGrad: Tensor): GradientFunctionOutput[] {
        const [input] = ctx.savedTensors as [Tensor];
        return elementwiseGrad("log", outputGrad, input);
    }
}
export class Log10Function extends AutoFunction {
    static forward(inputs: FunctionInput[]): Tensor {
        const [input] = inputs as [Tensor];
        return elementwise("log10", input);
    }
    static setupContext(
        ctx: GradientContext,
        inputs: FunctionInput[],
        output: Tensor
    ): void {
        const [input] = inputs as [Tensor];
        ctx.saveForBackward(input);
    }
    static backward(ctx: GradientContext, outputGrad: Tensor): GradientFunctionOutput[] {
        const [input] = ctx.savedTensors as [Tensor];
        return elementwiseGrad("log10", outputGrad, input);
    }
}
export class Log1pFunction extends AutoFunction {
    static forward(inputs: FunctionInput[]): Tensor {
        const [input] = inputs as [Tensor];
        return elementwise("log1p", input);
    }
    static setupContext(
        ctx: GradientContext,
        inputs: FunctionInput[],
        output: Tensor
    ): void {
        const [input] = inputs as [Tensor];
        ctx.saveForBackward(input);
    }
    static backward(ctx: GradientContext, outputGrad: Tensor): GradientFunctionOutput[] {
        const [input] = ctx.savedTensors as [Tensor];
        return elementwiseGrad("log1p", outputGrad, input);
    }
}
export class Log2Function extends AutoFunction {
    static forward(inputs: FunctionInput[]): Tensor {
        const [input] = inputs as [Tensor];
        return elementwise("log2", input);
    }
    static setupContext(
        ctx: GradientContext,
        inputs: FunctionInput[],
        output: Tensor
    ): void {
        const [input] = inputs as [Tensor];
        ctx.saveForBackward(input);
    }
    static backward(ctx: GradientContext, outputGrad: Tensor): GradientFunctionOutput[] {
        const [input] = ctx.savedTensors as [Tensor];
        return elementwiseGrad("log2", outputGrad, input);
    }
}
export class LogaddexpFunction extends AutoFunction {
    static forward(inputs: FunctionInput[]): Tensor {
        const [input, other] = inputs as [Tensor, Tensor];
        return elementwise("logaddexp", input, other);
    }
    static setupContext(
        ctx: GradientContext,
        inputs: FunctionInput[],
        output: Tensor
    ): void {
        const [input, other] = inputs as [Tensor, Tensor];
        ctx.saveForBackward(input, other);
    }
    static backward(ctx: GradientContext, outputGrad: Tensor): GradientFunctionOutput[] {
        const [input, other] = ctx.savedTensors as [Tensor, Tensor];
        return elementwiseGrad("logaddexp", outputGrad, input, other);
    }
}
export class Logaddexp2Function extends AutoFunction {
    static forward(inputs: FunctionInput[]): Tensor {
        const [input, other] = inputs as [Tensor, Tensor];
        return elementwise("logaddexp2", input, other);
    }
    static setupContext(
        ctx: GradientContext,
        inputs: FunctionInput[],
        output: Tensor
    ): void {
        const [input, other] = inputs as [Tensor, Tensor];
        ctx.saveForBackward(input, other);
    }
    static backward(ctx: GradientContext, outputGrad: Tensor): GradientFunctionOutput[] {
        const [input, other] = ctx.savedTensors as [Tensor, Tensor];
        return elementwiseGrad("logaddexp2", outputGrad, input, other);
    }
}
export class MulFunction extends AutoFunction {
    static forward(inputs: FunctionInput[]): Tensor {
        const [input, other] = inputs as [Tensor, Tensor];
        return elementwise("mul", input, other);
    }
    static setupContext(
        ctx: GradientContext,
        inputs: FunctionInput[],
        output: Tensor
    ): void {
        const [input, other] = inputs as [Tensor, Tensor];
        ctx.saveForBackward(input, other);
    }
    static backward(ctx: GradientContext, outputGrad: Tensor): GradientFunctionOutput[] {
        const [input, other] = ctx.savedTensors as [Tensor, Tensor];
        return elementwiseGrad("mul", outputGrad, input, other);
    }
}
export class NegFunction extends AutoFunction {
    static forward(inputs: FunctionInput[]): Tensor {
        const [input] = inputs as [Tensor];
        return elementwise("neg", input);
    }
    static setupContext(
        ctx: GradientContext,
        inputs: FunctionInput[],
        output: Tensor
    ): void {
        const [input] = inputs as [Tensor];
        ctx.saveForBackward(input);
    }
    static backward(ctx: GradientContext, outputGrad: Tensor): GradientFunctionOutput[] {
        const [input] = ctx.savedTensors as [Tensor];
        return elementwiseGrad("neg", outputGrad, input);
    }
}
export class PositiveFunction extends AutoFunction {
    static forward(inputs: FunctionInput[]): Tensor {
        const [input] = inputs as [Tensor];
        return elementwise("positive", input);
    }
    static setupContext(
        ctx: GradientContext,
        inputs: FunctionInput[],
        output: Tensor
    ): void {
        const [input] = inputs as [Tensor];
        ctx.saveForBackward(input);
    }
    static backward(ctx: GradientContext, outputGrad: Tensor): GradientFunctionOutput[] {
        const [input] = ctx.savedTensors as [Tensor];
        return elementwiseGrad("positive", outputGrad, input);
    }
}
export class PowFunction extends AutoFunction {
    static forward(inputs: FunctionInput[]): Tensor {
        const [input, other] = inputs as [Tensor, Tensor];
        return elementwise("pow", input, other);
    }
    static setupContext(
        ctx: GradientContext,
        inputs: FunctionInput[],
        output: Tensor
    ): void {
        const [input, other] = inputs as [Tensor, Tensor];
        ctx.saveForBackward(input, other);
    }
    static backward(ctx: GradientContext, outputGrad: Tensor): GradientFunctionOutput[] {
        const [input, other] = ctx.savedTensors as [Tensor, Tensor];
        return elementwiseGrad("pow", outputGrad, input, other);
    }
}
export class Rad2degFunction extends AutoFunction {
    static forward(inputs: FunctionInput[]): Tensor {
        const [input] = inputs as [Tensor];
        return elementwise("rad2deg", input);
    }
    static setupContext(
        ctx: GradientContext,
        inputs: FunctionInput[],
        output: Tensor
    ): void {
        const [input] = inputs as [Tensor];
        ctx.saveForBackward(input);
    }
    static backward(ctx: GradientContext, outputGrad: Tensor): GradientFunctionOutput[] {
        const [input] = ctx.savedTensors as [Tensor];
        return elementwiseGrad("rad2deg", outputGrad, input);
    }
}
export class ReciprocalFunction extends AutoFunction {
    static forward(inputs: FunctionInput[]): Tensor {
        const [input] = inputs as [Tensor];
        return elementwise("reciprocal", input);
    }
    static setupContext(
        ctx: GradientContext,
        inputs: FunctionInput[],
        output: Tensor
    ): void {
        const [input] = inputs as [Tensor];
        ctx.saveForBackward(input);
    }
    static backward(ctx: GradientContext, outputGrad: Tensor): GradientFunctionOutput[] {
        const [input] = ctx.savedTensors as [Tensor];
        return elementwiseGrad("reciprocal", outputGrad, input);
    }
}
export class ReluFunction extends AutoFunction {
    static forward(inputs: FunctionInput[]): Tensor {
        const [input] = inputs as [Tensor];
        return elementwise("relu", input);
    }
    static setupContext(
        ctx: GradientContext,
        inputs: FunctionInput[],
        output: Tensor
    ): void {
        const [input] = inputs as [Tensor];
        ctx.saveForBackward(input);
    }
    static backward(ctx: GradientContext, outputGrad: Tensor): GradientFunctionOutput[] {
        const [input] = ctx.savedTensors as [Tensor];
        return elementwiseGrad("relu", outputGrad, input);
    }
}
export class RoundFunction extends AutoFunction {
    static forward(inputs: FunctionInput[]): Tensor {
        const [input] = inputs as [Tensor];
        return elementwise("round", input);
    }
    static setupContext(
        ctx: GradientContext,
        inputs: FunctionInput[],
        output: Tensor
    ): void {
        const [input] = inputs as [Tensor];
        ctx.saveForBackward(input);
    }
    static backward(ctx: GradientContext, outputGrad: Tensor): GradientFunctionOutput[] {
        const [input] = ctx.savedTensors as [Tensor];
        return elementwiseGrad("round", outputGrad, input);
    }
}
export class RsqrtFunction extends AutoFunction {
    static forward(inputs: FunctionInput[]): Tensor {
        const [input] = inputs as [Tensor];
        return elementwise("rsqrt", input);
    }
    static setupContext(
        ctx: GradientContext,
        inputs: FunctionInput[],
        output: Tensor
    ): void {
        const [input] = inputs as [Tensor];
        ctx.saveForBackward(input);
    }
    static backward(ctx: GradientContext, outputGrad: Tensor): GradientFunctionOutput[] {
        const [input] = ctx.savedTensors as [Tensor];
        return elementwiseGrad("rsqrt", outputGrad, input);
    }
}
export class SigmoidFunction extends AutoFunction {
    static forward(inputs: FunctionInput[]): Tensor {
        const [input] = inputs as [Tensor];
        return elementwise("sigmoid", input);
    }
    static setupContext(
        ctx: GradientContext,
        inputs: FunctionInput[],
        output: Tensor
    ): void {
        const [input] = inputs as [Tensor];
        ctx.saveForBackward(input);
    }
    static backward(ctx: GradientContext, outputGrad: Tensor): GradientFunctionOutput[] {
        const [input] = ctx.savedTensors as [Tensor];
        return elementwiseGrad("sigmoid", outputGrad, input);
    }
}
export class SignFunction extends AutoFunction {
    static forward(inputs: FunctionInput[]): Tensor {
        const [input] = inputs as [Tensor];
        return elementwise("sign", input);
    }
    static setupContext(
        ctx: GradientContext,
        inputs: FunctionInput[],
        output: Tensor
    ): void {
        const [input] = inputs as [Tensor];
        ctx.saveForBackward(input);
    }
    static backward(ctx: GradientContext, outputGrad: Tensor): GradientFunctionOutput[] {
        const [input] = ctx.savedTensors as [Tensor];
        return elementwiseGrad("sign", outputGrad, input);
    }
}
export class SiluFunction extends AutoFunction {
    static forward(inputs: FunctionInput[]): Tensor {
        const [input] = inputs as [Tensor];
        return elementwise("silu", input);
    }
    static setupContext(
        ctx: GradientContext,
        inputs: FunctionInput[],
        output: Tensor
    ): void {
        const [input] = inputs as [Tensor];
        ctx.saveForBackward(input);
    }
    static backward(ctx: GradientContext, outputGrad: Tensor): GradientFunctionOutput[] {
        const [input] = ctx.savedTensors as [Tensor];
        return elementwiseGrad("silu", outputGrad, input);
    }
}
export class SinFunction extends AutoFunction {
    static forward(inputs: FunctionInput[]): Tensor {
        const [input] = inputs as [Tensor];
        return elementwise("sin", input);
    }
    static setupContext(
        ctx: GradientContext,
        inputs: FunctionInput[],
        output: Tensor
    ): void {
        const [input] = inputs as [Tensor];
        ctx.saveForBackward(input);
    }
    static backward(ctx: GradientContext, outputGrad: Tensor): GradientFunctionOutput[] {
        const [input] = ctx.savedTensors as [Tensor];
        return elementwiseGrad("sin", outputGrad, input);
    }
}
export class SincFunction extends AutoFunction {
    static forward(inputs: FunctionInput[]): Tensor {
        const [input] = inputs as [Tensor];
        return elementwise("sinc", input);
    }
    static setupContext(
        ctx: GradientContext,
        inputs: FunctionInput[],
        output: Tensor
    ): void {
        const [input] = inputs as [Tensor];
        ctx.saveForBackward(input);
    }
    static backward(ctx: GradientContext, outputGrad: Tensor): GradientFunctionOutput[] {
        const [input] = ctx.savedTensors as [Tensor];
        return elementwiseGrad("sinc", outputGrad, input);
    }
}
export class SinhFunction extends AutoFunction {
    static forward(inputs: FunctionInput[]): Tensor {
        const [input] = inputs as [Tensor];
        return elementwise("sinh", input);
    }
    static setupContext(
        ctx: GradientContext,
        inputs: FunctionInput[],
        output: Tensor
    ): void {
        const [input] = inputs as [Tensor];
        ctx.saveForBackward(input);
    }
    static backward(ctx: GradientContext, outputGrad: Tensor): GradientFunctionOutput[] {
        const [input] = ctx.savedTensors as [Tensor];
        return elementwiseGrad("sinh", outputGrad, input);
    }
}
export class SqrtFunction extends AutoFunction {
    static forward(inputs: FunctionInput[]): Tensor {
        const [input] = inputs as [Tensor];
        return elementwise("sqrt", input);
    }
    static setupContext(
        ctx: GradientContext,
        inputs: FunctionInput[],
        output: Tensor
    ): void {
        const [input] = inputs as [Tensor];
        ctx.saveForBackward(input);
    }
    static backward(ctx: GradientContext, outputGrad: Tensor): GradientFunctionOutput[] {
        const [input] = ctx.savedTensors as [Tensor];
        return elementwiseGrad("sqrt", outputGrad, input);
    }
}
export class SquareFunction extends AutoFunction {
    static forward(inputs: FunctionInput[]): Tensor {
        const [input] = inputs as [Tensor];
        return elementwise("square", input);
    }
    static setupContext(
        ctx: GradientContext,
        inputs: FunctionInput[],
        output: Tensor
    ): void {
        const [input] = inputs as [Tensor];
        ctx.saveForBackward(input);
    }
    static backward(ctx: GradientContext, outputGrad: Tensor): GradientFunctionOutput[] {
        const [input] = ctx.savedTensors as [Tensor];
        return elementwiseGrad("square", outputGrad, input);
    }
}
export class SubFunction extends AutoFunction {
    static forward(inputs: FunctionInput[]): Tensor {
        const [input, other, alpha] = inputs as [Tensor, Tensor, number | undefined];
        return elementwise("sub", input, other, alpha);
    }
    static setupContext(
        ctx: GradientContext,
        inputs: FunctionInput[],
        output: Tensor
    ): void {
        const [input, other, alpha] = inputs as [Tensor, Tensor, number | undefined];
        ctx.alpha = alpha;
        ctx.saveForBackward(input, other);
    }
    static backward(ctx: GradientContext, outputGrad: Tensor): GradientFunctionOutput[] {
        const [input, other] = ctx.savedTensors as [Tensor, Tensor];
        return elementwiseGrad("sub", outputGrad, input, other, ctx.alpha);
    }
}
export class TanFunction extends AutoFunction {
    static forward(inputs: FunctionInput[]): Tensor {
        const [input] = inputs as [Tensor];
        return elementwise("tan", input);
    }
    static setupContext(
        ctx: GradientContext,
        inputs: FunctionInput[],
        output: Tensor
    ): void {
        const [input] = inputs as [Tensor];
        ctx.saveForBackward(input);
    }
    static backward(ctx: GradientContext, outputGrad: Tensor): GradientFunctionOutput[] {
        const [input] = ctx.savedTensors as [Tensor];
        return elementwiseGrad("tan", outputGrad, input);
    }
}
export class TanhFunction extends AutoFunction {
    static forward(inputs: FunctionInput[]): Tensor {
        const [input] = inputs as [Tensor];
        return elementwise("tanh", input);
    }
    static setupContext(
        ctx: GradientContext,
        inputs: FunctionInput[],
        output: Tensor
    ): void {
        const [input] = inputs as [Tensor];
        ctx.saveForBackward(input);
    }
    static backward(ctx: GradientContext, outputGrad: Tensor): GradientFunctionOutput[] {
        const [input] = ctx.savedTensors as [Tensor];
        return elementwiseGrad("tanh", outputGrad, input);
    }
}
export class TruncFunction extends AutoFunction {
    static forward(inputs: FunctionInput[]): Tensor {
        const [input] = inputs as [Tensor];
        return elementwise("trunc", input);
    }
    static setupContext(
        ctx: GradientContext,
        inputs: FunctionInput[],
        output: Tensor
    ): void {
        const [input] = inputs as [Tensor];
        ctx.saveForBackward(input);
    }
    static backward(ctx: GradientContext, outputGrad: Tensor): GradientFunctionOutput[] {
        const [input] = ctx.savedTensors as [Tensor];
        return elementwiseGrad("trunc", outputGrad, input);
    }
}
export class XlogyFunction extends AutoFunction {
    static forward(inputs: FunctionInput[]): Tensor {
        const [input, other] = inputs as [Tensor, Tensor];
        return elementwise("xlogy", input, other);
    }
    static setupContext(
        ctx: GradientContext,
        inputs: FunctionInput[],
        output: Tensor
    ): void {
        const [input, other] = inputs as [Tensor, Tensor];
        ctx.saveForBackward(input, other);
    }
    static backward(ctx: GradientContext, outputGrad: Tensor): GradientFunctionOutput[] {
        const [input, other] = ctx.savedTensors as [Tensor, Tensor];
        return elementwiseGrad("xlogy", outputGrad, input, other);
    }
}
export class AllFunction extends AutoFunction {
    static forward(inputs: FunctionInput[]): Tensor {
        let [input, dim, keepdim] = inputs as [Tensor, number | number[] | undefined, boolean | undefined];
        if (dim !== undefined) {
            dim = Array.isArray(dim) && dim.length === 1 ? dim[0] : dim;
            if (typeof dim === "number") {
                const inputShape = input.shape;
                let outputShape = input.shape.slice();
                outputShape[dim] = 1;
                let outputStrides = defaultStrides(outputShape);
                const params = {
                    size: shapeSize(outputShape),
                    inputShape0: input.shape.length > 0 ? input.shape[0] : 1,
                    inputStride0: input.shape.length > 0 ? input.strides[0] : 1,
                    outputStride0: outputShape.length > 0 ? outputStrides[0] : 1,
                    inputShape1: input.shape.length > 1 ? input.shape[1] : 1,
                    inputStride1: input.shape.length > 1 ? input.strides[1] : 1,
                    outputStride1: outputShape.length > 1 ? outputStrides[1] : 1,
                    inputShape2: input.shape.length > 2 ? input.shape[2] : 1,
                    inputStride2: input.shape.length > 2 ? input.strides[2] : 1,
                    outputStride2: outputShape.length > 2 ? outputStrides[2] : 1,
                    inputShape3: input.shape.length > 3 ? input.shape[3] : 1,
                    inputStride3: input.shape.length > 3 ? input.strides[3] : 1,
                    outputStride3: outputShape.length > 3 ? outputStrides[3] : 1,
                };
                if (!keepdim) outputShape.splice(dim, 1);
                return input.runKernel("all_dim", {dim,maxdim:inputShape.length,dtype:"float32"}, params, [outputShape])[0];
            } else {
                throw new Error("Multi-dimension reduction not supported");
            }
        } else {
            const params = {
                size: shapeSize(input.shape),
            };
            return input.runKernel("all", {"dtype":"float32","workgroupSize":256}, params, [[]])[0];
        }
    }
    static setupContext(
        ctx: GradientContext,
        inputs: FunctionInput[],
        output: Tensor
    ): void {
        let [input, dim, keepdim] = inputs as [Tensor, number | number[] | undefined, boolean | undefined];
        ctx.dim = dim;
        ctx.keepdim = keepdim;
        ctx.saveForBackward(input, output);
    }
    static backward(ctx: GradientContext, outputGrad: Tensor): GradientFunctionOutput[] {
        const [input, output] = ctx.savedTensors as [Tensor, Tensor];
        const dim: number | number[] | undefined = ctx.dim;
        const keepdim: boolean | undefined = ctx.keepdim;
        if (dim !== undefined) {
            if (typeof dim === "number") {
                const params = {
                    size: shapeSize(input.shape),
                };
                return input.runKernel("all_dim_grad", {"dtype":"float32","workgroupSize":256}, params, [input.shape], output, outputGrad);
            } else {
                throw new Error("Multi-dimension backward reduction not supported");
            }
        } else {
            const params = {
                size: shapeSize(input.shape),
            };
            return input.runKernel("all_grad", {"dtype":"float32","workgroupSize":256}, params, [input.shape], output, outputGrad);
        }
    }
}
export class AnyFunction extends AutoFunction {
    static forward(inputs: FunctionInput[]): Tensor {
        let [input, dim, keepdim] = inputs as [Tensor, number | number[] | undefined, boolean | undefined];
        if (dim !== undefined) {
            dim = Array.isArray(dim) && dim.length === 1 ? dim[0] : dim;
            if (typeof dim === "number") {
                const inputShape = input.shape;
                let outputShape = input.shape.slice();
                outputShape[dim] = 1;
                let outputStrides = defaultStrides(outputShape);
                const params = {
                    size: shapeSize(outputShape),
                    inputShape0: input.shape.length > 0 ? input.shape[0] : 1,
                    inputStride0: input.shape.length > 0 ? input.strides[0] : 1,
                    outputStride0: outputShape.length > 0 ? outputStrides[0] : 1,
                    inputShape1: input.shape.length > 1 ? input.shape[1] : 1,
                    inputStride1: input.shape.length > 1 ? input.strides[1] : 1,
                    outputStride1: outputShape.length > 1 ? outputStrides[1] : 1,
                    inputShape2: input.shape.length > 2 ? input.shape[2] : 1,
                    inputStride2: input.shape.length > 2 ? input.strides[2] : 1,
                    outputStride2: outputShape.length > 2 ? outputStrides[2] : 1,
                    inputShape3: input.shape.length > 3 ? input.shape[3] : 1,
                    inputStride3: input.shape.length > 3 ? input.strides[3] : 1,
                    outputStride3: outputShape.length > 3 ? outputStrides[3] : 1,
                };
                if (!keepdim) outputShape.splice(dim, 1);
                return input.runKernel("any_dim", {dim,maxdim:inputShape.length,dtype:"float32"}, params, [outputShape])[0];
            } else {
                throw new Error("Multi-dimension reduction not supported");
            }
        } else {
            const params = {
                size: shapeSize(input.shape),
            };
            return input.runKernel("any", {"dtype":"float32","workgroupSize":256}, params, [[]])[0];
        }
    }
    static setupContext(
        ctx: GradientContext,
        inputs: FunctionInput[],
        output: Tensor
    ): void {
        let [input, dim, keepdim] = inputs as [Tensor, number | number[] | undefined, boolean | undefined];
        ctx.dim = dim;
        ctx.keepdim = keepdim;
        ctx.saveForBackward(input, output);
    }
    static backward(ctx: GradientContext, outputGrad: Tensor): GradientFunctionOutput[] {
        const [input, output] = ctx.savedTensors as [Tensor, Tensor];
        const dim: number | number[] | undefined = ctx.dim;
        const keepdim: boolean | undefined = ctx.keepdim;
        if (dim !== undefined) {
            if (typeof dim === "number") {
                const params = {
                    size: shapeSize(input.shape),
                };
                return input.runKernel("any_dim_grad", {"dtype":"float32","workgroupSize":256}, params, [input.shape], output, outputGrad);
            } else {
                throw new Error("Multi-dimension backward reduction not supported");
            }
        } else {
            const params = {
                size: shapeSize(input.shape),
            };
            return input.runKernel("any_grad", {"dtype":"float32","workgroupSize":256}, params, [input.shape], output, outputGrad);
        }
    }
}
export class MeanFunction extends AutoFunction {
    static forward(inputs: FunctionInput[]): Tensor {
        let [input, dim, keepdim] = inputs as [Tensor, number | number[] | undefined, boolean | undefined];
        if (dim !== undefined) {
            dim = Array.isArray(dim) && dim.length === 1 ? dim[0] : dim;
            if (typeof dim === "number") {
                const inputShape = input.shape;
                let outputShape = input.shape.slice();
                outputShape[dim] = 1;
                let outputStrides = defaultStrides(outputShape);
                const params = {
                    size: shapeSize(outputShape),
                    inputShape0: input.shape.length > 0 ? input.shape[0] : 1,
                    inputStride0: input.shape.length > 0 ? input.strides[0] : 1,
                    outputStride0: outputShape.length > 0 ? outputStrides[0] : 1,
                    inputShape1: input.shape.length > 1 ? input.shape[1] : 1,
                    inputStride1: input.shape.length > 1 ? input.strides[1] : 1,
                    outputStride1: outputShape.length > 1 ? outputStrides[1] : 1,
                    inputShape2: input.shape.length > 2 ? input.shape[2] : 1,
                    inputStride2: input.shape.length > 2 ? input.strides[2] : 1,
                    outputStride2: outputShape.length > 2 ? outputStrides[2] : 1,
                    inputShape3: input.shape.length > 3 ? input.shape[3] : 1,
                    inputStride3: input.shape.length > 3 ? input.strides[3] : 1,
                    outputStride3: outputShape.length > 3 ? outputStrides[3] : 1,
                };
                if (!keepdim) outputShape.splice(dim, 1);
                return input.runKernel("mean_dim", {dim,maxdim:inputShape.length,dtype:"float32"}, params, [outputShape])[0];
            } else {
                throw new Error("Multi-dimension reduction not supported");
            }
        } else {
            const params = {
                size: shapeSize(input.shape),
            };
            return input.runKernel("mean", {"dtype":"float32","workgroupSize":256}, params, [[]])[0];
        }
    }
    static setupContext(
        ctx: GradientContext,
        inputs: FunctionInput[],
        output: Tensor
    ): void {
        let [input, dim, keepdim] = inputs as [Tensor, number | number[] | undefined, boolean | undefined];
        ctx.dim = dim;
        ctx.keepdim = keepdim;
        ctx.saveForBackward(input, output);
    }
    static backward(ctx: GradientContext, outputGrad: Tensor): GradientFunctionOutput[] {
        const [input, output] = ctx.savedTensors as [Tensor, Tensor];
        const dim: number | number[] | undefined = ctx.dim;
        const keepdim: boolean | undefined = ctx.keepdim;
        if (dim !== undefined) {
            if (typeof dim === "number") {
                const params = {
                    size: shapeSize(input.shape),
                };
                return input.runKernel("mean_dim_grad", {"dtype":"float32","workgroupSize":256}, params, [input.shape], output, outputGrad);
            } else {
                throw new Error("Multi-dimension backward reduction not supported");
            }
        } else {
            const params = {
                size: shapeSize(input.shape),
            };
            return input.runKernel("mean_grad", {"dtype":"float32","workgroupSize":256}, params, [input.shape], output, outputGrad);
        }
    }
}
export class NormFunction extends AutoFunction {
    static forward(inputs: FunctionInput[]): Tensor {
        let [input, dim, keepdim] = inputs as [Tensor, number | number[] | undefined, boolean | undefined];
        if (dim !== undefined) {
            dim = Array.isArray(dim) && dim.length === 1 ? dim[0] : dim;
            if (typeof dim === "number") {
                const inputShape = input.shape;
                let outputShape = input.shape.slice();
                outputShape[dim] = 1;
                let outputStrides = defaultStrides(outputShape);
                const params = {
                    size: shapeSize(outputShape),
                    inputShape0: input.shape.length > 0 ? input.shape[0] : 1,
                    inputStride0: input.shape.length > 0 ? input.strides[0] : 1,
                    outputStride0: outputShape.length > 0 ? outputStrides[0] : 1,
                    inputShape1: input.shape.length > 1 ? input.shape[1] : 1,
                    inputStride1: input.shape.length > 1 ? input.strides[1] : 1,
                    outputStride1: outputShape.length > 1 ? outputStrides[1] : 1,
                    inputShape2: input.shape.length > 2 ? input.shape[2] : 1,
                    inputStride2: input.shape.length > 2 ? input.strides[2] : 1,
                    outputStride2: outputShape.length > 2 ? outputStrides[2] : 1,
                    inputShape3: input.shape.length > 3 ? input.shape[3] : 1,
                    inputStride3: input.shape.length > 3 ? input.strides[3] : 1,
                    outputStride3: outputShape.length > 3 ? outputStrides[3] : 1,
                };
                if (!keepdim) outputShape.splice(dim, 1);
                return input.runKernel("norm_dim", {dim,maxdim:inputShape.length,dtype:"float32"}, params, [outputShape])[0];
            } else {
                throw new Error("Multi-dimension reduction not supported");
            }
        } else {
            const params = {
                size: shapeSize(input.shape),
            };
            return input.runKernel("norm", {"dtype":"float32","workgroupSize":256}, params, [[]])[0];
        }
    }
    static setupContext(
        ctx: GradientContext,
        inputs: FunctionInput[],
        output: Tensor
    ): void {
        let [input, dim, keepdim] = inputs as [Tensor, number | number[] | undefined, boolean | undefined];
        ctx.dim = dim;
        ctx.keepdim = keepdim;
        ctx.saveForBackward(input, output);
    }
    static backward(ctx: GradientContext, outputGrad: Tensor): GradientFunctionOutput[] {
        const [input, output] = ctx.savedTensors as [Tensor, Tensor];
        const dim: number | number[] | undefined = ctx.dim;
        const keepdim: boolean | undefined = ctx.keepdim;
        if (dim !== undefined) {
            if (typeof dim === "number") {
                const params = {
                    size: shapeSize(input.shape),
                };
                return input.runKernel("norm_dim_grad", {"dtype":"float32","workgroupSize":256}, params, [input.shape], output, outputGrad);
            } else {
                throw new Error("Multi-dimension backward reduction not supported");
            }
        } else {
            const params = {
                size: shapeSize(input.shape),
            };
            return input.runKernel("norm_grad", {"dtype":"float32","workgroupSize":256}, params, [input.shape], output, outputGrad);
        }
    }
}
export class ProdFunction extends AutoFunction {
    static forward(inputs: FunctionInput[]): Tensor {
        let [input, dim, keepdim] = inputs as [Tensor, number | number[] | undefined, boolean | undefined];
        if (dim !== undefined) {
            dim = Array.isArray(dim) && dim.length === 1 ? dim[0] : dim;
            if (typeof dim === "number") {
                const inputShape = input.shape;
                let outputShape = input.shape.slice();
                outputShape[dim] = 1;
                let outputStrides = defaultStrides(outputShape);
                const params = {
                    size: shapeSize(outputShape),
                    inputShape0: input.shape.length > 0 ? input.shape[0] : 1,
                    inputStride0: input.shape.length > 0 ? input.strides[0] : 1,
                    outputStride0: outputShape.length > 0 ? outputStrides[0] : 1,
                    inputShape1: input.shape.length > 1 ? input.shape[1] : 1,
                    inputStride1: input.shape.length > 1 ? input.strides[1] : 1,
                    outputStride1: outputShape.length > 1 ? outputStrides[1] : 1,
                    inputShape2: input.shape.length > 2 ? input.shape[2] : 1,
                    inputStride2: input.shape.length > 2 ? input.strides[2] : 1,
                    outputStride2: outputShape.length > 2 ? outputStrides[2] : 1,
                    inputShape3: input.shape.length > 3 ? input.shape[3] : 1,
                    inputStride3: input.shape.length > 3 ? input.strides[3] : 1,
                    outputStride3: outputShape.length > 3 ? outputStrides[3] : 1,
                };
                if (!keepdim) outputShape.splice(dim, 1);
                return input.runKernel("prod_dim", {dim,maxdim:inputShape.length,dtype:"float32"}, params, [outputShape])[0];
            } else {
                throw new Error("Multi-dimension reduction not supported");
            }
        } else {
            const params = {
                size: shapeSize(input.shape),
            };
            return input.runKernel("prod", {"dtype":"float32","workgroupSize":256}, params, [[]])[0];
        }
    }
    static setupContext(
        ctx: GradientContext,
        inputs: FunctionInput[],
        output: Tensor
    ): void {
        let [input, dim, keepdim] = inputs as [Tensor, number | number[] | undefined, boolean | undefined];
        ctx.dim = dim;
        ctx.keepdim = keepdim;
        ctx.saveForBackward(input, output);
    }
    static backward(ctx: GradientContext, outputGrad: Tensor): GradientFunctionOutput[] {
        const [input, output] = ctx.savedTensors as [Tensor, Tensor];
        const dim: number | number[] | undefined = ctx.dim;
        const keepdim: boolean | undefined = ctx.keepdim;
        if (dim !== undefined) {
            if (typeof dim === "number") {
                const params = {
                    size: shapeSize(input.shape),
                };
                return input.runKernel("prod_dim_grad", {"dtype":"float32","workgroupSize":256}, params, [input.shape], output, outputGrad);
            } else {
                throw new Error("Multi-dimension backward reduction not supported");
            }
        } else {
            const params = {
                size: shapeSize(input.shape),
            };
            return input.runKernel("prod_grad", {"dtype":"float32","workgroupSize":256}, params, [input.shape], output, outputGrad);
        }
    }
}
export class SumFunction extends AutoFunction {
    static forward(inputs: FunctionInput[]): Tensor {
        let [input, dim, keepdim] = inputs as [Tensor, number | number[] | undefined, boolean | undefined];
        if (dim !== undefined) {
            dim = Array.isArray(dim) && dim.length === 1 ? dim[0] : dim;
            if (typeof dim === "number") {
                const inputShape = input.shape;
                let outputShape = input.shape.slice();
                outputShape[dim] = 1;
                let outputStrides = defaultStrides(outputShape);
                const params = {
                    size: shapeSize(outputShape),
                    inputShape0: input.shape.length > 0 ? input.shape[0] : 1,
                    inputStride0: input.shape.length > 0 ? input.strides[0] : 1,
                    outputStride0: outputShape.length > 0 ? outputStrides[0] : 1,
                    inputShape1: input.shape.length > 1 ? input.shape[1] : 1,
                    inputStride1: input.shape.length > 1 ? input.strides[1] : 1,
                    outputStride1: outputShape.length > 1 ? outputStrides[1] : 1,
                    inputShape2: input.shape.length > 2 ? input.shape[2] : 1,
                    inputStride2: input.shape.length > 2 ? input.strides[2] : 1,
                    outputStride2: outputShape.length > 2 ? outputStrides[2] : 1,
                    inputShape3: input.shape.length > 3 ? input.shape[3] : 1,
                    inputStride3: input.shape.length > 3 ? input.strides[3] : 1,
                    outputStride3: outputShape.length > 3 ? outputStrides[3] : 1,
                };
                if (!keepdim) outputShape.splice(dim, 1);
                return input.runKernel("sum_dim", {dim,maxdim:inputShape.length,dtype:"float32"}, params, [outputShape])[0];
            } else {
                throw new Error("Multi-dimension reduction not supported");
            }
        } else {
            const params = {
                size: shapeSize(input.shape),
            };
            return input.runKernel("sum", {"dtype":"float32","workgroupSize":256}, params, [[]])[0];
        }
    }
    static setupContext(
        ctx: GradientContext,
        inputs: FunctionInput[],
        output: Tensor
    ): void {
        let [input, dim, keepdim] = inputs as [Tensor, number | number[] | undefined, boolean | undefined];
        ctx.dim = dim;
        ctx.keepdim = keepdim;
        ctx.saveForBackward(input, output);
    }
    static backward(ctx: GradientContext, outputGrad: Tensor): GradientFunctionOutput[] {
        const [input, output] = ctx.savedTensors as [Tensor, Tensor];
        const dim: number | number[] | undefined = ctx.dim;
        const keepdim: boolean | undefined = ctx.keepdim;
        if (dim !== undefined) {
            if (typeof dim === "number") {
                const params = {
                    size: shapeSize(input.shape),
                };
                return input.runKernel("sum_dim_grad", {"dtype":"float32","workgroupSize":256}, params, [input.shape], output, outputGrad);
            } else {
                throw new Error("Multi-dimension backward reduction not supported");
            }
        } else {
            const params = {
                size: shapeSize(input.shape),
            };
            return input.runKernel("sum_grad", {"dtype":"float32","workgroupSize":256}, params, [input.shape], output, outputGrad);
        }
    }
}
export class CountNonzeroFunction extends AutoFunction {
    static forward(inputs: FunctionInput[]): Tensor {
        let [input, dim, keepdim] = inputs as [Tensor, number | number[] | undefined, boolean | undefined];
        if (dim !== undefined) {
            dim = Array.isArray(dim) && dim.length === 1 ? dim[0] : dim;
            if (typeof dim === "number") {
                const inputShape = input.shape;
                let outputShape = input.shape.slice();
                outputShape[dim] = 1;
                let outputStrides = defaultStrides(outputShape);
                const params = {
                    size: shapeSize(outputShape),
                    inputShape0: input.shape.length > 0 ? input.shape[0] : 1,
                    inputStride0: input.shape.length > 0 ? input.strides[0] : 1,
                    outputStride0: outputShape.length > 0 ? outputStrides[0] : 1,
                    inputShape1: input.shape.length > 1 ? input.shape[1] : 1,
                    inputStride1: input.shape.length > 1 ? input.strides[1] : 1,
                    outputStride1: outputShape.length > 1 ? outputStrides[1] : 1,
                    inputShape2: input.shape.length > 2 ? input.shape[2] : 1,
                    inputStride2: input.shape.length > 2 ? input.strides[2] : 1,
                    outputStride2: outputShape.length > 2 ? outputStrides[2] : 1,
                    inputShape3: input.shape.length > 3 ? input.shape[3] : 1,
                    inputStride3: input.shape.length > 3 ? input.strides[3] : 1,
                    outputStride3: outputShape.length > 3 ? outputStrides[3] : 1,
                };
                if (!keepdim) outputShape.splice(dim, 1);
                return input.runKernel("countNonzero_dim", {dim,maxdim:inputShape.length,dtype:"float32"}, params, [outputShape])[0];
            } else {
                throw new Error("Multi-dimension reduction not supported");
            }
        } else {
            const params = {
                size: shapeSize(input.shape),
            };
            return input.runKernel("countNonzero", {"dtype":"float32","workgroupSize":256}, params, [[]])[0];
        }
    }
    static setupContext(
        ctx: GradientContext,
        inputs: FunctionInput[],
        output: Tensor
    ): void {
        let [input, dim, keepdim] = inputs as [Tensor, number | number[] | undefined, boolean | undefined];
        ctx.dim = dim;
        ctx.keepdim = keepdim;
        ctx.saveForBackward(input, output);
    }
    static backward(ctx: GradientContext, outputGrad: Tensor): GradientFunctionOutput[] {
        const [input, output] = ctx.savedTensors as [Tensor, Tensor];
        const dim: number | number[] | undefined = ctx.dim;
        const keepdim: boolean | undefined = ctx.keepdim;
        if (dim !== undefined) {
            if (typeof dim === "number") {
                const params = {
                    size: shapeSize(input.shape),
                };
                return input.runKernel("countNonzero_dim_grad", {"dtype":"float32","workgroupSize":256}, params, [input.shape], output, outputGrad);
            } else {
                throw new Error("Multi-dimension backward reduction not supported");
            }
        } else {
            const params = {
                size: shapeSize(input.shape),
            };
            return input.runKernel("countNonzero_grad", {"dtype":"float32","workgroupSize":256}, params, [input.shape], output, outputGrad);
        }
    }
}
