import { AnOpSpec } from "./op_spec";

export const registry: AnOpSpec[] = [
    // https://pytorch.org/docs/stable/torch.html
    // === Math operations / Pointwise Ops ===
    {
        name: "abs",
        aliases: ["absolute"],
        type: "unary",
        forward: "output = abs(input)",
        backward: "inputGrad = input == 0 ? 0 : (input > 0 ? outputGrad : -outputGrad)",
    },
    {
        name: "acos",
        aliases: ["arccos"],
        type: "unary",
        forward: "output = acos(input)",
        backward: "inputGrad = -outputGrad / sqrt(1 - input * input)",
    },
    {
        name: "acosh",
        aliases: ["arccosh"],
        type: "unary",
        forward: "output = acosh(input)",
        backward: "inputGrad = outputGrad / sqrt(input * input - 1)",
    },
    {
        name: "add",
        type: "binary",
        alpha: true,
        forward: "output = input + other * alpha",
        backward: "inputGrad = outputGrad; otherGrad = outputGrad * alpha",
    },
    // addcdiv: trinary
    // addcmul: trinary
    // angle: complex
    {
        name: "asin",
        aliases: ["arcsin"],
        type: "unary",
        forward: "output = asin(input)",
        backward: "inputGrad = outputGrad / sqrt(1 - input * input)",
    },
    {
        name: "asinh",
        aliases: ["arcsinh"],
        type: "unary",
        forward: "output = asinh(input)",
        backward: "inputGrad = outputGrad / sqrt(input * input + 1)",
    },
    {
        name: "atan",
        aliases: ["arctan"],
        type: "unary",
        forward: "output = atan(input)",
        backward: "inputGrad = outputGrad / (input * input + 1)",
    },
    {
        name: "atan2",
        aliases: ["arctan2"],
        type: "binary",
        // WGSL leaves atan2(0, 0) undefined; PyTorch gives 0 with 0 gradients.
        forward: "output = input == 0.0 && other == 0.0 ? 0.0 : atan2(input, other)",
        backward: "var denom = input * input + other * other; inputGrad = denom == 0.0 ? 0.0 : outputGrad * other / denom; otherGrad = denom == 0.0 ? 0.0 : -outputGrad * input / denom",
    },
    // bitwise_not: integral or boolean type
    // bitwise_and: integral or boolean type
    // bitwise_or: integral or boolean type
    // bitwise_xor: integral or boolean type
    // bitwise_left_shift: integral or boolean type
    // bitwise_right_shift: integral or boolean type
    {
        name: "ceil",
        type: "unary",
        forward: "output = ceil(input)",
        backward: "inputGrad = 0",
    },
    // clamp: beta
    // clip: alias for clamp
    // conj_physical: complex
    {
        name: "copysign",
        type: "binary",
        forward: "output = other >= 0 ? abs(input) : -abs(input)",
        backward: "var dir = other >= 0 ? (input >= 0 ? 1.0 : -1.0) : (input >= 0 ? -1.0 : 1.0); inputGrad = input == 0.0 ? 0.0 : outputGrad * dir; otherGrad = 0",
    },
    {
        name: "cos",
        type: "unary",
        forward: "output = cos(input)",
        backward: "inputGrad = -outputGrad * sin(input)",
    },
    {
        name: "cosh",
        type: "unary",
        forward: "output = cosh(input)",
        backward: "inputGrad = outputGrad * sinh(input)",
    },
    {
        name: "deg2rad",
        type: "unary",
        forward: "output = input * 0.017453292519943295",
        backward: "inputGrad = outputGrad * 0.017453292519943295",
    },
    {
        name: "div",
        aliases: ["divide"],
        type: "binary",
        forward: "output = input / other",
        backward: "inputGrad = outputGrad / other; otherGrad = -outputGrad * input / (other * other)",
    },
    // digamma: special
    {
        name: "erf",
        type: "unary",
        // Abramowitz and Stegun 7.1.26 (absolute error <= 1.5e-7), with the
        // erfc polynomial `q` evaluated on |x| so it never cancels.
        forward: "var ax = abs(input); var t = 1.0 / (1.0 + 0.3275911 * ax); var q = ((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * exp(-ax * ax); output = sign(input) * (1.0 - q)",
        backward: "inputGrad = outputGrad * 1.1283791670955126 * exp(-input * input)",
    },
    // erfc: special
    // erfinv: special
    {
        name: "exp",
        type: "unary",
        forward: "output = exp(input)",
        backward: "inputGrad = outputGrad * exp(input)",
    },
    {
        name: "exp2",
        type: "unary",
        forward: "output = exp2(input)",
        backward: "inputGrad = outputGrad * exp2(input) * 0.6931471805599453",
    },
    {
        name: "expm1",
        type: "unary",
        forward: "output = exp(input) - 1.0",
        backward: "inputGrad = outputGrad * exp(input)",
    },
    // fake_quantize_per_channel_affine: quantization
    // fake_quantize_per_tensor_affine: quantization
    // float_power: double
    {
        name: "floor",
        type: "unary",
        forward: "output = floor(input)",
        backward: "inputGrad = 0",
    },
    // floor_divide: deprecated
    // fmod: meh
    {
        name: "frac",
        type: "unary",
        forward: "output = input >= 0.0 ? fract(input) : -fract(-input)",
        backward: "inputGrad = outputGrad",
    },
    // frexp: jfc
    // gradient: jfc
    {
        name: "hypot",
        type: "binary",
        forward: "output = sqrt(input * input + other * other)",
        backward: "inputGrad = outputGrad * input / sqrt(input * input + other * other); otherGrad = outputGrad * other / sqrt(input * input + other * other)",
    },
    // i0: special
    // igamma: special
    // igammac: special
    // imag: complex
    {
        name: "ldexp",
        type: "binary",
        forward: "output = input * pow(2.0, other)",
        backward: "var out = pow(2.0, other); inputGrad = outputGrad * out; otherGrad = outputGrad * input * out * 0.6931471805599453",
    },
    // lerp: trinary
    // lgamma: idk
    {
        name: "log",
        type: "unary",
        forward: "output = log(input)",
        backward: "inputGrad = outputGrad / input",
    },
    {
        name: "log10",
        type: "unary",
        forward: "output = log(input) * 0.4342944819032518",
        backward: "inputGrad = outputGrad / (input * 2.302585092994046)",
    },
    {
        name: "log1p",
        type: "unary",
        forward: "output = log(input + 1.0)",
        backward: "inputGrad = outputGrad / (input + 1.0)",
    },
    {
        name: "log2",
        type: "unary",
        forward: "output = log2(input)",
        backward: "inputGrad = outputGrad / (input * 0.6931471805599453)",
    },
    {
        name: "logaddexp",
        type: "binary",
        forward: "output = log(exp(input) + exp(other))",
        backward: "var ein = exp(input); var eoth = exp(other); var addeinv = outputGrad/(ein + eoth); inputGrad = addeinv * ein; otherGrad = addeinv * eoth",
    },
    {
        name: "logaddexp2",
        type: "binary",
        forward: "output = log2(exp2(input) + exp2(other))",
        backward: "var ein = exp2(input); var eoth = exp2(other); var sum_ein_eoth = ein + eoth; inputGrad = outputGrad * (ein / sum_ein_eoth); otherGrad = outputGrad * (eoth / sum_ein_eoth );",
    },
    // logical_and: boolean
    // logical_not: boolean
    // logical_or: boolean
    // logical_xor: boolean
    // logit: yikes
    {
        name: "mul",
        aliases: ["multiply"],
        type: "binary",
        forward: "output = input * other",
        backward: "inputGrad = outputGrad * other; otherGrad = outputGrad * input",
    },
    // mvlgamma: special
    // nan_to_num: special
    {
        name: "neg",
        aliases: ["negative"],
        type: "unary",
        forward: "output = -input",
        backward: "inputGrad = -outputGrad",
    },
    // nextafter: jfc
    // polygamma: special
    {
        name: "positive",
        type: "unary",
        forward: "output = input",
        backward: "inputGrad = outputGrad",
    },
    {
        name: "pow",
        type: "binary",
        // forward: "output = pow(input, other)",
        // WGSL leaves pow(0, 0) undefined (it is NaN on Metal), so exponents
        // of 0 are special-cased, and the gradients follow PyTorch's
        // pow_backward and pow_backward_exponent.
        forward: `output = other == 0.0 ? 1.0 : input >= 0 || fract(other) != 0 ? pow(input, other) :
            pow(-input, other) * ((i32(other) & 1) != 0 ? -1f : 1f)`,
        backward: `inputGrad = other == 0.0 ? 0.0 : input >= 0 || fract(other) != 0 ? outputGrad * other * (other == 1.0 ? 1.0 : pow(input, other - 1.0)) :
            outputGrad * other * pow(-input, other - 1) * ((i32(other - 1) & 1) != 0 ? -1f : 1f);
        otherGrad = input == 0.0 && other >= 0.0 ? 0.0 : outputGrad * pow(input, other) * log(input)`,
    },
    // quantized_batch_norm: quantization
    // quantized_max_pool1d: quantization
    // quantized_max_pool2d: quantization
    {
        name: "rad2deg",
        type: "unary",
        forward: "output = input * 57.29577951308232",
        backward: "inputGrad = outputGrad * 57.29577951308232",
    },
    // real: complex
    {
        name: "reciprocal",
        type: "unary",
        forward: "output = 1.0 / input",
        backward: "inputGrad = -outputGrad / (input * input)",
    },
    {
        name: "relu",
        nnName: "ReLU",
        nnOp: true,
        type: "unary",
        forward: "output = max(input, 0.0)",
        backward: "inputGrad = input > 0.0 ? outputGrad : 0.0",
    },
    // remainder: meh
    {
        name: "round",
        type: "unary",
        forward: "output = round(input)",
        backward: "inputGrad = 0",
    },
    {
        name: "rsqrt",
        type: "unary",
        forward: "output = 1.0 / sqrt(input)",
        backward: "inputGrad = -outputGrad / (2.0 * sqrt(input) * input)",
    },
    // sgn: complex
    {
        name: "sigmoid",
        nnOp: true,
        type: "unary",
        forward: "output = 1.0 / (1.0 + exp(-input))",
        backward: "var out = 1.0 / (1.0 + exp(-input)); inputGrad = outputGrad * out * (1.0 - out)",
    },
    {
        name: "sign",
        type: "unary",
        forward: "output = sign(input)",
        backward: "inputGrad = 0",
    },
    {
        name: "silu",
        nnName: "SiLU",
        torchName: "torch.nn.functional.silu",
        nnOp: true,
        type: "unary",
        forward: "output = input / (1.0 + exp(-input))",
        backward: "var out = 1.0 / (1.0 + exp(-input)); inputGrad = outputGrad * (out + input * out * (1.0 - out))",
    },
    // signbit: integer
    {
        name: "sin",
        type: "unary",
        forward: "output = sin(input)",
        backward: "inputGrad = outputGrad * cos(input)",
    },
    {
        name: "sinc",
        type: "unary",
        forward: "var inpi = input * 3.141592653589793; output = input == 0.0 ? 1.0 : sin(inpi) / inpi",
        backward: "var inpi = input * 3.141592653589793; inputGrad = input == 0.0 ? 0.0 : (outputGrad * 3.141592653589793 * (inpi*cos(inpi) - sin(inpi)) / (inpi*inpi))",
    },
    {
        name: "sinh",
        type: "unary",
        forward: "output = sinh(input)",
        backward: "inputGrad = outputGrad * cosh(input)",
    },
    // softmax: artisanal
    {
        name: "sqrt",
        type: "unary",
        forward: "output = sqrt(input)",
        backward: "inputGrad = outputGrad / (2.0 * sqrt(input))",
    },
    {
        name: "square",
        type: "unary",
        forward: "output = input * input",
        backward: "inputGrad = outputGrad * 2.0 * input",
    },
    {
        name: "sub",
        aliases: ["subtract"],
        type: "binary",
        alpha: true,
        forward: "output = input - other * alpha",
        backward: "inputGrad = outputGrad; otherGrad = -outputGrad * alpha",
    },
    {
        name: "tan",
        type: "unary",
        forward: "output = tan(input)",
        backward: "inputGrad = outputGrad / (cos(input) * cos(input))",
        precision: 5, // fak: I don't know why but tan seems pretty inaccurate
    },
    {
        name: "tanh",
        nnOp: true,
        type: "unary",
        forward: "output = tanh(input)",
        backward: "inputGrad = outputGrad * (1.0 - tanh(input) * tanh(input))",
    },
    // true_divide: meh
    {
        name: "trunc",
        aliases: ["fix"],
        type: "unary",
        forward: "output = trunc(input)",
        backward: "inputGrad = 0",
    },
    {
        name: "xlogy",
        type: "binary",
        forward: "output = input == 0.0 ? 0.0 : input * log(other)",
        backward: "inputGrad = input == 0.0 && other <= 0.0 ? 0.0 : outputGrad * log(other); otherGrad = outputGrad * input / other;",
    },
    // === Non-linear activations (torch.nn.functional) ===
    // Every exp() and tanh() argument is bounded so neither branch of a
    // select can overflow. tanh(u) is replaced by sign(u) for |u| >= 9, where
    // it is already +-1 in f32, so 1 - tanh(u)^2 is exactly 0 there.
    {
        name: "gelu",
        type: "unary",
        // 0.5 x (1 + erf(x / sqrt(2))), with erf inlined as in `erf`. For
        // x < 0, 1 + erf(x / sqrt(2)) is erfc(|x| / sqrt(2)) = q exactly,
        // which avoids cancellation.
        forward: "var z = abs(input) * 0.7071067811865476; var t = 1.0 / (1.0 + 0.3275911 * z); var q = ((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * exp(-z * z); output = 0.5 * input * (input >= 0.0 ? 2.0 - q : q)",
        backward: "var z = abs(input) * 0.7071067811865476; var t = 1.0 / (1.0 + 0.3275911 * z); var q = ((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * exp(-z * z); inputGrad = outputGrad * (0.5 * (input >= 0.0 ? 2.0 - q : q) + input * 0.3989422804014327 * exp(-0.5 * input * input))",
    },
    {
        name: "geluTanh",
        type: "unary",
        forward: "var u = 0.7978845608028654 * (input + 0.044715 * input * input * input); var th = abs(u) >= 9.0 ? sign(u) : tanh(min(max(u, -9.0), 9.0)); output = 0.5 * input * (1.0 + th)",
        backward: "var x2 = input * input; var u = 0.7978845608028654 * (input + 0.044715 * input * x2); var th = abs(u) >= 9.0 ? sign(u) : tanh(min(max(u, -9.0), 9.0)); inputGrad = outputGrad * (0.5 * (1.0 + th) + 0.5 * input * (1.0 - th * th) * 0.7978845608028654 * (1.0 + 0.134145 * x2))",
    },
    {
        name: "hardsigmoid",
        nnName: "Hardsigmoid",
        torchName: "torch.nn.functional.hardsigmoid",
        nnOp: true,
        type: "unary",
        forward: "output = min(max(input + 3.0, 0.0), 6.0) / 6.0",
        backward: "inputGrad = input > -3.0 && input < 3.0 ? outputGrad / 6.0 : 0.0",
    },
    {
        name: "hardswish",
        nnName: "Hardswish",
        torchName: "torch.nn.functional.hardswish",
        nnOp: true,
        type: "unary",
        forward: "output = input * min(max(input + 3.0, 0.0), 6.0) / 6.0",
        backward: "inputGrad = input <= -3.0 ? 0.0 : (input < 3.0 ? outputGrad * (input / 3.0 + 0.5) : outputGrad)",
    },
    {
        name: "logsigmoid",
        nnName: "LogSigmoid",
        nnOp: true,
        type: "unary",
        forward: "output = min(input, 0.0) - log(1.0 + exp(-abs(input)))",
        backward: "var e = exp(-abs(input)); inputGrad = outputGrad * (input >= 0.0 ? e / (1.0 + e) : 1.0 / (1.0 + e))",
    },
    {
        name: "mish",
        nnName: "Mish",
        torchName: "torch.nn.functional.mish",
        nnOp: true,
        type: "unary",
        // tanh(softplus(x)) = n / (n + 2) with n = e^x (e^x + 2); like
        // PyTorch's softplus threshold, x > 20 is treated as tanh(...) = 1.
        forward: "var e = exp(min(input, 20.0)); var n = e * (e + 2.0); output = input * (n / (n + 2.0))",
        backward: "var e = exp(min(input, 20.0)); var n = e * (e + 2.0); var d = n + 2.0; inputGrad = outputGrad * (n / d + input * (4.0 * (n + 1.0) / (d * d)) * (e / (1.0 + e)))",
    },
    {
        name: "quickGelu",
        nnName: "QuickGELU",
        nnOp: true,
        type: "unary",
        forward: "var z = 1.702 * input; var e = exp(-abs(z)); var s = z >= 0.0 ? 1.0 / (1.0 + e) : e / (1.0 + e); output = input * s",
        backward: "var z = 1.702 * input; var e = exp(-abs(z)); var s = z >= 0.0 ? 1.0 / (1.0 + e) : e / (1.0 + e); inputGrad = outputGrad * (s + z * s * (1.0 - s))",
    },
    {
        name: "relu6",
        nnName: "ReLU6",
        torchName: "torch.nn.functional.relu6",
        nnOp: true,
        type: "unary",
        forward: "output = min(max(input, 0.0), 6.0)",
        backward: "inputGrad = input > 0.0 && input < 6.0 ? outputGrad : 0.0",
    },
    {
        name: "selu",
        nnName: "SELU",
        torchName: "torch.nn.functional.selu",
        nnOp: true,
        type: "unary",
        // scale = 1.0507009873554804934193349852946, scale * alpha = 1.7580993408473766
        forward: "output = input > 0.0 ? 1.0507009873554805 * input : 1.7580993408473766 * (exp(min(input, 0.0)) - 1.0)",
        backward: "inputGrad = input > 0.0 ? outputGrad * 1.0507009873554805 : outputGrad * 1.7580993408473766 * exp(min(input, 0.0))",
    },
    // === Math operations / Reduction Ops ===
    // argmax: indices
    // argmin: indices
    // amax: research
    // amin: research
    // minmax: two outputs
    {
        name: "all",
        type: "reduction",
        combineOp: "*",
        init: "output = 1.0",
        forward: "output = output * f32(input != 0.0)",
    },
    {
        name: "any",
        type: "reduction",
        combineOp: "+",
        init: "output = 0.0",
        forward: "output = output + f32(input != 0.0)",
        reduce: "output = f32(output != 0.0)",
    },
    // dist: idk
    // logsumexp: init is -inf
    // max: init is input
    {
        name: "mean",
        type: "reduction",
        combineOp: "+",
        init: "output = 0.0",
        forward: "output = output + input",
        reduce: "output = output / f32(inputSize)",
        backward: "inputGrad = outputGrad / f32(inputSize)",
    },
    // median: artisanal
    // min: init is input
    // mode: indices
    // nanmean: artisanal
    // nanmedian: artisanal
    // nansum: artisanal
    {
        name: "norm",
        type: "reduction",
        combineOp: "+",
        init: "output = 0.0",
        forward: "output = output + input * input",
        reduce: "output = sqrt(output)",
        backward: "inputGrad = outputGrad * input / output",
    },
    {
        name: "prod",
        type: "reduction",
        precision: 4,
        combineOp: "*",
        init: "output = 1.0",
        forward: "output = output * input",
        backward: "inputGrad = outputGrad * output / input",
    },
    // quantile: wtf
    // std: two step
    // std_mean: two step
    {
        name: "sum",
        type: "reduction",
        combineOp: "+",
        init: "output = 0.0",
        forward: "output = output + input",
        backward: "inputGrad = outputGrad",
    },
    // unique: omg
    // unique_consecutive: omg
    // var: two step
    // var_mean: two step
    {
        name: "countNonzero",
        torchName: "count_nonzero",
        type: "reduction",
        combineOp: "+",
        init: "output = 0.0",
        forward: "output = output + f32(input != 0.0)",
    }
];
