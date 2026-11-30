import { Tensor } from "./tensor";
import { Module } from "./nn_module";
/**
* ![Plot of relu and its gradient](../../plots/relu.svg)
*
* Calculates:
* ```js
* output = max(input, 0.0)
* ```
*
* Gradient:
* ```js
* inputGrad = input > 0.0 ? outputGrad : 0.0
* ```
*
*/
export class ReLU extends Module {
    forward(input: Tensor): Tensor {
        return input.relu();
    }
}
/**
* ![Plot of sigmoid and its gradient](../../plots/sigmoid.svg)
*
* Calculates:
* ```js
* output = 1.0 / (1.0 + exp(-input))
* ```
*
* Gradient:
* ```js
* var out = 1.0 / (1.0 + exp(-input)); inputGrad = outputGrad * out * (1.0 - out)
* ```
*
*/
export class Sigmoid extends Module {
    forward(input: Tensor): Tensor {
        return input.sigmoid();
    }
}
/**
* ![Plot of silu and its gradient](../../plots/silu.svg)
*
* Calculates:
* ```js
* output = input / (1.0 + exp(-input))
* ```
*
* Gradient:
* ```js
* var out = 1.0 / (1.0 + exp(-input)); inputGrad = outputGrad * (out + input * out * (1.0 - out))
* ```
*
*/
export class SiLU extends Module {
    forward(input: Tensor): Tensor {
        return input.silu();
    }
}
/**
* ![Plot of tanh and its gradient](../../plots/tanh.svg)
*
* Calculates:
* ```js
* output = tanh(input)
* ```
*
* Gradient:
* ```js
* inputGrad = outputGrad * (1.0 - tanh(input) * tanh(input))
* ```
*
*/
export class Tanh extends Module {
    forward(input: Tensor): Tensor {
        return input.tanh();
    }
}
/**
* ![Plot of hardsigmoid and its gradient](../../plots/hardsigmoid.svg)
*
* Calculates:
* ```js
* output = min(max(input + 3.0, 0.0), 6.0) / 6.0
* ```
*
* Gradient:
* ```js
* inputGrad = input > -3.0 && input < 3.0 ? outputGrad / 6.0 : 0.0
* ```
*
*/
export class Hardsigmoid extends Module {
    forward(input: Tensor): Tensor {
        return input.hardsigmoid();
    }
}
/**
* ![Plot of hardswish and its gradient](../../plots/hardswish.svg)
*
* Calculates:
* ```js
* output = input * min(max(input + 3.0, 0.0), 6.0) / 6.0
* ```
*
* Gradient:
* ```js
* inputGrad = input <= -3.0 ? 0.0 : (input < 3.0 ? outputGrad * (input / 3.0 + 0.5) : outputGrad)
* ```
*
*/
export class Hardswish extends Module {
    forward(input: Tensor): Tensor {
        return input.hardswish();
    }
}
/**
* ![Plot of logsigmoid and its gradient](../../plots/logsigmoid.svg)
*
* Calculates:
* ```js
* output = min(input, 0.0) - log(1.0 + exp(-abs(input)))
* ```
*
* Gradient:
* ```js
* var e = exp(-abs(input)); inputGrad = outputGrad * (input >= 0.0 ? e / (1.0 + e) : 1.0 / (1.0 + e))
* ```
*
*/
export class LogSigmoid extends Module {
    forward(input: Tensor): Tensor {
        return input.logsigmoid();
    }
}
/**
* ![Plot of mish and its gradient](../../plots/mish.svg)
*
* Calculates:
* ```js
* var e = exp(min(input, 20.0)); var n = e * (e + 2.0); output = input * (n / (n + 2.0))
* ```
*
* Gradient:
* ```js
* var e = exp(min(input, 20.0)); var n = e * (e + 2.0); var d = n + 2.0; inputGrad = outputGrad * (n / d + input * (4.0 * (n + 1.0) / (d * d)) * (e / (1.0 + e)))
* ```
*
*/
export class Mish extends Module {
    forward(input: Tensor): Tensor {
        return input.mish();
    }
}
/**
* ![Plot of quickGelu and its gradient](../../plots/quickGelu.svg)
*
* Calculates:
* ```js
* var z = 1.702 * input; var e = exp(-abs(z)); var s = z >= 0.0 ? 1.0 / (1.0 + e) : e / (1.0 + e); output = input * s
* ```
*
* Gradient:
* ```js
* var z = 1.702 * input; var e = exp(-abs(z)); var s = z >= 0.0 ? 1.0 / (1.0 + e) : e / (1.0 + e); inputGrad = outputGrad * (s + z * s * (1.0 - s))
* ```
*
*/
export class QuickGELU extends Module {
    forward(input: Tensor): Tensor {
        return input.quickGelu();
    }
}
/**
* ![Plot of relu6 and its gradient](../../plots/relu6.svg)
*
* Calculates:
* ```js
* output = min(max(input, 0.0), 6.0)
* ```
*
* Gradient:
* ```js
* inputGrad = input > 0.0 && input < 6.0 ? outputGrad : 0.0
* ```
*
*/
export class ReLU6 extends Module {
    forward(input: Tensor): Tensor {
        return input.relu6();
    }
}
/**
* ![Plot of selu and its gradient](../../plots/selu.svg)
*
* Calculates:
* ```js
* output = input > 0.0 ? 1.0507009873554805 * input : 1.7580993408473766 * (exp(min(input, 0.0)) - 1.0)
* ```
*
* Gradient:
* ```js
* inputGrad = input > 0.0 ? outputGrad * 1.0507009873554805 : outputGrad * 1.7580993408473766 * exp(min(input, 0.0))
* ```
*
*/
export class SELU extends Module {
    forward(input: Tensor): Tensor {
        return input.selu();
    }
}
