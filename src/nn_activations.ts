import { Module } from "./nn_module";
import { QuickGELU, ReLU, ReLU6, Sigmoid, SiLU, Tanh, Mish } from "./nn_opgen";
import type { Tensor } from "./tensor";

export type GELUApproximate = "none" | "tanh";

/**
 * Applies the Gaussian Error Linear Unit: `x * Φ(x)` exactly when
 * `approximate` is `"none"`, or its tanh approximation when it is `"tanh"`.
 */
export class GELU extends Module {
    readonly approximate: GELUApproximate;
    constructor(approximate: GELUApproximate | { approximate?: GELUApproximate } = "none") {
        super();
        const value = typeof approximate === "string" ? approximate : approximate.approximate ?? "none";
        if (value !== "none" && value !== "tanh") {
            throw new Error(`GELU: approximate must be 'none' or 'tanh', got '${value}'`);
        }
        this.approximate = value;
    }
    forward(input: Tensor): Tensor {
        return input.gelu(this.approximate);
    }
}

/** A placeholder that returns its input unchanged. Constructor arguments are ignored. */
export class Identity extends Module {
    constructor(..._args: any[]) {
        super();
    }
    forward(input: Tensor): Tensor {
        return input;
    }
}

const activations: { [name: string]: () => Module } = {
    gelu: () => new GELU(),
    gelu_python: () => new GELU(),
    gelu_new: () => new GELU("tanh"),
    gelu_pytorch_tanh: () => new GELU("tanh"),
    quick_gelu: () => new QuickGELU(),
    relu: () => new ReLU(),
    relu6: () => new ReLU6(),
    sigmoid: () => new Sigmoid(),
    tanh: () => new Tanh(),
    mish: () => new Mish(),
    silu: () => new SiLU(),
    swish: () => new SiLU(),
    linear: () => new Identity(),
};

/**
 * Creates the activation module that a Hugging Face config names, as
 * `transformers`' `ACT2FN[name]` does.
 */
export function getActivation(name: string): Module {
    const create = Object.prototype.hasOwnProperty.call(activations, name) ? activations[name] : undefined;
    if (!create) {
        throw new Error(`Unknown activation '${name}'; supported: ${Object.keys(activations).join(", ")}`);
    }
    return create();
}
