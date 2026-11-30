import { dtypeByteSize } from './dtype';
import { zeros } from './factories';
import * as nn from './nn';
import * as ops from './ops_opgen';
import { tensor } from './ops_artisanal';
import { saveSafetensorsAsync } from './serialization';
import { Tensor } from './tensor';

// if (typeof globalThis.TextEncoder === "undefined" || typeof globalThis.TextDecoder === "undefined") {
//     const utils = require("util");
//     globalThis.TextEncoder = utils.TextEncoder;
//     globalThis.TextDecoder = utils.TextDecoder;
//     globalThis.Uint8Array = Uint8Array;
// }

class A extends nn.Module {
    b: B;
    d: D;
    p1: nn.Parameter;
    forwardCount = 0;
    constructor() {
        super();
        this.b = new B();
        this.d = new D();
        this.p1 = new nn.Parameter(zeros([1, 2, 3]));
        this.registerBuffer("buf1", zeros([10, 20, 30]));
    }
    forward(input: Tensor): Tensor {
        this.forwardCount++;
        let output = this.b.forward(input);
        output = this.d.forward(output);
        return output;
    }
}

class B extends nn.Module {
    x1: X;
    p2: nn.Parameter;
    forwardCount = 0;
    constructor() {
        super();
        this.x1 = new X();
        this.p2 = new nn.Parameter(zeros([4, 5, 6]));
    }
    forward(input: Tensor): Tensor {
        this.forwardCount++;
        return input;
    }
}

class D extends B {
    x2: X;
    constructor() {
        super();
        this.x2 = new X();
    }
}

class X extends nn.Module {
    forward(input: Tensor): Tensor {
        return input;
    }
}

class NoForward extends nn.Module {
}

class Abs extends nn.Module {
    forward(input: Tensor): Tensor {
        return input.abs();
    }
}

test("derived module has parent immediate children", () => {
    const m = new D();
    const children = m.children
    expect(children.length).toBe(2);
    expect(children[0]).toBe(m.x1);
    expect(children[1]).toBe(m.x2);
});

test("parent module can iterate over all named children modules", () => {
    const m = new A();
    const children = Array.from(m.namedModules());
    expect(children.length).toBe(6);
    expect(children[0][0]).toBe("");
    expect(children[1][0]).toBe("b");
    expect(children[2][0]).toBe("b.x1");
    expect(children[3][0]).toBe("d");
    expect(children[4][0]).toBe("d.x1");
    expect(children[5][0]).toBe("d.x2");
    expect(children[5][1]).toBe(m.d.x2);
});

test("parent module can iterate over all unnamed children modules", () => {
    const m = new A();
    const children = Array.from(m.modules());
    expect(children.length).toBe(6);
    expect(children[5]).toBe(m.d.x2);
});

test("all parameters", () => {
    const m = new A();
    const parameters = Array.from(m.namedParameters());
    expect(parameters.length).toBe(3);
    expect(parameters[0][0]).toBe("p1");
    expect(parameters[1][0]).toBe("b.p2");
    expect(parameters[2][0]).toBe("d.p2");
});

test("registered named buffers exist", () => {
    const m = new A();
    const buffers = Array.from(m.namedBuffers());
    expect(buffers.length).toBe(1);
    expect(buffers[0][0]).toBe("buf1");
});

test("registered unnamed buffers exist", () => {
    const m = new A();
    const buffers = Array.from(m.buffers());
    expect(buffers.length).toBe(1);
});

test("toString is formatted correctly", () => {
    const m = new A();
    expect(m.toString()).toBe(`A(
  (b): B(
    (x1): X()
  )
  (d): D(
    (x1): X()
    (x2): X()
  )
)`);
});

test("toggle train mode", () => {
    const m = new A();
    expect(m.training).toBe(true);
    m.train(false);
    expect(m.training).toBe(false);
    m.train();
    expect(m.b.training).toBe(true);
    expect(m.b.x1.training).toBe(true);
    expect(m.d.training).toBe(true);
    expect(m.d.x1.training).toBe(true);
    expect(m.d.x2.training).toBe(true);
    m.eval();
    expect(m.training).toBe(false);
    expect(m.b.training).toBe(false);
    expect(m.b.x1.training).toBe(false);
    expect(m.d.training).toBe(false);
    expect(m.d.x1.training).toBe(false);
    expect(m.d.x2.training).toBe(false);
});

test("toggle requiresGrad", () => {
    const m = new A();
    expect(m.p1.requiresGrad).toBe(true);
    expect(m.b.p2.requiresGrad).toBe(true);
    expect(m.d.p2.requiresGrad).toBe(true);
    m.requiresGrad(false);
    expect(m.p1.requiresGrad).toBe(false);
    expect(m.b.p2.requiresGrad).toBe(false);
    expect(m.d.p2.requiresGrad).toBe(false);
    m.requiresGrad();
    expect(m.p1.requiresGrad).toBe(true);
    expect(m.b.p2.requiresGrad).toBe(true);
    expect(m.d.p2.requiresGrad).toBe(true);
});

test("zero grad with no grads", () => {
    const m = new A();
    m.zeroGrad();
    expect(m.p1.grad).toBe(null);
    expect(m.b.p2.grad).toBe(null);
    expect(m.d.p2.grad).toBe(null);
});

test("save dict has buffers and parameters", () => {
    const m = new A();
    const stateDict = m.stateDict();
    const keys = Object.keys(stateDict);
    expect(keys).toEqual(["p1", "b.p2", "d.p2", "buf1"]);
    expect(stateDict["p1"]).toBe(m.p1);
    expect(stateDict["b.p2"]).toBe(m.b.p2);
    expect(stateDict["d.p2"]).toBe(m.d.p2);
});

test("save safetensors", async () => {
    const hasEncoder = typeof globalThis.TextEncoder !== "undefined";
    if (hasEncoder) {
        const m = new A();
        const stateDict = m.stateDict();
        const buffer = await saveSafetensorsAsync(stateDict);
        let expectedMinSize = 0;
        for (const key in stateDict) {
            const tensor = stateDict[key];
            expectedMinSize += dtypeByteSize(tensor.dtype) * tensor.numel();
        }
        expect(buffer.byteLength).toBeGreaterThan(expectedMinSize);
        expect(buffer.byteLength).toBeLessThan(expectedMinSize + 512);
    }
});

test("AddModule duplicate names not allowed", () => {
    const a = new A();
    const b = new B();
    expect(() => a.addModule("b", b)).toThrow();
});

test("ModuleList adds modules from array", () => {
    const a = new A();
    const b = new B();
    const seq = new nn.ModuleList([a, b]);
    expect(seq.length).toBe(2);
    expect(seq[0]).toBe(a);
    expect(seq[1]).toBe(b);
});

test("iterate over ModuleList", () => {
    const a = new A();
    const b = new B();
    const seq = new nn.ModuleList([a, b]);
    let i = 0;
    for (const m of seq) {
        expect(m).toBe(seq[i]);
        i++;
    }
});

test("Sequential adds modules from array", () => {
    const a = new A();
    const b = new B();
    const seq = new nn.Sequential(a, b);
    expect(seq.length).toBe(2);
    expect(seq[0]).toBe(a);
    expect(seq[1]).toBe(b);
});

test("iterate over sequential", () => {
    const a = new A();
    const b = new B();
    const seq = new nn.Sequential(a, b);
    let i = 0;
    for (const m of seq) {
        expect(m).toBe(seq[i]);
        i++;
    }
});

test("Sequential forward works", async () => {
    const abs = new Abs();
    const x = new X();
    const seq = new nn.Sequential(x, abs);
    const output = seq.forward(new Tensor([-1, 2, -3]));
    expect(await output.toArrayAsync()).toEqual([1, 2, 3]);
});

test("Sequential forward fails with missing child forward", async () => {
    const abs = new Abs();
    const no = new NoForward();
    const seq = new nn.Sequential(no, abs);
    expect(() => seq.forward(new Tensor([-1, 2, -3]))).toThrow();
});

test("Conv2d can set inChannels and outChannels", () => {
    const conv2d = new nn.Conv2d(3, 256, 3, 1, 0, "float32");
    expect(conv2d.inChannels).toBe(3);
    expect(conv2d.outChannels).toBe(256);
});

const activationInput = [[-4.0, -3.0, -1.5, -0.5], [0.0, 0.5, 2.0, 7.0]];

test("generated activation modules match their functional ops", async () => {
    const cases: [{ forward(input: Tensor): Tensor }, (input: Tensor) => Tensor][] = [
        [new nn.QuickGELU(), ops.quickGelu],
        [new nn.Mish(), ops.mish],
        [new nn.ReLU6(), ops.relu6],
        [new nn.Hardsigmoid(), ops.hardsigmoid],
        [new nn.Hardswish(), ops.hardswish],
        [new nn.SELU(), ops.selu],
        [new nn.LogSigmoid(), ops.logsigmoid],
    ];
    for (const [module, op] of cases) {
        const input = tensor(activationInput);
        expect(await module.forward(input).toArrayAsync()).toEqual(await op(input).toArrayAsync());
    }
});

test("GELU approximate none and tanh", async () => {
    const input = tensor(activationInput);
    const exact = await ops.gelu(input).toArrayAsync();
    const approx = await ops.geluTanh(input).toArrayAsync();
    expect(exact).not.toEqual(approx);
    expect(new nn.GELU().approximate).toBe("none");
    expect(await new nn.GELU().forward(input).toArrayAsync()).toEqual(exact);
    expect(await new nn.GELU("none").forward(input).toArrayAsync()).toEqual(exact);
    expect(await new nn.GELU({}).forward(input).toArrayAsync()).toEqual(exact);
    expect(await new nn.GELU("tanh").forward(input).toArrayAsync()).toEqual(approx);
    expect(await new nn.GELU({ approximate: "tanh" }).forward(input).toArrayAsync()).toEqual(approx);
    expect(await ops.gelu(input, "none").toArrayAsync()).toEqual(exact);
    expect(await ops.gelu(input, "tanh").toArrayAsync()).toEqual(approx);
    expect(await input.gelu("tanh").toArrayAsync()).toEqual(approx);
    expect(await tensor(activationInput).gelu_("tanh").toArrayAsync()).toEqual(approx);
    expect(await tensor(activationInput).gelu_().toArrayAsync()).toEqual(exact);
    expect(() => new nn.GELU("erf" as any)).toThrow("approximate");
    expect(() => ops.gelu(input, "erf" as any)).toThrow("approximate");
    expect(() => input.gelu_("erf" as any)).toThrow("approximate");
});

test("getActivation maps Hugging Face activation names", () => {
    const expected: [string, Function, string?][] = [
        ["gelu", nn.GELU, "none"],
        ["gelu_python", nn.GELU, "none"],
        ["gelu_new", nn.GELU, "tanh"],
        ["gelu_pytorch_tanh", nn.GELU, "tanh"],
        ["quick_gelu", nn.QuickGELU],
        ["relu", nn.ReLU],
        ["relu6", nn.ReLU6],
        ["sigmoid", nn.Sigmoid],
        ["tanh", nn.Tanh],
        ["mish", nn.Mish],
        ["silu", nn.SiLU],
        ["swish", nn.SiLU],
        ["linear", nn.Identity],
    ];
    for (const [name, cls, approximate] of expected) {
        const module = nn.getActivation(name);
        expect(module).toBeInstanceOf(cls);
        if (approximate !== undefined) {
            expect((module as nn.GELU).approximate).toBe(approximate);
        }
    }
});

test("getActivation throws on unknown names", () => {
    expect(() => nn.getActivation("gelu_fast")).toThrow("'gelu_fast'");
    expect(() => nn.getActivation("gelu_fast")).toThrow("gelu, gelu_python, gelu_new, gelu_pytorch_tanh, quick_gelu, relu, relu6, sigmoid, tanh, mish, silu, swish, linear");
    expect(() => nn.getActivation("toString")).toThrow("'toString'");
});

test("Identity returns its input", () => {
    const input = tensor(activationInput);
    expect(new nn.Identity().forward(input)).toBe(input);
    expect(new nn.Identity(54, { unused: true }).forward(input)).toBe(input);
});

// Embedding expectations below come from PyTorch.

function embeddingValues(n: number): number[] {
    return Array.from({ length: n }, (_, i) => (((i * 37) % 101) - 50) / 8);
}

function embeddingWeights(n: number): number[] {
    return Array.from({ length: n }, (_, i) => ((i * 53) % 97) / 16 - 3);
}

async function expectAllClose(actual: Tensor, expected: number[]) {
    const values = (await actual.toArrayAsync() as any).flat(Infinity) as number[];
    expect(values).toHaveLength(expected.length);
    for (let i = 0; i < values.length; i++) {
        expect(values[i]).toBeCloseTo(expected[i], 4);
    }
}

test("Embedding initializes from N(0, 1) with the padding row zeroed", async () => {
    const embedding = new nn.Embedding(200, 16, { paddingIdx: -3 });
    expect(embedding.paddingIdx).toBe(197);
    expect(embedding.weight.shape).toEqual([200, 16]);
    const rows = await embedding.weight.toArrayAsync() as number[][];
    expect(rows[197]).toEqual(Array(16).fill(0));
    const values = rows.filter((_, i) => i !== 197).flat();
    const mean = values.reduce((a, b) => a + b, 0) / values.length;
    const variance = values.reduce((a, b) => a + (b - mean) ** 2, 0) / values.length;
    expect(Math.abs(mean)).toBeLessThan(0.1);
    expect(Math.abs(variance - 1)).toBeLessThan(0.1);
    expect(new nn.Embedding(4, 2).paddingIdx).toBeNull();
    expect(() => new nn.Embedding(4, 2, { paddingIdx: 4 })).toThrow("Padding_idx must be within num_embeddings");
    expect(() => new nn.Embedding(4, 2, { _weight: zeros([2, 4]) })).toThrow("Shape of weight does not match num_embeddings and embedding_dim");
});

for (const paddingIdx of [3, -2]) {
    test(`Embedding padding row ${paddingIdx} receives no gradient`, async () => {
        const embedding = new nn.Embedding(5, 3, { paddingIdx, _weight: tensor(embeddingValues(15)).reshape([5, 3]) });
        const index = tensor({ data: [[3, 1, 3, 0], [4, 3, 1, 2]], dtype: "int32" });
        const output = embedding.forward(index);
        expect(output.shape).toEqual([2, 4, 3]);
        output.mul(tensor(embeddingWeights(24)).reshape([2, 4, 3])).sum().backward();
        await expectAllClose(embedding.weight.grad!, [2.5625, -0.1875, -2.9375, 2.9375, -2.5625, 4.0625, -0.125, -2.875, 0.4375, 0.0, 0.0, 0.0, 0.375, -2.375, 0.9375]);
    });
}

test("tied Embedding and Linear weights accumulate both gradients", async () => {
    const head = new nn.Linear(4, 6, false);
    const embedding = new nn.Embedding(6, 4, { _weight: head.weight });
    expect(embedding.weight).toBe(head.weight);
    head.weight.detach().copy_(tensor(embeddingValues(24)).reshape([6, 4]));
    const index = tensor({ data: [[1, 3, 3], [0, 5, 1]], dtype: "int32" });
    const logits = head.forward(embedding.forward(index));
    await expectAllClose(logits, [-20.1875, 33.03125, -25.796875, 32.15625, -15.625, 31.28125, -11.546875, 32.15625, -25.140625, 34.34375, -22.953125, 36.53125, -11.546875, 32.15625, -25.140625, 34.34375, -22.953125, 36.53125, 75.703125, -20.1875, 5.4375, -11.546875, -49.046875, -2.90625, -2.90625, 31.28125, -24.484375, 36.53125, -30.28125, 41.78125, -20.1875, 33.03125, -25.796875, 32.15625, -15.625, 31.28125]);
    logits.mul(tensor(embeddingWeights(36)).reshape([2, 3, 6])).sum().backward();
    await expectAllClose(head.weight.grad!, [-17.7109375, -30.1640625, 45.7578125, -55.0703125, 7.0859375, 36.0625, -32.8046875, 33.2578125, -11.984375, -18.6328125, 26.0078125, -13.78125, 18.3125, -14.5, 15.0234375, 12.1953125, 19.3671875, 0.2890625, -3.0078125, 14.2109375, -9.21875, 13.9921875, -22.765625, 9.125]);
});
