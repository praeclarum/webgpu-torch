import { CodeWriter } from "../src/opgen";
import { AnOpSpec, OpSpec, ReductionOpSpec } from "../src/op_spec";
import { registry as opRegistry } from "../src/op_table";

// import fs
import * as fs from "fs";
import { TensorArrayData } from "../src/storage";

console.log("Running test code generator...");

const unaryTestValues = [
    -2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0
];
const binaryTestValues = [
    -0.5, 0.0, 0.3
];
/** Extra [input, other] pairs at the edges of an op's domain. */
const binaryEdgeTestValues: { [opName: string]: [number, number][] } = {
    pow: [[0, 1], [0, 2], [0, -1], [-2, 3], [-2, 0], [-2, 0.5], [2, 0]],
    atan2: [[0, -1], [1, 0], [0, 1], [-1, 0]],
};
/** Extra inputs at the kinks and edges of unary ops. */
const unaryEdgeTestValues: { [opName: string]: number[] } = {
    gelu: [-4.0, 4.0],
    relu6: [3.0, 6.0, 7.0],
    hardsigmoid: [-4.0, -3.0, 3.0, 4.0],
    hardswish: [-4.0, -3.0, 3.0, 4.0],
};
/**
 * Python for `f(x)` of each unary op whose PyTorch reference is not
 * `torch.<name>` or a `torch.nn.functional` callable with `inplace=`. It is
 * used for both the op and its in-place form.
 */
const pythonUnaryOverrides: { [name: string]: string } = {
    gelu: `torch.nn.functional.gelu(x)`,
    geluTanh: `torch.nn.functional.gelu(x, approximate="tanh")`,
    quickGelu: `x * torch.sigmoid(1.702 * x)`,
    logsigmoid: `torch.nn.functional.logsigmoid(x)`,
};

const selectedOps = process.argv.slice(2);
for (const name of selectedOps) {
    if (!opRegistry.some((opSpec) => opSpec.name === name)) {
        throw new Error(`Unknown op: ${name}`);
    }
}
const selectedOpSpecs = opRegistry.filter(
    (opSpec) => selectedOps.length === 0 || selectedOps.includes(opSpec.name)
);

// In-place variants that PyTorch does not have.
const untestedNames = new Set(["positive_", "logaddexp_", "logaddexp2_"]);

/**
 * Names of the functions tested for an op: the op itself and, for
 * elementwise ops, its in-place form.
 */
function testedNames(opSpec: AnOpSpec): string[] {
    const names = opSpec.type === "reduction" ? [opSpec.name] : [opSpec.name, opSpec.name + "_"];
    return names.filter((name) => !untestedNames.has(name));
}

const absSrcDir = fs.realpathSync(__dirname + "/../src");
console.log("src dir:", absSrcDir);
const pythonTestsPath = `${absSrcDir}/../scripts/testgen_tests.py`;
const pythonTestResultsPath = `${absSrcDir}/../scripts/testgen_tests_results.json`;
const typeScriptTestsName = `ops_opgen.test.ts`;
const typeScriptTestsPath = `${absSrcDir}/${typeScriptTestsName}`;
const indexTestsPath = `${absSrcDir}/index_tests.ts`;

/** Nested arrays of `shape` with distinct nonzero values. */
function testArray(shape: number[], start: number = 0): TensorArrayData | number {
    if (shape.length === 0) {
        return ((start * 7) % 11 - 5.5) * 0.5;
    }
    const stride = shape.slice(1).reduce((a, b) => a * b, 1);
    return Array.from({ length: shape[0] }, (_, i) => testArray(shape.slice(1), start + i * stride)) as TensorArrayData;
}

/** Reduction test cases: input, Python `dim` argument and `keepdim`. */
const reductionTestCases: [TensorArrayData | number, string, boolean][] = [];
for (const [shape, dims] of [
    [[], ["None", "0", "-1"]],
    [[5], ["None", "0", "-1", "[0]"]],
    [[3, 4], ["None", "0", "1", "-1", "[0, 1]", "[1, 0]", "[]"]],
    [[2, 3, 4], ["None", "0", "1", "2", "[0, 2]", "[-1, -3]", "[1, 2]"]],
    [[2, 1, 3, 2], ["None", "1", "[0, 3]", "[1, 2]"]],
] as [number[], string[]][]) {
    for (const dim of dims) {
        for (const keepdim of [false, true]) {
            reductionTestCases.push([testArray(shape), dim, keepdim]);
        }
    }
}
/** Has zeros, so it is not used for `prod`, whose gradient divides by the input. */
const reductionZerosTestCase: TensorArrayData = [[0, 1.5, 0], [-2, 0, 0.5]];

/**
 * Python that runs a reduction `f(x, dims)` over a non-empty tuple of
 * dimensions and applies `dim` and `keepdim` like webgpu-torch does: `None`
 * and `[]` reduce every dimension, and a scalar is reduced as one element.
 */
const pythonReductionHelpers = `def prod_dims(x, dims):
    for d in sorted(dims, reverse=True):
        x = torch.prod(x, d)
    return x
def grad_weights(shape):
    n = math.prod(shape)
    return torch.tensor([0.5 + 0.25 * (i % 4) for i in range(n)], dtype=torch.float32).reshape(shape)
def run_reduction(f, input, dim, keepdim):
    x = input if input.dim() > 0 else input.reshape(1)
    if dim is None or dim == []:
        dims = tuple(range(x.dim()))
    elif isinstance(dim, int):
        dims = (dim % x.dim(),)
    else:
        dims = tuple(d % x.dim() for d in dim)
    output = f(x, dims)
    if input.dim() == 0:
        return output.reshape(())
    if keepdim:
        output = output.reshape([1 if d in dims else n for d, n in enumerate(x.shape)])
    return output`;

/** Python for `f(x, dims)` of each reduction op whose PyTorch function does not take a tuple of dims. */
const pythonReductionOverrides: { [name: string]: string } = {
    norm: "torch.linalg.vector_norm(x, dim=dims)",
    prod: "prod_dims(x, dims)",
};

function writePythonReductionTests(opSpec: ReductionOpSpec, w: CodeWriter): void {
    const name = opSpec.name;
    const f = pythonReductionOverrides[name] ?? `torch.${opSpec.torchName ?? name}(x, dim=dims).float()`;
    w.writeLine(`def test_${name}_value(input, dim, keepdim):`);
    w.indent();
    w.writeLine(`grads = []`);
    w.writeLine(`gradError = False`);
    w.writeLine(`input = torch.tensor(input, dtype=torch.float32, requires_grad=True)`);
    w.writeLine(`output = run_reduction(lambda x, dims: ${f}, input, dim, keepdim)`);
    if (opSpec.backward) {
        w.writeLine(`try:`);
        w.indent();
        w.writeLine(`(output * grad_weights(output.shape)).sum().backward()`);
        w.writeLine(`grads = [input.grad]`);
        w.dedent();
        w.writeLine(`except:`);
        w.indent();
        w.writeLine(`gradError = True`);
        w.dedent();
    }
    w.writeLine(`add_results("${name}", "${name}", [input, dim, keepdim], [output], grads, gradError)`);
    w.dedent();
    w.writeLine(`def test_${name}():`);
    w.indent();
    const cases = name === "prod"
        ? reductionTestCases
        : [...reductionTestCases, [reductionZerosTestCase, "None", false], [reductionZerosTestCase, "1", false]] as typeof reductionTestCases;
    for (const [input, dim, keepdim] of cases) {
        w.writeLine(`test_${name}_value(${JSON.stringify(input)}, ${dim}, ${keepdim ? "True" : "False"})`);
    }
    w.dedent();
}

function writePythonTests() {
    const w = new CodeWriter();
    w.writeLine(`# Generated by scripts/testgen.ts`);
    w.writeLine(`# Do not edit this file directly.`);
    w.writeLine(`import torch`);
    w.writeLine(`import json`);
    w.writeLine(`import math`);
    w.writeLine(`results = []`);
    w.writeLine(`def nan_to_str(ar):`);
    w.indent();
    w.writeLine(`ninf = float("-Inf")`);
    w.writeLine(`if ar is None:`);
    w.indent();
    w.writeLine(`return None`);
    w.dedent();
    w.writeLine(`elif isinstance(ar, list):`);
    w.indent();
    w.writeLine(`return [nan_to_str(x) for x in ar]`);
    w.dedent();
    w.writeLine(`else:`);
    w.indent();
    w.writeLine(`x = float(ar)`);
    w.writeLine(`return "NaN" if math.isnan(x) else ("+Inf" if x == float("+Inf") else ("-Inf" if x == ninf else x))`);
    w.dedent();
    w.dedent();
    w.writeLine(`def tensor_to_list(tensor):`);
    w.indent();
    // Check if the tensor is actually just a float first
    w.writeLine(`if isinstance(tensor, float):`);
    w.indent();
    w.writeLine(`return nan_to_str(tensor)`);
    w.dedent();
    // Reduction dims and keepdim pass through
    w.writeLine(`if tensor is None or isinstance(tensor, (int, list)):`);
    w.indent();
    w.writeLine(`return tensor`);
    w.dedent();
    w.writeLine(`return nan_to_str(tensor.detach().numpy().tolist())`);
    w.dedent();
    w.writeLine(pythonReductionHelpers);
    w.writeLine(`def add_results(op_name, kernel_name, inputs, outputs, grads, gradError):`);
    w.indent();
    w.writeLine(`results.append([op_name, kernel_name, [tensor_to_list(x) for x in inputs], [tensor_to_list(x) for x in outputs], [tensor_to_list(x) for x in grads] if grads is not None else None, gradError])`);
    w.dedent();
    for (const opSpec of selectedOpSpecs) for (const kernelName of testedNames(opSpec)) {
        const opName = opSpec.name;
        const isUnary = opSpec.type == "unary";
        const isBinary = opSpec.type == "binary";
        const isReduction = opSpec.type == "reduction";
        const isInplace = kernelName.endsWith("_");
        const hasAlpha = opSpec.alpha ?? false;
        if (isReduction) {
            writePythonReductionTests(opSpec as ReductionOpSpec, w);
            continue;
        }
        const params = ["input"];
        const args = ["input"];
        if (isBinary) {
            params.push("other");
            args.push("other");
            params.push("scalar");
        }
        if (hasAlpha) {
            params.push("alpha=None");
        }
        const paramsS = params.join(", ");
        const argsS = args.join(", ");
        const alphaArg = hasAlpha ? `, **({} if alpha is None else {"alpha": alpha})` : "";
        const resultInputs = hasAlpha ? `[${args}] + ([] if alpha is None else [alpha])` : `[${args}]`;
        const unaryOverride = isUnary ? pythonUnaryOverrides[opName] : undefined;
        w.writeLine(`def test_${kernelName}_value(${paramsS}):`);
        w.indent();
        w.writeLine(`grads = []`);
        w.writeLine(`gradError = False`);
        if (isInplace && unaryOverride) {
            w.writeLine(`input = torch.tensor(input, dtype=torch.float32)`);
            w.writeLine(`output = (lambda x: ${unaryOverride})(input.clone())`);
        }
        else if (isInplace) {
            w.writeLine(`input = torch.tensor(input, dtype=torch.float32)`);
            w.writeLine(`output = input.clone()`);
            if (opSpec.torchName && opSpec.torchName.startsWith("torch.nn.functional")) {
                if (isBinary) {
                    w.writeLine(`other = torch.tensor(other, dtype=torch.float32)`);
                    w.writeLine(`${opSpec.torchName}(output, other, inplace=True)`);
                }
                else {
                    w.writeLine(`${opSpec.torchName}(output, inplace=True)`);
                }
            }
            else {
                if (isBinary) {
                    w.writeLine(`other = ${hasAlpha ? "other[0] if scalar else " : ""}torch.tensor(other, dtype=torch.float32)`);
                    w.writeLine(`output.${kernelName}(other${alphaArg})`);
                }
                else {
                    w.writeLine(`output.${kernelName}()`);
                }
            }
        }
        else {
            w.writeLine(`input = torch.tensor(input, dtype=torch.float32, requires_grad=True)`);
            if (isBinary) {
                w.writeLine(`other = other[0] if scalar else torch.tensor(other, dtype=torch.float32, requires_grad=True)`);
            }
            const functionName = opSpec.torchName ?? `torch.${kernelName}`;
            if (unaryOverride) {
                w.writeLine(`output = (lambda x: ${unaryOverride})(input)`);
            }
            else {
                w.writeLine(`output = ${functionName}(${argsS}${alphaArg})`);
            }
            if (opSpec.backward) {
                w.writeLine(`try:`);
                w.indent();
                w.writeLine(`output.backward()`);
                w.writeLine(`assert input.grad is not None`);
                if (isBinary) {
                    w.writeLine(`grads = [input.grad, 0.0 if scalar else other.grad]`);
                }
                else {
                    w.writeLine(`grads = [input.grad]`);
                }
                w.dedent();
                w.writeLine(`except:`);
                w.indent();
                w.writeLine(`gradError = True`);
                w.dedent();
            }
        }
        w.writeLine(`add_results("${opName}", "${kernelName}", ${resultInputs}, [output], grads, gradError)`);
        w.dedent();
        w.writeLine(`def test_${kernelName}():`);
        w.indent();
        if (isUnary) {
            for (const v of unaryTestValues) {
                w.writeLine(`test_${kernelName}_value([${v}])`);
            }
            for (const v of unaryEdgeTestValues[opName] ?? []) {
                w.writeLine(`test_${kernelName}_value([${v}])`);
            }
        }
        else if (isBinary) {
            let i = 0;
            for (const v1 of binaryTestValues) {
                for (const v2 of binaryTestValues) {
                    let scalar = !isInplace && (i === 0) && (kernelName !== "atan2" && kernelName !== "hypot" && kernelName !== "ldexp" && kernelName !== "logaddexp" && kernelName !== "logaddexp2");
                    w.writeLine(`test_${kernelName}_value([${v1}], [${v2}], ${scalar?'True':'False'})`);
                    i++;
                }
            }
            for (const [v1, v2] of binaryEdgeTestValues[opName] ?? []) {
                w.writeLine(`test_${kernelName}_value([${v1}], [${v2}], False)`);
            }
            if (hasAlpha) {
                for (const alpha of ["None", "0.0", "2.0", "-3.0"]) {
                    for (const scalar of ["False", "True"]) {
                        w.writeLine(`test_${kernelName}_value([1.0], [3.0], ${scalar}, ${alpha})`);
                    }
                }
            }
        }
        w.dedent();
    }
    w.writeLine(`if __name__ == "__main__":`);
    w.indent();
    for (const opSpec of selectedOpSpecs) for (const kernelName of testedNames(opSpec)) {
        w.writeLine(`test_${kernelName}()`);
    }
    w.writeLine(`with open("${pythonTestResultsPath}", "w") as f:`);
    w.indent();
    w.writeLine(`results_json = json.dumps(results, indent=2)`);
    w.writeLine(`f.write(results_json)`);
    w.dedent();
    w.dedent();
    writeFile(pythonTestsPath, w.toString());
}
writePythonTests();

function runPythonTests() {
    const { spawnSync } = require("child_process");
    const pythonPath = "python3";
    const pythonArgs = [pythonTestsPath];
    const pythonResult = spawnSync(pythonPath, pythonArgs);
    const stdout = pythonResult.stdout.toString();
    const stderr = pythonResult.stderr.toString();
    if (stdout.length > 0) {
        console.log(stdout);
    }
    if (stderr.length > 0) {
        console.error(stderr);
    }
    if (pythonResult.status !== 0) {
        throw new Error("PyTorch test generation failed");
    }
}
runPythonTests();

// Load the results
const pythonTestResults: [string, string, TensorArrayData[], TensorArrayData[], TensorArrayData[]|null, boolean][] = JSON.parse(fs.readFileSync(pythonTestResultsPath, "utf-8"));
console.log("pythonTestResults:", pythonTestResults.length);
const resultsByKernelName:{[name:string]:[TensorArrayData[], TensorArrayData[], TensorArrayData[]|null, boolean][]}= {};
for (const [opName, kernelName, inputs, outputs, grads, gradError] of pythonTestResults) {
    const key = kernelName;
    let results = resultsByKernelName[key];
    if (!results) {
        results = [];
        resultsByKernelName[key] = results;
    }
    results.push([inputs, outputs, grads, gradError]);
}

function writeTypeScriptTestCode() {
    const header = `import { runOpgenTestForward as f, runOpgenTestBackward as b, runReductionTestForward as r, runReductionTestBackward as rb } from "./ops_opgen_test_support";\n`;
    const kernelTests: { [name: string]: string } = {};
    for (var kernelName in resultsByKernelName) {
        const w = new CodeWriter();
        const results = resultsByKernelName[kernelName];
        const isInPlace = kernelName.endsWith("_");
        const opSpec = opRegistry.find((spec) => spec.name === kernelName);
        if (opSpec?.type === "reduction") {
            for (const [[input, dim, keepdim], [output], grads, gradError] of results) {
                const args = `${JSON.stringify(input)}, ${JSON.stringify(dim)}, ${keepdim}`;
                w.writeLine(`test("${kernelName}(${args})", async () => {`);
                w.indent();
                w.writeLine(`await r("${kernelName}", ${args}, ${JSON.stringify(output)});`);
                w.dedent();
                w.writeLine(`});`);
                if (opSpec.backward && !gradError) {
                    w.writeLine(`test("${kernelName}(${args}) gradient", async () => {`);
                    w.indent();
                    w.writeLine(`await rb("${kernelName}", ${args}, ${JSON.stringify(grads![0])});`);
                    w.dedent();
                    w.writeLine(`});`);
                }
            }
            kernelTests[kernelName] = w.toString() + "\n";
            continue;
        }
        for (const r of results) {
            const inputArgs = r[0].map(x => JSON.stringify(x));
            w.writeLine(`test("${kernelName}(${inputArgs.join(", ")})", async () => {`);
            w.indent();
            w.writeLine(`await f("${kernelName}", ${JSON.stringify(r[0])}, ${JSON.stringify(r[1])});`);
            w.dedent();
            w.writeLine(`});`);
            if (!isInPlace) {
                w.writeLine(`test("${kernelName}(${inputArgs.join(", ")}) gradient", async () => {`);
                w.indent();
                w.writeLine(`await b("${kernelName}", ${JSON.stringify(r[0])}, ${JSON.stringify(r[2])}, ${JSON.stringify(r[3])});`);
                w.dedent();
                w.writeLine(`});`);
            }
        }
        kernelTests[kernelName] = w.toString() + "\n";
    }
    let code = header;
    if (selectedOps.length > 0 && fs.existsSync(typeScriptTestsPath)) {
        const blocks = fs.readFileSync(typeScriptTestsPath, "utf8").split(/(?=^test\()/m);
        const replaced = new Set<string>();
        code = blocks.map((block, i) => {
            if (i === 0 && !block.startsWith("test(")) return header;
            const kernelName = /^test\("([^("]+)\(/.exec(block)?.[1];
            if (!kernelName || !(kernelName in kernelTests)) return block;
            if (replaced.has(kernelName)) return "";
            replaced.add(kernelName);
            return kernelTests[kernelName];
        }).join("");
        for (const kernelName of replaced) delete kernelTests[kernelName];
    }
    code = code.trimEnd() + "\n" + Object.values(kernelTests).join("");
    writeFile(typeScriptTestsPath, code.trimEnd());
}
writeTypeScriptTestCode();

function writeIndexTests() {
    const w = new CodeWriter();
    w.writeLine(`// This file is auto-generated by testgen.ts
export { hasWebGPU, initWebGPUAsync } from "./webgpu";
export { tensor } from "./ops_artisanal";`);
    // Get all file names from ${absSrcDir}/*.test.ts
    const testFiles = fs.readdirSync(absSrcDir).filter(x => x.endsWith(".test.ts"));
    for (const testFile of testFiles) {
        if (typeScriptTestsPath.endsWith(testFile)) continue;
        w.writeLine(`export * from "./${testFile.slice(0, -3)}";`);
    }
    w.writeLine(`export * from "./${typeScriptTestsName.slice(0, -3)}";`);
    w.writeLine(``);
    writeFile(indexTestsPath, w.toString());
}

function writeFile(path: string, code: string) {
    const oldCode = fs.existsSync(path) ? fs.readFileSync(path, { encoding: "utf8" }) : null;
    if (oldCode === code) {
        console.log("OK", path);
    }
    else {
        console.log("Writing", path);
        fs.writeFileSync(path, code, { encoding: "utf8" });
    }
}

writeIndexTests();
