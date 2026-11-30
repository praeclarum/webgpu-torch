import { CodeWriter } from "../src/opgen";
import { OpSpec, ReductionOpSpec } from "../src/op_spec";
import { registry as opRegistry } from "../src/op_table";

// import fs
import * as fs from "fs";

console.log("Running code generator...");

const absSrcDir = fs.realpathSync(__dirname + "/../src");
console.log("src dir:", absSrcDir);

function insertCodegenIntoFile(path: string, codegen: string): void {
    const code = fs.readFileSync(path, "utf8");
    const codegenMarker = "// Codegen marker";
    const endCodegenMarker = "// End codegen marker";
    const startIndex = code.indexOf(codegenMarker);
    const endIndex = code.indexOf(endCodegenMarker);
    if (startIndex === -1 || endIndex === -1) {
        throw new Error("Could not find codegen marker in " + path);
    }
    const pre = code.slice(0, startIndex + codegenMarker.length);
    const post = code.slice(endIndex);
    const newCode = pre + "\n" + codegen + "\n    " + post;
    writeFile(path, newCode);
}

function writeOpHeader(opSpec: OpSpec, name: string, isAlias: boolean, suffix: string, w: CodeWriter) {
    const hasAlpha = opSpec.alpha ?? false;
    const isBinary = opSpec.type === "binary";
    const isReduction = opSpec.type === "reduction";
    writeOpDocs(opSpec, "this", isAlias, w);
    if (isReduction) {
        w.writeLine(`${name}(dim?: number | number[], keepdim?: boolean): Tensor${suffix}`);
    }
    else if (isBinary) {
        if (hasAlpha) {
            w.writeLine(`${name}(other: number | Tensor, alpha?: number): Tensor${suffix}`);
        }
        else {
            w.writeLine(`${name}(other: number | Tensor): Tensor${suffix}`);
        }
    }
    else {
        if (hasAlpha) {
            w.writeLine(`${name}(alpha?: number): Tensor${suffix}`);
        }
        else {
            w.writeLine(`${name}(): Tensor${suffix}`);
        }
    }
};

function writeReductionParams(sizeShapeName: string, dimName: string | null, w: CodeWriter) {
    w.writeLine(`const params = {`);
    w.indent();
    w.writeLine(`size: shapeSize(${sizeShapeName}),`);
    if (dimName) {
        for (let dim = 0; dim < 4; dim++) {
            w.writeLine(`inputShape${dim}: input.shape.length > ${dim} ? input.shape[${dim}] : 1,`);
            w.writeLine(`inputStride${dim}: input.shape.length > ${dim} ? input.strides[${dim}] : 1,`);
            w.writeLine(`outputStride${dim}: outputShape.length > ${dim} ? outputStrides[${dim}] : 1,`);
        }
    }
    w.dedent();
    w.writeLine(`};`);
}

/** Arguments that forward an op's operands after `input`, as in `other, alpha`. */
function opArgs(opSpec: OpSpec): string {
    const args: string[] = [];
    if (opSpec.type === "binary") {
        args.push("other");
    }
    if (opSpec.alpha) {
        args.push("alpha");
    }
    return args.map((arg) => ", " + arg).join("");
}

/** Arguments for an elementwise dispatch call after `input`; unary ops pass `undefined` for `other`. */
function elementwiseDispatchArgs(opSpec: OpSpec, alphaName: string): string {
    if (opSpec.type === "binary") {
        return opSpec.alpha ? `, other, ${alphaName}` : ", other";
    }
    return opSpec.alpha ? `, undefined, ${alphaName}` : "";
}

/** The public functions and methods of an op: itself, then its in-place form. */
function opMethodNames(opSpec: OpSpec): string[] {
    return opSpec.type === "reduction" ? [opSpec.name] : [opSpec.name, opSpec.name + "_"];
}

// Write the Tensor class
function writeTensorCode(): void {
    const w = new CodeWriter();
    w.indent();
    for (const opSpec of opRegistry) {
        const isReduction = opSpec.type === "reduction";
        for (const name of opMethodNames(opSpec)) {
            const isInplace = name.endsWith("_");
            writeOpHeader(opSpec, name, false, " {", w);
            w.indent();
            if (isInplace) {
                w.writeLine(`return elementwiseInplace("${opSpec.name}", this${elementwiseDispatchArgs(opSpec, "alpha")});`);
            }
            else if (isReduction) {
                w.writeLine(`return ops.${name}(this, dim, keepdim);`);
            }
            else {
                w.writeLine(`return ops.${name}(this${opArgs(opSpec)});`);
            }
            w.dedent();
            w.writeLine(`}`);
            if (!isInplace) {
                for (const alias of opSpec.aliases ?? []) {
                    writeOpHeader(opSpec, alias, true, " {", w);
                    w.indent();
                    w.writeLine(`return ops.${name}(this${opArgs(opSpec)});`);
                    w.dedent();
                    w.writeLine(`}`);
                }
            }
        }
    }
    const code = w.toString();
    const path = absSrcDir + "/tensor.ts";
    insertCodegenIntoFile(path, code);
}
writeTensorCode();

// Write autograd functions
function writeFunctionsCode(): void {
    const w = new CodeWriter();
    w.writeLine(`import {
    AutoFunction,
    FunctionInput,
    GradientContext,
    GradientFunctionOutput,
} from "./autograd";
import type { Tensor } from "./tensor";
import { elementwise, elementwiseGrad } from "./dispatch_elementwise";
import { shapeSize, defaultStrides } from "./shape";`);
    for (const opSpec of opRegistry) {
        const name = opSpec.name;
        const isBinary = opSpec.type === "binary";
        const isReduction = opSpec.type === "reduction";
        const hasAlpha = opSpec.alpha ?? false;
        const className = name[0].toUpperCase() + name.slice(1) + "Function";
        const config: {[name: string]: number|string} = {dtype: "float32"};
        let outputShapesS: string = "[input.shape]";
        if (isReduction) {
            outputShapesS = "[[]]";
            config["workgroupSize"] = 256;
        }
        const configS = JSON.stringify(config);
        const writeUnpackInputs = (inputsName: string, includeAlpha: boolean) => {
            if (isReduction) {
                w.writeLine(`let [input, dim, keepdim] = ${inputsName} as [Tensor, number | number[] | undefined, boolean | undefined];`);
            }
            else if (isBinary) {
                if (hasAlpha && includeAlpha) {
                    w.writeLine(`const [input, other, alpha] = ${inputsName} as [Tensor, Tensor, number | undefined];`);
                }
                else {
                    w.writeLine(`const [input, other] = ${inputsName} as [Tensor, Tensor];`);
                }
            }
            else {
                if (hasAlpha && includeAlpha) {
                    w.writeLine(`const [input, alpha] = ${inputsName} as [Tensor, number|undefined];`);
                }
                else {
                    w.writeLine(`const [input] = ${inputsName} as [Tensor];`);
                }
            }
        }
        const writeUnpackContext = (inputsName: string, includeAlpha: boolean) => {
            if (isReduction) {
                w.writeLine(`const [input, output] = ${inputsName}.savedTensors as [Tensor, Tensor];`);
                w.writeLine(`const dim: number | number[] | undefined = ${inputsName}.dim;`);
                w.writeLine(`const keepdim: boolean | undefined = ${inputsName}.keepdim;`);
            }
            else if (isBinary) {
                w.writeLine(`const [input, other] = ${inputsName}.savedTensors as [Tensor, Tensor];`);
                if (hasAlpha && includeAlpha) {
                    w.writeLine(`const alpha: number | undefined = ${inputsName}.alpha;`);
                }
            }
            else {
                w.writeLine(`const [input] = ${inputsName}.savedTensors as [Tensor];`);
                if (hasAlpha && includeAlpha) {
                    w.writeLine(`const alpha: number | undefined = ${inputsName}.alpha;`);
                }
            }
        }
        w.writeLine(`export class ${className} extends AutoFunction {`);
        w.indent();

        // Forward
        w.writeLine(`static forward(inputs: FunctionInput[]): Tensor {`);
        w.indent();
        writeUnpackInputs("inputs", true);
        
        if (isReduction) {
            w.writeLine(`if (dim !== undefined) {`);
            w.indent();
            w.writeLine(`dim = Array.isArray(dim) && dim.length === 1 ? dim[0] : dim;`);
            w.writeLine(`if (typeof dim === "number") {`);
            w.indent();
            w.writeLine(`const inputShape = input.shape;`);
            w.writeLine(`let outputShape = input.shape.slice();`);
            w.writeLine(`outputShape[dim] = 1;`);
            w.writeLine(`let outputStrides = defaultStrides(outputShape);`);
            writeReductionParams("outputShape", "dim", w);
            w.writeLine(`if (!keepdim) outputShape.splice(dim, 1);`);
            w.writeLine(`return input.runKernel(\"${name}_dim\", {dim,maxdim:inputShape.length,dtype:\"${config.dtype}\"}, params, [outputShape])[0];`);
            w.dedent();
            w.writeLine(`} else {`);
            w.indent();
            w.writeLine(`throw new Error("Multi-dimension reduction not supported");`);
            w.dedent();
            w.writeLine(`}`);
            w.dedent();
            w.writeLine(`} else {`);
            w.indent();
            writeReductionParams("input.shape", null, w);
            w.writeLine(`return input.runKernel(\"${name}\", ${configS}, params, ${outputShapesS})[0];`);
            w.dedent();
            w.writeLine(`}`);
        }
        else {
            w.writeLine(`return elementwise("${name}", input${elementwiseDispatchArgs(opSpec, "alpha")});`);
        }
        w.dedent();
        w.writeLine(`}`);

        w.writeLine(`static setupContext(
        ctx: GradientContext,
        inputs: FunctionInput[],
        output: Tensor
    ): void {`);
        w.indent();
        writeUnpackInputs("inputs", true);
        if (isReduction) {
            w.writeLine(`ctx.dim = dim;`);
            w.writeLine(`ctx.keepdim = keepdim;`);
            w.writeLine(`ctx.saveForBackward(input, output);`);
        }
        else if (isBinary) {
            if (hasAlpha) {
                w.writeLine(`ctx.alpha = alpha;`);
            }
            w.writeLine(`ctx.saveForBackward(input, other);`);
        }
        else {
            if (hasAlpha) {
                w.writeLine(`ctx.alpha = alpha;`);
            }
            w.writeLine(`ctx.saveForBackward(input);`);
        }
        w.dedent();
        w.writeLine(`}`);

        // Backward
        w.writeLine(`static backward(ctx: GradientContext, outputGrad: Tensor): GradientFunctionOutput[] {`);
        w.indent();
        writeUnpackContext("ctx", false);
        if (isReduction) {
            w.writeLine(`if (dim !== undefined) {`);
            w.indent();
            w.writeLine(`if (typeof dim === "number") {`);
            w.indent();
            writeReductionParams("input.shape", null, w);
            w.writeLine(`return input.runKernel("${name}_dim_grad", ${configS}, params, [input.shape], output, outputGrad);`);
            w.dedent();
            w.writeLine(`} else {`);
            w.indent();
            w.writeLine(`throw new Error("Multi-dimension backward reduction not supported");`);
            w.dedent();
            w.writeLine(`}`);
            w.dedent();
            w.writeLine(`} else {`);
            w.indent();
            writeReductionParams("input.shape", null, w);
            w.writeLine(`return input.runKernel("${name}_grad", ${configS}, params, [input.shape], output, outputGrad);`);
            w.dedent();
            w.writeLine(`}`);
        }
        else {
            w.writeLine(`return elementwiseGrad("${name}", outputGrad, input${elementwiseDispatchArgs(opSpec, "ctx.alpha")});`);
        }
        w.dedent();
        w.writeLine(`}`);
        w.dedent();
        w.writeLine(`}`);
    }
    w.writeLine("");
    const code = w.toString();
    // console.log(code);
    const path = absSrcDir + "/functions_opgen.ts";
    writeFile(path, code);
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
writeFunctionsCode();

function writeOpDocs(opSpec: OpSpec, inputName: string, isAlias: boolean, w: CodeWriter, includeParamsAndReturn: boolean = true): void {
    const isBinary = opSpec.type === "binary";
    const isUnary = opSpec.type === "unary";
    const hasAlpha = opSpec.alpha ?? false;
    w.writeLine(`/**`);
    if (isAlias) {
        w.writeLine(`* Alias for \`${opSpec.name}\`.`);
        w.writeLine(`*`);
    }
    if (isUnary) {
        w.writeLine(`* ![Plot of ${opSpec.name} and its gradient](../../plots/${opSpec.name}.svg)`);
        w.writeLine(`*`);
    }
    w.writeLine(`* Calculates:`);
    w.writeLine(`* \`\`\`js`);
    w.writeLine(`* ${opSpec.forward}`);
    w.writeLine(`* \`\`\``);
    w.writeLine(`*`);
    if (opSpec.type === "reduction") {
        w.writeLine(`* with an initial value of \`${(opSpec as ReductionOpSpec).init}\`.`);
        w.writeLine(`*`);
    }
    if (opSpec.backward) {
        w.writeLine(`* Gradient:`);
        w.writeLine(`* \`\`\`js`);
        w.writeLine(`* ${opSpec.backward}`);
        w.writeLine(`* \`\`\``);
        w.writeLine(`*`);
    }
    if (includeParamsAndReturn) {
        if (inputName !== "this") {
            w.writeLine(`* @param ${inputName} the input tensor of any shape`);
        }
        if (isBinary) {
            w.writeLine(`* @param other the other tensor whose shape is broadcastable with the input tensor`);
            if (hasAlpha) {
                w.writeLine(`* @param alpha the alpha value to multiply \`other\` with`);
            }
            else {
            }
        }
        else {
            if (hasAlpha) {
                w.writeLine(`* @param alpha the alpha value`);
            }
            else {
            }
        }
        w.writeLine(`* @returns the output tensor`);
    }
    w.writeLine(`*/`);
}

// Write global ops
function writeOpsCode(): void {
    const w = new CodeWriter();
    w.writeLine(`import * as functions from "./functions_opgen";
import { Tensor } from "./tensor";
import { unary, unaryWithAlpha, binary, binaryWithAlpha, reduction } from "./ops_high";`);
    for (const opSpec of opRegistry) {
        const isBinary = opSpec.type === "binary";
        const isReduction = opSpec.type === "reduction";
        const hasAlpha = opSpec.alpha ?? false;
        const funcName = opSpec.name[0].toUpperCase() + opSpec.name.slice(1) + "Function";
        const writeHeader = (name: string, isAlias: boolean) => {
            writeOpDocs(opSpec, "input", isAlias, w);
            if (isReduction) {
                w.writeLine(`export function ${name}(input: Tensor, dim?: number | number[], keepdim?: boolean): Tensor {`);
            } else if (isBinary) {
                if (hasAlpha) {
                    w.writeLine(`export function ${name}(input: Tensor, other: number | Tensor, alpha?: number): Tensor {`);
                }
                else {
                    w.writeLine(`export function ${name}(input: Tensor, other: number | Tensor): Tensor {`);
                }
            }
            else {
                if (hasAlpha) {
                    w.writeLine(`export function ${name}(input: Tensor, alpha?: number): Tensor {`);
                }
                else {
                    w.writeLine(`export function ${name}(input: Tensor): Tensor {`);
                }
            }
        };
        writeHeader(opSpec.name, false);
        w.indent();
        if (isReduction) {
            w.writeLine(`return reduction(functions.${funcName}, input, dim, keepdim);`);
        }
        else if (isBinary) {
            if (hasAlpha) {
                w.writeLine(`return binaryWithAlpha(functions.${funcName}, input, other, alpha);`);
            }
            else {
                w.writeLine(`return binary(functions.${funcName}, input, other);`);
            }
        }
        else {
            if (hasAlpha) {
                w.writeLine(`return unaryWithAlpha(functions.${funcName}, input, alpha);`);
            }
            else {
                w.writeLine(`return unary(functions.${funcName}, input);`);
            }
        }
        w.dedent();
        w.writeLine(`}`);
        for (const alias of opSpec.aliases ?? []) {
            writeHeader(alias, true);
            w.indent();
            if (isBinary) {
                if (hasAlpha) {
                    w.writeLine(`return ${opSpec.name}(input, other, alpha);`);
                }
                else {
                    w.writeLine(`return ${opSpec.name}(input, other);`);
                }
            }
            else {
                if (hasAlpha) {
                    w.writeLine(`return ${opSpec.name}(input, alpha);`);
                }
                else {
                    w.writeLine(`return ${opSpec.name}(input);`);
                }
            }
            w.dedent();
            w.writeLine(`}`);
        }
    }
    w.writeLine("");
    const code = w.toString();
    // console.log(code);
    const path = absSrcDir + "/ops_opgen.ts";
    writeFile(path, code);
}
writeOpsCode();

// Write autograd functions
function writeNNModulesCode(): void {
    const w = new CodeWriter();
    w.writeLine(`import { Tensor } from "./tensor";
import { Module } from "./nn_module";`);
    for (const opSpec of opRegistry) {
        if (!opSpec.nnOp)
            continue;
        const name = opSpec.name;
        const isBinary = opSpec.type === "binary";
        const isReduction = opSpec.type === "reduction";
        const hasAlpha = opSpec.alpha ?? false;
        const nnName = opSpec.nnName ?? (name[0].toUpperCase() + name.slice(1));
        const params: string[] = ["input: Tensor"];
        const args: string[] = [];
        if (isBinary) {
            params.push("other: Tensor");
            args.push("other");
        }
        if (hasAlpha) {
            params.push("alpha?: number");
            args.push("alpha");
        }
        const paramsStr = params.join(", ");
        const argsStr = args.join(", ");
        writeOpDocs(opSpec, "input", false, w, false);
        w.writeLine(`export class ${nnName} extends Module {`);
        w.indent();

        // Forward
        w.writeLine(`forward(${paramsStr}): Tensor {`);
        w.indent();
        w.writeLine(`return input.${opSpec.name}(${argsStr});`);
        w.dedent();
        w.writeLine(`}`);

        // End Module
        w.dedent();
        w.writeLine(`}`);
    }
    w.writeLine("");
    const code = w.toString();
    // console.log(code);
    const path = absSrcDir + "/nn_opgen.ts";
    writeFile(path, code);
}
writeNNModulesCode();
