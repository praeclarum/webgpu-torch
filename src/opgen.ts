// Generate code from op_spec.ts and op_table.ts
import { KernelInputSpec, KernelOutputSpec, KernelParamSpec, KernelSpec } from "./kernel";
import {
    ExprCode,
    ExprNode,
    exprCodeToWebGLShader,
    exprNodeToWebGLShader,
    parseCode,
    substituteIdentifiers,
} from "./expr";
import { BinaryOpSpec, OpSpec, ReductionOpSpec, UnaryOpSpec } from "./op_spec";
import { maxRank } from "./shape";

export class CodeWriter {
    private indentLevel = 0;
    private lines: string[] = [];
    indent() {
        this.indentLevel++;
    }
    dedent() {
        this.indentLevel--;
    }
    writeLine(line: string) {
        this.lines.push("    ".repeat(this.indentLevel) + line);
    }
    toString() {
        return this.lines.join("\n");
    }
}

export function opSpecToKernelSpecs(op: OpSpec): KernelSpec[] {
    if (op.type == "reduction") {
        return getReductionKernelSpecs(op as ReductionOpSpec);
    } else {
        return getElementwiseKernelSpecs(op as UnaryOpSpec | BinaryOpSpec);
    }
}

function getReductionKernelSpecs(op: ReductionOpSpec): KernelSpec[] {
    const specs = [getReductionKernelSpec(op), getReductionDimKernelSpec(op)];
    if (op.backward) {
        specs.push(getReductionGradKernelSpec(op, op.backward));
    }
    return specs;
}

/**
 * One specialization of an elementwise op. Dispatch picks the variant that
 * fits its operands and names it with `elementwiseKernelName`.
 */
export interface ElementwiseVariant {
    /** Computes `inputGrad` (and `otherGrad`) instead of `output`. */
    grad: boolean;
    /** Writes `output` over `input`. */
    inplace: boolean;
    /** `other` is an f32 parameter instead of a tensor. */
    scalar: boolean;
    /**
     * 0 when every operand is contiguous with the output, so all are read at
     * the flat index. Otherwise the rank of the strided iteration space; see
     * `elementwiseLayout`.
     */
    rank: number;
}

export function elementwiseKernelName(op: string, variant: ElementwiseVariant): string {
    let name = op;
    if (variant.scalar) name += "_scalar";
    if (variant.rank > 0) name += "_strided" + variant.rank;
    if (variant.grad) name += "_grad";
    if (variant.inplace) name += "_";
    return name;
}

function getElementwiseKernelSpecs(op: UnaryOpSpec | BinaryOpSpec): KernelSpec[] {
    const forward = parseCode(op.forward);
    const backward = op.backward === undefined ? undefined : parseCode(op.backward);
    const specs: KernelSpec[] = [];
    for (const scalar of op.type === "binary" ? [false, true] : [false]) {
        for (let rank = 0; rank <= maxRank; rank++) {
            for (const inplace of [false, true]) {
                specs.push(getElementwiseKernelSpec(op, forward, { grad: false, inplace, scalar, rank }));
            }
            if (backward !== undefined) {
                specs.push(getElementwiseKernelSpec(op, backward, { grad: true, inplace: false, scalar, rank }));
            }
        }
    }
    return specs;
}

/**
 * Operands are read through per-operand strides (strided variants) or at the
 * flat index (contiguous variants). Outputs, except an in-place `input`, are
 * contiguous and written at the flat index.
 */
function getElementwiseKernelSpec(
    op: UnaryOpSpec | BinaryOpSpec,
    ast: ExprNode,
    variant: ElementwiseVariant
): KernelSpec {
    const { grad, inplace, scalar, rank } = variant;
    const binary = op.type === "binary";
    const operands = ["input"];
    if (binary && !scalar) operands.push("other");
    if (grad) operands.push("outputGrad");

    const parameters: KernelParamSpec[] = [{ name: "size", shaderType: "u32" }];
    const subs: { [name: string]: ExprNode } = {};
    let indexCode = "";
    if (rank === 0) {
        for (const operand of operands) {
            subs[operand] = `${operand}[index]`;
        }
    } else {
        // The outermost coordinate is what remains of the index, so it needs no shape.
        if (rank > 1) {
            indexCode += "var remaining = index;";
        }
        for (let dim = rank - 1; dim > 0; dim--) {
            parameters.push({ name: `shape${dim}`, shaderType: "u32" });
            indexCode += `
    let coordinate${dim} = remaining % parameters.shape${dim};
    remaining = u32(remaining / parameters.shape${dim});`;
        }
        for (const operand of operands) {
            const terms: string[] = [];
            for (let dim = 0; dim < rank; dim++) {
                parameters.push({ name: `${operand}Stride${dim}`, shaderType: "u32" });
                const coordinate = rank === 1 ? "index" : dim === 0 ? "remaining" : `coordinate${dim}`;
                terms.push(`${coordinate} * parameters.${operand}Stride${dim}`);
            }
            indexCode += `
    let ${operand}Index = ${terms.join(" + ")};`;
            subs[operand] = `${operand}[${operand}Index]`;
        }
    }
    if (scalar) {
        parameters.push({ name: "other", shaderType: "f32" });
        subs.other = "parameters.other";
    }
    if (op.alpha) {
        parameters.push({ name: "alpha", shaderType: "f32" });
        subs.alpha = "parameters.alpha";
    }

    const outputs: KernelOutputSpec[] = [];
    let declarations = "";
    if (grad) {
        subs.inputGrad = "inputGrad[index]";
        outputs.push({ name: "inputGrad", shaderType: "array<f32>", size: "size" });
        if (binary && scalar) {
            subs.otherGrad = "otherGrad";
            declarations = "var otherGrad = 0.0;";
        } else if (binary) {
            subs.otherGrad = "otherGrad[index]";
            outputs.push({ name: "otherGrad", shaderType: "array<f32>", size: "size" });
        }
    } else if (inplace) {
        subs.output = subs.input;
        outputs.push({ name: "input", shaderType: "array<f32>", size: "size" });
    } else {
        subs.output = "output[index]";
        outputs.push({ name: "output", shaderType: "array<f32>", size: "size" });
    }
    const inputs: KernelInputSpec[] = operands
        .filter((operand) => !(inplace && operand === "input"))
        .map((name) => ({ name, shaderType: "array<f32>" }));

    const body = exprNodeToWebGLShader(substituteIdentifiers(ast, subs));
    const shader = `
    let index = global_id.x;
    if (index >= parameters.size) {
        return;
    }
    ${indexCode}
    ${declarations}
    ${body};`;
    return {
        name: elementwiseKernelName(op.name, variant),
        config: [{ name: "dtype" }],
        parameters,
        inputs,
        outputs,
        workgroupSize: [256, 1, 1],
        workgroupCount: ["size/256", 1, 1],
        shader,
    };
}

function getReductionKernelSpec(op: ReductionOpSpec): KernelSpec {
    const initCode = exprCodeToWebGLShader(op.init, {
        input: "input[local_id.x]",
        output: "accumulator",
    });
    const forwardCode = exprCodeToWebGLShader(op.forward, {
        input: "input[i]",
        output: "accumulator",
    });
    const reduceCode =
        op.reduce === undefined
            ? ""
            : exprCodeToWebGLShader(op.reduce, {
                  input: "input[i]",
                  output: "accumulator",
                  inputSize: "parameters.size",
              });
    const shader = `
    var ${initCode};
    // Load inputData into local memory
    for (var i = local_id.x; i < parameters.size; i += $$workgroupSize$$) {
        ${forwardCode};
    }
    // Write partial group sum to outputData
    output[local_id.x] = accumulator;

    workgroupBarrier(); // Make sure all threads have completed reduction

    // First thread sums up results from all other threads
    if (local_id.x == 0u) {
        var numToSum = min(parameters.size, $$workgroupSize$$u);
        for (var i = 1u; i < numToSum; i++) {
            accumulator ${op.combineOp}= output[i];
        }
        // Store final reduction in the first element of result array
        ${reduceCode};
        output[0] = accumulator;
    }
`;
    return {
        name: op.name,
        config: [
            {
                name: "dtype",
            },
            {
                name: "workgroupSize",
            },
        ],
        parameters: [
            {
                name: "size",
                shaderType: "u32",
            },
        ],
        inputs: [
            {
                name: "input",
                shaderType: "array<f32>",
            },
        ],
        outputs: [
            {
                name: "output",
                shaderType: "array<f32>",
                size: "workgroupSize",
            },
        ],
        workgroupSize: ["workgroupSize", 1, 1],
        workgroupCount: [1, 1, 1],
        shader: shader,
    };
}

function getReductionGradKernelSpec(
    op: ReductionOpSpec,
    backwardExprCode: ExprCode
): KernelSpec {
    const backwardShaderCode = exprCodeToWebGLShader(backwardExprCode, {
        input: "input[index]",
        output: "output[0]",
        outputGrad: "outputGrad[0]",
        inputGrad: "inputGrad[index]",
        inputSize: "parameters.size",
    });
    const shader = `
    let index = global_id.x;
    if (index >= parameters.size) {
        return;
    }
    ${backwardShaderCode};
`;
    return {
        name: op.name + "_grad",
        config: [
            {
                name: "dtype",
            },
            {
                name: "workgroupSize",
            },
        ],
        parameters: [
            {
                name: "size",
                shaderType: "u32",
            },
        ],
        inputs: [
            {
                name: "input",
                shaderType: "array<f32>",
            },
            {
                name: "output",
                shaderType: "array<f32>",
            },
            {
                name: "outputGrad",
                shaderType: "array<f32>",
            },
        ],
        outputs: [
            {
                name: "inputGrad",
                shaderType: "array<f32>",
                size: "size",
            },
        ],
        workgroupSize: ["workgroupSize", 1, 1],
        workgroupCount: ["size/workgroupSize", 1, 1],
        shader: shader,
    };
}

function getReductionDimKernelSpec(op: ReductionOpSpec): KernelSpec {
    const initCode = exprCodeToWebGLShader(op.init, {
        input: "input[inputIndex]",
        output: "accumulator",
    });
    const forwardCode = exprCodeToWebGLShader(op.forward, {
        input: "input[inputIndex]",
        output: "accumulator",
    });
    const reduceCode =
        op.reduce === undefined
            ? ""
            : exprCodeToWebGLShader(op.reduce, {
                  input: "input[inputIndex]",
                  output: "accumulator",
                  inputSize: "dimN",
              });
    let shader = `
    let outputIndex = global_id.x;
    if (outputIndex >= parameters.size) {
        return;
    }
    var i = outputIndex;
    var outputIndex0 = u32(i / parameters.outputStride0);
    i = i % parameters.outputStride0;
    var outputIndex1 = u32(i / parameters.outputStride1);
    i = i % parameters.outputStride1;
    var outputIndex2 = u32(i / parameters.outputStride2);
    i = i % parameters.outputStride2;
    var outputIndex3 = i;
    let dimN = parameters.inputShape$$dim$$;
    var ${initCode};
    for (var dimI = 0u; dimI < dimN; dimI++) {
        outputIndex$$dim$$ = dimI;
        let inputIndex =
            outputIndex0 * parameters.inputStride0 +
            outputIndex1 * parameters.inputStride1 +
            outputIndex2 * parameters.inputStride2 +
            outputIndex3;
        ${forwardCode};
    }
    ${reduceCode};
    output[outputIndex] = accumulator;
`;
    return {
        name: op.name + "_dim",
        config: [
            {
                name: "dtype",
            },
            {
                name: "dim",
            },
            {
                name: "maxdim",
            },
        ],
        parameters: [
            {
                name: "inputShape0",
                shaderType: "u32",
            },
            {
                name: "inputShape1",
                shaderType: "u32",
            },
            {
                name: "inputShape2",
                shaderType: "u32",
            },
            {
                name: "inputShape3",
                shaderType: "u32",
            },
            {
                name: "inputStride0",
                shaderType: "u32",
            },
            {
                name: "inputStride1",
                shaderType: "u32",
            },
            {
                name: "inputStride2",
                shaderType: "u32",
            },
            {
                name: "inputStride3",
                shaderType: "u32",
            },
            {
                name: "outputStride0",
                shaderType: "u32",
            },
            {
                name: "outputStride1",
                shaderType: "u32",
            },
            {
                name: "outputStride2",
                shaderType: "u32",
            },
            {
                name: "outputStride3",
                shaderType: "u32",
            },
            {
                name: "size",
                shaderType: "u32",
            },
        ],
        inputs: [
            {
                name: "input",
                shaderType: "array<f32>",
            },
        ],
        outputs: [
            {
                name: "output",
                shaderType: "array<f32>",
                size: "size",
            },
        ],
        workgroupSize: [256, 1, 1],
        workgroupCount: ["size/256", 1, 1],
        shader: shader,
    };
}
