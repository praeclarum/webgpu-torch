// Generate code from op_spec.ts and op_table.ts
import { KernelInputSpec, KernelOutputSpec, KernelParamSpec, KernelSpec, bindingOffsetParameter } from "./kernel";
import {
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
 * flat index (contiguous variants), each from its binding offset. Outputs,
 * except an in-place `input`, are contiguous and written at the flat index.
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
    const indexCode = operandIndexCode(rank, operands, parameters, subs);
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
        subs.inputGrad = flatElement("inputGrad");
        outputs.push({ name: "inputGrad", shaderType: "array<f32>", size: "size" });
        if (binary && scalar) {
            subs.otherGrad = "otherGrad";
            declarations = "var otherGrad = 0.0;";
        } else if (binary) {
            subs.otherGrad = flatElement("otherGrad");
            outputs.push({ name: "otherGrad", shaderType: "array<f32>", size: "size" });
        }
    } else if (inplace) {
        subs.output = subs.input;
        outputs.push({ name: "input", shaderType: "array<f32>", size: "size" });
    } else {
        subs.output = flatElement("output");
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

/** The element of binding `binding` at the flat `index`, counted from its binding offset. */
function flatElement(binding: string): string {
    return `${binding}[parameters.${bindingOffsetParameter(binding)} + index]`;
}

/**
 * Code that splits the flat `index` of a rank-`rank` iteration space into
 * coordinates named `${prefix}{dim}` and declares, for each of `offsets`, a
 * variable holding its `base` (`0u` by default) plus the dot product of the
 * coordinates with its strides.
 * Appends the `${shape}{dim}` and `${stride}{dim}` parameters it reads to
 * `parameters`; the outermost extent is never needed.
 */
function stridedOffsetCode(
    index: string,
    rank: number,
    prefix: string,
    shape: string,
    offsets: { variable: string; stride: string; base?: string }[],
    parameters: KernelParamSpec[]
): string {
    let code = "";
    const coordinates: string[] = [index];
    if (rank > 1) {
        const remaining = prefix + "Remaining";
        code += `
    var ${remaining} = ${index};`;
        for (let dim = rank - 1; dim > 0; dim--) {
            parameters.push({ name: `${shape}${dim}`, shaderType: "u32" });
            code += `
    let ${prefix}${dim} = ${remaining} % parameters.${shape}${dim};
    ${remaining} = u32(${remaining} / parameters.${shape}${dim});`;
            coordinates[dim] = prefix + dim;
        }
        coordinates[0] = remaining;
    }
    for (const { variable, stride, base } of offsets) {
        const terms: string[] = base === undefined ? [] : [base];
        for (let dim = 0; dim < rank; dim++) {
            parameters.push({ name: `${stride}${dim}`, shaderType: "u32" });
            terms.push(`${coordinates[dim]} * parameters.${stride}${dim}`);
        }
        code += `
    let ${variable} = ${terms.length > 0 ? terms.join(" + ") : "0u"};`;
    }
    return code;
}

/**
 * Substitutes each operand with its element at the flat `index` (rank 0) or
 * through `{operand}Stride{dim}` parameters over a rank-`rank` iteration
 * space with `shape{dim}` parameters, counted from its binding offset.
 * @returns the code that computes the operand indices
 */
function operandIndexCode(
    rank: number,
    operands: string[],
    parameters: KernelParamSpec[],
    subs: { [name: string]: ExprNode }
): string {
    if (rank === 0) {
        for (const operand of operands) {
            subs[operand] = flatElement(operand);
        }
        return "";
    }
    for (const operand of operands) {
        subs[operand] = `${operand}[${operand}Index]`;
    }
    const offsets = operands.map((operand) => ({
        variable: operand + "Index",
        stride: operand + "Stride",
        base: `parameters.${bindingOffsetParameter(operand)}`,
    }));
    return stridedOffsetCode("index", rank, "coordinate", "shape", offsets, parameters);
}

/** Threads per workgroup of reduction kernels. */
export const reductionWorkgroupSize = 256;

/**
 * One kernel of a reduction op. Dispatch picks the variant that fits its
 * operands and names it with `reductionKernelName`.
 *
 * - `reduce` combines the input over `reduced` merged dimensions for every
 *   position of `kept` merged dimensions; see `reductionLayout`.
 * - `partials` combines the per-chunk partial results of a `reduce` kernel.
 * - `grad` computes `inputGrad` elementwise over the input like an
 *   elementwise gradient kernel of the same `rank`, with `output` and
 *   `outputGrad` broadcast along the reduced dimensions.
 */
export type ReductionVariant =
    | { stage: "reduce"; kept: number; reduced: number }
    | { stage: "partials" }
    | { stage: "grad"; rank: number };

export function reductionKernelName(op: string, variant: ReductionVariant): string {
    switch (variant.stage) {
        case "reduce":
            return `${op}_k${variant.kept}_r${variant.reduced}`;
        case "partials":
            return `${op}_partials`;
        case "grad":
            return variant.rank > 0 ? `${op}_strided${variant.rank}_grad` : `${op}_grad`;
    }
}

function getReductionKernelSpecs(op: ReductionOpSpec): KernelSpec[] {
    const specs: KernelSpec[] = [];
    for (let kept = 0; kept < maxRank; kept++) {
        for (let reduced = 1; kept + reduced <= maxRank; reduced++) {
            specs.push(getReductionKernelSpec(op, { stage: "reduce", kept, reduced }));
        }
    }
    specs.push(getReductionKernelSpec(op, { stage: "partials" }));
    if (op.backward !== undefined) {
        const backward = parseCode(op.backward);
        for (let rank = 0; rank <= maxRank; rank++) {
            specs.push(getReductionGradKernelSpec(op, backward, rank));
        }
    }
    return specs;
}

/**
 * Each output is computed by `threads` lanes (config, a power of 2 dividing
 * the workgroup size) that stride through the reduced elements and are then
 * combined by a tree in workgroup memory. Lane `i` of output slot `j` is
 * invocation `i * laneStride + j` within a block of `threads * laneStride`:
 * with `laneStride` 1 the lanes of an output are adjacent, which coalesces
 * reads along a unit reduce stride; with `laneStride` equal to the outputs
 * per workgroup, adjacent invocations work on adjacent outputs, which
 * coalesces reads along a unit kept stride.
 *
 * The reduced elements may be split into `chunks` of `chunkSize`, one per
 * workgroup column, producing `[outputSize, chunks]` partial results that a
 * `partials` kernel combines. The final `reduce` step sees `count`, the
 * number of input elements per output. A `partials` kernel is a reduce
 * kernel with one kept and one reduced dimension that combines its input
 * with `combineOp` instead of the op's forward expression.
 */
function getReductionKernelSpec(op: ReductionOpSpec, variant: ReductionVariant & { stage: "reduce" | "partials" }): KernelSpec {
    const partials = variant.stage === "partials";
    const kept = variant.stage === "reduce" ? variant.kept : 1;
    const reduced = variant.stage === "reduce" ? variant.reduced : 1;
    const parameters: KernelParamSpec[] = ["outputSize", "reduceSize", "count", "chunkSize", "chunks"].map(
        (name) => ({ name, shaderType: "u32" })
    );
    const keptCode = stridedOffsetCode(
        "outputIndex", kept, "keptCoordinate", "keptShape",
        [{ variable: "keptOffset", stride: "keptStride", base: "parameters.inputOffset" }], parameters
    );
    const reduceCode = stridedOffsetCode(
        "r", reduced, "reduceCoordinate", "reduceShape",
        [{ variable: "reduceOffset", stride: "reduceStride" }], parameters
    );
    const initCode = exprCodeToWebGLShader(op.init, { output: "accumulator" });
    const accumulateCode = partials
        ? `accumulator = accumulator ${op.combineOp} input[inputIndex]`
        : exprCodeToWebGLShader(op.forward, { input: "input[inputIndex]", output: "accumulator" });
    const finishCode = op.reduce === undefined
        ? ""
        : exprCodeToWebGLShader(op.reduce, { output: "accumulator", inputSize: "parameters.count" }) + ";";
    const size = reductionWorkgroupSize;
    // Barriers must be reached by every invocation, so invalid outputs are
    // masked rather than returning early.
    const shader = `
    let lane = u32(local_id.x / $$laneStride$$u) % $$threads$$u;
    let slot = local_id.x % $$laneStride$$u + u32(local_id.x / ($$laneStride$$u * $$threads$$u)) * $$laneStride$$u;
    let outputIndex = global_id.y * u32(${size}u / $$threads$$u) + slot;
    let chunk = u32(global_id.x / ${size}u);
    let valid = outputIndex < parameters.outputSize;
    var ${initCode};
    if (valid) {
        ${keptCode}
        let start = chunk * parameters.chunkSize;
        let end = min(start + parameters.chunkSize, parameters.reduceSize);
        for (var r = start + lane; r < end; r += $$threads$$u) {
            ${reduceCode}
            let inputIndex = keptOffset + reduceOffset;
            ${accumulateCode};
        }
    }
    scratch[local_id.x] = accumulator;
    workgroupBarrier();
    for (var s = u32($$threads$$u / 2u); s > 0u; s = s >> 1u) {
        if (lane < s) {
            scratch[local_id.x] = scratch[local_id.x] ${op.combineOp} scratch[local_id.x + s * $$laneStride$$u];
        }
        workgroupBarrier();
    }
    if (valid && lane == 0u) {
        accumulator = scratch[local_id.x];
        if (parameters.chunks == 1u) {
            ${finishCode}
        }
        output[parameters.outputOffset + outputIndex * parameters.chunks + chunk] = accumulator;
    }`;
    return {
        name: reductionKernelName(op.name, variant),
        config: [{ name: "dtype" }, { name: "threads" }, { name: "laneStride" }],
        parameters,
        inputs: [{ name: "input", shaderType: "array<f32>" }],
        outputs: [{ name: "output", shaderType: "array<f32>", size: "outputSize * chunks" }],
        workgroupVariables: [{ name: "scratch", shaderType: ["array<f32>", size] }],
        workgroupSize: [size, 1, 1],
        workgroupCount: ["chunks", `outputSize * threads / ${size}`, 1],
        shader,
    };
}

/**
 * Elementwise over the input, which may have any strides. `output` and
 * `outputGrad` are read through strides that are 0 along reduced dimensions.
 * `inputSize` in the op's backward expression is `count`, the number of input
 * elements per output.
 */
function getReductionGradKernelSpec(op: ReductionOpSpec, backward: ExprNode, rank: number): KernelSpec {
    const parameters: KernelParamSpec[] = [
        { name: "size", shaderType: "u32" },
        { name: "count", shaderType: "u32" },
    ];
    const subs: { [name: string]: ExprNode } = {
        inputGrad: flatElement("inputGrad"),
        inputSize: "parameters.count",
    };
    const operands = ["input", "output", "outputGrad"];
    const indexCode = operandIndexCode(rank, operands, parameters, subs);
    const body = exprNodeToWebGLShader(substituteIdentifiers(backward, subs));
    const shader = `
    let index = global_id.x;
    if (index >= parameters.size) {
        return;
    }
    ${indexCode}
    ${body};`;
    return {
        name: reductionKernelName(op.name, { stage: "grad", rank }),
        config: [{ name: "dtype" }],
        parameters,
        inputs: operands.map((name) => ({ name, shaderType: "array<f32>" })),
        outputs: [{ name: "inputGrad", shaderType: "array<f32>", size: "size" }],
        workgroupSize: [256, 1, 1],
        workgroupCount: ["size/256", 1, 1],
        shader,
    };
}

