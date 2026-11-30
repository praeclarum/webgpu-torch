import type { KernelParamSpec, KernelSpec } from "./kernel";
import { reductionWorkgroupSize } from "./opgen";
import { maxRank } from "./shape";

/**
 * 2D convolution over NCHW input and OIHW weight.
 *
 * One invocation computes one output element. `x` and `y` index the output
 * column and row, `z` indexes `batch * outputChannels + outputChannel`.
 * Input, weight and bias are read through their tensor strides, so views
 * (transposed, permuted, sliced, broadcast) are read in place.
 * Convolution stride and padding are separate from tensor memory strides.
 * Padding only needs the top/left amount; positions outside the input
 * (including any extra bottom/right padding) contribute zero.
 * The output is freshly allocated and contiguous.
 */
function conv2dKernelSpec(withBias: boolean): KernelSpec {
    const u32Params = [
        "batchSize",
        "inputChannels",
        "outputChannels",
        "inputHeight",
        "inputWidth",
        "kernelHeight",
        "kernelWidth",
        "outputHeight",
        "outputWidth",
        "strideY",
        "strideX",
        "paddingY",
        "paddingX",
        "inputStrideBatch",
        "inputStrideChannel",
        "inputStrideY",
        "inputStrideX",
        "weightStrideOutputChannel",
        "weightStrideInputChannel",
        "weightStrideY",
        "weightStrideX",
    ];
    if (withBias) {
        u32Params.push("biasStride");
    }
    const inputs = [
        { name: "input", shaderType: "array<f32>" as const },
        { name: "weight", shaderType: "array<f32>" as const },
    ];
    if (withBias) {
        inputs.push({ name: "bias", shaderType: "array<f32>" as const });
    }
    const init = withBias
        ? "bias[outputChannel * parameters.biasStride]"
        : "0.0";
    return {
        name: withBias ? "conv2d_bias" : "conv2d",
        opName: "conv2d",
        config: [
            {
                name: "dtype",
            },
        ],
        parameters: u32Params.map((name) => ({ name, shaderType: "u32" })),
        inputs,
        outputs: [
            {
                name: "output",
                shaderType: "array<f32>",
                size: "batchSize * outputChannels * outputHeight * outputWidth",
            },
        ],
        workgroupSize: [8, 8, 1],
        workgroupCount: [
            "outputWidth/8",
            "outputHeight/8",
            "batchSize * outputChannels",
        ],
        shader: `
    let outputX = global_id.x;
    let outputY = global_id.y;
    if (outputX >= parameters.outputWidth || outputY >= parameters.outputHeight || global_id.z >= parameters.batchSize * parameters.outputChannels) {
        return;
    }
    let batch = u32(global_id.z / parameters.outputChannels);
    let outputChannel = global_id.z % parameters.outputChannels;
    let inputY0 = i32(outputY * parameters.strideY) - i32(parameters.paddingY);
    let inputX0 = i32(outputX * parameters.strideX) - i32(parameters.paddingX);
    let inputHeight = i32(parameters.inputHeight);
    let inputWidth = i32(parameters.inputWidth);
    var result = ${init};
    for (var inputChannel = 0u; inputChannel < parameters.inputChannels; inputChannel++) {
        let inputChannelBase = batch * parameters.inputStrideBatch + inputChannel * parameters.inputStrideChannel;
        let weightChannelBase = outputChannel * parameters.weightStrideOutputChannel + inputChannel * parameters.weightStrideInputChannel;
        for (var kernelY = 0u; kernelY < parameters.kernelHeight; kernelY++) {
            let inputY = inputY0 + i32(kernelY);
            if (inputY < 0 || inputY >= inputHeight) {
                continue;
            }
            let inputRowBase = inputChannelBase + u32(inputY) * parameters.inputStrideY;
            let weightRowBase = weightChannelBase + kernelY * parameters.weightStrideY;
            for (var kernelX = 0u; kernelX < parameters.kernelWidth; kernelX++) {
                let inputX = inputX0 + i32(kernelX);
                if (inputX < 0 || inputX >= inputWidth) {
                    continue;
                }
                result = result +
                    input[inputRowBase + u32(inputX) * parameters.inputStrideX] *
                    weight[weightRowBase + kernelX * parameters.weightStrideX];
            }
        }
    }
    let outputIndex = ((batch * parameters.outputChannels + outputChannel) * parameters.outputHeight + outputY) * parameters.outputWidth + outputX;
    output[outputIndex] = result;
`,
    };
}

/** Rows and columns of the output tile computed by each `mm` workgroup, by variant. */
export const mmTileSizes = [16, 32, 64] as const;
export type MmTileSize = (typeof mmTileSizes)[number];

/**
 * `mm` multiplies matrices, one `tile`×`tile` output tile per workgroup;
 * `mv` multiplies a matrix by a vector. `batchRank` is the number of
 * merged batch dimensions.
 */
export type MatmulVariant =
    | { kind: "mm"; tile: MmTileSize; batchRank: number }
    | { kind: "mv"; batchRank: number };

export function matmulKernelName(variant: MatmulVariant): string {
    const tile = variant.kind === "mm" ? variant.tile : "";
    return `${variant.kind}${tile}_b${variant.batchRank}`;
}

/** Length of the slice of the contraction dimension staged in shared memory at a time. */
const mmTileK = 16;
/** Invocations along each side of an `mm` workgroup. */
const mmThreads = 16;

/**
 * Declares `batchShape{d}` and a batch stride per operand for each of `rank`
 * batch dimensions, and returns code that sets `{operand}Offset` to the
 * element offset of `batch`'s matrix in each operand.
 */
function batchOffsetCode(rank: number, operands: string[], parameters: KernelParamSpec[], batch: string): string {
    for (let d = 1; d < rank; d++) {
        parameters.push({ name: `batchShape${d}`, shaderType: "u32" });
    }
    for (const operand of operands) {
        for (let d = 0; d < rank; d++) {
            parameters.push({ name: `${operand}BatchStride${d}`, shaderType: "u32" });
        }
    }
    const lines = operands.map((operand) => `var ${operand}Offset = 0u;`);
    if (rank > 0) {
        lines.push(`var batchRest = ${batch};`);
    }
    for (let d = rank - 1; d >= 0; d--) {
        let index = "batchRest";
        if (d > 0) {
            lines.push(`let batchIndex${d} = batchRest % parameters.batchShape${d};`);
            lines.push(`batchRest = u32(batchRest / parameters.batchShape${d});`);
            index = `batchIndex${d}`;
        }
        for (const operand of operands) {
            lines.push(`${operand}Offset = ${operand}Offset + ${index} * parameters.${operand}BatchStride${d};`);
        }
    }
    return lines.join("\n    ");
}

/**
 * Batched matrix product `output = a @ b` of `m`×`k` by `k`×`n` matrices,
 * with any strides, into a contiguous output.
 *
 * Each workgroup of 16×16 invocations computes a `tile`×`tile` output
 * tile, staging `tile`×16 slices of `a` and 16×`tile` slices of `b` in
 * shared memory; each invocation accumulates a block of `tile / 16` rows
 * and columns in registers. Rows and columns of a block are 16 apart so that
 * neighbouring invocations read neighbouring shared memory and write
 * neighbouring outputs. `aKFast` (`bNFast`) is 1 when neighbouring
 * invocations should load along `k` (`n`) of `a` (`b`), the operand's
 * contiguous dimension, and 0 to load along `m` (`k`).
 */
function mmKernelSpec(tile: MmTileSize, batchRank: number): KernelSpec {
    const parameters: KernelParamSpec[] = [
        "batchSize", "m", "n", "k", "aStrideM", "aStrideK", "bStrideK", "bStrideN",
    ].map((name) => ({ name, shaderType: "u32" }));
    const offsets = batchOffsetCode(batchRank, ["a", "b"], parameters, "global_id.z");
    const tileK = mmTileK;
    const threads = mmThreads * mmThreads;
    const perThread = tile / mmThreads;
    const blocks = Array.from({ length: perThread }, (_, i) => i);
    const declare: string[] = [];
    const multiply: string[] = [];
    const store: string[] = [];
    for (const i of blocks) {
        multiply.push(`let a${i} = aTile[kk * ${tile}u + ty + ${i * mmThreads}u];`);
        multiply.push(`let b${i} = bTile[kk * ${tile}u + tx + ${i * mmThreads}u];`);
    }
    for (const i of blocks) {
        store.push(`let row${i} = rowStart + ty + ${i * mmThreads}u;`);
        store.push(`if (row${i} < parameters.m) {`);
        for (const j of blocks) {
            declare.push(`var c${i}_${j} = 0.0;`);
            multiply.push(`c${i}_${j} = c${i}_${j} + a${i} * b${j};`);
            store.push(`    if (col${j} < parameters.n) { output[outputOffset + row${i} * parameters.n + col${j}] = c${i}_${j}; }`);
        }
        store.push(`}`);
    }
    const columns = blocks.map((j) => `let col${j} = colStart + tx + ${j * mmThreads}u;`);
    // Barriers must be reached by every invocation, so out-of-range
    // elements are masked rather than returning early.
    const shader = `
    let tx = local_id.x;
    let ty = local_id.y;
    let tid = ty * ${mmThreads}u + tx;
    let rowStart = (global_id.y - ty) * ${perThread}u;
    let colStart = (global_id.x - tx) * ${perThread}u;
    ${offsets}
    ${declare.join("\n    ")}
    for (var k0 = 0u; k0 < parameters.k; k0 = k0 + ${tileK}u) {
        for (var e = tid; e < ${tile * tileK}u; e = e + ${threads}u) {
            let am = select(e % ${tile}u, u32(e / ${tileK}u), $$aKFast$$ == 1u);
            let ak = select(u32(e / ${tile}u), e % ${tileK}u, $$aKFast$$ == 1u);
            let gm = rowStart + am;
            let gak = k0 + ak;
            var av = 0.0;
            if (gm < parameters.m && gak < parameters.k) {
                av = a[aOffset + gm * parameters.aStrideM + gak * parameters.aStrideK];
            }
            aTile[ak * ${tile}u + am] = av;
            let bn = select(u32(e / ${tileK}u), e % ${tile}u, $$bNFast$$ == 1u);
            let bk = select(e % ${tileK}u, u32(e / ${tile}u), $$bNFast$$ == 1u);
            let gn = colStart + bn;
            let gbk = k0 + bk;
            var bv = 0.0;
            if (gn < parameters.n && gbk < parameters.k) {
                bv = b[bOffset + gbk * parameters.bStrideK + gn * parameters.bStrideN];
            }
            bTile[bk * ${tile}u + bn] = bv;
        }
        workgroupBarrier();
        for (var kk = 0u; kk < ${tileK}u; kk = kk + 1u) {
            ${multiply.join("\n            ")}
        }
        workgroupBarrier();
    }
    let outputOffset = global_id.z * parameters.m * parameters.n;
    ${columns.join("\n    ")}
    ${store.join("\n    ")}`;
    return {
        name: matmulKernelName({ kind: "mm", tile, batchRank }),
        opName: "matmul",
        config: [{ name: "dtype" }, { name: "aKFast" }, { name: "bNFast" }],
        parameters,
        inputs: [
            { name: "a", shaderType: "array<f32>" },
            { name: "b", shaderType: "array<f32>" },
        ],
        outputs: [{ name: "output", shaderType: "array<f32>", size: "batchSize * m * n" }],
        workgroupVariables: [
            { name: "aTile", shaderType: ["array<f32>", tile * tileK] },
            { name: "bTile", shaderType: ["array<f32>", tile * tileK] },
        ],
        workgroupSize: [mmThreads, mmThreads, 1],
        workgroupCount: [`n / ${tile}`, `m / ${tile}`, "batchSize"],
        shader,
    };
}

/**
 * Batched matrix-vector product `output = matrix @ vector` of `rows`×`k`
 * matrices, with any strides, into a contiguous output of `outputSize`
 * (batches times `rows`) values, or `outputSize`×`chunks` partial sums.
 *
 * Invocations are arranged like a reduction over `k` (see
 * `getReductionKernelSpec` in `opgen.ts`): `threads` lanes combine each
 * output, adjacent when `laneStride` is 1 and otherwise `laneStride` apart
 * so that adjacent invocations work on adjacent rows, and each workgroup
 * along `x` handles one `chunkSize` slice of `k`.
 */
function mvKernelSpec(batchRank: number): KernelSpec {
    const parameters: KernelParamSpec[] = [
        "outputSize", "rows", "k", "chunkSize", "chunks", "matrixStrideRow", "matrixStrideK", "vectorStrideK",
    ].map((name) => ({ name, shaderType: "u32" }));
    const offsets = batchOffsetCode(batchRank, ["matrix", "vector"], parameters, "u32(outputIndex / parameters.rows)");
    const size = reductionWorkgroupSize;
    const shader = `
    let lane = u32(local_id.x / $$laneStride$$u) % $$threads$$u;
    let slot = local_id.x % $$laneStride$$u + u32(local_id.x / ($$laneStride$$u * $$threads$$u)) * $$laneStride$$u;
    let outputIndex = global_id.y * u32(${size}u / $$threads$$u) + slot;
    let chunk = u32(global_id.x / ${size}u);
    let valid = outputIndex < parameters.outputSize;
    var accumulator = 0.0;
    if (valid) {
        ${offsets}
        let row = matrixOffset + (outputIndex % parameters.rows) * parameters.matrixStrideRow;
        let start = chunk * parameters.chunkSize;
        let end = min(start + parameters.chunkSize, parameters.k);
        for (var i = start + lane; i < end; i += $$threads$$u) {
            accumulator = accumulator + matrix[row + i * parameters.matrixStrideK] * vector[vectorOffset + i * parameters.vectorStrideK];
        }
    }
    scratch[local_id.x] = accumulator;
    workgroupBarrier();
    for (var s = u32($$threads$$u / 2u); s > 0u; s = s >> 1u) {
        if (lane < s) {
            scratch[local_id.x] = scratch[local_id.x] + scratch[local_id.x + s * $$laneStride$$u];
        }
        workgroupBarrier();
    }
    if (valid && lane == 0u) {
        output[outputIndex * parameters.chunks + chunk] = scratch[local_id.x];
    }`;
    return {
        name: matmulKernelName({ kind: "mv", batchRank }),
        opName: "matmul",
        config: [{ name: "dtype" }, { name: "threads" }, { name: "laneStride" }],
        parameters,
        inputs: [
            { name: "matrix", shaderType: "array<f32>" },
            { name: "vector", shaderType: "array<f32>" },
        ],
        outputs: [{ name: "output", shaderType: "array<f32>", size: "outputSize * chunks" }],
        workgroupVariables: [{ name: "scratch", shaderType: ["array<f32>", size] }],
        workgroupSize: [size, 1, 1],
        workgroupCount: ["chunks", `outputSize * threads / ${size}`, 1],
        shader,
    };
}

/** Matrix products have two matrix dimensions, leaving the rest for batches. */
const maxMatmulBatchRank = maxRank - 2;

export const kernels: { [name: string]: KernelSpec } = {
    conv2d: conv2dKernelSpec(false),
    conv2d_bias: conv2dKernelSpec(true),
    sumDim: {
        name: "sumDim",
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
                name: "dimToSum",
                shaderType: "u32",
            },
            {
                name: "inputShape",
                shaderType: "vec3<u32>",
            },
            {
                name: "inputStrides",
                shaderType: "vec3<u32>",
            },
        ],
        outputs: [
            {
                name: "output",
                shaderType: "array<f32>",
                size: "size",
            },
        ],
        workgroupSize: ["workgroupSize", "workgroupSize", "workgroupSize"],
        workgroupCount: [1, 1, 1],
        shader: `
        // Global index flattening for the reformatted 3D tensor
        var flatGlobalId: u32 = global_id.x * parameters.inputStrides.x + global_id.y * parameters.inputStrides.y + global_id.z * parameters.inputStrides.z;
    
        // Initialize sum
        var sum: f32 = 0.0;
    
        let numReductions: u32 = parameters.inputShape.y;
    
        // Sum reduction
        for (var i: u32 = 0; i < numReductions; i = i + 1) {
            // Compute the input index by adding the reduction offset to the current flat global index
            var dataIndex: u32 = flatGlobalId + i * parameters.inputStrides.y;
    
            if (dataIndex < input.length()) {
                // Accumulate the input value into sum
                sum = sum + input[dataIndex];
            }
        }
    
        // Write the reduced sum value to output tensor
        if (flatGlobalId < output.length()) {
            output[flatGlobalId] = sum;
        }
    `
    },
    uniform_: {
        name: "uniform_",
        config: [
            {
                name: "dtype",
            },
        ],
        parameters: [
            {
                name: "size",
                shaderType: "u32",
            },
            {
                name: "seed",
                shaderType: "u32",
            },
            {
                name: "lowerBound",
                shaderType: "f32",
            },
            {
                name: "upperBound",
                shaderType: "f32",
            },
        ],
        inputs: [],
        outputs: [
            {
                name: "output",
                shaderType: "array<f32>",
                size: "size",
            }
        ],
        workgroupSize: [256, 1, 1],
        workgroupCount: ["size/256", 1, 1],
        shader: `
        let outputIndex = global_id.x;
        if (outputIndex >= parameters.size) {
            return;
        }

        var b = 0u;
        let seed = u32(u32(parameters.seed + outputIndex) * 1099087573u);
        b = ((seed << 13) ^ seed) >> 19;
        let z1 = ((seed & 429496729u) << 12) ^ b;
        b = ((seed << 2) ^ seed) >> 25;
        let z2 = ((seed & 4294967288u) << 4) ^ b;
        b = ((seed << 3) ^ seed) >> 11;
        let z3 = ((seed & 429496280u) << 17) ^ b;
        let z4 = u32(u32(1664525u * seed) + 1013904223u);
        let r = z1 ^ z2 ^ z3 ^ z4;
        let u = f32(u32(r)) * 2.3283064365387e-10;

        output[outputIndex] = parameters.lowerBound + u * (parameters.upperBound - parameters.lowerBound);
    `
    }
};

for (let batchRank = 0; batchRank <= maxMatmulBatchRank; batchRank++) {
    for (const spec of [...mmTileSizes.map((tile) => mmKernelSpec(tile, batchRank)), mvKernelSpec(batchRank)]) {
        kernels[spec.name] = spec;
    }
}
