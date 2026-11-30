import { bindingOffsetParameter, type KernelInputSpec, type KernelParamSpec, type KernelSpec } from "./kernel";
import { reductionWorkgroupSize } from "./opgen";
import { maxRank } from "./shape";

/**
 * 2D convolution over NCHW input and OIHW weight.
 *
 * One invocation computes one output element. `x` and `y` index the output
 * column and row, `z` indexes `batch * outputChannels + outputChannel`.
 * Input, weight and bias are read through their tensor strides, so views
 * (transposed, permuted, sliced, broadcast) are read in place.
 * Each binding is read from its storage offset, so slices are read in place too.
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
        ? "bias[parameters.biasOffset + outputChannel * parameters.biasStride]"
        : "0.0";
    return {
        name: withBias ? "conv2d_bias" : "conv2d",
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
        let inputChannelBase = parameters.inputOffset + batch * parameters.inputStrideBatch + inputChannel * parameters.inputStrideChannel;
        let weightChannelBase = parameters.weightOffset + outputChannel * parameters.weightStrideOutputChannel + inputChannel * parameters.weightStrideInputChannel;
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
    output[parameters.outputOffset + outputIndex] = result;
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
 * element offset of `batch`'s matrix in each operand, counted from the
 * operand's binding offset.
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
    const lines = operands.map((operand) => `var ${operand}Offset = parameters.${bindingOffsetParameter(operand)};`);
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
    let outputOffset = parameters.outputOffset + global_id.z * parameters.m * parameters.n;
    ${columns.join("\n    ")}
    ${store.join("\n    ")}`;
    return {
        name: matmulKernelName({ kind: "mm", tile, batchRank }),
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
        output[parameters.outputOffset + outputIndex * parameters.chunks + chunk] = scratch[local_id.x];
    }`;
    return {
        name: matmulKernelName({ kind: "mv", batchRank }),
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

        output[parameters.outputOffset + outputIndex] = parameters.lowerBound + u * (parameters.upperBound - parameters.lowerBound);
    `
    }
};

for (let batchRank = 0; batchRank <= maxMatmulBatchRank; batchRank++) {
    for (const spec of [...mmTileSizes.map((tile) => mmKernelSpec(tile, batchRank)), mvKernelSpec(batchRank)]) {
        kernels[spec.name] = spec;
    }
}

/*
 * The index family: kernels in which an output index maps to a computed
 * input index (`gather`, `flip`, `roll`), or an input index to a computed
 * output index (`scatter`, `scatterAdd`), plus the counting sort that makes
 * `scatterAdd` deterministic. See `dispatch_index.ts`.
 *
 * Every variant takes a stride for every dimension of every operand, so
 * views are read in place. `rank` counts merged dimensions. Index tensors
 * are bound as `array<i32>`. An index outside its dimension is never used
 * to address memory: gathers read 0 and scatters skip the element.
 */
export type IndexVariant =
    /** `output[i] = input[i with dim replaced by index[i]]` over `rank` merged dims. */
    | { kind: "gather"; rank: number }
    /**
     * `gather` when the innermost merged dim has index stride 0 and input
     * stride 1, so each row of the output copies a contiguous input row:
     * no per-element index math. `rank` counts the outer (row) dims, 0 to 7.
     */
    | { kind: "gatherRows"; rank: number }
    /** Reads each output element from a flipped or rolled coordinate per dim (`flip`, `roll`); `flat` rolls the flattened input instead. */
    | { kind: "map"; rank: number; flat: boolean }
    /** Writes `src` (or a scalar `value`) in place at `index` along a dim, over the index's `rank` merged dims. */
    | { kind: "scatter"; rank: number; scalar: boolean }
    /**
     * One invocation per destination element sums its sources in a fixed
     * order: `loop` scans all of the index entries along the dim; `sorted`
     * reads its bucket from the counting sort. `inplace` writes the
     * destination's storage through its strides.
     */
    | { kind: "scatterAdd"; rank: number; sorted: boolean; inplace: boolean }
    /** Counting sort, step 1: counts entries per key with integer atomics and records each entry's arrival slot. */
    | { kind: "count"; rank: number }
    /** Counting sort, step 3: places each entry in its key's bucket at its arrival slot. */
    | { kind: "place"; rank: number }
    /** Counting sort, step 4: orders each bucket by entry value, so the order no longer depends on arrival. */
    | { kind: "rank" }
    /** Exclusive prefix sum of `size` values, `scanBlockSize` per workgroup, with each block's total. */
    | { kind: "scan" }
    /** Adds each block's scanned total to the block's prefix sums. */
    | { kind: "scanAdd" };

export function indexKernelName(variant: IndexVariant): string {
    switch (variant.kind) {
        case "gather":
            return `gather_r${variant.rank}`;
        case "gatherRows":
            return `gather_rows_r${variant.rank}`;
        case "map":
            return `index_map${variant.flat ? "_flat" : ""}_r${variant.rank}`;
        case "scatter":
            return `scatter${variant.scalar ? "_scalar" : ""}_r${variant.rank}_`;
        case "scatterAdd":
            return `scatter_add_${variant.sorted ? "sorted" : "loop"}_r${variant.rank}${variant.inplace ? "_" : ""}`;
        case "count":
            return `scatter_count_r${variant.rank}`;
        case "place":
            return `scatter_place_r${variant.rank}`;
        case "rank":
            return "scatter_rank";
        case "scan":
            return "index_scan";
        case "scanAdd":
            return "index_scan_add";
    }
}

/** Values summed by each workgroup of the scan kernel: 256 invocations of 4 values. */
export const scanBlockSize = 1024;
/** Marks an entry whose index is out of range, so the counting sort skips it. */
export const invalidSlot = 0xffffffff;
/** Invocations of a `gatherRows` workgroup along a row and across rows. */
export const gatherRowsWorkgroup = [64, 4] as const;

const flatWorkgroup = 256;

function u32Params(names: string[]): KernelParamSpec[] {
    return names.map((name) => ({ name, shaderType: "u32" }));
}

/**
 * Code that splits the flat `index` of a row-major space of `rank` dims
 * into coordinates named `{prefix}{dim}`, reading `{shape}{dim}` parameters,
 * which it appends to `parameters`: dims 1 and up, or all with `allShapes`.
 * @returns the code and each dim's coordinate expression
 */
function splitIndexCode(
    index: string,
    rank: number,
    prefix: string,
    parameters: KernelParamSpec[],
    allShapes: boolean = false,
    shape: string = "shape"
): [string, string[]] {
    for (let dim = allShapes ? 0 : 1; dim < rank; dim++) {
        parameters.push({ name: `${shape}${dim}`, shaderType: "u32" });
    }
    if (rank <= 1) {
        return ["", rank === 1 ? [index] : []];
    }
    const rest = prefix + "Rest";
    const lines = [`var ${rest} = ${index};`];
    const coordinates: string[] = [];
    for (let dim = rank - 1; dim > 0; dim--) {
        lines.push(`let ${prefix}${dim} = ${rest} % parameters.${shape}${dim};`);
        lines.push(`${rest} = u32(${rest} / parameters.${shape}${dim});`);
        coordinates[dim] = prefix + dim;
    }
    coordinates[0] = rest;
    return [lines.join("\n    "), coordinates];
}

/**
 * Declares, for each operand, `variable = base + Σ coordinate * {stride}{dim}`,
 * appending the stride parameters to `parameters`.
 */
function offsetsCode(
    coordinates: string[],
    operands: { variable: string; stride: string; base: string }[],
    parameters: KernelParamSpec[]
): string {
    return operands.map(({ variable, stride, base }) => {
        const terms = [base];
        coordinates.forEach((coordinate, dim) => {
            parameters.push({ name: `${stride}${dim}`, shaderType: "u32" });
            terms.push(`${coordinate} * parameters.${stride}${dim}`);
        });
        return `let ${variable} = ${terms.join(" + ")};`;
    }).join("\n    ");
}

function bindingBase(binding: string): string {
    return `parameters.${bindingOffsetParameter(binding)}`;
}

function gatherKernelSpec(rank: number): KernelSpec {
    const parameters = u32Params(["size", "dimSize", "dimStride"]);
    const [split, coordinates] = splitIndexCode("flat", rank, "coordinate", parameters);
    const offsets = offsetsCode(coordinates, [
        { variable: "inputIndex", stride: "inputStride", base: bindingBase("input") },
        { variable: "indexIndex", stride: "indexStride", base: bindingBase("index") },
    ], parameters);
    return {
        name: indexKernelName({ kind: "gather", rank }),
        config: [],
        parameters,
        inputs: [
            { name: "input", shaderType: "array<f32>" },
            { name: "index", shaderType: "array<i32>" },
        ],
        outputs: [{ name: "output", shaderType: "array<f32>", size: "size" }],
        workgroupSize: [flatWorkgroup, 1, 1],
        workgroupCount: [`size / ${flatWorkgroup}`, 1, 1],
        shader: `
    let flat = global_id.x;
    if (flat >= parameters.size) {
        return;
    }
    ${split}
    ${offsets}
    let position = index[indexIndex];
    var value = 0.0;
    if (position >= 0 && u32(position) < parameters.dimSize) {
        value = input[inputIndex + u32(position) * parameters.dimStride];
    }
    output[parameters.outputOffset + flat] = value;`,
    };
}

function gatherRowsKernelSpec(rank: number): KernelSpec {
    const parameters = u32Params(["rows", "rowSize", "dimSize", "dimStride"]);
    const [split, coordinates] = splitIndexCode("row", rank, "coordinate", parameters);
    const offsets = offsetsCode(coordinates, [
        { variable: "inputIndex", stride: "inputStride", base: bindingBase("input") },
        { variable: "indexIndex", stride: "indexStride", base: bindingBase("index") },
    ], parameters);
    const [x, y] = gatherRowsWorkgroup;
    return {
        name: indexKernelName({ kind: "gatherRows", rank }),
        config: [],
        parameters,
        inputs: [
            { name: "input", shaderType: "array<f32>" },
            { name: "index", shaderType: "array<i32>" },
        ],
        outputs: [{ name: "output", shaderType: "array<f32>", size: "rows * rowSize" }],
        workgroupSize: [x, y, 1],
        workgroupCount: [`rowSize / ${x}`, `rows / ${y}`, 1],
        shader: `
    let column = global_id.x;
    let row = global_id.y;
    if (column >= parameters.rowSize || row >= parameters.rows) {
        return;
    }
    ${split}
    ${offsets}
    let position = index[indexIndex];
    var value = 0.0;
    if (position >= 0 && u32(position) < parameters.dimSize) {
        value = input[inputIndex + u32(position) * parameters.dimStride + column];
    }
    output[parameters.outputOffset + row * parameters.rowSize + column] = value;`,
    };
}

function indexMapKernelSpec(rank: number, flat: boolean): KernelSpec {
    const parameters = u32Params(flat ? ["size", "start"] : ["size"]);
    let source = "flat";
    let prologue = "";
    if (flat) {
        prologue = `
    let shifted = flat + parameters.start;
    let source = select(shifted, shifted - parameters.size, shifted >= parameters.size);`;
        source = "source";
    }
    const [split, coordinates] = splitIndexCode(source, rank, "coordinate", parameters, !flat);
    const mapped: string[] = [];
    let inputCoordinates = coordinates;
    if (!flat) {
        inputCoordinates = coordinates.map((coordinate, dim) => {
            parameters.push({ name: `start${dim}`, shaderType: "u32" }, { name: `flip${dim}`, shaderType: "u32" });
            mapped.push(
                `let moved${dim} = select(${coordinate} + parameters.start${dim}, parameters.start${dim} - ${coordinate}, parameters.flip${dim} == 1u);`,
                `let mapped${dim} = select(moved${dim}, moved${dim} - parameters.shape${dim}, moved${dim} >= parameters.shape${dim});`
            );
            return `mapped${dim}`;
        });
    }
    const offsets = offsetsCode(inputCoordinates, [
        { variable: "inputIndex", stride: "inputStride", base: bindingBase("input") },
    ], parameters);
    return {
        name: indexKernelName({ kind: "map", rank, flat }),
        config: [],
        parameters,
        inputs: [{ name: "input", shaderType: "array<f32>" }],
        outputs: [{ name: "output", shaderType: "array<f32>", size: "size" }],
        workgroupSize: [flatWorkgroup, 1, 1],
        workgroupCount: [`size / ${flatWorkgroup}`, 1, 1],
        shader: `
    let flat = global_id.x;
    if (flat >= parameters.size) {
        return;
    }${prologue}
    ${split}
    ${mapped.join("\n    ")}
    ${offsets}
    output[parameters.outputOffset + flat] = input[inputIndex];`,
    };
}

function scatterKernelSpec(rank: number, scalar: boolean): KernelSpec {
    const parameters = u32Params(["size", "dimSize", "dimStride"]);
    if (scalar) {
        parameters.push({ name: "value", shaderType: "f32" });
    }
    const [split, coordinates] = splitIndexCode("flat", rank, "coordinate", parameters);
    const operands = [
        { variable: "indexIndex", stride: "indexStride", base: bindingBase("index") },
        { variable: "outputIndex", stride: "outputStride", base: bindingBase("output") },
    ];
    if (!scalar) {
        operands.push({ variable: "srcIndex", stride: "srcStride", base: bindingBase("src") });
    }
    const offsets = offsetsCode(coordinates, operands, parameters);
    const inputs: KernelInputSpec[] = [{ name: "index", shaderType: "array<i32>" }];
    if (!scalar) {
        inputs.push({ name: "src", shaderType: "array<f32>" });
    }
    return {
        name: indexKernelName({ kind: "scatter", rank, scalar }),
        config: [],
        parameters,
        inputs,
        outputs: [{ name: "output", shaderType: "array<f32>", size: "size" }],
        workgroupSize: [flatWorkgroup, 1, 1],
        workgroupCount: [`size / ${flatWorkgroup}`, 1, 1],
        shader: `
    let flat = global_id.x;
    if (flat >= parameters.size) {
        return;
    }
    ${split}
    ${offsets}
    let position = index[indexIndex];
    if (position < 0 || u32(position) >= parameters.dimSize) {
        return;
    }
    output[outputIndex + u32(position) * parameters.dimStride] = ${scalar ? "parameters.value" : "src[srcIndex]"};`,
    };
}

/**
 * The destination element at flat index `flat` of the destination's shape
 * is its source element (or itself, `inplace`) plus every `src` element
 * scattered to it, summed in a fixed order. Coordinates at or beyond
 * `limit{dim}` are outside the index, so nothing is scattered there.
 * `coordinate` is the element's coordinate along the scatter dim.
 */
function scatterAddKernelSpec(rank: number, sorted: boolean, inplace: boolean): KernelSpec {
    const parameters = u32Params(["size", "dimInner", "dimSize"]);
    parameters.push(...u32Params(sorted ? ["entryStride"] : ["entries", "indexDimStride", "srcDimStride", "ignoreIndex"]));
    const [split, coordinates] = splitIndexCode("flat", rank, "coordinate", parameters);
    const valid = coordinates.map((coordinate, dim) => {
        parameters.push({ name: `limit${dim}`, shaderType: "u32" });
        return `${coordinate} < parameters.limit${dim}`;
    });
    const destination = inplace ? "output" : "input";
    const operands = [
        { variable: "destinationIndex", stride: `${destination}Stride`, base: bindingBase(destination) },
        { variable: "srcIndex", stride: "srcStride", base: bindingBase("src") },
    ];
    if (sorted) {
        operands.push({ variable: "keyIndex", stride: "keyStride", base: "0u" });
    } else {
        operands.push({ variable: "indexIndex", stride: "indexStride", base: bindingBase("index") });
    }
    const offsets = offsetsCode(coordinates, operands, parameters);
    const accumulate = sorted
        ? `let key = keyIndex + coordinate;
        let end = offsets[parameters.offsetsOffset + key + 1u];
        for (var e = offsets[parameters.offsetsOffset + key]; e < end; e++) {
            sum = sum + src[srcIndex + entries[parameters.entriesOffset + e] * parameters.entryStride];
        }`
        : `for (var j = 0u; j < parameters.entries; j++) {
            let position = index[indexIndex + j * parameters.indexDimStride];
            if (position >= 0 && u32(position) == coordinate && u32(position) != parameters.ignoreIndex) {
                sum = sum + src[srcIndex + j * parameters.srcDimStride];
            }
        }`;
    const inputs: KernelInputSpec[] = inplace ? [] : [{ name: "input", shaderType: "array<f32>" }];
    if (sorted) {
        inputs.push({ name: "offsets", shaderType: "array<u32>" }, { name: "entries", shaderType: "array<u32>" });
    } else {
        inputs.push({ name: "index", shaderType: "array<i32>" });
    }
    inputs.push({ name: "src", shaderType: "array<f32>" });
    const write = inplace ? "destinationIndex" : "parameters.outputOffset + flat";
    return {
        name: indexKernelName({ kind: "scatterAdd", rank, sorted, inplace }),
        config: [],
        parameters,
        inputs,
        outputs: [{ name: "output", shaderType: "array<f32>", size: "size" }],
        workgroupSize: [flatWorkgroup, 1, 1],
        workgroupCount: [`size / ${flatWorkgroup}`, 1, 1],
        shader: `
    let flat = global_id.x;
    if (flat >= parameters.size) {
        return;
    }
    ${split}
    ${offsets}
    let coordinate = u32(flat / parameters.dimInner) % parameters.dimSize;
    var sum = ${destination}[destinationIndex];
    if (${valid.join(" && ")}) {
        ${accumulate}
    }
    output[${write}] = sum;`,
    };
}

/**
 * Counting sort, step 1, over the entries of an index: an entry's key is
 * `keyIndex + index`, where `keyIndex` is its row's first key. Entries out
 * of range or equal to `ignoreIndex` get `invalidSlot` and are not counted.
 */
function countKernelSpec(rank: number): KernelSpec {
    const parameters = u32Params(["size", "keyCount", "dimSize", "ignoreIndex"]);
    const [split, coordinates] = splitIndexCode("flat", rank, "coordinate", parameters);
    const offsets = offsetsCode(coordinates, [
        { variable: "indexIndex", stride: "indexStride", base: bindingBase("index") },
        { variable: "keyIndex", stride: "keyStride", base: "0u" },
    ], parameters);
    return {
        name: indexKernelName({ kind: "count", rank }),
        config: [],
        parameters,
        inputs: [{ name: "index", shaderType: "array<i32>" }],
        outputs: [
            { name: "counts", shaderType: "array<atomic<u32>>", size: "keyCount", zeroed: true },
            { name: "slots", shaderType: "array<u32>", size: "size" },
        ],
        workgroupSize: [flatWorkgroup, 1, 1],
        workgroupCount: [`size / ${flatWorkgroup}`, 1, 1],
        shader: `
    let flat = global_id.x;
    if (flat >= parameters.size) {
        return;
    }
    ${split}
    ${offsets}
    let position = index[indexIndex];
    var slot = ${invalidSlot}u;
    if (position >= 0 && u32(position) < parameters.dimSize && u32(position) != parameters.ignoreIndex) {
        slot = atomicAdd(&counts[parameters.countsOffset + keyIndex + u32(position)], 1u);
    }
    slots[parameters.slotsOffset + flat] = slot;`,
    };
}

/** Counting sort, step 3: each counted entry's value, and its key, at its bucket's start plus its slot. */
function placeKernelSpec(rank: number): KernelSpec {
    const parameters = u32Params(["size"]);
    const [split, coordinates] = splitIndexCode("flat", rank, "coordinate", parameters);
    const offsets = offsetsCode(coordinates, [
        { variable: "indexIndex", stride: "indexStride", base: bindingBase("index") },
        { variable: "keyIndex", stride: "keyStride", base: "0u" },
        { variable: "entry", stride: "entryStride", base: "0u" },
    ], parameters);
    return {
        name: indexKernelName({ kind: "place", rank }),
        config: [],
        parameters,
        inputs: [
            { name: "index", shaderType: "array<i32>" },
            { name: "slots", shaderType: "array<u32>" },
            { name: "offsets", shaderType: "array<u32>" },
        ],
        outputs: [
            { name: "entries", shaderType: "array<u32>", size: "size" },
            { name: "keys", shaderType: "array<u32>", size: "size" },
        ],
        workgroupSize: [flatWorkgroup, 1, 1],
        workgroupCount: [`size / ${flatWorkgroup}`, 1, 1],
        shader: `
    let flat = global_id.x;
    if (flat >= parameters.size) {
        return;
    }
    let slot = slots[parameters.slotsOffset + flat];
    if (slot == ${invalidSlot}u) {
        return;
    }
    ${split}
    ${offsets}
    let key = keyIndex + u32(index[indexIndex]);
    let position = offsets[parameters.offsetsOffset + key] + slot;
    entries[parameters.entriesOffset + position] = entry;
    keys[parameters.keysOffset + position] = key;`,
    };
}

/**
 * Counting sort, step 4: each entry moves to its bucket's start plus the
 * number of entries in the bucket before it in value order (ties, which
 * have equal values, by position), so buckets come out sorted however the
 * atomics ordered them.
 */
const rankKernelSpec: KernelSpec = {
    name: indexKernelName({ kind: "rank" }),
    config: [],
    parameters: u32Params(["size", "keyCount"]),
    inputs: [
        { name: "entries", shaderType: "array<u32>" },
        { name: "keys", shaderType: "array<u32>" },
        { name: "offsets", shaderType: "array<u32>" },
    ],
    outputs: [{ name: "sorted", shaderType: "array<u32>", size: "size" }],
    workgroupSize: [flatWorkgroup, 1, 1],
    workgroupCount: [`size / ${flatWorkgroup}`, 1, 1],
    shader: `
    let position = global_id.x;
    if (position >= parameters.size || position >= offsets[parameters.offsetsOffset + parameters.keyCount]) {
        return;
    }
    let key = keys[parameters.keysOffset + position];
    let value = entries[parameters.entriesOffset + position];
    let start = offsets[parameters.offsetsOffset + key];
    let end = offsets[parameters.offsetsOffset + key + 1u];
    var before = 0u;
    for (var other = start; other < end; other++) {
        let otherValue = entries[parameters.entriesOffset + other];
        if (otherValue < value || (otherValue == value && other < position)) {
            before++;
        }
    }
    sorted[parameters.sortedOffset + start + before] = value;`,
};

/**
 * Exclusive prefix sums of the `size` values, followed by their total: each
 * workgroup scans `scanBlockSize` values (4 per invocation, then across
 * invocations in shared memory) and writes the block's total to `sums`.
 */
const scanKernelSpec: KernelSpec = {
    name: indexKernelName({ kind: "scan" }),
    config: [],
    parameters: u32Params(["size", "blocks"]),
    inputs: [{ name: "values", shaderType: "array<u32>" }],
    outputs: [
        { name: "prefix", shaderType: "array<u32>", size: "size + 1" },
        { name: "sums", shaderType: "array<u32>", size: "blocks" },
    ],
    workgroupVariables: [{ name: "scratch", shaderType: ["array<u32>", flatWorkgroup] }],
    workgroupSize: [flatWorkgroup, 1, 1],
    workgroupCount: ["blocks", 1, 1],
    // Barriers must be reached by every invocation, so out-of-range values
    // are read as 0 rather than returning early.
    shader: `
    let tid = local_id.x;
    let block = u32(global_id.x / ${flatWorkgroup}u);
    let first = block * ${scanBlockSize}u + tid * 4u;
    var v0 = 0u;
    var v1 = 0u;
    var v2 = 0u;
    var v3 = 0u;
    if (first < parameters.size) { v0 = values[parameters.valuesOffset + first]; }
    if (first + 1u < parameters.size) { v1 = values[parameters.valuesOffset + first + 1u]; }
    if (first + 2u < parameters.size) { v2 = values[parameters.valuesOffset + first + 2u]; }
    if (first + 3u < parameters.size) { v3 = values[parameters.valuesOffset + first + 3u]; }
    let total = v0 + v1 + v2 + v3;
    scratch[tid] = total;
    workgroupBarrier();
    for (var span = 1u; span < ${flatWorkgroup}u; span = span * 2u) {
        var add = 0u;
        if (tid >= span) {
            add = scratch[tid - span];
        }
        workgroupBarrier();
        scratch[tid] = scratch[tid] + add;
        workgroupBarrier();
    }
    let exclusive = scratch[tid] - total;
    let count = parameters.size + 1u;
    if (first < count) { prefix[parameters.prefixOffset + first] = exclusive; }
    if (first + 1u < count) { prefix[parameters.prefixOffset + first + 1u] = exclusive + v0; }
    if (first + 2u < count) { prefix[parameters.prefixOffset + first + 2u] = exclusive + v0 + v1; }
    if (first + 3u < count) { prefix[parameters.prefixOffset + first + 3u] = exclusive + v0 + v1 + v2; }
    if (tid == ${flatWorkgroup - 1}u) {
        sums[parameters.sumsOffset + block] = scratch[tid];
    }`,
};

const scanAddKernelSpec: KernelSpec = {
    name: indexKernelName({ kind: "scanAdd" }),
    config: [],
    parameters: u32Params(["size"]),
    inputs: [
        { name: "prefix", shaderType: "array<u32>" },
        { name: "sums", shaderType: "array<u32>" },
    ],
    outputs: [{ name: "output", shaderType: "array<u32>", size: "size" }],
    workgroupSize: [flatWorkgroup, 1, 1],
    workgroupCount: [`size / ${flatWorkgroup}`, 1, 1],
    shader: `
    let i = global_id.x;
    if (i >= parameters.size) {
        return;
    }
    output[parameters.outputOffset + i] = prefix[parameters.prefixOffset + i] + sums[parameters.sumsOffset + u32(i / ${scanBlockSize}u)];`,
};

for (const spec of [rankKernelSpec, scanKernelSpec, scanAddKernelSpec]) {
    kernels[spec.name] = spec;
}
for (let rank = 1; rank <= maxRank; rank++) {
    const specs = [
        gatherKernelSpec(rank),
        gatherRowsKernelSpec(rank - 1),
        indexMapKernelSpec(rank, false),
        indexMapKernelSpec(rank, true),
        scatterKernelSpec(rank, false),
        scatterKernelSpec(rank, true),
        countKernelSpec(rank),
        placeKernelSpec(rank),
    ];
    for (const sorted of [false, true]) {
        for (const inplace of [false, true]) {
            specs.push(scatterAddKernelSpec(rank, sorted, inplace));
        }
    }
    for (const spec of specs) {
        kernels[spec.name] = spec;
    }
}
