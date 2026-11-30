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
 * output index (`scatter`, `scatterAdd`), plus the sort that makes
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
     * reads its sources from the sorted index entries. `inplace` writes the
     * destination's storage through its strides.
     */
    | { kind: "scatterAdd"; rank: number; sorted: boolean; inplace: boolean }
    /**
     * Sorts the (key, value) pairs of up to `localSortSize` index entries
     * in one workgroup: a bitonic network in shared memory.
     */
    | { kind: "sortLocal"; rank: number }
    /** Computes the (key, value) pair of each index entry, in flat order, for `radixScatter`. */
    | { kind: "sortKeys"; rank: number }
    /** Counts each 8-bit digit of the keys in each block of `radixBlockSize` pairs. */
    | { kind: "radixHistogram" }
    /** Moves each pair to its digit's place, keeping the order of equal digits: one stable radix pass. */
    | { kind: "radixScatter" }
    /** The first position of each key in sorted keys, by binary search. */
    | { kind: "bounds" }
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
        case "sortLocal":
            return `scatter_sort_local_r${variant.rank}`;
        case "sortKeys":
            return `scatter_sort_keys_r${variant.rank}`;
        case "radixHistogram":
            return "radix_histogram";
        case "radixScatter":
            return "radix_scatter";
        case "bounds":
            return "sort_bounds";
        case "scan":
            return "index_scan";
        case "scanAdd":
            return "index_scan_add";
    }
}

/** Values summed by each workgroup of the scan kernel: 256 invocations of 4 values. */
export const scanBlockSize = 1024;
/** Index entries sorted by one `sortLocal` workgroup: 16 KiB of shared memory, the WebGPU minimum. */
export const localSortSize = 2048;
/** Pairs moved by each workgroup of a radix pass: 256 invocations of 4 pairs. */
export const radixBlockSize = 1024;
/** Values of one radix digit. */
export const radixDigits = 256;
/** No index entry equals this, so nothing is ignored. */
export const ignoreNothing = 0xffffffff;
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
 * The key and value of the index entry at flat position `i`: an entry's key
 * is `keyIndex + index`, where `keyIndex` is its row's first key, and its
 * value is its `entry` stride offset. Entries outside `[0, dimSize)` or
 * equal to `ignoreIndex` get key `keyCount`, after every real key.
 */
function sortEntryCode(rank: number, parameters: KernelParamSpec[]): string {
    const [split, coordinates] = splitIndexCode("i", rank, "coordinate", parameters);
    const offsets = offsetsCode(coordinates, [
        { variable: "indexIndex", stride: "indexStride", base: bindingBase("index") },
        { variable: "keyIndex", stride: "keyStride", base: "0u" },
        { variable: "entry", stride: "entryStride", base: "0u" },
    ], parameters);
    return `${split}
    ${offsets}
    let position = index[indexIndex];
    var key = parameters.keyCount;
    if (position >= 0 && u32(position) < parameters.dimSize && u32(position) != parameters.ignoreIndex) {
        key = keyIndex + u32(position);
    }`;
}

/**
 * Sorts the (key, value) pairs of all `size` index entries, at most
 * `localSortSize`, by key then value, in one workgroup: every invocation
 * loads entries into shared memory, padded with keys past every real one,
 * then a bitonic network sorts them. The network is fixed, so the result
 * does not depend on scheduling.
 */
function sortLocalKernelSpec(rank: number): KernelSpec {
    const parameters = u32Params(["size", "keyCount", "dimSize", "ignoreIndex"]);
    const entry = sortEntryCode(rank, parameters);
    const n = localSortSize;
    const threads = flatWorkgroup;
    return {
        name: indexKernelName({ kind: "sortLocal", rank }),
        config: [],
        parameters,
        inputs: [{ name: "index", shaderType: "array<i32>" }],
        outputs: [
            { name: "keys", shaderType: "array<u32>", size: "size" },
            { name: "values", shaderType: "array<u32>", size: "size" },
        ],
        workgroupVariables: [
            { name: "sortKeys", shaderType: ["array<u32>", n] },
            { name: "sortValues", shaderType: ["array<u32>", n] },
        ],
        workgroupSize: [threads, 1, 1],
        workgroupCount: [1, 1, 1],
        // Barriers must be reached by every invocation, so loops are uniform.
        shader: `
    let tid = local_id.x;
    for (var i = tid; i < ${n}u; i = i + ${threads}u) {
        var sortKey = parameters.keyCount + 1u;
        var sortValue = 0u;
        if (i < parameters.size) {
            ${entry}
            sortKey = key;
            sortValue = entry;
        }
        sortKeys[i] = sortKey;
        sortValues[i] = sortValue;
    }
    workgroupBarrier();
    for (var span = 2u; span <= ${n}u; span = span * 2u) {
        for (var gap = u32(span / 2u); gap > 0u; gap = u32(gap / 2u)) {
            for (var t = tid; t < ${n / 2}u; t = t + ${threads}u) {
                let first = 2u * gap * u32(t / gap) + t % gap;
                let second = first + gap;
                let firstKey = sortKeys[first];
                let secondKey = sortKeys[second];
                let firstValue = sortValues[first];
                let secondValue = sortValues[second];
                let greater = firstKey > secondKey || (firstKey == secondKey && firstValue > secondValue);
                if (greater == ((first & span) == 0u)) {
                    sortKeys[first] = secondKey;
                    sortKeys[second] = firstKey;
                    sortValues[first] = secondValue;
                    sortValues[second] = firstValue;
                }
            }
            workgroupBarrier();
        }
    }
    for (var i = tid; i < parameters.size; i = i + ${threads}u) {
        keys[parameters.keysOffset + i] = sortKeys[i];
        values[parameters.valuesOffset + i] = sortValues[i];
    }`,
    };
}

/** The (key, value) pair of each index entry, in flat order. */
function sortKeysKernelSpec(rank: number): KernelSpec {
    const parameters = u32Params(["size", "keyCount", "dimSize", "ignoreIndex"]);
    const entry = sortEntryCode(rank, parameters);
    return {
        name: indexKernelName({ kind: "sortKeys", rank }),
        config: [],
        parameters,
        inputs: [{ name: "index", shaderType: "array<i32>" }],
        outputs: [
            { name: "keys", shaderType: "array<u32>", size: "size" },
            { name: "values", shaderType: "array<u32>", size: "size" },
        ],
        workgroupSize: [flatWorkgroup, 1, 1],
        workgroupCount: [`size / ${flatWorkgroup}`, 1, 1],
        shader: `
    let i = global_id.x;
    if (i >= parameters.size) {
        return;
    }
    ${entry}
    keys[parameters.keysOffset + i] = key;
    values[parameters.valuesOffset + i] = entry;`,
    };
}

/** Code that sets `block`, and `digit{k}` to the digit of each of an invocation's 4 pairs, or `radixDigits` past the end. */
const radixDigitsCode = `
    let tid = local_id.x;
    let block = u32(global_id.x / ${flatWorkgroup}u);
    let first = block * ${radixBlockSize}u + tid * 4u;
    var digit0 = ${radixDigits}u;
    var digit1 = ${radixDigits}u;
    var digit2 = ${radixDigits}u;
    var digit3 = ${radixDigits}u;
    if (first < parameters.size) { digit0 = (keys[parameters.keysOffset + first] >> parameters.shift) & 255u; }
    if (first + 1u < parameters.size) { digit1 = (keys[parameters.keysOffset + first + 1u] >> parameters.shift) & 255u; }
    if (first + 2u < parameters.size) { digit2 = (keys[parameters.keysOffset + first + 2u] >> parameters.shift) & 255u; }
    if (first + 3u < parameters.size) { digit3 = (keys[parameters.keysOffset + first + 3u] >> parameters.shift) & 255u; }`;

/**
 * The count of each digit in each block of `radixBlockSize` keys, digit
 * major: `counts[digit * blocks + block]`. Counted with workgroup atomics,
 * whose order does not change a count.
 */
const radixHistogramKernelSpec: KernelSpec = {
    name: indexKernelName({ kind: "radixHistogram" }),
    config: [],
    parameters: u32Params(["size", "blocks", "shift"]),
    inputs: [{ name: "keys", shaderType: "array<u32>" }],
    outputs: [{ name: "counts", shaderType: "array<u32>", size: `blocks * ${radixDigits}` }],
    workgroupVariables: [{ name: "histogram", shaderType: ["array<atomic<u32>>", radixDigits] }],
    workgroupSize: [flatWorkgroup, 1, 1],
    workgroupCount: ["blocks", 1, 1],
    shader: `${radixDigitsCode}
    if (digit0 < ${radixDigits}u) { atomicAdd(&histogram[digit0], 1u); }
    if (digit1 < ${radixDigits}u) { atomicAdd(&histogram[digit1], 1u); }
    if (digit2 < ${radixDigits}u) { atomicAdd(&histogram[digit2], 1u); }
    if (digit3 < ${radixDigits}u) { atomicAdd(&histogram[digit3], 1u); }
    workgroupBarrier();
    counts[parameters.countsOffset + tid * parameters.blocks + block] = atomicLoad(&histogram[tid]);`,
};

/**
 * One stable radix pass: each pair moves to the start of its digit's
 * pairs in its block (from the scanned histogram) plus the number of pairs
 * before it in the block with the same digit, so equal digits keep their
 * order and the result does not depend on scheduling.
 */
const radixScatterKernelSpec: KernelSpec = {
    name: indexKernelName({ kind: "radixScatter" }),
    config: [],
    parameters: u32Params(["size", "blocks", "shift"]),
    inputs: [
        { name: "keys", shaderType: "array<u32>" },
        { name: "values", shaderType: "array<u32>" },
        { name: "offsets", shaderType: "array<u32>" },
    ],
    outputs: [
        { name: "sortedKeys", shaderType: "array<u32>", size: "size" },
        { name: "sortedValues", shaderType: "array<u32>", size: "size" },
    ],
    workgroupVariables: [{ name: "blockDigits", shaderType: ["array<u32>", radixBlockSize] }],
    workgroupSize: [flatWorkgroup, 1, 1],
    workgroupCount: ["blocks", 1, 1],
    shader: `${radixDigitsCode}
    let start = tid * 4u;
    blockDigits[start] = digit0;
    blockDigits[start + 1u] = digit1;
    blockDigits[start + 2u] = digit2;
    blockDigits[start + 3u] = digit3;
    workgroupBarrier();
    for (var k = 0u; k < 4u; k++) {
        let digit = blockDigits[start + k];
        if (digit < ${radixDigits}u) {
            var before = 0u;
            for (var other = 0u; other < start + k; other++) {
                if (blockDigits[other] == digit) {
                    before++;
                }
            }
            let i = first + k;
            let destination = offsets[parameters.offsetsOffset + digit * parameters.blocks + block] + before;
            sortedKeys[parameters.sortedKeysOffset + destination] = keys[parameters.keysOffset + i];
            sortedValues[parameters.sortedValuesOffset + destination] = values[parameters.valuesOffset + i];
        }
    }`,
};

/** `offsets[key]` is the first position of `key` in the `size` sorted keys, for keys 0 to `keyCount`. */
const boundsKernelSpec: KernelSpec = {
    name: indexKernelName({ kind: "bounds" }),
    config: [],
    parameters: u32Params(["size", "keyCount"]),
    inputs: [{ name: "keys", shaderType: "array<u32>" }],
    outputs: [{ name: "offsets", shaderType: "array<u32>", size: "keyCount + 1" }],
    workgroupSize: [flatWorkgroup, 1, 1],
    workgroupCount: [`(keyCount + 1) / ${flatWorkgroup}`, 1, 1],
    shader: `
    let key = global_id.x;
    if (key > parameters.keyCount) {
        return;
    }
    var low = 0u;
    var high = parameters.size;
    while (low < high) {
        let middle = u32((low + high) / 2u);
        if (keys[parameters.keysOffset + middle] < key) {
            low = middle + 1u;
        } else {
            high = middle;
        }
    }
    offsets[parameters.offsetsOffset + key] = low;`,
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

for (const spec of [scanKernelSpec, scanAddKernelSpec, radixHistogramKernelSpec, radixScatterKernelSpec, boundsKernelSpec]) {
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
        sortLocalKernelSpec(rank),
        sortKeysKernelSpec(rank),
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
