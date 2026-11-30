import type { Tensor } from "./tensor";
import { checkKernelDtype, type KernelParamsInput } from "./kernel";
import { MatmulLayout, Strides, defaultStrides, matmulLayout } from "./shape";
import { MmTileSize, matmulKernelName, mmTileSizes } from "./kernels_artisanal";
import { planReduction, reduce } from "./dispatch_reduce";
import { zeros } from "./factories";

// Matmul kernels are only generated for float32 (see #34).
const dtype = "float32";

// Larger mm tiles reuse more of each load, but below this many workgroups
// the GPU is underfilled and a smaller tile is faster.
const minMmWorkgroups = 32;

/**
 * Computes `input @ other` following `torch.matmul` into a new contiguous
 * tensor: 1D operands are vectors and batch dimensions broadcast. Operands
 * may have any strides.
 */
export function matmul(input: Tensor, other: Tensor): Tensor {
    const layout = matmulLayout(input, other);
    const { outputShape, batchSize, m, n, k } = layout;
    if (batchSize * m * n === 0 || k === 0) {
        checkKernelDtype("matmul", input.dtype, "array<f32>");
        checkKernelDtype("matmul", other.dtype, "array<f32>");
        return zeros(outputShape, input.dtype, input.device);
    }
    if (n === 1) {
        return mv(layout, input, layout.aStrides, layout.aBatchStrides, other, layout.bStrides[0], layout.bBatchStrides, m);
    }
    if (m === 1) {
        const bT: [number, number] = [layout.bStrides[1], layout.bStrides[0]];
        return mv(layout, other, bT, layout.bBatchStrides, input, layout.aStrides[1], layout.aBatchStrides, n);
    }
    return mm(layout, input, other);
}

function mm(layout: MatmulLayout, a: Tensor, b: Tensor): Tensor {
    const { batchShape, batchSize, m, n, k, aStrides, bStrides } = layout;
    const params: KernelParamsInput = {
        batchSize,
        m,
        n,
        k,
        aStrideM: aStrides[0],
        aStrideK: aStrides[1],
        bStrideK: bStrides[0],
        bStrideN: bStrides[1],
    };
    setBatchParams(params, batchShape, ["a", "b"], [layout.aBatchStrides, layout.bBatchStrides]);
    // Neighbouring invocations load along each operand's unit-stride dimension.
    const config = {
        dtype,
        aKFast: aStrides[0] === 1 && aStrides[1] !== 1 ? 0 : 1,
        bNFast: bStrides[0] === 1 && bStrides[1] !== 1 ? 0 : 1,
    };
    const name = matmulKernelName({ kind: "mm", tile: mmTile(batchSize, m, n), batchRank: batchShape.length });
    return a.runKernel(name, config, params, [layout.outputShape], b)[0];
}

function mmTile(batchSize: number, m: number, n: number): MmTileSize {
    const tiles = [...mmTileSizes].sort((a, b) => b - a);
    const fits = (tile: number) => batchSize * Math.ceil(m / tile) * Math.ceil(n / tile) >= minMmWorkgroups;
    return tiles.find(fits) ?? tiles[tiles.length - 1];
}

/**
 * Multiplies each `rows`×`k` matrix of `matrix`, read through
 * `matrixStrides` (over rows and `k`), by the matching vector of `vector`.
 * One of the matmul operands plays each role.
 */
function mv(
    layout: MatmulLayout,
    matrix: Tensor,
    matrixStrides: [number, number],
    matrixBatchStrides: Strides,
    vector: Tensor,
    vectorStrideK: number,
    vectorBatchStrides: Strides,
    rows: number
): Tensor {
    const { batchShape, outputShape, k } = layout;
    const outputSize = layout.batchSize * rows;
    // Each output reduces a row of the matrix, so reduce's plan applies.
    const { threads, laneStride, chunks } = planReduction({
        keptShape: [outputSize],
        keptStrides: [matrixStrides[0]],
        reduceShape: [k],
        reduceStrides: [matrixStrides[1]],
        outputSize,
        reduceSize: k,
    });
    const params: KernelParamsInput = {
        outputSize,
        rows,
        k,
        chunkSize: Math.ceil(k / chunks),
        chunks,
        matrixStrideRow: matrixStrides[0],
        matrixStrideK: matrixStrides[1],
        vectorStrideK,
    };
    setBatchParams(params, batchShape, ["matrix", "vector"], [matrixBatchStrides, vectorBatchStrides]);
    const name = matmulKernelName({ kind: "mv", batchRank: batchShape.length });
    const config = { dtype, threads, laneStride };
    if (chunks === 1) {
        return matrix.runKernel(name, config, params, [outputShape], vector)[0];
    }
    const partials = matrix.runKernel(name, config, params, [[outputSize, chunks]], vector)[0];
    return reduce("sum", partials, 1).withShape(outputShape, defaultStrides(outputShape));
}

function setBatchParams(params: KernelParamsInput, batchShape: number[], operands: string[], strides: Strides[]): void {
    for (let d = 1; d < batchShape.length; d++) {
        params["batchShape" + d] = batchShape[d];
    }
    for (let i = 0; i < operands.length; i++) {
        for (let d = 0; d < batchShape.length; d++) {
            params[operands[i] + "BatchStride" + d] = strides[i][d];
        }
    }
}
