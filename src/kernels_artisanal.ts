import { KernelSpec } from "./kernel";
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

export const kernels: { [name: string]: KernelSpec } = {
    conv2d: conv2dKernelSpec(false),
    conv2d_bias: conv2dKernelSpec(true),
    dot: {
        name: "dot",
        config: [
            {
                name: "resultDtype",
            },
        ],
        parameters: [
            {
                name: "aRows",
                shaderType: "u32",
            },
            {
                name: "aRowStride",
                shaderType: "u32",
            },
            {
                name: "bRowStride",
                shaderType: "u32",
            },
        ],
        inputs: [
            {
                name: "a",
                shaderType: "array<f32>",
            },
            {
                name: "b",
                shaderType: "array<f32>",
            },
        ],
        outputs: [
            {
                name: "output",
                shaderType: "array<f32>",
                size: "1",
            },
        ],
        workgroupSize: [1, 1, 1],
        workgroupCount: [1, 1, 1],
        shader: `
    var result = 0.0;
    var aIndex = 0u;
    var bIndex = 0u;
    for (var aRow = 0u; aRow < parameters.aRows; aRow = aRow + 1u) {
        result = result + a[aIndex] * b[bIndex];
        aIndex = aIndex + parameters.aRowStride;
        bIndex = bIndex + parameters.bRowStride;
    }
    output[0] = result;
`
    },
    mv: {
        name: "mv",
        config: [
            {
                name: "resultDtype",
            },
        ],
        parameters: [
            {
                name: "aRows",
                shaderType: "u32",
            },
            {
                name: "aCols",
                shaderType: "u32",
            },
            {
                name: "aRowStride",
                shaderType: "u32",
            },
            {
                name: "aColStride",
                shaderType: "u32",
            },
            {
                name: "bRowStride",
                shaderType: "u32",
            },
       ],
        inputs: [
            {
                name: "a",
                shaderType: "array<f32>",
            },
            {
                name: "b",
                shaderType: "array<f32>",
            },
        ],
        outputs: [
            {
                name: "output",
                shaderType: "array<f32>",
                size: "aRows",
            },
        ],
        workgroupSize: [256, 1, 1],
        workgroupCount: ["aRows/256", 1, 1],
        shader: `
    let outputRow = global_id.x;
    if (outputRow >= parameters.aRows) {
        return;
    }
    var result = 0.0;
    var aIndex = outputRow * parameters.aRowStride;
    var bIndex = 0u;
    for (var aCol = 0u; aCol < parameters.aCols; aCol = aCol + 1u) {
        result = result + a[aIndex] * b[bIndex];
        aIndex = aIndex + parameters.aColStride;
        bIndex = bIndex + parameters.bRowStride;
    }
    output[outputRow] = result;
`
    },
    mm: {
        name: "mm",
        config: [
            {
                name: "resultDtype",
            },
        ],
        parameters: [
            {
                name: "aRows",
                shaderType: "u32",
            },
            {
                name: "aCols",
                shaderType: "u32",
            },
            {
                name: "bCols",
                shaderType: "u32",
            },
            {
                name: "aRowStride",
                shaderType: "u32",
            },
            {
                name: "aColStride",
                shaderType: "u32",
            },
            {
                name: "bRowStride",
                shaderType: "u32",
            },
            {
                name: "bColStride",
                shaderType: "u32",
            },
            {
                name: "alpha",
                shaderType: "f32",
            },
        ],
        inputs: [
            {
                name: "a",
                shaderType: "array<f32>",
            },
            {
                name: "b",
                shaderType: "array<f32>",
            },
        ],
        outputs: [
            {
                name: "output",
                shaderType: "array<f32>",
                size: "aRows * bCols",
            },
        ],
        workgroupSize: [16, 16, 1],
        workgroupCount: ["aRows/16", "bCols/16", 1],
        shader: `
    let outputRow = global_id.x;
    let outputCol = global_id.y;
    if (outputRow >= parameters.aRows || outputCol >= parameters.bCols) {
        return;
    }
    var result = 0.0;
    var aIndex = outputRow * parameters.aRowStride;
    var bIndex = outputCol * parameters.bColStride;
    for (var aCol = 0u; aCol < parameters.aCols; aCol = aCol + 1u) {
        result = result + a[aIndex] * b[bIndex];
        aIndex = aIndex + parameters.aColStride;
        bIndex = bIndex + parameters.bRowStride;
    }
    let outputIndex = outputCol + outputRow * parameters.bCols;
    output[outputIndex] = result;
`
    },
    bmm: {
        name: "bmm",
        config: [
            {
                name: "resultDtype",
            },
        ],
        parameters: [
            {
                name: "batchSize",
                shaderType: "u32",
            },
            {
                name: "aRows",
                shaderType: "u32",
            },
            {
                name: "aCols",
                shaderType: "u32",
            },
            {
                name: "bCols",
                shaderType: "u32",
            },
            {
                name: "aBatchStride",
                shaderType: "u32",
            },
            {
                name: "aRowStride",
                shaderType: "u32",
            },
            {
                name: "aColStride",
                shaderType: "u32",
            },
            {
                name: "bBatchStride",
                shaderType: "u32",
            },
            {
                name: "bRowStride",
                shaderType: "u32",
            },
            {
                name: "bColStride",
                shaderType: "u32",
            },
            {
                name: "alpha",
                shaderType: "f32",
            },
        ],
        inputs: [
            {
                name: "a",
                shaderType: "array<f32>",
            },
            {
                name: "b",
                shaderType: "array<f32>",
            },
        ],
        outputs: [
            {
                name: "output",
                shaderType: "array<f32>",
                size: "batchSize * aRows * bCols",
            },
        ],
        workgroupSize: [8, 8, 4],
        workgroupCount: ["aRows/8", "bCols/8", "batchSize/4"],
        shader: `
    let outputRow = global_id.x;
    let outputCol = global_id.y;
    let outputBatch = global_id.z;
    if (outputRow >= parameters.aRows || outputCol >= parameters.bCols || outputBatch >= parameters.batchSize) {
        return;
    }
    var result = 0.0;
    var aIndex = outputBatch * parameters.aBatchStride + outputRow * parameters.aRowStride;
    var bIndex = outputBatch * parameters.bBatchStride + outputCol * parameters.bColStride;
    for (var aCol = 0u; aCol < parameters.aCols; aCol = aCol + 1u) {
        result = result + a[aIndex] * b[bIndex];
        aIndex = aIndex + parameters.aColStride;
        bIndex = bIndex + parameters.bRowStride;
    }
    let outputRowStride = parameters.bCols;
    let outputBatchStride = parameters.aRows * outputRowStride;
    let outputIndex = outputBatch * outputBatchStride + outputRow * outputRowStride + outputCol;
    output[outputIndex] = result;
`
    },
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

/**
 * `sum_to_{rank}` sums a strided rank-`rank` input over its broadcast
 * dimensions, producing a contiguous output. For each dimension `d`:
 * `shape{d}` is the output extent (1 where reduced), `reduceShape{d}` is the
 * input extent where reduced (1 elsewhere), and `stride{d}` is the input stride.
 */
for (let rank = 1; rank <= maxRank; rank++) {
    const parameters: KernelSpec["parameters"] = [
        { name: "size", shaderType: "u32" },
        { name: "reduceSize", shaderType: "u32" },
    ];
    let indexCode = "";
    let reduceCode = "";
    for (let dim = rank - 1; dim >= 0; dim--) {
        parameters.push(
            { name: `shape${dim}`, shaderType: "u32" },
            { name: `reduceShape${dim}`, shaderType: "u32" },
            { name: `stride${dim}`, shaderType: "u32" }
        );
        indexCode += `
    inputIndex = inputIndex + (remaining % parameters.shape${dim}) * parameters.stride${dim};
    remaining = u32(remaining / parameters.shape${dim});`;
        reduceCode += `
        reduceIndex = reduceIndex + (reduction % parameters.reduceShape${dim}) * parameters.stride${dim};
        reduction = u32(reduction / parameters.reduceShape${dim});`;
    }
    const name = `sum_to_${rank}`;
    kernels[name] = {
        name,
        config: [],
        parameters,
        inputs: [{ name: "input", shaderType: "array<f32>" }],
        outputs: [{ name: "output", shaderType: "array<f32>", size: "size" }],
        workgroupSize: [256, 1, 1],
        workgroupCount: ["size / 256", 1, 1],
        shader: `
    let index = global_id.x;
    if (index >= parameters.size) {
        return;
    }
    var remaining = index;
    var inputIndex = 0u;
    ${indexCode}
    var value = 0.0;
    for (var r = 0u; r < parameters.reduceSize; r++) {
        var reduction = r;
        var reduceIndex = inputIndex;
        ${reduceCode}
        value = value + input[reduceIndex];
    }
    output[index] = value;`,
    };
}
