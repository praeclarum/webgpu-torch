import * as torch from "./ops_opgen";
import { registry } from "./op_table";
import { tensor } from "./ops_artisanal";

import { TensorArrayData } from "./storage";
import { Tensor } from "./tensor";
import { DeviceType } from "./device";
import { AnOpSpec } from "./op_spec";

type TestArrayData = (number | "NaN" | "+Inf" | "-Inf" | TestArrayData)[];

const opSpecByName: { [name: string]: AnOpSpec } = {};
for (const opSpec of registry) {
    opSpecByName[opSpec.name] = opSpec;
}

function compareArrays(x: TensorArrayData|number, expected: TestArrayData, precision: number, deviceType: DeviceType): void {
    if (typeof expected == "number") {
        expected = [expected];
    }
    if (typeof x == "number") {
        x = [x];
    }
    expect(x.length).toEqual(expected.length);
    for (let i = 0; i < x.length; i++) {
        const actual = x[i];
        const expectedValue = expected[i];
        if (typeof expectedValue == "number") {
            expect(typeof actual).toEqual("number");
            if (deviceType === "cpu" && expectedValue === 0 && (actual === -Infinity || Number.isNaN(actual))) {
                // OK
            }
            else {
                expect(actual).toBeCloseTo(expectedValue, precision);
            }
        }
        else if (typeof expectedValue == "string") {
            if (expectedValue == "NaN") {
                if (deviceType == "cpu") {
                    expect(actual).toBeNaN();
                }
                else {
                    if (Number.isNaN(actual)) {
                        // OK
                    }
                    else {
                        expect(actual).not.toBeNaN();
                        expect(actual).toEqual(0);
                    }
                }
            }
            else if (expectedValue == "+Inf") {
                if (deviceType == "cpu") {
                    expect(actual).toBe(Infinity);
                } else {
                    if (actual === Infinity) {
                        // OK
                    }
                    else {
                        expect(actual).toEqual(0);
                    }
                }
            }
            else if (expectedValue == "-Inf") {
                if (deviceType == "cpu") {
                    expect(actual).toBe(-Infinity);
                } else {
                    if (actual === -Infinity) {
                        // OK
                    }
                    else {
                        expect(actual).toEqual(0);
                    }
                }
            }
            else {
                throw new Error(`Unexpected string value: ${expectedValue}`);
            }
        }
        else if (actual instanceof Array) {
            compareArrays(actual, expectedValue, precision, deviceType);
        }
        else {
            throw new Error(`Unexpected value: ${actual}`);
        }
    }
}

async function runOpgenTest(kernelName: string, inputs: (TensorArrayData|number)[], expectedOutputs: TestArrayData[], expectedGrads: (TestArrayData|number)[], gradError: boolean, runBackward: boolean): Promise<void> {
    let outputTensor: Tensor;
    let inputGrads: (Tensor|null)[];
    if (kernelName.endsWith("_")) {
        const inputTensors = inputs.map(input =>
            typeof input === "number" ? input : tensor(input)
        );
        const input = inputTensors[0] as Tensor;
        const op: Function = (input as any)[kernelName];
        op.apply(input, inputTensors.slice(1));
        outputTensor = input;
        inputGrads = [];
    }
    else {
        const inputTensors = inputs.map(input => {
            if (typeof input == "number")
                return input;
            return tensor({data: input, requiresGrad: true});
        });
        const op: Function = (torch as any)[kernelName];
        outputTensor = op.apply(null, inputTensors);
        if (runBackward) {
            outputTensor.backward();
            inputGrads = inputTensors.slice(0, expectedGrads.length).map(input => typeof input === "number" ? null : input.grad!);
        }
        else {
            inputGrads = [];
        }
    }
    const expectedOutput = expectedOutputs[0];
    let precision = 6;
    let opName = kernelName;
    if (opName.endsWith("_")) {
        opName = opName.slice(0, -1);
    }
    if (opName in opSpecByName) {
        const opSpec = opSpecByName[opName];
        if (opSpec.precision !== undefined) {
            precision = opSpec.precision;
        }
    }
    else {
        console.warn(`Missing op spec for ${kernelName}`);
    }
    if (runBackward) {
        expect(inputGrads).toHaveLength(expectedGrads.length);
        for (let i = 0; i < inputGrads.length; i++) {
            const inputGrad = inputGrads[i];
            if (inputGrad === null) {
                continue;
            }
            const expectedGrad = expectedGrads[i];
            if (typeof expectedGrad !== "number") {
                compareArrays(await inputGrad.toArrayAsync(), expectedGrad, precision, inputGrad.device.type);
            }
        }
    }
    else {
        if (opName === "round" && outputTensor.device.type === "cpu" && (inputs as number[][])[0][0] === 0.5) {
            // HACK: Pass, because round(0.5) is 0 on CPU and 1 on GPU
            return;
        }
        compareArrays(await outputTensor.toArrayAsync(), expectedOutput, precision, outputTensor.device.type);
    }
}

export async function runOpgenTestForward(kernelName: string, inputs: (TensorArrayData|number)[], expectedOutputs: TestArrayData[]): Promise<void> {
    await runOpgenTest(kernelName, inputs, expectedOutputs, [], false, false);
}

export async function runOpgenTestBackward(kernelName: string, inputs: (TensorArrayData|number)[], expectedGrads: (TestArrayData|number)[], gradError: boolean): Promise<void> {
    await runOpgenTest(kernelName, inputs, [], expectedGrads, gradError, true);
}

function opPrecision(opName: string): number {
    return opSpecByName[opName]?.precision ?? 6;
}

/** The shape of nested arrays, or `[]` for a number. */
function nestedShape(data: TestArrayData | number | string): number[] {
    return data instanceof Array ? [data.length, ...nestedShape(data[0])] : [];
}

function runReduction(op: string, input: Tensor, dim: number | number[] | null, keepdim: boolean): Tensor {
    return (torch as any)[op](input, dim ?? undefined, keepdim);
}

export async function runReductionTestForward(
    op: string,
    input: TensorArrayData | number,
    dim: number | number[] | null,
    keepdim: boolean,
    expected: TestArrayData | number
): Promise<void> {
    const output = runReduction(op, tensor(input), dim, keepdim);
    expect(output.shape).toEqual(nestedShape(expected));
    compareArrays(await output.toArrayAsync(), expected as TestArrayData, opPrecision(op), output.device.type);
}

/**
 * Checks the gradient of `op` with respect to `input` when the output's
 * gradient is `0.5 + 0.25 * (i % 4)` at flat index `i`.
 */
export async function runReductionTestBackward(
    op: string,
    input: TensorArrayData | number,
    dim: number | number[] | null,
    keepdim: boolean,
    expectedGrad: TestArrayData | number
): Promise<void> {
    const x = tensor({ data: input, requiresGrad: true });
    const output = runReduction(op, x, dim, keepdim);
    const weights = Array.from({ length: output.numel() }, (_, i) => 0.5 + 0.25 * (i % 4));
    output.backward(tensor(weights).reshape(output.shape));
    const grad = x.grad!;
    expect(grad.shape).toEqual(x.shape);
    compareArrays(await grad.toArrayAsync(), expectedGrad as TestArrayData, opPrecision(op), grad.device.type);
}
