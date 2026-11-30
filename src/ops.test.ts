import * as opgen from "./ops_opgen";
import { ones } from "./factories";
import { bmm, clone, conv2d, embedding, matmul, mm, tensor } from "./ops_artisanal";
import { elementwiseGrad } from "./dispatch_elementwise";
import { reduceGrad } from "./dispatch_reduce";
import { scatterAddTuning } from "./dispatch_index";
import type { Dtype } from "./dtype";
import { KernelNode, ViewNode } from "./graph";
import { noGrad } from "./autograd";
import { Tensor } from "./tensor";

for (const dtype of ["int32", "uint8", "float16"] as Dtype[]) {
    test(`${dtype} storage and float32 kernel rejection`, async () => {
        if (dtype === "float16" && typeof (globalThis as any).Float16Array === "undefined") return;
        const x = tensor({ data: [[1, 2], [3, 4]], dtype });
        const f = tensor([[1, 2], [3, 4]]);
        expect(await x.t().toArrayAsync()).toEqual([[1, 3], [2, 4]]);
        expect(await x.reshape([4]).toArrayAsync()).toEqual([1, 2, 3, 4]);
        const error = `dtype ${dtype} is not supported; only float32`;
        expect(() => x.abs()).toThrow(error);
        expect(() => x.add(x)).toThrow(error);
        expect(() => f.add(x)).toThrow(error);
        expect(() => x.add(f)).toThrow(error);
        expect(() => x.add(1)).toThrow(error);
        expect(() => x.add_(1)).toThrow(error);
        expect(() => f.add_(x)).toThrow(error);
        expect(() => x.uniform_(0, 1)).toThrow(error);
        expect(() => x.sum()).toThrow(error);
        expect(() => matmul(x, f)).toThrow(error);
        expect(() => mm(f, x)).toThrow(error);
        expect(() => bmm(x.unsqueeze(0), f.unsqueeze(0))).toThrow(error);
        expect(() => matmul(x.reshape([4]), f.reshape([4]))).toThrow(error);
        expect(() => matmul(x, tensor([1, 2]))).toThrow(error);
        expect(() => conv2d(x.reshape([1, 1, 2, 2]), f.reshape([1, 1, 2, 2]))).toThrow(error);
        expect(() => conv2d(f.reshape([1, 1, 2, 2]), f.reshape([1, 1, 2, 2]), tensor({ data: [1], dtype }))).toThrow(error);
        expect(() => elementwiseGrad("add", x, f, f)).toThrow(error);
        expect(() => reduceGrad("sum", tensor({ data: [1, 2], dtype }), f, tensor([1, 2]), [1], false)).toThrow(error);
    });
}

test("float32 dtype kernel controls", async () => {
    const x = tensor([[1, 2], [3, 4]]);
    expect(await x.add(1).toArrayAsync()).toEqual([[2, 3], [4, 5]]);
    expect(await x.sum().toArrayAsync()).toEqual(10);
    expect(await matmul(x, x).toArrayAsync()).toEqual([[7, 10], [15, 22]]);
});

// Values and strides below were recorded from PyTorch clone with both memory formats.
test("clone copies logical values and preserves only dense layouts", async () => {
    const matrix = tensor([[1, 2, 3], [4, 5, 6]]);
    const permuted = tensor(Array.from({ length: 24 }, (_, i) => i + 1))
        .view([2, 2, 2, 3]).transpose(0, 2).transpose(1, 2).transpose(2, 3);
    const cases = [
        {
            input: matrix,
            values: [[1, 2, 3], [4, 5, 6]],
            preserved: [3, 1],
            contiguous: [3, 1],
        },
        {
            input: matrix.t(),
            values: [[1, 4], [2, 5], [3, 6]],
            preserved: [1, 3],
            contiguous: [2, 1],
        },
        {
            input: permuted,
            values: [
                [[[1, 7], [2, 8], [3, 9]], [[13, 19], [14, 20], [15, 21]]],
                [[[4, 10], [5, 11], [6, 12]], [[16, 22], [17, 23], [18, 24]]],
            ],
            preserved: [3, 12, 1, 6],
            contiguous: [12, 6, 2, 1],
        },
        {
            input: new Tensor({
                data: Array.from({ length: 12 }, (_, i) => i + 1),
                shape: [3, 2],
                strides: [4, 2],
            }),
            values: [[1, 3], [5, 7], [9, 11]],
            preserved: [2, 1],
            contiguous: [2, 1],
        },
        {
            input: tensor([[1, 2, 3]]).expand([2, 3]),
            values: [[1, 2, 3], [1, 2, 3]],
            preserved: [3, 1],
            contiguous: [3, 1],
        },
        {
            input: new Tensor({ data: [1, 2, 3, 4, 5, 6], shape: [2, 1, 3], strides: [3, 99, 1] }),
            values: [[[1, 2, 3]], [[4, 5, 6]]],
            preserved: [3, 99, 1],
            contiguous: [3, 3, 1],
        },
    ];
    for (const { input, values, preserved, contiguous } of cases) {
        const preservedClone = clone(input);
        const contiguousClone = clone(input, "contiguousFormat");
        expect(preservedClone.strides).toEqual(preserved);
        expect(contiguousClone.strides).toEqual(contiguous);
        expect(await preservedClone.toArrayAsync()).toEqual(values);
        expect(await contiguousClone.toArrayAsync()).toEqual(values);
        expect(preservedClone.storage).not.toBe(input.storage);
        expect(contiguousClone.storage).not.toBe(input.storage);
    }
});

// Strides recorded from PyTorch clone with both memory formats.
test("clone preserves empty strides or produces contiguous strides", async () => {
    const cases = [
        { shape: [0, 3], strides: [1, 5], preserved: [1, 5], contiguous: [3, 1] },
        { shape: [2, 0], strides: [0, 1], preserved: [0, 1], contiguous: [1, 1] },
        { shape: [2, 0, 3], strides: [0, 9, 1], preserved: [0, 9, 1], contiguous: [3, 3, 1] },
    ];
    for (const { shape, strides, preserved, contiguous } of cases) {
        const input = new Tensor({ data: [], shape, strides });
        const preservedClone = clone(input);
        const contiguousClone = clone(input, "contiguousFormat");
        expect(preservedClone.shape).toEqual(shape);
        expect(preservedClone.strides).toEqual(preserved);
        expect(contiguousClone.strides).toEqual(contiguous);
        expect(await preservedClone.toArrayAsync()).toEqual(await contiguousClone.toArrayAsync());
    }
});

test("clone is independent even when an input or clone is mutated before evaluation", async () => {
    const input = tensor([[1, 2, 3], [4, 5, 6]]);
    const result = clone(input.t());
    input.add_(10);
    expect(await result.toArrayAsync()).toEqual([[1, 4], [2, 5], [3, 6]]);
    result.add_(1);
    expect(await result.toArrayAsync()).toEqual([[2, 5], [3, 6], [4, 7]]);
    expect(await input.toArrayAsync()).toEqual([[11, 12, 13], [14, 15, 16]]);
});

test("clone dispatches a single flat copy for contiguous and dense preserved inputs", () => {
    const input = tensor([[1, 2, 3], [4, 5, 6]]);
    const contiguous = clone(input);
    expect((contiguous.node.node as KernelNode).kernel.spec.name).toBe("copy");
    expect((contiguous.node.node as KernelNode).inputs[0]).toBe(input.node);
    const transposed = clone(input.t());
    const view = transposed.node.node as ViewNode;
    expect((view.inputs[0].node as KernelNode).kernel.spec.name).toBe("copy");
});

test("clone rejects unsupported gradients, dtypes and memory formats", () => {
    const input = tensor({ data: [1, 2], requiresGrad: true });
    expect(() => clone(input)).toThrow("clone gradient not supported");
    expect(noGrad(() => clone(input)).requiresGrad).toBe(false);
    expect(() => clone(tensor({ data: [1, 2], dtype: "int32" }))).toThrow("float32");
    expect(() => clone(tensor([1]), "invalid" as any)).toThrow("memory format");
});

test("sigmoid(1).size == 307", async () => {
    // prime number > 300
    const n = 307;
    const x = ones(n);
    const y = x.sigmoid();
    expect(y.shape[0]).toBe(n);
    const a = await y.toArrayAsync() as number[];
    expect(a.length).toBe(n);
    for (let i = 0; i < n; i++) {
        expect(a[i]).toBeCloseTo(0.7310585786300049);
    }
});

test("add with alpha", async () => {
    const x = ones(3);
    const y = x.add(ones(3), 5);
    const a = await y.toArrayAsync();
    expect(a).toEqual([6, 6, 6]);
});

test("sub with alpha", async () => {
    const x = ones(3);
    const y = x.sub(ones(3), 7);
    const a = await y.toArrayAsync();
    expect(a).toEqual([-6, -6, -6]);
});

for (const op of ["add", "sub"] as const) {
    for (const alpha of [undefined, 0, 2, -3]) {
        test(`${op} broadcasts with alpha ${alpha}`, async () => {
            const x = tensor([[1, 2], [3, 4]]);
            const other = tensor([3]);
            const expected = {
                add: [
                    [[4, 5], [6, 7]],
                    [[1, 2], [3, 4]],
                    [[7, 8], [9, 10]],
                    [[-8, -7], [-6, -5]],
                ],
                sub: [
                    [[-2, -1], [0, 1]],
                    [[1, 2], [3, 4]],
                    [[-5, -4], [-3, -2]],
                    [[10, 11], [12, 13]],
                ],
            }[op][[undefined, 0, 2, -3].indexOf(alpha)];
            expect(await x[op](other, alpha).toArrayAsync()).toEqual(expected);
            expect(x[`${op}_`](other, alpha)).toBe(x);
            expect(await x.toArrayAsync()).toEqual(expected);
        });

        test(`${op} backward with alpha ${alpha} and weighted gradient`, async () => {
            const x = tensor({ data: [1, 2], requiresGrad: true });
            const other = tensor({ data: [3, 4], requiresGrad: true });
            x[op](other, alpha).mul(tensor([2, -4])).sum().backward();
            expect(await x.grad!.toArrayAsync()).toEqual([2, -4]);
            const expected = {
                add: [[2, -4], [0, 0], [4, -8], [-6, 12]],
                sub: [[-2, 4], [0, 0], [-4, 8], [6, -12]],
            }[op][[undefined, 0, 2, -3].indexOf(alpha)];
            const actual = await other.grad!.toArrayAsync() as number[];
            for (let i = 0; i < expected.length; i++) {
                expect(actual[i]).toBeCloseTo(expected[i]);
            }
        });
    }
}

test("sum vector", async () => {
    const x = tensor([1, 2, 3]);
    const y = x.sum();
    const a = await y.toArrayAsync();
    expect(a).toEqual(6);
});

test("sum vector grad", async () => {
    const x = tensor({data:[1, 2, 3, 4, 5, 6], requiresGrad: true});
    const y = x.sum();
    y.backward();
    const a = await x.grad!.toArrayAsync();
    expect(a).toEqual([1, 1, 1, 1, 1, 1]);
});

test("mean vector", async () => {
    const x = tensor([1, 2, 3]);
    const y = x.mean();
    expect(await y.toArrayAsync()).toBeCloseTo(2);
});

test("mean vector grad", async () => {
    const x = tensor({data:[1, 2, 3, 4], requiresGrad: true});
    const y = x.mean();
    y.backward();
    expect(await x.grad!.toArrayAsync()).toEqual([0.25, 0.25, 0.25, 0.25]);
});

test("add 1d broadcasts", async () => {
    const x = tensor([1, 2, 3]);
    const y = x.add(tensor([4]));
    expect(await y.toArrayAsync()).toEqual([5, 6, 7]);
});

test("add 2d to 1d broadcasts", async () => {
    const x = tensor([[1, 2, 3], [4, 5, 6]]);
    const y = x.add(tensor([4]));
    expect(await y.toArrayAsync()).toEqual([[ 5,  6,  7], [ 8,  9, 10]]);
});

test("add 2d to 2d broadcasts", async () => {
    const x = tensor([[1, 2, 3], [4, 5, 6]]);
    const y = x.add(tensor([[4]]));
    expect(await y.toArrayAsync()).toEqual([[ 5,  6,  7], [ 8,  9, 10]]);
});

test("add 2d to 2d inplace broadcasts", async () => {
    const x = tensor([[1, 2, 3], [4, 5, 6]]);
    x.add_(tensor([[4]]));
    expect(await x.toArrayAsync()).toEqual([[ 5,  6,  7], [ 8,  9, 10]]);
});

test("flatten 2d", async () => {
    const x = tensor([[1, 2, 3], [4, 5, 6]]);
    const y = x.flatten();
    expect(y.shape).toEqual([6]);
    expect(await y.toArrayAsync()).toEqual([1, 2, 3, 4, 5, 6]);
});

test("gather 1d", async () => {
    const x = tensor([1, 2, 3]);
    const y = x.gather(0, tensor({ data: [2, 1, 0], dtype: "int32" }));
    expect(await y.toArrayAsync()).toEqual([3, 2, 1]);
});

test("numel", async () => {
    const x = tensor([[1, 2, 3], [4, 5, 6]]);
    expect(x.numel()).toEqual(6);
});

test("pow(3) of 31x3 random numbers", async () => {
    const batchSize = 31;
    const pointsArray: number[][] = [];
    for (let batchIndex = 0; batchIndex < batchSize; batchIndex++) {
        pointsArray.push([(Math.random()-0.5)*2.1, (Math.random()-0.5)*2.1, (Math.random()-0.5)*2.1]);
    }
    const points = tensor({data:pointsArray, requiresGrad: true});
    const y = points.pow(3);
    expect(y.shape).toEqual([batchSize, 3]);
    const yArray = await y.toArrayAsync() as number[][];
    for (let b = 0; b < batchSize; b++) {
        for (let i = 0; i < 3; i++) {
            expect(yArray[b][i]).not.toBeNaN();
            expect(yArray[b][i]).toBeCloseTo(pointsArray[b][i] * pointsArray[b][i] * pointsArray[b][i]);
        }
    }
    const loss = y.sum();
    const lossValue = await loss.toArrayAsync() as number;
    expect(lossValue).not.toBeNaN();
    loss.backward();
    expect(points.grad).not.toBeNull();
    const gradArray = await points.grad!.toArrayAsync() as number[][];
    for (let b = 0; b < batchSize; b++) {
        for (let i = 0; i < 3; i++) {
            expect(gradArray[b][i]).not.toBeNaN();
            expect(gradArray[b][i]).toBeCloseTo(3 * pointsArray[b][i] * pointsArray[b][i]);
        }
    }
});

test("pow(2) grad of 1 negative number", async () => {
    const pointsArray: number[] = [-3.14];
    const points = tensor({data:pointsArray, requiresGrad: true});
    const y = points.pow(2);
    const yArray = await y.toArrayAsync() as number[][];
    expect(yArray[0]).not.toBeNaN();
    expect(yArray[0]).toBeCloseTo(pointsArray[0] * pointsArray[0]);
    const loss = y.abs();
    const lossValue = await loss.toArrayAsync() as number;
    expect(lossValue).not.toBeNaN();
    loss.backward();
    expect(points.grad).not.toBeNull();
    expect(y.grad).not.toBeNull();
    const gradArray = await points.grad!.toArrayAsync() as number[][];
    expect(gradArray[0]).not.toBeNaN();
    expect(gradArray[0]).toBeCloseTo(-6.2800);
});

test("pow(3) grad of 1 negative number", async () => {
    const pointsArray: number[] = [-3.14];
    const points = tensor({data:pointsArray, requiresGrad: true});
    const y = points.pow(3);
    const yArray = await y.toArrayAsync() as number[][];
    expect(yArray[0]).not.toBeNaN();
    expect(yArray[0]).toBeCloseTo(pointsArray[0] * pointsArray[0] * pointsArray[0]);
    const loss = y.abs();
    const lossValue = await loss.toArrayAsync() as number;
    expect(lossValue).not.toBeNaN();
    loss.backward();
    expect(points.grad).not.toBeNull();
    expect(y.grad).not.toBeNull();
    const gradArray = await points.grad!.toArrayAsync() as number[][];
    expect(gradArray[0]).not.toBeNaN();
    expect(gradArray[0]).toBeCloseTo(-29.5788);
});

test("pow(2.5) grad of 1 positive number", async () => {
    const pointsArray: number[] = [3.14];
    const points = tensor({data:pointsArray, requiresGrad: true});
    const y = points.pow(2.5);
    const yArray = await y.toArrayAsync() as number[][];
    expect(yArray[0]).not.toBeNaN();
    expect(yArray[0]).toBeCloseTo(Math.pow(pointsArray[0], 2.5));
    const loss = y.abs();
    const lossValue = await loss.toArrayAsync() as number;
    expect(lossValue).not.toBeNaN();
    loss.backward();
    expect(points.grad).not.toBeNull();
    expect(y.grad).not.toBeNull();
    const gradArray = await points.grad!.toArrayAsync() as number[][];
    expect(gradArray[0]).not.toBeNaN();
    expect(gradArray[0]).toBeCloseTo(13.9102);
});

test("reshape [2, 3] to [3, 2]", async () => {
    const a = tensor([[25.0, -102.0, -1.0], [7.0, -95.0, -38.0]]);
    expect(a.shape).toEqual([2, 3]);
    expect(a.strides).toEqual([3, 1]);
    const c = a.reshape([3, 2]);
    expect(c.shape).toEqual([3, 2]);
    expect(c.strides).toEqual([2, 1]);
    expect(await c.toArrayAsync()).toEqual([[25.0, -102.0], [-1.0, 7.0], [-95.0, -38.0]]);
});

test("reshape [2, 3] as [3, 2]", async () => {
    const a = tensor([[25.0, -102.0, -1.0], [7.0, -95.0, -38.0]]);
    expect(a.shape).toEqual([2, 3]);
    expect(a.strides).toEqual([3, 1]);
    const c = a.reshapeAs(ones([3, 2]));
    expect(c.shape).toEqual([3, 2]);
    expect(c.strides).toEqual([2, 1]);
    expect(await c.toArrayAsync()).toEqual([[25.0, -102.0], [-1.0, 7.0], [-95.0, -38.0]]);
});

test("squeeze [] dim ", async () => {
    const a = tensor([]);
    expect(a.shape).toEqual([0]);
    const c = a.squeeze();
    expect(c.shape).toEqual([0]);
    expect(c.strides).toEqual([1]);
    expect(await c.toArrayAsync()).toEqual([]);
});
test("squeeze [] dim 0", async () => {
    const a = tensor([]);
    expect(a.shape).toEqual([0]);
    const c = a.squeeze(0);
    expect(c.shape).toEqual([0]);
    expect(c.strides).toEqual([1]);
    expect(await c.toArrayAsync()).toEqual([]);
});
test("squeeze [] dim 1", async () => {
    const a = ones([]);
    expect(() => a.squeeze(1)).toThrow('Dimension out of range (expected to be in range of [-1, 0], but got 1)');
});
test("squeeze [1] dim ", async () => {
    const a = tensor([-220.0]);
    expect(a.shape).toEqual([1]);
    const c = a.squeeze();
    expect(c.shape).toEqual([]);
    expect(c.strides).toEqual([]);
    expect(await c.toArrayAsync()).toEqual(-220.0);
});
test("squeeze [1] dim 0", async () => {
    const a = tensor([-62.0]);
    expect(a.shape).toEqual([1]);
    const c = a.squeeze(0);
    expect(c.shape).toEqual([]);
    expect(c.strides).toEqual([]);
    expect(await c.toArrayAsync()).toEqual(-62.0);
});
test("squeeze [1] dim 1", async () => {
    const a = ones([1]);
    expect(() => a.squeeze(1)).toThrow('Dimension out of range (expected to be in range of [-1, 0], but got 1)');
});
test("squeeze [2] dim ", async () => {
    const a = tensor([117.0, 131.0]);
    expect(a.shape).toEqual([2]);
    const c = a.squeeze();
    expect(c.shape).toEqual([2]);
    expect(c.strides).toEqual([1]);
    expect(await c.toArrayAsync()).toEqual([117.0, 131.0]);
});
test("squeeze [2] dim 0", async () => {
    const a = tensor([-164.0, -24.0]);
    expect(a.shape).toEqual([2]);
    const c = a.squeeze(0);
    expect(c.shape).toEqual([2]);
    expect(c.strides).toEqual([1]);
    expect(await c.toArrayAsync()).toEqual([-164.0, -24.0]);
});
test("squeeze [2] dim 1", async () => {
    const a = ones([2]);
    expect(() => a.squeeze(1)).toThrow('Dimension out of range (expected to be in range of [-1, 0], but got 1)');
});
test("squeeze [1, 1] dim ", async () => {
    const a = tensor([[59.0]]);
    expect(a.shape).toEqual([1, 1]);
    const c = a.squeeze();
    expect(c.shape).toEqual([]);
    expect(c.strides).toEqual([]);
    expect(await c.toArrayAsync()).toEqual(59.0);
});
test("squeeze [1, 1] dim 1", async () => {
    const a = tensor([[-84.0]]);
    expect(a.shape).toEqual([1, 1]);
    const c = a.squeeze(1);
    expect(c.shape).toEqual([1]);
    expect(c.strides).toEqual([1]);
    expect(await c.toArrayAsync()).toEqual([-84.0]);
});
test("squeeze [2, 1] dim ", async () => {
    const a = tensor([[-170.0], [62.0]]);
    expect(a.shape).toEqual([2, 1]);
    const c = a.squeeze();
    expect(c.shape).toEqual([2]);
    expect(c.strides).toEqual([1]);
    expect(await c.toArrayAsync()).toEqual([-170.0, 62.0]);
});
test("squeeze [2, 1] dim 1", async () => {
    const a = tensor([[52.0], [-157.0]]);
    expect(a.shape).toEqual([2, 1]);
    const c = a.squeeze(1);
    expect(c.shape).toEqual([2]);
    expect(c.strides).toEqual([1]);
    expect(await c.toArrayAsync()).toEqual([52.0, -157.0]);
});
test("squeeze [1, 2] dim ", async () => {
    const a = tensor([[97.0, -42.0]]);
    expect(a.shape).toEqual([1, 2]);
    const c = a.squeeze();
    expect(c.shape).toEqual([2]);
    expect(c.strides).toEqual([1]);
    expect(await c.toArrayAsync()).toEqual([97.0, -42.0]);
});
test("squeeze [2, 3, 5] dim ", async () => {
    const a = tensor([[[-71.0, -72.0, -6.0, 49.0, -8.0], [-13.0, 37.0, 132.0, 51.0, 24.0], [-125.0, 56.0, 1.0, -6.0, 31.0]], [[-92.0, 28.0, -110.0, 95.0, 156.0], [-171.0, 18.0, -148.0, -15.0, -166.0], [-90.0, -117.0, 134.0, 139.0, -161.0]]]);
    expect(a.shape).toEqual([2, 3, 5]);
    const c = a.squeeze();
    expect(c.shape).toEqual([2, 3, 5]);
    expect(c.strides).toEqual([15, 5, 1]);
    expect(await c.toArrayAsync()).toEqual([[[-71.0, -72.0, -6.0, 49.0, -8.0], [-13.0, 37.0, 132.0, 51.0, 24.0], [-125.0, 56.0, 1.0, -6.0, 31.0]], [[-92.0, 28.0, -110.0, 95.0, 156.0], [-171.0, 18.0, -148.0, -15.0, -166.0], [-90.0, -117.0, 134.0, 139.0, -161.0]]]);
});
test("squeeze [2, 3, 5] dim 1", async () => {
    const a = tensor([[[193.0, 28.0, -84.0, -94.0, 23.0], [141.0, -6.0, -29.0, 30.0, 64.0], [-17.0, 82.0, -154.0, -73.0, 84.0]], [[-50.0, -86.0, -155.0, -77.0, -133.0], [51.0, 171.0, 4.0, 92.0, -24.0], [51.0, -80.0, 27.0, -39.0, -76.0]]]);
    expect(a.shape).toEqual([2, 3, 5]);
    const c = a.squeeze(1);
    expect(c.shape).toEqual([2, 3, 5]);
    expect(c.strides).toEqual([15, 5, 1]);
    expect(await c.toArrayAsync()).toEqual([[[193.0, 28.0, -84.0, -94.0, 23.0], [141.0, -6.0, -29.0, 30.0, 64.0], [-17.0, 82.0, -154.0, -73.0, 84.0]], [[-50.0, -86.0, -155.0, -77.0, -133.0], [51.0, 171.0, 4.0, 92.0, -24.0], [51.0, -80.0, 27.0, -39.0, -76.0]]]);
});
test("squeeze [2, 3, 5] dim 3", async () => {
    const a = ones([2, 3, 5]);
    expect(() => a.squeeze(3)).toThrow('Dimension out of range (expected to be in range of [-3, 2], but got 3)');
});
test("squeeze [2, 3, 5] dim -2", async () => {
    const a = tensor([[[40.0, -19.0, -112.0, 167.0, 16.0], [151.0, 17.0, 78.0, 14.0, -90.0], [56.0, 154.0, 171.0, 40.0, -65.0]], [[-168.0, 64.0, -74.0, -144.0, 69.0], [78.0, -153.0, -13.0, -263.0, 108.0], [80.0, -124.0, -9.0, -189.0, -125.0]]]);
    expect(a.shape).toEqual([2, 3, 5]);
    const c = a.squeeze(-2);
    expect(c.shape).toEqual([2, 3, 5]);
    expect(c.strides).toEqual([15, 5, 1]);
    expect(await c.toArrayAsync()).toEqual([[[40.0, -19.0, -112.0, 167.0, 16.0], [151.0, 17.0, 78.0, 14.0, -90.0], [56.0, 154.0, 171.0, 40.0, -65.0]], [[-168.0, 64.0, -74.0, -144.0, 69.0], [78.0, -153.0, -13.0, -263.0, 108.0], [80.0, -124.0, -9.0, -189.0, -125.0]]]);
});
test("squeeze [2, 1, 2, 1, 2] dim ", async () => {
    const a = tensor([[[[[-47.0, 76.0]], [[74.0, -63.0]]]], [[[[-69.0, -139.0]], [[56.0, 39.0]]]]]);
    expect(a.shape).toEqual([2, 1, 2, 1, 2]);
    const c = a.squeeze();
    expect(c.shape).toEqual([2, 2, 2]);
    expect(c.strides).toEqual([4, 2, 1]);
    expect(await c.toArrayAsync()).toEqual([[[-47.0, 76.0], [74.0, -63.0]], [[-69.0, -139.0], [56.0, 39.0]]]);
});
test("squeeze [2, 1, 2, 1, 2] dim 0", async () => {
    const a = tensor([[[[[-15.0, -52.0]], [[23.0, 104.0]]]], [[[[-56.0, -194.0]], [[34.0, 91.0]]]]]);
    expect(a.shape).toEqual([2, 1, 2, 1, 2]);
    const c = a.squeeze(0);
    expect(c.shape).toEqual([2, 1, 2, 1, 2]);
    expect(c.strides).toEqual([4, 4, 2, 2, 1]);
    expect(await c.toArrayAsync()).toEqual([[[[[-15.0, -52.0]], [[23.0, 104.0]]]], [[[[-56.0, -194.0]], [[34.0, 91.0]]]]]);
});
test("squeeze [2, 1, 2, 1, 2] dim 1", async () => {
    const a = tensor([[[[[0.0, 71.0]], [[86.0, 18.0]]]], [[[[-145.0, -26.0]], [[161.0, -40.0]]]]]);
    expect(a.shape).toEqual([2, 1, 2, 1, 2]);
    const c = a.squeeze(1);
    expect(c.shape).toEqual([2, 2, 1, 2]);
    expect(c.strides).toEqual([4, 2, 2, 1]);
    expect(await c.toArrayAsync()).toEqual([[[[0.0, 71.0]], [[86.0, 18.0]]], [[[-145.0, -26.0]], [[161.0, -40.0]]]]);
});
test("squeeze [2, 1, 2, 1, 2] dim (1, 2, 3)", async () => {
    const a = tensor([[[[[57.0, 33.0]], [[64.0, 69.0]]]], [[[[113.0, 122.0]], [[83.0, -97.0]]]]]);
    expect(a.shape).toEqual([2, 1, 2, 1, 2]);
    const c = a.squeeze([1, 2, 3]);
    expect(c.shape).toEqual([2, 2, 2]);
    expect(c.strides).toEqual([4, 2, 1]);
    expect(await c.toArrayAsync()).toEqual([[[57.0, 33.0], [64.0, 69.0]], [[113.0, 122.0], [83.0, -97.0]]]);
});

test("unsqueeze [] dim 0", async () => {
    const a = tensor([]);
    expect(a.shape).toEqual([0]);
    const c = a.unsqueeze(0);
    expect(c.shape).toEqual([1, 0]);
    expect(c.strides).toEqual([0, 1]);
    expect(await c.toArrayAsync()).toEqual([[]]);
});
test("unsqueeze [] dim 1", async () => {
    const a = tensor([]);
    expect(a.shape).toEqual([0]);
    const c = a.unsqueeze(1);
    expect(c.shape).toEqual([0, 1]);
    expect(c.strides).toEqual([1, 1]);
    expect(await c.toArrayAsync()).toEqual([]);
});
test("unsqueeze [] dim -2", async () => {
    const a = tensor([]);
    expect(a.shape).toEqual([0]);
    const c = a.unsqueeze(-2);
    expect(c.shape).toEqual([1, 0]);
    expect(c.strides).toEqual([0, 1]);
    expect(await c.toArrayAsync()).toEqual([[]]);
});
test("unsqueeze [] dim -3", async () => {
    const a = ones([]);
    expect(() => a.unsqueeze(-3)).toThrow('Dimension out of range (expected to be in range of [-2, 1], but got -3)');
});
test("unsqueeze [1] dim 0", async () => {
    const a = tensor([-38.0]);
    expect(a.shape).toEqual([1]);
    const c = a.unsqueeze(0);
    expect(c.shape).toEqual([1, 1]);
    expect(c.strides).toEqual([1, 1]);
    expect(await c.toArrayAsync()).toEqual([[-38.0]]);
});
test("unsqueeze [1] dim 1", async () => {
    const a = tensor([-28.0]);
    expect(a.shape).toEqual([1]);
    const c = a.unsqueeze(1);
    expect(c.shape).toEqual([1, 1]);
    expect(c.strides).toEqual([1, 1]);
    expect(await c.toArrayAsync()).toEqual([[-28.0]]);
});
test("unsqueeze [2] dim 0", async () => {
    const a = tensor([23.0, -53.0]);
    expect(a.shape).toEqual([2]);
    const c = a.unsqueeze(0);
    expect(c.shape).toEqual([1, 2]);
    expect(c.strides).toEqual([2, 1]);
    expect(await c.toArrayAsync()).toEqual([[23.0, -53.0]]);
});
test("unsqueeze [2] dim 1", async () => {
    const a = tensor([-11.0, -33.0]);
    expect(a.shape).toEqual([2]);
    const c = a.unsqueeze(1);
    expect(c.shape).toEqual([2, 1]);
    expect(c.strides).toEqual([1, 1]);
    expect(await c.toArrayAsync()).toEqual([[-11.0], [-33.0]]);
});
test("unsqueeze [2] dim -2", async () => {
    const a = tensor([113.0, 99.0]);
    expect(a.shape).toEqual([2]);
    const c = a.unsqueeze(-2);
    expect(c.shape).toEqual([1, 2]);
    expect(c.strides).toEqual([2, 1]);
    expect(await c.toArrayAsync()).toEqual([[113.0, 99.0]]);
});
test("unsqueeze [2] dim -3", async () => {
    const a = ones([2]);
    expect(() => a.unsqueeze(-3)).toThrow('Dimension out of range (expected to be in range of [-2, 1], but got -3)');
});
test("unsqueeze [1, 1] dim 0", async () => {
    const a = tensor([[-2.0]]);
    expect(a.shape).toEqual([1, 1]);
    const c = a.unsqueeze(0);
    expect(c.shape).toEqual([1, 1, 1]);
    expect(c.strides).toEqual([1, 1, 1]);
    expect(await c.toArrayAsync()).toEqual([[[-2.0]]]);
});
test("unsqueeze [1, 1] dim 1", async () => {
    const a = tensor([[-133.0]]);
    expect(a.shape).toEqual([1, 1]);
    const c = a.unsqueeze(1);
    expect(c.shape).toEqual([1, 1, 1]);
    expect(c.strides).toEqual([1, 1, 1]);
    expect(await c.toArrayAsync()).toEqual([[[-133.0]]]);
});
test("unsqueeze [2, 1]", async () => {
    const a = tensor([[-116.0], [-163.0]]);
    expect(a.shape).toEqual([2, 1]);
    const c = a.unsqueeze();
    expect(c.shape).toEqual([1, 2, 1]);
    expect(c.strides).toEqual([2, 1, 1]);
    expect(await c.toArrayAsync()).toEqual([[[-116.0], [-163.0]]]);
});
test("unsqueeze [2, 1] dim 0", async () => {
    const a = tensor([[-116.0], [-163.0]]);
    expect(a.shape).toEqual([2, 1]);
    const c = a.unsqueeze(0);
    expect(c.shape).toEqual([1, 2, 1]);
    expect(c.strides).toEqual([2, 1, 1]);
    expect(await c.toArrayAsync()).toEqual([[[-116.0], [-163.0]]]);
});
test("unsqueeze [2, 1] dim 1", async () => {
    const a = tensor([[-117.0], [-104.0]]);
    expect(a.shape).toEqual([2, 1]);
    const c = a.unsqueeze(1);
    expect(c.shape).toEqual([2, 1, 1]);
    expect(c.strides).toEqual([1, 1, 1]);
    expect(await c.toArrayAsync()).toEqual([[[-117.0]], [[-104.0]]]);
});
test("unsqueeze [1, 2] dim 0", async () => {
    const a = tensor([[-36.0, 169.0]]);
    expect(a.shape).toEqual([1, 2]);
    const c = a.unsqueeze(0);
    expect(c.shape).toEqual([1, 1, 2]);
    expect(c.strides).toEqual([2, 2, 1]);
    expect(await c.toArrayAsync()).toEqual([[[-36.0, 169.0]]]);
});
test("unsqueeze [1, 2] dim 1", async () => {
    const a = tensor([[116.0, -113.0]]);
    expect(a.shape).toEqual([1, 2]);
    const c = a.unsqueeze(1);
    expect(c.shape).toEqual([1, 1, 2]);
    expect(c.strides).toEqual([2, 2, 1]);
    expect(await c.toArrayAsync()).toEqual([[[116.0, -113.0]]]);
});
test("unsqueeze [1, 2] dim -4", async () => {
    const a = ones([1, 2]);
    expect(() => a.unsqueeze(-4)).toThrow('Dimension out of range (expected to be in range of [-3, 2], but got -4)');
});
test("unsqueeze [2, 3, 5] dim 0", async () => {
    const a = tensor([[[130.0, -25.0, -68.0, -70.0, -72.0], [-22.0, -167.0, 14.0, 9.0, -148.0], [12.0, -54.0, -48.0, -70.0, -85.0]], [[-88.0, 9.0, 151.0, -38.0, 24.0], [-93.0, 52.0, -226.0, 82.0, -4.0], [39.0, -97.0, -51.0, 84.0, -10.0]]]);
    expect(a.shape).toEqual([2, 3, 5]);
    const c = a.unsqueeze(0);
    expect(c.shape).toEqual([1, 2, 3, 5]);
    expect(c.strides).toEqual([30, 15, 5, 1]);
    expect(await c.toArrayAsync()).toEqual([[[[130.0, -25.0, -68.0, -70.0, -72.0], [-22.0, -167.0, 14.0, 9.0, -148.0], [12.0, -54.0, -48.0, -70.0, -85.0]], [[-88.0, 9.0, 151.0, -38.0, 24.0], [-93.0, 52.0, -226.0, 82.0, -4.0], [39.0, -97.0, -51.0, 84.0, -10.0]]]]);
});
test("unsqueeze [2, 3, 5] dim 3", async () => {
    const a = tensor([[[-92.0, 48.0, -18.0, -133.0, -36.0], [-36.0, -30.0, -85.0, 112.0, 76.0], [27.0, 2.0, -12.0, 67.0, -187.0]], [[-23.0, 64.0, 254.0, 88.0, 73.0], [-198.0, -90.0, 144.0, 66.0, 131.0], [-155.0, 103.0, 22.0, 41.0, -1.0]]]);
    expect(a.shape).toEqual([2, 3, 5]);
    const c = a.unsqueeze(3);
    expect(c.shape).toEqual([2, 3, 5, 1]);
    expect(c.strides).toEqual([15, 5, 1, 1]);
    expect(await c.toArrayAsync()).toEqual([[[[-92.0], [48.0], [-18.0], [-133.0], [-36.0]], [[-36.0], [-30.0], [-85.0], [112.0], [76.0]], [[27.0], [2.0], [-12.0], [67.0], [-187.0]]], [[[-23.0], [64.0], [254.0], [88.0], [73.0]], [[-198.0], [-90.0], [144.0], [66.0], [131.0]], [[-155.0], [103.0], [22.0], [41.0], [-1.0]]]]);
});
test("unsqueeze [2, 3, 5] dim -2", async () => {
    const a = tensor([[[-40.0, 4.0, -87.0, -51.0, -27.0], [136.0, 169.0, -33.0, 107.0, -56.0], [255.0, -123.0, -58.0, 47.0, 116.0]], [[-12.0, 207.0, -30.0, -138.0, -110.0], [-132.0, -48.0, -157.0, -164.0, -41.0], [-4.0, 31.0, 177.0, 23.0, 1.0]]]);
    expect(a.shape).toEqual([2, 3, 5]);
    const c = a.unsqueeze(-2);
    expect(c.shape).toEqual([2, 3, 1, 5]);
    expect(c.strides).toEqual([15, 5, 5, 1]);
    expect(await c.toArrayAsync()).toEqual([[[[-40.0, 4.0, -87.0, -51.0, -27.0]], [[136.0, 169.0, -33.0, 107.0, -56.0]], [[255.0, -123.0, -58.0, 47.0, 116.0]]], [[[-12.0, 207.0, -30.0, -138.0, -110.0]], [[-132.0, -48.0, -157.0, -164.0, -41.0]], [[-4.0, 31.0, 177.0, 23.0, 1.0]]]]);
});
test("unsqueeze [2, 3, 5] dim -5", async () => {
    const a = ones([2, 3, 5]);
    expect(() => a.unsqueeze(-5)).toThrow('Dimension out of range (expected to be in range of [-4, 3], but got -5)');
});
test("unsqueeze [2, 1, 2, 1, 2] dim 0", async () => {
    const a = tensor([[[[[-33.0, -202.0]], [[-18.0, 143.0]]]], [[[[-92.0, 0.0]], [[-25.0, 40.0]]]]]);
    expect(a.shape).toEqual([2, 1, 2, 1, 2]);
    const c = a.unsqueeze(0);
    expect(c.shape).toEqual([1, 2, 1, 2, 1, 2]);
    expect(c.strides).toEqual([8, 4, 4, 2, 2, 1]);
    expect(await c.toArrayAsync()).toEqual([[[[[[-33.0, -202.0]], [[-18.0, 143.0]]]], [[[[-92.0, 0.0]], [[-25.0, 40.0]]]]]]);
});
test("unsqueeze [2, 1, 2, 1, 2] dim 1", async () => {
    const a = tensor([[[[[59.0, 89.0]], [[-48.0, -94.0]]]], [[[[-12.0, 132.0]], [[127.0, 3.0]]]]]);
    expect(a.shape).toEqual([2, 1, 2, 1, 2]);
    const c = a.unsqueeze(1);
    expect(c.shape).toEqual([2, 1, 1, 2, 1, 2]);
    expect(c.strides).toEqual([4, 4, 4, 2, 2, 1]);
    expect(await c.toArrayAsync()).toEqual([[[[[[59.0, 89.0]], [[-48.0, -94.0]]]]], [[[[[-12.0, 132.0]], [[127.0, 3.0]]]]]]);
});

// test("view [] to []", async () => {
//     const a = ones([]);
//     expect(() => a.view([])).toThrow("shape '[]' is invalid for input of size 0");
// });
// test("view [] to [1]", async () => {
//     const a = ones([]);
//     expect(() => a.view([1])).toThrow("shape '[1]' is invalid for input of size 0");
// });
test("view [] to [1, 0]", async () => {
    const a = tensor([]);
    expect(a.shape).toEqual([0]);
    const c = a.view([1, 0]);
    expect(c.shape).toEqual([1, 0]);
    expect(c.strides).toEqual([1, 1]);
    expect(await c.toArrayAsync()).toEqual([[]]);
});
// test("view [] to [1, 1]", async () => {
//     const a = ones([]);
//     expect(() => a.view([1, 1])).toThrow("shape '[1, 1]' is invalid for input of size 0");
// });
test("view [1] to []", async () => {
    const a = tensor([34.0]);
    expect(a.shape).toEqual([1]);
    const c = a.view([]);
    expect(c.shape).toEqual([]);
    expect(await c.toArrayAsync()).toEqual(34.0);
});
test("view [2] to []", async () => {
    const a = ones([2]);
    expect(() => a.view([])).toThrow("shape '[]' is invalid for input of size 2");
});
test("view [1] to [1]", async () => {
    const a = tensor([-116.0]);
    expect(a.shape).toEqual([1]);
    const c = a.view([1]);
    expect(c.shape).toEqual([1]);
    expect(await c.toArrayAsync()).toEqual([-116.0]);
});
test("view [2] to [-1]", async () => {
    const a = tensor([-50.0, 82.0]);
    expect(a.shape).toEqual([2]);
    const c = a.view([-1]);
    expect(c.shape).toEqual([2]);
    expect(await c.toArrayAsync()).toEqual([-50.0, 82.0]);
});
test("view [1, 1] to []", async () => {
    const a = tensor([[120.0]]);
    expect(a.shape).toEqual([1, 1]);
    const c = a.view([]);
    expect(c.shape).toEqual([]);
    expect(await c.toArrayAsync()).toEqual(120.0);
});
test("view [2, 3] to [2, -1]", async () => {
    const a = tensor([[112.0, -103.0, -218.0], [-80.0, -32.0, 237.0]]);
    expect(a.shape).toEqual([2, 3]);
    const c = a.view([2, -1]);
    expect(c.shape).toEqual([2, 3]);
    expect(await c.toArrayAsync()).toEqual([[112.0, -103.0, -218.0], [-80.0, -32.0, 237.0]]);
});
test("view [2, 3] to [-1, 3]", async () => {
    const a = tensor([[-138.0, 103.0, 58.0], [-182.0, 64.0, 8.0]]);
    expect(a.shape).toEqual([2, 3]);
    const c = a.view([-1, 3]);
    expect(c.shape).toEqual([2, 3]);
    expect(await c.toArrayAsync()).toEqual([[-138.0, 103.0, 58.0], [-182.0, 64.0, 8.0]]);
});
test("view [2, 3] to [3, 2]", async () => {
    const a = tensor([[25.0, -102.0, -1.0], [7.0, -95.0, -38.0]]);
    expect(a.shape).toEqual([2, 3]);
    expect(a.strides).toEqual([3, 1]);
    const c = a.view([3, 2]);
    expect(c.shape).toEqual([3, 2]);
    expect(c.strides).toEqual([2, 1]);
    expect(await c.toArrayAsync()).toEqual([[25.0, -102.0], [-1.0, 7.0], [-95.0, -38.0]]);
});
test("view [2, 15] to [3, -1]", async () => {
    const a = tensor([[120.0, -202.0, 12.0, -39.0, 81.0, 92.0, 247.0, -497.0, -37.0, -130.0, 126.0, -178.0, 20.0, 32.0, 118.0], [4.0, -92.0, -18.0, 115.0, 33.0, 94.0, -136.0, -5.0, 18.0, 96.0, 29.0, 146.0, -42.0, 20.0, 109.0]]);
    expect(a.shape).toEqual([2, 15]);
    expect(a.strides).toEqual([15, 1]);
    const c = a.view([3, -1]);
    expect(c.shape).toEqual([3, 10]);
    expect(c.strides).toEqual([10, 1]);
    expect(await c.toArrayAsync()).toEqual([[120.0, -202.0, 12.0, -39.0, 81.0, 92.0, 247.0, -497.0, -37.0, -130.0], [126.0, -178.0, 20.0, 32.0, 118.0, 4.0, -92.0, -18.0, 115.0, 33.0], [94.0, -136.0, -5.0, 18.0, 96.0, 29.0, 146.0, -42.0, 20.0, 109.0]]);
});
test("view [2, 15] to [4, -1]", async () => {
    const a = ones([2, 15]);
    expect(() => a.view([4, -1])).toThrow("shape '[4,-1]' is invalid for input of size 30");
});
test("view [2, 15] to [1, 15, 2]", async () => {
    const a = tensor([[-77.0, 14.0, 17.0, 84.0, -21.0, 54.0, -97.0, 126.0, -63.0, 129.0, 17.0, 46.0, 16.0, 215.0, -83.0], [144.0, -88.0, 114.0, 130.0, 34.0, -32.0, 92.0, -1.0, -60.0, -59.0, 10.0, 170.0, -137.0, 4.0, -138.0]]);
    expect(a.shape).toEqual([2, 15]);
    expect(a.strides).toEqual([15, 1]);
    const c = a.view([1, 15, 2]);
    expect(c.shape).toEqual([1, 15, 2]);
    expect(c.strides).toEqual([30, 2, 1]);
    expect(await c.toArrayAsync()).toEqual([[[-77.0, 14.0], [17.0, 84.0], [-21.0, 54.0], [-97.0, 126.0], [-63.0, 129.0], [17.0, 46.0], [16.0, 215.0], [-83.0, 144.0], [-88.0, 114.0], [130.0, 34.0], [-32.0, 92.0], [-1.0, -60.0], [-59.0, 10.0], [170.0, -137.0], [4.0, -138.0]]]);
});
test("view [2, 3] to [1, 1, 3, 1, 2, 1, 1]", async () => {
    const a = tensor([[135.0, -38.0, 56.0], [28.0, 17.0, 96.0]]);
    expect(a.shape).toEqual([2, 3]);
    expect(a.strides).toEqual([3, 1]);
    const c = a.view([1, 1, 3, 1, 2, 1, 1]);
    expect(c.shape).toEqual([1, 1, 3, 1, 2, 1, 1]);
    expect(c.strides).toEqual([6, 6, 2, 2, 1, 1, 1]);
    expect(await c.toArrayAsync()).toEqual([[[[[[[135.0]], [[-38.0]]]], [[[[56.0]], [[28.0]]]], [[[[17.0]], [[96.0]]]]]]]);
});
test("view [2, 3] as [3, 2]", async () => {
    const a = tensor([[25.0, -102.0, -1.0], [7.0, -95.0, -38.0]]);
    expect(a.shape).toEqual([2, 3]);
    expect(a.strides).toEqual([3, 1]);
    const c = a.viewAs(ones([3, 2]));
    expect(c.shape).toEqual([3, 2]);
    expect(c.strides).toEqual([2, 1]);
    expect(await c.toArrayAsync()).toEqual([[25.0, -102.0], [-1.0, 7.0], [-95.0, -38.0]]);
});


/** PyTorch float32 outputs and gradients at [-100, -50, -20, 20, 50, 100]. */
const activationStabilityExpected: { [name: string]: [number[], number[]] } = {
    erf: [[-1.0, -1.0, -1.0, 1.0, 1.0, 1.0], [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]],
    gelu: [[-0.0, -0.0, -0.0, 20.0, 50.0, 100.0], [0.0, 0.0, 0.0, 1.0, 1.0, 1.0]],
    geluTanh: [[-0.0, -0.0, -0.0, 20.0, 50.0, 100.0], [0.0, 0.0, 0.0, 1.0, 1.0, 1.0]],
    quickGelu: [[-0.0, -5.50186888e-36, -3.29340708e-14, 20.0, 50.0, 100.0], [0.0, -9.25414313e-36, -5.44070844e-14, 1.0, 1.0, 1.0]],
    mish: [[-3.78350585e-42, -9.64374979e-21, -4.12230747e-08, 20.0, 50.0, 100.0], [3.78350585e-44, -9.45087454e-21, -3.91619217e-08, 1.0, 1.0, 1.0]],
    relu6: [[0.0, 0.0, 0.0, 6.0, 6.0, 6.0], [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]],
    hardsigmoid: [[0.0, 0.0, 0.0, 1.0, 1.0, 1.0], [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]],
    hardswish: [[-0.0, -0.0, -0.0, 20.0, 50.0, 100.0], [0.0, 0.0, 0.0, 1.0, 1.0, 1.0]],
    selu: [[-1.75809932, -1.75809932, -1.75809932, 21.0140209, 52.5350494, 105.070099], [6.58610278e-44, 3.39093387e-22, 3.62371289e-09, 1.05070102, 1.05070102, 1.05070102]],
    logsigmoid: [[-100.0, -50.0, -20.0, -2.06115369e-09, -1.92874989e-22, -3.9236357e-44], [1.0, 1.0, 1.0, 2.06115369e-09, 1.92874989e-22, 3.78350585e-44]],
};

for (const [name, [expectedOutput, expectedGrad]] of Object.entries(activationStabilityExpected)) {
    test(`${name} is finite and matches PyTorch at |x| up to 100`, async () => {
        const input = tensor({ data: [-100, -50, -20, 20, 50, 100], requiresGrad: true });
        const output = (opgen as any)[name](input) as Tensor;
        output.sum().backward();
        const actual: [number[], number[]] = [
            (await output.toArrayAsync()) as number[],
            (await input.grad!.toArrayAsync()) as number[],
        ];
        for (const [values, expected] of [[actual[0], expectedOutput], [actual[1], expectedGrad]]) {
            for (let i = 0; i < expected.length; i++) {
                expect(Number.isFinite(values[i])).toBe(true);
                expect(Math.abs(values[i] - expected[i])).toBeLessThanOrEqual(1e-6 * Math.max(1, Math.abs(expected[i])));
            }
        }
    });
}

// Index-family ops and view helpers. A throwaway PyTorch script built the
// same inputs from the formulas below and recorded every output and the
// gradients of `sum(output * caseWeights)`; results of more than 48
// elements are compared through their sum and a weighted sum.

type ViewStep =
    | ["t"]
    | ["transpose", number, number]
    | ["permute", number[]]
    | ["narrow", number, number, number]
    | ["slice", number, number, number, number]
    | ["expand", number[]];
type Expected = number[] | { sum: number; weighted: number };
interface IndexCase {
    name: string;
    op: string;
    args: any[];
    shape: number[];
    out: Expected;
    grads?: (Expected | null)[];
}

function caseValues(n: number): number[] {
    return Array.from({ length: n }, (_, i) => (((i * 37) % 101) - 50) / 8);
}

function caseWeights(n: number): number[] {
    return Array.from({ length: n }, (_, i) => ((i * 53) % 97) / 16 - 3);
}

function checksumWeights(n: number): number[] {
    return Array.from({ length: n }, (_, i) => ((i * 37) % 101) / 101 + 0.5);
}

function flatValues(data: any): number[] {
    return Array.isArray(data) ? data.flatMap(flatValues) : [data];
}

function applySteps(t: Tensor, steps: ViewStep[] = []): Tensor {
    for (const step of steps) {
        switch (step[0]) {
            case "t": t = t.t(); break;
            case "transpose": t = t.transpose(step[1], step[2]); break;
            case "permute": t = t.permute(step[1]); break;
            case "narrow": t = t.narrow(step[1], step[2], step[3]); break;
            case "slice": t = t.slice(step[1], step[2], step[3], step[4]); break;
            case "expand": t = t.expand(step[1]); break;
        }
    }
    return t;
}

function buildArg(arg: any, leaves: (Tensor | null)[]): any {
    if (arg !== null && typeof arg === "object" && "f" in arg) {
        const n = arg.f.reduce((a: number, b: number) => a * b, 1);
        const leaf = tensor({ data: caseValues(n), requiresGrad: !!arg.grad });
        leaves.push(arg.grad ? leaf : null);
        return applySteps(leaf.reshape(arg.f), arg.view);
    }
    if (arg !== null && typeof arg === "object" && "i" in arg) {
        const n = arg.i.reduce((a: number, b: number) => a * b, 1);
        const data = Array.from({ length: n }, (_, j) => (j * arg.mul + arg.add) % arg.mod);
        return applySteps(tensor({ data, dtype: "int32" }).reshape(arg.i), arg.view);
    }
    return arg;
}

const caseOps: { [op: string]: (...args: any[]) => Tensor } = {
    gather: (x, d, i) => x.gather(d, i),
    indexSelect: (x, d, i) => x.indexSelect(d, i),
    scatter: (x, d, i, s) => x.scatter(d, i, s),
    scatter_: (x, d, i, s) => x.scatter_(d, i, s),
    scatterAdd: (x, d, i, s) => x.scatterAdd(d, i, s),
    scatterAdd_: (x, d, i, s) => x.scatterAdd_(d, i, s),
    embedding: (i, w, p) => embedding(i, w, p),
    flip: (x, dims) => x.flip(dims),
    roll: (x, s, d) => x.roll(s, d),
    repeat: (x, sizes) => x.repeat(sizes),
    tile: (x, dims) => x.tile(dims),
    repeatInterleave: (x, r, d) => x.repeatInterleave(r, d),
    permute: (x, dims) => x.permute(dims),
    movedim: (x, s, d) => x.movedim(s, d),
    moveaxis: (x, s, d) => x.moveaxis(s, d),
    swapaxes: (x, a, b) => x.swapaxes(a, b),
    swapdims: (x, a, b) => x.swapdims(a, b),
    unflatten: (x, d, s) => x.unflatten(d, s),
    broadcastTo: (x, s) => x.broadcastTo(s),
    contiguous: (x) => x.contiguous(),
};

async function expectMatches(actual: Tensor, expected: Expected): Promise<void> {
    const values = flatValues(await actual.toArrayAsync());
    if (Array.isArray(expected)) {
        expect(values).toHaveLength(expected.length);
        for (let i = 0; i < values.length; i++) {
            const scale = Math.max(1, Math.abs(expected[i]));
            expect(values[i] / scale).toBeCloseTo(expected[i] / scale, 5);
        }
        return;
    }
    const weights = checksumWeights(values.length);
    const sum = values.reduce((a, b) => a + b, 0);
    const weighted = values.reduce((a, v, i) => a + v * weights[i], 0);
    expect(sum / Math.max(1, Math.abs(expected.sum))).toBeCloseTo(expected.sum / Math.max(1, Math.abs(expected.sum)), 4);
    expect(weighted / Math.max(1, Math.abs(expected.weighted))).toBeCloseTo(expected.weighted / Math.max(1, Math.abs(expected.weighted)), 4);
}

const indexCases: IndexCase[] = [
    {"name": "gather 2d dim 1", "op": "gather", "args": [{"f": [3, 4], "grad": true}, 1, {"i": [3, 5], "mod": 4, "mul": 7, "add": 3}], "shape": [3, 5], "out": [-5, 3, -1.625, -6.25, -5, -3.75, 4.25, -0.375, 0.875, -3.75, -2.5, 5.5, -5.875, 2.125, -2.5], "grads": [[0.875, -2.4375, 0.3125, -4.875, 2, -1.3125, 4, -0.75, -2.9375, 0.75, -2.375, 0.375]]},
    {"name": "gather 2d dim 0", "op": "gather", "args": [{"f": [3, 4], "grad": true}, 0, {"i": [5, 4], "mod": 3, "mul": 7, "add": 3}], "shape": [5, 4], "out": [-6.25, 4.25, 2.125, -5, -0.375, -2.5, 3, 0.875, 5.5, -1.625, -3.75, -5.875, -6.25, 4.25, 2.125, -5, -0.375, -2.5, 3, 0.875], "grads": [[-2.625, 2.5625, 0.75, -0.9375, -0.375, -2.0625, -0.1875, 1.3125, -0.75, 0.1875, -1.5, -2.9375]]},
    {"name": "gather negative dim", "op": "gather", "args": [{"f": [3, 4], "grad": true}, -1, {"i": [3, 2], "mod": 4, "mul": 5, "add": 1}], "shape": [3, 2], "out": [-1.625, 3, 0.875, -0.375, -2.5, 2.125], "grads": [[0, -3, 0.3125, 0, 0.875, 0, 0, -2.4375, 0, -1.875, 1.4375, 0]]},
    {"name": "gather rank 1", "op": "gather", "args": [{"f": [7], "grad": true}, 0, {"i": [10], "mod": 7, "mul": 7, "add": 3}], "shape": [10], "out": [-5, -5, -5, -5, -5, -5, -5, -5, -5, -5], "grads": [[0, 0, 0, -2.1875, 0, 0, 0]]},
    {"name": "gather transposed input and index", "op": "gather", "args": [{"f": [4, 3], "view": [["t"]], "grad": true}, 1, {"i": [5, 3], "mod": 4, "mul": 7, "add": 3, "view": [["t"]]}], "shape": [3, 5], "out": [-2.5, -6.25, -5, -3.75, -2.5, 0.875, 2.125, -1.625, -0.375, 0.875, 4.25, 5.5, -5.875, 3, 4.25], "grads": [[0.3125, 2, -2.375, -2.4375, -0.75, 0.75, 0.875, 4, -2.9375, -4.875, -1.3125, 0.375]]},
    {"name": "gather expanded input", "op": "gather", "args": [{"f": [1, 5], "view": [["expand", [4, 5]]], "grad": true}, 1, {"i": [4, 3], "mod": 5, "mul": 7, "add": 3}], "shape": [4, 3], "out": [-5, -6.25, 3, -0.375, -1.625, -5, -6.25, 3, -0.375, -1.625, -5, -6.25], "grads": [[-3.9375, 0.6875, -0.4375, -1.75, 0.125]]},
    {"name": "gather expanded index", "op": "gather", "args": [{"f": [6, 5], "grad": true}, 0, {"i": [1, 5], "mod": 6, "mul": 7, "add": 3, "view": [["expand", [3, 5]]]}], "shape": [3, 5], "out": [0, 2.5, 5, -5, -2.5, 0, 2.5, 5, -5, -2.5, 0, 2.5, 5, -5, -2.5], "grads": [[0, 0, 0, -2.25, 0, 0, 0, 0, 0, 1.625, 0, 0, 0, 0, 0, -1.75, 0, 0, 0, 0, 0, -3.9375, 0, 0, 0, 0, 0, -0.0625, 0, 0]]},
    {"name": "gather offset views", "op": "gather", "args": [{"f": [5, 6], "view": [["narrow", 0, 1, 3], ["slice", 1, 1, 6, 1]], "grad": true}, 1, {"i": [6, 8], "mod": 5, "mul": 7, "add": 3, "view": [["narrow", 0, 2, 3], ["slice", 1, 1, 8, 2]]}], "shape": [3, 4], "out": [-2.5, 5.5, 0.875, -5.875, 4.625, 0, -4.625, 3.375, -0.875, -5.5, 2.5, -2.125], "grads": [[0, 0, 0, 0, 0, 0, 0, -2.4375, 0.3125, -3, 0, 0.875, 0, 2, -1.3125, 1.4375, -1.875, 0, 0, 0, -2.9375, -0.1875, 2.5625, -0.75, 0, 0, 0, 0, 0, 0]]},
    {"name": "gather index smaller than input", "op": "gather", "args": [{"f": [4, 6], "grad": true}, 1, {"i": [3, 2], "mod": 6, "mul": 7, "add": 3}], "shape": [3, 2], "out": [-5, -0.375, -5.875, -3.75, 3.375, -4.625], "grads": [[0, 0, 0, -3, 0.3125, 0, 0.875, 0, 0, 0, 0, -2.4375, 0, -1.875, 1.4375, 0, 0, 0, 0, 0, 0, 0, 0, 0]]},
    {"name": "gather rank 4 dim 2", "op": "gather", "args": [{"f": [2, 3, 4, 5], "grad": true}, 2, {"i": [2, 3, 6, 5], "mod": 4, "mul": 7, "add": 3}], "shape": [2, 3, 6, 5], "out": {"sum": -8.125, "weighted": -1.73205446}, "grads": [{"sum": -4.25, "weighted": -0.0451732673}]},
    {"name": "gather rank 4 permuted", "op": "gather", "args": [{"f": [3, 2, 5, 4], "view": [["permute", [1, 3, 0, 2]]], "grad": true}, -2, {"i": [2, 4, 3, 5], "mod": 3, "mul": 7, "add": 3}], "shape": [2, 4, 3, 5], "out": {"sum": -9.625, "weighted": -6.7394802}, "grads": [{"sum": -6.9375, "weighted": -4.74288366}]},
    {"name": "gather rank 8 permuted", "op": "gather", "args": [{"f": [2, 3, 2, 2, 3, 2, 2, 2], "view": [["permute", [7, 0, 6, 1, 5, 2, 4, 3]]], "grad": true}, 3, {"i": [2, 2, 2, 4, 2, 2, 3, 2], "mod": 3, "mul": 5, "add": 2, "view": [["transpose", 0, 7]]}], "shape": [2, 2, 2, 4, 2, 2, 3, 2], "out": {"sum": -114.5, "weighted": -136.726485}, "grads": [{"sum": -2.25, "weighted": -27.1899752}]},
    {"name": "gather odd size", "op": "gather", "args": [{"f": [37, 29], "grad": true}, 0, {"i": [41, 29], "mod": 37, "mul": 13, "add": 5}], "shape": [41, 29], "out": {"sum": -5.375, "weighted": -4.06621287}, "grads": [{"sum": -8.8125, "weighted": -5.05105198}]},
    {"name": "gather rows", "op": "gather", "args": [{"f": [10, 70], "grad": true}, 0, {"i": [1, 70], "mod": 10, "mul": 0, "add": 7, "view": [["expand", [5, 70]]]}], "shape": [5, 70], "out": {"sum": 25, "weighted": 19.3626238}, "grads": [{"sum": -8, "weighted": -8.49381188}]},
    {"name": "gather repeated indices", "op": "gather", "args": [{"f": [3, 4], "grad": true}, 1, {"i": [3, 50], "mod": 2, "mul": 3, "add": 1}], "shape": [3, 50], "out": {"sum": -25, "weighted": -17.1373762}, "grads": [[0.75, -9.3125, 0, 0, 0.6875, 2.75, 0, 0, -5.4375, 2.6875, 0, 0]]},
    {"name": "gather repeated indices dim 0", "op": "gather", "args": [{"f": [3, 4], "grad": true}, 0, {"i": [40, 4], "mod": 3, "mul": 1, "add": 0}], "shape": [40, 4], "out": {"sum": -130, "weighted": -111.381188}, "grads": [[-7.6875, -0.5, 3.6875, 4.125, 2.4375, -3.75, -5.9375, 4.3125, -1.125, 3.0625, 0.1875, -5.3125]]},
    {"name": "gather rank 3 dim 0", "op": "gather", "args": [{"f": [3, 4, 5], "grad": true}, 0, {"i": [2, 4, 5], "mod": 3, "mul": 7, "add": 3}], "shape": [2, 4, 5], "out": [-6.25, 2.5, -1.375, -5, 3.75, -0.125, -3.75, 5, 1.125, -2.5, 6.25, 2.375, -1.25, -5.125, 3.625, 0, -3.875, 4.875, 1.25, -2.625, 2, -1.625, -5.5, 3.25, -0.375, -4.25, 4.5, 0.875, -3, 5.75, 2.125, -1.75, -5.625, 3.375, -0.5, -4.375, 4.625, 0.75, -3.125, 5.875], "grads": [{"sum": -9.75, "weighted": -7.05940594}]},
    {"name": "gather rank 3 dim 1", "op": "gather", "args": [{"f": [3, 4, 5], "grad": true}, 1, {"i": [3, 2, 5], "mod": 4, "mul": 7, "add": 3}], "shape": [3, 2, 5], "out": [0, -5.875, 0.875, -5, 5.875, 2.125, -3.75, 3, 1.25, -4.625, -4.25, 2.5, 0.75, -5.125, 1.625, -2.125, -3.875, 2.875, -3, 3.75, -4.375, 2.375, -3.5, 3.25, 1.5, -2.25, 4.5, -1.375, -3.125, 3.625], "grads": [{"sum": -7.0625, "weighted": -9.37902228}]},
    {"name": "gather rank 3 dim 2", "op": "gather", "args": [{"f": [3, 4, 5], "grad": true}, 2, {"i": [3, 4, 2], "mod": 5, "mul": 7, "add": 3}], "shape": [3, 4, 2], "out": [-5, -6.25, 0.875, -2.5, -5.875, 3.375, 0, -3.375, 3.75, 2.5, -3, -4.25, 2.875, -0.5, -3.875, 5.375, 2, -1.375, 5.75, 4.5, -1, -2.25, 4.875, 1.5], "grads": [{"sum": -6.5, "weighted": -4.79207921}]},
    {"name": "indexSelect rows", "op": "indexSelect", "args": [{"f": [6, 70], "grad": true}, 0, {"i": [4], "mod": 6, "mul": 5, "add": 2}], "shape": [4, 70], "out": {"sum": -17.75, "weighted": -1.38613861}, "grads": [{"sum": -3, "weighted": 13.1658416}]},
    {"name": "indexSelect dim 1", "op": "indexSelect", "args": [{"f": [4, 6], "grad": true}, 1, {"i": [5], "mod": 6, "mul": 7, "add": 3}], "shape": [4, 5], "out": [-5, -0.375, 4.25, -6.25, -1.625, -2.5, 2.125, -5.875, -3.75, 0.875, 0, 4.625, -3.375, -1.25, 3.375, 2.5, -5.5, -0.875, 1.25, 5.875], "grads": [[0.875, -1.875, 0, -3, 0.3125, -2.4375, -0.75, 2.5625, 0, 1.4375, -1.3125, 2, -2.375, 0.9375, 0, -0.1875, -2.9375, 0.375, 2.0625, -0.6875, 0, -1.8125, 1.5, -1.25]]},
    {"name": "indexSelect negative dim", "op": "indexSelect", "args": [{"f": [3, 4, 5], "grad": true}, -1, {"i": [7], "mod": 5, "mul": 7, "add": 3}], "shape": [3, 4, 7], "out": {"sum": -2.5, "weighted": 13.2091584}, "grads": [{"sum": -5.125, "weighted": -9.88118812}]},
    {"name": "indexSelect rank 1", "op": "indexSelect", "args": [{"f": [9], "grad": true}, 0, {"i": [12], "mod": 9, "mul": 7, "add": 3}], "shape": [12], "out": [-5, -1.625, 5.5, -3.75, -0.375, 3, -6.25, 0.875, 4.25, -5, -1.625, 5.5], "grads": [[-1.3125, 0.125, 1.4375, -0.4375, -1.875, -0.75, 0.875, 2, -5.375]]},
    {"name": "indexSelect transposed input", "op": "indexSelect", "args": [{"f": [5, 4], "view": [["t"]], "grad": true}, 0, {"i": [3], "mod": 4, "mul": 7, "add": 3}], "shape": [3, 5], "out": [-5, 0.875, -5.875, 0, 5.875, 3, -3.75, 2.125, -4.625, 1.25, -1.625, 4.25, -2.5, 3.375, -3.375], "grads": [[0, -0.1875, 1.4375, -3, 0, -2.9375, -1.3125, 0.3125, 0, 0.375, 2, -2.4375, 0, -2.375, -0.75, 0.875, 0, 0.9375, 2.5625, -1.875]]},
    {"name": "indexSelect offset views", "op": "indexSelect", "args": [{"f": [6, 8], "view": [["narrow", 1, 2, 5]], "grad": true}, 1, {"i": [9], "mod": 5, "mul": 7, "add": 3, "view": [["slice", 0, 1, 9, 2]]}], "shape": [6, 4], "out": [3, -3.75, 4.25, -0.375, 2.125, -4.625, 3.375, -1.25, 1.25, -5.5, 2.5, -2.125, 0.375, 6.25, 1.625, -3, -0.5, 5.375, 0.75, -3.875, -1.375, 4.5, -0.125, -4.75], "grads": [[0, 0, -3, 0, 0.875, -2.4375, 0.3125, 0, 0, 0, -1.875, 0, 2, -1.3125, 1.4375, 0, 0, 0, -0.75, 0, -2.9375, -0.1875, 2.5625, 0, 0, 0, 0.375, 0, -1.8125, 0.9375, -2.375, 0, 0, 0, 1.5, 0, -0.6875, 2.0625, -1.25, 0, 0, 0, 2.625, 0, 0.4375, -2.875, -0.125, 0]]},
    {"name": "indexSelect expanded input", "op": "indexSelect", "args": [{"f": [1, 6], "view": [["expand", [4, 6]]], "grad": true}, 1, {"i": [3], "mod": 6, "mul": 7, "add": 3}], "shape": [4, 3], "out": [-5, -0.375, 4.25, -5, -0.375, 4.25, -5, -0.375, 4.25, -5, -0.375, 4.25], "grads": [[0, 0, 0, -0.875, 0.25, -4.6875]]},
    {"name": "indexSelect repeated indices", "op": "indexSelect", "args": [{"f": [5, 3], "grad": true}, 0, {"i": [40], "mod": 2, "mul": 3, "add": 1}], "shape": [40, 3], "out": {"sum": -120, "weighted": -123.311881}, "grads": [[4.6875, -1.8125, -2.25, -6.125, -0.5, -0.9375, 0, 0, 0, 0, 0, 0, 0, 0, 0]]},
    {"name": "indexSelect repeated rows", "op": "indexSelect", "args": [{"f": [5, 80], "grad": true}, 0, {"i": [60], "mod": 3, "mul": 1, "add": 1}], "shape": [60, 80], "out": {"sum": -70, "weighted": -589.933168}, "grads": [{"sum": -9.75, "weighted": -16.8898515}]},
    {"name": "indexSelect rank 5 dim 2", "op": "indexSelect", "args": [{"f": [2, 3, 4, 2, 3], "grad": true}, 2, {"i": [5], "mod": 4, "mul": 7, "add": 3}], "shape": [2, 3, 5, 2, 3], "out": {"sum": -8.375, "weighted": -14.4548267}, "grads": [{"sum": -4.25, "weighted": 1.5575495}]},
    {"name": "indexSelect rank 8", "op": "indexSelect", "args": [{"f": [2, 2, 3, 2, 2, 2, 2, 3], "view": [["permute", [7, 0, 6, 1, 5, 2, 4, 3]]], "grad": true}, 4, {"i": [4], "mod": 2, "mul": 7, "add": 3}], "shape": [3, 2, 2, 2, 4, 3, 2, 2], "out": {"sum": 5, "weighted": 53.6633663}, "grads": [{"sum": -2.6875, "weighted": 32.2558787}]},
    {"name": "indexSelect odd size", "op": "indexSelect", "args": [{"f": [37, 29], "grad": true}, 1, {"i": [33], "mod": 29, "mul": 11, "add": 4}], "shape": [37, 33], "out": {"sum": 13.75, "weighted": 45.424505}, "grads": [{"sum": -7.0625, "weighted": -4.76206683}]},
    {"name": "scatter 2d dim 1", "op": "scatter", "args": [{"f": [3, 5], "grad": true}, 1, {"i": [3, 5], "mod": 5, "mul": 2, "add": 1}, {"f": [3, 6], "grad": true}], "shape": [3, 5], "out": [3, -6.25, -5, -1.625, -0.375, 5.5, -3.75, -2.5, 0.875, 2.125, -4.625, -1.25, 0, 3.375, 4.625], "grads": [[0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], [0.3125, 0.875, -3, -2.4375, -1.875, 0, -1.3125, -0.75, 1.4375, 2, 2.5625, 0, -2.9375, -2.375, -0.1875, 0.375, 0.9375, 0]]},
    {"name": "scatter 2d dim 0", "op": "scatter", "args": [{"f": [4, 3], "grad": true}, 0, {"i": [4, 3], "mod": 4, "mul": 3, "add": 1}, {"f": [5, 3], "grad": true}], "shape": [4, 3], "out": [-2.5, -1.625, 4.25, -6.25, -0.375, 5.5, -5, 0.875, -5.875, -3.75, 2.125, 3], "grads": [[0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], [0.875, 0.3125, -2.9375, -1.3125, -1.875, -2.4375, 2.5625, 2, 1.4375, -3, -0.1875, -0.75, 0, 0, 0]]},
    {"name": "scatter negative dim partial", "op": "scatter", "args": [{"f": [3, 7], "grad": true}, -1, {"i": [2, 3], "mod": 7, "mul": 1, "add": 2}, {"f": [2, 4], "grad": true}], "shape": [3, 7], "out": [-6.25, -1.625, -6.25, -1.625, 3, 4.25, -3.75, -3.75, 5.5, -2.5, 2.125, -5.875, -0.375, 4.25, -4.625, 0, 4.625, -3.375, 1.25, 5.875, -2.125], "grads": [[-3, 0.3125, 0, 0, 0, 1.4375, -1.3125, 0, -0.75, 2.5625, -0.1875, -2.9375, 0, 0, 0.9375, -1.8125, 1.5, -1.25, 2.0625, -0.6875, 2.625], [-2.4375, 0.875, -1.875, 0, 0.375, -2.375, 2, 0]]},
    {"name": "scatter scalar", "op": "scatter", "args": [{"f": [3, 5], "grad": true}, 1, {"i": [3, 2], "mod": 5, "mul": 1, "add": 1}, 2.5], "shape": [3, 5], "out": [-6.25, 2.5, 2.5, -5, -0.375, 4.25, -3.75, 0.875, 2.5, 2.5, 2.5, 2.5, -1.25, 3.375, -4.625], "grads": [[-3, 0, 0, 0.875, -1.875, 1.4375, -1.3125, 2, 0, 0, 0, 0, 0.375, -2.375, 0.9375]]},
    {"name": "scatter rank 1", "op": "scatter", "args": [{"f": [9], "grad": true}, 0, {"i": [4], "mod": 9, "mul": 2, "add": 1}, {"f": [6], "grad": true}], "shape": [9], "out": [-6.25, -6.25, 3, -1.625, -0.375, 3, -3.75, -5, 5.5], "grads": [[-3, 0, -2.4375, 0, -1.875, 0, -1.3125, 0, -0.75], [0.3125, 0.875, 1.4375, 2, 0, 0]]},
    {"name": "scatter transposed", "op": "scatter", "args": [{"f": [5, 3], "view": [["t"]], "grad": true}, 1, {"i": [5, 3], "mod": 5, "mul": 2, "add": 0, "view": [["t"]]}, {"f": [6, 3], "view": [["t"]], "grad": true}], "shape": [3, 5], "out": [-6.25, -5, -3.75, -2.5, -1.25, 2.125, 3.375, -1.625, -0.375, 0.875, 4.25, 5.5, -5.875, -4.625, 3], "grads": [[0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], [-3, 2, 0.9375, 0.3125, -0.75, -0.1875, -2.4375, 2.5625, -2.9375, 0.875, 1.4375, 0.375, -1.875, -1.3125, -2.375, 0, 0, 0]]},
    {"name": "scatter offset views", "op": "scatter", "args": [{"f": [5, 7], "view": [["narrow", 0, 1, 3]], "grad": true}, 1, {"i": [4, 8], "mod": 7, "mul": 1, "add": 3, "view": [["narrow", 0, 1, 3], ["slice", 1, 0, 8, 2]]}, {"f": [4, 9], "view": [["narrow", 1, 2, 5]], "grad": true}], "shape": [3, 7], "out": [0.875, -0.375, -2.5, 4.25, 3, -1.25, -5, -1.25, 0, 3.375, -3.375, -4.625, -5.875, -2.125, 2.5, 2.5, -0.875, -5.5, -4.25, -0.875, -2.125], "grads": [[0, 0, 0, 0, 0, 0, 0, -3, 0, -2.4375, 0, 0, 1.4375, 0, 0, -0.75, 0, -0.1875, 0, 0, -2.375, 0.9375, 0, 1.5, 0, 2.0625, 0, 0, 0, 0, 0, 0, 0, 0, 0], [0, 0, -1.875, -1.3125, 0.3125, 0.875, 0, 0, 0, 0, 0, 0.375, 2, 2.5625, -2.9375, 0, 0, 0, 0, 0, 2.625, -1.8125, -1.25, -0.6875, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]]},
    {"name": "scatter expanded src", "op": "scatter", "args": [{"f": [3, 5], "grad": true}, 1, {"i": [3, 4], "mod": 5, "mul": 1, "add": 1}, {"f": [1, 4], "view": [["expand", [3, 4]]], "grad": true}], "shape": [3, 5], "out": [-6.25, -6.25, -1.625, 3, -5, -6.25, -1.625, 3, -5, -2.5, -1.625, 3, -5, 3.375, -6.25], "grads": [[-3, 0, 0, 0, 0, 0, 0, 0, 0, 2.5625, 0, 0, 0, -2.375, 0], [2.6875, -3.9375, -0.0625, -2.25]]},
    {"name": "scatter rank 4", "op": "scatter", "args": [{"f": [2, 3, 5, 2], "grad": true}, 2, {"i": [2, 3, 5, 2], "mod": 5, "mul": 2, "add": 0}, {"f": [2, 3, 5, 2], "grad": true}], "shape": [2, 3, 5, 2], "out": {"sum": -3.625, "weighted": 4.05259901}, "grads": [{"sum": 0, "weighted": 0}, {"sum": -9.5625, "weighted": -8.04115099}]},
    {"name": "scatter rank 8", "op": "scatter", "args": [{"f": [2, 2, 3, 2, 2, 2, 2, 2], "view": [["permute", [7, 0, 6, 1, 5, 2, 4, 3]]], "grad": true}, 5, {"i": [2, 2, 2, 2, 2, 3, 2, 2], "mod": 3, "mul": 1, "add": 0}, {"f": [2, 2, 2, 2, 2, 3, 2, 2], "grad": true}], "shape": [2, 2, 2, 2, 2, 3, 2, 2], "out": {"sum": -2.125, "weighted": 177.923886}, "grads": [{"sum": 0, "weighted": 0}, {"sum": -3.375, "weighted": 1.9375}]},
    {"name": "scatter_ offset view", "op": "scatter_", "args": [{"f": [4, 6], "view": [["narrow", 1, 1, 4]]}, 1, {"i": [4, 2], "mod": 4, "mul": 1, "add": 0}, {"f": [4, 3]}], "shape": [4, 4], "out": [-6.25, -1.625, -5, -0.375, 0.875, 5.5, -5, -0.375, -3.75, 0.875, 0, 4.625, 5.875, -2.125, -2.5, 2.125]},
    {"name": "scatter_ scalar transposed", "op": "scatter_", "args": [{"f": [5, 4], "view": [["t"]]}, 0, {"i": [2, 5], "mod": 4, "mul": 1, "add": 1}, -1.5], "shape": [4, 5], "out": [-6.25, -0.375, -1.5, -1.5, 4.625, -1.5, 4.25, -2.5, -1.5, -1.5, -1.5, -1.5, 2.125, -4.625, -1.5, -5, -1.5, -1.5, 0, 5.875]},
    {"name": "scatterAdd loop", "op": "scatterAdd", "args": [{"f": [3, 5], "grad": true}, 1, {"i": [3, 6], "mod": 5, "mul": 3, "add": 1}, {"f": [3, 6], "grad": true}], "shape": [3, 5], "out": [-11.25, -3.625, 6, -5.375, -2, 9.75, -1.625, 1.75, 3, -12.125, 5.5, -5.875, -5.875, -1.25, 0], "grads": [[-3, 0.3125, -2.4375, 0.875, -1.875, 1.4375, -1.3125, 2, -0.75, 2.5625, -0.1875, -2.9375, 0.375, -2.375, 0.9375], [0.3125, -1.875, -2.4375, -3, 0.875, 0.3125, 2.5625, 2, 1.4375, -0.75, -1.3125, 2.5625, 0.375, -0.1875, -2.375, -2.9375, 0.9375, 0.375]]},
    {"name": "scatterAdd dim 0", "op": "scatterAdd", "args": [{"f": [4, 3], "grad": true}, 0, {"i": [7, 3], "mod": 4, "mul": 2, "add": 1}, {"f": [7, 3], "grad": true}], "shape": [4, 3], "out": [-6.25, -1.625, 3, -15, 6, 6, -3.75, 0.875, 5.5, -10, 10.625, -10.875], "grads": [[-3, 0.3125, -2.4375, 0.875, -1.875, 1.4375, -1.3125, 2, -0.75, 2.5625, -0.1875, -2.9375], [0.875, -0.1875, 1.4375, 2.5625, -1.875, -2.9375, 0.875, -0.1875, 1.4375, 2.5625, -1.875, -2.9375, 0.875, -0.1875, 1.4375, 2.5625, -1.875, -2.9375, 0.875, -0.1875, 1.4375]]},
    {"name": "scatterAdd sorted", "op": "scatterAdd", "args": [{"f": [3, 5], "grad": true}, 1, {"i": [3, 40], "mod": 5, "mul": 3, "add": 1}, {"f": [3, 41], "grad": true}], "shape": [3, 5], "out": [-4.75, 2.5, 5.375, -4.375, -9.75, 7.75, -10.25, 5.25, 8.125, -9.875, 7.625, -10.375, 5.125, -4.625, -10], "grads": [[-3, 0.3125, -2.4375, 0.875, -1.875, 1.4375, -1.3125, 2, -0.75, 2.5625, -0.1875, -2.9375, 0.375, -2.375, 0.9375], {"sum": -51, "weighted": -47.6497525}]},
    {"name": "scatterAdd sorted heavy repeats", "op": "scatterAdd", "args": [{"f": [2, 4], "grad": true}, 1, {"i": [2, 100], "mod": 2, "mul": 1, "add": 0}, {"f": [2, 100], "grad": true}], "shape": [2, 4], "out": [3.5, -13.125, 3, -5, -7.25, 14, -3.75, 0.875], "grads": [[-3, 0.3125, -2.4375, 0.875, -1.875, 1.4375, -1.3125, 2], {"sum": -156.25, "weighted": -155.946782}]},
    {"name": "scatterAdd negative dim smaller index", "op": "scatterAdd", "args": [{"f": [4, 6], "grad": true}, -1, {"i": [3, 20], "mod": 6, "mul": 5, "add": 2}, {"f": [3, 20], "grad": true}], "shape": [4, 6], "out": [-2.375, 6.875, -7, -10, 6, -3.25, 2.75, -4.375, 11.625, 2.375, -6.875, -6.125, -8, 8, -1.25, -9, 2.375, 3.75, 1.25, 5.875, -2.125, 2.5, -5.5, -0.875], "grads": [[-3, 0.3125, -2.4375, 0.875, -1.875, 1.4375, -1.3125, 2, -0.75, 2.5625, -0.1875, -2.9375, 0.375, -2.375, 0.9375, -1.8125, 1.5, -1.25, 2.0625, -0.6875, 2.625, -0.125, -2.875, 0.4375], {"sum": -30.5, "weighted": -32.4665842}]},
    {"name": "scatterAdd rank 1 sorted", "op": "scatterAdd", "args": [{"f": [7], "grad": true}, 0, {"i": [100], "mod": 7, "mul": 3, "add": 2}, {"f": [100], "grad": true}], "shape": [7], "out": [-7, 7, 0.875, -4.125, -2.75, -4.25, -1.25], "grads": [[-3, 0.3125, -2.4375, 0.875, -1.875, 1.4375, -1.3125], {"sum": -85, "weighted": -84.5915842}]},
    {"name": "scatterAdd rank 1 loop", "op": "scatterAdd", "args": [{"f": [7], "grad": true}, 0, {"i": [9], "mod": 7, "mul": 3, "add": 2}, {"f": [10], "grad": true}], "shape": [7], "out": [-6.625, 1.375, -2.375, -0.75, -5.375, 8.125, -7.5], "grads": [[-3, 0.3125, -2.4375, 0.875, -1.875, 1.4375, -1.3125], [-2.4375, 1.4375, 0.3125, -1.875, -3, 0.875, -1.3125, -2.4375, 1.4375, 0]]},
    {"name": "scatterAdd transposed and expanded", "op": "scatterAdd", "args": [{"f": [6, 3], "view": [["t"]], "grad": true}, 1, {"i": [20, 3], "mod": 6, "mul": 1, "add": 2, "view": [["t"]]}, {"f": [1, 20], "view": [["expand", [3, 20]]], "grad": true}], "shape": [3, 6], "out": [-6.25, -5, -3.5, -2.5, -1.25, -4, -5.625, -0.375, 0.875, 2.375, 3.375, 4.625, 3, 0.25, 5.5, -5.875, -4.375, -3.375], "grads": [[-3, -1.3125, 0.375, 0.3125, 2, -2.375, -2.4375, -0.75, 0.9375, 0.875, 2.5625, -1.8125, -1.875, -0.1875, 1.5, 1.4375, -2.9375, -1.25], [1.625, -2.25, 1.625, -2.25, 1.625, -2.25, 1.625, -2.25, 1.625, -2.25, 1.625, -2.25, 1.625, -2.25, 1.625, -2.25, 1.625, -2.25, 1.625, -2.25]]},
    {"name": "scatterAdd offset views", "op": "scatterAdd", "args": [{"f": [5, 7], "view": [["narrow", 0, 1, 3]], "grad": true}, 1, {"i": [4, 40], "mod": 7, "mul": 3, "add": 1, "view": [["narrow", 0, 1, 3], ["slice", 1, 1, 40, 2]]}, {"f": [4, 30], "view": [["narrow", 1, 3, 20]], "grad": true}], "shape": [3, 7], "out": [0.875, 4.25, -5, 11, -10.875, -7.5, 5.5, -2.75, -0.375, 3, -6.25, 9.75, 0.5, -8.75, -4.5, -3.875, -1.625, 1.75, -7.5, 8.5, -0.75], "grads": [[0, 0, 0, 0, 0, 0, 0, -3, 0.3125, -2.4375, 0.875, -1.875, 1.4375, -1.3125, 2, -0.75, 2.5625, -0.1875, -2.9375, 0.375, -2.375, 0.9375, -1.8125, 1.5, -1.25, 2.0625, -0.6875, 2.625, 0, 0, 0, 0, 0, 0, 0], {"sum": -10.6875, "weighted": -13.4297649}]},
    {"name": "scatterAdd rank 4 sorted", "op": "scatterAdd", "args": [{"f": [2, 3, 4, 2], "grad": true}, 2, {"i": [2, 3, 30, 2], "mod": 4, "mul": 3, "add": 1}, {"f": [2, 3, 30, 2], "grad": true}], "shape": [2, 3, 4, 2], "out": [-6.25, -2.5, -4.125, -5, -0.375, 3.25, 1.625, 0.875, 5.5, -7.125, 3.875, -5.875, -1.25, -1.375, -3, 0, 4.625, 0.875, -0.75, 5.875, -2.125, 6.625, -7.625, -0.875, 3.75, -3.75, 7.25, 5, -3, 2, 0.375, -1.75, 2.875, -8.375, 2.625, 4.125, -3.875, -2.625, 8.375, -2.625, 2, -0.375, -2, 3.25, -4.75, -7.25, 3.75, -3.5], "grads": [[-3, 0.3125, -2.4375, 0.875, -1.875, 1.4375, -1.3125, 2, -0.75, 2.5625, -0.1875, -2.9375, 0.375, -2.375, 0.9375, -1.8125, 1.5, -1.25, 2.0625, -0.6875, 2.625, -0.125, -2.875, 0.4375, -2.3125, 1, -1.75, 1.5625, -1.1875, 2.125, -0.625, 2.6875, -0.0625, -2.8125, 0.5, -2.25, 1.0625, -1.6875, 1.625, -1.125, 2.1875, -0.5625, 2.75, 0, -2.75, 0.5625, -2.1875, 1.125], {"sum": -64.6875, "weighted": -63.3895421}]},
    {"name": "scatterAdd rank 8", "op": "scatterAdd", "args": [{"f": [2, 2, 3, 2, 2, 2, 2, 2], "view": [["permute", [7, 0, 6, 1, 5, 2, 4, 3]]], "grad": true}, 2, {"i": [2, 2, 20, 2, 2, 2, 2, 2], "mod": 2, "mul": 3, "add": 1}, {"f": [2, 2, 20, 2, 2, 2, 2, 2], "grad": true}], "shape": [2, 2, 2, 2, 2, 3, 2, 2], "out": {"sum": -6.625, "weighted": -9.4424505}, "grads": [{"sum": -3.375, "weighted": 9.89480198}, {"sum": 235, "weighted": 234.696782}]},
    {"name": "scatterAdd odd size", "op": "scatterAdd", "args": [{"f": [37, 29], "grad": true}, 0, {"i": [300, 29], "mod": 37, "mul": 7, "add": 3}, {"f": [300, 29], "grad": true}], "shape": [37, 29], "out": {"sum": -4.125, "weighted": 1040.00681}, "grads": [{"sum": -4.6875, "weighted": -6.55909653}, {"sum": -44.625, "weighted": -31.5315594}]},
    {"name": "scatterAdd_ loop strided", "op": "scatterAdd_", "args": [{"f": [5, 4], "view": [["t"]]}, 1, {"i": [4, 8], "mod": 5, "mul": 3, "add": 1}, {"f": [4, 8]}], "shape": [4, 5], "out": [-11.25, -2.375, 9.375, -1.625, -0.75, 7.25, 6.375, -3.75, -3.75, -9.25, 3.375, -5.875, -6.75, 1.25, 8.375, -8, 2.875, -0.875, 5.375, 4.5]},
    {"name": "scatterAdd_ sorted offset", "op": "scatterAdd_", "args": [{"f": [4, 6], "view": [["narrow", 0, 1, 3]]}, 1, {"i": [3, 30], "mod": 6, "mul": 5, "add": 1}, {"f": [3, 30]}], "shape": [3, 6], "out": [0.5, -5.375, 1.25, -4.625, 2.125, -3.75, 2.375, 9.125, -9.5, -2.75, 4, -1.875, 4.25, 11, -7.625, -0.875, -6.75, 0]},
    {"name": "embedding", "op": "embedding", "args": [{"i": [2, 3], "mod": 10, "mul": 3, "add": 1}, {"f": [10, 4], "grad": true}], "shape": [2, 3, 4], "out": [-0.375, 4.25, -3.75, 0.875, 4.625, -3.375, 1.25, 5.875, -3, 1.625, 6.25, -1.75, -6.25, -1.625, 3, -5, -1.25, 3.375, -4.625, 0, 3.75, -4.25, 0.375, 5], "grads": [[0.375, -2.375, 0.9375, -1.8125, -3, 0.3125, -2.4375, 0.875, 0, 0, 0, 0, 1.5, -1.25, 2.0625, -0.6875, -1.875, 1.4375, -1.3125, 2, 0, 0, 0, 0, 2.625, -0.125, -2.875, 0.4375, -0.75, 2.5625, -0.1875, -2.9375, 0, 0, 0, 0, 0, 0, 0, 0]]},
    {"name": "embedding padding", "op": "embedding", "args": [{"i": [2, 3], "mod": 5, "mul": 3, "add": 1}, {"f": [5, 4], "grad": true}, 2], "shape": [2, 3, 4], "out": [-0.375, 4.25, -3.75, 0.875, 4.625, -3.375, 1.25, 5.875, 5.5, -2.5, 2.125, -5.875, -6.25, -1.625, 3, -5, -1.25, 3.375, -4.625, 0, -0.375, 4.25, -3.75, 0.875], "grads": [[0.375, -2.375, 0.9375, -1.8125, -0.375, 0.1875, -5.3125, 1.3125, 0, 0, 0, 0, 1.5, -1.25, 2.0625, -0.6875, -1.875, 1.4375, -1.3125, 2]]},
    {"name": "embedding negative padding", "op": "embedding", "args": [{"i": [2, 3], "mod": 5, "mul": 3, "add": 1}, {"f": [5, 4], "grad": true}, -1], "shape": [2, 3, 4], "out": [-0.375, 4.25, -3.75, 0.875, 4.625, -3.375, 1.25, 5.875, 5.5, -2.5, 2.125, -5.875, -6.25, -1.625, 3, -5, -1.25, 3.375, -4.625, 0, -0.375, 4.25, -3.75, 0.875], "grads": [[0.375, -2.375, 0.9375, -1.8125, -0.375, 0.1875, -5.3125, 1.3125, -0.75, 2.5625, -0.1875, -2.9375, 1.5, -1.25, 2.0625, -0.6875, 0, 0, 0, 0]]},
    {"name": "embedding repeated", "op": "embedding", "args": [{"i": [64], "mod": 4, "mul": 1, "add": 1}, {"f": [6, 70], "grad": true}, 1], "shape": [64, 70], "out": {"sum": -102, "weighted": -18.8675743}, "grads": [{"sum": -12.5, "weighted": 31.3793317}]},
    {"name": "embedding transposed index", "op": "embedding", "args": [{"i": [3, 4], "mod": 6, "mul": 7, "add": 3, "view": [["t"]]}, {"f": [6, 5], "grad": true}], "shape": [4, 3, 5], "out": {"sum": -12.5, "weighted": -3.64356436}, "grads": [[1.5625, -3.9375, 2.6875, -2.8125, 3.8125, 3.625, -1.875, 4.75, -0.75, -0.1875, -0.0625, 0.5, -5, 1.625, -3.875, -5.25, 1.375, -4.125, 2.5, -3, -2.875, 3.75, -1.75, 4.875, -0.625, -0.8125, -0.25, 0.3125, -5.1875, 1.4375]]},
    {"name": "embedding expanded index", "op": "embedding", "args": [{"i": [1, 5], "mod": 6, "mul": 7, "add": 3, "view": [["expand", [3, 5]]]}, {"f": [6, 70], "grad": true}], "shape": [3, 5, 70], "out": {"sum": -4.125, "weighted": 37.7865099}, "grads": [{"sum": -6, "weighted": 1.74195545}]},
    {"name": "embedding offset index", "op": "embedding", "args": [{"i": [5, 6], "mod": 7, "mul": 3, "add": 1, "view": [["narrow", 0, 1, 3], ["slice", 1, 1, 6, 2]]}, {"f": [7, 3], "grad": true}], "shape": [3, 3, 3], "out": [-5, -0.375, 4.25, -6.25, -1.625, 3, 1.25, 5.875, -2.125, 0, 4.625, -3.375, -1.25, 3.375, -4.625, -2.5, 2.125, -5.875, -3.75, 0.875, 5.5, -5, -0.375, 4.25, -6.25, -1.625, 3], "grads": [[-1.4375, -0.875, -0.3125, -3.125, -2.5625, -2, 2.0625, -0.6875, 2.625, -1.8125, 1.5, -1.25, 0.375, -2.375, 0.9375, 2.5625, -0.1875, -2.9375, -1.3125, 2, -0.75]]},
    {"name": "embedding transposed weight", "op": "embedding", "args": [{"i": [4], "mod": 5, "mul": 7, "add": 3}, {"f": [3, 5], "view": [["t"]], "grad": true}], "shape": [4, 3], "out": [-5, 5.5, 3.375, -6.25, 4.25, 2.125, 3, 0.875, -1.25, -0.375, -2.5, -4.625], "grads": [[0.875, 0, -1.3125, -3, 2.5625, -1.875, 0, 2, 0.3125, -0.1875, 1.4375, 0, -0.75, -2.4375, -2.9375]]},
    {"name": "embedding offset weight", "op": "embedding", "args": [{"i": [30], "mod": 5, "mul": 7, "add": 3}, {"f": [7, 80], "view": [["narrow", 0, 1, 5], ["narrow", 1, 3, 70]], "grad": true}, 0], "shape": [30, 70], "out": {"sum": 13.5, "weighted": -59.7116337}, "grads": [{"sum": -2.0625, "weighted": 9.80600248}]},
    {"name": "embedding rank 0 index", "op": "embedding", "args": [{"i": [], "mod": 5, "mul": 7, "add": 3}, {"f": [5, 3], "grad": true}], "shape": [3], "out": [-2.5, 2.125, -5.875], "grads": [[0, 0, 0, 0, 0, 0, 0, 0, 0, -3, 0.3125, -2.4375, 0, 0, 0]]},
    {"name": "embedding rank 4 index", "op": "embedding", "args": [{"i": [2, 1, 3, 2], "mod": 6, "mul": 7, "add": 3}, {"f": [6, 2], "grad": true}], "shape": [2, 1, 3, 2, 2], "out": [-3.75, 0.875, 5.5, -2.5, 2.125, -5.875, -6.25, -1.625, 3, -5, -0.375, 4.25, -3.75, 0.875, 5.5, -2.5, 2.125, -5.875, -6.25, -1.625, 3, -5, -0.375, 4.25], "grads": [[0.75, 1.3125, 1.875, 2.4375, -3.0625, -2.5, -2.625, -2.0625, -1.5, -0.9375, -0.375, 0.1875]]},
    {"name": "flip dim 0", "op": "flip", "args": [{"f": [3, 4], "grad": true}, [0]], "shape": [3, 4], "out": [5.5, -2.5, 2.125, -5.875, -0.375, 4.25, -3.75, 0.875, -6.25, -1.625, 3, -5], "grads": [[-0.75, 2.5625, -0.1875, -2.9375, -1.875, 1.4375, -1.3125, 2, -3, 0.3125, -2.4375, 0.875]]},
    {"name": "flip dim 1", "op": "flip", "args": [{"f": [3, 4], "grad": true}, [1]], "shape": [3, 4], "out": [-5, 3, -1.625, -6.25, 0.875, -3.75, 4.25, -0.375, -5.875, 2.125, -2.5, 5.5], "grads": [[0.875, -2.4375, 0.3125, -3, 2, -1.3125, 1.4375, -1.875, -2.9375, -0.1875, 2.5625, -0.75]]},
    {"name": "flip both", "op": "flip", "args": [{"f": [3, 4], "grad": true}, [0, 1]], "shape": [3, 4], "out": [-5.875, 2.125, -2.5, 5.5, 0.875, -3.75, 4.25, -0.375, -5, 3, -1.625, -6.25], "grads": [[-2.9375, -0.1875, 2.5625, -0.75, 2, -1.3125, 1.4375, -1.875, 0.875, -2.4375, 0.3125, -3]]},
    {"name": "flip negative dim", "op": "flip", "args": [{"f": [2, 3, 4], "grad": true}, [-1]], "shape": [2, 3, 4], "out": [-5, 3, -1.625, -6.25, 0.875, -3.75, 4.25, -0.375, -5.875, 2.125, -2.5, 5.5, 0, -4.625, 3.375, -1.25, 5.875, 1.25, -3.375, 4.625, -0.875, -5.5, 2.5, -2.125], "grads": [[0.875, -2.4375, 0.3125, -3, 2, -1.3125, 1.4375, -1.875, -2.9375, -0.1875, 2.5625, -0.75, -1.8125, 0.9375, -2.375, 0.375, -0.6875, 2.0625, -1.25, 1.5, 0.4375, -2.875, -0.125, 2.625]]},
    {"name": "flip no dims", "op": "flip", "args": [{"f": [3, 4], "grad": true}, []], "shape": [3, 4], "out": [-6.25, -1.625, 3, -5, -0.375, 4.25, -3.75, 0.875, 5.5, -2.5, 2.125, -5.875], "grads": [[-3, 0.3125, -2.4375, 0.875, -1.875, 1.4375, -1.3125, 2, -0.75, 2.5625, -0.1875, -2.9375]]},
    {"name": "flip rank 1", "op": "flip", "args": [{"f": [9], "grad": true}, [0]], "shape": [9], "out": [5.5, 0.875, -3.75, 4.25, -0.375, -5, 3, -1.625, -6.25], "grads": [[-0.75, 2, -1.3125, 1.4375, -1.875, 0.875, -2.4375, 0.3125, -3]]},
    {"name": "flip transposed", "op": "flip", "args": [{"f": [4, 3], "view": [["t"]], "grad": true}, [0]], "shape": [3, 4], "out": [3, 4.25, 5.5, -5.875, -1.625, -0.375, 0.875, 2.125, -6.25, -5, -3.75, -2.5], "grads": [[-0.75, -1.875, -3, 2.5625, 1.4375, 0.3125, -0.1875, -1.3125, -2.4375, -2.9375, 2, 0.875]]},
    {"name": "flip expanded", "op": "flip", "args": [{"f": [1, 5], "view": [["expand", [3, 5]]], "grad": true}, [1]], "shape": [3, 5], "out": [-0.375, -5, 3, -1.625, -6.25, -0.375, -5, 3, -1.625, -6.25, -0.375, -5, 3, -1.625, -6.25], "grads": [[1.625, -2.25, -0.0625, -3.9375, -1.75]]},
    {"name": "flip offset", "op": "flip", "args": [{"f": [5, 6], "view": [["narrow", 0, 1, 3], ["slice", 1, 0, 6, 2]], "grad": true}, [0, 1]], "shape": [3, 3], "out": [-5.5, -2.125, 1.25, 4.625, -4.625, -1.25, 2.125, 5.5, -3.75], "grads": [[0, 0, 0, 0, 0, 0, -0.75, 0, 2, 0, -1.3125, 0, 1.4375, 0, -1.875, 0, 0.875, 0, -2.4375, 0, 0.3125, 0, -3, 0, 0, 0, 0, 0, 0, 0]]},
    {"name": "flip rank 8", "op": "flip", "args": [{"f": [2, 3, 2, 2, 3, 2, 2, 2], "view": [["permute", [7, 0, 6, 1, 5, 2, 4, 3]]], "grad": true}, [0, 2, 3, -1]], "shape": [2, 2, 2, 3, 2, 2, 3, 2], "out": {"sum": 2.5, "weighted": -37.4368812}, "grads": [{"sum": -3.375, "weighted": -21.9133663}]},
    {"name": "flip odd size", "op": "flip", "args": [{"f": [37, 29], "grad": true}, [1]], "shape": [37, 29], "out": {"sum": 3.375, "weighted": -50.3446782}, "grads": [{"sum": -4.6875, "weighted": 3.57085396}]},
    {"name": "roll dim 1", "op": "roll", "args": [{"f": [3, 4], "grad": true}, [1], [1]], "shape": [3, 4], "out": [-5, -6.25, -1.625, 3, 0.875, -0.375, 4.25, -3.75, -5.875, 5.5, -2.5, 2.125], "grads": [[0.3125, -2.4375, 0.875, -3, 1.4375, -1.3125, 2, -1.875, 2.5625, -0.1875, -2.9375, -0.75]]},
    {"name": "roll negative shift", "op": "roll", "args": [{"f": [3, 4], "grad": true}, [-1], [0]], "shape": [3, 4], "out": [-0.375, 4.25, -3.75, 0.875, 5.5, -2.5, 2.125, -5.875, -6.25, -1.625, 3, -5], "grads": [[-0.75, 2.5625, -0.1875, -2.9375, -3, 0.3125, -2.4375, 0.875, -1.875, 1.4375, -1.3125, 2]]},
    {"name": "roll large shift", "op": "roll", "args": [{"f": [3, 4], "grad": true}, [9], [-1]], "shape": [3, 4], "out": [-5, -6.25, -1.625, 3, 0.875, -0.375, 4.25, -3.75, -5.875, 5.5, -2.5, 2.125], "grads": [[0.3125, -2.4375, 0.875, -3, 1.4375, -1.3125, 2, -1.875, 2.5625, -0.1875, -2.9375, -0.75]]},
    {"name": "roll two dims", "op": "roll", "args": [{"f": [3, 4], "grad": true}, [1, -2], [0, 1]], "shape": [3, 4], "out": [2.125, -5.875, 5.5, -2.5, 3, -5, -6.25, -1.625, -3.75, 0.875, -0.375, 4.25], "grads": [[-1.3125, 2, -1.875, 1.4375, -0.1875, -2.9375, -0.75, 2.5625, -2.4375, 0.875, -3, 0.3125]]},
    {"name": "roll repeated dim", "op": "roll", "args": [{"f": [3, 5], "grad": true}, [1, 2], [1, 1]], "shape": [3, 5], "out": [3, -5, -0.375, -6.25, -1.625, 0.875, 5.5, -2.5, 4.25, -3.75, -1.25, 3.375, -4.625, 2.125, -5.875], "grads": [[0.875, -1.875, -3, 0.3125, -2.4375, -0.75, 2.5625, 1.4375, -1.3125, 2, -2.375, 0.9375, -0.1875, -2.9375, 0.375]]},
    {"name": "roll flat", "op": "roll", "args": [{"f": [3, 4], "grad": true}, [5]], "shape": [3, 4], "out": [0.875, 5.5, -2.5, 2.125, -5.875, -6.25, -1.625, 3, -5, -0.375, 4.25, -3.75], "grads": [[1.4375, -1.3125, 2, -0.75, 2.5625, -0.1875, -2.9375, -3, 0.3125, -2.4375, 0.875, -1.875]]},
    {"name": "roll flat transposed", "op": "roll", "args": [{"f": [4, 3], "view": [["t"]], "grad": true}, [-2]], "shape": [3, 4], "out": [-3.75, -2.5, -1.625, -0.375, 0.875, 2.125, 3, 4.25, 5.5, -5.875, -6.25, -5], "grads": [[-0.1875, -2.4375, -1.3125, -2.9375, 0.875, 2, -3, -1.875, -0.75, 0.3125, 1.4375, 2.5625]]},
    {"name": "roll rank 1", "op": "roll", "args": [{"f": [9], "grad": true}, [4], [0]], "shape": [9], "out": [4.25, -3.75, 0.875, 5.5, -6.25, -1.625, 3, -5, -0.375], "grads": [[-1.875, 1.4375, -1.3125, 2, -0.75, -3, 0.3125, -2.4375, 0.875]]},
    {"name": "roll offset", "op": "roll", "args": [{"f": [5, 6], "view": [["narrow", 0, 1, 3]], "grad": true}, [2], [1]], "shape": [3, 6], "out": [2.125, -5.875, -3.75, 0.875, 5.5, -2.5, 4.625, -3.375, -1.25, 3.375, -4.625, 0, -5.5, -0.875, 1.25, 5.875, -2.125, 2.5], "grads": [[0, 0, 0, 0, 0, 0, -2.4375, 0.875, -1.875, 1.4375, -3, 0.3125, -0.75, 2.5625, -0.1875, -2.9375, -1.3125, 2, 0.9375, -1.8125, 1.5, -1.25, 0.375, -2.375, 0, 0, 0, 0, 0, 0]]},
    {"name": "roll expanded", "op": "roll", "args": [{"f": [1, 5], "view": [["expand", [3, 5]]], "grad": true}, [1, 2], [0, 1]], "shape": [3, 5], "out": [-5, -0.375, -6.25, -1.625, 3, -5, -0.375, -6.25, -1.625, 3, -5, -0.375, -6.25, -1.625, 3], "grads": [[-0.0625, -2.25, 1.625, -1.75, -3.9375]]},
    {"name": "roll rank 8", "op": "roll", "args": [{"f": [2, 3, 2, 2, 3, 2, 2, 2], "view": [["permute", [7, 0, 6, 1, 5, 2, 4, 3]]], "grad": true}, [1, 2, -1], [0, 3, 7]], "shape": [2, 2, 2, 3, 2, 2, 3, 2], "out": {"sum": 2.5, "weighted": 35.1534653}, "grads": [{"sum": -3.375, "weighted": 51.8768564}]},
    {"name": "roll odd size flat", "op": "roll", "args": [{"f": [37, 29], "grad": true}, [100]], "shape": [37, 29], "out": {"sum": 3.375, "weighted": -449.459777}, "grads": [{"sum": -4.6875, "weighted": -5.7447401}]},
    {"name": "repeat", "op": "repeat", "args": [{"f": [2, 3], "grad": true}, [2, 3]], "shape": [4, 9], "out": [-6.25, -1.625, 3, -6.25, -1.625, 3, -6.25, -1.625, 3, -5, -0.375, 4.25, -5, -0.375, 4.25, -5, -0.375, 4.25, -6.25, -1.625, 3, -6.25, -1.625, 3, -6.25, -1.625, 3, -5, -0.375, 4.25, -5, -0.375, 4.25, -5, -0.375, 4.25], "grads": [[-3.8125, -2.125, -0.4375, -0.75, 0.9375, -3.4375]]},
    {"name": "repeat leading", "op": "repeat", "args": [{"f": [2, 3], "grad": true}, [2, 1, 2]], "shape": [2, 2, 6], "out": [-6.25, -1.625, 3, -6.25, -1.625, 3, -5, -0.375, 4.25, -5, -0.375, 4.25, -6.25, -1.625, 3, -6.25, -1.625, 3, -5, -0.375, 4.25, -5, -0.375, 4.25], "grads": [[-3.5625, -2.4375, -1.3125, 3.1875, -1.75, -0.625]]},
    {"name": "repeat ones", "op": "repeat", "args": [{"f": [2, 3], "grad": true}, [1, 1]], "shape": [2, 3], "out": [-6.25, -1.625, 3, -5, -0.375, 4.25], "grads": [[-3, 0.3125, -2.4375, 0.875, -1.875, 1.4375]]},
    {"name": "repeat size-1 dim", "op": "repeat", "args": [{"f": [1, 3], "grad": true}, [4, 2]], "shape": [4, 6], "out": [-6.25, -1.625, 3, -6.25, -1.625, 3, -6.25, -1.625, 3, -6.25, -1.625, 3, -6.25, -1.625, 3, -6.25, -1.625, 3, -6.25, -1.625, 3, -6.25, -1.625, 3], "grads": [[-0.375, -4.1875, -1.9375]]},
    {"name": "repeat transposed", "op": "repeat", "args": [{"f": [3, 2], "view": [["t"]], "grad": true}, [2, 2]], "shape": [4, 6], "out": [-6.25, 3, -0.375, -6.25, 3, -0.375, -1.625, -5, 4.25, -1.625, -5, 4.25, -6.25, 3, -0.375, -6.25, 3, -0.375, -1.625, -5, 4.25, -1.625, -5, 4.25], "grads": [[-3.5625, 3.1875, -2.4375, -1.75, -1.3125, -0.625]]},
    {"name": "repeat offset", "op": "repeat", "args": [{"f": [4, 5], "view": [["narrow", 1, 1, 3]], "grad": true}, [1, 3]], "shape": [4, 9], "out": [-1.625, 3, -5, -1.625, 3, -5, -1.625, 3, -5, -3.75, 0.875, 5.5, -3.75, 0.875, 5.5, -3.75, 0.875, 5.5, -5.875, -1.25, 3.375, -5.875, -1.25, 3.375, -5.875, -1.25, 3.375, 4.625, -3.375, 1.25, 4.625, -3.375, 1.25, 4.625, -3.375, 1.25], "grads": [[0, -3.4375, 0.4375, -1.75, 0, 0, 1.125, -1.0625, -3.25, 0, 0, -0.375, -2.5625, 1.3125, 0, 0, -1.875, 2, -0.1875, 0]]},
    {"name": "repeat rank 1", "op": "repeat", "args": [{"f": [4], "grad": true}, [3]], "shape": [12], "out": [-6.25, -1.625, 3, -5, -6.25, -1.625, 3, -5, -6.25, -1.625, 3, -5], "grads": [[-5.625, 4.3125, -3.9375, -0.0625]]},
    {"name": "repeat rank 4", "op": "repeat", "args": [{"f": [2, 1, 3, 2], "grad": true}, [1, 2, 1, 2]], "shape": [2, 2, 3, 4], "out": [-6.25, -1.625, -6.25, -1.625, 3, -5, 3, -5, -0.375, 4.25, -0.375, 4.25, -6.25, -1.625, -6.25, -1.625, 3, -5, 3, -5, -0.375, 4.25, -0.375, 4.25, -3.75, 0.875, -3.75, 0.875, 5.5, -2.5, 5.5, -2.5, 2.125, -5.875, 2.125, -5.875, -3.75, 0.875, -3.75, 0.875, 5.5, -2.5, 5.5, -2.5, 2.125, -5.875, 2.125, -5.875], "grads": [[-4.125, -3, 0.375, 1.5, -1.1875, -0.0625, -1.375, -0.25, 3.125, 4.25, -4.5, -3.375]]},
    {"name": "repeat rank 8", "op": "repeat", "args": [{"f": [2, 1, 2, 1, 2, 1, 2, 1], "grad": true}, [1, 3, 1, 2, 1, 1, 1, 2]], "shape": [2, 3, 2, 2, 2, 1, 2, 2], "out": {"sum": -145.5, "weighted": -133.980198}, "grads": [[2.3125, -3.0625, -8.4375, -1.6875, -4.3125, 2.4375, 9.1875, 3.8125, 5, -0.375, -5.75, -5.0625, -7.6875, -0.9375, 5.8125, 6.5]]},
    {"name": "repeat zero", "op": "repeat", "args": [{"f": [2, 3], "grad": true}, [0, 2]], "shape": [0, 6], "out": [], "grads": [[0, 0, 0, 0, 0, 0]]},
    {"name": "tile", "op": "tile", "args": [{"f": [2, 3], "grad": true}, [2]], "shape": [2, 6], "out": [-6.25, -1.625, 3, -6.25, -1.625, 3, -5, -0.375, 4.25, -5, -0.375, 4.25], "grads": [[-2.125, -1.5625, -1, 1.25, 1.8125, -3.6875]]},
    {"name": "tile more dims", "op": "tile", "args": [{"f": [2, 3], "grad": true}, [2, 1, 2]], "shape": [2, 2, 6], "out": [-6.25, -1.625, 3, -6.25, -1.625, 3, -5, -0.375, 4.25, -5, -0.375, 4.25, -6.25, -1.625, 3, -6.25, -1.625, 3, -5, -0.375, 4.25, -5, -0.375, 4.25], "grads": [[-3.5625, -2.4375, -1.3125, 3.1875, -1.75, -0.625]]},
    {"name": "repeatInterleave dim 0", "op": "repeatInterleave", "args": [{"f": [2, 3], "grad": true}, 2, 0], "shape": [4, 3], "out": [-6.25, -1.625, 3, -6.25, -1.625, 3, -5, -0.375, 4.25, -5, -0.375, 4.25], "grads": [[-2.125, -1.5625, -1, 1.25, 1.8125, -3.6875]]},
    {"name": "repeatInterleave dim 1", "op": "repeatInterleave", "args": [{"f": [2, 3], "grad": true}, 3, 1], "shape": [2, 9], "out": [-6.25, -6.25, -6.25, -1.625, -1.625, -1.625, 3, 3, 3, -5, -5, -5, -0.375, -0.375, -0.375, 4.25, 4.25, 4.25], "grads": [[-5.125, 0.4375, -0.0625, -0.5625, -1.0625, -1.5625]]},
    {"name": "repeatInterleave negative dim", "op": "repeatInterleave", "args": [{"f": [2, 3, 2], "grad": true}, 2, -1], "shape": [2, 3, 4], "out": [-6.25, -6.25, -1.625, -1.625, 3, 3, -5, -5, -0.375, -0.375, 4.25, 4.25, -3.75, -3.75, 0.875, 0.875, 5.5, 5.5, -2.5, -2.5, 2.125, 2.125, -5.875, -5.875], "grads": [[-2.6875, -1.5625, -0.4375, 0.6875, 1.8125, -3.125, -2, -0.875, 0.25, 1.375, 2.5, -2.4375]]},
    {"name": "repeatInterleave flat", "op": "repeatInterleave", "args": [{"f": [2, 3], "grad": true}, 2], "shape": [12], "out": [-6.25, -6.25, -1.625, -1.625, 3, 3, -5, -5, -0.375, -0.375, 4.25, 4.25], "grads": [[-2.6875, -1.5625, -0.4375, 0.6875, 1.8125, -3.125]]},
    {"name": "repeatInterleave transposed", "op": "repeatInterleave", "args": [{"f": [3, 2], "view": [["t"]], "grad": true}, 2, 1], "shape": [2, 6], "out": [-6.25, -6.25, 3, 3, -0.375, -0.375, -1.625, -1.625, -5, -5, 4.25, 4.25], "grads": [[-2.6875, 0.6875, -1.5625, 1.8125, -0.4375, -3.125]]},
    {"name": "repeatInterleave rank 1", "op": "repeatInterleave", "args": [{"f": [5], "grad": true}, 3, 0], "shape": [15], "out": [-6.25, -6.25, -6.25, -1.625, -1.625, -1.625, 3, 3, 3, -5, -5, -5, -0.375, -0.375, -0.375], "grads": [[-5.125, 0.4375, -0.0625, -0.5625, -1.0625]]},
    {"name": "repeatInterleave rank 4", "op": "repeatInterleave", "args": [{"f": [2, 3, 1, 2], "grad": true}, 2, 2], "shape": [2, 3, 2, 2], "out": [-6.25, -1.625, -6.25, -1.625, 3, -5, 3, -5, -0.375, 4.25, -0.375, 4.25, -3.75, 0.875, -3.75, 0.875, 5.5, -2.5, 5.5, -2.5, 2.125, -5.875, 2.125, -5.875], "grads": [[-5.4375, 1.1875, -3.1875, 3.4375, -0.9375, -0.375, 1.3125, -4.1875, 3.5625, -1.9375, -0.25, 0.3125]]},
    {"name": "tile rank 1", "op": "tile", "args": [{"f": [3], "grad": true}, [2, 2]], "shape": [2, 6], "out": [-6.25, -1.625, 3, -6.25, -1.625, 3, -6.25, -1.625, 3, -6.25, -1.625, 3], "grads": [[-0.875, 0.25, -4.6875]]},
    {"name": "repeatInterleave zero", "op": "repeatInterleave", "args": [{"f": [2, 3], "grad": true}, 0, 1], "shape": [2, 0], "out": [], "grads": [[0, 0, 0, 0, 0, 0]]},
    {"name": "permute", "op": "permute", "args": [{"f": [2, 3, 4], "grad": true}, [2, 0, 1]], "shape": [4, 2, 3], "out": [-6.25, -0.375, 5.5, -1.25, 4.625, -2.125, -1.625, 4.25, -2.5, 3.375, -3.375, 2.5, 3, -3.75, 2.125, -4.625, 1.25, -5.5, -5, 0.875, -5.875, 0, 5.875, -0.875], "grads": [[-3, -1.3125, 0.375, 2.0625, 0.3125, 2, -2.375, -0.6875, -2.4375, -0.75, 0.9375, 2.625, 0.875, 2.5625, -1.8125, -0.125, -1.875, -0.1875, 1.5, -2.875, 1.4375, -2.9375, -1.25, 0.4375]]},
    {"name": "permute negative", "op": "permute", "args": [{"f": [2, 3, 4], "grad": true}, [-1, -3, -2]], "shape": [4, 2, 3], "out": [-6.25, -0.375, 5.5, -1.25, 4.625, -2.125, -1.625, 4.25, -2.5, 3.375, -3.375, 2.5, 3, -3.75, 2.125, -4.625, 1.25, -5.5, -5, 0.875, -5.875, 0, 5.875, -0.875], "grads": [[-3, -1.3125, 0.375, 2.0625, 0.3125, 2, -2.375, -0.6875, -2.4375, -0.75, 0.9375, 2.625, 0.875, 2.5625, -1.8125, -0.125, -1.875, -0.1875, 1.5, -2.875, 1.4375, -2.9375, -1.25, 0.4375]]},
    {"name": "permute rank 8", "op": "permute", "args": [{"f": [2, 3, 2, 2, 3, 2, 2, 2], "grad": true}, [7, 0, 6, 1, 5, 2, 4, 3]], "shape": [2, 2, 2, 3, 2, 2, 3, 2], "out": {"sum": 2.5, "weighted": 10.6769802}, "grads": [{"sum": -3.375, "weighted": 6.97029703}]},
    {"name": "permute offset", "op": "permute", "args": [{"f": [3, 4, 5], "view": [["narrow", 1, 1, 2]], "grad": true}, [1, 2, 0]], "shape": [2, 5, 3], "out": [4.25, -4.25, -0.125, -3.75, 0.375, 4.5, 0.875, 5, -3.5, 5.5, -3, 1.125, -2.5, 1.625, 5.75, 2.125, 6.25, -2.25, -5.875, -1.75, 2.375, -1.25, 2.875, -5.625, 3.375, -5.125, -1, -4.625, -0.5, 3.625], "grads": [{"sum": -7.0625, "weighted": -7.41491337}]},
    {"name": "movedim", "op": "movedim", "args": [{"f": [2, 3, 4], "grad": true}, 0, 2], "shape": [3, 4, 2], "out": [-6.25, -1.25, -1.625, 3.375, 3, -4.625, -5, 0, -0.375, 4.625, 4.25, -3.375, -3.75, 1.25, 0.875, 5.875, 5.5, -2.125, -2.5, 2.5, 2.125, -5.5, -5.875, -0.875], "grads": [[-3, -2.4375, -1.875, -1.3125, -0.75, -0.1875, 0.375, 0.9375, 1.5, 2.0625, 2.625, -2.875, 0.3125, 0.875, 1.4375, 2, 2.5625, -2.9375, -2.375, -1.8125, -1.25, -0.6875, -0.125, 0.4375]]},
    {"name": "movedim lists", "op": "movedim", "args": [{"f": [2, 3, 4, 5], "grad": true}, [0, 1], [3, -2]], "shape": [4, 5, 3, 2], "out": {"sum": -9.625, "weighted": -5.67883663}, "grads": [{"sum": -6.9375, "weighted": -2.8332302}]},
    {"name": "moveaxis", "op": "moveaxis", "args": [{"f": [2, 3, 4], "grad": true}, -1, 0], "shape": [4, 2, 3], "out": [-6.25, -0.375, 5.5, -1.25, 4.625, -2.125, -1.625, 4.25, -2.5, 3.375, -3.375, 2.5, 3, -3.75, 2.125, -4.625, 1.25, -5.5, -5, 0.875, -5.875, 0, 5.875, -0.875], "grads": [[-3, -1.3125, 0.375, 2.0625, 0.3125, 2, -2.375, -0.6875, -2.4375, -0.75, 0.9375, 2.625, 0.875, 2.5625, -1.8125, -0.125, -1.875, -0.1875, 1.5, -2.875, 1.4375, -2.9375, -1.25, 0.4375]]},
    {"name": "swapaxes", "op": "swapaxes", "args": [{"f": [2, 3, 4], "grad": true}, 0, 2], "shape": [4, 3, 2], "out": [-6.25, -1.25, -0.375, 4.625, 5.5, -2.125, -1.625, 3.375, 4.25, -3.375, -2.5, 2.5, 3, -4.625, -3.75, 1.25, 2.125, -5.5, -5, 0, 0.875, 5.875, -5.875, -0.875], "grads": [[-3, -1.3125, 0.375, 2.0625, -2.4375, -0.75, 0.9375, 2.625, -1.875, -0.1875, 1.5, -2.875, 0.3125, 2, -2.375, -0.6875, 0.875, 2.5625, -1.8125, -0.125, 1.4375, -2.9375, -1.25, 0.4375]]},
    {"name": "swapdims", "op": "swapdims", "args": [{"f": [2, 3, 4], "grad": true}, -1, 1], "shape": [2, 4, 3], "out": [-6.25, -0.375, 5.5, -1.625, 4.25, -2.5, 3, -3.75, 2.125, -5, 0.875, -5.875, -1.25, 4.625, -2.125, 3.375, -3.375, 2.5, -4.625, 1.25, -5.5, 0, 5.875, -0.875], "grads": [[-3, 0.875, -1.3125, 2.5625, 0.3125, -1.875, 2, -0.1875, -2.4375, 1.4375, -0.75, -2.9375, 0.375, -1.8125, 2.0625, -0.125, -2.375, 1.5, -0.6875, -2.875, 0.9375, -1.25, 2.625, 0.4375]]},
    {"name": "unflatten", "op": "unflatten", "args": [{"f": [2, 12], "grad": true}, 1, [3, -1]], "shape": [2, 3, 4], "out": [-6.25, -1.625, 3, -5, -0.375, 4.25, -3.75, 0.875, 5.5, -2.5, 2.125, -5.875, -1.25, 3.375, -4.625, 0, 4.625, -3.375, 1.25, 5.875, -2.125, 2.5, -5.5, -0.875], "grads": [[-3, 0.3125, -2.4375, 0.875, -1.875, 1.4375, -1.3125, 2, -0.75, 2.5625, -0.1875, -2.9375, 0.375, -2.375, 0.9375, -1.8125, 1.5, -1.25, 2.0625, -0.6875, 2.625, -0.125, -2.875, 0.4375]]},
    {"name": "unflatten transposed", "op": "unflatten", "args": [{"f": [6, 4], "view": [["t"]], "grad": true}, 1, [2, 3]], "shape": [4, 2, 3], "out": [-6.25, -0.375, 5.5, -1.25, 4.625, -2.125, -1.625, 4.25, -2.5, 3.375, -3.375, 2.5, 3, -3.75, 2.125, -4.625, 1.25, -5.5, -5, 0.875, -5.875, 0, 5.875, -0.875], "grads": [[-3, -1.3125, 0.375, 2.0625, 0.3125, 2, -2.375, -0.6875, -2.4375, -0.75, 0.9375, 2.625, 0.875, 2.5625, -1.8125, -0.125, -1.875, -0.1875, 1.5, -2.875, 1.4375, -2.9375, -1.25, 0.4375]]},
    {"name": "unflatten offset", "op": "unflatten", "args": [{"f": [3, 8], "view": [["narrow", 0, 1, 2]], "grad": true}, -1, [2, 2, 2]], "shape": [2, 2, 2, 2], "out": [5.5, -2.5, 2.125, -5.875, -1.25, 3.375, -4.625, 0, 4.625, -3.375, 1.25, 5.875, -2.125, 2.5, -5.5, -0.875], "grads": [[0, 0, 0, 0, 0, 0, 0, 0, -3, 0.3125, -2.4375, 0.875, -1.875, 1.4375, -1.3125, 2, -0.75, 2.5625, -0.1875, -2.9375, 0.375, -2.375, 0.9375, -1.8125]]},
    {"name": "broadcastTo", "op": "broadcastTo", "args": [{"f": [3, 1], "grad": true}, [2, 3, 4]], "shape": [2, 3, 4], "out": [-6.25, -6.25, -6.25, -6.25, -1.625, -1.625, -1.625, -1.625, 3, 3, 3, 3, -6.25, -6.25, -6.25, -6.25, -1.625, -1.625, -1.625, -1.625, 3, 3, 3, 3], "grads": [[-7.125, 1.875, -1.25]]},
    {"name": "contiguous transposed", "op": "contiguous", "args": [{"f": [3, 4], "view": [["t"]], "grad": true}], "shape": [4, 3], "out": [-6.25, -0.375, 5.5, -1.625, 4.25, -2.5, 3, -3.75, 2.125, -5, 0.875, -5.875], "grads": [[-3, 0.875, -1.3125, 2.5625, 0.3125, -1.875, 2, -0.1875, -2.4375, 1.4375, -0.75, -2.9375]]},
    {"name": "contiguous expanded", "op": "contiguous", "args": [{"f": [1, 4], "view": [["expand", [3, 4]]], "grad": true}], "shape": [3, 4], "out": [-6.25, -1.625, 3, -5, -6.25, -1.625, 3, -5, -6.25, -1.625, 3, -5], "grads": [[-5.625, 4.3125, -3.9375, -0.0625]]},
];


/** Runs `f` with `scatterAdd` always sorting its entries, as it does for large tensors. */
async function withSortedScatterAdd<T>(f: () => Promise<T>): Promise<T> {
    const saved = { ...scatterAddTuning };
    scatterAddTuning.maxLoopEntries = 0;
    scatterAddTuning.maxLoopWork = 0;
    try {
        return await f();
    } finally {
        Object.assign(scatterAddTuning, saved);
    }
}

// Ops whose output or gradient adds scattered values, which scans or sorts by size.
const scatterAddOps = ["gather", "indexSelect", "embedding", "scatterAdd", "scatterAdd_"];

async function runIndexCase(c: IndexCase): Promise<void> {
    const leaves: (Tensor | null)[] = [];
    const args = c.args.map((arg) => buildArg(arg, leaves));
    const output = caseOps[c.op](...args);
    expect(output.shape).toEqual(c.shape);
    await expectMatches(output, c.out);
    if (c.grads === undefined) {
        return;
    }
    const n = c.shape.reduce((a, b) => a * b, 1);
    output.mul(tensor(caseWeights(n)).reshape(c.shape)).sum().backward();
    for (let i = 0; i < c.grads.length; i++) {
        const expected = c.grads[i];
        if (expected !== null) {
            await expectMatches(leaves[i]!.grad!, expected);
        }
    }
}

for (const c of indexCases) {
    test(`index op case: ${c.name}`, () => runIndexCase(c));
    if (scatterAddOps.includes(c.op)) {
        test(`index op case, sorted: ${c.name}`, () => withSortedScatterAdd(() => runIndexCase(c)));
    }
}

// Expected geometry and values below come from PyTorch.
const viewHelperCases: { [name: string]: { shape: number[]; strides: number[]; offset: number; contiguous: boolean; affine: number[]; sum: number[]; matmul: number[] } } = {"permute": {"shape": [4, 2, 2], "strides": [1, 12, 4], "offset": 4, "contiguous": false, "affine": [0.25, 12.0, 10.25, -3.25, 9.5, -4.0, -5.75, 6.0, -6.5, 5.25, 3.5, -10.0, 2.75, -10.75, 12.75, -0.75], "sum": [5.125, 2.5, 1.75, -0.875, -1.625, -4.25, -5.0, 5.0], "matmul": [-12.578125, -0.7265625, 11.125, -9.140625, -3.359375, 2.421875, -7.03125, -2.984375, 1.0625, 4.296875, 2.2734375, 0.25, 6.40625, 2.6484375, -1.109375, 9.84375, 0.015625, -9.8125, 11.953125, 0.390625, -11.171875, -16.171875, -4.609375, 6.953125]}, "movedim": {"shape": [2, 4, 2], "strides": [4, 1, 12], "offset": 4, "contiguous": false, "affine": [0.25, 10.25, 9.5, -5.75, -6.5, 3.5, 2.75, 12.75, 12.0, -3.25, -4.0, 6.0, 5.25, -10.0, -10.75, -0.75], "sum": [4.25, 0.875, -2.5, 6.75, 3.375, 0.0, -3.375, -6.75], "matmul": [-10.390625, -0.5625, 9.265625, -4.84375, -2.8203125, -0.796875, 8.59375, 2.8125, -2.96875, -17.421875, -1.8125, 13.796875, -11.875, -4.0703125, 3.734375, 1.5625, 1.5625, 1.5625, 7.109375, -0.6953125, -8.5, 20.546875, 4.9375, -10.671875]}, "swapaxes": {"shape": [2, 2, 4], "strides": [4, 12, 1], "offset": 4, "contiguous": false, "affine": [0.25, 9.5, -6.5, 2.75, 10.25, -5.75, 3.5, 12.75, 12.0, -4.0, 5.25, -10.75, -3.25, 6.0, -10.0, -0.75], "sum": [1.0, 8.375, -0.75, -6.0], "matmul": [-9.453125, -0.4921875, 8.46875, -6.015625, -3.125, -0.234375, -10.9375, -4.0, 2.9375, 0.390625, 1.2578125, 2.125]}, "unflatten": {"shape": [2, 2, 3], "strides": [6, 3, 1], "offset": 6, "contiguous": true, "affine": [-6.5, 2.75, 12.0, -4.0, 5.25, -10.75, -1.5, 7.75, -8.25, 1.0, 10.25, -5.75], "sum": [2.625, -6.25, -2.5, 1.25], "matmul": [9.53125, 2.8828125, -3.765625, 2.5, 1.6328125, 0.765625, -4.53125, 0.3828125, 5.296875, -11.5625, -0.8671875, 9.828125]}, "broadcastTo": {"shape": [2, 3, 4], "strides": [0, 1, 0], "offset": 0, "contiguous": false, "affine": [-11.5, -11.5, -11.5, -11.5, -2.25, -2.25, -2.25, -2.25, 7.0, 7.0, 7.0, 7.0, -11.5, -11.5, -11.5, -11.5, -2.25, -2.25, -2.25, -2.25, 7.0, 7.0, 7.0, 7.0], "sum": [-25.0, -6.5, 12.0, -25.0, -6.5, 12.0], "matmul": [35.15625, 6.25, -22.65625, 9.140625, 1.625, -5.890625, -16.875, -3.0, 10.875, 35.15625, 6.25, -22.65625, 9.140625, 1.625, -5.890625, -16.875, -3.0, 10.875]}, "expandAs": {"shape": [2, 3, 4], "strides": [0, 1, 0], "offset": 0, "contiguous": false, "affine": [-11.5, -11.5, -11.5, -11.5, -2.25, -2.25, -2.25, -2.25, 7.0, 7.0, 7.0, 7.0, -11.5, -11.5, -11.5, -11.5, -2.25, -2.25, -2.25, -2.25, 7.0, 7.0, 7.0, 7.0], "sum": [-25.0, -6.5, 12.0, -25.0, -6.5, 12.0], "matmul": [35.15625, 6.25, -22.65625, 9.140625, 1.625, -5.890625, -16.875, -3.0, 10.875, 35.15625, 6.25, -22.65625, 9.140625, 1.625, -5.890625, -16.875, -3.0, 10.875]}};

test("view helpers share storage and keep PyTorch's geometry", async () => {
    const base = tensor(caseValues(24)).reshape([2, 3, 4]);
    const x = base.narrow(1, 1, 2);
    const other = tensor(caseValues(24)).reshape([4, 6]);
    const column = tensor(caseValues(3)).reshape([3, 1]);
    const w = tensor(caseValues(6)).reshape([2, 3]).mul(0.5);
    const results: [string, Tensor, Tensor][] = [
        ["permute", x.permute(2, 0, 1), base],
        ["movedim", x.movedim(0, -1), base],
        ["swapaxes", x.swapaxes(0, 1), base],
        ["unflatten", other.narrow(0, 1, 2).unflatten(1, [2, 3]), other],
        ["broadcastTo", column.broadcastTo([2, 3, 4]), column],
        ["expandAs", column.expandAs(ones([2, 3, 4])), column],
    ];
    for (const [name, y, root] of results) {
        const expected = viewHelperCases[name];
        expect(y.sharesStorageWith(root)).toBe(true);
        expect(y.shape).toEqual(expected.shape);
        expect(y.strides).toEqual(expected.strides);
        expect(y.storageOffset).toBe(expected.offset);
        expect(y.isContiguous).toBe(expected.contiguous);
        await expectMatches(y.mul(2).add(1), expected.affine);
        await expectMatches(y.sum(-1), expected.sum);
        await expectMatches(y.index("...", [null, 2]).matmul(w), expected.matmul);
    }
});

test("permute and flip accept dims as arguments or one array", async () => {
    const x = tensor(caseValues(24)).reshape([2, 3, 4]);
    expect(x.permute(2, 0, 1).strides).toEqual(x.permute([2, 0, 1]).strides);
    expect(await x.flip(0, 2).toArrayAsync()).toEqual(await x.flip([0, 2]).toArrayAsync());
    expect(await x.repeat(1, 2, 1).toArrayAsync()).toEqual(await x.repeat([1, 2, 1]).toArrayAsync());
});

test("contiguous returns a contiguous tensor itself, at any offset", async () => {
    const x = tensor(caseValues(12)).reshape([4, 3]);
    expect(x.contiguous()).toBe(x);
    const slice = x.narrow(0, 1, 2);
    expect(slice.storageOffset).toBe(3);
    const same = slice.contiguous();
    expect(same).toBe(slice);
    expect(same.node).toBe(slice.node);
    const copy = x.t().contiguous();
    expect(copy).not.toBe(x);
    expect(copy.isContiguous).toBe(true);
    expect(copy.node.node).toBeInstanceOf(KernelNode);
    expect(() => x.t().contiguous("preserveFormat")).toThrow("unsupported memory format");
});

test("out-of-range indices read 0 and are skipped by scatters", async () => {
    const x = tensor(caseValues(6)).reshape([2, 3]);
    const index = tensor({ data: [[0, 5, -1], [2, 3, 1]], dtype: "int32" });
    await expectMatches(x.gather(1, index), [-6.25, 0.0, -0.0, 4.25, 0.0, -0.375]);
    const scatterIndex = tensor({ data: [[0, 5], [-1, 2]], dtype: "int32" });
    const src = tensor(caseValues(4)).reshape([2, 2]).mul(3);
    await expectMatches(x.scatter(1, scatterIndex, src), [-18.75, -1.625, 3.0, -5.0, -0.375, -15.0]);
    await expectMatches(x.scatterAdd(1, scatterIndex, src), [-25.0, -1.625, 3.0, -5.0, -0.375, -10.75]);
    const many = tensor({ data: Array.from({ length: 40 }, (_, j) => ((j % 20) * 5) % 7 - 2), dtype: "int32" }).reshape([2, 20]);
    await expectMatches(x.scatterAdd(1, many, tensor(caseValues(40)).reshape([2, 20])), [-6.625, 3.5, 11.875, -9.75, -8.125, 0.25]);
    const weight = tensor({ data: caseValues(15), requiresGrad: true });
    const looked = embedding(tensor({ data: [0, 7, -2, 1, 1], dtype: "int32" }), weight.reshape([5, 3]));
    await expectMatches(looked, [-6.25, -1.625, 3.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -5.0, -0.375, 4.25, -5.0, -0.375, 4.25]);
    looked.mul(tensor(caseWeights(15)).reshape([5, 3])).sum().backward();
    await expectMatches(weight.grad!, [-3.0, 0.3125, -2.4375, 2.9375, -2.5625, -2.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]);
});


test("index ops reject float and int64 indices", () => {
    const x = tensor([[1, 2], [3, 4]]);
    const f = tensor([[0, 1], [1, 0]]);
    expect(() => x.gather(1, f)).toThrow("gather(): Expected dtype int32 for index, got float32");
    expect(() => x.indexSelect(0, tensor([0, 1]))).toThrow("indexSelect(): Expected dtype int32 for index, got float32");
    expect(() => x.scatter(1, f, x)).toThrow("scatter(): Expected dtype int32 for index, got float32");
    expect(() => x.scatter_(1, f, 0)).toThrow("scatter(): Expected dtype int32 for index, got float32");
    expect(() => x.scatterAdd(1, f, x)).toThrow("scatterAdd(): Expected dtype int32 for index, got float32");
    expect(() => x.scatterAdd_(1, f, x)).toThrow("scatterAdd(): Expected dtype int32 for index, got float32");
    expect(() => embedding(tensor([0, 1]), x)).toThrow("embedding(): Expected dtype int32 for indices, got float32");
    expect(() => tensor({ data: [0, 1], dtype: "int64" })).toThrow("Invalid dtype \"int64\"");
});

// Messages follow PyTorch's.
test("index ops and view helpers reject bad dims and shapes", () => {
    const x = tensor(caseValues(6)).reshape([2, 3]);
    const index = (data: number[][] | number[]) => tensor({ data, dtype: "int32" });
    expect(() => x.gather(2, index([[0], [1]]))).toThrow("Dimension out of range (expected to be in range of [-2, 2), but got 2)");
    expect(() => x.gather(1, index([0, 1]))).toThrow("Index tensor must have the same number of dimensions as input tensor");
    expect(() => x.gather(1, index([[0], [1], [2]]))).toThrow("Size does not match at dimension 0 expected index [3,1] to be smaller than self [2,3] apart from dimension 1");
    expect(() => x.indexSelect(1, index([[0]]))).toThrow("index_select(): Index is supposed to be a vector");
    expect(() => x.indexSelect(-3, index([0]))).toThrow("Dimension out of range (expected to be in range of [-2, 2), but got -3)");
    expect(() => x.scatter(1, index([0, 1]), x)).toThrow("Index tensor must have the same number of dimensions as self tensor");
    expect(() => x.scatter(1, index([[0, 1], [1, 0]]), x.narrow(1, 0, 1))).toThrow(
        "Expected index [2,2] to be smaller than self [2,3] apart from dimension 1 and to be smaller size than src [2,1]"
    );
    expect(() => x.scatterAdd(1, index([[0], [1], [2]]), ones([3, 1]))).toThrow(
        "Expected index [3,1] to be smaller than self [2,3] apart from dimension 1 and to be smaller size than src [3,1]"
    );
    expect(() => x.scatter(1, index([[0], [1], [2]]), 1)).toThrow("Expected index [3,1] to be smaller than self [2,3] apart from dimension 1");
    expect(() => x.expand([2, 2, 3]).scatter_(1, tensor({ data: [[[0]], [[1]]], dtype: "int32" }), 1)).toThrow("more than one element of the written-to tensor refers to a single memory location");
    expect(() => tensor({ data: [1, 2], requiresGrad: true }).scatter_(0, index([0]), 1)).toThrow("in-place operation");
    expect(() => x.flip(0, 0)).toThrow("dim 0 appears multiple times in the list of dims");
    expect(() => x.flip(2)).toThrow("Dimension out of range (expected to be in range of [-2, 2), but got 2)");
    expect(() => x.roll([1, 2], 0)).toThrow("shifts and dimensions must align. shifts: 2, dims:1");
    expect(() => x.roll([1, 2])).toThrow("shifts and dimensions must align. shifts: 2, dims:0");
    expect(() => x.roll([])).toThrow("`shifts` required");
    expect(() => x.roll(1, 2)).toThrow("Dimension out of range (expected to be in range of [-2, 2), but got 2)");
    expect(() => x.repeat(2)).toThrow("Number of dimensions of repeat dims can not be smaller than number of dimensions of tensor");
    expect(() => x.repeat(2, -1)).toThrow("repeats must be non-negative integers");
    expect(() => x.repeatInterleave(-1)).toThrow("Repeats must be non-negative");
    expect(() => x.repeatInterleave(2, 2)).toThrow("Dimension out of range (expected to be in range of [-2, 2), but got 2)");
    expect(() => x.permute(0)).toThrow("number of dimensions in the tensor input does not match the length of the desired ordering of dimensions i.e. input.dim() = 2 is not equal to len(dims) = 1");
    expect(() => x.permute(0, 0)).toThrow("permute(): duplicate dims are not allowed.");
    expect(() => x.permute(0, 2)).toThrow("Dimension out of range (expected to be in range of [-2, 2), but got 2)");
    expect(() => x.movedim([0, 1], [0])).toThrow("movedim: Invalid source or destination dims: source ([0,1] dims) should contain the same number of dims as destination ([0] dims)");
    expect(() => x.movedim([0, 0], [0, 1])).toThrow("movedim: repeated dim in `source` ([0,0])");
    expect(() => x.movedim([0, 1], [1, 1])).toThrow("movedim: repeated dim in `destination` ([1,1])");
    expect(() => x.unflatten(1, [])).toThrow("unflatten: sizes must be non-empty");
    expect(() => x.unflatten(1, [2, 2])).toThrow("unflatten: Provided sizes [2,2] don't multiply up to the size of dim 1 (3) in the input tensor");
    expect(() => x.unflatten(1, [-1, -1])).toThrow("unflatten: only one dimension can be inferred");
    expect(() => x.broadcastTo([3, 3])).toThrow("Cannot expand tensor");
    expect(() => embedding(index([0]), x, 2)).toThrow("Padding_idx must be within num_embeddings");
    expect(() => embedding(index([0]), x, -3)).toThrow("Padding_idx must be within num_embeddings");
    expect(() => embedding(index([0]), x.reshape([6]))).toThrow("'weight' must be 2-D");
});

async function expectRepeatedRunsIdentical(): Promise<void> {
    // Values of very different magnitudes round differently in each summation order.
    const n = 300;
    const values = Array.from({ length: n }, (_, i) => (i % 3 === 0 ? 1e6 : 0.1) * (i % 2 === 0 ? 1 : -1) + i * 1e-3);
    const index = tensor({ data: Array.from({ length: n }, (_, i) => (i * i) % 3), dtype: "int32" });
    const runs: number[][] = [];
    for (let run = 0; run < 3; run++) {
        const src = tensor(values);
        const summed = ones([3]).scatterAdd(0, index, src);
        const table = tensor({ data: Array.from({ length: 6 }, (_, i) => i), requiresGrad: true });
        const selected = table.reshape([3, 2]).indexSelect(0, index);
        selected.mul(tensor(values.flatMap((v) => [v, -v])).reshape([n, 2])).sum().backward();
        const weight = tensor({ data: Array.from({ length: 6 }, (_, i) => i), requiresGrad: true });
        const looked = embedding(index.reshape([20, 15]), weight.reshape([3, 2]));
        looked.mul(tensor(values.flatMap((v) => [-v, v])).reshape([20, 15, 2])).sum().backward();
        runs.push([
            ...flatValues(await summed.toArrayAsync()),
            ...flatValues(await table.grad!.toArrayAsync()),
            ...flatValues(await weight.grad!.toArrayAsync()),
        ]);
    }
    expect(runs[1]).toEqual(runs[0]);
    expect(runs[2]).toEqual(runs[0]);
}

test("repeated scatterAdd, indexSelect and embedding gradients are bitwise identical", () => expectRepeatedRunsIdentical());

test("repeated sorted scatterAdd, indexSelect and embedding gradients are bitwise identical", () =>
    withSortedScatterAdd(() => expectRepeatedRunsIdentical()));
