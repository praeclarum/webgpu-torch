import { ones } from "./factories";
import { LinearFunction } from "./functions_artisanal";
import { tensor, conv2d } from "./ops_artisanal";
import { Tensor } from "./tensor";
import { ViewNode } from "./graph";

test("create tensor with storage and dtype", () => {
    const tensor = new Tensor([10, 20, 30], "float32");
    expect(tensor).toBeInstanceOf(Tensor);
    expect(tensor.dtype).toBe("float32");
});

test("can toggle requiresGrad", () => {
    const tensor = new Tensor([10, 20, 30], "float32");
    expect(tensor.requiresGrad).toBe(false);
    tensor.requiresGrad = true;
    expect(tensor.requiresGrad).toBe(true);
});

test("linear forward", async () => {
    const input = tensor([[3]]);
    const weight = tensor([[10], [11]]);
    const bias = tensor([1000, 10000]);
    const output = LinearFunction.apply(input, weight, bias);
    const expected = [[3 * 10 + 1000, 3 * 11 + 10000]];
    expect(output.shape).toEqual([1, 2]);
    expect(await output.toArrayAsync()).toEqual(expected);
});

test("abs backwards", async () => {
    const input = new Tensor({ data: [-3], requiresGrad: true });
    const output = input.abs();
    output.backward();
    expect(input.grad).not.toBeNull();
    expect(output.grad).not.toBeNull();
    expect(await input.grad!.toArrayAsync()).toEqual([-1]);
});

test("complete sum over 2D tensor", () => {
    const input = new Tensor(
        [
            [1, 2, 3],
            [4, 5, 6],
        ],
        "float32"
    );
    const sum = input.sum();
    expect(sum).toBeInstanceOf(Tensor);
    expect(sum.shape).toEqual([]);
});

test("tensor from json", () => {
    const x = tensor({
        data: [
            [1, 2, 3],
            [4, 5, 6],
        ],
        dtype: "float32",
    });
    expect(x.shape).toEqual([2, 3]);
    expect(x.dtype).toEqual("float32");
});

test("ones are all ones", async () => {
    const x = ones([2, 3]);
    expect(await x.toArrayAsync()).toEqual([
        [1, 1, 1],
        [1, 1, 1],
    ]);
});

test("tensor init", async () => {
    const a = tensor([
        [1, 2, 3],
        [4, 5, 6],
    ]);
    expect(await a.toArrayAsync()).toEqual([
        [1, 2, 3],
        [4, 5, 6],
    ]);
});

test("tensor readback respects transposed strides", async () => {
    const x = tensor([[1, 2, 3], [4, 5, 6]]).t();
    expect(await x.toArrayAsync()).toEqual([[1, 4], [2, 5], [3, 6]]);
});

test("tensor readback respects zero and non-unit strides", async () => {
    const broadcast = new Tensor({ data: [1, 2], shape: [2, 3], strides: [1, 0] });
    expect(await broadcast.toArrayAsync()).toEqual([[1, 1, 1], [2, 2, 2]]);
    const strided = new Tensor({ data: [1, 2, 3, 4, 5], shape: [3], strides: [2] });
    expect(await strided.toArrayAsync()).toEqual([1, 3, 5]);
    const repeated = new Tensor({ data: [7], shape: [3], strides: [0] });
    expect(await repeated.toArrayAsync()).toEqual([7, 7, 7]);
});

test("tensor readback respects logical shape", async () => {
    const data = [1, 2, 3, 4];
    expect(await new Tensor({ data, shape: [2], strides: [1] }).toArrayAsync()).toEqual([1, 2]);
    expect(await new Tensor({ data, shape: [0], strides: [1] }).toArrayAsync()).toEqual([]);
    expect(await new Tensor({ data, shape: [2, 0, 3], strides: [3, 3, 1] }).toArrayAsync()).toEqual([[], []]);
    expect(await new Tensor({ data, shape: [2, 2, 0], strides: [4, 2, 1] }).toArrayAsync()).toEqual([[[], []], [[], []]]);
    expect(await tensor([]).toArrayAsync()).toEqual([]);
    expect(await tensor(7).toArrayAsync()).toEqual(7);
    expect(await tensor([1, 2, 3]).toArrayAsync()).toEqual([1, 2, 3]);
});

test("tensor readback respects rank eight strides", async () => {
    const x = new Tensor({
        data: [1, 2, 3, 4],
        shape: [1, 1, 1, 1, 1, 1, 2, 2],
        strides: [0, 0, 0, 0, 0, 0, 1, 2],
    });
    expect(await x.toArrayAsync()).toEqual([[[[[[[[1, 3], [2, 4]]]]]]]]);
});

test("add_ vectors", async () => {
    const a = tensor([1, 2, 3]);
    const b = tensor([100, 200, 300]);
    a.add_(b);
    expect(await a.toArrayAsync()).toEqual([101, 202, 303]);
});

// test("add_ vectors with alpha", async () => {
//     const a = tensor([1, 2, 3]);
//     const b = tensor([100, 200, 300]);
//     a.add_(b, 5);
//     expect(await a.toArrayAsync()).toEqual([501, 1002, 1503]);
// });

test("matrix multiply", async () => {
    const a = tensor([
        [1, 2, 3],
        [4, 5, 6],
    ]);
    const b = tensor([
        [7, 8],
        [9, 10],
        [11, 12],
    ]);
    const c = a.mm(b);
    expect(await c.toArrayAsync()).toEqual([
        [58, 64],
        [139, 154],
    ]);
});

test("sum(x, n=3)", async () => {
    const n = 3;
    const xar: number[] = [];
    for (let i = 0; i < n; i++) {
        xar.push(i);
    }
    const x = tensor(xar);
    const sum = x.sum();
    expect(sum.shape).toEqual([]);
    expect(await sum.toArrayAsync()).toEqual((n * (n - 1)) / 2);
});

test("sum(x, n=911)", async () => {
    const n = 911;
    const xar: number[] = [];
    for (let i = 0; i < n; i++) {
        xar.push(i);
    }
    const x = tensor(xar);
    const sum = x.sum();
    expect(sum.shape).toEqual([]);
    expect(await sum.toArrayAsync()).toEqual((n * (n - 1)) / 2);
});

test("norm", async () => {
    const x = tensor([3, 4]);
    const norm = x.norm();
    expect(norm.shape).toEqual([]);
    expect(await norm.toArrayAsync()).toEqual(5);
});

test("conv2d", async () => {
    const image = tensor([
        [
            [
                [10, 0, 26, 64],
                [61, 90, 62, 54],
                [7, 85, 95, 86],
                [46, 0, 76, 37],
                [9, 31, 56, 64],
            ],
        ],
    ]);
    expect(image.shape).toEqual([1, 1, 5, 4]);
    const kernel = tensor([
        [
            [
                [15, 42, 14],
                [17, 31, 32],
                [4, 12, 0],
            ],
        ],
        [
            [
                [26, 10, 26],
                [25, 31, 48],
                [21, 42, 13],
            ],
        ],
    ]);
    expect(kernel.shape).toEqual([2, 1, 3, 3]);
    const conv = conv2d(image, kernel);
    expect(conv.shape).toEqual([1, 2, 3, 2]);
    expect(await conv.toArrayAsync()).toEqual([
        [
            [
                [7373, 8648],
                [11541, 12764],
                [8627, 10805],
            ],
            [
                [13179, 15581],
                [13422, 17235],
                [10519, 13363],
            ],
        ],
    ]);
});

test("batched conv2d", async () => {
    const image = tensor([
        [
            [
                [10, 0, 26, 64],
                [61, 90, 62, 54],
                [7, 85, 95, 86],
                [46, 0, 76, 37],
                [9, 31, 56, 64],
            ],
        ],
        [
            [
                [10, 0, 26, 64],
                [61, 90, 62, 54],
                [7, 85, 95, 86],
                [46, 0, 76, 37],
                [9, 31, 56, 64],
            ],
        ],
    ]);
    expect(image.shape).toEqual([2, 1, 5, 4]);
    const kernel = tensor([
        [
            [
                [15, 42, 14],
                [17, 31, 32],
                [4, 12, 0],
            ],
        ],
        [
            [
                [26, 10, 26],
                [25, 31, 48],
                [21, 42, 13],
            ],
        ],
    ]);
    expect(kernel.shape).toEqual([2, 1, 3, 3]);
    const conv = conv2d(image, kernel);
    expect(conv.shape).toEqual([2, 2, 3, 2]);
    expect(await conv.toArrayAsync()).toEqual([
        [
            [
                [7373, 8648],
                [11541, 12764],
                [8627, 10805],
            ],
            [
                [13179, 15581],
                [13422, 17235],
                [10519, 13363],
            ],
        ],
        [
            [
                [7373, 8648],
                [11541, 12764],
                [8627, 10805],
            ],
            [
                [13179, 15581],
                [13422, 17235],
                [10519, 13363],
            ],
        ],
    ]);
});

test("can perform pointwise unary on bigger than workgroup count", async () => {
    const input = ones(1594323);
    const output = input.relu();
    expect(output.shape).toEqual([1594323]);
});

test("add inplace", async () => {
    const a = tensor([1, 2, 3]);
    const b = tensor([100, 200, 300]);
    a.add_(b);
    expect(await a.toArrayAsync()).toEqual([101, 202, 303]);
});

test("add inplace with alpha", async () => {
    const a = tensor([1, 2, 3]);
    const b = tensor([100, 200, 300]);
    a.add_(b, 5);
    expect(await a.toArrayAsync()).toEqual([501, 1002, 1503]);
});

test("add scalar with alpha", async () => {
    const x = tensor([1, 2, 3]);
    const y = x.add(5);
    expect(await y.toArrayAsync()).toEqual([6, 7, 8]);
});

test("add scalar inplace with alpha", async () => {
    const x = tensor([1, 2, 3]);
    x.add_(5, 7);
    expect(await x.toArrayAsync()).toEqual([36, 37, 38]);
});

test("create with Uint8Array", async () => {
    const x = tensor({data:new Uint8Array([1, 2, 3, 4]), shape: [2, 2], dtype: "uint8"});
    expect(await x.toArrayAsync()).toEqual([[1, 2], [3, 4]]);
});

test("create with scalar", async () => {
    const x = tensor(42);
    expect(await x.toArrayAsync()).toEqual(42);
});

test("create with scalar and shape []", async () => {
    const x = tensor({data:42, shape: [], dtype: "int32"});
    expect(await x.toArrayAsync()).toEqual(42);
});

test("create with scalar and shape [1]", async () => {
    const x = tensor({data:42, shape: [1], dtype: "int32"});
    expect(await x.toArrayAsync()).toEqual([42]);
});

function stridedView(t: Tensor, shape: number[], strides: number[], storageOffset: number = 0): Tensor {
    return new Tensor(new ViewNode(t.node, { shape, strides, storageOffset }).getOutputRef(0));
}

// conv2d expected values below were computed with PyTorch (torch.nn.functional.conv2d).
function convTestValues(n: number, mul: number, mod: number, off: number): number[] {
    const result: number[] = [];
    for (let i = 0; i < n; i++) {
        result.push(((i * mul) % mod) - off);
    }
    return result;
}

test("conv2d honours transposed input strides", async () => {
    const image = tensor([[1, 2], [3, 4]]).t().unsqueeze(0).unsqueeze(0);
    const identity = tensor([[[[1]]]]);
    expect(await conv2d(image, identity).toArrayAsync()).toEqual([[[[1.0, 3.0], [2.0, 4.0]]]]);
});

test("conv2d honours transposed weight strides", async () => {
    const input = tensor([[[[1, 2], [3, 4]]]]);
    const weight = tensor([[1, 2], [3, 4]]).t().unsqueeze(0).unsqueeze(0);
    expect(await conv2d(input, weight).toArrayAsync()).toEqual([[[[29.0]]]]);
});

test("conv2d bias", async () => {
    const x = tensor([[[[1, 2], [3, 4]]]]);
    const w = tensor([[[[1]]]]);
    expect(await conv2d(x, w, tensor([10])).toArrayAsync()).toEqual([[[[11.0, 12.0], [13.0, 14.0]]]]);
});

test("conv2d stride changes output shape", () => {
    const x = tensor([[[[1, 2], [3, 4]]]]);
    const w = tensor([[[[1]]]]);
    expect(conv2d(x, w, undefined, 2).shape).toEqual([1, 1, 1, 1]);
});

test("conv2d padding", async () => {
    const x = tensor([[[[1, 2], [3, 4]]]]);
    const w = tensor([[[[1]]]]);
    const y = conv2d(x, w, undefined, 1, 1);
    expect(y.shape).toEqual([1, 1, 4, 4]);
    expect(await y.toArrayAsync()).toEqual([[[[0.0, 0.0, 0.0, 0.0], [0.0, 1.0, 2.0, 0.0], [0.0, 3.0, 4.0, 0.0], [0.0, 0.0, 0.0, 0.0]]]]);
});

test("conv2d permuted input and weight with bias, stride and padding", async () => {
    // input stored NHWC [2, 5, 6, 3] and viewed as NCHW [2, 3, 5, 6]
    const x = tensor(convTestValues(2 * 5 * 6 * 3, 7, 11, 5))
        .withShape([2, 3, 5, 6], [90, 1, 18, 3]);
    // weight stored [kW, kH, I, O] = [3, 2, 3, 4] and viewed as OIHW [4, 3, 2, 3]
    const w = tensor(convTestValues(3 * 2 * 3 * 4, 5, 7, 3))
        .withShape([4, 3, 2, 3], [1, 4, 12, 24]);
    const b = tensor([1, -2, 3, 0.5]);
    const y = conv2d(x, w, b, [2, 1], [1, 2]);
    expect(y.shape).toEqual([2, 4, 3, 8]);
    expect(await y.toArrayAsync()).toEqual([[[[-12.0, 7.0, 17.0, 19.0, 21.0, 12.0, -3.0, -2.0], [14.0, 46.0, 25.0, 0.0, 30.0, 16.0, 11.0, 15.0], [14.0, 23.0, 0.0, 30.0, 16.0, 2.0, -14.0, -20.0]], [[-5.0, 8.0, 18.0, 16.0, 14.0, 1.0, -20.0, -9.0], [0.0, -2.0, 24.0, 33.0, 20.0, -15.0, -29.0, -11.0], [-2.0, 26.0, 33.0, 20.0, -15.0, -50.0, 4.0, 14.0]], [[10.0, 3.0, 6.0, -21.0, -48.0, -9.0, 20.0, -1.0], [1.0, -21.0, -25.0, -52.0, -24.0, 4.0, 16.0, -1.0], [4.0, -5.0, -52.0, -24.0, 4.0, 32.0, 30.0, 0.0]], [[17.5, -30.5, -13.5, -2.5, 8.5, 8.5, 3.5, -0.5], [-19.5, -5.5, 16.5, 16.5, -5.5, -5.5, -2.5, -5.5], [-18.5, -15.5, 16.5, -5.5, -5.5, -5.5, -14.5, -28.5]]], [[[6.0, 1.0, -11.0, -20.0, 4.0, 17.0, 17.0, 9.0], [14.0, -39.0, -32.0, 20.0, 39.0, 25.0, -2.0, 32.0], [-19.0, -7.0, 20.0, 39.0, 25.0, 0.0, 28.0, 19.0]], [[-5.0, -12.0, -20.0, -11.0, 9.0, 18.0, 8.0, 6.0], [-27.0, -9.0, -3.0, 6.0, 4.0, 24.0, 15.0, 13.0], [-7.0, -3.0, 6.0, 4.0, 24.0, 33.0, 4.0, -17.0]], [[-8.0, -10.0, 21.0, 27.0, 22.0, 6.0, -35.0, -17.0], [3.0, 8.0, 34.0, 7.0, -9.0, -25.0, -37.0, -26.0], [6.0, 2.0, 7.0, -9.0, -25.0, -52.0, -12.0, -3.0]], [[23.5, 26.5, 19.5, 8.5, -35.5, -13.5, 19.5, 8.5], [32.5, 24.5, -27.5, -27.5, 5.5, 16.5, 22.5, -2.5], [11.5, -7.5, -27.5, 5.5, 16.5, 16.5, -0.5, -3.5]]]]);
    const y0 = conv2d(x, w);
    expect(y0.shape).toEqual([2, 4, 4, 4]);
    expect(await y0.toArrayAsync()).toEqual([[[[-2.0, -27.0, -63.0, -33.0], [24.0, -1.0, 29.0, 15.0], [-27.0, -63.0, -33.0, 19.0], [-1.0, 29.0, 15.0, 1.0]], [[-17.0, -8.0, -10.0, -1.0], [26.0, 35.0, 22.0, -13.0], [-8.0, -10.0, -1.0, 8.0], [35.0, 22.0, -13.0, -48.0]], [[24.0, -3.0, 36.0, 31.0], [-28.0, -55.0, -27.0, 1.0], [-3.0, 36.0, 31.0, 4.0], [-55.0, -27.0, 1.0, 29.0]], [[16.0, 16.0, 5.0, -28.0], [16.0, 16.0, -6.0, -6.0], [16.0, 5.0, -28.0, -28.0], [16.0, -6.0, -6.0, -6.0]]], [[[29.0, 15.0, 1.0, -2.0], [-33.0, 19.0, 38.0, 24.0], [15.0, 1.0, -2.0, -27.0], [19.0, 38.0, 24.0, -1.0]], [[22.0, -13.0, -48.0, -17.0], [-1.0, 8.0, 6.0, 26.0], [-13.0, -48.0, -17.0, -8.0], [8.0, 6.0, 26.0, 35.0]], [[-27.0, 1.0, 29.0, 24.0], [31.0, 4.0, -12.0, -28.0], [1.0, 29.0, 24.0, -3.0], [4.0, -12.0, -28.0, -55.0]], [[-6.0, -6.0, -6.0, 16.0], [-28.0, -28.0, 5.0, 16.0], [-6.0, -6.0, 16.0, 16.0], [-28.0, 5.0, 16.0, 16.0]]]]);
});

test("conv2d scalar stride and padding with broadcast bias", async () => {
    const x = tensor(convTestValues(1 * 2 * 4 * 5, 3, 7, 2)).reshape([1, 2, 4, 5]);
    const w = tensor(convTestValues(3 * 2 * 3 * 3, 2, 5, 1)).reshape([3, 2, 3, 3]);
    const b = stridedView(tensor([2.5]), [3], [0]);
    expect(b.strides).toEqual([0]);
    const y = conv2d(x, w, b, 2, 1);
    expect(y.shape).toEqual([1, 3, 2, 3]);
    expect(await y.toArrayAsync()).toEqual([[[[-9.5, 5.5, 36.5], [4.5, -3.5, -3.5]], [[2.5, 43.5, 7.5], [-1.5, 9.5, 16.5]], [[24.5, 11.5, 3.5], [12.5, 42.5, 46.5]]]]);
});

test("conv2d same and valid padding with even non-square kernel", async () => {
    const x = tensor(convTestValues(2 * 1 * 4 * 5, 3, 7, 2)).reshape([2, 1, 4, 5]);
    const w = tensor(convTestValues(2 * 1 * 2 * 4, 5, 9, 4)).reshape([2, 1, 2, 4]);
    const same = conv2d(x, w, undefined, 1, "same");
    expect(same.shape).toEqual([2, 2, 4, 5]);
    expect(await same.toArrayAsync()).toEqual([[[[-10.0, 11.0, 11.0, -22.0, 13.0], [-18.0, 32.0, -24.0, 7.0, -10.0], [-12.0, 32.0, -38.0, 22.0, -19.0], [-11.0, 6.0, -27.0, 6.0, -13.0]], [[7.0, -13.0, -18.0, 9.0, -18.0], [22.0, -24.0, 13.0, -12.0, -8.0], [16.0, -28.0, 30.0, -19.0, 16.0], [0.0, -25.0, 6.0, -13.0, 4.0]]], [[[28.0, -24.0, 11.0, -11.0, -9.0], [34.0, -38.0, 32.0, -24.0, 17.0], [19.0, -24.0, 32.0, -30.0, 15.0], [3.0, -3.0, 6.0, -25.0, 3.0]], [[-24.0, 13.0, -13.0, -5.0, -6.0], [-30.0, 30.0, -24.0, 23.0, -10.0], [-22.0, 12.0, -28.0, 23.0, -14.0], [-3.0, 0.0, -25.0, 3.0, -12.0]]]]);
    const valid = conv2d(x, w, undefined, 1, "valid");
    expect(valid.shape).toEqual([2, 2, 3, 2]);
    expect(await valid.toArrayAsync()).toEqual([[[[11.0, 11.0], [32.0, -24.0], [32.0, -38.0]], [[-13.0, -18.0], [-24.0, 13.0], [-28.0, 30.0]]], [[[-24.0, 11.0], [-38.0, 32.0], [-24.0, 32.0]], [[13.0, -13.0], [30.0, -24.0], [12.0, -28.0]]]]);
});

test("conv2d batch-broadcast input", async () => {
    // [1, 2, 3, 3] viewed as [3, 2, 3, 3] with batch stride 0
    const x = stridedView(tensor(convTestValues(2 * 3 * 3, 4, 9, 4)), [3, 2, 3, 3], [0, 9, 3, 1]);
    const w = tensor(convTestValues(2 * 2 * 2 * 2, 3, 5, 2)).reshape([2, 2, 2, 2]);
    const y = conv2d(x, w, tensor([1, -1]));
    expect(y.shape).toEqual([3, 2, 2, 2]);
    expect(await y.toArrayAsync()).toEqual([[[[12.0, -5.0], [-3.0, -2.0]], [[-6.0, 3.0], [3.0, 3.0]]], [[[12.0, -5.0], [-3.0, -2.0]], [[-6.0, 3.0], [3.0, 3.0]]], [[[12.0, -5.0], [-3.0, -2.0]], [[-6.0, 3.0], [3.0, 3.0]]]]);
});

test("conv2d rejects invalid arguments", () => {
    const x = tensor([[[[1, 2], [3, 4]]]]);
    const w = tensor([[[[1]]]]);
    expect(() => conv2d(x, w, tensor([1, 2]))).toThrow();
    expect(() => conv2d(x, w, undefined, 0)).toThrow();
    expect(() => conv2d(x, w, undefined, 1.5)).toThrow();
    expect(() => conv2d(x, w, undefined, 1, -1)).toThrow();
    expect(() => conv2d(x, w, undefined, 2, "same")).toThrow();
    expect(() => conv2d(x, tensor([[[[1, 1, 1]]]]))).toThrow();
});

test("conv2d with grad-requiring bias throws instead of dropping the gradient", () => {
    const x = tensor([[[[1, 2], [3, 4]]]]);
    const w = tensor([[[[1]]]]);
    const b = tensor({ data: [1], requiresGrad: true });
    expect(() => conv2d(x, w, b)).toThrow();
});
