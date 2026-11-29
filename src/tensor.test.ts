import { ones } from "./factories";
import { LinearFunction } from "./functions_artisanal";
import { tensor, conv2d } from "./ops_artisanal";
import { Tensor } from "./tensor";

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
