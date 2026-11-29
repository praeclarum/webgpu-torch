import { Tensor } from "./tensor";
import { AutoFunction, GradientContext, enableGrad, noGrad } from "./autograd";
import { zeros } from "./factories";
import { linear } from "./ops_artisanal";
import { Sequential } from "./nn_module";
import { Linear } from "./nn_basic";
import { ReLU, Sigmoid } from "./nn_opgen";
import { defaultStrides } from "./shape";

test("transpose gradients reach upstream elementwise functions in logical order", async () => {
    const x = new Tensor({ data: [[1, 2, 3], [4, 5, 6]], requiresGrad: true });
    const grad = new Tensor([[1, 2], [3, 4], [5, 6]]);
    x.mul(2).t().backward(grad);
    expect(await x.grad!.toArrayAsync()).toEqual([[2, 6, 10], [4, 8, 12]]);
    const squareInput = new Tensor({ data: [[1, 2, 3], [4, 5, 6]], requiresGrad: true });
    squareInput.square().t().backward(grad);
    expect(await squareInput.grad!.toArrayAsync()).toEqual([[2, 12, 30], [16, 40, 72]]);
    const a = new Tensor({ data: [[1, 2, 3], [4, 5, 6]], requiresGrad: true });
    const b = new Tensor({ data: [[2, 3, 4], [5, 6, 7]], requiresGrad: true });
    a.mul(b).t().backward(grad);
    expect(await a.grad!.toArrayAsync()).toEqual([[2, 9, 20], [10, 24, 42]]);
    expect(await b.grad!.toArrayAsync()).toEqual([[1, 6, 15], [8, 20, 36]]);
});

test("rank-eight views never require higher-rank intermediate views", async () => {
    const inputShape = [2, 1, 1, 1, 1, 1, 1, 1];
    const outputShape = [1, 2, 1, 1, 1, 1, 1, 1];
    const x = new Tensor({ data: [1, 2], shape: inputShape, strides: defaultStrides(inputShape), requiresGrad: true });
    const y = x.reshape(outputShape);
    expect(y.shape).toEqual(outputShape);
    expect(y.storage).toBe(x.storage);
    y.backward(new Tensor({ data: [3, 7], shape: outputShape, strides: defaultStrides(outputShape) }));
    expect(x.grad!.shape).toEqual(inputShape);
    expect(await x.grad!.flatten().toArrayAsync()).toEqual([3, 7]);
});

test("empty expand gradients are zero and rank-eight expansions reduce correctly", async () => {
    const scalar = new Tensor({ data: 2, requiresGrad: true });
    scalar.expand([0]).backward(new Tensor([]));
    expect(scalar.grad!.shape).toEqual([]);
    expect(await scalar.grad!.toArrayAsync()).toBe(0);
    const x = new Tensor({ data: [1, 2], requiresGrad: true });
    const shape = [2, 1, 1, 1, 1, 1, 1, 2];
    const y = x.expand(shape);
    expect(y.storage).toBe(x.storage);
    y.backward(new Tensor({ data: [1, 2, 3, 4], shape, strides: defaultStrides(shape) }));
    expect(await x.grad!.toArrayAsync()).toEqual([4, 6]);
});

test("reshape and view preserve leaf gradients and storage", async () => {
    for (const useView of [false, true]) {
        const x = new Tensor({
            data: [[1, 2], [3, 4]],
            requiresGrad: true,
        });
        const y = useView ? x.view([4]) : x.reshape([4]);
        expect(y.requiresGrad).toBe(true);
        expect(y.gradFunc).not.toBeNull();
        expect(y.storage).toBe(x.storage);
        y.sum().backward();
        expect(x.grad!.shape).toEqual([2, 2]);
        expect(await x.grad!.toArrayAsync()).toEqual([[1, 1], [1, 1]]);
    }
});

test("view chains map nonuniform gradients to the original leaf", async () => {
    const x = new Tensor({
        data: [[1, 2, 3], [4, 5, 6]],
        requiresGrad: true,
    });
    const y = x.mul(2).reshape([3, 2]).unsqueeze(0).squeeze(0).flatten();
    y.backward(new Tensor([1, 2, 3, 4, 5, 6]));
    expect(await x.grad!.toArrayAsync()).toEqual([[2, 4, 6], [8, 10, 12]]);
});

test("transpose maps gradients without copying its input", async () => {
    const x = new Tensor({
        data: [[1, 2, 3], [4, 5, 6]],
        requiresGrad: true,
    });
    const y = x.t();
    expect(y.storage).toBe(x.storage);
    expect(y.strides).toEqual([1, 3]);
    expect(await y.toArrayAsync()).toEqual([[1, 4], [2, 5], [3, 6]]);
    y.backward(new Tensor([[1, 2], [3, 4], [5, 6]]));
    expect(await x.grad!.toArrayAsync()).toEqual([[1, 3, 5], [2, 4, 6]]);
});

test("reshape before transpose handles a strided backward gradient", async () => {
    const x = new Tensor({ data: [1, 2, 3, 4, 5, 6], requiresGrad: true });
    x.reshape([2, 3]).t().backward(new Tensor([[1, 2], [3, 4], [5, 6]]));
    expect(await x.grad!.toArrayAsync()).toEqual([1, 3, 5, 2, 4, 6]);
});

test("views of transposed inputs preserve logical gradient order", async () => {
    const x = new Tensor({
        data: [[1, 2, 3], [4, 5, 6]],
        requiresGrad: true,
    });
    const y = x.t().unsqueeze(1).view([3, 1, 2]).squeeze(1);
    expect(y.storage).toBe(x.storage);
    y.backward(new Tensor([[1, 2], [3, 4], [5, 6]]));
    expect(await x.grad!.toArrayAsync()).toEqual([[1, 3, 5], [2, 4, 6]]);
});

test("reused views accumulate branch gradients without aliasing", async () => {
    const x = new Tensor({
        data: [[1, 2, 3], [4, 5, 6]],
        requiresGrad: true,
    });
    const y = x.t();
    y.mul(2).add(y.mul(3)).sum().backward();
    expect(await x.grad!.toArrayAsync()).toEqual([[5, 5, 5], [5, 5, 5]]);
    expect(await y.grad!.toArrayAsync()).toEqual([[5, 5], [5, 5], [5, 5]]);
});

test("view backward does not mutate an explicit upstream gradient", async () => {
    const x = new Tensor({ data: [1, 2, 3, 4], requiresGrad: true });
    const y = x.view([2, 2]);
    const grad = new Tensor([[1, 2], [3, 4]]);
    y.backward(grad);
    y.backward(new Tensor([[4, 3], [2, 1]]));
    expect(await x.grad!.toArrayAsync()).toEqual([5, 5, 5, 5]);
    expect(await y.grad!.toArrayAsync()).toEqual([[5, 5], [5, 5]]);
    expect(await grad.toArrayAsync()).toEqual([[1, 2], [3, 4]]);
});

test("views respect grad mode and detach", async () => {
    const x = new Tensor({ data: [[1, 2], [3, 4]], requiresGrad: true });
    const y = noGrad(() => x.reshape([4]).unsqueeze(0).squeeze(0));
    expect(y.requiresGrad).toBe(true);
    expect(y.gradFunc).toBeNull();
    y.sum().backward();
    expect(x.grad).toBeNull();
    expect(x.detach().view([4]).gradFunc).toBeNull();
    expect(x.detach().t().requiresGrad).toBe(false);
    const z = noGrad(() => enableGrad(() => x.t()));
    expect(z.gradFunc).not.toBeNull();
    z.sum().backward();
    expect(await x.grad!.toArrayAsync()).toEqual([[1, 1], [1, 1]]);
});

test("scalar and empty views preserve gradient shapes", async () => {
    const scalar = new Tensor({ data: 2, requiresGrad: true });
    const scalarView = scalar.reshape([1, 1]).squeeze().unsqueeze(0);
    expect(scalarView.storage).toBe(scalar.storage);
    scalarView.backward(new Tensor([7]));
    expect(scalar.grad!.shape).toEqual([]);
    expect(await scalar.grad!.toArrayAsync()).toBe(7);
    const empty = new Tensor({ data: [], shape: [0, 2], strides: [2, 1], requiresGrad: true });
    empty.view([2, 0]).backward(new Tensor({ data: [], shape: [2, 0], strides: [1, 1] }));
    empty.view([2, 0]).backward(new Tensor({ data: [], shape: [2, 0], strides: [1, 1] }));
    expect(empty.grad!.shape).toEqual([0, 2]);
    expect(await empty.grad!.toArrayAsync()).toEqual([]);
});

test("expand views sum overlapping gradients through transpose", async () => {
    const x = new Tensor({ data: [[1, 2, 3]], requiresGrad: true });
    const y = x.expand([2, 3]).t();
    expect(y.storage).toBe(x.storage);
    expect(y.strides).toEqual([1, 0]);
    y.backward(new Tensor([[1, 2], [3, 4], [5, 6]]));
    expect(await x.grad!.toArrayAsync()).toEqual([[3, 7, 11]]);
});

test("expand handles leading dimensions and repeated zero strides", async () => {
    const x = new Tensor({ data: [1, 2], requiresGrad: true });
    const y = x.expand([1, 2]).expand([2, 3, -1]);
    expect(y.storage).toBe(x.storage);
    y.backward(new Tensor([[[1, 2], [3, 4], [5, 6]], [[7, 8], [9, 10], [11, 12]]]));
    expect(await x.grad!.toArrayAsync()).toEqual([36, 42]);
});

test("expand rejects invalid shapes and preserves no-grad view behavior", () => {
    const x = new Tensor({ data: [[1, 2, 3]], requiresGrad: true });
    expect(() => x.expand([3])).toThrow();
    expect(() => x.expand([2, 4])).toThrow();
    expect(() => x.expand([-1, 1, 3])).toThrow();
    expect(() => x.expand([2, -2])).toThrow();
    expect(() => x.expand(Array(9).fill(1))).toThrow();
    const y = noGrad(() => x.expand([2, -1]));
    expect(y.requiresGrad).toBe(true);
    expect(y.gradFunc).toBeNull();
});
import * as torch from "./index";

test("auto function forward fails", () => {
    expect(() => AutoFunction.forward([])).toThrow();
});
test("auto function setupContext fails", () => {
    expect(() => AutoFunction.setupContext(new GradientContext([]), [zeros(3)], zeros(3))).toThrow();
});
test("auto function backward fails", () => {
    expect(() => AutoFunction.backward(new GradientContext([]), zeros(3))).toThrow();
});

test("README autograd example", async () => {
    const a = torch.tensor({data: [[1, 2, 3], [4, 5, 6]], requiresGrad: true});
    const b = torch.tensor({data: [[7, 8, 9], [10, 11, 12]], requiresGrad: true});
    const c = a.add(b);

    expect(() => c.backward()).toThrow();
    c.sum().backward();

    const expected = [[1, 1, 1], [1, 1, 1]];
    expect(await a.grad?.toArrayAsync()).toEqual(expected);
    expect(await b.grad?.toArrayAsync()).toEqual(expected);
    expect(await c.grad?.toArrayAsync()).toEqual(expected);
});

test("linear backwards", async () => {
    const input = new Tensor({data:[[1, 2, 3], [4, 5, 6]], requiresGrad: false});
    const weight = new Tensor({data:[[7, 8, 9], [10, 11, 12]], requiresGrad:  true});
    const bias = new Tensor({data:[13, 14], requiresGrad:  true});
    const output = linear(input, weight, bias);
    expect(await output.toArrayAsync()).toEqual([[ 63.,  82.], [135., 181.]]);
    const loss = output.sum();
    expect(loss.gradFunc).not.toBeNull();
    expect(loss.requiresGrad).toBe(true);
    loss.backward();
    expect(await loss.toArrayAsync()).toEqual(461);
    expect(weight.grad).not.toBeNull();
    expect(weight.grad!.shape).toEqual([2, 3]);
    expect(bias.grad).not.toBeNull();
    expect(bias.grad!.shape).toEqual([2]);
    expect(await weight.grad?.toArrayAsync()).toEqual([[5., 7., 9.], [5., 7., 9.]]);
    expect(await bias.grad?.toArrayAsync()).toEqual([2., 2.]);
});

test("mlp backwards", async () => {
    const linear1 = new Linear(2, 3);
    const linear2 = new Linear(3, 5);
    const model = new Sequential(
        linear1,
        new ReLU(),
        linear2,
        new Sigmoid()
    );
    const input = new Tensor({data:[[-0.1, 0.2], [0.3, -0.4]], requiresGrad: false});
    const output = model.forward(input);
    const outputArray = await output.toArrayAsync();
    const loss = output.sum();
    expect(loss.gradFunc).not.toBeNull();
    expect(loss.requiresGrad).toBe(true);
    loss.backward();
    const l1wgrad = linear1.weight.grad!;
    expect(l1wgrad).not.toBeNull();
    expect(l1wgrad.shape).toEqual([3, 2]);
    const l1bgrad = linear1.bias!.grad!;
    expect(l1bgrad).not.toBeNull();
    expect(l1bgrad.shape).toEqual([3]);
});
