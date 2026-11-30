import { ComputedNode } from "./graph";
import { tensor } from "./ops_artisanal";
import { Tensor } from "./tensor";

test("array tensors are source nodes", async () => {
    const x = tensor([1, 2, 3]);
    expect(x.node.node.isSource).toBe(true);
    expect(await x.node.node.storages[0].toArrayAsync(x.dtype)).toEqual([1, 2, 3]);
});

test("unop tensors are computed nodes", async () => {
    const x = tensor([1, 2, 3]);
    const y = x.neg();
    expect(y.node.node.isComputed).toBe(true);
    expect(await y.node.node.storages[0].toArrayAsync(y.dtype)).toEqual([-1, -2, -3]);
    const node = y.node.node as ComputedNode;
    expect(node.inputs).toEqual([x.node]);
});

test("deep equal-width graphs use minimal buffers", async () => {
    const x = tensor([1, 2, 3]);
    let y = x;
    const ys: Tensor[] = [];
    const depth = 51;
    for (let i = 0; i < depth; i++) {
        y = y.neg();
        ys.push(y);
    }
    expect(y.node.node.isComputed).toBe(true);
    expect(await y.node.node.storages[0].toArrayAsync(y.dtype)).toEqual([-1, -2, -3]);
    const node = y.node.node as ComputedNode;
    expect(node.inputs).toEqual([ys[depth - 2].node]);
});

test("inplace ops handled correctly", async () => {
    const x = tensor([1, 2, 3]);
    const y = x.neg();
    x.neg_();
    const z = x.neg();
    expect(await x.toArrayAsync()).toEqual([-1, -2, -3]);
    expect(await y.toArrayAsync()).toEqual([-1, -2, -3]);
    expect(await z.toArrayAsync()).toEqual([1, 2, 3]);
});

test("temporaries are not retained", async () => {
    const x = tensor([1, 2, 3]);
    const y = x.neg();
    const z = y.neg();
    expect(await z.toArrayAsync()).toEqual([1, 2, 3]);
    expect(y.node.node.storageAvailable).toEqual(false);
    expect(z.node.node.storageAvailable).toEqual(true);
});

test("aliases are retained", async () => {
    const x = tensor([1, 2, 3]);
    const y = x.neg();
    const z = y.neg();
    const w = y.neg();
    expect(await z.toArrayAsync()).toEqual([1, 2, 3]);
    expect(await w.toArrayAsync()).toEqual([1, 2, 3]);
    expect(y.node.node.storageAvailable).toEqual(true);
    expect(z.node.node.storageAvailable).toEqual(true);
    expect(w.node.node.storageAvailable).toEqual(true);
});

// Expected values for the aliasing tests come from PyTorch.

test("in-place op on a tensor keeps pending reads through a view", async () => {
    const x = tensor([[1, 1], [1, 1]]);
    const y = x.t().mul(2);
    x.add_(1);
    expect(await y.toArrayAsync()).toEqual([[2, 2], [2, 2]]);
    expect(await x.toArrayAsync()).toEqual([[2, 2], [2, 2]]);
});

test("in-place op on a computed tensor keeps pending reads through a view", async () => {
    const z = tensor([[1, 1], [1, 1]]).mul(1);
    const w = z.t().mul(2);
    z.add_(1);
    expect(await w.toArrayAsync()).toEqual([[2, 2], [2, 2]]);
});

test("in-place op through a view keeps pending reads of the base", async () => {
    const x = tensor([[1, 1], [1, 1]]);
    const y = x.mul(2);
    const v = x.t();
    v.add_(tensor([1, 2]));
    expect(await y.toArrayAsync()).toEqual([[2, 2], [2, 2]]);
    expect(await v.toArrayAsync()).toEqual([[2, 3], [2, 3]]);
});

test("in-place op without pending reads is visible through views", async () => {
    const x = tensor([[1, 1], [1, 1]]);
    const v = x.t();
    x.add_(tensor([1, 2]));
    expect(await v.toArrayAsync()).toEqual([[2, 2], [3, 3]]);
});

test("in-place op reading an overlapping view of itself uses the old values", async () => {
    const x = tensor([[1, 2], [3, 4]]);
    x.add_(x.t());
    expect(await x.toArrayAsync()).toEqual([[2, 5], [5, 8]]);
});

test("in-place op reading a pending result of itself uses the old values", async () => {
    const x = tensor([[1, 2], [3, 4]]);
    x.add_(x.mul(2));
    expect(await x.toArrayAsync()).toEqual([[3, 6], [9, 12]]);
});

test("in-place op after its readers have run writes the existing buffer", async () => {
    const x = tensor([1, 2, 3]);
    const y = x.mul(2);
    expect(await y.toArrayAsync()).toEqual([2, 4, 6]);
    const storage = x.storage;
    x.add_(1);
    expect(x.storage).toBe(storage);
    expect(await x.toArrayAsync()).toEqual([2, 3, 4]);
    expect(await y.toArrayAsync()).toEqual([2, 4, 6]);
});

test("views count as consumers", async () => {
    const x = tensor([[1, 2], [3, 4]]);
    const y = x.mul(1);
    const a = y.t().neg();
    const b = y.neg();
    expect(y.node.node.refCount).toBe(2);
    expect(await a.toArrayAsync()).toEqual([[-1, -3], [-2, -4]]);
    expect(await b.toArrayAsync()).toEqual([[-1, -2], [-3, -4]]);
    expect(y.node.node.storageAvailable).toBe(true);
});
