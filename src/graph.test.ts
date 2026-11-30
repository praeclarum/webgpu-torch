import { ComputedNode, GraphNode, KernelNode, ViewNode } from "./graph";
import type { UntypedStorage } from "./storage";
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

function countAllocations(tensor: Tensor): number {
    const device = tensor.device;
    const alloc = device.alloc;
    let count = 0;
    device.alloc = (byteSize: number) => {
        count++;
        return alloc.call(device, byteSize);
    };
    try {
        tensor.eager();
    } finally {
        device.alloc = alloc;
    }
    return count;
}

test("a chain of ops reuses two buffers", async () => {
    let y = tensor([1, 2, 3]);
    for (let i = 0; i < 10; i++) {
        y = y.neg();
    }
    expect(countAllocations(y)).toBe(2);
    expect(await y.toArrayAsync()).toEqual([1, 2, 3]);
});

test("a chain of ops on fresh views reuses two buffers", async () => {
    const a = tensor([[1, 2], [3, 4]]);
    let y = tensor([[1, 1], [1, 1]]);
    for (let i = 0; i < 3; i++) {
        y = a.t().mul(y);
    }
    expect(countAllocations(y)).toBe(2);
    expect(await y.toArrayAsync()).toEqual([[1, 27], [8, 64]]);
});

test("retained nodes are not recycled by later nodes", async () => {
    const y = tensor([1, 2, 3]).neg();
    const a = y.neg();
    let b = y.neg();
    for (let i = 0; i < 10; i++) {
        b = b.neg();
    }
    expect(await b.toArrayAsync()).toEqual([1, 2, 3]);
    expect(y.node.node.storageAvailable).toBe(true);
    expect(await y.toArrayAsync()).toEqual([-1, -2, -3]);
    expect(await a.toArrayAsync()).toEqual([1, 2, 3]);
});

test("a view keeps its base's storage after the base's last read", async () => {
    const z = tensor([[1, 2], [3, 4]]).mul(1);
    const v = z.t();
    const u = v.t().neg();
    const w = v.mul(u.neg());
    expect(z.node.node.refCount).toBe(1);
    expect(countAllocations(w)).toBe(3);
    expect(z.node.node.storageAvailable).toBe(false);
    expect(await w.toArrayAsync()).toEqual([[1, 6], [6, 16]]);
});

test("a multiply-referenced node is retained", async () => {
    const y = tensor([1, 2, 3]).mul(2);
    let z = y.neg();
    for (let i = 0; i < 4; i++) {
        z = z.neg();
    }
    const w = z.add(y);
    expect(await w.toArrayAsync()).toEqual([0, 0, 0]);
    expect(y.node.node.storageAvailable).toBe(true);
    expect(z.node.node.storageAvailable).toBe(false);
});

test("in-place op keeps the old values for a pending chain of views", async () => {
    const x = tensor([[1, 2], [3, 4]]);
    let y = tensor([[1, 1], [1, 1]]);
    for (let i = 0; i < 3; i++) {
        y = x.t().mul(y);
    }
    x.add_(1);
    expect(await y.toArrayAsync()).toEqual([[1, 27], [8, 64]]);
    expect(await x.toArrayAsync()).toEqual([[2, 3], [4, 5]]);
});

// Recycling must never hand a kernel a buffer that a later kernel or a retained node still
// needs. Values alone cannot show this: an elementwise kernel writing into its own input
// still computes the right answer on the CPU. So every buffer is tagged with its writer.
test("recycled buffers still hold what their readers expect", () => {
    const lastWriter = new Map<UntypedStorage, KernelNode>();
    const ran: KernelNode[] = [];
    const errors: string[] = [];
    let recycled = 0;
    const producer = (node: GraphNode): GraphNode =>
        node instanceof ViewNode ? producer(node.inputs[0].node) : node;
    const runNode = KernelNode.prototype.runNode;
    KernelNode.prototype.runNode = function (this: KernelNode, inputs, alloc) {
        inputs.forEach((storage, i) => {
            const writer = lastWriter.get(storage);
            if (writer !== undefined && writer !== producer(this.inputs[i].node)) {
                errors.push(`node ${this.id} input ${i} was overwritten by node ${writer.id}`);
            }
        });
        const outputs = runNode.call(this, inputs, alloc);
        for (const storage of outputs) {
            if (inputs.includes(storage)) errors.push(`node ${this.id} wrote into its own input`);
            if (lastWriter.has(storage)) recycled++;
            lastWriter.set(storage, this);
        }
        ran.push(this);
        return outputs;
    };
    try {
        // A clipped Adam-style update of four parameters, run as one graph: shared
        // intermediates with two and more readers, a broadcast scalar, views, matmuls and reductions.
        const data = (k: number) => Array.from({ length: 64 }, (_, i) => Math.sin(i + 64 * k));
        const ps = [0, 1, 2, 3].map((k) => tensor(data(k)).view([8, 8]));
        const gs = ps.map((p, k) => p.matmul(tensor(data(k + 4)).view([8, 8]).t()));
        const norm = gs.map((g) => g.mul(g).sum()).reduce((a, b) => a.add(b)).sqrt();
        // min(1, c) = c - relu(c - 1) reads c twice.
        const c = norm.reciprocal();
        const coef = c.sub(c.sub(1).relu());
        const updated = ps.map((p, i) => {
            const g = gs[i].mul(coef);
            return p.sub(g.mul(0.1).div(g.mul(g).mul(0.001).sqrt().add(1e-8)).mul(1e-3));
        });
        updated.reduce((a, b) => a.add(b)).sum().eager();
    } finally {
        KernelNode.prototype.runNode = runNode;
    }
    for (const node of ran) {
        if (node.storageAvailable && node.storages.some((s) => lastWriter.get(s) !== node)) {
            errors.push(`retained node ${node.id} was overwritten`);
        }
    }
    expect(errors).toEqual([]);
    expect(recycled).toBeGreaterThan(30);
});

test("deep graphs do not overflow the stack", async () => {
    let y = tensor([1, 2, 3]);
    for (let i = 0; i < 10000; i++) {
        y = y.neg();
    }
    expect(await y.toArrayAsync()).toEqual([1, 2, 3]);
});

function bestRunTime(freshViews: boolean, length: number): number {
    const a = tensor([[1, 1], [1, 1]]);
    const at = a.t();
    let best = Infinity;
    for (let trial = 0; trial < 3; trial++) {
        let y = tensor([[1, 2], [3, 4]]);
        for (let i = 0; i < length; i++) {
            y = (freshViews ? a.t() : at).mul(y);
        }
        const start = performance.now();
        y.eager();
        best = Math.min(best, performance.now() - start);
    }
    return best;
}

test("running a chain of ops on fresh views scales like reusing one view", () => {
    // Planning used to be quadratic in the number of fresh views.
    const length = 4000;
    bestRunTime(true, 10);
    bestRunTime(false, 10);
    const freshViews = bestRunTime(true, length);
    const reusedView = bestRunTime(false, length);
    expect(freshViews).toBeLessThan(3 * reusedView);
});
