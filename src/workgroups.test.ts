import { getDevice } from "./devices";
import { foldWorkgroupCounts } from "./kernel";
import { ones, zeros } from "./factories";
import { bmm, conv2d, matmul, mm, tensor } from "./ops_artisanal";
import { scatterAddTuning } from "./dispatch_index";
import type { Tensor } from "./tensor";

function data(shape: number[]): Tensor {
    const n = shape.reduce((a, b) => a * b, 1);
    const values = Array.from({ length: n }, (_, i) => Math.sin(i * 0.37) * 3);
    return tensor(values).reshape(shape);
}

/** Runs `f` with dispatches limited to `max` workgroups per dimension. */
async function withWorkgroupMaxCount<T>(max: number, f: () => Promise<T>): Promise<T> {
    const device = getDevice();
    const saved = device.workgroupMaxCount;
    device.workgroupMaxCount = max;
    try {
        return await f();
    } finally {
        device.workgroupMaxCount = saved;
    }
}

/**
 * Folding must not change results, so compare with the same kernels
 * unfolded. A limit of 3 folds every case below, which needs more than 3
 * workgroups along some dimension, into several dispatches. The CPU device
 * always runs the logical grid in linear order, so only GPU runs exercise
 * the folded shaders.
 */
async function expectFoldedSame(compute: () => Tensor): Promise<void> {
    const expected = await compute().toArrayAsync();
    const folded = await withWorkgroupMaxCount(3, () => compute().toArrayAsync());
    expect(folded).toEqual(expected);
}

test("workgroup counts within the limit are not folded", () => {
    expect(foldWorkgroupCounts([65535, 65535, 65535], 65535)).toBeNull();
});

test("workgroup counts beyond the limit fold into equal chunks", () => {
    expect(foldWorkgroupCounts([65536, 1, 1], 65535)).toEqual([32768, 32768]);
    expect(foldWorkgroupCounts([2, 65536, 1], 65535)).toEqual([43691, 43691, 43690]);
    expect(foldWorkgroupCounts([5, 1, 1], 2)).toEqual([2, 2, 1]);
    expect(foldWorkgroupCounts([1, 3, 1], 2)).toEqual([2, 1]);
    expect(foldWorkgroupCounts([1, 1, 9], 4)).toEqual([3, 3, 3]);
    expect(foldWorkgroupCounts([0, 3, 1], 2)).toEqual([]);
});

test("workgroup counts beyond 2^32 throw", () => {
    expect(() => foldWorkgroupCounts([65536, 65536, 1], 65535)).toThrow();
});

test("workgroup max count can be lowered but not raised", () => {
    const device = getDevice();
    const limit = device.workgroupMaxCount;
    expect(() => {
        device.workgroupMaxCount = limit + 1;
    }).toThrow();
    expect(() => {
        device.workgroupMaxCount = 0;
    }).toThrow();
    device.workgroupMaxCount = limit;
    expect(device.workgroupMaxCount).toBe(limit);
});

test("folded unary", async () => {
    await expectFoldedSame(() => data([1000]).exp());
});

test("folded strided broadcast binary", async () => {
    await expectFoldedSame(() => data([37, 29]).t().add(data([37])));
});

test("folded scalar binary", async () => {
    await expectFoldedSame(() => data([900]).mul(2.5));
});

test("folded elementwise gradient", async () => {
    await expectFoldedSame(() => {
        const x = data([31, 29]);
        x.requiresGrad = true;
        x.mul(x).sum().backward();
        return x.grad!;
    });
});

test("folded reduction with many outputs", async () => {
    await expectFoldedSame(() => data([600, 7]).sum(1));
});

test("folded reduction along a strided dimension", async () => {
    await expectFoldedSame(() => data([7, 1000]).mean(0));
});

test("folded reduction with partials", async () => {
    await expectFoldedSame(() => data([50000]).sum());
});

test("folded matrix product", async () => {
    await expectFoldedSame(() => mm(data([50, 50]), data([50, 60])));
});

test("folded batched matrix product", async () => {
    await expectFoldedSame(() => bmm(data([5, 20, 30]), data([5, 30, 10])));
});

test("folded matrix-vector product", async () => {
    await expectFoldedSame(() => matmul(data([100, 40]), data([40])));
});

test("folded conv2d", async () => {
    await expectFoldedSame(() => conv2d(data([1, 3, 16, 16]), data([4, 3, 3, 3])));
});

test("folded kernels read and write views at storage offsets", async () => {
    await expectFoldedSame(() => data([1100]).narrow(0, 37, 1000).exp());
    await expectFoldedSame(() => data([40, 31]).narrow(1, 3, 27).mul(data([27])));
    await expectFoldedSame(() => data([600, 9]).narrow(1, 1, 7).sum(1));
    await expectFoldedSame(() => mm(data([60, 50]).narrow(0, 7, 50), data([50, 70]).narrow(1, 5, 60)));
    await expectFoldedSame(() => {
        const x = data([1200]);
        x.narrow(0, 100, 1000).add_(data([1000]));
        return x;
    });
});

test("folded uniform_ fills every element", async () => {
    const x = await withWorkgroupMaxCount(3, () => zeros([3000]).uniform_(2, 3).toArrayAsync());
    expect((x as number[]).every((v) => v >= 2 && v < 3)).toBe(true);
});

test("elementwise op over more than 65535 workgroups", async () => {
    const y = ones([4096, 4096]).mul(0.5);
    expect(await y.sum().toArrayAsync()).toBe(4096 * 4096 * 0.5);
    const rows = (await y.toArrayAsync()) as number[][];
    expect(rows[0][0]).toBe(0.5);
    expect(rows[4095][4095]).toBe(0.5);
});

function indices(shape: number[], mod: number): Tensor {
    const n = shape.reduce((a, b) => a * b, 1);
    return tensor({ data: Array.from({ length: n }, (_, i) => (i * 7 + 3) % mod), dtype: "int32" }).reshape(shape);
}

test("folded gather", async () => {
    await expectFoldedSame(() => data([37, 29]).t().gather(0, indices([40, 37], 29)));
});

test("folded row gather and embedding gradient", async () => {
    await expectFoldedSame(() => data([50, 70]).indexSelect(0, indices([30], 50)));
    await expectFoldedSame(() => {
        const weight = tensor({ data: Array.from({ length: 50 * 70 }, (_, i) => i % 13), requiresGrad: true });
        const looked = weight.reshape([50, 70]).indexSelect(0, indices([30], 50));
        looked.mul(data([30, 70])).sum().backward();
        return weight.grad!;
    });
});

test("folded flip and roll", async () => {
    await expectFoldedSame(() => data([37, 29]).flip(1));
    await expectFoldedSame(() => data([37, 29]).t().roll([3, -2], [0, 1]));
    await expectFoldedSame(() => data([37, 29]).t().roll(100));
});

test("folded scatter and scatterAdd", async () => {
    await expectFoldedSame(() => zeros([40, 29]).scatter(0, indices([1, 29], 40).expand([1, 29]), data([1, 29])));
    await expectFoldedSame(() => data([37, 29]).scatterAdd(0, indices([10, 29], 37), data([10, 29])));
    // Sorted, with enough entries for radix passes whose prefix sums span more than three workgroups.
    const saved = { ...scatterAddTuning };
    scatterAddTuning.maxLoopEntries = 0;
    scatterAddTuning.maxLoopWork = 0;
    try {
        await expectFoldedSame(() => data([200, 29]).scatterAdd(0, indices([300, 29], 200), data([300, 29])));
        await expectFoldedSame(() => data([37, 29]).scatterAdd(0, indices([20, 29], 37), data([20, 29])));
    } finally {
        Object.assign(scatterAddTuning, saved);
    }
});

test("folded repeat, embedding and in-place scatters", async () => {
    await expectFoldedSame(() => data([37, 29]).t().repeat(2, 3));
    await expectFoldedSame(() => data([37, 29]).repeatInterleave(2, 0));
    await expectFoldedSame(() => data([50, 70]).index([], [null, 64]).indexSelect(0, indices([30], 50)));
    await expectFoldedSame(() => zeros([40, 29]).scatter_(0, indices([1, 29], 40), data([1, 29])));
    await expectFoldedSame(() => data([37, 29]).t().contiguous().scatterAdd_(1, indices([29, 30], 37), data([29, 30])));
});
