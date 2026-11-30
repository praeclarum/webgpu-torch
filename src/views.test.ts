import { ones, zeros } from "./factories";
import { KernelNode } from "./graph";
import { Parameter } from "./nn_module";
import { asStrided, cat, clone, conv2d, index, stack, tensor } from "./ops_artisanal";
import { saveSafetensorsAsync } from "./serialization";
import { Tensor } from "./tensor";

// Expected values come from PyTorch.

function flatten(data: any): number[] {
    return Array.isArray(data) ? data.flatMap(flatten) : [data];
}

async function expectClose(actual: Tensor, expected: any, digits: number = 5) {
    const values = flatten(await actual.toArrayAsync());
    const expectedValues = flatten(expected);
    expect(values).toHaveLength(expectedValues.length);
    for (let i = 0; i < values.length; i++) {
        const scale = Math.max(1, Math.abs(expectedValues[i]));
        expect(values[i] / scale).toBeCloseTo(expectedValues[i] / scale, digits);
    }
}

function arange(n: number, scale: number = 1, shift: number = 0): number[] {
    return Array.from({ length: n }, (_, i) => i * scale + shift);
}

/** `[n]` values `arange(n) * scale + shift`, reshaped. */
function data(shape: number[], scale: number = 1, shift: number = 0): Tensor {
    return tensor(arange(shape.reduce((a, b) => a * b, 1), scale, shift)).reshape(shape);
}

/** `torch.arange(1, n + 1).reshape(shape)`. */
function weights(shape: number[]): Tensor {
    return data(shape, 1, 1);
}

function geometry(t: Tensor): { shape: number[]; strides: number[]; offset: number } {
    return { shape: t.shape, strides: t.strides, offset: t.storageOffset };
}

function kernelName(t: Tensor): string {
    return (t.node.node as KernelNode).kernel.spec.name;
}

const geometries = {"narrow": {"shape": [3, 2, 5], "strides": [20, 5, 1], "offset": 5}, "narrowNeg": {"shape": [3, 4, 2], "strides": [20, 5, 1], "offset": 2}, "select": {"shape": [3, 5], "strides": [20, 1], "offset": 15}, "slice": {"shape": [3, 2, 3], "strides": [20, 10, 1], "offset": 6}, "index": {"shape": [3, 1, 2], "strides": [20, 20, 3], "offset": 10}, "index2": {"shape": [4, 1, 2], "strides": [5, 5, 2], "offset": 21}, "split": [{"shape": [3, 2, 5], "strides": [20, 5, 1], "offset": 0}, {"shape": [3, 2, 5], "strides": [20, 5, 1], "offset": 10}], "splitSizes": [{"shape": [3, 4, 1], "strides": [20, 5, 1], "offset": 0}, {"shape": [3, 4, 4], "strides": [20, 5, 1], "offset": 1}], "chunk": [{"shape": [3, 4, 2], "strides": [20, 5, 1], "offset": 0}, {"shape": [3, 4, 2], "strides": [20, 5, 1], "offset": 2}, {"shape": [3, 4, 1], "strides": [20, 5, 1], "offset": 4}], "unbind": [{"shape": [3, 5], "strides": [20, 1], "offset": 0}, {"shape": [3, 5], "strides": [20, 1], "offset": 5}, {"shape": [3, 5], "strides": [20, 1], "offset": 10}, {"shape": [3, 5], "strides": [20, 1], "offset": 15}], "tensorSplit": [{"shape": [3, 4, 2], "strides": [20, 5, 1], "offset": 0}, {"shape": [3, 4, 2], "strides": [20, 5, 1], "offset": 2}, {"shape": [3, 4, 1], "strides": [20, 5, 1], "offset": 4}], "tensorSplitIdx": [{"shape": [3, 4, 1], "strides": [20, 5, 1], "offset": 0}, {"shape": [3, 4, 3], "strides": [20, 5, 1], "offset": 1}, {"shape": [3, 4, 1], "strides": [20, 5, 1], "offset": 4}, {"shape": [3, 4, 0], "strides": [20, 5, 1], "offset": 5}], "diagonal": {"shape": [3, 4], "strides": [20, 6], "offset": 1}, "diagonalNeg": {"shape": [4, 2], "strides": [5, 21], "offset": 20}, "asStrided": {"shape": [2, 3], "strides": [7, 2], "offset": 4}, "values": {"index": [[[10.0, 13.0]], [[30.0, 33.0]], [[50.0, 53.0]]], "diagonalNeg": [[20.0, 41.0], [25.0, 46.0], [30.0, 51.0], [35.0, 56.0]], "tensorSplitIdx": [[[[0.0], [5.0], [10.0], [15.0]], [[20.0], [25.0], [30.0], [35.0]], [[40.0], [45.0], [50.0], [55.0]]], [[[1.0, 2.0, 3.0], [6.0, 7.0, 8.0], [11.0, 12.0, 13.0], [16.0, 17.0, 18.0]], [[21.0, 22.0, 23.0], [26.0, 27.0, 28.0], [31.0, 32.0, 33.0], [36.0, 37.0, 38.0]], [[41.0, 42.0, 43.0], [46.0, 47.0, 48.0], [51.0, 52.0, 53.0], [56.0, 57.0, 58.0]]], [[[4.0], [9.0], [14.0], [19.0]], [[24.0], [29.0], [34.0], [39.0]], [[44.0], [49.0], [54.0], [59.0]]], [[[], [], [], []], [[], [], [], []], [[], [], [], []]]]}} as any;

test("view ops share storage at PyTorch's offsets and strides", () => {
    const x = data([3, 4, 5]);
    expect(geometry(x.narrow(1, 1, 2))).toEqual(geometries.narrow);
    expect(geometry(x.narrow(-1, -3, 2))).toEqual(geometries.narrowNeg);
    expect(geometry(x.select(1, -1))).toEqual(geometries.select);
    expect(geometry(x.index([], [1, null, 2], [1, -1]))).toEqual(geometries.slice);
    expect(geometry(x.slice(1, 1, null, 2).slice(2, 1, -1))).toEqual(geometries.slice);
    expect(geometry(x.index("...", null, 2, [null, null, 3]))).toEqual(geometries.index);
    expect(geometry(x.index(1, [], null, [1, 4, 2]))).toEqual(geometries.index2);
    expect(x.split(2, 1).map(geometry)).toEqual(geometries.split);
    expect(x.split([1, 4], 2).map(geometry)).toEqual(geometries.splitSizes);
    expect(x.chunk(3, 2).map(geometry)).toEqual(geometries.chunk);
    expect(x.unbind(1).map(geometry)).toEqual(geometries.unbind);
    expect(x.tensorSplit(3, 2).map(geometry)).toEqual(geometries.tensorSplit);
    expect(x.tensorSplit([1, -1, 9], 2).map(geometry)).toEqual(geometries.tensorSplitIdx);
    expect(geometry(x.diagonal(1, 1, 2))).toEqual(geometries.diagonal);
    expect(geometry(x.diagonal(-1, 0, 2))).toEqual(geometries.diagonalNeg);
    expect(geometry(x.asStrided([2, 3], [7, 2], 4))).toEqual(geometries.asStrided);
    for (const view of [x.narrow(1, 1, 2), x.index("...", 0), x.diagonal(), x.asStrided([2], [3], 4)]) {
        expect(view.sharesStorageWith(x)).toBe(true);
    }
});

test("view ops read the right elements", async () => {
    const x = data([3, 4, 5]);
    expect(await x.index("...", null, 2, [null, null, 3]).toArrayAsync()).toEqual(geometries.values.index);
    expect(await x.diagonal(-1, 0, 2).toArrayAsync()).toEqual(geometries.values.diagonalNeg);
    const parts = x.tensorSplit([1, -1, 9], 2);
    for (let i = 0; i < parts.length; i++) {
        expect(await parts[i].toArrayAsync()).toEqual(geometries.values.tensorSplitIdx[i]);
    }
    expect(await x.select(2, 3).select(1, 2).select(0, 1).toArrayAsync()).toBe(33);
    expect(await x.chunk(2, 0)[1].unbind(0)[0].index(-1, [-2, null]).toArrayAsync()).toEqual([58, 59]);
});

test("view ops validate their arguments like PyTorch", () => {
    const x = data([3, 4]);
    expect(() => x.narrow(1, 3, 2)).toThrow("start (3) + length (2) exceeds dimension size (4).");
    expect(() => x.narrow(0, -4, 1)).toThrow("start out of range (expected to be in range of [-3, 3], but got -4)");
    expect(() => x.select(0, 3)).toThrow("index 3 is out of bounds for dimension 0 with size 3");
    expect(() => x.slice(1, 0, 4, 0)).toThrow("slice step must be positive");
    expect(() => x.index(0, 0, 0)).toThrow("too many indices for tensor of dimension 2");
    expect(() => x.index("...", "...")).toThrow("an index can only have a single ellipsis ('...')");
    expect(() => x.index([1] as any)).toThrow("Invalid slice [1]: expected [], [start, stop] or [start, stop, step]");
    expect(() => x.index([0, 2, 0])).toThrow("slice step must be positive");
    expect(() => x.index("1:" as any)).toThrow('Invalid index "1:"');
    expect(() => x.index(0, 4)).toThrow("index 4 is out of bounds for dimension 1 with size 4");
    expect(() => x.split([1, 1], 0)).toThrow("split_with_sizes expects split_sizes to sum exactly to 3");
    expect(() => x.chunk(0)).toThrow("chunk expects `chunks` to be greater than 0, got: 0");
    expect(() => x.diagonal(0, 1, -1)).toThrow("diagonal dimensions cannot be identical 1, -1");
    expect(() => x.asStrided([2, 2], [4, 1], 8)).toThrow("out of bounds for storage of 12 elements");
    expect(() => tensor(1).select(0, 0)).toThrow("select() cannot be applied to a 0-dim tensor.");
});

test("an elementwise op on a contiguous slice uses the contiguous kernel", async () => {
    const x = data([4, 3]);
    const y = x.narrow(0, 1, 2).neg();
    expect(kernelName(y)).toBe("neg");
    expect(await y.toArrayAsync()).toEqual([[-3, -4, -5], [-6, -7, -8]]);
    const z = x.narrow(0, 2, 2).add(x.narrow(0, 1, 2));
    expect(kernelName(z)).toBe("add");
    expect(await z.toArrayAsync()).toEqual([[9, 11, 13], [15, 17, 19]]);
});

test("elementwise ops read strided, broadcast and composed slices", async () => {
    const x = data([3, 4]);
    const inner = x.narrow(1, 1, 2);
    expect(kernelName(inner.exp())).toBe("exp_strided2");
    expect(await inner.mul(2).toArrayAsync()).toEqual([[2, 4], [10, 12], [18, 20]]);
    expect(await x.select(0, 2).expand([2, 4]).sub(x.narrow(0, 0, 2)).toArrayAsync()).toEqual([[8, 8, 8, 8], [4, 4, 4, 4]]);
    // A slice of a transpose of a slice, and an offset with stride-0 dimensions.
    const composed = data([4, 5]).narrow(0, 1, 3).t().slice(0, 1, null, 2);
    expect(geometry(composed)).toEqual({ shape: [2, 3], strides: [2, 5], offset: 6 });
    expect(await composed.add(0).toArrayAsync()).toEqual([[6, 11, 16], [8, 13, 18]]);
    const broadcast = data([2, 3]).index(1, null, null).expand([2, 2, 3]);
    expect(await broadcast.mul(ones([3])).toArrayAsync()).toEqual([[[3, 4, 5], [3, 4, 5]], [[3, 4, 5], [3, 4, 5]]]);
});

test("in-place ops through a slice write the base", async () => {
    const x = data([3, 4], 1, 1);
    x.narrow(0, 1, 1).add_(100);
    x.index([], [null, null, 3]).mul_(-1);
    x.select(0, 2).sub_(x.select(0, 0));
    expect(await x.toArrayAsync()).toEqual([[-1, 2, 3, -4], [-105, 106, 107, -108], [-8, 8, 8, -8]]);
});

test("copy_, fill_ and zero_ write through views", async () => {
    const x = zeros([3, 4]);
    x.index([], 1).copy_(tensor([1, 2, 3]));
    x.narrow(1, 2, 2).fill_(7);
    x.select(1, 3).copy_(tensor([5]));
    x.index(1, [2, null]).zero_();
    expect(await x.toArrayAsync()).toEqual([[0, 1, 7, 5], [0, 2, 0, 0], [0, 3, 7, 5]]);
    expect(() => data([3]).expand([2, 3]).copy_(ones([2, 3]))).toThrow();
});

test("a key-value cache written in place keeps each step's pending reads", async () => {
    const cache = zeros([1, 2, 4, 3]);
    const sums: Tensor[] = [];
    for (let pos = 0; pos < 4; pos++) {
        cache.index([], [], pos).copy_(data([1, 2, 3], 1, 10 * pos));
        sums.push(cache.narrow(2, 0, pos + 1).sum([0, 2, 3]));
    }
    const expected = [[3, 12], [36, 54], [99, 126], [192, 228]];
    for (let pos = 0; pos < 4; pos++) {
        expect(await sums[pos].toArrayAsync()).toEqual(expected[pos]);
    }
    expect(await cache.index(0, 1, [], 0).toArrayAsync()).toEqual([3, 13, 23, 33]);
});

test("reductions over slices", async () => {
    const y = data([4, 6]);
    await expectClose(y.index([1, null], [1, null]).sum(0), [39.0, 42.0, 45.0, 48.0, 51.0]);
    await expectClose(y.index([1, null], [1, null, 2]).mean(1), [9.0, 15.0, 21.0]);
    await expectClose(y.index([], [4, null]).mul(0.1).prod(0), [1.408000111579895, 2.1505000591278076]);
    // Enough elements that the sum is split into partial sums.
    const big = tensor(arange(5000 * 3).map((i) => i % 7)).reshape([5000, 3]);
    expect(await big.select(1, 1).sum().toArrayAsync()).toBe(14999.0);
});

test("matmul on a split QKV projection", async () => {
    const [q, k, v] = data([2, 3, 12], 0.1).split(4, -1);
    await expectClose(q.matmul(k.transpose(-2, -1)).matmul(v), [[[8.328001022338867, 8.658000946044922, 8.988000869750977, 9.318000793457031], [72.552001953125, 75.4020004272461, 78.25199890136719, 81.10200500488281], [136.7760009765625, 142.14601135253906, 147.51600646972656, 152.88601684570312]], [[1392.2401123046875, 1416.330078125, 1440.4200439453125, 1464.510009765625], [1837.488037109375, 1869.2822265625, 1901.076171875, 1932.8701171875], [2282.736083984375, 2322.234130859375, 2361.73193359375, 2401.22998046875]]]);
    const vector = k.select(1, 2).select(0, 1);
    await expectClose(q.select(0, 1).matmul(vector), [98.30000305175781, 129.74000549316406, 161.17999267578125]);
    await expectClose(vector.matmul(q.select(0, 1).t()), [98.30000305175781, 129.74000549316406, 161.17999267578125]);
});

test("conv2d reads sliced input, weight and bias", async () => {
    const input = data([2, 3, 5, 6], 0.01).index([], [1, 3], [1, null], [null, 5]);
    const weight = data([4, 3, 3, 3], 0.1, -1).index([], [1, null]);
    const bias = tensor(arange(10)).slice(0, 2, null, 2);
    await expectClose(conv2d(input, weight, bias, 1, 1), [[[[6.720000267028809, 8.812000274658203, 8.920000076293945, 9.027999877929688, 6.48799991607666], [8.476999282836914, 11.27299976348877, 11.408000946044922, 11.543001174926758, 8.038999557495117], [9.052999496459961, 12.083000183105469, 12.218000411987305, 12.35300064086914, 8.543001174926758], [6.035999774932861, 7.696000099182129, 7.768000602722168, 7.840000152587891, 5.636000156402588]], [[20.492000579833984, 28.632001876831055, 29.064001083374023, 29.49599838256836, 20.90799903869629], [29.10700035095215, 41.46099853515625, 42.08200454711914, 42.7030029296875, 29.641000747680664], [31.62700080871582, 45.18699645996094, 45.80800247192383, 46.42900085449219, 32.08899688720703], [22.399999618530273, 31.40399932861328, 31.80000114440918, 32.19599914550781, 22.647998809814453]], [[34.263999938964844, 48.45199966430664, 49.20800018310547, 49.9640007019043, 35.327999114990234], [49.736995697021484, 71.64900207519531, 72.75599670410156, 73.86299896240234, 51.24300003051758], [54.20100021362305, 78.29100036621094, 79.39799499511719, 80.5050048828125, 55.6349983215332], [38.763999938964844, 55.11199951171875, 55.83199691772461, 56.551998138427734, 39.65999984741211]], [[48.0359992980957, 68.27200317382812, 69.35200500488281, 70.4320068359375, 49.74800109863281], [70.36699676513672, 101.83699798583984, 103.43000030517578, 105.02299499511719, 72.84500122070312], [76.77499389648438, 111.39501190185547, 112.98799896240234, 114.58100128173828, 79.18099975585938], [55.12799835205078, 78.81999969482422, 79.86399841308594, 80.90800476074219, 56.67200469970703]]], [[[13.559999465942383, 18.531999588012695, 18.639999389648438, 18.748001098632812, 12.608000755310059], [17.117000579833984, 23.422998428344727, 23.557998657226562, 23.69300079345703, 15.598999977111816], [17.69300079345703, 24.232999801635742, 24.368000030517578, 24.50299835205078, 16.10300064086914], [10.7160005569458, 14.175999641418457, 14.248000144958496, 14.319999694824219, 9.596000671386719]], [[46.772003173828125, 67.51200103759766, 67.94400024414062, 68.3759994506836, 46.46799850463867], [66.90699768066406, 97.35099792480469, 97.97200012207031, 98.59300231933594, 66.36100006103516], [69.42699432373047, 101.07699584960938, 101.69800567626953, 102.3189926147461, 68.80899810791016], [46.52000045776367, 67.04400634765625, 67.44000244140625, 67.83599853515625, 46.04800033569336]], [[79.98400115966797, 116.49198913574219, 117.24800109863281, 118.00399780273438, 80.32799530029297], [116.6969985961914, 171.27899169921875, 172.385986328125, 173.4929962158203, 117.12298583984375], [121.16099548339844, 177.92100524902344, 179.02798461914062, 180.135009765625, 121.5149917602539], [82.3239974975586, 119.91200256347656, 120.63199615478516, 121.35199737548828, 82.5]], [[113.19599914550781, 165.47198486328125, 166.55201721191406, 167.6320037841797, 114.18800354003906], [166.48699951171875, 245.20700073242188, 246.79998779296875, 248.39300537109375, 167.88499450683594], [172.89500427246094, 254.76499938964844, 256.3580322265625, 257.95098876953125, 174.22100830078125], [118.12799835205078, 172.78001403808594, 173.82398986816406, 174.8679962158203, 118.95199584960938]]]], 4);
});

test("uniform_ fills only the elements of a view", async () => {
    const x = zeros([4, 5]);
    x.narrow(0, 1, 2).uniform_(1, 2);
    x.index(3, [1, null, 2]).uniform_(3, 4);
    const rows = (await x.toArrayAsync()) as number[][];
    const inRange = (v: number, lo: number) => v >= lo && v < lo + 1;
    expect(rows[0]).toEqual([0, 0, 0, 0, 0]);
    expect(rows[1].concat(rows[2]).every((v) => inRange(v, 1))).toBe(true);
    expect(rows[3].map((v, i) => (i % 2 === 1 ? inRange(v, 3) : v === 0))).toEqual([true, true, true, true, true]);
});

test("clone and readback honor the storage offset", async () => {
    const x = data([3, 4]);
    const slice = x.index([1, null], [1, 3]);
    expect(await slice.toArrayAsync()).toEqual([[5, 6], [9, 10]]);
    const cloned = clone(slice);
    expect(cloned.storageOffset).toBe(0);
    x.zero_();
    expect(await cloned.toArrayAsync()).toEqual([[5, 6], [9, 10]]);
});

test("safetensors saves views from their storage offset", async () => {
    if (typeof globalThis.TextEncoder === "undefined") {
        return;
    }
    const y = data([3, 4]);
    const buffer = await saveSafetensorsAsync({ a: y.narrow(0, 1, 2), b: y.index([], 2) });
    const headerSize = Number(new DataView(buffer).getBigUint64(0, true));
    const values = Array.from(new Float32Array(buffer.slice(8 + headerSize)));
    expect(values).toEqual([4, 5, 6, 7, 8, 9, 10, 11, 2, 6, 10]);
});

test("cat and stack copy views into one output", async () => {
    const x = data([3, 4]);
    const parts = x.split([1, 3], 1);
    expect(await cat([parts[1], parts[0]], 1).toArrayAsync()).toEqual([[1, 2, 3, 0], [5, 6, 7, 4], [9, 10, 11, 8]]);
    expect(await cat([x.narrow(0, 2, 1), tensor([]), x.narrow(0, 0, 1)]).toArrayAsync()).toEqual([[8, 9, 10, 11], [0, 1, 2, 3]]);
    expect(await stack(x.unbind(1).slice(0, 2), -1).toArrayAsync()).toEqual([[0, 1], [4, 5], [8, 9]]);
    expect(await stack([x.select(0, 1), x.select(0, 2)]).toArrayAsync()).toEqual([[4, 5, 6, 7], [8, 9, 10, 11]]);
    expect(() => cat([])).toThrow("cat(): expected a non-empty list of Tensors");
    expect(() => cat([x, data([3, 2])])).toThrow(
        "Sizes of tensors must match except in dimension 0. Expected size 4 but got size 2 for tensor number 1 in the list."
    );
    expect(() => stack([x, x.t()])).toThrow("stack expects each tensor to be equal size");
});

const grads = {"narrow": [[0.0, 1.0, 2.0, 0.0], [0.0, 3.0, 4.0, 0.0], [0.0, 5.0, 6.0, 0.0]], "chunk": [[-0.416146844625473, 0.1414743959903717, -2.0, -1.0], [3.0, 3.5103302001953125, 2.0, 3.0], [-2.0807342529296875, -4.806861400604248, 6.0, 7.0]], "split": [[3.0, 0.022313017398118973, 0.03678794577717781, 0.060653068125247955], [3.0, 0.16487212479114532, 0.27182817459106445, 0.44816890358924866], [3.0, 1.2182494401931763, 2.0085537433624268, 3.3115451335906982]], "unbind": [[1.0, 1.0, 1.0, 1.0], [2.0, 2.5, 3.0, 3.5], [0.0, 0.5, 1.0, 1.5]], "index": [[0.0, 0.0, 0.0, 0.0], [1.0, 0.0, 2.0, 0.0], [3.0, 1.0, 6.0, 0.0]], "diagonal": [[0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 2.0, 0.0], [0.0, 0.0, 0.0, 3.0]], "cat": [[3.0, 3.0, 4.0, 11.0], [15.0, 9.0, 10.0, 23.0], [27.0, 15.0, 16.0, 35.0]], "stack": [[1.0, 3.0, 5.0, 7.0], [0.0, 0.0, 0.0, 0.0], [2.0, 4.0, 6.0, 8.0]], "tensorSplit": [[1.0, 1.0, 2.0, 3.0], [1.0, 1.0, 2.0, 3.0], [1.0, 1.0, 2.0, 3.0]], "asStrided": [[0.0, 1.0, 2.0, 0.0], [0.0, 3.0, 4.0, 0.0], [0.0, 0.0, 0.0, 0.0]], "composed": [[0.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 3.0], [0.0, 2.0, 0.0, 4.0]], "reduceSlice": [[0.0, 0.3333333432674408, 0.6666666865348816, 0.0], [11.0, 11.333333015441895, 11.666666984558105, 11.0], [3.0, 3.3333332538604736, 3.6666667461395264, 3.0]]} as any;

// GPUs compute transcendental functions with less precision.
async function expectGrad(name: string, f: (a: Tensor) => Tensor, digits: number = 5) {
    const a = tensor({ data: [[-2, -1.5, -1, -0.5], [0, 0.5, 1, 1.5], [2, 2.5, 3, 3.5]], requiresGrad: true });
    f(a).backward();
    await expectClose(a.grad!, grads[name], digits);
}

test("gradients of narrow, chunk and split", async () => {
    await expectGrad("narrow", (a) => a.narrow(1, 1, 2).mul(weights([3, 2])).sum());
    await expectGrad("chunk", (a) => {
        const [c0, c1] = a.chunk(2, 1);
        return c0.sin().mul(weights([3, 2])).sum().add(c1.mul(c1).sum());
    }, 4);
    await expectGrad("split", (a) => {
        const [s0, s1] = a.split([1, 3], 1);
        return s0.mul(3).sum().add(s1.exp().mul(0.1).sum());
    });
    await expectGrad("tensorSplit", (a) =>
        a.tensorSplit(3, 1).map((p, i) => p.mul(i + 1).sum()).reduce((s, t) => s.add(t))
    );
});

test("gradients of select, unbind, indexing and diagonal", async () => {
    await expectGrad("unbind", (a) => {
        const rows = a.unbind(0);
        return rows[0].sum().add(rows[2].mul(rows[1]).sum());
    });
    await expectGrad("index", (a) =>
        index(a, [1, null], [null, null, 2]).mul(weights([2, 2])).sum().add(a.index(-1, null, [1, 3]).mul(weights([1, 2])).sum())
    );
    await expectGrad("diagonal", (a) => a.diagonal(1).mul(weights([3])).sum());
    await expectGrad("composed", (a) => a.narrow(0, 1, 2).t().slice(0, 1, null, 2).mul(weights([2, 2])).sum());
    await expectGrad("asStrided", (a) => asStrided(a, [2, 2], [4, 1], 1).mul(weights([2, 2])).sum());
});

test("gradients of cat, stack and reductions of slices", async () => {
    await expectGrad("cat", (a) => cat([a.narrow(1, 0, 1), a, a.select(1, 3).unsqueeze(1)], 1).mul(weights([3, 6])).sum());
    await expectGrad("stack", (a) => stack([a.select(0, 0), a.select(0, 2)], 1).mul(weights([4, 2])).sum());
    await expectGrad("reduceSlice", (a) =>
        a.index([], [1, 3]).mean(0).mul(weights([2])).sum().add(a.index([1, null]).sum(1).prod())
    );
});

test("the gradients of cat's inputs are views of its output's gradient", async () => {
    const a = tensor({ data: [1, 2], requiresGrad: true });
    const b = tensor({ data: [3, 4, 5], requiresGrad: true });
    cat([a, b]).backward(tensor([10, 20, 30, 40, 50]));
    expect(b.grad!.storageOffset).toBe(2);
    expect(b.grad!.sharesStorageWith(a.grad!)).toBe(true);
    expect(await a.grad!.toArrayAsync()).toEqual([10, 20]);
    expect(await b.grad!.toArrayAsync()).toEqual([30, 40, 50]);
});

test("asStrided rejects gradients it cannot scatter", () => {
    const a = tensor({ data: [[1, 2], [3, 4]], requiresGrad: true });
    expect(() => a.asStrided([2, 2], [0, 1])).toThrow("do not address an element twice");
    expect(() => a.t().asStrided([2], [1])).toThrow("only supported for contiguous inputs");
});

test("a parameter shares the storage of the view it is made from", async () => {
    const x = tensor([0, 1, 2, 3]);
    const p = new Parameter(x.narrow(0, 1, 2), false);
    expect(p.storageOffset).toBe(1);
    expect(p.sharesStorageWith(x)).toBe(true);
    p.mul_(10);
    expect(await x.toArrayAsync()).toEqual([0, 10, 20, 3]);
});

