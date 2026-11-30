import { Shape, Shapeish, broadcastShape, elementwiseLayout, getShape, shapeSize } from "./shape";

test("number to shape", () => {
    expect(getShape(1)).toEqual([1]);
});

test("shape to shape", () => {
    expect(getShape([1, 2, 3])).toEqual([1, 2, 3]);
});

test("size of empty shape is 1", () => {
    expect(shapeSize([])).toBe(1);
});

test("broadcastShape follows PyTorch rules", () => {
    expect(broadcastShape([2, 1, 3, 1], [3, 4])).toEqual([2, 1, 3, 4]);
    expect(broadcastShape([0], [1])).toEqual([0]);
    expect(broadcastShape([], [2, 3])).toEqual([2, 3]);
    expect(() => broadcastShape([2], [3])).toThrow();
});

test("elementwiseLayout of contiguous operands is contiguous", () => {
    const layout = elementwiseLayout([2, 3], [{ shape: [2, 3], strides: [3, 1] }]);
    expect(layout.contiguous).toBe(true);
    expect(layout.size).toBe(6);
});

test("elementwiseLayout of a broadcast operand is strided", () => {
    const layout = elementwiseLayout([2, 2], [
        { shape: [2, 2], strides: [2, 1] },
        { shape: [2], strides: [1] },
    ]);
    expect(layout.contiguous).toBe(false);
    expect(layout.shape).toEqual([2, 2]);
    expect(layout.strides).toEqual([[2, 1], [0, 1]]);
});

test("elementwiseLayout merges dimensions every operand steps over seamlessly", () => {
    const layout = elementwiseLayout([2, 3, 4], [
        { shape: [2, 3, 4], strides: [12, 4, 1] },
        { shape: [4], strides: [1] },
    ]);
    expect(layout.shape).toEqual([6, 4]);
    expect(layout.strides).toEqual([[4, 1], [0, 1]]);
});

test("elementwiseLayout drops size-1 dimensions", () => {
    const layout = elementwiseLayout([3, 1, 2], [{ shape: [3, 1, 2], strides: [1, 7, 3] }]);
    expect(layout.shape).toEqual([3, 2]);
    expect(layout.strides).toEqual([[1, 3]]);
});

test("elementwiseLayout of a sliced row is contiguous", () => {
    const layout = elementwiseLayout([4], [{ shape: [1, 4], strides: [8, 1] }]);
    expect(layout.contiguous).toBe(true);
});

test("elementwiseLayout merges ranks above 8 when it can", () => {
    const shape = [2, 2, 2, 2, 2, 2, 2, 2, 2];
    const strides = [256, 128, 64, 32, 16, 8, 4, 2, 1];
    const layout = elementwiseLayout(shape, [{ shape, strides: strides.map((s) => s * 2) }]);
    expect(layout.shape).toEqual([512]);
    expect(layout.strides).toEqual([[2]]);
});

test("elementwiseLayout rejects more than 8 unmergeable dimensions", () => {
    const shape = [2, 2, 2, 2, 2, 2, 2, 2, 2];
    const strides = [1, 2, 4, 8, 16, 32, 64, 128, 256];
    expect(() => elementwiseLayout(shape, [{ shape, strides }])).toThrow();
});
