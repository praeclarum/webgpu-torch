import {
    Shape,
    Shapeish,
    broadcastShape,
    diagonalView,
    elementwiseLayout,
    getShape,
    reductionLayout,
    shapeSize,
    stridedShapeIsDense,
    stridedShapeIsNonOverlapping,
    stridedViewExtent,
} from "./shape";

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

test("reductionLayout merges contiguous dims", () => {
    expect(reductionLayout({ shape: [2, 3, 4], strides: [12, 4, 1] }, [1, 2])).toEqual({
        keptShape: [2], keptStrides: [12], reduceShape: [12], reduceStrides: [1], outputSize: 2, reduceSize: 12,
    });
    expect(reductionLayout({ shape: [2, 3, 4], strides: [12, 4, 1] }, [0, 2])).toEqual({
        keptShape: [3], keptStrides: [4], reduceShape: [2, 4], reduceStrides: [12, 1], outputSize: 3, reduceSize: 8,
    });
});

test("reductionLayout of a transposed input orders reduced dims by stride", () => {
    expect(reductionLayout({ shape: [4, 3], strides: [1, 4] }, [0, 1])).toEqual({
        keptShape: [], keptStrides: [], reduceShape: [12], reduceStrides: [1], outputSize: 1, reduceSize: 12,
    });
    expect(reductionLayout({ shape: [4, 3], strides: [1, 4] }, [0])).toEqual({
        keptShape: [3], keptStrides: [4], reduceShape: [4], reduceStrides: [1], outputSize: 3, reduceSize: 4,
    });
});

test("reductionLayout drops size-1 dims and keeps expanded strides", () => {
    expect(reductionLayout({ shape: [3, 1, 4], strides: [1, 1, 0] }, [2])).toEqual({
        keptShape: [3], keptStrides: [1], reduceShape: [4], reduceStrides: [0], outputSize: 3, reduceSize: 4,
    });
});

test("reductionLayout pads an empty reduction", () => {
    expect(reductionLayout({ shape: [2, 1], strides: [1, 1] }, [1])).toEqual({
        keptShape: [2], keptStrides: [1], reduceShape: [1], reduceStrides: [0], outputSize: 2, reduceSize: 1,
    });
});

test("dense layouts are permutations of contiguous storage", () => {
    expect(stridedShapeIsDense({ shape: [2, 3], strides: [3, 1] })).toBe(true);
    expect(stridedShapeIsDense({ shape: [3, 2], strides: [1, 3] })).toBe(true);
    expect(stridedShapeIsDense({ shape: [2, 1, 3], strides: [3, 99, 1] })).toBe(true);
    expect(stridedShapeIsDense({ shape: [0, 3], strides: [1, 5] })).toBe(true);
    expect(stridedShapeIsDense({ shape: [3, 2], strides: [4, 2] })).toBe(false);
    expect(stridedShapeIsDense({ shape: [2, 3], strides: [0, 1] })).toBe(false);
});

test("stridedViewExtent spans the first to the last element addressed", () => {
    expect(stridedViewExtent({ shape: [2, 3], strides: [5, 1], storageOffset: 4 })).toEqual([4, 11]);
    expect(stridedViewExtent({ shape: [3, 2], strides: [0, 2], storageOffset: 1 })).toEqual([1, 3]);
    expect(stridedViewExtent({ shape: [2, 0], strides: [5, 1], storageOffset: 4 })).toBeNull();
    expect(stridedViewExtent({ shape: [], strides: [], storageOffset: 7 })).toEqual([7, 7]);
});

test("stridedShapeIsNonOverlapping detects elements addressed twice", () => {
    expect(stridedShapeIsNonOverlapping({ shape: [2, 3], strides: [1, 2] })).toBe(true);
    expect(stridedShapeIsNonOverlapping({ shape: [2, 2], strides: [5, 2] })).toBe(true);
    expect(stridedShapeIsNonOverlapping({ shape: [2, 3], strides: [0, 1] })).toBe(false);
    expect(stridedShapeIsNonOverlapping({ shape: [3, 3], strides: [1, 2] })).toBe(false);
    expect(stridedShapeIsNonOverlapping({ shape: [1, 3], strides: [0, 1] })).toBe(true);
});

test("diagonalView of an empty diagonal stays at its input's offset", () => {
    const view = { shape: [2, 3], strides: [3, 1], storageOffset: 5 };
    expect(diagonalView(view, 3, 0, 1)).toEqual({ shape: [0], strides: [4], storageOffset: 5 });
    expect(diagonalView(view, -1, 0, 1)).toEqual({ shape: [1], strides: [4], storageOffset: 8 });
});
