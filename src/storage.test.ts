import { BufferHeap, HeapBuffer, flatDataToArray, stridedDataToFlat } from "./storage";

test("array readback honors innermost view strides", () => {
    const data = new Float32Array([1, 2, 3, 4, 5, 6]);
    expect(flatDataToArray(data, { shape: [2, 3], strides: [1, 2], storageOffset: 0 })).toEqual([[1, 3, 5], [2, 4, 6]]);
    expect(flatDataToArray(data, { shape: [2, 3], strides: [1, 0], storageOffset: 0 })).toEqual([[1, 1, 1], [2, 2, 2]]);
    expect(flatDataToArray(data, { shape: [2], strides: [1], storageOffset: 0 })).toEqual([1, 2]);
});

test("flat data conversion rejects out-of-bounds logical elements", () => {
    const data = new Float32Array([1, 2, 3]);
    expect(() => flatDataToArray(data, { shape: [4], strides: [1], storageOffset: 0 })).toThrow();
    expect(() => flatDataToArray(data, { shape: [2], strides: [3], storageOffset: 0 })).toThrow();
    expect(() => flatDataToArray(data, { shape: [2], strides: [1], storageOffset: 2 })).toThrow();
});

test("array readback starts at the storage offset", () => {
    const data = new Float32Array([1, 2, 3, 4, 5, 6]);
    expect(flatDataToArray(data, { shape: [2, 2], strides: [3, 1], storageOffset: 1 })).toEqual([[2, 3], [5, 6]]);
    expect(flatDataToArray(data, { shape: [], strides: [], storageOffset: 4 })).toBe(5);
});

test("strided data flattens in row-major order", () => {
    const data = new Float32Array([1, 2, 3, 4, 5, 6]);
    const contiguous = stridedDataToFlat(data, { shape: [2, 2], strides: [2, 1], storageOffset: 2 });
    expect(Array.from(contiguous)).toEqual([3, 4, 5, 6]);
    expect(contiguous.buffer).toBe(data.buffer);
    expect(Array.from(stridedDataToFlat(data, { shape: [2, 2], strides: [1, 3], storageOffset: 1 }))).toEqual([2, 5, 3, 6]);
    expect(Array.from(stridedDataToFlat(data, { shape: [3, 2], strides: [0, 2], storageOffset: 1 }))).toEqual([2, 4, 2, 4, 2, 4]);
});

test("buffer heap retains buffer", () => {
    const a = new ArrayBuffer(128);
    const heap = new BufferHeap(a, 128, 0);
    expect(heap.buffer).toBe(a);
});

test("buffer heap with non power of two size fails", () => {
    expect(() => {
        new BufferHeap(null, 100, 0);
    }).toThrow();
});

test("buffer heap with power of two size succeeds", () => {
    const heap = new BufferHeap(null, 128, 0);
    expect(heap.size).toBe(128);
});

test("buffer heap alloc 16", () => {
    const heap = new BufferHeap(null, 128, 0);
    const buffer = heap.alloc(16);
    expect(buffer).not.toBeNull();
    expect(buffer!.byteSize).toBe(16);
});

test("buffer heap alloc larger than min order", () => {
    const heap = new BufferHeap(null, 128, 8);
    const buffer = heap.alloc(16);
    expect(buffer).toBeNull();
});

test("buffer heap too much", () => {
    const heap = new BufferHeap(null, 128, 0);
    for (let i = 0; i < 8; i++) {
        const buffer = heap.alloc(16);
        expect(buffer).not.toBeNull();
    }
    const badBuffer = heap.alloc(16);
    expect(badBuffer).toBeNull();
});

test("buffer heap free from too much", () => {
    const heap = new BufferHeap(null, 128, 0);
    const buffers: HeapBuffer<null>[] = [];
    for (let i = 0; i < 16; i++) {
        const buffer = heap.alloc(8);
        expect(buffer).not.toBeNull();
        buffers.push(buffer!);
    }
    const badBuffer = heap.alloc(16);
    expect(badBuffer).toBeNull();
    heap.free(buffers[1]);
    heap.free(buffers[0]);
    const goodBuffer = heap.alloc(16);
    expect(goodBuffer).not.toBeNull();
});
