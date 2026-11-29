import { BufferHeap, HeapBuffer, flatDataToArray } from "./storage";

test("array readback honors innermost view strides", () => {
    const data = new Float32Array([1, 2, 3, 4, 5, 6]);
    expect(flatDataToArray(data, [2, 3], [1, 2])).toEqual([[1, 3, 5], [2, 4, 6]]);
    expect(flatDataToArray(data, [2, 3], [1, 0])).toEqual([[1, 1, 1], [2, 2, 2]]);
    expect(flatDataToArray(data, [2], [1])).toEqual([1, 2]);
});

test("flat data conversion rejects out-of-bounds logical elements", () => {
    const data = new Float32Array([1, 2, 3]);
    expect(() => flatDataToArray(data, [4], [1])).toThrow();
    expect(() => flatDataToArray(data, [2], [3])).toThrow();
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
