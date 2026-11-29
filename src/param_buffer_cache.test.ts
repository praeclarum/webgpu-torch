import { tensor } from "./ops_artisanal";
import {
    ParamBufferAllocator,
    ParamBufferCache,
    defaultParamBufferCacheCapacity,
} from "./param_buffer_cache";

type FakeBuffer = { id: number; values: number[] };

// Models a GPU queue: writes and submits execute in order, and a submitted
// dispatch reads its params buffer only when the queue is flushed.
class FakeQueue implements ParamBufferAllocator<FakeBuffer> {
    created = 0;
    writes = 0;
    private ops: (() => void)[] = [];
    results: number[] = [];
    create(data: ArrayBuffer): FakeBuffer {
        this.created++;
        return { id: this.created, values: Array.from(new Float32Array(data)) };
    }
    write(buffer: FakeBuffer, data: ArrayBuffer): void {
        this.writes++;
        const values = Array.from(new Float32Array(data));
        this.ops.push(() => {
            buffer.values = values;
        });
    }
    submit(buffer: FakeBuffer): void {
        this.ops.push(() => {
            this.results.push(buffer.values[0]);
        });
    }
    flush(): void {
        for (const op of this.ops) op();
        this.ops = [];
    }
}

function data(value: number): ArrayBuffer {
    return new Float32Array([value]).buffer;
}

test("param buffer cache reuses buffer for repeated params", () => {
    const queue = new FakeQueue();
    const cache = new ParamBufferCache(queue, 4);
    const a = cache.get("1", () => data(1));
    const b = cache.get("1", () => data(1));
    const c = cache.get("2", () => data(2));
    const d = cache.get("1", () => data(1));
    expect(a).toBe(b);
    expect(a).toBe(d);
    expect(c).not.toBe(a);
    expect(queue.created).toBe(2);
    expect(queue.writes).toBe(0);
    expect(cache.size).toBe(2);
});

test("param buffer cache is bounded under many distinct params", () => {
    const queue = new FakeQueue();
    const cache = new ParamBufferCache(queue, 8);
    for (let i = 0; i < 1000; i++) {
        cache.get(String(i), () => data(i));
    }
    expect(cache.size).toBe(8);
    expect(queue.created).toBe(8);
    expect(queue.writes).toBe(992);
});

test("param buffer cache evicts least recently used", () => {
    const queue = new FakeQueue();
    const cache = new ParamBufferCache(queue, 2);
    const one = cache.get("1", () => data(1));
    cache.get("2", () => data(2));
    cache.get("1", () => data(1));
    const three = cache.get("3", () => data(3));
    expect(cache.has("1")).toBe(true);
    expect(cache.has("2")).toBe(false);
    expect(cache.has("3")).toBe(true);
    expect(three).not.toBe(one);
});

test("param buffer cache recycling preserves in-flight dispatch values", () => {
    const queue = new FakeQueue();
    const cache = new ParamBufferCache(queue, 3);
    const expected: number[] = [];
    for (let i = 0; i < 50; i++) {
        const v = (i * 7) % 11;
        queue.submit(cache.get(String(v), () => data(v)));
        expected.push(v);
    }
    queue.flush();
    expect(queue.results).toEqual(expected);
    expect(cache.size).toBe(3);
});

test("param buffer cache rejects invalid capacity", () => {
    expect(() => new ParamBufferCache(new FakeQueue(), 0)).toThrow();
});

test("webgpu param buffers stay bounded with many distinct scalars", async () => {
    const x = tensor([1, 2, 3]);
    const kernel = x.device.getKernel("add_scalar", { dtype: "float32" });
    const cache = (kernel as any).paramsBufferCache as
        | ParamBufferCache<unknown>
        | undefined;
    const n = defaultParamBufferCacheCapacity * 3 + 5;
    const ys = [];
    // Submit all dispatches before reading any back so recycled buffers are
    // rewritten while earlier dispatches may still be in flight.
    for (let i = 0; i < n; i++) {
        ys.push(x.add(i + 0.5).eager());
    }
    for (let i = 0; i < n; i++) {
        const y = (await ys[i].toArrayAsync()) as number[];
        expect(y).toEqual([1 + i + 0.5, 2 + i + 0.5, 3 + i + 0.5]);
    }
    if (cache === undefined) {
        // CPU kernels have no parameter buffers
        expect(x.device.type).toBe("cpu");
        return;
    }
    expect(cache.size).toBeLessThanOrEqual(cache.capacity);
});
