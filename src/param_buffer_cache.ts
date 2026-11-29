/**
 * Allocates and updates the buffers held by a ParamBufferCache.
 * On WebGPU, `write` must be `queue.writeBuffer`, which is ordered
 * after every previously submitted command buffer.
 */
export interface ParamBufferAllocator<B> {
    create(data: ArrayBuffer): B;
    write(buffer: B, data: ArrayBuffer): void;
}

export const defaultParamBufferCacheCapacity = 64;

/**
 * Bounded LRU cache of kernel parameter buffers keyed by parameter values.
 *
 * A hit returns the cached buffer with no GPU work. A miss below capacity
 * creates a buffer. A miss at capacity recycles the least recently used
 * buffer by writing the new values into it, so after warm-up no buffers are
 * allocated or destroyed.
 *
 * Recycling is safe with in-flight work only if every command buffer that
 * binds a returned buffer is submitted before the next call to `get`. Queue
 * writes are then ordered after those submissions, so pending dispatches
 * still read the values they were encoded with.
 */
export class ParamBufferCache<B> {
    private readonly _entries = new Map<string, B>();
    private readonly _allocator: ParamBufferAllocator<B>;
    private _lastKey: string | null = null;
    private _lastBuffer: B | null = null;
    readonly capacity: number;

    constructor(
        allocator: ParamBufferAllocator<B>,
        capacity: number = defaultParamBufferCacheCapacity
    ) {
        if (!(capacity >= 1)) {
            throw new Error(
                `Param buffer cache capacity must be at least 1, got ${capacity}`
            );
        }
        this._allocator = allocator;
        this.capacity = Math.floor(capacity);
    }

    get size(): number {
        return this._entries.size;
    }

    has(key: string): boolean {
        return this._entries.has(key);
    }

    get(key: string, getData: () => ArrayBuffer): B {
        if (key === this._lastKey) {
            return this._lastBuffer as B;
        }
        const entries = this._entries;
        const cached = entries.get(key);
        if (cached !== undefined) {
            // Move to the most recently used position
            entries.delete(key);
            entries.set(key, cached);
            this._lastKey = key;
            this._lastBuffer = cached;
            return cached;
        }
        let buffer: B;
        if (entries.size < this.capacity) {
            buffer = this._allocator.create(getData());
        } else {
            const oldestKey = entries.keys().next().value as string;
            buffer = entries.get(oldestKey) as B;
            entries.delete(oldestKey);
            this._allocator.write(buffer, getData());
        }
        entries.set(key, buffer);
        this._lastKey = key;
        this._lastBuffer = buffer;
        return buffer;
    }
}
