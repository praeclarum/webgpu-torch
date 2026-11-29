export type Dtype = "int8" | "uint8" | "float16" | "int32" | "uint32" | "float32" | "int64";

export type ATypedArray = Int8Array | Uint8Array | Float16Array | Int32Array | Uint32Array | Float32Array;

// Float16Array is missing from older runtimes (Node < 24, Chrome < 135,
// Safari < 18.2), so never reference the global directly at load time.
const Float16ArrayCtor: typeof Float16Array | undefined = (
    globalThis as { Float16Array?: typeof Float16Array }
).Float16Array;

export function isFloat16Array(value: unknown): value is Float16Array {
    return Float16ArrayCtor !== undefined && value instanceof Float16ArrayCtor;
}

const dtypeArrayCtors = {
    "int8": Int8Array,
    "uint8": Uint8Array,
    "float16": Float16ArrayCtor,
    "int32": Int32Array,
    "uint32": Uint32Array,
    "float32": Float32Array,
};

function getTypedArrayCtor(dtype: Dtype) {
    if (dtype === "int64") {
        throw new Error("int64 not supported");
    }
    const ctor = dtypeArrayCtors[dtype];
    if (ctor === undefined) {
        if (dtype === "float16") {
            throw new Error(
                "float16 requires Float16Array, which this JavaScript runtime does not provide"
            );
        }
        throw new Error(`Invalid dtype \"${dtype}\"`);
    }
    return ctor;
}

export function newTypedArrayForDtype(length: number, dtype: Dtype) {
    const ctor = getTypedArrayCtor(dtype);
    return new ctor(length);
}

export function dtypedBufferToTypedArray(dtype: Dtype, buffer: ArrayBuffer, byteOffset?: number, byteLength?: number): ATypedArray {
    const ctor = getTypedArrayCtor(dtype);
    if (byteOffset === undefined) {
        byteOffset = 0;
    }
    if (byteLength === undefined) {
        byteLength = buffer.byteLength - byteOffset;
    }
    const length = byteLength / ctor.BYTES_PER_ELEMENT;
    return new ctor(buffer, byteOffset, length);
}

export function dtypeByteSize(dtype: Dtype): number {
    switch (dtype) {
        case "int8":
            return 1;
        case "uint8":
            return 1;
        case "float16":
            return 2;
        case "int32":
            return 4;
        case "uint32":
            return 4;
        case "float32":
            return 4;
        case "int64":
            return 8;
        default:
            throw new Error(`Invalid dtype ${dtype}`);
    }
}

export function getDtype(dtype?: Dtype | ATypedArray | null, defaultType?: Dtype): Dtype {
    if (dtype === null || dtype === undefined) {
        return defaultType || "float32";
    } else if (dtype === "int8") {
        return "int8";
    } else if (dtype === "uint8") {
        return "uint8";
    } else if (dtype === "float16") {
        return "float16";
    } else if (dtype === "int32") {
        return "int32";
    } else if (dtype === "uint32") {
        return "uint32";
    } else if (dtype === "float32") {
        return "float32";
    } else if (dtype instanceof Int8Array) {
        return "int8";
    } else if (dtype instanceof Uint8Array) {
        return "uint8";
    } else if (isFloat16Array(dtype)) {
        return "float16";
    } else if (dtype instanceof Int32Array) {
        return "int32";
    } else if (dtype instanceof Uint32Array) {
        return "uint32";
    } else if (dtype instanceof Float32Array) {
        return "float32";
    } else {
        throw new Error(`Invalid dtype ${JSON.stringify(dtype)}`);
    }
}
