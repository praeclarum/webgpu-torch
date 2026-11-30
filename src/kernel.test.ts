import { tensor } from "./ops_artisanal";
import { registry } from "./kernels";
import { bindingOffsetParameter, getKernelJavaScriptCode } from "./kernel";

test("cpu abs value with grad", async () => {
    const x = tensor({data:[[-1, 2, -3], [4, -5, 6]], requiresGrad:true, device: "cpu"});
    expect(x.device.type).toBe("cpu");
    const y = x.abs();
    expect(await y.toArrayAsync()).toEqual([[1, 2, 3], [4, 5, 6]]);
    expect(y.requiresGrad).toBe(true);
});

test("kernel bindings allow integer indices but reject mismatched inputs and outputs", async () => {
    const name = "test_integer_index_binding";
    registry[name] = {
        name,
        config: [],
        parameters: [{ name: "size", shaderType: "u32" }],
        inputs: [
            { name: "input", shaderType: "array<f32>" },
            { name: "index", shaderType: "array<i32>" },
        ],
        outputs: [{ name: "output", shaderType: "array<f32>", size: "1" }],
        workgroupSize: [1, 1, 1],
        workgroupCount: [1, 1, 1],
        shader: "if (global_id.x >= parameters.size) { return; } output[0] = input[u32(index[0])];",
    };
    try {
        const values = tensor([5, 9]);
        const index = tensor({ data: [1], dtype: "int32" });
        expect(await values.runKernel(name, {}, { size: 1 }, [[1]], index)[0].toArrayAsync()).toEqual([9]);
        expect(() => values.runKernel(name, {}, { size: 1 }, [[1]], tensor([1]))).toThrow(
            `${name}: dtype float32 is not supported; only int32`
        );
        expect(() => values.runKernel(name, {}, { size: 1 }, [index], index)).toThrow(
            `${name}: dtype int32 is not supported; only float32`
        );
    } finally {
        delete registry[name];
    }
});

test("every built-in kernel indexes each binding from its storage offset", () => {
    const missing: string[] = [];
    for (const name in registry) {
        const spec = registry[name];
        for (const binding of [...spec.inputs, ...spec.outputs]) {
            const indexed = new RegExp(`\\b${binding.name}\\s*\\[`).test(spec.shader);
            if (indexed && !spec.shader.includes(`parameters.${bindingOffsetParameter(binding.name)}`)) {
                missing.push(`${name}.${binding.name}`);
            }
        }
    }
    expect(missing).toEqual([]);
});

test("a binding that a gradient kernel never reads accepts any offset", async () => {
    const a = tensor({ data: [1, 2, 3, 4], requiresGrad: true });
    a.narrow(0, 1, 2).add(a.narrow(0, 2, 2)).sum().backward();
    expect(await a.grad!.toArrayAsync()).toEqual([0, 1, 2, 1]);
});

test("a kernel that ignores a binding's offset rejects views at other offsets", async () => {
    const name = "test_offsetless_binding";
    registry[name] = {
        name,
        config: [],
        parameters: [],
        inputs: [{ name: "input", shaderType: "array<f32>" }],
        outputs: [{ name: "output", shaderType: "array<f32>", size: "2" }],
        workgroupSize: [1, 1, 1],
        workgroupCount: [1, 1, 1],
        shader: "output[parameters.outputOffset] = input[0]; output[parameters.outputOffset + 1] = input[1];",
    };
    try {
        const x = tensor([1, 2, 3]);
        expect(await x.narrow(0, 0, 2).runKernel(name, {}, {}, [[2]])[0].toArrayAsync()).toEqual([1, 2]);
        expect(() => x.narrow(0, 1, 2).runKernel(name, {}, {}, [[2]])).toThrow(
            `Kernel "${name}" does not support storage offsets on "input", so it cannot read a view at offset 1`
        );
    } finally {
        delete registry[name];
    }
});

test("binding offset parameters are reserved", () => {
    const name = "test_reserved_offset";
    registry[name] = {
        name,
        config: [],
        parameters: [{ name: "outputOffset", shaderType: "u32" }],
        inputs: [],
        outputs: [{ name: "output", shaderType: "array<f32>", size: "1" }],
        workgroupSize: [1, 1, 1],
        workgroupCount: [1, 1, 1],
        shader: "output[parameters.outputOffset] = 1.0;",
    };
    try {
        expect(() => tensor([1]).runKernel(name, {}, { outputOffset: 0 }, [[1]])).toThrow("which is reserved");
    } finally {
        delete registry[name];
    }
});

test("atomics translate to JavaScript on workgroup and storage memory", async () => {
    const workgroupName = "test_workgroup_atomics";
    const storageName = "test_storage_atomics";
    registry[workgroupName] = {
        name: workgroupName,
        config: [],
        parameters: [{ name: "size", shaderType: "u32" }],
        inputs: [{ name: "index", shaderType: "array<i32>" }],
        outputs: [{ name: "output", shaderType: "array<u32>", size: "4" }],
        workgroupVariables: [{ name: "histogram", shaderType: ["array<atomic<u32>>", 4] }],
        workgroupSize: [8, 1, 1],
        workgroupCount: [1, 1, 1],
        shader: `
    let i = local_id.x;
    if (i < parameters.size) {
        atomicAdd(&histogram[u32(index[parameters.indexOffset + i])], 1u);
        atomicSub(&histogram[3u], 1u);
    }
    workgroupBarrier();
    if (i < 4u) {
        output[parameters.outputOffset + i] = atomicLoad(&histogram[i]);
    }`,
    };
    registry[storageName] = {
        name: storageName,
        config: [],
        parameters: [{ name: "size", shaderType: "u32" }],
        inputs: [{ name: "index", shaderType: "array<i32>" }],
        outputs: [{ name: "counts", shaderType: "array<atomic<i32>>", size: "4" }],
        workgroupSize: [4, 1, 1],
        workgroupCount: ["size / 4", 1, 1],
        shader: `
    let i = global_id.x;
    if (i >= parameters.size) {
        return;
    }
    let value = index[parameters.indexOffset + i];
    atomicAdd(&counts[parameters.countsOffset + u32(value)], 1);
    atomicMax(&counts[parameters.countsOffset + 2u], value * 10);
    atomicMin(&counts[parameters.countsOffset + 3u], -value);
    if (value == 2) {
        atomicStore(&counts[parameters.countsOffset + 2u], 7 + atomicExchange(&counts[parameters.countsOffset + 2u], 0) * 0);
    }`,
    };
    try {
        const javaScript = getKernelJavaScriptCode(registry[workgroupName], []);
        expect(javaScript.includes("atomicAdd(histogram, [u32(index[parameters.indexOffset + i])], 1)")).toBe(true);
        expect(javaScript.includes("atomicLoad(histogram, [i])")).toBe(true);
        const index = tensor({ data: [1, 0, 1, 2, 1], dtype: "int32" });
        const histogram = index.runKernel(workgroupName, {}, { size: 5 }, [[4]])[0];
        expect(await histogram.toArrayAsync()).toEqual([1, 3, 1, 2 ** 32 - 5]);
        // Storage atomics need storage that starts as zeros, so they run in place.
        const counts = tensor({ data: [0, 0, 0, 0], dtype: "int32" });
        counts.runKernelInplace(storageName, {}, { size: 4 }, index.narrow(0, 0, 4));
        const [zeros, ones] = (await counts.toArrayAsync()) as number[];
        expect([zeros, ones]).toEqual([1, 2]);
        expect(await counts.narrow(0, 3, 1).toArrayAsync()).toEqual([-2]);
    } finally {
        delete registry[workgroupName];
        delete registry[storageName];
    }
});
