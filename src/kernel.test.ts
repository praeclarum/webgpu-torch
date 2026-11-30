import { tensor } from "./ops_artisanal";
import { registry } from "./kernels";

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
