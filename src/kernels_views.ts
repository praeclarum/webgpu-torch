import { KernelSpec } from "./kernel";

export const kernels: { [name: string]: KernelSpec } = {};

for (let rank = 0; rank <= 8; rank++) {
    for (const operation of ["copy", "expand", "add"]) {
        const name = `view_${operation}_${rank}`;
        const parameters: KernelSpec["parameters"] = [
            { name: "size", shaderType: "u32" },
        ];
        let indexCode = "";
        let reduceCode = "";
        for (let dim = rank - 1; dim >= 0; dim--) {
            parameters.push(
                { name: `shape${dim}`, shaderType: "u32" },
                { name: `stride${dim}`, shaderType: "u32" }
            );
            indexCode += `
    let coordinate${dim} = remaining % parameters.shape${dim};
    remaining = u32(remaining / parameters.shape${dim});
    inputIndex = inputIndex + coordinate${dim} * parameters.stride${dim};`;
            if (operation === "add") {
                parameters.push({
                    name: `otherStride${dim}`,
                    shaderType: "u32",
                });
                indexCode += `
    otherIndex = otherIndex + coordinate${dim} * parameters.otherStride${dim};`;
            } else if (operation === "expand") {
                parameters.push({
                    name: `reduceShape${dim}`,
                    shaderType: "u32",
                });
                reduceCode += `
        let reduceCoordinate${dim} = reduction % parameters.reduceShape${dim};
        reduction = u32(reduction / parameters.reduceShape${dim});
        reduceIndex = reduceIndex + reduceCoordinate${dim} * parameters.stride${dim};`;
            }
        }
        if (operation === "expand") {
            parameters.push({ name: "reduceSize", shaderType: "u32" });
        }
        const shader =
            operation === "expand"
                ? `
    var value = 0.0;
    for (var r = 0u; r < parameters.reduceSize; r++) {
        var reduction = r;
        var reduceIndex = inputIndex;
        ${reduceCode}
        value = value + input[reduceIndex];
    }
    output[index] = value;`
                : `output[index] = input[inputIndex]${
                      operation === "add" ? " + other[otherIndex]" : ""
                  };`;
        kernels[name] = {
            name,
            config: [],
            parameters,
            inputs: [
                { name: "input", shaderType: "array<f32>" },
                ...(operation === "add"
                    ? [{ name: "other", shaderType: "array<f32>" as const }]
                    : []),
            ],
            outputs: [
                { name: "output", shaderType: "array<f32>", size: "size" },
            ],
            workgroupSize: [256, 1, 1],
            workgroupCount: ["size / 256", 1, 1],
            shader: `
    let index = global_id.x;
    if (index >= parameters.size) {
        return;
    }
    var remaining = index;
    var inputIndex = 0u;
    ${operation === "add" ? "var otherIndex = 0u;" : ""}
    ${indexCode}
    ${shader}`,
        };
    }
}
