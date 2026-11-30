import { KernelSpec } from "./kernel";
import { opSpecToKernelSpecs } from "./opgen";
import { registry as opRegistry } from "./op_table";
import { OpSpec } from "./op_spec";

/** Ops that have kernels but no generated public API. */
const internalOps: OpSpec[] = [
    {
        name: "copy",
        type: "unary",
        forward: "output = input",
    },
];

export const kernels: { [name: string]: KernelSpec } = {};
for (const spec of [...opRegistry, ...internalOps]) {
    for (const kernel of opSpecToKernelSpecs(spec)) {
        kernels[kernel.name] = kernel;
    }
}
