import { Device } from "./device";
import { DeviceWebGPU } from "./device_webgpu";
import { EvalEnv } from "./expr";
import {
    Kernel,
    KernelConfig,
    KernelInputSpec,
    KernelOutputCompiledSpec,
    KernelOutputSpec,
    KernelParamSpec,
    KernelParamsInput,
    KernelSpec,
    WorkgroupCounts,
    getKernelParameters,
    getKernelShaderCode,
    getShaderTypeElementByteSize,
} from "./kernel";
import { ParamBufferCache } from "./param_buffer_cache";
import { GPUBufferStorage, UntypedStorage } from "./storage";

export class KernelWebGPU extends Kernel {
    private _gpuDevice: GPUDevice;
    private _bindGroupLayout: GPUBindGroupLayout;
    private _computePipeline: GPUComputePipeline;
    private _foldedPipeline: GPUComputePipeline | null = null;
    private _specSource: KernelSpec;
    private _runId: number = 0;

    constructor(spec: KernelSpec, config: KernelConfig, device: Device) {
        super(spec, config, device, {});
        const gpuDevice = (device as DeviceWebGPU).gpuDevice;
        if (!gpuDevice) {
            throw new Error("Cannot create a GPU kernel without a GPU device");
        }
        this._gpuDevice = gpuDevice;
        let bindGroupLayoutEntries: GPUBindGroupLayoutEntry[] = [];
        let bindingIndex = 0;
        for (let i = 0; i < spec.inputs.length; i++, bindingIndex++) {
            bindGroupLayoutEntries.push({
                binding: bindingIndex,
                visibility: GPUShaderStage.COMPUTE,
                buffer: {
                    type: "read-only-storage" as GPUBufferBindingType,
                },
            });
        }
        for (let i = 0; i < spec.outputs.length; i++, bindingIndex++) {
            bindGroupLayoutEntries.push({
                binding: bindingIndex,
                visibility: GPUShaderStage.COMPUTE,
                buffer: {
                    type: "storage" as GPUBufferBindingType,
                },
            });
        }
        bindGroupLayoutEntries.push({
            binding: bindingIndex,
            visibility: GPUShaderStage.COMPUTE,
            buffer: {
                type: "read-only-storage" as GPUBufferBindingType,
            },
        });
        this._bindGroupLayout = gpuDevice.createBindGroupLayout({
            entries: bindGroupLayoutEntries,
        });
        this._computePipeline = this.createPipeline(spec, config, false);
        this._specSource = spec;
    }
    private createPipeline(spec: KernelSpec, config: KernelConfig, folded: boolean): GPUComputePipeline {
        const shaderModule = this._gpuDevice.createShaderModule({
            code: getKernelShaderCode(spec, config, this.device, folded),
        });
        return this._gpuDevice.createComputePipeline({
            layout: this._gpuDevice.createPipelineLayout({
                bindGroupLayouts: [this._bindGroupLayout],
            }),
            compute: {
                module: shaderModule,
                entryPoint: "main",
            },
        });
    }
    /** The folded variant, built on first use; see `KernelDispatch`. */
    private get foldedPipeline(): GPUComputePipeline {
        if (this._foldedPipeline === null) {
            this._foldedPipeline = this.createPipeline(this._specSource, this.config, true);
        }
        return this._foldedPipeline;
    }
    run(
        inputs: UntypedStorage[],
        parameters: KernelParamsInput,
        outputs?: UntypedStorage[]
    ): UntypedStorage[] {
        const runId = this._runId++;
        // console.log("run gpu kernel", this.key);

        const timeIt = false;

        // Build the parameter environment
        const [env, paramValues] = this.getRunEnv(parameters);

        // Get input buffers with storage usage
        const storageInputs = this.spec.inputs.map((input, i) =>
            this.getStorageInputBuffer(
                input,
                inputs[i] ? inputs[i] : null,
                i,
                env
            )
        );

        // Get output buffers with storage usage
        const storageOutputs = this.spec.outputs.map((output, i) =>
            this.getStorageOutputBuffer(
                output,
                outputs ? outputs[i] : null,
                i,
                env
            )
        );

        // Outputs that must start as zeros are cleared before the first dispatch
        let cleared = this.spec.outputs.some((output) => output.zeroed)
            ? storageOutputs.filter((_, i) => this.spec.outputs[i].zeroed) as GPUBufferStorage[]
            : [];

        // Get the workgroup counts
        const { workgroups, chunks } = this.getDispatch(env);
        if (chunks !== null) {
            // Submit each chunk before the next params lookup can recycle its buffer
            let offset = 0;
            for (const chunk of chunks) {
                const params = this.getFoldedParamsBuffer(
                    paramValues.concat(offset, ...workgroups)
                );
                this.submit(
                    this.foldedPipeline,
                    this.createBindGroup(storageInputs, params, storageOutputs),
                    [chunk, 1, 1],
                    cleared
                );
                cleared = [];
                offset += chunk;
            }
            if (cleared.length > 0) {
                this.clear(cleared);
            }
            return storageOutputs;
        }

        // Bind the buffers
        const bindGroup = this.createBindGroup(
            storageInputs,
            this.getParamsBuffer(paramValues),
            storageOutputs
        );

        // Start performance measurement
        if (timeIt) {
            console.time("kernel " + this.key + " (run #" + runId + ")");
        }
        // Submit before any later param lookup can recycle the params buffer
        this.submit(this._computePipeline, bindGroup, workgroups, cleared);
        if (timeIt) {
            this._gpuDevice.queue.onSubmittedWorkDone().then(() => {
                // End performance measurement
                console.timeEnd("kernel " + this.key + " (run #" + runId + ")");
            });
        }

        // Return the storage output buffers
        return storageOutputs;
    }
    private submit(
        pipeline: GPUComputePipeline,
        bindGroup: GPUBindGroup,
        workgroups: WorkgroupCounts,
        cleared: GPUBufferStorage[] = []
    ): void {
        const commandEncoder = this._gpuDevice.createCommandEncoder();
        for (const storage of cleared) {
            commandEncoder.clearBuffer(storage.gpuBuffer, storage.byteOffset, storage.byteSize);
        }
        const passEncoder = commandEncoder.beginComputePass();
        passEncoder.setPipeline(pipeline);
        passEncoder.setBindGroup(0, bindGroup);
        passEncoder.dispatchWorkgroups(workgroups[0], workgroups[1], workgroups[2]);
        passEncoder.end();
        this._gpuDevice.queue.submit([commandEncoder.finish()]);
    }
    /** Zeroes `storages` without a dispatch, for a grid with no workgroups. */
    private clear(storages: GPUBufferStorage[]): void {
        const commandEncoder = this._gpuDevice.createCommandEncoder();
        for (const storage of storages) {
            commandEncoder.clearBuffer(storage.gpuBuffer, storage.byteOffset, storage.byteSize);
        }
        this._gpuDevice.queue.submit([commandEncoder.finish()]);
    }
    /**
     * Parameter buffers keyed by parameter values, bounded per kernel.
     * Evicted buffers are recycled with `queue.writeBuffer`, which is safe
     * because `run` submits every dispatch before the next lookup.
     */
    readonly paramsBufferCache: ParamBufferCache<GPUBuffer> =
        this.createParamsBufferCache();
    /** Parameter buffers of the folded variant, which are larger. */
    private readonly _foldedParamsBufferCache: ParamBufferCache<GPUBuffer> =
        this.createParamsBufferCache();
    private createParamsBufferCache(): ParamBufferCache<GPUBuffer> {
        return new ParamBufferCache<GPUBuffer>({
            create: (data) => {
                const buffer = this._gpuDevice.createBuffer({
                    mappedAtCreation: true,
                    size: data.byteLength,
                    usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
                });
                new Uint8Array(buffer.getMappedRange()).set(
                    new Uint8Array(data)
                );
                buffer.unmap();
                return buffer;
            },
            write: (buffer, data) => {
                this._gpuDevice.queue.writeBuffer(buffer, 0, data);
            },
        });
    }
    private getParamsBuffer(paramValues: number[]): GPUBuffer {
        return this.paramsBufferCache.get(paramValues.join(","), () =>
            getParamsData(this.parameters, paramValues)
        );
    }
    private getFoldedParamsBuffer(paramValues: number[]): GPUBuffer {
        return this._foldedParamsBufferCache.get(paramValues.join(","), () =>
            getParamsData(getKernelParameters(this.spec, true), paramValues)
        );
    }
    private getStorageInputBuffer(
        inputSpec: KernelInputSpec,
        providedInput: UntypedStorage | null,
        inputIndex: number,
        env: EvalEnv
    ): UntypedStorage {
        if (providedInput === null) {
            throw new Error(
                `Missing input buffer #${inputIndex} (out of ${this.spec.inputs.length}) named "${inputSpec.name}" in kernel "${this.key}"`
            );
        }
        const providedBuffer = (providedInput as GPUBufferStorage).gpuBuffer;
        if (providedBuffer.usage & GPUBufferUsage.STORAGE) {
            if (providedBuffer.mapState === "mapped") {
                providedBuffer.unmap();
            }
        } else {
            throw new Error("Provided input buffer is not a storage buffer");
        }
        return providedInput;
    }
    private getStorageOutputBuffer(
        outputSpec: KernelOutputCompiledSpec,
        providedOutput: UntypedStorage | null,
        outputIndex: number,
        env: EvalEnv
    ): UntypedStorage {
        if (providedOutput !== null) {
            const providedBuffer = (providedOutput as GPUBufferStorage).gpuBuffer;
            if (providedBuffer.usage & GPUBufferUsage.STORAGE) {
                if (providedBuffer.mapState === "mapped") {
                    providedBuffer.unmap();
                }
            } else {
                throw new Error("Provided output buffer is not a storage buffer");
            }
            return providedOutput;
        } else {
            const outputElementByteSize = getShaderTypeElementByteSize(
                outputSpec.shaderType
            );
            const outputElementCount = Math.ceil(
                this._spec.outputs[outputIndex].size(env)
            );
            // console.log("output size", outputElementCount, outputElementByteSize);
            const outputBufferSize = outputElementByteSize * outputElementCount;
            // const device = this.device as DeviceWebGPU;
            // const outputBuffer = device.getPooledBuffer({
            //     size: outputBufferSize,
            //     usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
            // });
            // return outputBuffer;
            const outputHeapBuffer = this.device.alloc(outputBufferSize);
            return outputHeapBuffer;
        }
    }
    private createBindGroup(
        inputBuffers: UntypedStorage[],
        paramsBuffer: GPUBuffer,
        outputBuffers: UntypedStorage[]
    ): GPUBindGroup {
        const entries: GPUBindGroupEntry[] = [];
        let bindingIndex = 0;
        for (let i = 0; i < inputBuffers.length; i++, bindingIndex++) {
            const inputBuffer = inputBuffers[i] as GPUBufferStorage;
            entries.push({
                binding: bindingIndex,
                resource: {
                    buffer: inputBuffer.gpuBuffer,
                    offset: inputBuffer.byteOffset,
                    size: inputBuffer.byteSize,
                },
            });
        }
        for (let i = 0; i < this.spec.outputs.length; i++, bindingIndex++) {
            const outputBuffer = outputBuffers[i] as GPUBufferStorage;
            const entry = {
                binding: bindingIndex,
                resource: {
                    buffer: outputBuffer.gpuBuffer,
                    offset: outputBuffer.byteOffset,
                    size: outputBuffer.byteSize,
                },
            };
            // console.log("output binding", entry);
            entries.push(entry);
        }
        entries.push({
            binding: bindingIndex,
            resource: {
                buffer: paramsBuffer,
            },
        });
        const bindGroup = this._gpuDevice.createBindGroup({
            layout: this._bindGroupLayout,
            entries: entries,
        });
        return bindGroup;
    }
}

function getParamsData(parameters: KernelParamSpec[], paramValues: number[]): ArrayBuffer {
    let paramsBufferSize = 0;
    for (const param of parameters) {
        paramsBufferSize += getShaderTypeElementByteSize(param.shaderType);
    }
    const paramsArrayBuffer = new ArrayBuffer(paramsBufferSize);
    const u32s = new Uint32Array(paramsArrayBuffer);
    const f32s = new Float32Array(paramsArrayBuffer);
    for (let i = 0; i < parameters.length; i++) {
        (parameters[i].shaderType === "u32" ? u32s : f32s)[i] = +paramValues[i];
    }
    return paramsArrayBuffer;
}
