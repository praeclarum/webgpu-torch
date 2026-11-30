import type { Device, Deviceish } from "./device";
import { getDevice } from "./devices";
import {
    Shape,
    Strides,
    StridedView,
    TensorIndex,
    defaultStrides,
    maxRank,
    shapeSize,
    stridedShapeIsDense,
} from "./shape";
import { empty, ones } from "./factories";
import { ATypedArray, Dtype, getDtype } from "./dtype";
import {
    TensorArrayData,
    UntypedStorage,
    flatDataToArray,
    newStorageFromATypedArray,
    newTypedArrayFromArray,
} from "./storage";
import { type GradientFunction, GradientContext, isGradEnabled, shouldCreateGradient, noGrad } from "./autograd";
import { shaderTypeToDtype, type KernelConfigInput, type KernelParamsInput } from "./kernel";
import * as ops from "./ops_opgen";
import * as aops from "./ops_artisanal";
import { TensorBase } from "./tensor_base";
import { GraphNode, SourceNode, GraphNodeOutputRef, GraphNodeOutputSpec, KernelNode, ViewNode, writeInPlace } from "./graph";
import { getSeed } from "./random";
import { viewBackward, expandBackward } from "./functions_artisanal";
import { elementwiseInplace } from "./dispatch_elementwise";

export type MemoryFormat = "contiguousFormat" | "preserveFormat";

export type TensorData = TensorArrayData | ATypedArray | UntypedStorage | number;

export type TensorSpec = {
    data: TensorData;
    dtype?: Dtype;
    requiresGrad?: boolean;
    device?: Deviceish;
    shape?: Shape;
    strides?: Strides;
    /** The element at which the tensor starts in `data`, when `data` is an `UntypedStorage`. */
    storageOffset?: number;
};

export class Tensor extends TensorBase {
    private _device: Device;

    // private _storage: UntypedStorage;
    private _dtype: Dtype;
    private _shape: Shape;
    private _strides: Strides;
    private _storageOffset: number = 0;

    private _requiresGrad: boolean = false;
    private _gradFunc: GradientFunction | null;
    private _gradCtx: GradientContext | null;
    public grad: Tensor | null = null;

    private _node: GraphNodeOutputRef;

    get node(): GraphNodeOutputRef {
        return this._node;
    }
    get storage(): UntypedStorage {
        // return this._storage;
        return this._node.node.storages[this._node.outputIndex];
    }
    get dtype(): Dtype {
        return this._dtype;
    }
    get shape(): Shape {
        return this._shape;
    }
    get strides(): Strides {
        return this._strides;
    }
    /**
     * The element of `storage` at which this tensor starts. Views such as
     * `narrow` and `select` share their input's storage at an offset.
     */
    get storageOffset(): number {
        return this._storageOffset;
    }
    get ndim(): number {
        return this._shape.length;
    }
    get device(): Device {
        return this._device;
    }
    get isContiguous(): boolean {
        let strides = this.strides;
        let shape = this.shape;
        let offset = 1;
        for (let i = shape.length - 1; i >= 0; i--) {
            if (strides[i] !== offset) {
                return false;
            }
            offset *= shape[i];
        }
        return true;
    }
    private get isScalar(): boolean {
        return (
            this.shape.length === 0 ||
            (this.shape.length === 1 && this.shape[0] === 1)
        );
    }

    get requiresGrad(): boolean {
        return this._requiresGrad;
    }
    set requiresGrad(value: boolean) {
        if (this._gradFunc) {
            throw new Error(
                "You can only change requiresGrad flags of leaf variables. If you want to use a computed variable in a subgraph that doesn't require differentiation use valueNoGrad = value.detach()."
            );
        }
        this._requiresGrad = value;
    }
    get gradFunc(): GradientFunction | null {
        return this._gradFunc;
    }

    constructor(node: GraphNodeOutputRef)
    constructor(spec: TensorSpec)
    constructor(
        array: TensorData,
        dtype?: Dtype,
        device?: Deviceish,
        requiresGrad?: boolean)
    constructor(
        arrayOrSpec: TensorData | TensorSpec | GraphNodeOutputRef,
        dtype?: Dtype,
        device?: Deviceish,
        requiresGrad?: boolean
    ) {
        super();
        let d = getDevice(device);
        let dt = getDtype(dtype);
        if (arrayOrSpec === null) {
            throw new Error("Cannot create tensor from null");
        } else if (typeof arrayOrSpec === "number") {
            const array = newTypedArrayFromArray([arrayOrSpec], dt, d);
            // this._storage = array.storage;
            this._dtype = dt;
            this._shape = [];
            this._strides = [];
            this._node = (new SourceNode(array.storage, this._dtype, this)).getOutputRef(0);
        } else if (arrayOrSpec instanceof Array) {
            const array = newTypedArrayFromArray(arrayOrSpec, dt, d);
            // this._storage = array.storage;
            this._dtype = dt;
            this._shape = array.shape;
            this._strides = array.strides;
            this._node = (new SourceNode(array.storage, this._dtype, this)).getOutputRef(0);
        } else if (arrayOrSpec instanceof Uint8Array) {
            const shape = [arrayOrSpec.length];
            const array = newStorageFromATypedArray(arrayOrSpec, shape, dt, d);
            this._dtype = dt;
            this._shape = array.shape;
            this._strides = array.strides;
            this._node = (new SourceNode(array.storage, this._dtype, this)).getOutputRef(0);
        } else if (arrayOrSpec.hasOwnProperty("node") && (arrayOrSpec as any).node instanceof GraphNode) {
            const noder = arrayOrSpec as GraphNodeOutputRef;
            const spec = noder.node.outputs[noder.outputIndex];
            d = noder.node.device;
            this._dtype = spec.dtype;
            this._shape = spec.shape;
            this._strides = spec.strides;
            this._storageOffset = spec.storageOffset;
            this._node = noder;
        } else if (arrayOrSpec.hasOwnProperty("data")) {
            const jdata = arrayOrSpec as TensorSpec;
            d = jdata.device ? getDevice(jdata.device) : d;
            dt = jdata.dtype ? getDtype(jdata.dtype) : dt;
            requiresGrad = requiresGrad || jdata.requiresGrad;
            let storage: UntypedStorage;
            if (typeof jdata.data === "number") {
                const array = newTypedArrayFromArray([jdata.data], dt, d);
                storage = array.storage;
                this._dtype = dt;
                this._shape = jdata.shape || [];
                this._strides = defaultStrides(this._shape);
            } else if (jdata.data instanceof Array) {
                const array = newTypedArrayFromArray(jdata.data, dt, d);
                storage = array.storage;
                this._dtype = dt;
                this._shape = jdata.shape || array.shape;
                this._strides = jdata.strides || array.strides;
            } else if (jdata.data instanceof Uint8Array) {
                const shape = jdata.shape || [jdata.data.length];
                const array = newStorageFromATypedArray(jdata.data, shape, dt, d);
                storage = array.storage;
                this._dtype = dt;
                this._shape = array.shape;
                this._strides = array.strides;
            } else if (jdata.data instanceof UntypedStorage) {
                storage = jdata.data;
                this._dtype = dt;
                if (jdata.shape === undefined && jdata.strides === undefined) {
                    throw new Error("Cannot create tensor from storage without also specifying the shape and strides.");
                }
                this._shape = jdata.shape || [];
                this._strides = jdata.strides || defaultStrides(this._shape);
                this._storageOffset = jdata.storageOffset ?? 0;
            } else {
                throw new Error("Cannot create tensor from data with type " + jdata.data.constructor.name);
            }
            this._node = (new SourceNode(storage, this._dtype, this)).getOutputRef(0);
        } else {
            throw new Error(
                "Invalid data type for Tensor constructor. Expected an array of values or a json object with a 'data' property."
            );
        }
        this._device = d;
        this._requiresGrad = requiresGrad || false;
        this._gradFunc = null;
        this._gradCtx = null;
        this.grad = null;
    }

    get [Symbol.toStringTag]() {
        return "Tensor";
    }
    toString(): string {
        let rg = this.requiresGrad ? ", requiresGrad=true" : "";
        if (this._gradFunc) {
            rg = ", gradFunc";
        }
        return `tensor([${this.shape}], ${this.dtype}${rg})`;
    }
    async toArrayAsync(): Promise<TensorArrayData | number> {
        const data = await this.storage.toTypedArrayAsync(this.dtype);
        return flatDataToArray(data, this);
    }

    /** Eagerly compute this tensor if it is lazy.
     * @returns This tensor.
     */
    eager(): Tensor {
        this.node.node.eager();
        return this;
    }

    /**
     * A view of this tensor's elements with a new `shape` and `strides`, for
     * views that keep every element, such as `reshape` and `transpose`.
     * `backward` maps the view's gradient to this tensor's.
     */
    withShape(shape: Shape, strides: Strides, backward: GradientFunction = viewBackward): Tensor {
        if (shapeSize(shape) != shapeSize(this.shape)) {
            throw new Error(
                `Cannot reshape tensor of size ${this.shape} to ${shape}`
            );
        }
        return this.withView({ shape, strides, storageOffset: this.storageOffset }, backward);
    }

    /**
     * A view of this tensor's storage with the geometry `view`; every view
     * op goes through here. Nothing is copied: in-place writes through
     * either tensor are visible through the other. `backward` maps the
     * view's gradient to this tensor's; its context has `inputShape`.
     */
    withView(view: StridedView, backward: GradientFunction): Tensor {
        if (view.shape.length > maxRank) {
            throw new Error(`Tensor views support at most ${maxRank} dimensions`);
        }
        const node = new ViewNode(this.node, view);
        const output = new Tensor(node.getOutputRef(0));
        output.requiresGrad = this.requiresGrad;
        if (shouldCreateGradient(this)) {
            const ctx = new GradientContext([this]);
            ctx.inputShape = this.shape.slice();
            output.setGradientFunction(ctx, backward);
        }
        return output;
    }

    /**
     * Runs the kernel `name` now, writing this tensor in place through its
     * view: the output binding is this tensor's storage, so the write is
     * visible through every view of it. `additionalInputs` are bound to the
     * kernel's inputs and must not share this tensor's storage, because
     * WebGPU forbids binding a buffer for writing and reading in one
     * dispatch; copy them first. Pending kernels that read this storage run
     * first, so they see the old values; see `writeInPlace`.
     */
    runKernelInplace(
        name: string,
        config: KernelConfigInput,
        params: KernelParamsInput,
        ...additionalInputs: Tensor[]
    ): Tensor {
        if (this.requiresGrad && isGradEnabled()) {
            throw new Error(`A tensor that requires a gradient cannot be used in an in-place operation`);
        }
        const kernel = this.device.getKernel(name, config);
        kernel.checkDtypes(additionalInputs, [this]);
        if (additionalInputs.some((t) => this.sharesStorageWith(t))) {
            throw new Error(`Kernel "${name}" cannot read the storage it writes in place; copy the operand first`);
        }
        const boundParams = kernel.bindParameters(
            params,
            additionalInputs.map((t) => t.storageOffset),
            [this.storageOffset]
        );
        writeInPlace(this._node, additionalInputs.map((t) => t._node), (output, inputStorages) => {
            kernel.run(inputStorages, boundParams, [output]);
        });
        return this;
    }
    /** True if `other` uses this tensor's storage, so writing one may change the other. */
    sharesStorageWith(other: Tensor): boolean {
        return this._node.storageState === other._node.storageState;
    }
    /**
     * Creates a lazy node running the kernel `name` on this tensor and
     * `additionalInputs`, which may be views at any storage offset, into
     * new contiguous outputs of the given shapes (or of the given tensors'
     * shapes and strides).
     */
    runKernel(
        name: string,
        config: KernelConfigInput,
        params: KernelParamsInput,
        outputs: Shape[] | Tensor[],
        ...additionalInputs: Tensor[]
    ): Tensor[] {
        if (outputs.length === 0) {
            throw new Error(`Cannot run kernel "${name}" without any outputs`);
        }
        const kernel = this.device.getKernel(name, config);
        const outputsAreTensors = outputs[0] instanceof Tensor;
        const inputs = [this, ...additionalInputs];
        kernel.checkDtypes(inputs, outputsAreTensors ? (outputs as Tensor[]) : []);
        const outputSpecs: GraphNodeOutputSpec[] = outputs.map((output, i) =>
            output instanceof Tensor
                ? { shape: output.shape, dtype: output.dtype, strides: output.strides, storageOffset: 0 }
                : {
                    shape: output,
                    dtype: shaderTypeToDtype(kernel.spec.outputs[i].shaderType),
                    strides: defaultStrides(output),
                    storageOffset: 0,
                }
        );
        const node = new KernelNode(kernel, inputs.map((t) => t._node), params, outputSpecs);
        return outputs.map((output, i) => new Tensor(node.getOutputRef(i)));
    }

    /**
     * This tensor without a gradient function or gradient: a view of the
     * same storage, computed now.
     */
    detach(): Tensor {
        if (this._requiresGrad || this._gradFunc) {
            this.eager();
            return new Tensor(new ViewNode(this.node, this).getOutputRef(0));
        }
        return this;
    }

    setGradientFunction(
        ctx: GradientContext,
        gradFunc: GradientFunction
    ): void {
        this._gradFunc = gradFunc;
        this._gradCtx = ctx;
        this._requiresGrad = true;
    }

    backward(gradient?: Tensor): void {
        noGrad(() => this.backwardImpl(gradient));
    }

    private backwardImpl(gradient?: Tensor): void {
        if (!this.requiresGrad) {
            throw new Error(`Cannot call backward on a tensor that does not require gradients`);
        }
        let grad: Tensor;
        if (gradient) {
            grad = gradient.detach();
        } else {
            if (!this.isScalar) {
                throw new Error(
                    `Gradient can only be implicitly created for scalar outputs`
                );
            }
            grad = ones(1, this.dtype, this.device);
        }
        if (this.grad) {
            this.grad = this.grad.add(grad).eager();
        } else {
            this.grad = grad.eager();
        }
        if (!this._gradFunc || !this._gradCtx) {
            return;
        }
        const grads = this._gradFunc(this._gradCtx, grad);
        const inputs = this._gradCtx.inputsWithGradient;
        for (let i = 0; i < inputs.length; i++) {
            const input = inputs[i];
            if (input === null) {
                continue;
            }
            const grad = grads[i];
            if (grad) {
                input.backwardImpl(grad);
            } else {
                throw new Error(
                    `Gradient function did not return a gradient for input #${i} (out of ${inputs.length}). ${grads.length} gradients were returned.`
                );
            }
        }
    }

    /** Copies `src`, which must broadcast to this tensor's shape, into this tensor. */
    copy_(src: Tensor): Tensor {
        return elementwiseInplace("assign", this, src);
    }
    /** Fills this tensor with `value`. */
    fill_(value: number): Tensor {
        return elementwiseInplace("assign", this, value);
    }
    zero_(): Tensor {
        return this.fill_(0);
    }
    expand(shape: Shape): Tensor {
        if (shape.length < this.ndim || shape.length > maxRank) {
            throw new Error(`Expand requires at least the input rank and at most ${maxRank} dimensions`);
        }
        const newShape = shape.slice();
        const newStrides = Array(newShape.length).fill(0);
        const leadingDims = newShape.length - this.ndim;
        for (let dim = 0; dim < newShape.length; dim++) {
            const inputDim = dim - leadingDims;
            const inputSize = inputDim < 0 ? 1 : this.shape[inputDim];
            if (newShape[dim] === -1 && inputDim >= 0) {
                newShape[dim] = inputSize;
            }
            if (!Number.isSafeInteger(newShape[dim]) || newShape[dim] < 0 ||
                (inputSize !== 1 && newShape[dim] !== inputSize)) {
                throw new Error(`Cannot expand tensor of shape ${this.shape} to ${shape}`);
            }
            if (inputDim >= 0 && newShape[dim] === inputSize) {
                newStrides[dim] = this.strides[inputDim];
            }
        }
        return this.withView({ shape: newShape, strides: newStrides, storageOffset: this.storageOffset }, expandBackward);
    }
    asStrided(size: Shape, stride: Strides, storageOffset?: number): Tensor {
        return aops.asStrided(this, size, stride, storageOffset);
    }
    chunk(chunks: number, dim: number = 0): Tensor[] {
        return aops.chunk(this, chunks, dim);
    }
    diagonal(offset: number = 0, dim1: number = 0, dim2: number = 1): Tensor {
        return aops.diagonal(this, offset, dim1, dim2);
    }
    flatten(startDim: number = 0, endDim: number = -1): Tensor {
        return aops.flatten(this, startDim, endDim);
    }
    broadcastTo(shape: Shape): Tensor {
        return aops.broadcastTo(this, shape);
    }
    /**
     * This tensor when it is contiguous, at any storage offset, without a
     * dispatch; otherwise a contiguous copy. See `contiguous`.
     */
    contiguous(memoryFormat: MemoryFormat = "contiguousFormat"): Tensor {
        return aops.contiguous(this, memoryFormat);
    }
    expandAs(other: Tensor): Tensor {
        return aops.expandAs(this, other);
    }
    /** A copy reversed along each of `dims`; see `flip`. */
    flip(dims: readonly number[]): Tensor;
    flip(...dims: number[]): Tensor;
    flip(...dims: (number | readonly number[])[]): Tensor {
        return aops.flip(this, ...(dims as number[]));
    }
    /**
     * Gathers values along `dim` at the int32 `index`; see `gather`.
     * Out-of-range indices read 0.
     */
    gather(dim: number, index: Tensor): Tensor {
        return aops.gather(this, dim, index);
    }
    /**
     * The slices along `dim` at the int32 1D `index`; see `indexSelect`.
     * Out-of-range indices read 0.
     */
    indexSelect(dim: number, index: Tensor): Tensor {
        return aops.indexSelect(this, dim, index);
    }
    moveaxis(source: number | readonly number[], destination: number | readonly number[]): Tensor {
        return aops.moveaxis(this, source, destination);
    }
    /** A view with the dims in `source` moved to `destination`; see `movedim`. */
    movedim(source: number | readonly number[], destination: number | readonly number[]): Tensor {
        return aops.movedim(this, source, destination);
    }
    /** A view with the dims reordered; see `permute`. */
    permute(dims: readonly number[]): Tensor;
    permute(...dims: number[]): Tensor;
    permute(...dims: (number | readonly number[])[]): Tensor {
        return aops.permute(this, ...(dims as number[]));
    }
    /** This tensor repeated along each dim; see `repeat`. */
    repeat(sizes: readonly number[]): Tensor;
    repeat(...sizes: number[]): Tensor;
    repeat(...sizes: (number | readonly number[])[]): Tensor {
        return aops.repeat(this, ...(sizes as number[]));
    }
    /** Each element repeated `repeats` times along `dim`; see `repeatInterleave`. */
    repeatInterleave(repeats: number, dim?: number): Tensor {
        return aops.repeatInterleave(this, repeats, dim);
    }
    /** A copy with elements shifted along `dims`, wrapping around; see `roll`. */
    roll(shifts: number | readonly number[], dims?: number | readonly number[]): Tensor {
        return aops.roll(this, shifts, dims);
    }
    /**
     * A copy with `src` written along `dim` at the int32 `index`; see
     * `scatter`. Out-of-range indices are skipped.
     */
    scatter(dim: number, index: Tensor, src: Tensor | number): Tensor {
        return aops.scatter(this, dim, index, src);
    }
    /** Writes `src` along `dim` at the int32 `index` in place; see `scatter`. */
    scatter_(dim: number, index: Tensor, src: Tensor | number): Tensor {
        return aops.scatter_(this, dim, index, src);
    }
    /**
     * A copy with `src` added along `dim` at the int32 `index`,
     * deterministically; see `scatterAdd`. Out-of-range indices are skipped.
     */
    scatterAdd(dim: number, index: Tensor, src: Tensor): Tensor {
        return aops.scatterAdd(this, dim, index, src);
    }
    /** Adds `src` along `dim` at the int32 `index` in place; see `scatterAdd`. */
    scatterAdd_(dim: number, index: Tensor, src: Tensor): Tensor {
        return aops.scatterAdd_(this, dim, index, src);
    }
    swapaxes(axis0: number, axis1: number): Tensor {
        return aops.swapaxes(this, axis0, axis1);
    }
    swapdims(dim0: number, dim1: number): Tensor {
        return aops.swapdims(this, dim0, dim1);
    }
    /** This tensor repeated along each dim, with sizes padded with leading 1s; see `tile`. */
    tile(dims: readonly number[]): Tensor {
        return aops.tile(this, dims);
    }
    /** A view with `dim` split into dims of `sizes`; see `unflatten`. */
    unflatten(dim: number, sizes: readonly number[]): Tensor {
        return aops.unflatten(this, dim, sizes);
    }
    /**
     * Indexes this tensor like Python's `x[indices]` with basic indexing, which
     * JavaScript has no syntax for. There is one entry per dimension, in order;
     * dimensions without an entry are kept whole. Entries are typed values,
     * never strings to parse:
     *
     * | Entry | Python | Effect on its dimension |
     * | --- | --- | --- |
     * | integer `i` | `i` | selects element `i` and removes the dimension |
     * | `[start, stop]` | `start:stop` | keeps the elements from `start` up to, but not including, `stop` |
     * | `[start, stop, step]` | `start:stop:step` | keeps every `step`th of those elements |
     * | `[]` | `:` | keeps the whole dimension |
     * | `null` | `None` | inserts a new dimension of size 1 |
     * | `"..."` | `...` | stands for every dimension that no other entry indexes; at most one |
     *
     * In a slice, `null` stands for a part that is left out: `[1, null]` is
     * `1:`, `[null, -1]` is `:-1` and `[null, null, 2]` is `::2`. Integers and
     * slice bounds may be negative to count from the end. Slice bounds are
     * clamped to the dimension, so a slice may be empty; an integer out of
     * range is an error. The step must be positive. A one-element `[n]` is
     * rejected, because it could mean `:n` or `n:`.
     *
     * ```ts
     * x.index(0)                       // x[0]
     * x.index([1, null])               // x[1:]
     * x.index([], [null, -1])          // x[:, :-1]
     * x.index("...", [null, null, 2])  // x[..., ::2]
     * x.index(0, null, [1, 4])         // x[0, None, 1:4]
     * x.index([], [], pos).copy_(k)    // x[:, :, pos] = k
     * ```
     *
     * The result is a view sharing this tensor's storage, so nothing is copied and
     * writing the result in place writes this tensor, as in the last example.
     * Annotate an index kept in a variable as a `Slice` or a `TensorIndex`.
     * See `docs/slicing.md`.
     *
     * @param indices one `TensorIndex` for each dimension to index: an integer, a `Slice`, `null` or `"..."`
     * @returns a view of the indexed elements
     */
    index(...indices: TensorIndex[]): Tensor {
        return aops.index(this, ...indices);
    }
    matmul(other: Tensor): Tensor {
        return aops.matmul(this, other);
    }
    bmm(other: Tensor): Tensor {
        return aops.bmm(this, other);
    }
    mm(other: Tensor): Tensor {
        return aops.mm(this, other);
    }
    narrow(dim: number, start: number, length: number): Tensor {
        return aops.narrow(this, dim, start, length);
    }
    numel(): number {
        return aops.numel(this);
    }
    reshape(shape: Shape): Tensor {
        return aops.reshape(this, shape);
    }
    reshapeAs(other: Tensor): Tensor {
        return aops.reshape(this, other.shape);
    }
    select(dim: number, index: number): Tensor {
        return aops.select(this, dim, index);
    }
    slice(dim: number = 0, start: number | null = null, end: number | null = null, step: number = 1): Tensor {
        return aops.slice(this, dim, start, end, step);
    }
    split(splitSizeOrSections: number | number[], dim: number = 0): Tensor[] {
        return aops.split(this, splitSizeOrSections, dim);
    }
    squeeze(dim?: number|number[]): Tensor {
        return aops.squeeze(this, dim);
    }
    t(): Tensor {
        return aops.t(this);
    }
    tensorSplit(indicesOrSections: number | number[], dim: number = 0): Tensor[] {
        return aops.tensorSplit(this, indicesOrSections, dim);
    }
    transpose(dim0: number, dim1: number): Tensor {
        return aops.transpose(this, dim0, dim1);
    }
    unbind(dim: number = 0): Tensor[] {
        return aops.unbind(this, dim);
    }
    uniform_(lowerBound: number, upperBound: number): Tensor {
        // The kernel fills a block of storage, so a view with gaps is filled
        // through a contiguous temporary.
        if (!stridedShapeIsDense(this)) {
            return this.copy_(empty(this.shape, this.dtype, this.device).uniform_(lowerBound, upperBound));
        }
        const params = {
            size: shapeSize(this.shape),
            seed: getSeed(),
            lowerBound,
            upperBound,
        };
        return this.runKernelInplace("uniform_", { dtype: this.dtype }, params);
    }
    unsqueeze(dim?: number): Tensor {
        return aops.unsqueeze(this, dim);
    }
    view(shape: Shape): Tensor {
        return aops.view(this, shape);
    }
    viewAs(other: Tensor): Tensor {
        return aops.view(this, other.shape);
    }
    // Codegen marker
    /**
    * ![Plot of abs and its gradient](../../plots/abs.svg)
    *
    * Calculates:
    * ```js
    * output = abs(input)
    * ```
    *
    * Gradient:
    * ```js
    * inputGrad = input == 0 ? 0 : (input > 0 ? outputGrad : -outputGrad)
    * ```
    *
    * @returns the output tensor
    */
    abs(): Tensor {
        return ops.abs(this);
    }
    /**
    * Alias for `abs`.
    *
    * ![Plot of abs and its gradient](../../plots/abs.svg)
    *
    * Calculates:
    * ```js
    * output = abs(input)
    * ```
    *
    * Gradient:
    * ```js
    * inputGrad = input == 0 ? 0 : (input > 0 ? outputGrad : -outputGrad)
    * ```
    *
    * @returns the output tensor
    */
    absolute(): Tensor {
        return ops.abs(this);
    }
    /**
    * ![Plot of abs and its gradient](../../plots/abs.svg)
    *
    * Calculates:
    * ```js
    * output = abs(input)
    * ```
    *
    * Gradient:
    * ```js
    * inputGrad = input == 0 ? 0 : (input > 0 ? outputGrad : -outputGrad)
    * ```
    *
    * @returns the output tensor
    */
    abs_(): Tensor {
        return elementwiseInplace("abs", this);
    }
    /**
    * ![Plot of acos and its gradient](../../plots/acos.svg)
    *
    * Calculates:
    * ```js
    * output = acos(input)
    * ```
    *
    * Gradient:
    * ```js
    * inputGrad = -outputGrad / sqrt(1 - input * input)
    * ```
    *
    * @returns the output tensor
    */
    acos(): Tensor {
        return ops.acos(this);
    }
    /**
    * Alias for `acos`.
    *
    * ![Plot of acos and its gradient](../../plots/acos.svg)
    *
    * Calculates:
    * ```js
    * output = acos(input)
    * ```
    *
    * Gradient:
    * ```js
    * inputGrad = -outputGrad / sqrt(1 - input * input)
    * ```
    *
    * @returns the output tensor
    */
    arccos(): Tensor {
        return ops.acos(this);
    }
    /**
    * ![Plot of acos and its gradient](../../plots/acos.svg)
    *
    * Calculates:
    * ```js
    * output = acos(input)
    * ```
    *
    * Gradient:
    * ```js
    * inputGrad = -outputGrad / sqrt(1 - input * input)
    * ```
    *
    * @returns the output tensor
    */
    acos_(): Tensor {
        return elementwiseInplace("acos", this);
    }
    /**
    * ![Plot of acosh and its gradient](../../plots/acosh.svg)
    *
    * Calculates:
    * ```js
    * output = acosh(input)
    * ```
    *
    * Gradient:
    * ```js
    * inputGrad = outputGrad / sqrt(input * input - 1)
    * ```
    *
    * @returns the output tensor
    */
    acosh(): Tensor {
        return ops.acosh(this);
    }
    /**
    * Alias for `acosh`.
    *
    * ![Plot of acosh and its gradient](../../plots/acosh.svg)
    *
    * Calculates:
    * ```js
    * output = acosh(input)
    * ```
    *
    * Gradient:
    * ```js
    * inputGrad = outputGrad / sqrt(input * input - 1)
    * ```
    *
    * @returns the output tensor
    */
    arccosh(): Tensor {
        return ops.acosh(this);
    }
    /**
    * ![Plot of acosh and its gradient](../../plots/acosh.svg)
    *
    * Calculates:
    * ```js
    * output = acosh(input)
    * ```
    *
    * Gradient:
    * ```js
    * inputGrad = outputGrad / sqrt(input * input - 1)
    * ```
    *
    * @returns the output tensor
    */
    acosh_(): Tensor {
        return elementwiseInplace("acosh", this);
    }
    /**
    * Calculates:
    * ```js
    * output = input + other * alpha
    * ```
    *
    * Gradient:
    * ```js
    * inputGrad = outputGrad; otherGrad = outputGrad * alpha
    * ```
    *
    * @param other the other tensor whose shape is broadcastable with the input tensor
    * @param alpha the alpha value to multiply `other` with
    * @returns the output tensor
    */
    add(other: number | Tensor, alpha?: number): Tensor {
        return ops.add(this, other, alpha);
    }
    /**
    * Calculates:
    * ```js
    * output = input + other * alpha
    * ```
    *
    * Gradient:
    * ```js
    * inputGrad = outputGrad; otherGrad = outputGrad * alpha
    * ```
    *
    * @param other the other tensor whose shape is broadcastable with the input tensor
    * @param alpha the alpha value to multiply `other` with
    * @returns the output tensor
    */
    add_(other: number | Tensor, alpha?: number): Tensor {
        return elementwiseInplace("add", this, other, alpha);
    }
    /**
    * ![Plot of asin and its gradient](../../plots/asin.svg)
    *
    * Calculates:
    * ```js
    * output = asin(input)
    * ```
    *
    * Gradient:
    * ```js
    * inputGrad = outputGrad / sqrt(1 - input * input)
    * ```
    *
    * @returns the output tensor
    */
    asin(): Tensor {
        return ops.asin(this);
    }
    /**
    * Alias for `asin`.
    *
    * ![Plot of asin and its gradient](../../plots/asin.svg)
    *
    * Calculates:
    * ```js
    * output = asin(input)
    * ```
    *
    * Gradient:
    * ```js
    * inputGrad = outputGrad / sqrt(1 - input * input)
    * ```
    *
    * @returns the output tensor
    */
    arcsin(): Tensor {
        return ops.asin(this);
    }
    /**
    * ![Plot of asin and its gradient](../../plots/asin.svg)
    *
    * Calculates:
    * ```js
    * output = asin(input)
    * ```
    *
    * Gradient:
    * ```js
    * inputGrad = outputGrad / sqrt(1 - input * input)
    * ```
    *
    * @returns the output tensor
    */
    asin_(): Tensor {
        return elementwiseInplace("asin", this);
    }
    /**
    * ![Plot of asinh and its gradient](../../plots/asinh.svg)
    *
    * Calculates:
    * ```js
    * output = asinh(input)
    * ```
    *
    * Gradient:
    * ```js
    * inputGrad = outputGrad / sqrt(input * input + 1)
    * ```
    *
    * @returns the output tensor
    */
    asinh(): Tensor {
        return ops.asinh(this);
    }
    /**
    * Alias for `asinh`.
    *
    * ![Plot of asinh and its gradient](../../plots/asinh.svg)
    *
    * Calculates:
    * ```js
    * output = asinh(input)
    * ```
    *
    * Gradient:
    * ```js
    * inputGrad = outputGrad / sqrt(input * input + 1)
    * ```
    *
    * @returns the output tensor
    */
    arcsinh(): Tensor {
        return ops.asinh(this);
    }
    /**
    * ![Plot of asinh and its gradient](../../plots/asinh.svg)
    *
    * Calculates:
    * ```js
    * output = asinh(input)
    * ```
    *
    * Gradient:
    * ```js
    * inputGrad = outputGrad / sqrt(input * input + 1)
    * ```
    *
    * @returns the output tensor
    */
    asinh_(): Tensor {
        return elementwiseInplace("asinh", this);
    }
    /**
    * ![Plot of atan and its gradient](../../plots/atan.svg)
    *
    * Calculates:
    * ```js
    * output = atan(input)
    * ```
    *
    * Gradient:
    * ```js
    * inputGrad = outputGrad / (input * input + 1)
    * ```
    *
    * @returns the output tensor
    */
    atan(): Tensor {
        return ops.atan(this);
    }
    /**
    * Alias for `atan`.
    *
    * ![Plot of atan and its gradient](../../plots/atan.svg)
    *
    * Calculates:
    * ```js
    * output = atan(input)
    * ```
    *
    * Gradient:
    * ```js
    * inputGrad = outputGrad / (input * input + 1)
    * ```
    *
    * @returns the output tensor
    */
    arctan(): Tensor {
        return ops.atan(this);
    }
    /**
    * ![Plot of atan and its gradient](../../plots/atan.svg)
    *
    * Calculates:
    * ```js
    * output = atan(input)
    * ```
    *
    * Gradient:
    * ```js
    * inputGrad = outputGrad / (input * input + 1)
    * ```
    *
    * @returns the output tensor
    */
    atan_(): Tensor {
        return elementwiseInplace("atan", this);
    }
    /**
    * Calculates:
    * ```js
    * output = input == 0.0 && other == 0.0 ? 0.0 : atan2(input, other)
    * ```
    *
    * Gradient:
    * ```js
    * var denom = input * input + other * other; inputGrad = denom == 0.0 ? 0.0 : outputGrad * other / denom; otherGrad = denom == 0.0 ? 0.0 : -outputGrad * input / denom
    * ```
    *
    * @param other the other tensor whose shape is broadcastable with the input tensor
    * @returns the output tensor
    */
    atan2(other: number | Tensor): Tensor {
        return ops.atan2(this, other);
    }
    /**
    * Alias for `atan2`.
    *
    * Calculates:
    * ```js
    * output = input == 0.0 && other == 0.0 ? 0.0 : atan2(input, other)
    * ```
    *
    * Gradient:
    * ```js
    * var denom = input * input + other * other; inputGrad = denom == 0.0 ? 0.0 : outputGrad * other / denom; otherGrad = denom == 0.0 ? 0.0 : -outputGrad * input / denom
    * ```
    *
    * @param other the other tensor whose shape is broadcastable with the input tensor
    * @returns the output tensor
    */
    arctan2(other: number | Tensor): Tensor {
        return ops.atan2(this, other);
    }
    /**
    * Calculates:
    * ```js
    * output = input == 0.0 && other == 0.0 ? 0.0 : atan2(input, other)
    * ```
    *
    * Gradient:
    * ```js
    * var denom = input * input + other * other; inputGrad = denom == 0.0 ? 0.0 : outputGrad * other / denom; otherGrad = denom == 0.0 ? 0.0 : -outputGrad * input / denom
    * ```
    *
    * @param other the other tensor whose shape is broadcastable with the input tensor
    * @returns the output tensor
    */
    atan2_(other: number | Tensor): Tensor {
        return elementwiseInplace("atan2", this, other);
    }
    /**
    * ![Plot of ceil and its gradient](../../plots/ceil.svg)
    *
    * Calculates:
    * ```js
    * output = ceil(input)
    * ```
    *
    * Gradient:
    * ```js
    * inputGrad = 0
    * ```
    *
    * @returns the output tensor
    */
    ceil(): Tensor {
        return ops.ceil(this);
    }
    /**
    * ![Plot of ceil and its gradient](../../plots/ceil.svg)
    *
    * Calculates:
    * ```js
    * output = ceil(input)
    * ```
    *
    * Gradient:
    * ```js
    * inputGrad = 0
    * ```
    *
    * @returns the output tensor
    */
    ceil_(): Tensor {
        return elementwiseInplace("ceil", this);
    }
    /**
    * Calculates:
    * ```js
    * output = other >= 0 ? abs(input) : -abs(input)
    * ```
    *
    * Gradient:
    * ```js
    * var dir = other >= 0 ? (input >= 0 ? 1.0 : -1.0) : (input >= 0 ? -1.0 : 1.0); inputGrad = input == 0.0 ? 0.0 : outputGrad * dir; otherGrad = 0
    * ```
    *
    * @param other the other tensor whose shape is broadcastable with the input tensor
    * @returns the output tensor
    */
    copysign(other: number | Tensor): Tensor {
        return ops.copysign(this, other);
    }
    /**
    * Calculates:
    * ```js
    * output = other >= 0 ? abs(input) : -abs(input)
    * ```
    *
    * Gradient:
    * ```js
    * var dir = other >= 0 ? (input >= 0 ? 1.0 : -1.0) : (input >= 0 ? -1.0 : 1.0); inputGrad = input == 0.0 ? 0.0 : outputGrad * dir; otherGrad = 0
    * ```
    *
    * @param other the other tensor whose shape is broadcastable with the input tensor
    * @returns the output tensor
    */
    copysign_(other: number | Tensor): Tensor {
        return elementwiseInplace("copysign", this, other);
    }
    /**
    * ![Plot of cos and its gradient](../../plots/cos.svg)
    *
    * Calculates:
    * ```js
    * output = cos(input)
    * ```
    *
    * Gradient:
    * ```js
    * inputGrad = -outputGrad * sin(input)
    * ```
    *
    * @returns the output tensor
    */
    cos(): Tensor {
        return ops.cos(this);
    }
    /**
    * ![Plot of cos and its gradient](../../plots/cos.svg)
    *
    * Calculates:
    * ```js
    * output = cos(input)
    * ```
    *
    * Gradient:
    * ```js
    * inputGrad = -outputGrad * sin(input)
    * ```
    *
    * @returns the output tensor
    */
    cos_(): Tensor {
        return elementwiseInplace("cos", this);
    }
    /**
    * ![Plot of cosh and its gradient](../../plots/cosh.svg)
    *
    * Calculates:
    * ```js
    * output = cosh(input)
    * ```
    *
    * Gradient:
    * ```js
    * inputGrad = outputGrad * sinh(input)
    * ```
    *
    * @returns the output tensor
    */
    cosh(): Tensor {
        return ops.cosh(this);
    }
    /**
    * ![Plot of cosh and its gradient](../../plots/cosh.svg)
    *
    * Calculates:
    * ```js
    * output = cosh(input)
    * ```
    *
    * Gradient:
    * ```js
    * inputGrad = outputGrad * sinh(input)
    * ```
    *
    * @returns the output tensor
    */
    cosh_(): Tensor {
        return elementwiseInplace("cosh", this);
    }
    /**
    * ![Plot of deg2rad and its gradient](../../plots/deg2rad.svg)
    *
    * Calculates:
    * ```js
    * output = input * 0.017453292519943295
    * ```
    *
    * Gradient:
    * ```js
    * inputGrad = outputGrad * 0.017453292519943295
    * ```
    *
    * @returns the output tensor
    */
    deg2rad(): Tensor {
        return ops.deg2rad(this);
    }
    /**
    * ![Plot of deg2rad and its gradient](../../plots/deg2rad.svg)
    *
    * Calculates:
    * ```js
    * output = input * 0.017453292519943295
    * ```
    *
    * Gradient:
    * ```js
    * inputGrad = outputGrad * 0.017453292519943295
    * ```
    *
    * @returns the output tensor
    */
    deg2rad_(): Tensor {
        return elementwiseInplace("deg2rad", this);
    }
    /**
    * Calculates:
    * ```js
    * output = input / other
    * ```
    *
    * Gradient:
    * ```js
    * inputGrad = outputGrad / other; otherGrad = -outputGrad * input / (other * other)
    * ```
    *
    * @param other the other tensor whose shape is broadcastable with the input tensor
    * @returns the output tensor
    */
    div(other: number | Tensor): Tensor {
        return ops.div(this, other);
    }
    /**
    * Alias for `div`.
    *
    * Calculates:
    * ```js
    * output = input / other
    * ```
    *
    * Gradient:
    * ```js
    * inputGrad = outputGrad / other; otherGrad = -outputGrad * input / (other * other)
    * ```
    *
    * @param other the other tensor whose shape is broadcastable with the input tensor
    * @returns the output tensor
    */
    divide(other: number | Tensor): Tensor {
        return ops.div(this, other);
    }
    /**
    * Calculates:
    * ```js
    * output = input / other
    * ```
    *
    * Gradient:
    * ```js
    * inputGrad = outputGrad / other; otherGrad = -outputGrad * input / (other * other)
    * ```
    *
    * @param other the other tensor whose shape is broadcastable with the input tensor
    * @returns the output tensor
    */
    div_(other: number | Tensor): Tensor {
        return elementwiseInplace("div", this, other);
    }
    /**
    * ![Plot of erf and its gradient](../../plots/erf.svg)
    *
    * Calculates:
    * ```js
    * var ax = abs(input); var t = 1.0 / (1.0 + 0.3275911 * ax); var q = ((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * exp(-ax * ax); output = sign(input) * (1.0 - q)
    * ```
    *
    * Gradient:
    * ```js
    * inputGrad = outputGrad * 1.1283791670955126 * exp(-input * input)
    * ```
    *
    * @returns the output tensor
    */
    erf(): Tensor {
        return ops.erf(this);
    }
    /**
    * ![Plot of erf and its gradient](../../plots/erf.svg)
    *
    * Calculates:
    * ```js
    * var ax = abs(input); var t = 1.0 / (1.0 + 0.3275911 * ax); var q = ((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * exp(-ax * ax); output = sign(input) * (1.0 - q)
    * ```
    *
    * Gradient:
    * ```js
    * inputGrad = outputGrad * 1.1283791670955126 * exp(-input * input)
    * ```
    *
    * @returns the output tensor
    */
    erf_(): Tensor {
        return elementwiseInplace("erf", this);
    }
    /**
    * ![Plot of exp and its gradient](../../plots/exp.svg)
    *
    * Calculates:
    * ```js
    * output = exp(input)
    * ```
    *
    * Gradient:
    * ```js
    * inputGrad = outputGrad * exp(input)
    * ```
    *
    * @returns the output tensor
    */
    exp(): Tensor {
        return ops.exp(this);
    }
    /**
    * ![Plot of exp and its gradient](../../plots/exp.svg)
    *
    * Calculates:
    * ```js
    * output = exp(input)
    * ```
    *
    * Gradient:
    * ```js
    * inputGrad = outputGrad * exp(input)
    * ```
    *
    * @returns the output tensor
    */
    exp_(): Tensor {
        return elementwiseInplace("exp", this);
    }
    /**
    * ![Plot of exp2 and its gradient](../../plots/exp2.svg)
    *
    * Calculates:
    * ```js
    * output = exp2(input)
    * ```
    *
    * Gradient:
    * ```js
    * inputGrad = outputGrad * exp2(input) * 0.6931471805599453
    * ```
    *
    * @returns the output tensor
    */
    exp2(): Tensor {
        return ops.exp2(this);
    }
    /**
    * ![Plot of exp2 and its gradient](../../plots/exp2.svg)
    *
    * Calculates:
    * ```js
    * output = exp2(input)
    * ```
    *
    * Gradient:
    * ```js
    * inputGrad = outputGrad * exp2(input) * 0.6931471805599453
    * ```
    *
    * @returns the output tensor
    */
    exp2_(): Tensor {
        return elementwiseInplace("exp2", this);
    }
    /**
    * ![Plot of expm1 and its gradient](../../plots/expm1.svg)
    *
    * Calculates:
    * ```js
    * output = exp(input) - 1.0
    * ```
    *
    * Gradient:
    * ```js
    * inputGrad = outputGrad * exp(input)
    * ```
    *
    * @returns the output tensor
    */
    expm1(): Tensor {
        return ops.expm1(this);
    }
    /**
    * ![Plot of expm1 and its gradient](../../plots/expm1.svg)
    *
    * Calculates:
    * ```js
    * output = exp(input) - 1.0
    * ```
    *
    * Gradient:
    * ```js
    * inputGrad = outputGrad * exp(input)
    * ```
    *
    * @returns the output tensor
    */
    expm1_(): Tensor {
        return elementwiseInplace("expm1", this);
    }
    /**
    * ![Plot of floor and its gradient](../../plots/floor.svg)
    *
    * Calculates:
    * ```js
    * output = floor(input)
    * ```
    *
    * Gradient:
    * ```js
    * inputGrad = 0
    * ```
    *
    * @returns the output tensor
    */
    floor(): Tensor {
        return ops.floor(this);
    }
    /**
    * ![Plot of floor and its gradient](../../plots/floor.svg)
    *
    * Calculates:
    * ```js
    * output = floor(input)
    * ```
    *
    * Gradient:
    * ```js
    * inputGrad = 0
    * ```
    *
    * @returns the output tensor
    */
    floor_(): Tensor {
        return elementwiseInplace("floor", this);
    }
    /**
    * ![Plot of frac and its gradient](../../plots/frac.svg)
    *
    * Calculates:
    * ```js
    * output = input >= 0.0 ? fract(input) : -fract(-input)
    * ```
    *
    * Gradient:
    * ```js
    * inputGrad = outputGrad
    * ```
    *
    * @returns the output tensor
    */
    frac(): Tensor {
        return ops.frac(this);
    }
    /**
    * ![Plot of frac and its gradient](../../plots/frac.svg)
    *
    * Calculates:
    * ```js
    * output = input >= 0.0 ? fract(input) : -fract(-input)
    * ```
    *
    * Gradient:
    * ```js
    * inputGrad = outputGrad
    * ```
    *
    * @returns the output tensor
    */
    frac_(): Tensor {
        return elementwiseInplace("frac", this);
    }
    /**
    * Calculates:
    * ```js
    * output = sqrt(input * input + other * other)
    * ```
    *
    * Gradient:
    * ```js
    * inputGrad = outputGrad * input / sqrt(input * input + other * other); otherGrad = outputGrad * other / sqrt(input * input + other * other)
    * ```
    *
    * @param other the other tensor whose shape is broadcastable with the input tensor
    * @returns the output tensor
    */
    hypot(other: number | Tensor): Tensor {
        return ops.hypot(this, other);
    }
    /**
    * Calculates:
    * ```js
    * output = sqrt(input * input + other * other)
    * ```
    *
    * Gradient:
    * ```js
    * inputGrad = outputGrad * input / sqrt(input * input + other * other); otherGrad = outputGrad * other / sqrt(input * input + other * other)
    * ```
    *
    * @param other the other tensor whose shape is broadcastable with the input tensor
    * @returns the output tensor
    */
    hypot_(other: number | Tensor): Tensor {
        return elementwiseInplace("hypot", this, other);
    }
    /**
    * Calculates:
    * ```js
    * output = input * pow(2.0, other)
    * ```
    *
    * Gradient:
    * ```js
    * var out = pow(2.0, other); inputGrad = outputGrad * out; otherGrad = outputGrad * input * out * 0.6931471805599453
    * ```
    *
    * @param other the other tensor whose shape is broadcastable with the input tensor
    * @returns the output tensor
    */
    ldexp(other: number | Tensor): Tensor {
        return ops.ldexp(this, other);
    }
    /**
    * Calculates:
    * ```js
    * output = input * pow(2.0, other)
    * ```
    *
    * Gradient:
    * ```js
    * var out = pow(2.0, other); inputGrad = outputGrad * out; otherGrad = outputGrad * input * out * 0.6931471805599453
    * ```
    *
    * @param other the other tensor whose shape is broadcastable with the input tensor
    * @returns the output tensor
    */
    ldexp_(other: number | Tensor): Tensor {
        return elementwiseInplace("ldexp", this, other);
    }
    /**
    * ![Plot of log and its gradient](../../plots/log.svg)
    *
    * Calculates:
    * ```js
    * output = log(input)
    * ```
    *
    * Gradient:
    * ```js
    * inputGrad = outputGrad / input
    * ```
    *
    * @returns the output tensor
    */
    log(): Tensor {
        return ops.log(this);
    }
    /**
    * ![Plot of log and its gradient](../../plots/log.svg)
    *
    * Calculates:
    * ```js
    * output = log(input)
    * ```
    *
    * Gradient:
    * ```js
    * inputGrad = outputGrad / input
    * ```
    *
    * @returns the output tensor
    */
    log_(): Tensor {
        return elementwiseInplace("log", this);
    }
    /**
    * ![Plot of log10 and its gradient](../../plots/log10.svg)
    *
    * Calculates:
    * ```js
    * output = log(input) * 0.4342944819032518
    * ```
    *
    * Gradient:
    * ```js
    * inputGrad = outputGrad / (input * 2.302585092994046)
    * ```
    *
    * @returns the output tensor
    */
    log10(): Tensor {
        return ops.log10(this);
    }
    /**
    * ![Plot of log10 and its gradient](../../plots/log10.svg)
    *
    * Calculates:
    * ```js
    * output = log(input) * 0.4342944819032518
    * ```
    *
    * Gradient:
    * ```js
    * inputGrad = outputGrad / (input * 2.302585092994046)
    * ```
    *
    * @returns the output tensor
    */
    log10_(): Tensor {
        return elementwiseInplace("log10", this);
    }
    /**
    * ![Plot of log1p and its gradient](../../plots/log1p.svg)
    *
    * Calculates:
    * ```js
    * output = log(input + 1.0)
    * ```
    *
    * Gradient:
    * ```js
    * inputGrad = outputGrad / (input + 1.0)
    * ```
    *
    * @returns the output tensor
    */
    log1p(): Tensor {
        return ops.log1p(this);
    }
    /**
    * ![Plot of log1p and its gradient](../../plots/log1p.svg)
    *
    * Calculates:
    * ```js
    * output = log(input + 1.0)
    * ```
    *
    * Gradient:
    * ```js
    * inputGrad = outputGrad / (input + 1.0)
    * ```
    *
    * @returns the output tensor
    */
    log1p_(): Tensor {
        return elementwiseInplace("log1p", this);
    }
    /**
    * ![Plot of log2 and its gradient](../../plots/log2.svg)
    *
    * Calculates:
    * ```js
    * output = log2(input)
    * ```
    *
    * Gradient:
    * ```js
    * inputGrad = outputGrad / (input * 0.6931471805599453)
    * ```
    *
    * @returns the output tensor
    */
    log2(): Tensor {
        return ops.log2(this);
    }
    /**
    * ![Plot of log2 and its gradient](../../plots/log2.svg)
    *
    * Calculates:
    * ```js
    * output = log2(input)
    * ```
    *
    * Gradient:
    * ```js
    * inputGrad = outputGrad / (input * 0.6931471805599453)
    * ```
    *
    * @returns the output tensor
    */
    log2_(): Tensor {
        return elementwiseInplace("log2", this);
    }
    /**
    * Calculates:
    * ```js
    * output = log(exp(input) + exp(other))
    * ```
    *
    * Gradient:
    * ```js
    * var ein = exp(input); var eoth = exp(other); var addeinv = outputGrad/(ein + eoth); inputGrad = addeinv * ein; otherGrad = addeinv * eoth
    * ```
    *
    * @param other the other tensor whose shape is broadcastable with the input tensor
    * @returns the output tensor
    */
    logaddexp(other: number | Tensor): Tensor {
        return ops.logaddexp(this, other);
    }
    /**
    * Calculates:
    * ```js
    * output = log(exp(input) + exp(other))
    * ```
    *
    * Gradient:
    * ```js
    * var ein = exp(input); var eoth = exp(other); var addeinv = outputGrad/(ein + eoth); inputGrad = addeinv * ein; otherGrad = addeinv * eoth
    * ```
    *
    * @param other the other tensor whose shape is broadcastable with the input tensor
    * @returns the output tensor
    */
    logaddexp_(other: number | Tensor): Tensor {
        return elementwiseInplace("logaddexp", this, other);
    }
    /**
    * Calculates:
    * ```js
    * output = log2(exp2(input) + exp2(other))
    * ```
    *
    * Gradient:
    * ```js
    * var ein = exp2(input); var eoth = exp2(other); var sum_ein_eoth = ein + eoth; inputGrad = outputGrad * (ein / sum_ein_eoth); otherGrad = outputGrad * (eoth / sum_ein_eoth );
    * ```
    *
    * @param other the other tensor whose shape is broadcastable with the input tensor
    * @returns the output tensor
    */
    logaddexp2(other: number | Tensor): Tensor {
        return ops.logaddexp2(this, other);
    }
    /**
    * Calculates:
    * ```js
    * output = log2(exp2(input) + exp2(other))
    * ```
    *
    * Gradient:
    * ```js
    * var ein = exp2(input); var eoth = exp2(other); var sum_ein_eoth = ein + eoth; inputGrad = outputGrad * (ein / sum_ein_eoth); otherGrad = outputGrad * (eoth / sum_ein_eoth );
    * ```
    *
    * @param other the other tensor whose shape is broadcastable with the input tensor
    * @returns the output tensor
    */
    logaddexp2_(other: number | Tensor): Tensor {
        return elementwiseInplace("logaddexp2", this, other);
    }
    /**
    * Calculates:
    * ```js
    * output = input * other
    * ```
    *
    * Gradient:
    * ```js
    * inputGrad = outputGrad * other; otherGrad = outputGrad * input
    * ```
    *
    * @param other the other tensor whose shape is broadcastable with the input tensor
    * @returns the output tensor
    */
    mul(other: number | Tensor): Tensor {
        return ops.mul(this, other);
    }
    /**
    * Alias for `mul`.
    *
    * Calculates:
    * ```js
    * output = input * other
    * ```
    *
    * Gradient:
    * ```js
    * inputGrad = outputGrad * other; otherGrad = outputGrad * input
    * ```
    *
    * @param other the other tensor whose shape is broadcastable with the input tensor
    * @returns the output tensor
    */
    multiply(other: number | Tensor): Tensor {
        return ops.mul(this, other);
    }
    /**
    * Calculates:
    * ```js
    * output = input * other
    * ```
    *
    * Gradient:
    * ```js
    * inputGrad = outputGrad * other; otherGrad = outputGrad * input
    * ```
    *
    * @param other the other tensor whose shape is broadcastable with the input tensor
    * @returns the output tensor
    */
    mul_(other: number | Tensor): Tensor {
        return elementwiseInplace("mul", this, other);
    }
    /**
    * ![Plot of neg and its gradient](../../plots/neg.svg)
    *
    * Calculates:
    * ```js
    * output = -input
    * ```
    *
    * Gradient:
    * ```js
    * inputGrad = -outputGrad
    * ```
    *
    * @returns the output tensor
    */
    neg(): Tensor {
        return ops.neg(this);
    }
    /**
    * Alias for `neg`.
    *
    * ![Plot of neg and its gradient](../../plots/neg.svg)
    *
    * Calculates:
    * ```js
    * output = -input
    * ```
    *
    * Gradient:
    * ```js
    * inputGrad = -outputGrad
    * ```
    *
    * @returns the output tensor
    */
    negative(): Tensor {
        return ops.neg(this);
    }
    /**
    * ![Plot of neg and its gradient](../../plots/neg.svg)
    *
    * Calculates:
    * ```js
    * output = -input
    * ```
    *
    * Gradient:
    * ```js
    * inputGrad = -outputGrad
    * ```
    *
    * @returns the output tensor
    */
    neg_(): Tensor {
        return elementwiseInplace("neg", this);
    }
    /**
    * ![Plot of positive and its gradient](../../plots/positive.svg)
    *
    * Calculates:
    * ```js
    * output = input
    * ```
    *
    * Gradient:
    * ```js
    * inputGrad = outputGrad
    * ```
    *
    * @returns the output tensor
    */
    positive(): Tensor {
        return ops.positive(this);
    }
    /**
    * ![Plot of positive and its gradient](../../plots/positive.svg)
    *
    * Calculates:
    * ```js
    * output = input
    * ```
    *
    * Gradient:
    * ```js
    * inputGrad = outputGrad
    * ```
    *
    * @returns the output tensor
    */
    positive_(): Tensor {
        return elementwiseInplace("positive", this);
    }
    /**
    * Calculates:
    * ```js
    * output = other == 0.0 ? 1.0 : input >= 0 || fract(other) != 0 ? pow(input, other) :
            pow(-input, other) * ((i32(other) & 1) != 0 ? -1f : 1f)
    * ```
    *
    * Gradient:
    * ```js
    * inputGrad = other == 0.0 ? 0.0 : input >= 0 || fract(other) != 0 ? outputGrad * other * (other == 1.0 ? 1.0 : pow(input, other - 1.0)) :
            outputGrad * other * pow(-input, other - 1) * ((i32(other - 1) & 1) != 0 ? -1f : 1f);
        otherGrad = input == 0.0 && other >= 0.0 ? 0.0 : outputGrad * pow(input, other) * log(input)
    * ```
    *
    * @param other the other tensor whose shape is broadcastable with the input tensor
    * @returns the output tensor
    */
    pow(other: number | Tensor): Tensor {
        return ops.pow(this, other);
    }
    /**
    * Calculates:
    * ```js
    * output = other == 0.0 ? 1.0 : input >= 0 || fract(other) != 0 ? pow(input, other) :
            pow(-input, other) * ((i32(other) & 1) != 0 ? -1f : 1f)
    * ```
    *
    * Gradient:
    * ```js
    * inputGrad = other == 0.0 ? 0.0 : input >= 0 || fract(other) != 0 ? outputGrad * other * (other == 1.0 ? 1.0 : pow(input, other - 1.0)) :
            outputGrad * other * pow(-input, other - 1) * ((i32(other - 1) & 1) != 0 ? -1f : 1f);
        otherGrad = input == 0.0 && other >= 0.0 ? 0.0 : outputGrad * pow(input, other) * log(input)
    * ```
    *
    * @param other the other tensor whose shape is broadcastable with the input tensor
    * @returns the output tensor
    */
    pow_(other: number | Tensor): Tensor {
        return elementwiseInplace("pow", this, other);
    }
    /**
    * ![Plot of rad2deg and its gradient](../../plots/rad2deg.svg)
    *
    * Calculates:
    * ```js
    * output = input * 57.29577951308232
    * ```
    *
    * Gradient:
    * ```js
    * inputGrad = outputGrad * 57.29577951308232
    * ```
    *
    * @returns the output tensor
    */
    rad2deg(): Tensor {
        return ops.rad2deg(this);
    }
    /**
    * ![Plot of rad2deg and its gradient](../../plots/rad2deg.svg)
    *
    * Calculates:
    * ```js
    * output = input * 57.29577951308232
    * ```
    *
    * Gradient:
    * ```js
    * inputGrad = outputGrad * 57.29577951308232
    * ```
    *
    * @returns the output tensor
    */
    rad2deg_(): Tensor {
        return elementwiseInplace("rad2deg", this);
    }
    /**
    * ![Plot of reciprocal and its gradient](../../plots/reciprocal.svg)
    *
    * Calculates:
    * ```js
    * output = 1.0 / input
    * ```
    *
    * Gradient:
    * ```js
    * inputGrad = -outputGrad / (input * input)
    * ```
    *
    * @returns the output tensor
    */
    reciprocal(): Tensor {
        return ops.reciprocal(this);
    }
    /**
    * ![Plot of reciprocal and its gradient](../../plots/reciprocal.svg)
    *
    * Calculates:
    * ```js
    * output = 1.0 / input
    * ```
    *
    * Gradient:
    * ```js
    * inputGrad = -outputGrad / (input * input)
    * ```
    *
    * @returns the output tensor
    */
    reciprocal_(): Tensor {
        return elementwiseInplace("reciprocal", this);
    }
    /**
    * ![Plot of relu and its gradient](../../plots/relu.svg)
    *
    * Calculates:
    * ```js
    * output = max(input, 0.0)
    * ```
    *
    * Gradient:
    * ```js
    * inputGrad = input > 0.0 ? outputGrad : 0.0
    * ```
    *
    * @returns the output tensor
    */
    relu(): Tensor {
        return ops.relu(this);
    }
    /**
    * ![Plot of relu and its gradient](../../plots/relu.svg)
    *
    * Calculates:
    * ```js
    * output = max(input, 0.0)
    * ```
    *
    * Gradient:
    * ```js
    * inputGrad = input > 0.0 ? outputGrad : 0.0
    * ```
    *
    * @returns the output tensor
    */
    relu_(): Tensor {
        return elementwiseInplace("relu", this);
    }
    /**
    * ![Plot of round and its gradient](../../plots/round.svg)
    *
    * Calculates:
    * ```js
    * output = round(input)
    * ```
    *
    * Gradient:
    * ```js
    * inputGrad = 0
    * ```
    *
    * @returns the output tensor
    */
    round(): Tensor {
        return ops.round(this);
    }
    /**
    * ![Plot of round and its gradient](../../plots/round.svg)
    *
    * Calculates:
    * ```js
    * output = round(input)
    * ```
    *
    * Gradient:
    * ```js
    * inputGrad = 0
    * ```
    *
    * @returns the output tensor
    */
    round_(): Tensor {
        return elementwiseInplace("round", this);
    }
    /**
    * ![Plot of rsqrt and its gradient](../../plots/rsqrt.svg)
    *
    * Calculates:
    * ```js
    * output = 1.0 / sqrt(input)
    * ```
    *
    * Gradient:
    * ```js
    * inputGrad = -outputGrad / (2.0 * sqrt(input) * input)
    * ```
    *
    * @returns the output tensor
    */
    rsqrt(): Tensor {
        return ops.rsqrt(this);
    }
    /**
    * ![Plot of rsqrt and its gradient](../../plots/rsqrt.svg)
    *
    * Calculates:
    * ```js
    * output = 1.0 / sqrt(input)
    * ```
    *
    * Gradient:
    * ```js
    * inputGrad = -outputGrad / (2.0 * sqrt(input) * input)
    * ```
    *
    * @returns the output tensor
    */
    rsqrt_(): Tensor {
        return elementwiseInplace("rsqrt", this);
    }
    /**
    * ![Plot of sigmoid and its gradient](../../plots/sigmoid.svg)
    *
    * Calculates:
    * ```js
    * output = 1.0 / (1.0 + exp(-input))
    * ```
    *
    * Gradient:
    * ```js
    * var out = 1.0 / (1.0 + exp(-input)); inputGrad = outputGrad * out * (1.0 - out)
    * ```
    *
    * @returns the output tensor
    */
    sigmoid(): Tensor {
        return ops.sigmoid(this);
    }
    /**
    * ![Plot of sigmoid and its gradient](../../plots/sigmoid.svg)
    *
    * Calculates:
    * ```js
    * output = 1.0 / (1.0 + exp(-input))
    * ```
    *
    * Gradient:
    * ```js
    * var out = 1.0 / (1.0 + exp(-input)); inputGrad = outputGrad * out * (1.0 - out)
    * ```
    *
    * @returns the output tensor
    */
    sigmoid_(): Tensor {
        return elementwiseInplace("sigmoid", this);
    }
    /**
    * ![Plot of sign and its gradient](../../plots/sign.svg)
    *
    * Calculates:
    * ```js
    * output = sign(input)
    * ```
    *
    * Gradient:
    * ```js
    * inputGrad = 0
    * ```
    *
    * @returns the output tensor
    */
    sign(): Tensor {
        return ops.sign(this);
    }
    /**
    * ![Plot of sign and its gradient](../../plots/sign.svg)
    *
    * Calculates:
    * ```js
    * output = sign(input)
    * ```
    *
    * Gradient:
    * ```js
    * inputGrad = 0
    * ```
    *
    * @returns the output tensor
    */
    sign_(): Tensor {
        return elementwiseInplace("sign", this);
    }
    /**
    * ![Plot of silu and its gradient](../../plots/silu.svg)
    *
    * Calculates:
    * ```js
    * output = input / (1.0 + exp(-input))
    * ```
    *
    * Gradient:
    * ```js
    * var out = 1.0 / (1.0 + exp(-input)); inputGrad = outputGrad * (out + input * out * (1.0 - out))
    * ```
    *
    * @returns the output tensor
    */
    silu(): Tensor {
        return ops.silu(this);
    }
    /**
    * ![Plot of silu and its gradient](../../plots/silu.svg)
    *
    * Calculates:
    * ```js
    * output = input / (1.0 + exp(-input))
    * ```
    *
    * Gradient:
    * ```js
    * var out = 1.0 / (1.0 + exp(-input)); inputGrad = outputGrad * (out + input * out * (1.0 - out))
    * ```
    *
    * @returns the output tensor
    */
    silu_(): Tensor {
        return elementwiseInplace("silu", this);
    }
    /**
    * ![Plot of sin and its gradient](../../plots/sin.svg)
    *
    * Calculates:
    * ```js
    * output = sin(input)
    * ```
    *
    * Gradient:
    * ```js
    * inputGrad = outputGrad * cos(input)
    * ```
    *
    * @returns the output tensor
    */
    sin(): Tensor {
        return ops.sin(this);
    }
    /**
    * ![Plot of sin and its gradient](../../plots/sin.svg)
    *
    * Calculates:
    * ```js
    * output = sin(input)
    * ```
    *
    * Gradient:
    * ```js
    * inputGrad = outputGrad * cos(input)
    * ```
    *
    * @returns the output tensor
    */
    sin_(): Tensor {
        return elementwiseInplace("sin", this);
    }
    /**
    * ![Plot of sinc and its gradient](../../plots/sinc.svg)
    *
    * Calculates:
    * ```js
    * var inpi = input * 3.141592653589793; output = input == 0.0 ? 1.0 : sin(inpi) / inpi
    * ```
    *
    * Gradient:
    * ```js
    * var inpi = input * 3.141592653589793; inputGrad = input == 0.0 ? 0.0 : (outputGrad * 3.141592653589793 * (inpi*cos(inpi) - sin(inpi)) / (inpi*inpi))
    * ```
    *
    * @returns the output tensor
    */
    sinc(): Tensor {
        return ops.sinc(this);
    }
    /**
    * ![Plot of sinc and its gradient](../../plots/sinc.svg)
    *
    * Calculates:
    * ```js
    * var inpi = input * 3.141592653589793; output = input == 0.0 ? 1.0 : sin(inpi) / inpi
    * ```
    *
    * Gradient:
    * ```js
    * var inpi = input * 3.141592653589793; inputGrad = input == 0.0 ? 0.0 : (outputGrad * 3.141592653589793 * (inpi*cos(inpi) - sin(inpi)) / (inpi*inpi))
    * ```
    *
    * @returns the output tensor
    */
    sinc_(): Tensor {
        return elementwiseInplace("sinc", this);
    }
    /**
    * ![Plot of sinh and its gradient](../../plots/sinh.svg)
    *
    * Calculates:
    * ```js
    * output = sinh(input)
    * ```
    *
    * Gradient:
    * ```js
    * inputGrad = outputGrad * cosh(input)
    * ```
    *
    * @returns the output tensor
    */
    sinh(): Tensor {
        return ops.sinh(this);
    }
    /**
    * ![Plot of sinh and its gradient](../../plots/sinh.svg)
    *
    * Calculates:
    * ```js
    * output = sinh(input)
    * ```
    *
    * Gradient:
    * ```js
    * inputGrad = outputGrad * cosh(input)
    * ```
    *
    * @returns the output tensor
    */
    sinh_(): Tensor {
        return elementwiseInplace("sinh", this);
    }
    /**
    * ![Plot of sqrt and its gradient](../../plots/sqrt.svg)
    *
    * Calculates:
    * ```js
    * output = sqrt(input)
    * ```
    *
    * Gradient:
    * ```js
    * inputGrad = outputGrad / (2.0 * sqrt(input))
    * ```
    *
    * @returns the output tensor
    */
    sqrt(): Tensor {
        return ops.sqrt(this);
    }
    /**
    * ![Plot of sqrt and its gradient](../../plots/sqrt.svg)
    *
    * Calculates:
    * ```js
    * output = sqrt(input)
    * ```
    *
    * Gradient:
    * ```js
    * inputGrad = outputGrad / (2.0 * sqrt(input))
    * ```
    *
    * @returns the output tensor
    */
    sqrt_(): Tensor {
        return elementwiseInplace("sqrt", this);
    }
    /**
    * ![Plot of square and its gradient](../../plots/square.svg)
    *
    * Calculates:
    * ```js
    * output = input * input
    * ```
    *
    * Gradient:
    * ```js
    * inputGrad = outputGrad * 2.0 * input
    * ```
    *
    * @returns the output tensor
    */
    square(): Tensor {
        return ops.square(this);
    }
    /**
    * ![Plot of square and its gradient](../../plots/square.svg)
    *
    * Calculates:
    * ```js
    * output = input * input
    * ```
    *
    * Gradient:
    * ```js
    * inputGrad = outputGrad * 2.0 * input
    * ```
    *
    * @returns the output tensor
    */
    square_(): Tensor {
        return elementwiseInplace("square", this);
    }
    /**
    * Calculates:
    * ```js
    * output = input - other * alpha
    * ```
    *
    * Gradient:
    * ```js
    * inputGrad = outputGrad; otherGrad = -outputGrad * alpha
    * ```
    *
    * @param other the other tensor whose shape is broadcastable with the input tensor
    * @param alpha the alpha value to multiply `other` with
    * @returns the output tensor
    */
    sub(other: number | Tensor, alpha?: number): Tensor {
        return ops.sub(this, other, alpha);
    }
    /**
    * Alias for `sub`.
    *
    * Calculates:
    * ```js
    * output = input - other * alpha
    * ```
    *
    * Gradient:
    * ```js
    * inputGrad = outputGrad; otherGrad = -outputGrad * alpha
    * ```
    *
    * @param other the other tensor whose shape is broadcastable with the input tensor
    * @param alpha the alpha value to multiply `other` with
    * @returns the output tensor
    */
    subtract(other: number | Tensor, alpha?: number): Tensor {
        return ops.sub(this, other, alpha);
    }
    /**
    * Calculates:
    * ```js
    * output = input - other * alpha
    * ```
    *
    * Gradient:
    * ```js
    * inputGrad = outputGrad; otherGrad = -outputGrad * alpha
    * ```
    *
    * @param other the other tensor whose shape is broadcastable with the input tensor
    * @param alpha the alpha value to multiply `other` with
    * @returns the output tensor
    */
    sub_(other: number | Tensor, alpha?: number): Tensor {
        return elementwiseInplace("sub", this, other, alpha);
    }
    /**
    * ![Plot of tan and its gradient](../../plots/tan.svg)
    *
    * Calculates:
    * ```js
    * output = tan(input)
    * ```
    *
    * Gradient:
    * ```js
    * inputGrad = outputGrad / (cos(input) * cos(input))
    * ```
    *
    * @returns the output tensor
    */
    tan(): Tensor {
        return ops.tan(this);
    }
    /**
    * ![Plot of tan and its gradient](../../plots/tan.svg)
    *
    * Calculates:
    * ```js
    * output = tan(input)
    * ```
    *
    * Gradient:
    * ```js
    * inputGrad = outputGrad / (cos(input) * cos(input))
    * ```
    *
    * @returns the output tensor
    */
    tan_(): Tensor {
        return elementwiseInplace("tan", this);
    }
    /**
    * ![Plot of tanh and its gradient](../../plots/tanh.svg)
    *
    * Calculates:
    * ```js
    * output = tanh(input)
    * ```
    *
    * Gradient:
    * ```js
    * inputGrad = outputGrad * (1.0 - tanh(input) * tanh(input))
    * ```
    *
    * @returns the output tensor
    */
    tanh(): Tensor {
        return ops.tanh(this);
    }
    /**
    * ![Plot of tanh and its gradient](../../plots/tanh.svg)
    *
    * Calculates:
    * ```js
    * output = tanh(input)
    * ```
    *
    * Gradient:
    * ```js
    * inputGrad = outputGrad * (1.0 - tanh(input) * tanh(input))
    * ```
    *
    * @returns the output tensor
    */
    tanh_(): Tensor {
        return elementwiseInplace("tanh", this);
    }
    /**
    * ![Plot of trunc and its gradient](../../plots/trunc.svg)
    *
    * Calculates:
    * ```js
    * output = trunc(input)
    * ```
    *
    * Gradient:
    * ```js
    * inputGrad = 0
    * ```
    *
    * @returns the output tensor
    */
    trunc(): Tensor {
        return ops.trunc(this);
    }
    /**
    * Alias for `trunc`.
    *
    * ![Plot of trunc and its gradient](../../plots/trunc.svg)
    *
    * Calculates:
    * ```js
    * output = trunc(input)
    * ```
    *
    * Gradient:
    * ```js
    * inputGrad = 0
    * ```
    *
    * @returns the output tensor
    */
    fix(): Tensor {
        return ops.trunc(this);
    }
    /**
    * ![Plot of trunc and its gradient](../../plots/trunc.svg)
    *
    * Calculates:
    * ```js
    * output = trunc(input)
    * ```
    *
    * Gradient:
    * ```js
    * inputGrad = 0
    * ```
    *
    * @returns the output tensor
    */
    trunc_(): Tensor {
        return elementwiseInplace("trunc", this);
    }
    /**
    * Calculates:
    * ```js
    * output = input == 0.0 ? 0.0 : input * log(other)
    * ```
    *
    * Gradient:
    * ```js
    * inputGrad = input == 0.0 && other <= 0.0 ? 0.0 : outputGrad * log(other); otherGrad = outputGrad * input / other;
    * ```
    *
    * @param other the other tensor whose shape is broadcastable with the input tensor
    * @returns the output tensor
    */
    xlogy(other: number | Tensor): Tensor {
        return ops.xlogy(this, other);
    }
    /**
    * Calculates:
    * ```js
    * output = input == 0.0 ? 0.0 : input * log(other)
    * ```
    *
    * Gradient:
    * ```js
    * inputGrad = input == 0.0 && other <= 0.0 ? 0.0 : outputGrad * log(other); otherGrad = outputGrad * input / other;
    * ```
    *
    * @param other the other tensor whose shape is broadcastable with the input tensor
    * @returns the output tensor
    */
    xlogy_(other: number | Tensor): Tensor {
        return elementwiseInplace("xlogy", this, other);
    }
    /**
    * ![Plot of gelu and its gradient](../../plots/gelu.svg)
    *
    * Calculates:
    * ```js
    * var z = abs(input) * 0.7071067811865476; var t = 1.0 / (1.0 + 0.3275911 * z); var q = ((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * exp(-z * z); output = 0.5 * input * (input >= 0.0 ? 2.0 - q : q)
    * ```
    *
    * Gradient:
    * ```js
    * var z = abs(input) * 0.7071067811865476; var t = 1.0 / (1.0 + 0.3275911 * z); var q = ((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * exp(-z * z); inputGrad = outputGrad * (0.5 * (input >= 0.0 ? 2.0 - q : q) + input * 0.3989422804014327 * exp(-0.5 * input * input))
    * ```
    *
    * @param approximate `"none"` computes `gelu`, `"tanh"` computes `geluTanh`
    * @returns the output tensor
    */
    gelu(approximate: "none" | "tanh" = "none"): Tensor {
        return ops.gelu(this, approximate);
    }
    /**
    * ![Plot of gelu and its gradient](../../plots/gelu.svg)
    *
    * Calculates:
    * ```js
    * var z = abs(input) * 0.7071067811865476; var t = 1.0 / (1.0 + 0.3275911 * z); var q = ((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * exp(-z * z); output = 0.5 * input * (input >= 0.0 ? 2.0 - q : q)
    * ```
    *
    * Gradient:
    * ```js
    * var z = abs(input) * 0.7071067811865476; var t = 1.0 / (1.0 + 0.3275911 * z); var q = ((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * exp(-z * z); inputGrad = outputGrad * (0.5 * (input >= 0.0 ? 2.0 - q : q) + input * 0.3989422804014327 * exp(-0.5 * input * input))
    * ```
    *
    * @param approximate `"none"` computes `gelu`, `"tanh"` computes `geluTanh`
    * @returns the output tensor
    */
    gelu_(approximate: "none" | "tanh" = "none"): Tensor {
        switch (approximate) {
            case "none":
                break;
            case "tanh":
                return elementwiseInplace("geluTanh", this);
            default:
                throw new Error(`gelu: approximate must be 'none' or 'tanh', got '${approximate}'`);
        }
        return elementwiseInplace("gelu", this);
    }
    /**
    * ![Plot of geluTanh and its gradient](../../plots/geluTanh.svg)
    *
    * Calculates:
    * ```js
    * var u = 0.7978845608028654 * (input + 0.044715 * input * input * input); var th = abs(u) >= 9.0 ? sign(u) : tanh(min(max(u, -9.0), 9.0)); output = 0.5 * input * (1.0 + th)
    * ```
    *
    * Gradient:
    * ```js
    * var x2 = input * input; var u = 0.7978845608028654 * (input + 0.044715 * input * x2); var th = abs(u) >= 9.0 ? sign(u) : tanh(min(max(u, -9.0), 9.0)); inputGrad = outputGrad * (0.5 * (1.0 + th) + 0.5 * input * (1.0 - th * th) * 0.7978845608028654 * (1.0 + 0.134145 * x2))
    * ```
    *
    * @returns the output tensor
    */
    geluTanh(): Tensor {
        return ops.geluTanh(this);
    }
    /**
    * ![Plot of geluTanh and its gradient](../../plots/geluTanh.svg)
    *
    * Calculates:
    * ```js
    * var u = 0.7978845608028654 * (input + 0.044715 * input * input * input); var th = abs(u) >= 9.0 ? sign(u) : tanh(min(max(u, -9.0), 9.0)); output = 0.5 * input * (1.0 + th)
    * ```
    *
    * Gradient:
    * ```js
    * var x2 = input * input; var u = 0.7978845608028654 * (input + 0.044715 * input * x2); var th = abs(u) >= 9.0 ? sign(u) : tanh(min(max(u, -9.0), 9.0)); inputGrad = outputGrad * (0.5 * (1.0 + th) + 0.5 * input * (1.0 - th * th) * 0.7978845608028654 * (1.0 + 0.134145 * x2))
    * ```
    *
    * @returns the output tensor
    */
    geluTanh_(): Tensor {
        return elementwiseInplace("geluTanh", this);
    }
    /**
    * ![Plot of hardsigmoid and its gradient](../../plots/hardsigmoid.svg)
    *
    * Calculates:
    * ```js
    * output = min(max(input + 3.0, 0.0), 6.0) / 6.0
    * ```
    *
    * Gradient:
    * ```js
    * inputGrad = input > -3.0 && input < 3.0 ? outputGrad / 6.0 : 0.0
    * ```
    *
    * @returns the output tensor
    */
    hardsigmoid(): Tensor {
        return ops.hardsigmoid(this);
    }
    /**
    * ![Plot of hardsigmoid and its gradient](../../plots/hardsigmoid.svg)
    *
    * Calculates:
    * ```js
    * output = min(max(input + 3.0, 0.0), 6.0) / 6.0
    * ```
    *
    * Gradient:
    * ```js
    * inputGrad = input > -3.0 && input < 3.0 ? outputGrad / 6.0 : 0.0
    * ```
    *
    * @returns the output tensor
    */
    hardsigmoid_(): Tensor {
        return elementwiseInplace("hardsigmoid", this);
    }
    /**
    * ![Plot of hardswish and its gradient](../../plots/hardswish.svg)
    *
    * Calculates:
    * ```js
    * output = input * min(max(input + 3.0, 0.0), 6.0) / 6.0
    * ```
    *
    * Gradient:
    * ```js
    * inputGrad = input <= -3.0 ? 0.0 : (input < 3.0 ? outputGrad * (input / 3.0 + 0.5) : outputGrad)
    * ```
    *
    * @returns the output tensor
    */
    hardswish(): Tensor {
        return ops.hardswish(this);
    }
    /**
    * ![Plot of hardswish and its gradient](../../plots/hardswish.svg)
    *
    * Calculates:
    * ```js
    * output = input * min(max(input + 3.0, 0.0), 6.0) / 6.0
    * ```
    *
    * Gradient:
    * ```js
    * inputGrad = input <= -3.0 ? 0.0 : (input < 3.0 ? outputGrad * (input / 3.0 + 0.5) : outputGrad)
    * ```
    *
    * @returns the output tensor
    */
    hardswish_(): Tensor {
        return elementwiseInplace("hardswish", this);
    }
    /**
    * ![Plot of logsigmoid and its gradient](../../plots/logsigmoid.svg)
    *
    * Calculates:
    * ```js
    * output = min(input, 0.0) - log(1.0 + exp(-abs(input)))
    * ```
    *
    * Gradient:
    * ```js
    * var e = exp(-abs(input)); inputGrad = outputGrad * (input >= 0.0 ? e / (1.0 + e) : 1.0 / (1.0 + e))
    * ```
    *
    * @returns the output tensor
    */
    logsigmoid(): Tensor {
        return ops.logsigmoid(this);
    }
    /**
    * ![Plot of logsigmoid and its gradient](../../plots/logsigmoid.svg)
    *
    * Calculates:
    * ```js
    * output = min(input, 0.0) - log(1.0 + exp(-abs(input)))
    * ```
    *
    * Gradient:
    * ```js
    * var e = exp(-abs(input)); inputGrad = outputGrad * (input >= 0.0 ? e / (1.0 + e) : 1.0 / (1.0 + e))
    * ```
    *
    * @returns the output tensor
    */
    logsigmoid_(): Tensor {
        return elementwiseInplace("logsigmoid", this);
    }
    /**
    * ![Plot of mish and its gradient](../../plots/mish.svg)
    *
    * Calculates:
    * ```js
    * var e = exp(min(input, 20.0)); var n = e * (e + 2.0); output = input * (n / (n + 2.0))
    * ```
    *
    * Gradient:
    * ```js
    * var e = exp(min(input, 20.0)); var n = e * (e + 2.0); var d = n + 2.0; inputGrad = outputGrad * (n / d + input * (4.0 * (n + 1.0) / (d * d)) * (e / (1.0 + e)))
    * ```
    *
    * @returns the output tensor
    */
    mish(): Tensor {
        return ops.mish(this);
    }
    /**
    * ![Plot of mish and its gradient](../../plots/mish.svg)
    *
    * Calculates:
    * ```js
    * var e = exp(min(input, 20.0)); var n = e * (e + 2.0); output = input * (n / (n + 2.0))
    * ```
    *
    * Gradient:
    * ```js
    * var e = exp(min(input, 20.0)); var n = e * (e + 2.0); var d = n + 2.0; inputGrad = outputGrad * (n / d + input * (4.0 * (n + 1.0) / (d * d)) * (e / (1.0 + e)))
    * ```
    *
    * @returns the output tensor
    */
    mish_(): Tensor {
        return elementwiseInplace("mish", this);
    }
    /**
    * ![Plot of quickGelu and its gradient](../../plots/quickGelu.svg)
    *
    * Calculates:
    * ```js
    * var z = 1.702 * input; var e = exp(-abs(z)); var s = z >= 0.0 ? 1.0 / (1.0 + e) : e / (1.0 + e); output = input * s
    * ```
    *
    * Gradient:
    * ```js
    * var z = 1.702 * input; var e = exp(-abs(z)); var s = z >= 0.0 ? 1.0 / (1.0 + e) : e / (1.0 + e); inputGrad = outputGrad * (s + z * s * (1.0 - s))
    * ```
    *
    * @returns the output tensor
    */
    quickGelu(): Tensor {
        return ops.quickGelu(this);
    }
    /**
    * ![Plot of quickGelu and its gradient](../../plots/quickGelu.svg)
    *
    * Calculates:
    * ```js
    * var z = 1.702 * input; var e = exp(-abs(z)); var s = z >= 0.0 ? 1.0 / (1.0 + e) : e / (1.0 + e); output = input * s
    * ```
    *
    * Gradient:
    * ```js
    * var z = 1.702 * input; var e = exp(-abs(z)); var s = z >= 0.0 ? 1.0 / (1.0 + e) : e / (1.0 + e); inputGrad = outputGrad * (s + z * s * (1.0 - s))
    * ```
    *
    * @returns the output tensor
    */
    quickGelu_(): Tensor {
        return elementwiseInplace("quickGelu", this);
    }
    /**
    * ![Plot of relu6 and its gradient](../../plots/relu6.svg)
    *
    * Calculates:
    * ```js
    * output = min(max(input, 0.0), 6.0)
    * ```
    *
    * Gradient:
    * ```js
    * inputGrad = input > 0.0 && input < 6.0 ? outputGrad : 0.0
    * ```
    *
    * @returns the output tensor
    */
    relu6(): Tensor {
        return ops.relu6(this);
    }
    /**
    * ![Plot of relu6 and its gradient](../../plots/relu6.svg)
    *
    * Calculates:
    * ```js
    * output = min(max(input, 0.0), 6.0)
    * ```
    *
    * Gradient:
    * ```js
    * inputGrad = input > 0.0 && input < 6.0 ? outputGrad : 0.0
    * ```
    *
    * @returns the output tensor
    */
    relu6_(): Tensor {
        return elementwiseInplace("relu6", this);
    }
    /**
    * ![Plot of selu and its gradient](../../plots/selu.svg)
    *
    * Calculates:
    * ```js
    * output = input > 0.0 ? 1.0507009873554805 * input : 1.7580993408473766 * (exp(min(input, 0.0)) - 1.0)
    * ```
    *
    * Gradient:
    * ```js
    * inputGrad = input > 0.0 ? outputGrad * 1.0507009873554805 : outputGrad * 1.7580993408473766 * exp(min(input, 0.0))
    * ```
    *
    * @returns the output tensor
    */
    selu(): Tensor {
        return ops.selu(this);
    }
    /**
    * ![Plot of selu and its gradient](../../plots/selu.svg)
    *
    * Calculates:
    * ```js
    * output = input > 0.0 ? 1.0507009873554805 * input : 1.7580993408473766 * (exp(min(input, 0.0)) - 1.0)
    * ```
    *
    * Gradient:
    * ```js
    * inputGrad = input > 0.0 ? outputGrad * 1.0507009873554805 : outputGrad * 1.7580993408473766 * exp(min(input, 0.0))
    * ```
    *
    * @returns the output tensor
    */
    selu_(): Tensor {
        return elementwiseInplace("selu", this);
    }
    /**
    * Calculates:
    * ```js
    * output = output * f32(input != 0.0)
    * ```
    *
    * with an initial value of `output = 1.0`.
    *
    * @returns the output tensor
    */
    all(dim?: number | number[], keepdim?: boolean): Tensor {
        return ops.all(this, dim, keepdim);
    }
    /**
    * Calculates:
    * ```js
    * output = output + f32(input != 0.0)
    * ```
    *
    * with an initial value of `output = 0.0`.
    *
    * @returns the output tensor
    */
    any(dim?: number | number[], keepdim?: boolean): Tensor {
        return ops.any(this, dim, keepdim);
    }
    /**
    * Calculates:
    * ```js
    * output = output + input
    * ```
    *
    * with an initial value of `output = 0.0`.
    *
    * Gradient:
    * ```js
    * inputGrad = outputGrad / f32(inputSize)
    * ```
    *
    * @returns the output tensor
    */
    mean(dim?: number | number[], keepdim?: boolean): Tensor {
        return ops.mean(this, dim, keepdim);
    }
    /**
    * Calculates:
    * ```js
    * output = output + input * input
    * ```
    *
    * with an initial value of `output = 0.0`.
    *
    * Gradient:
    * ```js
    * inputGrad = outputGrad * input / output
    * ```
    *
    * @returns the output tensor
    */
    norm(dim?: number | number[], keepdim?: boolean): Tensor {
        return ops.norm(this, dim, keepdim);
    }
    /**
    * Calculates:
    * ```js
    * output = output * input
    * ```
    *
    * with an initial value of `output = 1.0`.
    *
    * Gradient:
    * ```js
    * inputGrad = outputGrad * output / input
    * ```
    *
    * @returns the output tensor
    */
    prod(dim?: number | number[], keepdim?: boolean): Tensor {
        return ops.prod(this, dim, keepdim);
    }
    /**
    * Calculates:
    * ```js
    * output = output + input
    * ```
    *
    * with an initial value of `output = 0.0`.
    *
    * Gradient:
    * ```js
    * inputGrad = outputGrad
    * ```
    *
    * @returns the output tensor
    */
    sum(dim?: number | number[], keepdim?: boolean): Tensor {
        return ops.sum(this, dim, keepdim);
    }
    /**
    * Calculates:
    * ```js
    * output = output + f32(input != 0.0)
    * ```
    *
    * with an initial value of `output = 0.0`.
    *
    * @returns the output tensor
    */
    countNonzero(dim?: number | number[], keepdim?: boolean): Tensor {
        return ops.countNonzero(this, dim, keepdim);
    }
    // End codegen marker
}
