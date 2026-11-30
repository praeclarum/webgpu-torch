import type { Device } from "./device";
import { dtypeByteSize, type Dtype } from "./dtype";
import {
    shaderTypeToDtype,
    type Kernel,
    type KernelParamsInput,
} from "./kernel";
import { shapeSize, type Shape, type Strides, defaultStrides } from "./shape";
import type { UntypedStorage } from "./storage";

type NodeId = number;

export type GraphNodeOutputSpec = {
    dtype: Dtype;
    shape: Shape;
    strides: Strides;
};

export class GraphNodeOutputRef {
    readonly node: GraphNode;
    readonly outputIndex: number;
    get dtype(): Dtype {
        return this.node.outputs[this.outputIndex].dtype;
    }
    constructor(node: GraphNode, outputIndex: number) {
        this.node = node;
        this.outputIndex = outputIndex;
    }
}

export abstract class GraphNode {
    private static nextId = 0;
    readonly id: NodeId;
    private readonly _outputRefs: GraphNodeOutputRef[] = [];
    private _refCount = 0;
    private _pendingReaders = 0;
    /** The number of graph nodes, kernels and views, that consume this node's outputs. */
    get refCount(): number {
        return this._refCount;
    }
    /** The node that owns the storage of this node's outputs. Views share their input's storage. */
    get storageOwner(): GraphNode {
        return this;
    }
    /**
     * The number of kernels that read this node's storage, directly or
     * through views, and have not kept their results. While it is nonzero,
     * writing the storage in place would change what those kernels compute.
     * Only meaningful on a storage owner.
     */
    get pendingReaders(): number {
        return this._pendingReaders;
    }
    abstract get device(): Device;
    abstract get inputs(): GraphNodeOutputRef[];
    abstract get outputs(): GraphNodeOutputSpec[];
    abstract get storageAvailable(): boolean;
    abstract get storages(): UntypedStorage[];
    abstract get isSource(): boolean;
    get isComputed(): boolean {
        return !this.isSource;
    }
    constructor() {
        this.id = GraphNode.nextId++;
    }
    abstract eager(): void;
    getOutputRef(outputIndex: number): GraphNodeOutputRef {
        if (this._outputRefs[outputIndex] === undefined) {
            this._outputRefs[outputIndex] = new GraphNodeOutputRef(
                this,
                outputIndex
            );
        }
        return this._outputRefs[outputIndex];
    }
    addRef(): void {
        this._refCount++;
    }
    addPendingReader(delta: 1 | -1): void {
        this._pendingReaders += delta;
    }
}

export class SourceNode extends GraphNode {
    private readonly _outputs: GraphNodeOutputSpec[];
    private readonly _storages: UntypedStorage[];
    get isSource(): boolean {
        return true;
    }
    get device(): Device {
        return this._storages[0].device;
    }
    get inputs(): GraphNodeOutputRef[] {
        return [];
    }
    get outputs(): GraphNodeOutputSpec[] {
        return this._outputs;
    }
    get storageAvailable(): boolean {
        return true;
    }
    get storages(): UntypedStorage[] {
        return this._storages;
    }
    constructor(
        storage: UntypedStorage,
        dtype: Dtype,
        shape: Shape,
        strides: Strides
    ) {
        super();
        this._outputs = [{ dtype, shape, strides }];
        this._storages = [storage];
    }
    eager(): void {
        // Nothing to do
    }
}

export abstract class ComputedNode extends GraphNode {
    private _storages: UntypedStorage[] | null = null;
    readonly inputs: GraphNodeOutputRef[];
    readonly outputs: GraphNodeOutputSpec[];
    get isSource(): boolean {
        return false;
    }
    get storageAvailable(): boolean {
        return this._storages !== null;
    }
    get storages(): UntypedStorage[] {
        if (this._storages === null) {
            run([this]);
        }
        return this._storages!;
    }
    constructor(inputs: GraphNodeOutputRef[], outputs: GraphNodeOutputSpec[]) {
        super();
        this.inputs = inputs;
        this.outputs = outputs;
        for (const input of inputs) {
            input.node.addRef();
        }
    }
    eager(): void {
        if (this._storages === null) {
            run([this]);
        }
    }
    setStorages(storages: UntypedStorage[]) {
        this._storages = storages;
    }
    abstract runNode(
        inputs: UntypedStorage[],
        alloc: (byteSize: number) => UntypedStorage
    ): UntypedStorage[];
}

export class ViewNode extends ComputedNode {
    get device(): Device {
        return this.inputs[0].node.device;
    }
    get storageAvailable(): boolean {
        return this.inputs[0].node.storageAvailable;
    }
    get storages(): UntypedStorage[] {
        return [this.inputs[0].node.storages[this.inputs[0].outputIndex]];
    }
    get storageOwner(): GraphNode {
        return this.inputs[0].node.storageOwner;
    }
    constructor(input: GraphNodeOutputRef, shape: Shape, strides: Strides) {
        super([input], [{ shape, strides, dtype: input.dtype }]);
    }
    runNode(
        inputs: UntypedStorage[],
        alloc: (byteSize: number) => UntypedStorage
    ): UntypedStorage[] {
        return inputs;
    }
}

export class KernelNode extends ComputedNode {
    readonly kernel: Kernel;
    readonly params: KernelParamsInput;
    get device(): Device {
        return this.kernel.device;
    }
    constructor(
        kernel: Kernel,
        inputs: GraphNodeOutputRef[],
        params: KernelParamsInput,
        outputs: GraphNodeOutputSpec[]
    ) {
        super(inputs, outputs);
        if (inputs.length !== kernel.spec.inputs.length) {
            throw new Error(
                `Kernel \"${kernel.spec.name}\" expects ${kernel.spec.inputs.length} inputs, but ${inputs.length} were provided`
            );
        }
        this.kernel = kernel;
        this.params = params;
        for (const input of inputs) {
            input.node.storageOwner.addPendingReader(1);
        }
    }
    setStorages(storages: UntypedStorage[]) {
        if (!this.storageAvailable) {
            for (const input of this.inputs) {
                input.node.storageOwner.addPendingReader(-1);
            }
        }
        super.setStorages(storages);
    }
    runNode(
        inputs: UntypedStorage[],
        alloc: (byteSize: number) => UntypedStorage
    ): UntypedStorage[] {
        const kernel = this.kernel;
        const [nodeRunEnv, paramValues] = kernel.getRunEnv(this.params);
        const outputs = this.outputs.map((output, i) => {
            const outputNumElements = kernel.spec.outputs[i].size(nodeRunEnv);
            const outputByteSize =
                outputNumElements * dtypeByteSize(output.dtype);
            return alloc(outputByteSize);
        });
        kernel.run(inputs, this.params, outputs);
        return outputs;
    }
}

function run(outputNodes: GraphNode[]): void {
    const device = outputNodes[0].device;
    const [depthFirstNodes, nodesWithStorage, lastReads, retainNodes] =
        createExecutionPlan(outputNodes);
    const temporaryStoragePool: { [byteSize: number]: UntypedStorage[] } = {};
    const refCounts: Map<UntypedStorage, number> = new Map();
    const addRef = (storage: UntypedStorage) => {
        const refCount = refCounts.get(storage);
        if (refCount === undefined) {
            refCounts.set(storage, 1);
        } else {
            refCounts.set(storage, refCount + 1);
        }
    };
    const alloc = (byteSize: number) => {
        if (!(byteSize in temporaryStoragePool)) {
            temporaryStoragePool[byteSize] = [];
        }
        let storage = temporaryStoragePool[byteSize].pop();
        if (storage === undefined) {
            storage = device.alloc(byteSize);
        }
        return storage;
    };
    const remRef = (storage: UntypedStorage) => {
        // Decrement ref count
        const refCount = refCounts.get(storage);
        if (refCount === undefined) {
            throw new Error("Storage is not ref counted");
        }
        if (refCount === 1) {
            // This is the last ref, free the storage by putting it back in the pool
            refCounts.delete(storage);
            const byteSize = storage.byteSize;
            if (!(byteSize in temporaryStoragePool)) {
                temporaryStoragePool[byteSize] = [storage];
            } else {
                temporaryStoragePool[byteSize].push(storage);
            }
        } else {
            refCounts.set(storage, refCount - 1);
        }
    };
    const computedStorages: { [nodeId: number]: UntypedStorage[] } = {};
    const n = depthFirstNodes.length;
    for (let i = 0; i < n; i++) {
        const node = depthFirstNodes[i];
        const nodeId = node.id;
        // Easy case, we already have the storage for this node
        if (nodeId in nodesWithStorage) {
            computedStorages[nodeId] = nodesWithStorage[nodeId].storages;
            continue;
        }
        // Guess we have to compute it
        if (!(node instanceof ComputedNode)) {
            throw new Error(
                `Node ${nodeId} is not a ComputedNode, but it is not in nodesWithStorage`
            );
        }
        const inputs = node.inputs.map((input, j) => {
            const inputS = computedStorages[input.node.id][input.outputIndex];
            if (inputS === undefined) {
                throw new Error(
                    `Input #${j} of node ${node.id} not computed yet`
                );
            }
            return inputS;
        });
        const outputs = node.runNode(inputs, alloc);
        outputs.forEach(addRef);
        computedStorages[nodeId] = outputs;
        // Free the storages of nodes that no later node reads
        for (let deadId of lastReads[i]) {
            const storagesToFree = computedStorages[deadId];
            delete computedStorages[deadId];
            for (let storage of storagesToFree) {
                remRef(storage);
            }
        }
    }
    // Set the storages of the retained nodes
    for (let node of retainNodes) {
        if (node instanceof ComputedNode) {
            const nodeId = node.id;
            const storages = computedStorages[nodeId];
            if (storages === undefined) {
                throw new Error(`Node ${nodeId} not computed`);
            }
            node.setStorages(storages);
        }
    }
}

function createExecutionPlan(
    outputNodes: GraphNode[]
): [GraphNode[], { [nodeId: number]: GraphNode }, NodeId[][], GraphNode[]] {
    const depthFirstNodes: GraphNode[] = [];
    const visitedNodes = new Set<number>();
    const retainNodes: GraphNode[] = outputNodes.slice();
    const nodesWithStorage: { [nodeId: number]: GraphNode } = {};
    // Nodes whose inputs are still being placed. An explicit stack instead
    // of recursion lets graphs be arbitrarily deep.
    const stack: { node: GraphNode; nextInput: number }[] = [];
    function visit(node: GraphNode) {
        if (visitedNodes.has(node.id)) {
            return;
        }
        visitedNodes.add(node.id);
        if (node.storageAvailable) {
            nodesWithStorage[node.id] = node;
            depthFirstNodes.push(node);
        } else {
            stack.push({ node, nextInput: 0 });
        }
    }
    function topoSort(outputNode: GraphNode) {
        visit(outputNode);
        while (stack.length > 0) {
            const frame = stack[stack.length - 1];
            const inputs = frame.node.inputs;
            if (frame.nextInput < inputs.length) {
                visit(inputs[frame.nextInput++].node);
                continue;
            }
            stack.pop();
            if (frame.node.refCount > 1) {
                retainNodes.push(frame.node);
            }
            depthFirstNodes.push(frame.node);
        }
    }
    for (let outputNode of outputNodes) {
        topoSort(outputNode);
    }
    const lastReads = getLastReads(
        depthFirstNodes,
        nodesWithStorage,
        retainNodes
    );
    return [depthFirstNodes, nodesWithStorage, lastReads, retainNodes];
}

/**
 * For each node in `depthFirstNodes`, the ids of the computed inputs that
 * no later node reads, so their storages can be freed once it has run.
 * Retained nodes are never freed. Walking backward, the first read of a
 * node is its last.
 */
function getLastReads(
    depthFirstNodes: GraphNode[],
    nodesWithStorage: { [nodeId: number]: GraphNode },
    retainNodes: GraphNode[]
): NodeId[][] {
    const readLater = new Set<NodeId>(retainNodes.map((node) => node.id));
    const lastReads: NodeId[][] = new Array(depthFirstNodes.length);
    for (let i = depthFirstNodes.length - 1; i >= 0; i--) {
        const node = depthFirstNodes[i];
        lastReads[i] = [];
        if (node.id in nodesWithStorage) {
            continue;
        }
        for (let input of node.inputs) {
            const inputId = input.node.id;
            if (!(inputId in nodesWithStorage) && !readLater.has(inputId)) {
                readLater.add(inputId);
                lastReads[i].push(inputId);
            }
        }
    }
    return lastReads;
}
