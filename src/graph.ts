import type { Device } from "./device";
import { dtypeByteSize, type Dtype } from "./dtype";
import {
    shaderTypeToDtype,
    type Kernel,
    type KernelParamsInput,
} from "./kernel";
import { type StridedView, stridedViewExtent } from "./shape";
import type { UntypedStorage } from "./storage";

type NodeId = number;

/** An output's dtype and its view of the output's storage. */
export type GraphNodeOutputSpec = StridedView & {
    dtype: Dtype;
};

const minPruneSize = 64;

/**
 * What the graph tracks about one storage, shared by every output that uses
 * it: the outputs of its views, and of sources created from the same
 * storage. It counts the storage's in-place writes and holds the kernels
 * that have yet to read it, which a write would otherwise change.
 */
export class StorageState {
    private _version = 0;
    /**
     * Held weakly: a kernel that can no longer be reached can never run, so
     * it need not see the storage's current values.
     */
    private _pendingReaders: Set<WeakRef<KernelNode>> | null = null;
    private _pruneSize = minPruneSize;
    /** The number of times the storage has been written in place. */
    get version(): number {
        return this._version;
    }
    /** The kernels that read the storage, directly or through views, and have not run yet. */
    get pendingReaders(): KernelNode[] {
        return this.prunePendingReaders();
    }
    addPendingReader(reader: WeakRef<KernelNode>): void {
        this._pendingReaders ??= new Set();
        this._pendingReaders.add(reader);
        // Readers that are never run nor reachable would otherwise pile up.
        if (this._pendingReaders.size > this._pruneSize) {
            this.prunePendingReaders();
        }
    }
    removePendingReader(reader: WeakRef<KernelNode>): void {
        this._pendingReaders?.delete(reader);
    }
    /** Records an in-place write of the storage. */
    incrementVersion(): void {
        this._version++;
    }
    /** Forgets pending readers that can no longer be reached, and returns the rest. */
    private prunePendingReaders(): KernelNode[] {
        const readers: KernelNode[] = [];
        const pending = this._pendingReaders;
        if (pending === null) {
            return readers;
        }
        for (const ref of pending) {
            const reader = ref.deref();
            if (reader === undefined) {
                pending.delete(ref);
            } else {
                readers.push(reader);
            }
        }
        this._pruneSize = Math.max(minPruneSize, 2 * pending.size);
        return readers;
    }
}

/**
 * The state of each storage that an output holds, so that a source created
 * from an existing storage (such as a `Parameter`) shares the state of the
 * output it came from without keeping that output's graph.
 */
const storageStates = new WeakMap<UntypedStorage, StorageState>();

/**
 * One output of a node. Each output of a kernel or source node has its own
 * storage; a view's output shares the storage of its `storageRoot`.
 */
export class GraphNodeOutputRef {
    readonly node: GraphNode;
    readonly outputIndex: number;
    get dtype(): Dtype {
        return this.node.outputs[this.outputIndex].dtype;
    }
    /** The output that computes the storage of this output: this one, unless it is a view's. */
    get storageRoot(): GraphNodeOutputRef {
        return this.node instanceof ViewNode ? this.node.storageRoot : this;
    }
    /** The state of this output's storage. Outputs share storage exactly when they share its state. */
    get storageState(): StorageState {
        return this.node.storageState(this.outputIndex);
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
    /** The number of graph nodes, kernels and views, that consume this node's outputs. */
    get refCount(): number {
        return this._refCount;
    }
    abstract get device(): Device;
    abstract get inputs(): GraphNodeOutputRef[];
    abstract get outputs(): GraphNodeOutputSpec[];
    abstract get storageAvailable(): boolean;
    abstract get storages(): UntypedStorage[];
    abstract get isSource(): boolean;
    /** The state of the storage of output `outputIndex`. */
    abstract storageState(outputIndex: number): StorageState;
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
}

export class SourceNode extends GraphNode {
    private readonly _outputs: GraphNodeOutputSpec[];
    private readonly _storages: UntypedStorage[];
    private readonly _storageState: StorageState;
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
    constructor(storage: UntypedStorage, dtype: Dtype, view: StridedView) {
        super();
        const { shape, strides, storageOffset } = view;
        this._outputs = [{ dtype, shape, strides, storageOffset }];
        this._storages = [storage];
        let state = storageStates.get(storage);
        if (state === undefined) {
            state = new StorageState();
            storageStates.set(storage, state);
        }
        this._storageState = state;
    }
    storageState(): StorageState {
        return this._storageState;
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

/** A view of its input's storage with its own geometry. */
export class ViewNode extends ComputedNode {
    /** The output whose storage this view shares. */
    readonly storageRoot: GraphNodeOutputRef;
    get device(): Device {
        return this.inputs[0].node.device;
    }
    get storageAvailable(): boolean {
        return this.storageRoot.node.storageAvailable;
    }
    get storages(): UntypedStorage[] {
        return [this.storageRoot.node.storages[this.storageRoot.outputIndex]];
    }
    constructor(input: GraphNodeOutputRef, view: StridedView) {
        const { shape, strides, storageOffset } = view;
        super([input], [{ shape, strides, storageOffset, dtype: input.dtype }]);
        this.storageRoot = input.storageRoot;
    }
    storageState(): StorageState {
        return this.storageRoot.storageState;
    }
    runNode(
        inputs: UntypedStorage[],
        alloc: (byteSize: number) => UntypedStorage
    ): UntypedStorage[] {
        return inputs;
    }
}

/**
 * Runs a kernel on its inputs' storages into new storages. Each input is
 * bound at its view's storage offset; outputs start at offset 0.
 */
export class KernelNode extends ComputedNode {
    readonly kernel: Kernel;
    /** The kernel's parameters, including binding offsets. */
    readonly params: KernelParamsInput;
    private readonly _ref = new WeakRef(this);
    private readonly _storageStates: StorageState[];
    private readonly _inputVersions: number[];
    private _hasRun = false;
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
        if (outputs.some((output) => output.storageOffset !== 0)) {
            throw new Error(`Kernel "${kernel.spec.name}" outputs must start at storage offset 0`);
        }
        this.kernel = kernel;
        this.params = kernel.bindParameters(
            params,
            inputs.map((input) => input.node.outputs[input.outputIndex].storageOffset),
            outputs.map((output) => output.storageOffset)
        );
        this._storageStates = outputs.map(() => new StorageState());
        this._inputVersions = inputs.map((input) => input.storageState.version);
        for (const input of inputs) {
            input.storageState.addPendingReader(this._ref);
        }
    }
    storageState(outputIndex: number): StorageState {
        return this._storageStates[outputIndex];
    }
    setStorages(storages: UntypedStorage[]) {
        storages.forEach((storage, i) => storageStates.set(storage, this._storageStates[i]));
        super.setStorages(storages);
    }
    runNode(
        inputs: UntypedStorage[],
        alloc: (byteSize: number) => UntypedStorage
    ): UntypedStorage[] {
        const kernel = this.kernel;
        this.inputs.forEach((input, i) => {
            if (input.storageState.version !== this._inputVersions[i]) {
                throw new Error(
                    `Cannot compute "${kernel.spec.name}" again because input #${i} was modified in place after it was first computed. Keep the result with eager() before modifying its inputs.`
                );
            }
        });
        if (!this._hasRun) {
            this._hasRun = true;
            for (const input of this.inputs) {
                input.storageState.removePendingReader(this._ref);
            }
        }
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

/**
 * The number of storage elements that the output owning `ref`'s storage
 * addresses, which views of it must stay within. This is known without
 * computing anything, and may be less than was allocated.
 */
export function viewableStorageSize(ref: GraphNodeOutputRef): number {
    const root = ref.storageRoot;
    const extent = stridedViewExtent(root.node.outputs[root.outputIndex]);
    return extent === null ? 0 : extent[1] + 1;
}

/**
 * Writes the storage of `target` in place with `write`, which also reads
 * `inputs`, as PyTorch does: every view of the storage sees the write.
 * Kernels created before the write that read the storage and have not run
 * yet run first, together with `target` and `inputs`, so they see the values
 * from before the write. Kernels that already ran and did not keep their
 * results cannot run again.
 */
export function writeInPlace(
    target: GraphNodeOutputRef,
    inputs: GraphNodeOutputRef[],
    write: (target: UntypedStorage, inputs: UntypedStorage[]) => void
): void {
    const state = target.storageState;
    const pending = [target.node, ...inputs.map((input) => input.node), ...state.pendingReaders].filter(
        (node) => !node.storageAvailable
    );
    if (pending.length > 0) {
        run(pending);
    }
    write(
        target.node.storages[target.outputIndex],
        inputs.map((input) => input.node.storages[input.outputIndex])
    );
    state.incrementVersion();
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
    // A view's storage is its root's, so keeping a view keeps its root.
    const retained = new Set(retainNodes.map((node) => node.id));
    for (const node of retainNodes) {
        const root = node instanceof ViewNode ? node.storageRoot.node : node;
        if (!root.storageAvailable && !retained.has(root.id)) {
            retained.add(root.id);
            retainNodes.push(root);
        }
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
