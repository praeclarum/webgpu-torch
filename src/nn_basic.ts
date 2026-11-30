import { empty, ones, zeros } from "./factories";
import { Module, Parameter } from "./nn_module";
import { Tensor } from "./tensor";
import { embedding, linear } from "./ops_artisanal";
import { Deviceish } from "./device";
import { Dtype } from "./dtype";
import { noGrad } from "./autograd";
import { check } from "./shape";
import { uniform_, kaimingUniform_, calculateFanInAndFanOut, normal_ } from "./init";

/** Options of `Embedding`. */
export interface EmbeddingOptions {
    /** The row that is zero at initialization and receives no gradient; negative counts from the end. */
    paddingIdx?: number | null;
    /**
     * The `[numEmbeddings, embeddingDim]` weight to use instead of a new one,
     * left as it is. A `Parameter` is shared, as when tying an embedding to
     * an output projection.
     */
    _weight?: Tensor;
    device?: Deviceish;
    dtype?: Dtype;
}

/**
 * A lookup table of `numEmbeddings` vectors of `embeddingDim` values: maps
 * int32 indices of any shape to their rows of `weight`, adding a trailing
 * dim. The weight is initialized from N(0, 1), with the `paddingIdx` row
 * zeroed. See `embedding`.
 */
export class Embedding extends Module {
    readonly numEmbeddings: number;
    readonly embeddingDim: number;
    readonly paddingIdx: number | null;
    readonly weight: Parameter;
    constructor(numEmbeddings: number, embeddingDim: number, options: EmbeddingOptions = {}) {
        super();
        this.numEmbeddings = numEmbeddings;
        this.embeddingDim = embeddingDim;
        let paddingIdx = options.paddingIdx ?? null;
        if (paddingIdx !== null) {
            const p = paddingIdx;
            check(Number.isInteger(p) && p < numEmbeddings && p >= -numEmbeddings, () => "Padding_idx must be within num_embeddings");
            paddingIdx = p < 0 ? p + numEmbeddings : p;
        }
        this.paddingIdx = paddingIdx;
        const weight = options._weight;
        if (weight !== undefined) {
            check(
                weight.ndim === 2 && weight.shape[0] === numEmbeddings && weight.shape[1] === embeddingDim,
                () => "Shape of weight does not match num_embeddings and embedding_dim"
            );
            this.weight = weight instanceof Parameter ? weight : new Parameter(weight);
        } else {
            this.weight = new Parameter(empty([numEmbeddings, embeddingDim], options.dtype, options.device));
            this.resetParameters();
        }
    }
    resetParameters(): void {
        normal_(this.weight);
        const paddingIdx = this.paddingIdx;
        if (paddingIdx !== null) {
            noGrad(() => this.weight.select(0, paddingIdx).zero_());
        }
    }
    forward(input: Tensor): Tensor {
        return embedding(input, this.weight, this.paddingIdx);
    }
}

/** Applies a linear transformation to the incoming data: `y = xA^T + b` */
export class Linear extends Module {
    readonly inFeatures: number;
    readonly outFeatures: number;
    readonly weight: Parameter;
    readonly bias: Parameter | undefined;
    constructor(inFeatures: number, outFeatures: number, bias: boolean = true, device?: Deviceish, dtype?: Dtype) {
        super();
        this.inFeatures = inFeatures;
        this.outFeatures = outFeatures;
        this.weight = new Parameter(empty([outFeatures, inFeatures], dtype, device));
        if (bias) {
            this.bias = new Parameter(empty([outFeatures], dtype, device));
        }
        else {
            this.registerBuffer("bias", null);
        }
        this.resetParameters();
    }
    private resetParameters(): void {
        kaimingUniform_(this.weight, Math.sqrt(5));
        if (this.bias) {
            const [fanIn, fanOut] = calculateFanInAndFanOut(this.weight);
            const bound = fanIn > 0 ? 1.0 / Math.sqrt(fanIn) : 0.0;
            uniform_(this.bias, -bound, bound);
        }
    }
    forward(input: Tensor): Tensor {
        return linear(input, this.weight, this.bias);
    }
}
