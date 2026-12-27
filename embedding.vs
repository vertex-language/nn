package nn

import { Float, Tensor } from "tensor"

/// A row of the weight for each id: how a model turns tokens into vectors.
public struct Embedding {
    weight: Weight
}

implement Embedding {
    /// `weight` is `[vocabulary, dim]`.
    public func new(weight: Weight) -> Embedding {
        if weight.shape().rank() != 2 {
            panic("nn: an embedding weight is [vocabulary, dim], and got {}", weight.shape())
        }
        Embedding { weight }
    }

    public func load(w: &WeightLoader, vocabulary: uint, dim: uint) -> (Embedding, error<Error>) {
        Embedding { weight: w.weight("weight", &[vocabulary, dim])? }
    }

    public func weight(&self) -> &Weight {
        &self.weight
    }

    /// `[...ids, dim]`. Panics if an id is past the vocabulary.
    public func forward<T: Float>(&self, ids: &Tensor<uint32>) -> Tensor<T> {
        self.weight.take(ids)
    }

    /// Single-token lookup as `[1, 1, dim]` without host allocation or H2D copy.
    public func forwardOne<T: Float>(&self, id: uint32) -> Tensor<T> {
        self.weight.takeOne(id)
    }

    /// Graph-capturable single-token lookup reading `id = state[0]` on GPU.
    public func forwardIndirect<T: Float>(&self, state: &Tensor<uint32>) -> Tensor<T> {
        self.weight.takeIndirect(state)
    }

    /// Scores `x` against every row: the output layer of a model that shares
    /// its embedding instead of storing an `lm_head`.
    public func asLinear<T: Float>(&self, x: &Tensor<T>) -> Tensor<T> {
        self.weight.linear(x)
    }
}
