"""A one-block cross-encoder with explicit numpy forward and backward passes.

The model reads a packed ``[CLS] query [SEP] document [SEP]`` sequence and
scores the pair with one scalar.  The joint mean-pooled head gives the query
and document tokens full attention over the join.  Because this toy has no
pretrained checkpoint, the head also keeps a learned cosine over mean token
embeddings as a lexical prior; both terms are recomputed for every pair, so
there is no independently cached document encoding.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from .tokenization import PAD_ID, SEP_ID, PackedPair, tokenize_pair

FloatArray = npt.NDArray[np.float64]
IntArray = npt.NDArray[np.int64]
BoolArray = npt.NDArray[np.bool_]

_EPS = 1e-5
_GELU_C = math.sqrt(2.0 / math.pi)
_GELU_K = 0.044715
_NEGATIVE_INFINITY = -1e9


@dataclass(frozen=True, slots=True)
class ModelConfig:
    """Shape and initialization of the toy cross-encoder."""

    vocab_size: int = 1024
    max_length: int = 64
    d_model: int = 32
    n_heads: int = 4
    d_ff: int = 64
    seed: int = 66

    def __post_init__(self) -> None:
        if self.vocab_size <= 3:
            raise ValueError("vocab_size must be greater than 3")
        if self.max_length < 3:
            raise ValueError("max_length must be at least 3")
        if self.d_model < 1:
            raise ValueError("d_model must be positive")
        if self.n_heads < 1:
            raise ValueError("n_heads must be positive")
        if self.d_model % self.n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")
        if self.d_ff < 1:
            raise ValueError("d_ff must be positive")
        if self.seed < 0:
            raise ValueError("seed must be non-negative")


@dataclass(frozen=True, slots=True)
class ForwardCache:
    """Every intermediate needed by the manual backward pass."""

    ids: IntArray
    type_ids: IntArray
    mask: BoolArray
    lengths: FloatArray
    h0: FloatArray
    ln1: FloatArray
    ln1_xhat: FloatArray
    ln1_inv_std: FloatArray
    q: FloatArray
    k: FloatArray
    v: FloatArray
    probs: FloatArray
    ctx: FloatArray
    h1: FloatArray
    ln2: FloatArray
    ln2_xhat: FloatArray
    ln2_inv_std: FloatArray
    pre: FloatArray
    act: FloatArray
    tanh: FloatArray
    h2: FloatArray
    pooled: FloatArray
    query_mask: BoolArray
    document_mask: BoolArray
    query_lengths: FloatArray
    document_lengths: FloatArray
    query_pooled: FloatArray
    document_pooled: FloatArray
    query_embedding: FloatArray
    document_embedding: FloatArray
    cosine: FloatArray


def _layer_norm(
    x: FloatArray, gamma: FloatArray, beta: FloatArray
) -> tuple[FloatArray, FloatArray, FloatArray]:
    mean = x.mean(axis=-1, keepdims=True)
    variance = x.var(axis=-1, keepdims=True)
    inv_std = 1.0 / np.sqrt(variance + _EPS)
    x_hat = (x - mean) * inv_std
    return x_hat * gamma + beta, x_hat, inv_std


def _layer_norm_backward(
    dy: FloatArray,
    x_hat: FloatArray,
    inv_std: FloatArray,
    gamma: FloatArray,
) -> tuple[FloatArray, FloatArray, FloatArray]:
    d_gamma = (dy * x_hat).sum(axis=(0, 1))
    d_beta = dy.sum(axis=(0, 1))
    d_x_hat = dy * gamma
    d_x = inv_std * (
        d_x_hat
        - d_x_hat.mean(axis=-1, keepdims=True)
        - x_hat * (d_x_hat * x_hat).mean(axis=-1, keepdims=True)
    )
    return d_x, d_gamma, d_beta


def _gelu(x: FloatArray) -> tuple[FloatArray, FloatArray]:
    u = _GELU_C * (x + _GELU_K * x**3)
    tanh_u = np.tanh(u)
    return 0.5 * x * (1.0 + tanh_u), tanh_u


def _gelu_backward(dy: FloatArray, x: FloatArray, tanh_u: FloatArray) -> FloatArray:
    du = (
        0.5
        * x
        * (1.0 - tanh_u**2)
        * _GELU_C
        * (1.0 + 3.0 * _GELU_K * x**2)
    )
    return dy * (0.5 * (1.0 + tanh_u) + du)


class CrossEncoder:
    """A single transformer block that scores one packed query/document pair."""

    def __init__(self, config: ModelConfig | None = None) -> None:
        self.config = ModelConfig() if config is None else config
        config = self.config
        rng = np.random.default_rng(config.seed)
        d_model = config.d_model
        d_ff = config.d_ff
        matrix_std = 1.0 / math.sqrt(d_model)
        ffn_std = 1.0 / math.sqrt(d_ff)

        embedding = rng.normal(0.0, 0.05, (config.vocab_size, d_model))
        embedding[PAD_ID] = 0.0
        self.params: dict[str, FloatArray] = {
            "E": embedding,
            "pos": rng.normal(0.0, 0.01, (config.max_length, d_model)),
            "typ": rng.normal(0.0, 0.01, (2, d_model)),
            "ln1_gamma": np.ones(d_model, dtype=np.float64),
            "ln1_beta": np.zeros(d_model, dtype=np.float64),
            "Wq": rng.normal(0.0, matrix_std, (d_model, d_model)),
            "Wk": rng.normal(0.0, matrix_std, (d_model, d_model)),
            "Wv": rng.normal(0.0, matrix_std, (d_model, d_model)),
            "Wo": rng.normal(0.0, matrix_std, (d_model, d_model)),
            "ln2_gamma": np.ones(d_model, dtype=np.float64),
            "ln2_beta": np.zeros(d_model, dtype=np.float64),
            "W1": rng.normal(0.0, matrix_std, (d_model, d_ff)),
            "b1": np.zeros(d_ff, dtype=np.float64),
            "W2": rng.normal(0.0, ffn_std, (d_ff, d_model)),
            "b2": np.zeros(d_model, dtype=np.float64),
            "head_w": np.zeros(d_model, dtype=np.float64),
            "head_q": np.zeros(d_model, dtype=np.float64),
            "head_d": np.zeros(d_model, dtype=np.float64),
            "head_prod": np.zeros(d_model, dtype=np.float64),
            # The toy model has no pretrained checkpoint.  A learned cosine
            # over mean token embeddings gives the head a lexical interaction
            # prior; the transformer terms start at zero and are trained on
            # top of it.
            "head_cos": np.ones((), dtype=np.float64),
            "head_b": np.zeros((), dtype=np.float64),
        }

    def parameter_count(self) -> int:
        return sum(int(array.size) for array in self.params.values())

    def _batch_encode(self, pairs: Sequence[PackedPair]) -> tuple[IntArray, IntArray]:
        if not pairs:
            raise ValueError("at least one pair is required")
        max_length = self.config.max_length
        lengths = [len(pair.ids) for pair in pairs]
        if any(length == 0 for length in lengths):
            raise ValueError("a pair must contain at least one id")
        if any(length > max_length for length in lengths):
            raise ValueError(
                f"pair length exceeds max_length={max_length}: {max(lengths)}"
            )
        batch = len(pairs)
        width = max(lengths)
        ids = np.zeros((batch, width), dtype=np.int64)
        type_ids = np.zeros((batch, width), dtype=np.int64)
        for row, pair in enumerate(pairs):
            if len(pair.ids) != len(pair.type_ids):
                raise ValueError("ids and type_ids must have the same length")
            length = len(pair.ids)
            ids[row, :length] = pair.ids
            type_ids[row, :length] = pair.type_ids
        return ids, type_ids

    def forward(
        self, ids: IntArray, type_ids: IntArray
    ) -> tuple[FloatArray, ForwardCache]:
        if ids.ndim != 2 or type_ids.ndim != 2:
            raise ValueError("ids and type_ids must be two-dimensional")
        if ids.shape != type_ids.shape:
            raise ValueError("ids and type_ids must have the same shape")
        batch, length = ids.shape
        if batch == 0:
            raise ValueError("batch must not be empty")
        if length > self.config.max_length:
            raise ValueError(
                f"sequence length exceeds max_length={self.config.max_length}"
            )
        if int(ids.min()) < 0 or int(ids.max()) >= self.config.vocab_size:
            raise ValueError("token id outside the embedding table")
        if int(type_ids.min()) < 0 or int(type_ids.max()) > 1:
            raise ValueError("type ids must be 0 or 1")

        params = self.params
        mask: BoolArray = ids != PAD_ID
        lengths = mask.sum(axis=1).astype(np.float64)
        if np.any(lengths == 0.0):
            raise ValueError("every sequence needs at least one non-pad token")

        h0 = params["E"][ids] + params["pos"][None, :length] + params["typ"][type_ids]
        h0 = h0 * mask[:, :, None]
        ln1, ln1_xhat, ln1_inv_std = _layer_norm(
            h0, params["ln1_gamma"], params["ln1_beta"]
        )

        d_model = self.config.d_model
        n_heads = self.config.n_heads
        head_dim = d_model // n_heads
        scale = 1.0 / math.sqrt(head_dim)
        q = (ln1 @ params["Wq"]).reshape(batch, length, n_heads, head_dim)
        k = (ln1 @ params["Wk"]).reshape(batch, length, n_heads, head_dim)
        v = (ln1 @ params["Wv"]).reshape(batch, length, n_heads, head_dim)
        q = q.transpose(0, 2, 1, 3)
        k = k.transpose(0, 2, 1, 3)
        v = v.transpose(0, 2, 1, 3)

        logits = (q @ k.swapaxes(-1, -2)) * scale
        logits = np.where(mask[:, None, None, :], logits, _NEGATIVE_INFINITY)
        logits = logits - logits.max(axis=-1, keepdims=True)
        exponentials = np.exp(logits)
        probs = exponentials / exponentials.sum(axis=-1, keepdims=True)

        ctx = (probs @ v).transpose(0, 2, 1, 3).reshape(batch, length, d_model)
        attn = ctx @ params["Wo"]
        h1 = h0 + attn

        ln2, ln2_xhat, ln2_inv_std = _layer_norm(
            h1, params["ln2_gamma"], params["ln2_beta"]
        )
        pre = ln2 @ params["W1"] + params["b1"]
        act, tanh_u = _gelu(pre)
        ffn = act @ params["W2"] + params["b2"]
        h2 = h1 + ffn

        pooled = (h2 * mask[:, :, None]).sum(axis=1) / lengths[:, None]
        # Pool content tokens only: the shared CLS/SEP embeddings would
        # otherwise add the same direction to every pair and dull the score.
        content_mask = mask & (ids > SEP_ID)
        query_mask = content_mask & (type_ids == 0)
        document_mask = content_mask & (type_ids == 1)
        query_lengths = query_mask.sum(axis=1).astype(np.float64)
        document_lengths = document_mask.sum(axis=1).astype(np.float64)
        if np.any(query_lengths == 0.0) or np.any(document_lengths == 0.0):
            raise ValueError("every pair needs both query and document content tokens")
        query_pooled = (
            (h2 * query_mask[:, :, None]).sum(axis=1) / query_lengths[:, None]
        )
        document_pooled = (
            (h2 * document_mask[:, :, None]).sum(axis=1) / document_lengths[:, None]
        )
        token_embeddings = params["E"][ids]
        query_embedding = (
            (token_embeddings * query_mask[:, :, None]).sum(axis=1)
            / query_lengths[:, None]
        )
        document_embedding = (
            (token_embeddings * document_mask[:, :, None]).sum(axis=1)
            / document_lengths[:, None]
        )
        embedding_norms = (
            np.linalg.norm(query_embedding, axis=1)
            * np.linalg.norm(document_embedding, axis=1)
        )
        cosine = (
            (query_embedding * document_embedding).sum(axis=1)
            / np.maximum(embedding_norms, 1e-12)
        )
        scores = (
            pooled @ params["head_w"]
            + query_pooled @ params["head_q"]
            + document_pooled @ params["head_d"]
            + (query_pooled * document_pooled) @ params["head_prod"]
            + cosine * params["head_cos"]
            + params["head_b"]
        )

        cache = ForwardCache(
            ids=ids,
            type_ids=type_ids,
            mask=mask,
            lengths=lengths,
            h0=h0,
            ln1=ln1,
            ln1_xhat=ln1_xhat,
            ln1_inv_std=ln1_inv_std,
            q=q,
            k=k,
            v=v,
            probs=probs,
            ctx=ctx,
            h1=h1,
            ln2=ln2,
            ln2_xhat=ln2_xhat,
            ln2_inv_std=ln2_inv_std,
            pre=pre,
            act=act,
            tanh=tanh_u,
            h2=h2,
            pooled=pooled,
            query_mask=query_mask,
            document_mask=document_mask,
            query_lengths=query_lengths,
            document_lengths=document_lengths,
            query_pooled=query_pooled,
            document_pooled=document_pooled,
            query_embedding=query_embedding,
            document_embedding=document_embedding,
            cosine=cosine,
        )
        return scores, cache

    def backward(
        self, cache: ForwardCache, d_scores: FloatArray
    ) -> dict[str, FloatArray]:
        params = self.params
        gradients = {name: np.zeros_like(value) for name, value in params.items()}
        mask = cache.mask
        lengths = cache.lengths
        batch, length = cache.ids.shape
        d_model = self.config.d_model
        n_heads = self.config.n_heads
        head_dim = d_model // n_heads
        scale = 1.0 / math.sqrt(head_dim)

        if d_scores.shape != (batch,):
            raise ValueError("d_scores must have shape (batch,)")

        gradients["head_w"] = cache.pooled.T @ d_scores
        gradients["head_q"] = cache.query_pooled.T @ d_scores
        gradients["head_d"] = cache.document_pooled.T @ d_scores
        gradients["head_prod"] = (
            cache.query_pooled * cache.document_pooled
        ).T @ d_scores
        gradients["head_cos"][...] = (d_scores * cache.cosine).sum()
        gradients["head_b"][...] = d_scores.sum()
        d_scores_2d = d_scores[:, None]
        query_norm = np.linalg.norm(cache.query_embedding, axis=1)
        document_norm = np.linalg.norm(cache.document_embedding, axis=1)
        query_hat = cache.query_embedding / np.maximum(query_norm[:, None], 1e-12)
        document_hat = cache.document_embedding / np.maximum(
            document_norm[:, None], 1e-12
        )
        d_cosine = d_scores * params["head_cos"]
        d_query_embedding = (
            d_cosine[:, None]
            * (document_hat - cache.cosine[:, None] * query_hat)
            / np.maximum(query_norm[:, None], 1e-12)
        )
        d_document_embedding = (
            d_cosine[:, None]
            * (query_hat - cache.cosine[:, None] * document_hat)
            / np.maximum(document_norm[:, None], 1e-12)
        )
        d_token_embeddings = (
            d_query_embedding[:, None, :]
            * cache.query_mask[:, :, None]
            / cache.query_lengths[:, None, None]
            + d_document_embedding[:, None, :]
            * cache.document_mask[:, :, None]
            / cache.document_lengths[:, None, None]
        )
        np.add.at(
            gradients["E"],
            cache.ids.reshape(-1),
            d_token_embeddings.reshape(batch * length, d_model),
        )
        d_pooled = d_scores_2d * params["head_w"][None, :]
        d_query_pooled = (
            d_scores_2d * params["head_q"][None, :]
            + d_scores_2d
            * params["head_prod"][None, :]
            * cache.document_pooled
        )
        d_document_pooled = (
            d_scores_2d * params["head_d"][None, :]
            + d_scores_2d
            * params["head_prod"][None, :]
            * cache.query_pooled
        )
        d_h2 = (
            d_pooled[:, None, :] * mask[:, :, None] / lengths[:, None, None]
            + d_query_pooled[:, None, :]
            * cache.query_mask[:, :, None]
            / cache.query_lengths[:, None, None]
            + d_document_pooled[:, None, :]
            * cache.document_mask[:, :, None]
            / cache.document_lengths[:, None, None]
        )

        d_h1 = d_h2.copy()
        d_ffn = d_h2
        gradients["b2"] = d_ffn.sum(axis=(0, 1))
        gradients["W2"] = (
            cache.act.reshape(batch * length, self.config.d_ff).T
            @ d_ffn.reshape(batch * length, d_model)
        )
        d_act = d_ffn @ params["W2"].T
        d_pre = _gelu_backward(d_act, cache.pre, cache.tanh)
        gradients["b1"] = d_pre.sum(axis=(0, 1))
        gradients["W1"] = (
            cache.ln2.reshape(batch * length, d_model).T
            @ d_pre.reshape(batch * length, self.config.d_ff)
        )
        d_ln2 = d_pre @ params["W1"].T
        d_h1_from_ln2, gradients["ln2_gamma"], gradients["ln2_beta"] = (
            _layer_norm_backward(
                d_ln2, cache.ln2_xhat, cache.ln2_inv_std, params["ln2_gamma"]
            )
        )
        d_h1 = d_h1 + d_h1_from_ln2

        d_h0 = d_h1.copy()
        d_attn = d_h1
        gradients["Wo"] = cache.ctx.reshape(batch * length, d_model).T @ d_attn.reshape(
            batch * length, d_model
        )
        d_ctx = (d_attn.reshape(batch * length, d_model) @ params["Wo"].T).reshape(
            batch, length, n_heads, head_dim
        ).transpose(0, 2, 1, 3)

        d_v = cache.probs.swapaxes(-1, -2) @ d_ctx
        d_probs = d_ctx @ cache.v.swapaxes(-1, -2)
        d_logits = cache.probs * (
            d_probs - (d_probs * cache.probs).sum(axis=-1, keepdims=True)
        )

        d_q = (d_logits @ cache.k) * scale
        d_k = (d_logits.swapaxes(-1, -2) @ cache.q) * scale
        d_q_flat = d_q.transpose(0, 2, 1, 3).reshape(batch * length, d_model)
        d_k_flat = d_k.transpose(0, 2, 1, 3).reshape(batch * length, d_model)
        d_v_flat = d_v.transpose(0, 2, 1, 3).reshape(batch * length, d_model)
        ln1_flat = cache.ln1.reshape(batch * length, d_model)

        gradients["Wq"] = ln1_flat.T @ d_q_flat
        gradients["Wk"] = ln1_flat.T @ d_k_flat
        gradients["Wv"] = ln1_flat.T @ d_v_flat
        d_ln1 = (
            d_q_flat @ params["Wq"].T
            + d_k_flat @ params["Wk"].T
            + d_v_flat @ params["Wv"].T
        ).reshape(batch, length, d_model)
        d_h0_from_ln1, gradients["ln1_gamma"], gradients["ln1_beta"] = (
            _layer_norm_backward(
                d_ln1, cache.ln1_xhat, cache.ln1_inv_std, params["ln1_gamma"]
            )
        )
        d_h0 = d_h0 + d_h0_from_ln1

        np.add.at(
            gradients["E"],
            cache.ids.reshape(-1),
            d_h0.reshape(batch * length, d_model),
        )
        gradients["pos"][:length] = d_h0.sum(axis=0)
        np.add.at(
            gradients["typ"],
            cache.type_ids.reshape(-1),
            d_h0.reshape(batch * length, d_model),
        )
        return gradients

    def predict(self, pairs: Sequence[PackedPair]) -> FloatArray:
        ids, type_ids = self._batch_encode(pairs)
        scores, _ = self.forward(ids, type_ids)
        return scores

    def score_pair(self, query: str, document: str) -> float:
        pair = tokenize_pair(
            query,
            document,
            vocab_size=self.config.vocab_size,
            max_length=self.config.max_length,
        )
        return float(self.predict([pair])[0])
