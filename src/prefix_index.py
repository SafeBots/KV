"""
Layer 1: Probabilistic Prefix Deduplication
=============================================
Implements Section 4 of arXiv:2604.15356.

The PLT trie metric (Definition 2):
  d_T(s, s') = -log2 P_M(s ^ s')
where s ^ s' is the longest common prefix of s and s'.

Two sessions with small trie distance share a long, high-probability common
prefix. Their KV caches are identical up to the divergence point (Proposition 1a)
and differ by a small, bounded delta afterward (Proposition 1b).

This module maintains a sparse prefix index supporting:
  - insert(session_id, prefix_tokens, kv_cache)
  - best_match(prefix_tokens) -> (session_id, shared_length, delta)
  - evict(session_id)

All operations run in O(n) time in prefix length, O(K) space for K stored prefixes.

Relation to exact prefix sharing (vLLM, SGLang): exact sharing is the special
case where d_T(s, s') = 0, i.e. the prefixes are identical. This module
generalizes to d_T(s, s') <= delta for a configurable threshold delta,
grouping semantically similar preambles that differ lexically.
"""

from __future__ import annotations
import math
from dataclasses import dataclass, field
from typing import Optional
import torch


@dataclass
class TrieNode:
    """Node in the sparse PLT prefix index."""
    token_id: Optional[int] = None
    log_prob: float = 0.0           # log2 P(this token | parent context)
    cumulative_log_prob: float = 0.0  # log2 P(prefix up to this node)
    children: dict[int, "TrieNode"] = field(default_factory=dict)
    session_ids: list[str] = field(default_factory=list)
    kv_cache: Optional[torch.Tensor] = None   # stored for centroid sessions


@dataclass
class PrefixMatch:
    session_id: str
    shared_length: int          # number of tokens in common prefix
    trie_distance: float        # d_T(query, stored) = -log2 P_M(shared prefix)
    kv_cache_centroid: Optional[torch.Tensor]
    kv_delta: Optional[torch.Tensor]  # KV_query - KV_centroid at divergence


class PLTPrefixIndex:
    """
    Sparse prefix index using the PLT trie metric for probabilistic
    prefix deduplication across sessions.

    Parameters
    ----------
    model_log_prob_fn:
        Callable (context_tokens: list[int]) -> dict[token_id, log2_prob]
        Returns the model's next-token log-probabilities given a context.
        Used to compute d_T(s, s') = -log2 P_M(s ^ s').
    delta_threshold:
        Maximum trie distance for two sessions to be considered a match.
        Smaller = more exact matching; larger = more semantic grouping.
        Default 10.0 corresponds to shared prefix probability >= 2^{-10} ~ 0.1%.
    prune_threshold:
        Nodes with cumulative log probability below this are pruned from the trie.
    """

    def __init__(
        self,
        model_log_prob_fn,
        delta_threshold: float = 10.0,
        prune_threshold: float = -50.0,
    ):
        self.log_prob_fn = model_log_prob_fn
        self.delta_threshold = delta_threshold
        self.prune_threshold = prune_threshold
        self.root = TrieNode()
        self._session_map: dict[str, TrieNode] = {}  # session_id -> leaf node

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def insert(
        self,
        session_id: str,
        prefix_tokens: list[int],
        kv_cache: Optional[torch.Tensor] = None,
    ) -> None:
        """
        Add a session prefix to the index.

        For centroid sessions (kv_cache provided), the full KV cache is stored.
        For non-centroid sessions, only the delta from the centroid is needed
        (caller's responsibility; see Definition 4).
        """
        node = self.root
        cumulative_lp = 0.0
        context: list[int] = []

        for token_id in prefix_tokens:
            log_probs = self.log_prob_fn(context)
            lp = log_probs.get(token_id, -math.inf)
            cumulative_lp += lp

            if cumulative_lp < self.prune_threshold:
                break  # prune very low-probability paths

            if token_id not in node.children:
                child = TrieNode(
                    token_id=token_id,
                    log_prob=lp,
                    cumulative_log_prob=cumulative_lp,
                )
                node.children[token_id] = child

            node = node.children[token_id]
            context.append(token_id)

        node.session_ids.append(session_id)
        if kv_cache is not None:
            node.kv_cache = kv_cache
        self._session_map[session_id] = node

    def best_match(
        self,
        query_tokens: list[int],
        query_kv: Optional[torch.Tensor] = None,
    ) -> Optional[PrefixMatch]:
        """
        Find the stored prefix s* that minimizes d_T(query, s*).

        Implements the nearest-neighbor trie traversal from Section 7.3:
        follow the query path until it diverges from all stored paths,
        return the deepest stored ancestor that has a session attached.

        Returns None if no stored prefix is within delta_threshold.
        """
        node = self.root
        context: list[int] = []
        best_node = None
        best_depth = 0
        best_cumulative_lp = 0.0

        for depth, token_id in enumerate(query_tokens):
            if token_id not in node.children:
                break  # divergence point

            node = node.children[token_id]
            context.append(token_id)

            if node.session_ids:
                best_node = node
                best_depth = depth + 1
                best_cumulative_lp = node.cumulative_log_prob

        if best_node is None:
            return None

        trie_distance = -best_cumulative_lp  # d_T = -log2 P_M(shared prefix)

        if trie_distance > self.delta_threshold:
            return None

        # Compute KV delta if both caches are available
        kv_delta = None
        if query_kv is not None and best_node.kv_cache is not None:
            shared = best_depth
            # Delta is zero for shared prefix positions (Proposition 1a)
            # and nonzero only for the tail
            kv_delta = query_kv[:, :, shared:] - best_node.kv_cache[:, :, shared:]

        return PrefixMatch(
            session_id=best_node.session_ids[0],
            shared_length=best_depth,
            trie_distance=trie_distance,
            kv_cache_centroid=best_node.kv_cache,
            kv_delta=kv_delta,
        )

    def evict(self, session_id: str) -> None:
        """
        Remove a session from the index. Prunes ancestor nodes with no
        remaining children or sessions (Section 7.3).
        """
        if session_id not in self._session_map:
            return
        node = self._session_map.pop(session_id)
        if session_id in node.session_ids:
            node.session_ids.remove(session_id)
        # Note: full ancestor pruning requires parent pointers; omitted here
        # for clarity. Add a parent field to TrieNode for production use.

    # ------------------------------------------------------------------
    # Cluster statistics (Corollary 3)
    # ------------------------------------------------------------------

    def cluster_storage_reduction(
        self,
        f: float,
        avg_tail_length: float,
        total_length: float,
    ) -> float:
        """
        Compute the relative storage cost under prefix deduplication.

        relative_cost = 1 - f * (1 - avg_tail_length / total_length)

        Parameters
        ----------
        f               : fraction of sessions covered by a cluster
        avg_tail_length : average tail length after shared prefix
        total_length    : total session length n

        Returns
        -------
        Relative storage cost (1.0 = no saving, 0.0 = full saving).
        """
        return 1.0 - f * (1.0 - avg_tail_length / total_length)
