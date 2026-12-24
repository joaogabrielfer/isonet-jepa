"""Type-masked greedy and beam-search decoding for `ASTDecoder`."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

import torch
import torch.nn.functional as F

from model.architecture import ASTDecoder
from model.vocab import (
    ID_BOS,
    ID_EOS,
    ID_PAD,
    TypeMaskDecoder,
    parse_type_tokens,
)


@dataclass
class BeamState:
    score: float
    seq: List[int]
    masker: TypeMaskDecoder
    done: bool


@torch.no_grad()
def type_masked_beam_search(
    decoder: ASTDecoder,
    z: torch.Tensor,
    type_tokens_raw: List[int],
    beam_size: int = 8,
    max_steps: int = 72,
    max_expr_depth: int = 6,
    max_type_depth: int = 1,
    length_penalty: float = 0.0,
) -> List[Tuple[List[int], float]]:
    """Decode `beam_size` 100%-type-valid candidate AST token lists from a single latent `z`.

    Args:
        decoder: Frozen or trained `ASTDecoder`.
        z: Latent vector of shape `[d_model]` or `[1, d_model]`.
        type_tokens_raw: Unpadded prefix token IDs for the target `Type`.
        beam_size: Number of beams to maintain.
        max_steps: Hard upper limit on AST token count.
        max_expr_depth: Max depth budget for `TypeMaskDecoder`.
        max_type_depth: Max arrow depth for `App` arg types.
        length_penalty: Positive values reward shorter programs (useful for superoptimization!).

    Returns:
        Sorted list of `(ast_token_ids, score)` (highest score first), without BOS/EOS.
    """
    device = z.device
    if z.dim() == 1:
        z = z.unsqueeze(0)

    target_type = parse_type_tokens(type_tokens_raw)
    max_t = decoder.cfg.max_type_len
    t_pad = type_tokens_raw[:max_t] + [ID_PAD] * max(0, max_t - len(type_tokens_raw))
    type_tensor = torch.tensor([t_pad], dtype=torch.long, device=device)

    # Precompute cross-attention memory once for `z`
    memory_1, mem_pad_1 = decoder.build_memory(z, type_tensor)

    init_masker = TypeMaskDecoder(
        target_type, max_expr_depth=max_expr_depth, max_type_depth=max_type_depth
    )
    beams: List[BeamState] = [
        BeamState(score=0.0, seq=[ID_BOS], masker=init_masker, done=False)
    ]
    completed: List[Tuple[List[int], float]] = []

    for _step in range(max_steps + 1):
        active = [b for b in beams if not b.done]
        if not active:
            break

        # Batch forward pass over all active beams
        B = len(active)
        L = len(active[0].seq)
        dec_in = torch.tensor([b.seq for b in active], dtype=torch.long, device=device)
        mem = memory_1.expand(B, -1, -1)
        mem_pad = mem_pad_1.expand(B, -1)

        pos = torch.arange(L, device=device).unsqueeze(0)
        tgt = decoder.tok_emb(dec_in) + decoder.pos_emb(pos)
        causal_mask = torch.nn.Transformer.generate_square_subsequent_mask(L, device=device)
        h = decoder.decoder(
            tgt,
            mem,
            tgt_mask=causal_mask,
            memory_key_padding_mask=mem_pad,
        )
        logits = decoder.lm_head(decoder.out_norm(h[:, -1, :]))  # [B, VOCAB_SIZE]

        next_candidates: List[BeamState] = []
        for idx, b in enumerate(active):
            mask_list = b.masker.valid_mask()
            mask_t = torch.tensor(mask_list, dtype=torch.bool, device=device)
            masked_logits = logits[idx].masked_fill(~mask_t, float("-inf"))
            log_probs = F.log_softmax(masked_logits, dim=-1)

            k = min(beam_size, int(mask_t.sum().item()))
            top_vals, top_ids = torch.topk(log_probs, k=k)

            for val, tok_id in zip(top_vals.tolist(), top_ids.tolist()):
                if val == float("-inf"):
                    continue
                new_masker = b.masker.clone()
                new_masker.step(tok_id)
                new_score = b.score + val
                if tok_id == ID_EOS:
                    adj_score = new_score - length_penalty * len(new_masker.tokens)
                    completed.append((new_masker.tokens.copy(), adj_score))
                else:
                    next_candidates.append(
                        BeamState(
                            score=new_score,
                            seq=b.seq + [tok_id],
                            masker=new_masker,
                            done=False,
                        )
                    )

        next_candidates.sort(key=lambda s: s.score, reverse=True)
        beams = next_candidates[:beam_size]
        if len(completed) >= beam_size and (
            not beams or beams[0].score < min(c[1] for c in completed)
        ):
            break

    # Deduplicate while preserving highest score
    seen = {}
    for toks, sc in completed:
        key = tuple(toks)
        if key not in seen or sc > seen[key]:
            seen[key] = sc
    results = [(list(k), v) for k, v in seen.items()]
    results.sort(key=lambda x: x[1], reverse=True)
    return results
