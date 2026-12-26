"""Phase 1: Fine-tune Cranelift-aligned `CostHead` + `LatentFlowHead` on frozen `jepa_v4.pt`.

Replaces Interaction Net step heuristics with REAL Cranelift 0.139 x86-64 compiled cost
metrics (`clif_cycles`, `clif_cells + clif_branches`, `native_bytes`) computed directly by
`target/release/verifier`'s embedded Cranelift 0.139 backend (`opt_level=speed`, `--trap-overflow`).

Trains on:
  1. All tokenized real Milo regions (`data/milo_programs_v4.json`)
  2. All Z3-proven real Milo + LLVM pairs (`superopt:superopt/data/pairs_v4.json.gz`, both unbounded & bounded)
  3. Diverse synthetic Milo-Core v4 tuples from `data/dataset_v4_2m.parquet` (leak-free train/val split)

Key alignment losses:
  - `clif_cost_head`: Smooth-L1 regression on `[log1p(clif_cycles), log1p(clif_cells + clif_branches), log1p(native_bytes)]`
    PLUS pairwise ranking loss so the head strictly separates real Cranelift wins (`word.ctz64`) from
    Cranelift no-ops (`x % 4 == 0` vs `x & 3 == 0`).
  - `clif_flow_head`: Conditional Flow Matching ODE trained ONLY on pairs that genuinely reduce
    real Cranelift cost `(clif_cycles + 2*clif_branches, clif_cells, native_bytes)`.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import subprocess
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from model.architecture import (
    ASTJepaBackbone,
    CostHead,
    LatentFlowHead,
    ModelConfig,
    count_parameters,
)
from model.dataset import ASTJepaDataset
from model.verifier_client import VerifierClient
from model.vocab import ID_BOS, ID_EOS, ID_PAD, compute_tree_positions_np


def _cost_vec(c: Dict[str, int]) -> List[float]:
    return [
        float(np.log1p(int(c["clif_cycles"]))),
        float(np.log1p(int(c["clif_cells"]) + int(c["clif_branches"]))),
        float(np.log1p(int(c["native_bytes"]))),
    ]


def _clif_score(c: Dict[str, int]) -> Tuple[int, int, int, int]:
    cyc = int(c["clif_cycles"])
    br = int(c["clif_branches"])
    cells = int(c["clif_cells"])
    nb = int(c["native_bytes"])
    return (cyc + 2 * br, cells, cyc, nb)


def _encode_token_list(
    backbone: ASTJepaBackbone,
    tok_lists: List[List[int]],
    device: torch.device,
    max_len: int = 128,
    batch_size: int = 256,
    enc_loops: int = 4,
) -> torch.Tensor:
    n = len(tok_lists)
    arr = np.full((n, max_len), ID_PAD, dtype=np.int64)
    for i, toks in enumerate(tok_lists):
        m = min(len(toks), max_len - 2)
        arr[i, 0] = ID_BOS
        arr[i, 1 : 1 + m] = toks[:m]
        arr[i, 1 + m] = ID_EOS

    use_tree = backbone.cfg.tree_pos or backbone.cfg.hier_pool
    depths_np = slots_np = None
    if use_tree:
        depths_np, slots_np = compute_tree_positions_np(arr)

    amp_dtype = (
        torch.bfloat16
        if device.type == "cuda" and torch.cuda.is_bf16_supported()
        else torch.float16
    )
    outs = []
    backbone.eval()
    with torch.no_grad():
        for s in range(0, n, batch_size):
            e = min(n, s + batch_size)
            batch_np = arr[s:e]
            non_pad = (batch_np != ID_PAD).any(axis=0)
            L_trim = max(int(np.where(non_pad)[0][-1]) + 1, 2) if non_pad.any() else 2
            toks_t = torch.from_numpy(batch_np[:, :L_trim]).to(device)
            td = (
                torch.from_numpy(depths_np[s:e, :L_trim].astype(np.int64)).to(device)
                if depths_np is not None
                else None
            )
            ts = (
                torch.from_numpy(slots_np[s:e, :L_trim].astype(np.int64)).to(device)
                if slots_np is not None
                else None
            )
            with torch.amp.autocast(
                device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")
            ):
                z = backbone.encode(
                    toks_t,
                    num_loops=enc_loops,
                    dynamic_halt=False,
                    tree_depths=td,
                    tree_slots=ts,
                ).float()
            outs.append(z.cpu())
    return torch.cat(outs, dim=0)


def _label_clif_batch(
    verifier: VerifierClient, tok_lists: List[List[int]], chunk: int = 512
) -> List[Optional[Dict[str, int]]]:
    out: List[Optional[Dict[str, int]]] = []
    for s in range(0, len(tok_lists), chunk):
        out.extend(verifier.clif_cost_batch(tok_lists[s : s + chunk], trap_overflow=True))
    return out


def _stable_is_val(toks: List[int]) -> bool:
    h = hashlib.blake2b(bytes(t & 0xFF for t in toks), digest_size=4).digest()
    return (int.from_bytes(h, "little") % 20) == 0


def load_real_milo_pairs(milo_repo: str) -> List[Tuple[List[int], List[int]]]:
    raw = subprocess.check_output(
        ["git", "-C", milo_repo, "show", "superopt:superopt/data/pairs_v4.json.gz"]
    )
    pairs_json = json.loads(gzip.decompress(raw))
    pairs: List[Tuple[List[int], List[int]]] = []
    seen = set()
    for p in pairs_json:
        if not p.get("proven"):
            continue
        b = p.get("before") or (p.get("bounded") or {}).get("before")
        a = p.get("after") or (p.get("bounded") or {}).get("after")
        if b and a and b != a and len(b) <= 126 and len(a) <= 126:
            key = (tuple(b), tuple(a))
            if key not in seen:
                seen.add(key)
                pairs.append(([int(t) for t in b], [int(t) for t in a]))
    return pairs


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune Cranelift-aligned CostHead + LatentFlowHead")
    parser.add_argument("--jepa-ckpt", type=str, default="checkpoints/v4/jepa_v4.pt")
    parser.add_argument("--dec-ckpt", type=str, default="checkpoints/v4/decoder_v4.pt")
    parser.add_argument("--data", type=str, default="data/dataset_v4_2m.parquet")
    parser.add_argument("--programs-json", type=str, default="data/milo_programs_v4.json")
    parser.add_argument("--milo-repo", type=str, default="/home/joaogabriel/personal/programming/projects/milo")
    parser.add_argument("--out", type=str, default="checkpoints/v4/clif_heads_v4.pt")
    parser.add_argument("--synth-train-limit", type=int, default=45000)
    parser.add_argument("--synth-val-limit", type=int, default=4000)
    parser.add_argument("--real-repeat", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=18)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1.5e-3)
    parser.add_argument("--enc-loops", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    t0 = time.perf_counter()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    jepa_ckpt = torch.load(args.jepa_ckpt, map_location=device, weights_only=False)
    dec_ckpt = torch.load(args.dec_ckpt, map_location=device, weights_only=False)
    enc_cfg = ModelConfig.from_dict(jepa_ckpt["cfg"])
    backbone = ASTJepaBackbone(enc_cfg).to(device)
    backbone.load_state_dict(jepa_ckpt["state_dict"])
    for p in backbone.parameters():
        p.requires_grad_(False)
    backbone.eval()

    print("[clif-heads] Loading synthetic v4 train/val + real Milo regions & LLVM pairs...", flush=True)
    ds_tr = ASTJepaDataset(args.data, split="train", max_ast_len=128, limit=args.synth_train_limit, keep_raw=True)
    ds_va = ASTJepaDataset(args.data, split="val", max_ast_len=128, limit=args.synth_val_limit, keep_raw=True)

    # Deduplicated pool of ASTs to compile ONCE through Cranelift 0.139 & encode ONCE through JEPA
    ast_to_id: Dict[Tuple[int, ...], int] = {}
    unique_asts: List[List[int]] = []

    def intern(toks: List[int]) -> int:
        k = tuple(toks)
        idx = ast_to_id.get(k)
        if idx is None:
            idx = len(unique_asts)
            ast_to_id[k] = idx
            unique_asts.append(toks)
        return idx

    tr_pairs: List[Tuple[int, int, int]] = []  # (src_id, dst_id, weight)
    va_pairs: List[Tuple[int, int, int]] = []
    tr_singles: List[int] = []
    va_singles: List[int] = []

    for i in range(len(ds_tr)):
        ia = intern(ds_tr.anchor_tokens_raw[i])
        ib = intern(ds_tr.best_tokens_raw[i])
        tr_singles.extend([ia, ib])
        if ia != ib:
            tr_pairs.append((ia, ib, 1))
    for i in range(len(ds_va)):
        ia = intern(ds_va.anchor_tokens_raw[i])
        ib = intern(ds_va.best_tokens_raw[i])
        va_singles.extend([ia, ib])
        if ia != ib:
            va_pairs.append((ia, ib, 1))

    # Real Milo programs_v4.json regions
    if Path(args.programs_json).exists():
        progs_raw = json.loads(Path(args.programs_json).read_text())
        real_singles = 0
        for r in progs_raw:
            toks = r.get("core_tokens")
            if not toks or len(toks) > 126:
                continue
            toks_i = [int(t) for t in toks]
            idx = intern(toks_i)
            if _stable_is_val(toks_i):
                va_singles.append(idx)
            else:
                tr_singles.extend([idx] * args.real_repeat)
            real_singles += 1
        print(f"  + {real_singles:,} real Milo regions from {args.programs_json}", flush=True)

    # Real Milo + LLVM Z3-proven pairs (high-value Cranelift delta supervision!)
    real_pairs = load_real_milo_pairs(args.milo_repo)
    for b_toks, a_toks in real_pairs:
        ib = intern(b_toks)
        ia = intern(a_toks)
        if _stable_is_val(b_toks):
            va_singles.extend([ib, ia])
            va_pairs.append((ib, ia, 1))
        else:
            tr_singles.extend([ib, ia] * args.real_repeat)
            tr_pairs.append((ib, ia, args.real_repeat))
    print(f"  + {len(real_pairs):,} Z3-proven real Milo+LLVM pairs | total unique ASTs={len(unique_asts):,}", flush=True)

    # Label ALL unique ASTs with EXACT Cranelift 0.139 cost via Rust verifier
    t_clif = time.perf_counter()
    with VerifierClient() as verifier:
        clif_costs = _label_clif_batch(verifier, unique_asts, chunk=512)
    valid_mask = [c is not None for c in clif_costs]
    print(
        f"[clif-heads] Compiled {sum(valid_mask):,}/{len(unique_asts):,} unique ASTs via Cranelift 0.139 "
        f"in {time.perf_counter() - t_clif:.1f}s",
        flush=True,
    )

    # Encode all unique ASTs ONCE through frozen jepa_v4 backbone
    t_enc = time.perf_counter()
    z_table = _encode_token_list(backbone, unique_asts, device=device, enc_loops=args.enc_loops)
    c_table = torch.zeros((len(unique_asts), 3), dtype=torch.float32)
    s_table = np.zeros((len(unique_asts),), dtype=np.float32)  # clif_cycles + 2*branches
    for i, c in enumerate(clif_costs):
        if c is not None:
            c_table[i] = torch.tensor(_cost_vec(c), dtype=torch.float32)
            s_table[i] = float(int(c["clif_cycles"]) + 2 * int(c["clif_branches"]))
    print(f"[clif-heads] Encoded {len(unique_asts):,} ASTs on {device} in {time.perf_counter() - t_enc:.1f}s", flush=True)

    # Build clean training tensors for CostHead (regression + pairwise ranking) and FlowHead (strict Cranelift wins)
    tr_s_idx = torch.tensor([i for i in tr_singles if valid_mask[i]], dtype=torch.long)
    va_s_idx = torch.tensor([i for i in va_singles if valid_mask[i]], dtype=torch.long)

    def split_pairs(plist: List[Tuple[int, int, int]]):
        rank_a, rank_b, rank_sign = [], [], []
        flow_src, flow_dst = [], []
        noops = 0
        wins = 0
        for u, v, w in plist:
            if not (valid_mask[u] and valid_mask[v]):
                continue
            cu, cv = clif_costs[u], clif_costs[v]
            assert cu is not None and cv is not None
            su, sv = _clif_score(cu), _clif_score(cv)
            if sv < su:
                wins += 1
                for _ in range(w):
                    rank_a.append(u)
                    rank_b.append(v)
                    rank_sign.append(1.0)  # u worse than v
                    flow_src.append(u)
                    flow_dst.append(v)
            elif su < sv:
                wins += 1
                for _ in range(w):
                    rank_a.append(v)
                    rank_b.append(u)
                    rank_sign.append(1.0)  # v worse than u
                    flow_src.append(v)
                    flow_dst.append(u)
            else:
                noops += 1
                for _ in range(w):
                    rank_a.append(u)
                    rank_b.append(v)
                    rank_sign.append(0.0)  # Cranelift tie / no-op!
        return (
            torch.tensor(rank_a, dtype=torch.long),
            torch.tensor(rank_b, dtype=torch.long),
            torch.tensor(rank_sign, dtype=torch.float32),
            torch.tensor(flow_src, dtype=torch.long),
            torch.tensor(flow_dst, dtype=torch.long),
            wins,
            noops,
        )

    tr_ra, tr_rb, tr_rs, tr_fs, tr_fd, tr_wins, tr_noops = split_pairs(tr_pairs)
    va_ra, va_rb, va_rs, va_fs, va_fd, va_wins, va_noops = split_pairs(va_pairs)
    print(
        f"[clif-heads] Train: {len(tr_s_idx):,} singles, {tr_wins:,} true Cranelift wins, {tr_noops:,} Cranelift no-ops | "
        f"Val: {len(va_s_idx):,} singles, {va_wins:,} wins, {va_noops:,} no-ops",
        flush=True,
    )

    z_table_gpu = z_table.to(device)
    c_table_gpu = c_table.to(device)

    clif_cost_head = CostHead(enc_cfg.d_model, hidden=enc_cfg.d_model, cost_dims=3).to(device)
    clif_flow_head = LatentFlowHead(enc_cfg.d_model, hidden=enc_cfg.d_model * 2, cost_dims=3).to(device)
    # Warm-start FlowHead from 1.92M-trained v4 flow head for fast convergence!
    if "flow_head_state_dict" in dec_ckpt:
        clif_flow_head.load_state_dict(dec_ckpt["flow_head_state_dict"])

    print(
        f"[clif-heads] Params: clif_cost_head={count_parameters(clif_cost_head):,}, "
        f"clif_flow_head={count_parameters(clif_flow_head):,}",
        flush=True,
    )

    opt = torch.optim.AdamW(
        list(clif_cost_head.parameters()) + list(clif_flow_head.parameters()),
        lr=args.lr,
        weight_decay=1e-2,
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)

    best_val = float("inf")
    best_state = None
    history = []

    def scalar_pred(z: torch.Tensor) -> torch.Tensor:
        out = clif_cost_head(z)
        return out[..., 0] + 0.50 * out[..., 1] + 0.20 * out[..., 2]

    for ep in range(1, args.epochs + 1):
        clif_cost_head.train()
        clif_flow_head.train()

        perm_s = tr_s_idx[torch.randperm(len(tr_s_idx))]
        perm_r = torch.randperm(len(tr_ra))
        perm_f = torch.randperm(len(tr_fs))
        steps = max(len(perm_s) // args.batch_size, 1)

        tr_reg_sum = tr_rank_sum = tr_flow_sum = 0.0
        for st in range(steps):
            bs = args.batch_size
            idx_s = perm_s[(st * bs) % len(perm_s) : ((st * bs) % len(perm_s)) + bs]
            if len(idx_s) < 16:
                continue
            r_start = (st * bs) % max(len(perm_r) - bs, 1)
            idx_r = perm_r[r_start : r_start + bs]
            f_start = (st * bs) % max(len(perm_f) - bs, 1)
            idx_f = perm_f[f_start : f_start + bs]

            opt.zero_grad(set_to_none=True)

            # 1. Exact Cranelift cost regression
            z_s = z_table_gpu[idx_s]
            c_s = c_table_gpu[idx_s]
            c_pred = clif_cost_head(z_s)
            reg_loss = F.smooth_l1_loss(c_pred, c_s, beta=0.2)

            # 2. Pairwise Cranelift ranking loss (separates real wins from no-ops!)
            ra = tr_ra[idx_r]
            rb = tr_rb[idx_r]
            rs = tr_rs[idx_r].to(device)
            pa = scalar_pred(z_table_gpu[ra])
            pb = scalar_pred(z_table_gpu[rb])
            # When rs == 1 (a worse than b), enforce pa >= pb + margin; when rs == 0 (no-op), enforce |pa - pb| small
            win_mask = rs > 0.5
            tie_mask = ~win_mask
            rank_loss = torch.tensor(0.0, device=device)
            if win_mask.any():
                rank_loss = rank_loss + F.relu(0.15 - (pa[win_mask] - pb[win_mask])).mean()
            if tie_mask.any():
                rank_loss = rank_loss + 0.5 * F.smooth_l1_loss(pa[tie_mask], pb[tie_mask], beta=0.1)

            # 3. Cranelift-aligned Conditional Flow Matching (strict real wins only!)
            fs = tr_fs[idx_f]
            fd = tr_fd[idx_f]
            z_src = z_table_gpu[fs]
            z_tgt = z_table_gpu[fd]
            c_tgt = c_table_gpu[fd]
            z_0 = z_src + 0.08 * torch.randn_like(z_src)
            t = torch.rand((z_src.shape[0],), device=device)
            z_t = (1.0 - t.unsqueeze(-1)) * z_0 + t.unsqueeze(-1) * z_tgt
            v_pred = clif_flow_head(z_t, t, z_src, c_tgt)
            flow_loss = F.mse_loss(v_pred, z_tgt - z_0)

            loss = reg_loss + 0.8 * rank_loss + flow_loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                list(clif_cost_head.parameters()) + list(clif_flow_head.parameters()), 1.0
            )
            opt.step()

            tr_reg_sum += reg_loss.item()
            tr_rank_sum += rank_loss.item()
            tr_flow_sum += flow_loss.item()
        sched.step()

        # Validation
        clif_cost_head.eval()
        clif_flow_head.eval()
        with torch.no_grad():
            vc_pred = clif_cost_head(z_table_gpu[va_s_idx])
            vc_true = c_table_gpu[va_s_idx]
            val_reg = F.smooth_l1_loss(vc_pred, vc_true, beta=0.2).item()
            mae_cyc = (vc_pred[:, 0] - vc_true[:, 0]).abs().mean().item()
            mae_cb = (vc_pred[:, 1] - vc_true[:, 1]).abs().mean().item()
            mae_nb = (vc_pred[:, 2] - vc_true[:, 2]).abs().mean().item()

            # Pairwise ranking accuracy on real unseen Cranelift wins!
            vpa = scalar_pred(z_table_gpu[va_ra])
            vpb = scalar_pred(z_table_gpu[va_rb])
            vwin = va_rs.to(device) > 0.5
            pair_acc = (vpa[vwin] > vpb[vwin]).float().mean().item() if vwin.any() else 0.0

            # Flow ODE transport on unseen Cranelift wins
            zf_src = z_table_gpu[va_fs]
            zf_tgt = z_table_gpu[va_fd]
            cf_tgt = c_table_gpu[va_fd]
            z_cur = zf_src.clone()
            for s in range(6):
                tv = torch.full((z_cur.shape[0],), (s + 0.5) / 6.0, device=device)
                z_cur = z_cur + (1.0 / 6.0) * clif_flow_head(z_cur, tv, zf_src, cf_tgt)
            cos_before = F.cosine_similarity(zf_src, zf_tgt, dim=-1).mean().item()
            cos_after = F.cosine_similarity(z_cur, zf_tgt, dim=-1).mean().item()
            val_flow_mse = F.mse_loss(z_cur, zf_tgt).item()

        val_score = val_reg + 0.5 * val_flow_mse
        row = {
            "epoch": ep,
            "tr_reg": round(tr_reg_sum / steps, 4),
            "tr_rank": round(tr_rank_sum / steps, 4),
            "tr_flow": round(tr_flow_sum / steps, 4),
            "val_reg": round(val_reg, 4),
            "val_mae": [round(mae_cyc, 3), round(mae_cb, 3), round(mae_nb, 3)],
            "val_pair_acc": round(pair_acc, 4),
            "val_flow_cos": [round(cos_before, 4), round(cos_after, 4)],
        }
        history.append(row)
        if ep in (1, 3, 6, 10, 14, args.epochs) or val_score < best_val:
            print(
                f"  [ep {ep:2d}/{args.epochs}] tr(reg={row['tr_reg']:.4f}, rank={row['tr_rank']:.4f}, flow={row['tr_flow']:.4f}) | "
                f"val(reg={val_reg:.4f}, mae={row['val_mae']}, pair_acc={100*pair_acc:.1f}%, "
                f"flow_cos={cos_before:.3f}->{cos_after:.3f})",
                flush=True,
            )
        if val_score < best_val:
            best_val = val_score
            best_state = {
                "cfg": jepa_ckpt["cfg"],
                "clif_cost_head_state_dict": {k: v.cpu() for k, v in clif_cost_head.state_dict().items()},
                "clif_flow_head_state_dict": {k: v.cpu() for k, v in clif_flow_head.state_dict().items()},
                "cost_axes": ["log1p(clif_cycles)", "log1p(clif_cells+clif_branches)", "log1p(native_bytes)"],
                "val_metrics": row,
                "history": history,
            }

    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    torch.save(best_state, out_p)
    print(
        f"[clif-heads] Saved best Cranelift-aligned heads -> {out_p} "
        f"(total time={time.perf_counter() - t0:.1f}s)",
        flush=True,
    )


if __name__ == "__main__":
    main()
