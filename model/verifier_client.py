"""Fast persistent RPC client for the Rust `verifier` binary + in-process 64-bit Z3 SMT checks."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

try:
    import z3
except ImportError:
    z3 = None


DEFAULT_VERIFIER_BIN = Path(__file__).resolve().parent.parent / "target" / "release" / "verifier"


class VerifierClient:
    """Maintains a persistent `target/release/verifier` subprocess over line-delimited JSON."""

    def __init__(self, binary_path: str | Path = DEFAULT_VERIFIER_BIN):
        self.binary_path = Path(binary_path)
        if not self.binary_path.exists():
            raise FileNotFoundError(
                f"Verifier binary not found at {self.binary_path}. "
                "Run `cargo build --release -p verifier` first."
            )
        self._proc = subprocess.Popen(
            [str(self.binary_path)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
        )

    def _rpc(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        assert self._proc.stdin is not None and self._proc.stdout is not None
        self._proc.stdin.write(json.dumps(payload) + "\n")
        self._proc.stdin.flush()
        line = self._proc.stdout.readline()
        if not line:
            err = self._proc.stderr.read() if self._proc.stderr else ""
            raise RuntimeError(f"Verifier process terminated unexpectedly: {err}")
        return json.loads(line)

    def verify(
        self,
        orig_tokens: List[int],
        cand_tokens: List[int],
        probes: int = 16,
        smt_prove: bool = True,
        smt_timeout_ms: int = 1000,
        trap_overflow: bool = False,
        param_bounds: Optional[List[Optional[Tuple[int, int]]]] = None,
        return_counterexample: bool = False,
    ) -> Dict[str, Any]:
        """Verify behavioral equivalence via Rust inet fuzzing + optional 64-bit Z3 QF_UFBV proof."""
        payload: Dict[str, Any] = {
            "op": "verify",
            "orig_tokens": [int(t) for t in orig_tokens],
            "cand_tokens": [int(t) for t in cand_tokens],
            "probes": probes,
            "emit_smt2": smt_prove,
            "trap_overflow": trap_overflow,
        }
        if param_bounds is not None:
            payload["param_bounds"] = [
                [int(b[0]), int(b[1])] if b is not None else None for b in param_bounds
            ]
        resp = self._rpc(payload)
        if resp.get("status") != "verify_ok":
            return {
                "ok": False,
                "fuzz_equiv": False,
                "smt_proven": False,
                "error": resp.get("message", "unknown error"),
            }

        smt_proven = False
        smt_status = "skipped"
        counterexample: Optional[Dict[str, Any]] = None
        if resp["fuzz_equiv"] and smt_prove and resp.get("smt2") and z3 is not None:
            if return_counterexample:
                smt_status, counterexample = check_smt2_z3_with_ce(
                    resp["smt2"], timeout_ms=smt_timeout_ms
                )
            else:
                smt_status = check_smt2_z3(resp["smt2"], timeout_ms=smt_timeout_ms)
            smt_proven = smt_status == "unsat"
        elif resp["fuzz_equiv"] and not smt_prove:
            smt_status = "fuzz_only"

        out: Dict[str, Any] = {
            "ok": True,
            "fuzz_equiv": bool(resp["fuzz_equiv"]),
            "smt_proven": smt_proven,
            "smt_status": smt_status,
            "orig_steps": resp.get("orig_steps"),
            "cand_steps": resp.get("cand_steps"),
            "orig_peak_nodes": resp.get("orig_peak_nodes"),
            "cand_peak_nodes": resp.get("cand_peak_nodes"),
            "orig_dup_count": resp.get("orig_dup_count"),
            "cand_dup_count": resp.get("cand_dup_count"),
            "orig_clif": resp.get("orig_clif"),
            "cand_clif": resp.get("cand_clif"),
            "cand_uses_simd": bool(resp.get("cand_uses_simd", False)),
            "orig_pretty": resp.get("orig_pretty", ""),
            "cand_pretty": resp.get("cand_pretty", ""),
        }
        if return_counterexample:
            out["counterexample"] = counterexample
        return out

    def cost(
        self,
        tokens: List[int],
        probes: int = 8,
        trap_overflow: bool = True,
        include_traces: bool = False,
    ) -> Dict[str, Any]:
        return self._rpc(
            {
                "op": "cost",
                "tokens": [int(t) for t in tokens],
                "probes": probes,
                "trap_overflow": trap_overflow,
                "include_traces": include_traces,
            }
        )

    def clif_cost_batch(
        self, tokens_list: List[List[int]], trap_overflow: bool = True
    ) -> List[Optional[Dict[str, int]]]:
        resp = self._rpc(
            {
                "op": "clif_cost_batch",
                "tokens_list": [[int(t) for t in toks] for toks in tokens_list],
                "trap_overflow": trap_overflow,
            }
        )
        return resp.get("costs", [])

    def egg_baseline(
        self,
        tokens: List[int],
        extended: bool = False,
        probes: int = 16,
        max_tokens: int = 128,
    ) -> Dict[str, Any]:
        return self._rpc(
            {
                "op": "egg",
                "tokens": [int(t) for t in tokens],
                "extended": extended,
                "probes": probes,
                "max_tokens": max_tokens,
            }
        )

    def egg_candidates(
        self,
        tokens: List[int],
        extended: bool = True,
        max_tokens: int = 128,
        k: int = 8,
    ) -> List[List[int]]:
        resp = self._rpc(
            {
                "op": "egg_cands",
                "tokens": [int(t) for t in tokens],
                "extended": extended,
                "max_tokens": max_tokens,
                "k": k,
            }
        )
        return resp.get("candidates", [])

    def mcmc_baseline(
        self,
        tokens: List[int],
        budget: int = 200,
        probes: int = 16,
        max_tokens: int = 128,
        seed: int = 42,
    ) -> Dict[str, Any]:
        return self._rpc(
            {
                "op": "mcmc",
                "tokens": [int(t) for t in tokens],
                "budget": budget,
                "probes": probes,
                "max_tokens": max_tokens,
                "seed": seed,
            }
        )

    def close(self) -> None:
        if self._proc.poll() is None:
            if self._proc.stdin:
                self._proc.stdin.close()
            self._proc.wait(timeout=5)

    def __enter__(self) -> "VerifierClient":
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()


def _z3_val_to_py(val: Any) -> Any:
    if z3 is None or val is None:
        return None
    if z3.is_bv_value(val):
        return int(val.as_signed_long())
    if z3.is_true(val):
        return True
    if z3.is_false(val):
        return False
    return str(val)


def check_smt2_z3_with_ce(smt2: str, timeout_ms: int = 1000) -> Tuple[str, Optional[Dict[str, Any]]]:
    """Solve a 64-bit `QF_BV`/`QF_UFBV` query with Z3; on `sat`, extract a structured
    Neural-CEGIS counterexample (`args`, `orig_trapped`, `cand_trapped`, `orig_val`, `cand_val`).
    Zero extra overhead on `unsat`.
    """
    if z3 is None:
        return "no_z3", None
    s = z3.Solver()
    s.set("timeout", timeout_ms)
    try:
        s.from_string(smt2)
        res = s.check()
        if res == z3.unsat:
            return "unsat", None
        if res != z3.sat:
            return "unknown", None

        m = s.model()
        args: Dict[str, Any] = {}
        for decl in m.decls():
            name = decl.name()
            if name.startswith("arg_") and decl.arity() == 0:
                args[name] = _z3_val_to_py(m[decl])

        # Evaluate named __orig_trapped / __cand_trapped / __orig_val / __cand_val if present
        ce: Dict[str, Any] = {"args": args}
        for sym_name, out_key in (
            ("__orig_trapped", "orig_trapped"),
            ("__cand_trapped", "cand_trapped"),
            ("__orig_val", "orig_val"),
            ("__cand_val", "cand_val"),
        ):
            for decl in m.decls():
                if decl.name() == sym_name and decl.arity() == 0:
                    ce[out_key] = _z3_val_to_py(m[decl])
                    break
        return "sat", ce
    except Exception as e:
        return f"error:{e}", None


def check_smt2_z3(smt2: str, timeout_ms: int = 1000) -> str:
    """Solve an emitted 64-bit `QF_BV`/`QF_UFBV` SMT-LIB2 equivalence query in-process with Z3."""
    status, _ = check_smt2_z3_with_ce(smt2, timeout_ms=timeout_ms)
    return status
