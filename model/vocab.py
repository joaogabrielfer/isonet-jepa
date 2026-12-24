"""Exact Python mirror of `core-lang`'s 64-token prefix vocabulary and TypeMaskDecoder.

Verified 1-to-1 against the Rust `core-lang` implementation so batched GPU decoding
can enforce 100% syntactic and type validity without per-token IPC overhead.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple, Union

VOCAB_SIZE = 64
INT_MIN = -16
INT_MAX = 16
MAX_VAR = 16

ID_PAD = 0
ID_BOS = 1
ID_EOS = 2
ID_T_INT = 3
ID_T_BOOL = 4
ID_T_ARROW = 5
ID_LAM = 6
ID_APP = 7
ID_ADD = 8
ID_SUB = 9
ID_EQ = 10
ID_LT = 11
ID_IF = 12
ID_BOOL_FALSE = 13
ID_BOOL_TRUE = 14
ID_VAR_BASE = 15  # 15..=30
ID_INT_BASE = 31  # 31..=63


@dataclass(frozen=True)
class TInt:
    pass


@dataclass(frozen=True)
class TBool:
    pass


@dataclass(frozen=True)
class TArrow:
    arg: "Type"
    ret: "Type"


Type = Union[TInt, TBool, TArrow]

TYPE_INT = TInt()
TYPE_BOOL = TBool()


def parse_type_tokens(ids: List[int]) -> Type:
    pos = 0

    def rec() -> Type:
        nonlocal pos
        tok = ids[pos]
        pos += 1
        if tok == ID_T_INT:
            return TYPE_INT
        if tok == ID_T_BOOL:
            return TYPE_BOOL
        if tok == ID_T_ARROW:
            a = rec()
            b = rec()
            return TArrow(a, b)
        raise ValueError(f"Unexpected type token id: {tok}")

    ty = rec()
    if pos != len(ids):
        raise ValueError(f"Trailing type tokens: {ids[pos:]}")
    return ty


def tokenize_type(ty: Type) -> List[int]:
    if isinstance(ty, TInt):
        return [ID_T_INT]
    if isinstance(ty, TBool):
        return [ID_T_BOOL]
    return [ID_T_ARROW] + tokenize_type(ty.arg) + tokenize_type(ty.ret)


def arrow_chain_len(ty: Type) -> int:
    n = 0
    while isinstance(ty, TArrow):
        n += 1
        ty = ty.ret
    return n


class TypeMaskDecoder:
    """Exact state-machine mirror of Rust `core_lang::TypeMaskDecoder`."""

    __slots__ = (
        "target_type",
        "max_type_depth",
        "env",
        "tasks",
        "completed_types",
        "tokens",
        "finished_with_eos",
    )

    def __init__(self, target_type: Type, max_expr_depth: int = 6, max_type_depth: int = 1):
        self.target_type = target_type
        self.max_type_depth = max_type_depth
        self.env: List[Type] = []
        # Tasks are tuples:
        # ("expr", expected_type, depth_left)
        # ("exact", token_id)
        # ("free_type", type_depth_left)
        # ("combine_arrow",)
        # ("finish_app", ret_ty, child_depth)
        # ("pop_env",)
        self.tasks: List[Tuple] = [("expr", target_type, max_expr_depth)]
        self.completed_types: List[Type] = []
        self.tokens: List[int] = []
        self.finished_with_eos: bool = False

    def clone(self) -> "TypeMaskDecoder":
        c = TypeMaskDecoder.__new__(TypeMaskDecoder)
        c.target_type = self.target_type
        c.max_type_depth = self.max_type_depth
        c.env = self.env.copy()
        c.tasks = self.tasks.copy()
        c.completed_types = self.completed_types.copy()
        c.tokens = self.tokens.copy()
        c.finished_with_eos = self.finished_with_eos
        return c

    def is_done(self) -> bool:
        return len(self.tasks) == 0

    def valid_mask(self) -> List[bool]:
        mask = [False] * VOCAB_SIZE
        if not self.tasks:
            mask[ID_EOS] = True
            return mask

        top = self.tasks[-1]
        kind = top[0]

        if kind == "exact":
            mask[top[1]] = True
        elif kind == "free_type":
            type_depth_left = top[1]
            mask[ID_T_INT] = True
            mask[ID_T_BOOL] = True
            if type_depth_left > 0:
                mask[ID_T_ARROW] = True
        elif kind == "expr":
            expected: Type = top[1]
            depth_left: int = top[2]

            # Matching variables in scope
            for db_idx, ty in enumerate(reversed(self.env)):
                if db_idx < MAX_VAR and ty == expected:
                    mask[ID_VAR_BASE + db_idx] = True

            if isinstance(expected, TInt):
                for tok_id in range(ID_INT_BASE, VOCAB_SIZE):
                    mask[tok_id] = True
                if depth_left > 0:
                    mask[ID_ADD] = True
                    mask[ID_SUB] = True
            elif isinstance(expected, TBool):
                mask[ID_BOOL_FALSE] = True
                mask[ID_BOOL_TRUE] = True
                if depth_left > 0:
                    mask[ID_EQ] = True
                    mask[ID_LT] = True
            else:  # TArrow
                if len(self.env) < MAX_VAR:
                    mask[ID_LAM] = True

            if depth_left > 0:
                mask[ID_IF] = True
                min_binders = arrow_chain_len(expected)
                if len(self.env) + 1 + min_binders < MAX_VAR:
                    mask[ID_APP] = True
        else:
            raise RuntimeError(f"Undrained internal task: {top}")

        return mask

    def step(self, token_id: int) -> None:
        mask = self.valid_mask()
        if not (0 <= token_id < VOCAB_SIZE) or not mask[token_id]:
            raise ValueError(f"Token {token_id} disallowed by TypeMaskDecoder")

        if not self.tasks:
            self.finished_with_eos = True
            return

        self.tokens.append(token_id)
        top = self.tasks.pop()
        kind = top[0]

        if kind == "exact":
            pass
        elif kind == "free_type":
            type_depth_left = top[1]
            if token_id == ID_T_INT:
                self.completed_types.append(TYPE_INT)
            elif token_id == ID_T_BOOL:
                self.completed_types.append(TYPE_BOOL)
            elif token_id == ID_T_ARROW:
                nd = type_depth_left - 1
                self.tasks.append(("combine_arrow",))
                self.tasks.append(("free_type", nd))
                self.tasks.append(("free_type", nd))
        elif kind == "expr":
            expected: Type = top[1]
            depth_left: int = top[2]

            if token_id >= ID_VAR_BASE or token_id in (ID_BOOL_FALSE, ID_BOOL_TRUE):
                pass
            elif token_id == ID_LAM:
                assert isinstance(expected, TArrow)
                self.env.append(expected.arg)
                self.tasks.append(("pop_env",))
                self.tasks.append(("expr", expected.ret, max(0, depth_left - 1)))
                for tok in reversed(tokenize_type(expected.arg)):
                    self.tasks.append(("exact", tok))
            elif token_id == ID_APP:
                rem = max(0, MAX_VAR - (len(self.env) + 1 + arrow_chain_len(expected)))
                allowed_td = min(self.max_type_depth, rem)
                self.tasks.append(("finish_app", expected, depth_left - 1))
                self.tasks.append(("free_type", allowed_td))
            elif token_id in (ID_ADD, ID_SUB, ID_EQ, ID_LT):
                cd = depth_left - 1
                self.tasks.append(("expr", TYPE_INT, cd))
                self.tasks.append(("expr", TYPE_INT, cd))
            elif token_id == ID_IF:
                cd = depth_left - 1
                self.tasks.append(("expr", expected, cd))
                self.tasks.append(("expr", expected, cd))
                self.tasks.append(("expr", TYPE_BOOL, cd))
            else:
                raise RuntimeError(f"Unhandled expr token: {token_id}")

        self._drain()

    def _drain(self) -> None:
        while self.tasks:
            kind = self.tasks[-1][0]
            if kind == "combine_arrow":
                self.tasks.pop()
                ret = self.completed_types.pop()
                arg = self.completed_types.pop()
                self.completed_types.append(TArrow(arg, ret))
            elif kind == "finish_app":
                _, ret_ty, child_depth = self.tasks.pop()
                arg_ty = self.completed_types.pop()
                self.tasks.append(("expr", arg_ty, child_depth))
                self.tasks.append(("expr", TArrow(arg_ty, ret_ty), child_depth))
            elif kind == "pop_env":
                self.tasks.pop()
                self.env.pop()
            else:
                break
