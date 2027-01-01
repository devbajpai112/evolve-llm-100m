"""AST-validated safe Python sandbox for calculation and data tasks."""

from __future__ import annotations

import ast
import collections
import contextlib
import datetime
import decimal
import fractions
import functools
import io
import itertools
import json
import math
import re
import statistics
import sys
import threading
import time
from typing import Any

_ALLOWED_MODULES: dict[str, Any] = {
    "math": math,
    "statistics": statistics,
    "json": json,
    "datetime": datetime,
    "re": re,
    "decimal": decimal,
    "fractions": fractions,
    "itertools": itertools,
    "functools": functools,
    "collections": collections,
}

_BLOCKED_NAMES = {
    "open", "eval", "exec", "compile", "__import__", "input",
    "getattr", "setattr", "delattr", "globals", "locals", "vars",
    "dir", "type", "object", "super", "breakpoint", "exit", "quit",
    "memoryview", "help", "os", "sys", "subprocess", "socket",
    "shutil", "pathlib", "ctypes", "importlib", "urllib", "requests",
    "pickle", "marshal", "tempfile",
}

_BLOCKED_ATTRS = frozenset({"format", "format_map"})


def _safe_pow(base: Any, exp: Any, mod: Any = None) -> Any:
    """Bounded pow() to prevent CPU/memory exhaustion via huge exponents."""
    if isinstance(exp, (int, float)) and abs(exp) > 10000 and mod is None:
        raise ValueError("Exponent magnitude exceeds safe limit (10000).")
    if mod is None and isinstance(base, (int, float)) and isinstance(exp, (int, float)):
        if abs(base) > 1e6 and abs(exp) > 20:
            raise ValueError("Power result would exceed safe magnitude.")
    return pow(base, exp) if mod is None else pow(base, exp, mod)


_SAFE_BUILTINS: dict[str, Any] = {
    "abs": abs,
    "all": all,
    "any": any,
    "bool": bool,
    "dict": dict,
    "divmod": divmod,
    "enumerate": enumerate,
    "filter": filter,
    "float": float,
    "frozenset": frozenset,
    "int": int,
    "len": len,
    "list": list,
    "map": map,
    "max": max,
    "min": min,
    "pow": _safe_pow,
    "print": print,
    "range": range,
    "reversed": reversed,
    "round": round,
    "set": set,
    "sorted": sorted,
    "str": str,
    "sum": sum,
    "tuple": tuple,
    "zip": zip,
    "True": True,
    "False": False,
    "None": None,
}

_BLOCKED_AST_NODES = (
    ast.Global,
    ast.Nonlocal,
    ast.AsyncFunctionDef,
    ast.AsyncFor,
    ast.AsyncWith,
    ast.Await,
    ast.With,
    ast.Yield,
    ast.YieldFrom,
    ast.ClassDef,
    ast.Delete,
)


def _safe_import(name: str, globals_: Any = None, locals_: Any = None, fromlist: Any = (), level: int = 0) -> Any:
    root = name.split(".")[0]
    if level != 0 or root not in _ALLOWED_MODULES or name not in _ALLOWED_MODULES:
        raise ImportError(f"Import of module {name!r} is blocked by SafeToolExecutor.")
    return _ALLOWED_MODULES[name]


class _SafetyValidator(ast.NodeVisitor):
    """Validates Python AST before execution to block unsafe constructs."""

    def __init__(self) -> None:
        self.errors: list[str] = []

    def generic_visit(self, node: ast.AST) -> None:
        if isinstance(node, _BLOCKED_AST_NODES):
            self.errors.append(f"Disallowed syntax: {type(node).__name__}")
            return
        super().generic_visit(node)

    def visit_Import(self, node: ast.Import) -> None:
        for alias in node.names:
            root = alias.name.split(".")[0]
            if alias.name not in _ALLOWED_MODULES or root not in _ALLOWED_MODULES:
                self.errors.append(f"Blocked import: '{alias.name}'")

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        mod = node.module or ""
        if node.level != 0 or mod not in _ALLOWED_MODULES:
            self.errors.append(f"Blocked import from: '{mod}'")
        for alias in node.names:
            if alias.name.startswith("_"):
                self.errors.append(f"Blocked private import: '{alias.name}'")

    def visit_Name(self, node: ast.Name) -> None:
        if node.id in _BLOCKED_NAMES:
            self.errors.append(f"Blocked identifier: '{node.id}'")
        elif node.id.startswith("_"):
            self.errors.append(f"Blocked dunder/private identifier: '{node.id}'")

    def visit_Attribute(self, node: ast.Attribute) -> None:
        if node.attr.startswith("_"):
            self.errors.append(f"Blocked dunder/private attribute: '.{node.attr}'")
        elif node.attr in _BLOCKED_ATTRS:
            self.errors.append(f"Blocked unsafe attribute: '.{node.attr}'")
        self.visit(node.value)

    def visit_BinOp(self, node: ast.BinOp) -> None:
        if isinstance(node.op, ast.Pow):
            if isinstance(node.right, ast.Constant) and isinstance(node.right.value, (int, float)):
                if abs(node.right.value) > 10000:
                    self.errors.append("Exponent magnitude exceeds safe limit (10000).")
            elif not isinstance(node.right, ast.Constant):
                self.errors.append("Dynamic exponent in '**' is blocked for safety; use bounded pow().")
        elif isinstance(node.op, ast.LShift):
            if isinstance(node.right, ast.Constant) and isinstance(node.right.value, int) and node.right.value > 1024:
                self.errors.append("Left shift exceeds safe limit (1024).")
            elif not isinstance(node.right, ast.Constant):
                self.errors.append("Dynamic left shift '<<' is blocked for safety.")
        elif isinstance(node.op, ast.Mult):
            if isinstance(node.left, (ast.Constant, ast.List, ast.Tuple)) and isinstance(node.right, ast.Constant):
                if isinstance(node.left, ast.Constant) and isinstance(node.left.value, (str, bytes)) and isinstance(node.right.value, int) and node.right.value > 10000:
                    self.errors.append("Sequence repetition exceeds safe limit (10000).")
            if isinstance(node.right, (ast.List, ast.Tuple)) and isinstance(node.left, ast.Constant):
                if isinstance(node.left.value, int) and node.left.value > 10000:
                    self.errors.append("Sequence repetition exceeds safe limit (10000).")
        self.generic_visit(node)

    def visit_Call(self, node: ast.Call) -> None:
        if isinstance(node.func, ast.Name) and node.func.id in _BLOCKED_NAMES:
            self.errors.append(f"Blocked call: '{node.func.id}()'")
        self.generic_visit(node)


class _ExecutionLimitExceeded(BaseException):
    pass


class SafeToolExecutor:
    """Runs AST-validated Python snippets in a restricted namespace with timeout."""

    def __init__(self, timeout_sec: float = 3.0, max_steps: int = 50000, max_output_chars: int = 4000) -> None:
        self.timeout_sec = float(timeout_sec)
        self.max_steps = int(max_steps)
        self.max_output_chars = int(max_output_chars)

    def validate(self, code: str) -> tuple[bool, str | None, ast.Module | None]:
        """Parse and validate `code` against the safety policy."""
        try:
            tree = ast.parse(code, mode="exec")
        except SyntaxError as exc:
            return False, f"SyntaxError: {exc}", None

        validator = _SafetyValidator()
        validator.visit(tree)
        if validator.errors:
            return False, "; ".join(validator.errors), None
        return True, None, tree

    def execute(self, code: str) -> dict[str, Any]:
        """Validate and execute safe Python code.

        Returns:
            {"ok": bool, "output": str, "error": str | None}
        """
        src = (code or "").strip()
        if not src:
            return {"ok": False, "output": "", "error": "Empty code snippet."}

        ok, err, tree = self.validate(src)
        if not ok or tree is None:
            return {"ok": False, "output": "", "error": err or "Validation failed."}

        # Capture trailing expression value automatically (REPL-style convenience)
        trailing_expr: ast.Expression | None = None
        if tree.body and isinstance(tree.body[-1], ast.Expr):
            last_expr = tree.body.pop()
            if isinstance(last_expr, ast.Expr):
                trailing_expr = ast.Expression(last_expr.value)
                ast.fix_missing_locations(trailing_expr)

        builtins_ns = dict(_SAFE_BUILTINS)
        builtins_ns["__import__"] = _safe_import
        namespace: dict[str, Any] = {"__builtins__": builtins_ns}
        namespace.update(_ALLOWED_MODULES)

        compiled_body = compile(tree, "<sandbox>", "exec")
        compiled_expr = compile(trailing_expr, "<sandbox>", "eval") if trailing_expr is not None else None

        result: dict[str, Any] = {"ok": False, "output": "", "error": None}
        deadline = time.monotonic() + self.timeout_sec
        step_count = 0

        def _tracer(frame: Any, event: str, arg: Any) -> Any:
            nonlocal step_count
            if event in ("line", "call"):
                step_count += 1
                if step_count > self.max_steps:
                    raise _ExecutionLimitExceeded("Execution step limit exceeded.")
                if time.monotonic() > deadline:
                    raise _ExecutionLimitExceeded(f"Execution timed out after {self.timeout_sec:.1f}s.")
            return _tracer

        def _run() -> None:
            stdout_buf = io.StringIO()
            old_trace = sys.gettrace()
            try:
                sys.settrace(_tracer)
                with contextlib.redirect_stdout(stdout_buf):
                    exec(compiled_body, namespace, namespace)
                    expr_val = eval(compiled_expr, namespace, namespace) if compiled_expr is not None else None
                out = stdout_buf.getvalue()
                if expr_val is not None:
                    out = f"{out}{expr_val!r}\n" if out else f"{expr_val!r}"
                result["ok"] = True
                result["output"] = out.strip()[: self.max_output_chars]
            except _ExecutionLimitExceeded as exc:
                result["error"] = str(exc)
            except Exception as exc:
                result["error"] = f"{type(exc).__name__}: {exc}"
            finally:
                sys.settrace(old_trace)

        worker = threading.Thread(target=_run, daemon=True)
        worker.start()
        worker.join(timeout=self.timeout_sec + 0.5)
        if worker.is_alive():
            return {
                "ok": False,
                "output": "",
                "error": f"Execution timed out after {self.timeout_sec:.1f}s.",
            }
        return result
