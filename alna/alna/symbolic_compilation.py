"""
Compiles symbolic expressions with common subexpression elimination.
"""

from collections.abc import Sequence
from typing import Callable

from numpy.typing import ArrayLike
from sympy import Expr, MatrixBase, cse, lambdify

from .constants import SYMPY_COMPILATION_MODULES_TRANSIENT_FRIENDLY


def lambdify_cse(
    args: Sequence[Expr | Sequence[Expr]],
    expr: Expr | MatrixBase | Sequence[Expr],
    modules: str | list[str | dict[str, Callable]] = "",
) -> Callable[..., ArrayLike]:
    """
    Like sympy.lambdify, but applies common subexpression elimination (CSE) before building the
    callable to avoid redundant computation.
    """

    if modules == "":

        modules = SYMPY_COMPILATION_MODULES_TRANSIENT_FRIENDLY

    replacements, reduced_exprs = cse([expr])
    reduced_expr = list(reduced_exprs)[0]
    env_symbols: list[Expr | Sequence[Expr]] = list(args)
    compiled_steps: list[Callable[..., ArrayLike]] = []

    for sym, rhs in replacements:

        compiled_steps.append(lambdify(env_symbols, rhs, modules))
        env_symbols.append(sym)

    final_func = lambdify(env_symbols, reduced_expr, modules)

    def callable_func(*values: ArrayLike) -> ArrayLike:

        if len(values) != len(args):

            raise TypeError(f"Expected {len(args)} arguments, got {len(values)}.")

        env = list(values)

        for f in compiled_steps:

            env.append(f(*env))

        return final_func(*env)

    return callable_func
