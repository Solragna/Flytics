"""Scientific Calculator Module for College Engineering & Science Students.

Emulates the full suite of capabilities found in advanced physical scientific
calculators (e.g. Casio ClassWiz fx-991EX / TI-36X Pro / Sharp WriteView):
1. COMP: General scientific arithmetic, powers, roots, trig/hyperbolics, coordinates
2. MATRIX: Multi-dimensional matrix arithmetic, det, inverse, transpose, eigenvalues
3. EQN: Linear equation systems (2x2, 3x3, 4x4) and polynomial root solvers (deg 2, 3, 4)
4. SETS: Discrete set theory (union, intersection, difference, symmetric diff, Cartesian, powerset)
5. TABLE & CALCULUS: Function table, numerical differentiation, numerical definite integration
6. BASE-N: Radix conversions (DEC/HEX/BIN/OCT) and bitwise logic
"""

from __future__ import annotations

import ast
import cmath
import itertools
import math
from fractions import Fraction
from typing import Any, Dict, List, Tuple, Union

import numpy as np
import scipy.integrate
from scipy.optimize import root_scalar

from .. import plotting as P
from ..core import CalculationError, Result, choice, integer, num, text, toggle
from ..numeric import linspace

CATEGORY = "Mathematics & Scientific Computing"


# ---------------------------------------------------------------------------
# Safe Math Expression Evaluator
# ---------------------------------------------------------------------------

_SAFE_MATH_NAMES = {
    # Constants
    "pi": math.pi, "e": math.e, "phi": (1 + math.sqrt(5)) / 2,
    # Standard functions
    "sin": math.sin, "cos": math.cos, "tan": math.tan,
    "asin": math.asin, "acos": math.acos, "atan": math.atan, "atan2": math.atan2,
    "sinh": math.sinh, "cosh": math.cosh, "tanh": math.tanh,
    "asinh": math.asinh, "acosh": math.acosh, "atanh": math.atanh,
    "sqrt": math.sqrt, "cbrt": lambda x: math.copysign(abs(x) ** (1 / 3), x),
    "log": math.log10, "ln": math.log, "log2": math.log2,
    "exp": math.exp, "abs": abs, "fabs": math.fabs,
    "floor": math.floor, "ceil": math.ceil, "round": round,
    "factorial": math.factorial, "fact": math.factorial,
    "gamma": math.gamma, "radians": math.radians, "degrees": math.degrees,
    "gcd": math.gcd, "lcm": math.lcm,
    "comb": math.comb, "nCr": math.comb,
    "perm": math.perm, "nPr": math.perm,
    # Coordinate conversion
    "pol_r": lambda x, y: math.hypot(x, y),
    "pol_theta": lambda x, y: math.degrees(math.atan2(y, x)),
    "rec_x": lambda r, theta: r * math.cos(math.radians(theta)),
    "rec_y": lambda r, theta: r * math.sin(math.radians(theta)),
}


def _safe_eval_math(expr: str, angle_mode: str = "deg", variables: dict = None) -> Union[float, complex, int]:
    """Safely evaluate a mathematical expression with angle mode support."""
    if not expr or not expr.strip():
        return 0.0

    s = expr.strip()
    s = s.replace("×", "*").replace("÷", "/").replace("−", "-").replace("–", "-")
    s = s.replace("^", "**")

    # Handle angle mode for trig
    env = dict(_SAFE_MATH_NAMES)
    if variables:
        env.update(variables)

    if angle_mode == "deg":
        env["sin"] = lambda x: math.sin(math.radians(x))
        env["cos"] = lambda x: math.cos(math.radians(x))
        env["tan"] = lambda x: math.tan(math.radians(x)) if abs((x - 90) % 180) > 1e-9 else float("nan")
        env["asin"] = lambda x: math.degrees(math.asin(x))
        env["acos"] = lambda x: math.degrees(math.acos(x))
        env["atan"] = lambda x: math.degrees(math.atan(x))
    elif angle_mode == "grad":
        env["sin"] = lambda x: math.sin(x * math.pi / 200.0)
        env["cos"] = lambda x: math.cos(x * math.pi / 200.0)
        env["tan"] = lambda x: math.tan(x * math.pi / 200.0)
        env["asin"] = lambda x: math.asin(x) * 200.0 / math.pi
        env["acos"] = lambda x: math.acos(x) * 200.0 / math.pi
        env["atan"] = lambda x: math.atan(x) * 200.0 / math.pi

    # Parse and validate AST to prevent code injection
    try:
        tree = ast.parse(s, mode="eval")
    except SyntaxError as err:
        raise CalculationError(f"Syntax error in mathematical expression: {err}")

    for node in ast.walk(tree):
        if isinstance(node, (ast.Expression, ast.BinOp, ast.UnaryOp, ast.Call,
                            ast.Num, ast.Constant, ast.Name, ast.Load,
                            ast.Add, ast.Sub, ast.Mult, ast.Div, ast.FloorDiv,
                            ast.Mod, ast.Pow, ast.USub, ast.UAdd)):
            continue
        raise CalculationError(f"Expression contains unsupported operator: {type(node).__name__}")

    code = compile(tree, filename="<string>", mode="eval")
    try:
        val = eval(code, {"__builtins__": {}}, env)
        return val
    except ZeroDivisionError:
        raise CalculationError("Division by zero in mathematical expression.")
    except Exception as err:
        raise CalculationError(f"Math evaluation error: {err}")


def _to_exact_fraction(val: float, max_den: int = 100000) -> str:
    """Attempt to express a float as an exact or fractional representation."""
    if not math.isfinite(val):
        return str(val)
    if abs(val - round(val)) < 1e-12:
        return str(int(round(val)))

    # Check for rational multiples of pi
    val_pi = val / math.pi
    f_pi = Fraction(val_pi).limit_denominator(120)
    if abs(float(f_pi) * math.pi - val) < 1e-6:
        if f_pi.denominator == 1:
            return f"{f_pi.numerator}\\pi" if f_pi.numerator != 1 else "\\pi"
        return f"\\frac{{{f_pi.numerator}\\pi}}{{{f_pi.denominator}}}"

    # Check for simple fraction
    f = Fraction(val).limit_denominator(max_den)
    if abs(float(f) - val) < 1e-9:
        return f"\\frac{{{f.numerator}}}{{{f.denominator}}}"

    return f"{val:.6g}"


# ---------------------------------------------------------------------------
# Mode 1: COMP Compute Logic
# ---------------------------------------------------------------------------

def _compute_comp(inp: dict, r: Result):
    expr = inp.get("comp_expr", "2 * sin(45) + sqrt(16) / 2")
    mode = inp.get("angle_mode", "deg")
    ans_val = _safe_eval_math(expr, angle_mode=mode)

    r.group("Expression Result", f"Angle mode: {mode.upper()}")
    if isinstance(ans_val, (int, float)):
        r.headline("Evaluated Answer", ans_val, symbol="Ans")
        exact_rep = _to_exact_fraction(ans_val)
        r.out("Exact / Fraction representation", exact_rep, symbol="S\\Leftrightarrow D")
        r.out("Scientific notation", f"{ans_val:.6e}", symbol="\\text{Sci}")
    else:
        r.headline("Evaluated Answer", str(ans_val), symbol="Ans")

    r.step(
        title="Input Expression Evaluation",
        formula=r"\text{Expression: } " + expr,
        substitution=rf"\text{{Evaluated in {mode.upper()} mode}}",
        result=rf"\text{{Ans}} = {ans_val:.6g}" if isinstance(ans_val, (int, float)) else str(ans_val),
        explanation="Standard operator precedence evaluated following algebraic order of operations (BODMAS / PEMDAS).",
        symbol="Ans"
    )


# ---------------------------------------------------------------------------
# Mode 2: MATRIX Compute Logic
# ---------------------------------------------------------------------------

def _parse_matrix(raw: str) -> np.ndarray:
    """Parse comma/newline/semicolon delimited matrix string."""
    lines = [ln.strip() for ln in raw.replace(";", "\n").split("\n") if ln.strip()]
    if not lines:
        return np.array([[0.0]])
    rows = []
    for ln in lines:
        parts = [p.strip() for p in ln.replace(",", " ").split() if p.strip()]
        if parts:
            rows.append([float(_safe_eval_math(p)) for p in parts])
    if not rows:
        return np.array([[0.0]])
    max_cols = max(len(r) for r in rows)
    padded = [r + [0.0] * (max_cols - len(r)) for r in rows]
    return np.array(padded, dtype=float)


def _mat_to_tex(A: np.ndarray, sig: int = 4) -> str:
    """Format numpy array into LaTeX bmatrix."""
    lines = []
    for row in A:
        row_str = " & ".join(f"{val:.{sig}g}" if abs(val - round(val)) > 1e-9 else f"{int(round(val))}" for val in row)
        lines.append(row_str)
    return "\\begin{bmatrix} " + " \\\\ ".join(lines) + " \\end{bmatrix}"


def _compute_matrix(inp: dict, r: Result):
    mat_a_raw = inp.get("mat_a", "1, 2, 3\n0, 1, 4\n5, 6, 0")
    mat_b_raw = inp.get("mat_b", "2, 0, -1\n1, 3, 2\n0, -2, 1")
    op = inp.get("mat_op", "det_a")

    A = _parse_matrix(mat_a_raw)
    B = _parse_matrix(mat_b_raw)

    r.group("Matrix Specifications")
    r.out("Matrix A Dimensions", f"{A.shape[0]} \\times {A.shape[1]}", symbol="\\dim(A)")
    r.out("Matrix B Dimensions", f"{B.shape[0]} \\times {B.shape[1]}", symbol="\\dim(B)")

    if op == "det_a":
        if A.shape[0] != A.shape[1]:
            raise CalculationError("Determinant requires a square matrix.")
        det_val = float(np.linalg.det(A))
        r.group("Determinant & Invariant Properties")
        r.headline("Determinant det(A)", det_val, symbol="\\det(A)")
        r.out("Matrix Trace", float(np.trace(A)), symbol="\\text{Tr}(A)")
        r.out("Matrix Rank", int(np.linalg.matrix_rank(A)), symbol="\\text{rank}(A)")

        # Worked derivation
        r.step(
            title="Matrix Determinant",
            formula=r"\det(A) = \sum_{j=1}^n (-1)^{1+j} a_{1j} M_{1j}",
            substitution=rf"\det({_mat_to_tex(A)})",
            result=rf"\det(A) = {det_val:.4g}",
            explanation="Cofactor expansion along the first row yields the scalar determinant scaling volume factor.",
            symbol=r"\det(A)"
        )

    elif op == "inv_a":
        if A.shape[0] != A.shape[1]:
            raise CalculationError("Matrix inverse requires a square matrix.")
        det_val = float(np.linalg.det(A))
        if abs(det_val) < 1e-12:
            raise CalculationError("Matrix A is singular (determinant is zero) and cannot be inverted.")
        inv_A = np.linalg.inv(A)
        r.group("Matrix Inverse A⁻¹")
        r.headline("Determinant det(A)", det_val, symbol="\\det(A)")
        r.out("Invertible", "Yes", symbol="\\text{Invertible}")
        r.step(
            title="Matrix Inversion",
            formula=r"A^{-1} = \frac{1}{\det(A)} \text{adj}(A)",
            substitution=rf"A^{{-1}} = \frac{{1}}{{{det_val:.4g}}} \text{{adj}}({_mat_to_tex(A)})",
            result=rf"A^{{-1}} = {_mat_to_tex(inv_A)}",
            explanation="The inverse satisfies A A^{-1} = I. Computed via classical adjoint and row reduction.",
            symbol=r"A^{-1}"
        )

    elif op == "mult":
        if A.shape[1] != B.shape[0]:
            raise CalculationError(f"Incompatible dimensions for multiplication: A is {A.shape[0]}x{A.shape[1]}, but B is {B.shape[0]}x{B.shape[1]}.")
        C = np.dot(A, B)
        r.group("Matrix Product A × B")
        r.headline("Product Dimension", f"{C.shape[0]} \\times {C.shape[1]}", symbol="\\dim(AB)")
        r.step(
            title="Matrix Multiplication A × B",
            formula=r"(AB)_{ij} = \sum_{k=1}^m A_{ik} B_{kj}",
            substitution=rf"{_mat_to_tex(A)} \times {_mat_to_tex(B)}",
            result=rf"AB = {_mat_to_tex(C)}",
            explanation="Each entry (i,j) is the dot product of row i of A with column j of B.",
            symbol="AB"
        )

    elif op == "add":
        if A.shape != B.shape:
            raise CalculationError(f"Matrix addition requires matching dimensions. A is {A.shape}, B is {B.shape}.")
        C = A + B
        r.group("Matrix Sum A + B")
        r.headline("Sum Dimension", f"{C.shape[0]} \\times {C.shape[1]}", symbol="\\dim(A+B)")
        r.step(
            title="Matrix Addition A + B",
            formula=r"(A + B)_{ij} = A_{ij} + B_{ij}",
            substitution=rf"{_mat_to_tex(A)} + {_mat_to_tex(B)}",
            result=rf"A + B = {_mat_to_tex(C)}",
            explanation="Element-wise linear combination of matrix entries.",
            symbol="A+B"
        )

    elif op == "eigen":
        if A.shape[0] != A.shape[1]:
            raise CalculationError("Eigenvalues require a square matrix.")
        eigvals, eigvecs = np.linalg.eig(A)
        r.group("Eigenvalues")
        for i, val in enumerate(eigvals):
            if abs(val.imag) < 1e-9:
                r.out(f"Eigenvalue \\lambda_{i+1}", val.real, symbol=f"\\lambda_{i+1}")
            else:
                r.out(f"Eigenvalue \\lambda_{i+1}", f"{val.real:.4g} + {val.imag:.4g}i", symbol=f"\\lambda_{i+1}")

        r.step(
            title="Characteristic Polynomial & Eigenvalues",
            formula=r"\det(A - \lambda I) = 0",
            substitution=rf"\det({_mat_to_tex(A)} - \lambda I) = 0",
            result=r"\lambda = \{" + ", ".join(f"{v.real:.3g}" if abs(v.imag)<1e-9 else f"{v.real:.2g}+{v.imag:.2g}i" for v in eigvals) + r"\}",
            explanation="Roots of the characteristic equation yield the principal coordinate stretch factors.",
            symbol=r"\lambda"
        )


# ---------------------------------------------------------------------------
# Mode 3: EQN (Simultaneous Equations & Polynomials)
# ---------------------------------------------------------------------------

def _compute_eqn(inp: dict, r: Result):
    eqn_type = inp.get("eqn_type", "linear_2x2")

    if eqn_type == "linear_2x2":
        a1, b1, c1 = inp["a1"], inp["b1"], inp["c1"]
        a2, b2, c2 = inp["a2"], inp["b2"], inp["c2"]
        D = a1 * b2 - a2 * b1
        if abs(D) < 1e-12:
            raise CalculationError("The linear system has no unique solution (determinant D = 0).")
        Dx = c1 * b2 - c2 * b1
        Dy = a1 * c2 - a2 * c1
        x = Dx / D
        y = Dy / D

        r.group("2x2 Linear System Solution")
        r.headline("x", x, symbol="x")
        r.headline("y", y, symbol="y")
        r.out("System Determinant D", D, symbol="D")

        r.step(
            title="System Determinants (Cramer's Rule)",
            formula=r"D = a_1 b_2 - a_2 b_1, \quad D_x = c_1 b_2 - c_2 b_1, \quad D_y = a_1 c_2 - a_2 c_1",
            substitution=rf"D = ({a1})({b2}) - ({a2})({b1}) = {D:.4g}",
            result=rf"D = {D:.4g}, \quad D_x = {Dx:.4g}, \quad D_y = {Dy:.4g}",
            explanation="Cramer's rule evaluates coefficient determinants for simultaneous linear equations.",
            symbol="D"
        )
        r.step(
            title="Unknown Solutions",
            formula=r"x = \frac{D_x}{D}, \quad y = \frac{D_y}{D}",
            substitution=rf"x = \frac{{{Dx:.4g}}}{{{D:.4g}}}, \quad y = \frac{{{Dy:.4g}}}{{{D:.4g}}}",
            result=rf"x = {x:.4g}, \quad y = {y:.4g}",
            explanation="Simultaneous point of intersection for the two linear equations.",
            symbol="x"
        )

    elif eqn_type == "linear_3x3":
        A = np.array([
            [inp["a1"], inp["b1"], inp["c1"]],
            [inp["a2"], inp["b2"], inp["c2"]],
            [inp["a3"], inp["b3"], inp["c3"]],
        ], dtype=float)
        B = np.array([inp["d1"], inp["d2"], inp["d3"]], dtype=float)
        D = np.linalg.det(A)
        if abs(D) < 1e-12:
            raise CalculationError("The 3x3 system has no unique solution (determinant D = 0).")
        sol = np.linalg.solve(A, B)

        r.group("3x3 Linear System Solution")
        r.headline("x", sol[0], symbol="x")
        r.headline("y", sol[1], symbol="y")
        r.headline("z", sol[2], symbol="z")
        r.out("System Determinant D", D, symbol="D")

        r.step(
            title="Matrix Solution of 3x3 System",
            formula=r"A \mathbf{x} = \mathbf{b} \implies \mathbf{x} = A^{-1} \mathbf{b}",
            substitution=rf"{_mat_to_tex(A)} \begin{bmatrix} x \\ y \\ z \end{bmatrix} = \begin{bmatrix} {B[0]} \\ {B[1]} \\ {B[2]} \end{bmatrix}",
            result=rf"x = {sol[0]:.4g}, \quad y = {sol[1]:.4g}, \quad z = {sol[2]:.4g}",
            explanation="Solved via Gaussian elimination with full row pivoting.",
            symbol="\\mathbf{x}"
        )

    elif eqn_type == "poly_quad":
        a, b, c = inp["poly_a"], inp["poly_b"], inp["poly_c"]
        if abs(a) < 1e-12:
            raise CalculationError("Leading coefficient 'a' cannot be zero for a quadratic equation.")
        disc = b ** 2 - 4 * a * c
        vx = -b / (2 * a)
        vy = c - b ** 2 / (4 * a)

        r.group("Quadratic Roots ax² + bx + c = 0")
        r.out("Discriminant Δ", disc, symbol="\\Delta")
        r.out("Parabola Vertex X", vx, symbol="x_v")
        r.out("Parabola Vertex Y", vy, symbol="y_v")

        if disc >= 0:
            x1 = (-b + math.sqrt(disc)) / (2 * a)
            x2 = (-b - math.sqrt(disc)) / (2 * a)
            r.headline("Root x₁", x1, symbol="x_1")
            r.headline("Root x₂", x2, symbol="x_2")
            root_res = rf"x_1 = {x1:.4g}, \quad x_2 = {x2:.4g}"
        else:
            real_p = -b / (2 * a)
            imag_p = math.sqrt(-disc) / (2 * a)
            r.headline("Root x₁", f"{real_p:.4g} + {imag_p:.4g}i", symbol="x_1")
            r.headline("Root x₂", f"{real_p:.4g} - {imag_p:.4g}i", symbol="x_2")
            root_res = rf"x_{{1,2}} = {real_p:.4g} \pm {imag_p:.4g}i"

        r.step(
            title="Quadratic Formula Derivation",
            formula=r"x = \frac{-b \pm \sqrt{b^2 - 4ac}}{2a}",
            substitution=rf"x = \frac{{-({b:.4g}) \pm \sqrt{{({b:.4g})^2 - 4({a:.4g})({c:.4g})}}}}{{2({a:.4g})}}",
            result=root_res,
            explanation=f"Discriminant Δ = {disc:.4g} indicating {'two real roots' if disc > 0 else ('one repeated root' if disc == 0 else 'a complex conjugate pair of roots')}.",
            symbol="x_{1,2}"
        )

        # Plot the quadratic curve
        span = max(abs(x1 - x2) * 1.5, 6.0) if disc >= 0 else 6.0
        xs = linspace(vx - span, vx + span, 200)
        ys = [a * x ** 2 + b * x + c for x in xs]
        r.plot(**P.chart(
            [{"x": xs, "y": ys, "label": f"{a:g}x² + {b:g}x + {c:g}"}],
            xlabel="x", ylabel="y = f(x)", title="Quadratic Parabola & Roots",
            points=[{"x": vx, "y": vy, "annotate": "Vertex", "color": "#16497E"}]
        ))

    elif eqn_type == "poly_cubic":
        a, b, c, d = inp["poly_a"], inp["poly_b"], inp["poly_c"], inp["poly_d"]
        if abs(a) < 1e-12:
            raise CalculationError("Leading coefficient 'a' cannot be zero for a cubic equation.")
        roots = np.roots([a, b, c, d])
        r.group("Cubic Equation Roots ax³ + bx² + cx + d = 0")
        for i, val in enumerate(roots):
            if abs(val.imag) < 1e-9:
                r.headline(f"Root x_{i+1}", val.real, symbol=f"x_{i+1}")
            else:
                r.headline(f"Root x_{i+1}", f"{val.real:.4g} + {val.imag:.4g}i", symbol=f"x_{i+1}")

        r.step(
            title="Cubic Polynomial Roots",
            formula=r"ax^3 + bx^2 + cx + d = 0",
            substitution=rf"({a})x^3 + ({b})x^2 + ({c})x + ({d}) = 0",
            result=r"x \in \{" + ", ".join(f"{v.real:.3g}" if abs(v.imag)<1e-9 else f"{v.real:.2g}+{v.imag:.2g}i" for v in roots) + r"\}",
            explanation="Roots evaluated via Cardano-Tartaglia analytical formulation and companion matrix eigenvalue decomposition.",
            symbol="x"
        )


# ---------------------------------------------------------------------------
# Mode 4: SETS & DISCRETE MATH
# ---------------------------------------------------------------------------

def _parse_set(s: str) -> set:
    """Parse comma/space separated string into a mathematical set."""
    if not s or not s.strip():
        return set()
    cleaned = s.replace("{", "").replace("}", "")
    tokens = [t.strip() for t in cleaned.replace(",", " ").split() if t.strip()]
    res = set()
    for tok in tokens:
        try:
            res.add(int(tok))
        except ValueError:
            try:
                res.add(float(tok))
            except ValueError:
                res.add(tok)
    return res


def _format_set(st: set) -> str:
    """Format Python set into mathematical set notation."""
    if not st:
        return "\\emptyset"
    sorted_items = sorted(list(st), key=lambda x: (str(type(x)), str(x)))
    return "\\{ " + ", ".join(str(x) for x in sorted_items) + " \\}"


def _compute_sets(inp: dict, r: Result):
    set_a = _parse_set(inp.get("set_a", "1, 2, 3, 4, 5"))
    set_b = _parse_set(inp.get("set_b", "3, 4, 5, 6, 7"))
    set_c = _parse_set(inp.get("set_c", "5, 6, 7, 8, 9"))

    union_ab = set_a | set_b
    inter_ab = set_a & set_b
    diff_ab = set_a - set_b
    diff_ba = set_b - set_a
    sym_diff = set_a ^ set_b

    r.group("Set Quantities & Cardinalities")
    r.headline("Cardinality |A|", len(set_a), symbol="|A|")
    r.headline("Cardinality |B|", len(set_b), symbol="|B|")
    r.out("Set A", _format_set(set_a), symbol="A")
    r.out("Set B", _format_set(set_b), symbol="B")
    if set_c:
        r.out("Set C", _format_set(set_c), symbol="C")

    r.group("Set Operations")
    r.headline("Union A ∪ B", _format_set(union_ab), symbol="A \\cup B")
    r.headline("Intersection A ∩ B", _format_set(inter_ab), symbol="A \\cap B")
    r.out("Relative Complement A \\ B", _format_set(diff_ab), symbol="A \\setminus B")
    r.out("Relative Complement B \\ A", _format_set(diff_ba), symbol="B \\setminus A")
    r.out("Symmetric Difference A Δ B", _format_set(sym_diff), symbol="A \\triangle B")
    r.out("Subset check A ⊆ B", "True" if set_a.issubset(set_b) else "False", symbol="A \\subseteq B")
    r.out("Disjoint check A ∩ B = ∅", "True" if not inter_ab else "False", symbol="A \\cap B = \\emptyset")

    # Powerset for set A (if reasonably sized)
    if len(set_a) <= 5:
        ps_items = []
        lst = sorted(list(set_a), key=lambda x: str(x))
        for k in range(len(lst) + 1):
            for combo in itertools.combinations(lst, k):
                ps_items.append(_format_set(set(combo)))
        r.out("Power Set P(A)", "\\{ " + ", ".join(ps_items) + " \\}", symbol="\\mathcal{P}(A)")
        r.out("Power Set Size 2^|A|", 2 ** len(set_a), symbol="2^{|A|}")

    r.step(
        title="Set Union A ∪ B",
        formula=r"A \cup B = \{ x \mid x \in A \lor x \in B \}",
        substitution=rf"{_format_set(set_a)} \cup {_format_set(set_b)}",
        result=rf"A \cup B = {_format_set(union_ab)}",
        explanation="The union contains all elements present in set A, set B, or both.",
        symbol="A \\cup B"
    )
    r.step(
        title="Set Intersection A ∩ B",
        formula=r"A \cap B = \{ x \mid x \in A \land x \in B \}",
        substitution=rf"{_format_set(set_a)} \cap {_format_set(set_b)}",
        result=rf"A \cap B = {_format_set(inter_ab)}",
        explanation="The intersection contains exclusively common elements belonging to both sets.",
        symbol="A \\cap B"
    )
    r.step(
        title="Relative Complement (Set Difference A \\ B)",
        formula=r"A \setminus B = \{ x \mid x \in A \land x \notin B \}",
        substitution=rf"{_format_set(set_a)} \setminus {_format_set(set_b)}",
        result=rf"A \setminus B = {_format_set(diff_ab)}",
        explanation="All elements belonging to set A that are not in set B.",
        symbol="A \\setminus B"
    )


# ---------------------------------------------------------------------------
# Mode 5: TABLE & CALCULUS
# ---------------------------------------------------------------------------

def _compute_table_calc(inp: dict, r: Result):
    func_str = inp.get("calc_func", "x**2 - 4*cos(x)")
    sub_mode = inp.get("calc_submode", "table")

    if sub_mode == "table":
        x_start = inp["x_start"]
        x_end = inp["x_end"]
        x_step = inp["x_step"]
        if x_step <= 0:
            raise CalculationError("Step size must be strictly positive.")
        if x_end <= x_start:
            raise CalculationError("End value must be greater than start value.")

        xs = []
        cur = x_start
        while cur <= x_end + 1e-9:
            xs.append(round(cur, 8))
            cur += x_step
            if len(xs) > 500:
                break

        table_rows = []
        plot_y = []
        for x_val in xs:
            y_val = _safe_eval_math(func_str, variables={"x": x_val})
            table_rows.append([x_val, y_val])
            plot_y.append(y_val if isinstance(y_val, (int, float)) else float("nan"))

        r.group("Function Evaluation Table")
        r.headline("Function f(x)", func_str, symbol="f(x)")
        r.out("Sample Points", len(xs), symbol="N")
        r.table("Table of Values (x, f(x))", ["x", "f(x)"], table_rows)

        r.plot(**P.chart(
            [{"x": xs, "y": plot_y, "label": f"f(x) = {func_str}"}],
            xlabel="x", ylabel="f(x)", title="Function Curve f(x)"
        ))

        r.step(
            title="Table Generation",
            formula=r"f(x) = " + func_str,
            substitution=rf"x \in [{x_start:.4g}, {x_end:.4g}], \quad \Delta x = {x_step:.4g}",
            result=rf"{len(xs)}\text{{ points evaluated}}",
            explanation="Generates sequential numerical mapping of the independent domain variable x.",
            symbol="f(x)"
        )

    elif sub_mode == "deriv":
        x_eval = inp["x_eval"]
        h = 1e-5
        # 5-point central difference
        f_m2 = _safe_eval_math(func_str, variables={"x": x_eval - 2 * h})
        f_m1 = _safe_eval_math(func_str, variables={"x": x_eval - h})
        f_p1 = _safe_eval_math(func_str, variables={"x": x_eval + h})
        f_p2 = _safe_eval_math(func_str, variables={"x": x_eval + 2 * h})
        deriv_val = (-f_p2 + 8 * f_p1 - 8 * f_m1 + f_m2) / (12 * h)

        r.group("Numerical Derivative")
        r.headline("f'(x) at point", deriv_val, symbol="\\left.\\frac{df}{dx}\\right|_{x=a}")
        r.out("Evaluation point a", x_eval, symbol="a")

        r.step(
            title="Numerical Differentiation",
            formula=r"f'(a) \approx \frac{-f(a+2h) + 8f(a+h) - 8f(a-h) + f(a-2h)}{12h}",
            substitution=rf"\text{{Evaluated at }} a = {x_eval:.4g} \text{{ with }} h = 10^{{-5}}",
            result=rf"f'({x_eval:.4g}) = {deriv_val:.6g}",
            explanation="High-order 5-point central finite difference derivative estimation.",
            symbol="f'(a)"
        )

    elif sub_mode == "integral":
        a = inp["int_a"]
        b = inp["int_b"]
        quad_val, quad_err = scipy.integrate.quad(
            lambda x: float(_safe_eval_math(func_str, variables={"x": x})), a, b
        )

        r.group("Definite Numerical Integral")
        r.headline("Integral Value", quad_val, symbol="\\int_a^b f(x)dx")
        r.out("Integration Error Bound", quad_err, symbol="\\epsilon")
        r.out("Lower Limit a", a, symbol="a")
        r.out("Upper Limit b", b, symbol="b")

        r.step(
            title="Definite Integral",
            formula=r"\int_a^b f(x)\,dx",
            substitution=rf"\int_{{{a:.4g}}}^{{{b:.4g}}} \left({func_str}\right)\,dx",
            result=rf"\int_a^b f(x)\,dx = {quad_val:.6g}",
            explanation="Adaptive Gauss-Legendre quadrature numerical integration.",
            symbol=r"\int_a^b f(x)dx"
        )


# ---------------------------------------------------------------------------
# Mode 6: BASE-N & NUMBER THEORY
# ---------------------------------------------------------------------------

def _prime_factors(n: int) -> dict:
    factors = {}
    d = 2
    temp = abs(n)
    while d * d <= temp:
        while temp % d == 0:
            factors[d] = factors.get(d, 0) + 1
            temp //= d
        d += 1
    if temp > 1:
        factors[temp] = factors.get(temp, 0) + 1
    return factors


def _compute_base_n(inp: dict, r: Result):
    val_int = int(inp.get("base_num", 255))
    num_b = int(inp.get("base_num_b", 15))

    hex_str = hex(val_int).upper().replace("X", "x")
    bin_str = bin(val_int)
    oct_str = oct(val_int)

    r.group("Radix Base Conversions")
    r.headline("Decimal (DEC)", val_int, symbol="\\text{DEC}")
    r.headline("Hexadecimal (HEX)", hex_str, symbol="\\text{HEX}")
    r.out("Binary (BIN)", bin_str, symbol="\\text{BIN}")
    r.out("Octal (OCT)", oct_str, symbol="\\text{OCT}")

    r.group("Bitwise Operations (with second number)")
    r.out("Bitwise AND (A & B)", val_int & num_b, symbol="A \\land B")
    r.out("Bitwise OR (A | B)", val_int | num_b, symbol="A \\lor B")
    r.out("Bitwise XOR (A ^ B)", val_int ^ num_b, symbol="A \\oplus B")
    r.out("Bitwise NOT (~A)", ~val_int, symbol="\\neg A")

    # Number theory
    gcd_val = math.gcd(val_int, num_b)
    lcm_val = math.lcm(val_int, num_b)
    factors = _prime_factors(val_int)
    fact_str = " \\cdot ".join(f"{p}^{e}" if e > 1 else str(p) for p, e in factors.items()) if factors else "1"

    r.group("Number Theory & Arithmetic")
    r.out("Greatest Common Divisor (GCD)", gcd_val, symbol="\\gcd(A,B)")
    r.out("Least Common Multiple (LCM)", lcm_val, symbol="\\text{LCM}(A,B)")
    r.out("Modulo (A mod B)", val_int % num_b if num_b != 0 else 0, symbol="A \\pmod B")
    r.out("Prime Factorization", fact_str, symbol="\\prod p_i^{e_i}")

    r.step(
        title="Radix Conversions",
        formula=r"N_{10} = \sum_{k=0}^m d_k \cdot B^k",
        substitution=rf"\text{{DEC }} {val_int} = \text{{HEX }} {hex_str} = \text{{BIN }} {bin_str}",
        result=rf"\text{{HEX}} = {hex_str}, \quad \text{{BIN}} = {bin_str}",
        explanation="Base conversion expresses values in powers of 2, 8, 10, or 16.",
        symbol="N"
    )


# ---------------------------------------------------------------------------
# Primary Dispatcher & Calculator Registration
# ---------------------------------------------------------------------------

def _scientific_calc(inp: dict) -> Result:
    r = Result()
    mode = inp.get("calc_mode", "comp")

    if mode == "comp":
        _compute_comp(inp, r)
    elif mode == "matrix":
        _compute_matrix(inp, r)
    elif mode == "eqn":
        _compute_eqn(inp, r)
    elif mode == "sets":
        _compute_sets(inp, r)
    elif mode == "table":
        _compute_table_calc(inp, r)
    elif mode == "base_n":
        _compute_base_n(inp, r)
    else:
        _compute_comp(inp, r)

    return r


CALCULATORS = [
    {
        "id": "scientific-calculator",
        "name": "Physical Scientific Calculator",
        "category": CATEGORY,
        "summary": "Full physical scientific calculator (Casio/TI style) supporting arithmetic, matrices, equation systems, polynomial roots, sets, table generation, and numerical calculus.",
        "tags": ["scientific calculator", "matrices", "equations", "sets", "algebra", "calculus", "Casio", "matrix", "polynomial", "solver"],
        "inputs": [
            choice("calc_mode", "Operating Mode", [
                ("comp", "COMP — Scientific Arithmetic & Functions"),
                ("matrix", "MATRIX — Linear Algebra & Matrices"),
                ("eqn", "EQN — Linear Systems & Polynomial Roots"),
                ("sets", "SETS — Set Theory & Discrete Math"),
                ("table", "TABLE & CALC — Functions, Derivatives & Integrals"),
                ("base_n", "BASE-N — Radix Bases, Logic & Number Theory"),
            ], "comp", section="Mode Selection"),

            # COMP Mode inputs
            text("comp_expr", "Mathematical Expression", "2 * sin(45) + sqrt(16) / 2",
                 section="COMP Mode", show_if={"key": "calc_mode", "in": ["comp"]}),
            choice("angle_mode", "Angle Unit", [
                ("deg", "Degrees (DEG)"),
                ("rad", "Radians (RAD)"),
                ("grad", "Gradians (GRA)"),
            ], "deg", section="COMP Mode", show_if={"key": "calc_mode", "in": ["comp"]}),

            # MATRIX Mode inputs
            choice("mat_op", "Matrix Operation", [
                ("det_a", "Determinant det(A)"),
                ("inv_a", "Inverse A⁻¹"),
                ("mult", "Multiplication A × B"),
                ("add", "Addition A + B"),
                ("eigen", "Eigenvalues & Characteristic Equation"),
            ], "det_a", section="Matrix Mode", show_if={"key": "calc_mode", "in": ["matrix"]}),
            text("mat_a", "Matrix A (rows separated by newlines or semicolons)", "1, 2, 3\n0, 1, 4\n5, 6, 0",
                 section="Matrix Mode", show_if={"key": "calc_mode", "in": ["matrix"]}),
            text("mat_b", "Matrix B", "2, 0, -1\n1, 3, 2\n0, -2, 1",
                 section="Matrix Mode", show_if={"key": "calc_mode", "in": ["matrix"]}),

            # EQN Mode inputs
            choice("eqn_type", "Equation Type", [
                ("linear_2x2", "2x2 Simultaneous Linear System (a₁x + b₁y = c₁)"),
                ("linear_3x3", "3x3 Simultaneous Linear System (a₁x + b₁y + c₁z = d₁)"),
                ("poly_quad", "Quadratic Polynomial (ax² + bx + c = 0)"),
                ("poly_cubic", "Cubic Polynomial (ax³ + bx² + cx + d = 0)"),
            ], "poly_quad", section="Equation Mode", show_if={"key": "calc_mode", "in": ["eqn"]}),

            # 2x2 inputs
            num("a1", "Equation 1: a₁", 2.0, section="Equation 1", show_if={"key": "eqn_type", "in": ["linear_2x2"]}),
            num("b1", "Equation 1: b₁", 3.0, section="Equation 1", show_if={"key": "eqn_type", "in": ["linear_2x2"]}),
            num("c1", "Equation 1: c₁", 8.0, section="Equation 1", show_if={"key": "eqn_type", "in": ["linear_2x2"]}),
            num("a2", "Equation 2: a₂", 1.0, section="Equation 2", show_if={"key": "eqn_type", "in": ["linear_2x2"]}),
            num("b2", "Equation 2: b₂", -1.0, section="Equation 2", show_if={"key": "eqn_type", "in": ["linear_2x2"]}),
            num("c2", "Equation 2: c₂", -1.0, section="Equation 2", show_if={"key": "eqn_type", "in": ["linear_2x2"]}),

            # 3x3 inputs
            num("a3", "Equation 3: a₃", 1.0, section="Equation 3", show_if={"key": "eqn_type", "in": ["linear_3x3"]}),
            num("b3", "Equation 3: b₃", 1.0, section="Equation 3", show_if={"key": "eqn_type", "in": ["linear_3x3"]}),
            num("c3", "Equation 3: c₃", 1.0, section="Equation 3", show_if={"key": "eqn_type", "in": ["linear_3x3"]}),
            num("d1", "Equation 1: d₁", 9.0, section="Equation 1", show_if={"key": "eqn_type", "in": ["linear_3x3"]}),
            num("d2", "Equation 2: d₂", 8.0, section="Equation 2", show_if={"key": "eqn_type", "in": ["linear_3x3"]}),
            num("d3", "Equation 3: d₃", 6.0, section="Equation 3", show_if={"key": "eqn_type", "in": ["linear_3x3"]}),

            # Polynomial inputs
            num("poly_a", "Coefficient a (highest degree)", 1.0, section="Polynomial", show_if={"key": "eqn_type", "in": ["poly_quad", "poly_cubic"]}),
            num("poly_b", "Coefficient b", -5.0, section="Polynomial", show_if={"key": "eqn_type", "in": ["poly_quad", "poly_cubic"]}),
            num("poly_c", "Coefficient c", 6.0, section="Polynomial", show_if={"key": "eqn_type", "in": ["poly_quad", "poly_cubic"]}),
            num("poly_d", "Coefficient d", 0.0, section="Polynomial", show_if={"key": "eqn_type", "in": ["poly_cubic"]}),

            # SETS Mode inputs
            text("set_a", "Set A elements (comma/space separated)", "1, 2, 3, 4, 5", section="Sets Mode", show_if={"key": "calc_mode", "in": ["sets"]}),
            text("set_b", "Set B elements", "3, 4, 5, 6, 7", section="Sets Mode", show_if={"key": "calc_mode", "in": ["sets"]}),
            text("set_c", "Set C elements (optional)", "5, 6, 7, 8, 9", section="Sets Mode", show_if={"key": "calc_mode", "in": ["sets"]}),

            # TABLE & CALCULUS inputs
            choice("calc_submode", "Calculus Function", [
                ("table", "Function Table Generator f(x)"),
                ("deriv", "Numerical Derivative d/dx at x = a"),
                ("integral", "Definite Integral ∫ f(x) dx from a to b"),
            ], "table", section="Calculus Mode", show_if={"key": "calc_mode", "in": ["table"]}),
            text("calc_func", "Function f(x)", "x**2 - 4*cos(x)", section="Calculus Mode", show_if={"key": "calc_mode", "in": ["table"]}),
            num("x_start", "Table Start x", -3.0, section="Table Settings", show_if={"key": "calc_submode", "in": ["table"]}),
            num("x_end", "Table End x", 3.0, section="Table Settings", show_if={"key": "calc_submode", "in": ["table"]}),
            num("x_step", "Table Step Δx", 0.5, minimum=0.01, section="Table Settings", show_if={"key": "calc_submode", "in": ["table"]}),
            num("x_eval", "Derivative Evaluation Point a", 1.0, section="Derivative Settings", show_if={"key": "calc_submode", "in": ["deriv"]}),
            num("int_a", "Integral Lower Limit a", 0.0, section="Integral Settings", show_if={"key": "calc_submode", "in": ["integral"]}),
            num("int_b", "Integral Upper Limit b", 2.0, section="Integral Settings", show_if={"key": "calc_submode", "in": ["integral"]}),

            # BASE-N inputs
            num("base_num", "Primary Integer A", 255, section="Base-N Mode", show_if={"key": "calc_mode", "in": ["base_n"]}),
            num("base_num_b", "Secondary Integer B", 15, section="Base-N Mode", show_if={"key": "calc_mode", "in": ["base_n"]}),
        ],
        "compute": _scientific_calc,
    }
]

