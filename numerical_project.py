import numpy as np
import sympy as sp
import customtkinter as ctk
from tkinter import ttk, messagebox
from abc import ABC, abstractmethod

# -------------------------------------------------------------------
# 1. Logic Layer: Root Finding (Your Exact Logic)
# -------------------------------------------------------------------
class RootFinding(ABC):
    def __init__(self, f_str, tol=1e-6, max_iter=100):
        self.x_sym = sp.symbols('x')
        try:
            clean_eq = f_str.replace(' ', '')
            self.expr = sp.sympify(clean_eq)
            self.f = sp.lambdify(self.x_sym, self.expr)
        except Exception as e:
            raise ValueError(f"Invalid Equation: {e}")
        self.tol = tol        
        self.max_iter = max_iter
        self.iterations = []

    @abstractmethod
    def solve(self): pass

    def _record(self, **row):
        self.iterations.append(row)

class Bisection(RootFinding):
    def __init__(self, f_str, xl, xu, tol=1e-6, max_iter=100):
        super().__init__(f_str, tol, max_iter)
        self.xl, self.xu = xl, xu
    def solve(self):
        xl, xu = self.xl, self.xu
        if self.f(xl) * self.f(xu) > 0: raise ValueError("Invalid interval.")
        xr = None
        xr_old = None
        for i in range(1, self.max_iter + 1):
            xr_old = xr
            xr = (xl + xu) / 2
            error = abs((xr - xr_old) / xr) * 100 if xr_old is not None and xr != 0 else float("inf")
            self._record(iteration=i, xl=xl, xu=xu, xr=xr, f_xr=self.f(xr), error=error)
            if error < self.tol: return {"root": xr, "iterations": self.iterations, "converged": True}
            if self.f(xl) * self.f(xr) < 0: xu = xr
            else: xl = xr
        return {"root": xr, "iterations": self.iterations, "converged": False}

class FalsePosition(RootFinding):
    def __init__(self, f_str, xl, xu, tol=1e-6, max_iter=100):
        super().__init__(f_str, tol, max_iter)
        self.xl, self.xu = xl, xu
    def solve(self):
        xl, xu = self.xl, self.xu
        if self.f(xl) * self.f(xu) > 0: raise ValueError("Invalid interval.")
        xr = None
        xr_old = None
        for i in range(1, self.max_iter + 1):
            xr_old = xr
            f_xl, f_xu = self.f(xl), self.f(xu)
            xr = xu - (f_xu * (xl - xu) / (f_xl - f_xu))
            error = abs((xr - xr_old) / xr) * 100 if xr_old is not None and xr != 0 else float("inf")
            self._record(iteration=i, xl=xl, xu=xu, xr=xr, f_xr=self.f(xr), error=error)
            if error < self.tol: return {"root": xr, "iterations": self.iterations, "converged": True}
            if f_xl * self.f(xr) < 0: xu = xr
            else: xl = xr
        return {"root": xr, "iterations": self.iterations, "converged": False}

class Newton(RootFinding):
    def __init__(self, f_str, xi, tol=1e-6, max_iter=100):
        super().__init__(f_str, tol, max_iter)
        self.xi = xi
        self.f_prime = sp.lambdify(self.x_sym, sp.diff(self.expr, self.x_sym))
    def solve(self):
        xi = self.xi
        for i in range(1, self.max_iter + 1):
            f_x, f_px = self.f(xi), self.f_prime(xi)
            if f_px == 0: raise ValueError("Derivative is zero.")
            x_new = xi - (f_x / f_px)
            error = abs((x_new - xi) / x_new) * 100 if x_new != 0 else float("inf")
            self._record(iteration=i, xi=xi, f_xi=f_x, x_new=x_new, error=error)
            if error < self.tol: return {"root": x_new, "iterations": self.iterations, "converged": True}
            xi = x_new
        return {"root": xi, "iterations": self.iterations, "converged": False}

class SimpleFixedPoint(RootFinding):
    def __init__(self, g_str, xi, tol=1e-6, max_iter=100):
        super().__init__(g_str, tol, max_iter)
        self.xi = xi
    def solve(self):
        x = self.xi
        for i in range(1, self.max_iter + 1):
            x_new = self.f(x)
            error = abs((x_new - x) / x_new) * 100 if x_new != 0 else float("inf")
            self._record(iteration=i, x=x, g_x=x_new, error=error)
            if error < self.tol: return {"root": x_new, "iterations": self.iterations, "converged": True}
            x = x_new
        return {"root": x, "iterations": self.iterations, "converged": False}

class Secant(RootFinding):
    def __init__(self, f_str, x_minus_1, x0, tol=1e-6, max_iter=100):
        super().__init__(f_str, tol, max_iter)
        self.x_prev, self.x_curr = x_minus_1, x0
    def solve(self):
        x_p, x_c = self.x_prev, self.x_curr
        for i in range(1, self.max_iter + 1):
            f_p, f_c = self.f(x_p), self.f(x_c)
            if (f_c - f_p) == 0: break
            x_n = x_c - (f_c * (x_p - x_c)) / (f_p - f_c)
            error = abs((x_n - x_c) / x_n) * 100 if x_n != 0 else float("inf")
            self._record(iteration=i, x_prev=x_p, x_curr=x_c, x_next=x_n, error=error)
            if error < self.tol: return {"root": x_n, "iterations": self.iterations, "converged": True}
            x_p, x_c = x_c, x_n
        return {"root": x_c, "iterations": self.iterations, "converged": False}

# -------------------------------------------------------------------
# 2. Logic Layer: Linear Systems (Your Exact Logic)
# -------------------------------------------------------------------
class LinearSystem:
    def __init__(self): self.steps = []
    def _record(self, description, matrix_state):
        state = matrix_state.tolist() if isinstance(matrix_state, np.ndarray) else matrix_state
        self.steps.append({"description": description, "matrix_state": state})

class GaussElimination(LinearSystem):
    def __init__(self, A, B):
        super().__init__()
        self.A, self.B = np.array(A, dtype=float), np.array(B, dtype=float).flatten()
    def solve(self):
        n = len(self.A)
        M = np.column_stack((self.A, self.B))
        self._record("Initial augmented matrix", M.copy())
        multipliers = {}
        for col in range(n):
            pivot = M[col, col]
            if np.isclose(pivot, 0.0): raise ValueError("Zero pivot.")
            for row in range(col + 1, n):
                m = M[row, col] / pivot
                multipliers[(row, col)] = m
                M[row, col:] -= m * M[col, col:]
                self._record(f"Eliminate col {col+1}, row {row+1}", M.copy())
        x = np.zeros(n)
        for i in range(n - 1, -1, -1):
            x[i] = (M[i, n] - np.dot(M[i, i + 1 : n], x[i + 1 : n])) / M[i, i]
        self._record("Solution vector x", x)
        return {"solution": x.tolist(), "steps": self.steps, "upper": M.tolist(), "multipliers": multipliers}

class GaussJordan(LinearSystem):
    def __init__(self, A, B):
        super().__init__()
        self.A, self.B = np.array(A, dtype=float), np.array(B, dtype=float).flatten()
    def solve(self):
        n = len(self.A)
        M = np.column_stack((self.A, self.B))
        self._record("Initial matrix", M.copy())
        for col in range(n):
            pivot = M[col, col]
            if np.isclose(pivot, 0.0): raise ValueError("Zero pivot.")
            M[col, col:] /= pivot
            for row in range(n):
                if row != col:
                    factor = M[row, col]
                    M[row, col:] -= factor * M[col, col:]
            self._record(f"Normalize col {col+1}", M.copy())
        x = M[:, n]
        self._record("Solution vector x", x)
        return {"solution": x.tolist(), "steps": self.steps}

class GaussJordanPivot(LinearSystem):
    def __init__(self, A, B):
        super().__init__()
        self.A, self.B = np.array(A, dtype=float), np.array(B, dtype=float).flatten()
    def solve(self):
        n = len(self.A)
        M = np.column_stack((self.A, self.B))
        self._record("Initial augmented matrix", M.copy())
        for col in range(n):
            max_row = np.argmax(np.abs(M[col:, col])) + col
            if max_row != col:
                M[[col, max_row]] = M[[max_row, col]]
                self._record(f"Swap R{col+1} and R{max_row+1}", M.copy())
            pivot = M[col, col]
            if abs(pivot) < 1e-12: raise ValueError("Matrix is singular.")
            M[col, col:] /= pivot
            for row in range(n):
                if row != col:
                    M[row, col:] -= M[row, col] * M[col, col:]
            self._record(f"Eliminate col {col+1}", M.copy())
        x = M[:, n]
        self._record("Solution vector x", x)
        return {"solution": x.tolist(), "steps": self.steps}

class LUDecomposition(LinearSystem):
    def __init__(self, A, B):
        super().__init__()
        self.A, self.B = np.array(A, dtype=float), np.array(B, dtype=float).flatten()
    def solve(self):
        ge = GaussElimination(self.A, self.B)
        res = ge.solve()
        self.steps = res['steps']
        return {"solution": res['solution'], "steps": self.steps}

class CramersRule(LinearSystem):
    def __init__(self, A, B):
        super().__init__()
        self.A, self.B = np.array(A, dtype=float), np.array(B, dtype=float).flatten()
    def solve(self):
        det_A = np.linalg.det(self.A)
        if np.isclose(det_A, 0.0): raise ValueError("Singular matrix.")
        x = []
        for i in range(len(self.A)):
            Ai = self.A.copy()
            Ai[:, i] = self.B
            det_Ai = np.linalg.det(Ai)
            x.append(det_Ai / det_A)
            self._record(f"Matrix Ai for X{i+1}", Ai)
        return {"solution": x, "steps": self.steps}

# -------------------------------------------------------------------
# 3. GUI Layer: The Navy Design
# -------------------------------------------------------------------
class NumericalApp(ctk.CTk):
    def __init__(self):
        super().__init__()
        self.title("Numerical Methods Master - Mido Edition")
        self.geometry("1200x850")
        self.navy_bg, self.navy_light = "#0A192F", "#112240"
        self.configure(fg_color=self.navy_bg)

        self.grid_columnconfigure(1, weight=1)
        self.grid_rowconfigure(0, weight=1)

        # Sidebar
        self.sidebar = ctk.CTkFrame(self, width=220, corner_radius=0, fg_color="#020c1b")
        self.sidebar.grid(row=0, column=0, sticky="nsew")
        ctk.CTkLabel(self.sidebar, text="METHODS", font=("Arial", 20, "bold"), text_color="white").pack(pady=30)

        self.cat_menu = ctk.CTkOptionMenu(self.sidebar, values=["Root Finding", "Linear Equations"], command=self.switch_cat)
        self.cat_menu.pack(pady=10, padx=20, fill="x")

        self.method_var = ctk.StringVar()
        self.method_container = ctk.CTkFrame(self.sidebar, fg_color="transparent")
        self.method_container.pack(fill="x", pady=10)

        # Main view
        self.main_view = ctk.CTkFrame(self, corner_radius=15, fg_color=self.navy_bg)
        self.main_view.grid(row=0, column=1, padx=20, pady=20, sticky="nsew")

        self.input_frame = ctk.CTkFrame(self.main_view, fg_color="transparent")
        self.input_frame.pack(fill="x", padx=30, pady=20)

        self.display_frame = ctk.CTkFrame(self.main_view, fg_color=self.navy_light)
        self.display_frame.pack(fill="both", expand=True, padx=30, pady=10)

        self.tree = ttk.Treeview(self.display_frame)
        self.steps_text = ctk.CTkTextbox(self.display_frame, fg_color=self.navy_light, text_color="white", font=("Consolas", 12))
        
        self.res_lab = ctk.CTkLabel(self.main_view, text="Result: --", font=("Arial", 18, "bold"), text_color="#64ffda")
        self.res_lab.pack(pady=20)

        self.switch_cat("Root Finding")

    def switch_cat(self, cat):
        for w in self.method_container.winfo_children(): w.destroy()
        if cat == "Root Finding":
            methods = ["Bisection", "False Position", "Simple Fixed Point", "Newton", "Secant"]
        else:
            methods = ["Gauss Elimination", "Gauss Jordan", "Gauss Jordan Pivot", "LU Decomposition", "Cramer's Rule"]
        self.method_var.set(methods[0])
        for m in methods:
            ctk.CTkRadioButton(self.method_container, text=m, variable=self.method_var, value=m, command=self.setup_inputs, text_color="white").pack(pady=10, padx=25, anchor="w")
        self.setup_inputs()

    def setup_inputs(self):
        for w in self.input_frame.winfo_children(): w.destroy()
        m = self.method_var.get()
        if self.cat_menu.get() == "Root Finding":
            self.eq_in = self.create_in("Equation f(x):", "-2+7*x-5*x**2+6*x**3", 0)
            self.err_in = self.create_in("Error εa %:", "0.001", 1)
            if m in ["Bisection", "False Position"]:
                self.p1_in = self.create_in("xl:", "0", 2)
                self.p2_in = self.create_in("xu:", "1", 3)
            elif m in ["Simple Fixed Point", "Newton"]:
                self.p1_in = self.create_in("x0:", "0", 2)
            elif m == "Secant":
                self.p1_in = self.create_in("x-1:", "0", 2)
                self.p2_in = self.create_in("x0:", "1", 3)
        else:
            grid = ctk.CTkFrame(self.input_frame, fg_color="transparent")
            grid.pack()
            self.cells = [[ctk.CTkEntry(grid, width=75, fg_color=self.navy_light) for j in range(4)] for i in range(3)]
            for i in range(3):
                for j in range(4): self.cells[i][j].grid(row=i, column=j, padx=5, pady=5)
            # Default values (Image example)
            vals = [[2, 1, -1, 1], [5, 2, 2, -4], [3, 1, 1, 5]]
            for i in range(3):
                for j in range(4): self.cells[i][j].insert(0, str(vals[i][j]))
        
        ctk.CTkButton(self.input_frame, text="SOLVE SYSTEM", command=self.run, fg_color="#1f538d").pack(pady=15)

    def create_in(self, lbl, ph, r):
        f = ctk.CTkFrame(self.input_frame, fg_color="transparent")
        f.pack(fill="x", pady=2)
        ctk.CTkLabel(f, text=lbl, width=120, text_color="white").pack(side="left")
        e = ctk.CTkEntry(f, placeholder_text=ph, width=300, fg_color=self.navy_light); e.pack(side="left", padx=10)
        return e

    def run(self):
        try:
            m = self.method_var.get()
            if self.cat_menu.get() == "Root Finding":
                self.steps_text.pack_forget(); self.tree.pack(fill="both", expand=True)
                tol = float(self.err_in.get())
                mapping = {"Bisection": Bisection, "False Position": FalsePosition, "Newton": Newton, "Simple Fixed Point": SimpleFixedPoint, "Secant": Secant}
                if m in ["Bisection", "False Position", "Secant"]:
                    obj = mapping[m](self.eq_in.get(), float(self.p1_in.get()), float(self.p2_in.get()), tol=tol)
                else:
                    obj = mapping[m](self.eq_in.get(), float(self.p1_in.get()), tol=tol)
                res = obj.solve()
                self.update_tree(res['iterations'])
                self.res_lab.configure(text=f"Final Root: {res['root']:.6f}")
            else:
                self.tree.pack_forget(); self.steps_text.pack(fill="both", expand=True)
                A = [[float(self.cells[i][j].get()) for j in range(3)] for i in range(3)]
                B = [float(self.cells[i][3].get()) for i in range(3)]
                mapping = {"Gauss Elimination": GaussElimination, "Gauss Jordan": GaussJordan, "Gauss Jordan Pivot": GaussJordanPivot, "LU Decomposition": LUDecomposition, "Cramer's Rule": CramersRule}
                res = mapping[m](A, B).solve()
                self.steps_text.delete("1.0", "end")
                for s in res['steps']: self.steps_text.insert("end", f"> {s['description']}:\n{np.array(s['matrix_state']).round(4)}\n\n")
                self.res_lab.configure(text=f"Solution: {res['solution']}")
        except Exception as e: messagebox.showerror("Error", str(e))

    def update_tree(self, data):
        for i in self.tree.get_children(): self.tree.delete(i)
        self.tree["columns"] = list(data[0].keys())
        self.tree["show"] = "headings"
        for c in self.tree["columns"]: self.tree.heading(c, text=c.upper()); self.tree.column(c, width=100, anchor="center")
        for r in data: self.tree.insert("", "end", values=[f"{v:.4f}" if isinstance(v, float) else v for v in r.values()])

if __name__ == "__main__":
    NumericalApp().mainloop()