"""LP solver of the grid model: Gurobi by default (decided by Lukas 2026-11-05: "use Gurobi for every run"), HiGHS as
fallback where no Gurobi licence is available. Licences: named-user on Lukas's Mac (~/gurobi.lic); on KiRegio since
2026-11-20 an academic WLS licence in ~/gurobi.lic (works on the compute node; gurobipy 13.0.3 in the server's .venv).

- SOLVER: "gurobi" if gurobipy finds a licence, else "highs"; force one with the environment variable GRID_SOLVER.
- PYPSA_KW: keyword arguments for PyPSA's n.optimize (market_run.py, redispatch.py).
- LP: the hand-built LPs of n1_redispatch.py and zonal_fb.py (columns with bounds and costs, rows lo ≤ A x ≤ hi,
  minimise), with columns and rows added later and re-solved from the previous basis. Row duals follow HiGHS's sign
  convention (d objective / d row bound), so the price code is the same for both solvers.
"""
import logging
import os

import numpy as np
import scipy.sparse as sp

logging.getLogger("gurobipy").setLevel(logging.WARNING)


def threads() -> int | None:
    """Solver threads (2026-11-24, KiRegio CPU-use warning: Gurobi's own default kept only ~1.9 of 4 CPUs busy in the
    zone markets): GRID_THREADS (n1_redispatch.py sets CPUs / workers for its worker processes), else the Slurm job's
    CPUs (SLURM_CPUS_PER_TASK); None outside Slurm (the solver's default, e.g. on the Mac)."""
    v = os.environ.get("GRID_THREADS") or os.environ.get("SLURM_CPUS_PER_TASK")
    return int(v) if v else None


def _gurobi_env():
    try:
        import gurobipy as gp
        env = gp.Env(empty=True)
        env.setParam("OutputFlag", 0)
        env.start()  # fails without a licence
        return env
    except Exception:
        return None


_ENV = None if os.environ.get("GRID_SOLVER") == "highs" else _gurobi_env()
SOLVER = "gurobi" if _ENV is not None else "highs"
assert os.environ.get("GRID_SOLVER") in (None, "", SOLVER), f"GRID_SOLVER={os.environ['GRID_SOLVER']} not available"
PYPSA_KW = dict(solver_name="gurobi", OutputFlag=0) if SOLVER == "gurobi" else dict(solver_name="highs",
                                                                                     log_to_console=False)
if threads():
    PYPSA_KW["Threads" if SOLVER == "gurobi" else "threads"] = threads()


class LP:
    """min cost·x  s.t.  row_lo ≤ A x ≤ row_hi,  lo ≤ x ≤ hi  (A sparse)."""

    def __init__(self, a: sp.spmatrix, cost, lo, hi, row_lo, row_hi):
        self.n_cols, self.n_rows = a.shape[1], 0
        if SOLVER == "gurobi":
            import gurobipy as gp
            self.gp = gp
            self.m = gp.Model(env=_ENV)
            if threads():
                self.m.setParam("Threads", threads())
            self.m.Params.Method = 1  # dual simplex: re-solves after adding rows start from the previous basis
            self.v = self.m.addMVar(self.n_cols, lb=lo, ub=hi, obj=cost).tolist()
            self.c = []  # one entry per row: Constr, in row order
        else:
            import highspy
            self.hs = highspy
            lp = highspy.HighsLp()
            lp.num_col_ = self.n_cols
            lp.col_cost_, lp.col_lower_, lp.col_upper_ = np.asarray(cost), np.asarray(lo), np.asarray(hi)
            lp.num_row_ = 0
            self.h = highspy.Highs()
            self.h.setOptionValue("output_flag", False)
            self.h.passModel(lp)
        a = sp.csr_matrix(a)
        self.add_rows(row_lo, row_hi, a.indptr[:-1], a.indices, a.data)

    def add_cols(self, n: int, cost, lo, hi) -> int:
        """Add n columns without matrix entries; returns the index of the first."""
        first = self.n_cols
        if SOLVER == "gurobi":
            self.v += self.m.addMVar(n, lb=lo, ub=hi, obj=cost).tolist()
        else:
            self.h.addCols(n, np.asarray(cost, float), np.asarray(lo, float), np.asarray(hi, float), 0,
                           np.array([], dtype=np.int32), np.array([], dtype=np.int32), np.array([], dtype=np.float64))
        self.n_cols += n
        return first

    def add_rows(self, lo, hi, starts, idx, val) -> None:
        """Rows lo ≤ Σ val·x[idx] ≤ hi in CSR form (starts = first entry of each row)."""
        lo, hi = np.asarray(lo, float), np.asarray(hi, float)
        n = len(lo)
        if n == 0:
            return
        idx, val = np.asarray(idx, np.int64), np.asarray(val, float)
        if SOLVER == "gurobi":
            gp = self.gp
            ptr = np.append(np.asarray(starts, np.int64), len(idx))
            a = sp.csr_matrix((val, idx, ptr), shape=(n, self.n_cols))
            x = gp.MVar.fromlist(self.v)
            rows = np.empty(n, dtype=object)
            eq, le, ge = lo == hi, np.isinf(lo) & ~np.isinf(hi), np.isinf(hi) & ~np.isinf(lo)
            rng = ~(eq | le | ge)
            for mask, sense, rhs in ((eq, "=", hi), (le, "<", hi), (ge, ">", lo)):
                if mask.any():
                    rows[mask] = self.m.addMConstr(a[mask], x, sense, rhs[mask]).tolist()
            if rng.any():  # ranged rows: A x − s = 0 with lo ≤ s ≤ hi (its dual is the dual of the range)
                k = np.flatnonzero(rng)
                s = self.m.addMVar(len(k), lb=lo[k], ub=hi[k])
                rows[k] = self.m.addMConstr(sp.hstack([a[k], -sp.identity(len(k))]).tocsr(),
                                            gp.MVar.fromlist(self.v + s.tolist()), "=", np.zeros(len(k))).tolist()
            self.c += rows.tolist()
        else:
            self.h.addRows(n, lo, hi, len(idx), np.asarray(starts, np.int32), idx.astype(np.int32), val)
        self.n_rows += n

    def solve(self, label: str = "") -> np.ndarray:
        if SOLVER == "gurobi":
            GRB = self.gp.GRB
            self.m.optimize()
            if self.m.Status != GRB.OPTIMAL:  # numerical trouble of the warm start: barrier from scratch
                print(f"  {label}: Gurobi status {self.m.Status}, solving again with barrier", flush=True)
                self.m.reset()
                self.m.Params.Method = 2
                self.m.optimize()
                self.m.Params.Method = 1
            assert self.m.Status == GRB.OPTIMAL, f"{label}: Gurobi status {self.m.Status}"
            return np.array(self.m.getAttr("X", self.v))
        hs = self.hs
        self.h.run()
        if self.h.getModelStatus() != hs.HighsModelStatus.kOptimal:
            print(f"  {label}: {self.h.getModelStatus()}, solving again with the interior point method", flush=True)
            self.h.clearSolver()
            self.h.setOptionValue("solver", "ipm")
            self.h.run()
            self.h.setOptionValue("solver", "choose")
        assert self.h.getModelStatus() == hs.HighsModelStatus.kOptimal, f"{label}: {self.h.getModelStatus()}"
        return np.array(self.h.getSolution().col_value)

    def row_dual(self) -> np.ndarray:
        if SOLVER == "gurobi":
            return np.array(self.m.getAttr("Pi", self.c)) if self.c else np.zeros(0)
        return np.array(self.h.getSolution().row_dual)
