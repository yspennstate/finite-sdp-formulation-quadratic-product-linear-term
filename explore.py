#!/usr/bin/env python3
"""Reproducible checks for this paper. Numerical checks are not proofs.

Requires numpy, scipy, sympy, cvxpy (CLARABEL). Writes checks.json.
"""
import json
import warnings
from pathlib import Path

import cvxpy as cp
import numpy as np
import scipy.linalg as la
from scipy.optimize import minimize, minimize_scalar
from numpy.polynomial import Polynomial as Poly
import sympy as sp

RNG = np.random.default_rng(3560820)
REPORT = {"seed": 3560820, "failures": []}


def require(ok, description):
    if not bool(ok):
        REPORT["failures"].append(description)
        raise AssertionError(description)


def fun(x, A, B, b):
    return float((x @ A @ x) * (x @ B @ x) + b @ x)


def grad(x, A, B, b):
    return 2 * ((x @ B @ x) * (A @ x) + (x @ A @ x) * (B @ x)) + b


def spectral(A, B, b):
    lam, Q = la.eigh(B, A)
    c = Q.T @ b
    return lam, c


def scalar_data(A, B, b):
    lam, c = spectral(A, B, b)
    D = Poly([1.0])
    for v in lam:
        D *= Poly([v, 0, 1])
    N = Poly([0.0])
    for i in range(len(lam)):
        term = Poly([0.0, c[i] ** 2])
        for j in range(len(lam)):
            if j != i:
                term *= Poly([lam[j], 0, 1])
        N += term
    return lam, c, D, N


def scalar_global(A, B, b):
    """Enumerate the degree <=2n-1 polynomial in z=t^2."""
    lam, c, D, N = scalar_data(A, B, b)
    P = Poly([0.0])
    for i in range(len(lam)):
        term = c[i] ** 2 * Poly([lam[i], -1.0])
        for j in range(len(lam)):
            if j != i:
                term *= Poly([lam[j], 1]) ** 2
        P += term
    roots = P.roots()
    ts = [float(np.sqrt(r.real)) for r in roots
          if abs(r.imag) < 1e-6 * max(1, abs(r.real)) and r.real > 0]
    # Endpoints ensure repeated roots/proportional cases remain checked.
    ts += [float(np.sqrt(lam[0])), float(np.sqrt(lam[-1]))]
    s = lambda t: float(np.sum(c * c * t / (t * t + lam)))
    t = max(ts, key=s)
    M = s(t)
    x = -M ** (-1 / 3) * la.solve(t * A + B / t, b)
    return t, M, x, ts


def interval(A, B):
    return (1 / (1 + np.trace(la.solve(B, A))),
            1 + np.trace(la.solve(A, B)))


def sdp(A, B, b, use_trace_interval=False):
    """Scale t without translation, keeping positive denominator coefficients."""
    n = len(b)
    lam, c, D, N = scalar_data(A, B, b)
    if use_trace_interval:
        lo, hi = interval(A, B)
    else:
        # Strictly enlarged spectral interval, also valid for proportional data.
        lo, hi = .9 * np.sqrt(lam[0]), 1.1 * np.sqrt(lam[-1])
    tscale = float((lam[0]*lam[-1])**.25)
    q = Poly([0., tscale])
    rlo, rhi = lo/tscale, hi/tscale
    Dt, Nt = D(q), N(q)
    scale = float(D(np.sqrt(lam[0])))
    dc = np.pad(Dt.coef / scale, (0, 2*n+1-len(Dt.coef)))
    nc = np.pad(Nt.coef / scale, (0, 2*n+1-len(Nt.coef)))
    y = cp.Variable(2*n+1)
    u, w, z = cp.Variable(), cp.Variable(), cp.Variable()
    H = cp.bmat([[y[i+j] for j in range(n+1)] for i in range(n+1)])
    K = cp.bmat([[-y[i+j+2]+(rlo+rhi)*y[i+j+1]-rlo*rhi*y[i+j] for j in range(n)] for i in range(n)])
    T = cp.bmat([[u, w], [w, z]])
    U = cp.bmat([[w, z], [z, 1.]])
    cons = [dc @ y == 1, u == nc @ y, H >> 0, K >> 0, T >> 0, U >> 0]
    prob = cp.Problem(cp.Minimize(-.75*w), cons)
    with warnings.catch_warnings(record=True) as caught:
        prob.solve(solver="CLARABEL", tol_gap_abs=2e-9,
                   tol_feas=2e-9, tol_gap_rel=2e-9, max_iter=400)
    require(prob.status in ["optimal", "optimal_inaccurate"], "SDP solve status")
    residual = max(abs(dc @ y.value - 1), abs(u.value - nc @ y.value))
    mineig = min(np.linalg.eigvalsh(M.value)[0] for M in [H, K, T, U])
    return {"value": float(prob.value), "u": float(u.value),
            "status": prob.status, "equality_residual": float(residual),
            "minimum_eigenvalue": float(mineig),
            "warnings": [str(v.message) for v in caught]}


def exact_checks():
    t = sp.symbols("t", real=True)
    A, B, b = sp.eye(2), sp.diag(1, 81), sp.Matrix([1, 3])
    T = t*t*A+B
    D, N = sp.expand(T.det()), sp.expand(t*(b.T*T.adjugate()*b)[0])
    require(sp.expand(sp.Rational(5, 8)*D-N-
                      sp.Rational(5, 8)*(t*t-8*t+9)**2) == 0,
            "exact global SOS certificate")
    require(sp.expand(sp.diff(N, t)*D-N*sp.diff(D, t) +
            10*(t*t-9)*(t**4-46*t*t+81)) == 0, "exact derivative factorization")
    roots = [4-sp.sqrt(7), sp.Integer(3), 4+sp.sqrt(7)]
    vals = [sp.simplify(N.subs(t, r)/D.subs(t, r)) for r in roots]
    require(vals == [sp.Rational(5, 8), sp.Rational(3, 5), sp.Rational(5, 8)],
            "exact stationary values")
    x1, x2 = sp.symbols("x1 x2")
    F = (x1*x1+x2*x2)*(x1*x1+81*x2*x2)+x1+3*x2
    hessdet = sp.hessian(F, (x1, x2)).subs({x1:3, x2:1}).det()
    require(hessdet == -302400, "exact Hessian nonconvexity witness")
    m = [sp.simplify(sum(r**k/D.subs(t,r) for r in [roots[0], roots[2]])/2)
         for k in range(5)]
    mean = sp.simplify(m[1]/m[0])
    mean_s = sp.simplify(N.subs(t,mean)/D.subs(t,mean))
    require(mean_s < sp.Rational(5,8), "mean of optimal moments is not optimizer")
    H = sp.Matrix(3,3,lambda i,j:m[i+j])
    require(H.rank() == 2, "optimal moment matrix need not have rank one")
    # Exact determinant/adjugate identities for a noncommuting rational pair.
    A2, B2, b2 = sp.Matrix([[2,1],[1,3]]), sp.Matrix([[4,-1],[-1,2]]), sp.Matrix([2,-1])
    T2 = t*t*A2+B2
    D2, N2 = sp.expand(T2.det()), sp.expand(t*(b2.T*T2.adjugate()*b2)[0])
    for r in [sp.Rational(1,3),sp.Integer(1),sp.Rational(7,2)]:
        require(sp.simplify(N2.subs(t,r)/D2.subs(t,r)-
                           (b2.T*(r*A2+B2/r).inv()*b2)[0]) == 0,
                "rational determinant identity")
    # Scalar/proportional closed form: k r^4 + linear.
    a, bb, c = sp.Integer(2), sp.Integer(7), sp.Integer(3)
    xs = -(c/(4*a*bb))**sp.Rational(1,3)
    M = c*c/(2*sp.sqrt(a*bb))
    require(sp.simplify(a*bb*xs**4+c*xs+
                       sp.Rational(3,4)*M**sp.Rational(2,3)) == 0,
            "n=1 exact constants")
    return {"D":str(D),"N":str(N),"certificate":"(5/8)*(t^2-8*t+9)^2",
            "stationary_t":[str(x) for x in roots],
            "stationary_s":[str(x) for x in vals],
            "optimal_value":"-3*5^(2/3)/16", "hessian_determinant":int(hessdet),
            "optimal_mixture_mean":str(mean), "s_at_mean":str(mean_s),
            "optimal_mixture_rank":2,
            "noncommuting_D":str(D2),"noncommuting_N":str(N2)}


def random_checks():
    records=[]
    for n in [1,2,3,4,6]:
        for rep in range(6):
            G,J=RNG.normal(size=(n,n)),RNG.normal(size=(n,n))
            A,B=G.T@G+np.eye(n),J.T@J+np.eye(n)
            b=RNG.normal(size=n)
            t,M,x,ts=scalar_global(A,B,b)
            value=-.75*M**(2/3)
            lam,c=spectral(A,B,b)
            lo,hi=interval(A,B)
            require(lo < np.sqrt(lam[0]) and hi > np.sqrt(lam[-1]),
                    "rational trace interval")
            require(abs(fun(x,A,B,b)-value)<2e-8*max(1,abs(value)),"primal value identity")
            require(la.norm(grad(x,A,B,b))<2e-6*max(1,la.norm(b)),"recovery gradient")
            require(abs(t*t-(x@B@x)/(x@A@x))<2e-5*max(1,t*t),"AM-GM balance")
            beta=float(b@la.solve(A,b))
            lowerM,upperM=beta/(2*np.sqrt(lam[-1])),beta/(2*np.sqrt(lam[0]))
            require(lowerM-1e-10<=M<=upperM+1e-10,"spectral scalar bounds")
            # Check both inequality directions after the decreasing power map,
            # and the original feasible-point/lift upper bound away from optima.
            require(-.75*upperM**(2/3)-1e-10 <= value <=
                    -.75*lowerM**(2/3)+1e-10,"spectral bounds on original value")
            for trial_t in [lo, float((lam[0]*lam[-1])**.25), hi]:
                st=float(b@la.solve(trial_t*A+B/trial_t,b))
                xt=-st**(-1/3)*la.solve(trial_t*A+B/trial_t,b)
                ft=fun(xt,A,B,b)
                lift=-.75*st**(2/3)
                require(value-1e-8*max(1,abs(value))<=ft<=
                        lift+1e-8*max(1,abs(lift)),"feasible point and lift bounds")
            # A separate dense logarithmic mesh verifies enumeration globally.
            grid=np.geomspace(np.sqrt(lam[0])*.5,np.sqrt(lam[-1])*2,4001)
            mesh=max(float(np.sum(c*c*q/(q*q+lam))) for q in grid)
            require(mesh<=M+1e-8*max(1,M),"independent scalar mesh")
            # Independent original-space multistart, plus the recovered point.
            direct=[]
            for start in [x]+[RNG.normal(size=n) for _ in range(8)]:
                opt=minimize(fun,start,args=(A,B,b),jac=grad,method="BFGS",
                             options={"gtol":1e-10,"maxiter":800})
                direct.append(float(opt.fun))
            err=abs(min(direct)-value)
            require(err<1e-7*max(1,abs(value)),"original-space multistart")
            rec={"n":n,"rep":rep,"value":value,"t":t,"M":M,
                 "recovery_error":abs(fun(x,A,B,b)-value),"direct_error":err,
                 "scalar_bounds":[lowerM,upperM]}
            if n<=4 and rep<2:
                rec["sdp"]=sdp(A,B,b)
                se=abs(rec["sdp"]["value"]-value)
                require(se<2e-6*max(1,abs(value)),"same-value SDP")
            if n<=3 and rep==0:
                rec["trace_interval_sdp"]=sdp(A,B,b,True)
                require(abs(rec["trace_interval_sdp"]["value"]-value)<2e-5*max(1,abs(value)),
                        "trace-interval SDP")
            records.append(rec)
    return records


def edge_checks():
    out=[]
    instances=[("two_minima",np.eye(2),np.diag([1.,81.]),np.array([1.,3.])),
               ("proportional",np.array([[2.,.3],[.3,1.]]),
                7*np.array([[2.,.3],[.3,1.]]),np.array([1.,-2.])),
               ("inactive_eigenspaces",np.eye(3),np.diag([1.,4.,9.]),np.array([0.,2.,0.])),
               ("zero_b_extension",np.eye(2),np.diag([1.,3.]),np.zeros(2))]
    for name,A,B,b in instances:
        result=sdp(A,B,b)
        if np.any(b):
            t,M,x,_=scalar_global(A,B,b)
            val=-.75*M**(2/3)
            if name=="proportional":
                beta=b@la.solve(A,b)
                expected=-3/4**(4/3)*beta**(2/3)/7**(1/3)
                require(abs(val-expected)<1e-10,"proportional closed formula")
        else:
            val=0.
        require(abs(result["value"]-val)<5e-6,"edge SDP: "+name)
        out.append({"case":name,"expected_value":val,"sdp":result})
    # Cone projection: both implications, including the zero edge.
    for u in [0.,1e-9,.1,1.,1e6]:
        for fraction in [0.,.3,1.]:
            w=fraction*u**(2/3)
            z=np.sqrt(w)
            require(w*w<=u*z+1e-8*max(1,u*z),"two-block power cone")
    return out


def angle_check():
    """Independent 2D radial elimination, no rational-function reduction."""
    A,B,b=np.eye(2),np.diag([1.,81.]),np.array([1.,3.])
    def val(theta):
        d=np.array([np.cos(theta),np.sin(theta)])
        k=(d@A@d)*(d@B@d)
        r=np.cbrt(-(b@d)/(4*k))
        return fun(r*d,A,B,b)
    grid=np.linspace(0,2*np.pi,4001)
    candidates=[]
    for i in range(1,len(grid)-1):
        if val(grid[i])<=val(grid[i-1]) and val(grid[i])<=val(grid[i+1]):
            opt=minimize_scalar(val,bounds=(grid[i-1],grid[i+1]),method="bounded",
                                options={"xatol":1e-14})
            candidates.append(float(opt.fun))
    expected=-3*5**(2/3)/16
    require(abs(min(candidates)-expected)<1e-12,"independent angle/radial check")
    return {"expected":expected,"local_values":candidates}


if __name__ == "__main__":
    try:
        REPORT["exact"]=exact_checks()
        REPORT["random"]=random_checks()
        REPORT["edges"]=edge_checks()
        REPORT["independent_angle"]=angle_check()
        REPORT["status"]="PASS"
    except Exception as e:
        REPORT["status"]="FAIL"
        REPORT["exception"]=repr(e)
        raise
    finally:
        Path("checks.json").write_text(json.dumps(REPORT,indent=2)+"\n")
        print(json.dumps({k:v for k,v in REPORT.items() if k not in ["random","edges"]},indent=2))
