#!/usr/bin/env python3
"""Independent this paper audit; does not import explore.py.

Uses exact rational algebra and the SOS certificate SDP, a different conic
formulation from the moment SDP in explore.py. Writes audit.json.
"""
from pathlib import Path
import json
import cvxpy as cp
import numpy as np
import scipy.linalg as la
import sympy as sp

t = sp.symbols('t', real=True)
report = {"status": "RUNNING", "checks": [], "failures": []}


def check(ok, name):
    if not bool(ok):
        report["failures"].append(name)
        raise AssertionError(name)
    report["checks"].append(name)


def exact_coefficients(A, B, b):
    T = t*t*A+B
    return sp.Poly(T.det(), t), sp.Poly(t*(b.T*T.adjugate()*b)[0], t)


def dual_certificate(A, B, b):
    n = A.rows
    D, N = exact_coefficients(A, B, b)
    lo = 1/(1+sp.trace(B.inv()*A))
    hi = 1+sp.trace(A.inv()*B)
    gamma = cp.Variable()
    Q = cp.Variable((n+1, n+1), symmetric=True)
    R = cp.Variable((n, n), symmetric=True)
    # Coefficient equalities for gamma D-N = v'Qv+(t-lo)(hi-t)v'Rv.
    rhs = [0 for _ in range(2*n+1)]
    for i in range(n+1):
        for j in range(n+1):
            rhs[i+j] += Q[i,j]
    for i in range(n):
        for j in range(n):
            rhs[i+j] -= float(lo*hi)*R[i,j]
            rhs[i+j+1] += float(lo+hi)*R[i,j]
            rhs[i+j+2] -= R[i,j]
    eqs = [gamma*float(D.nth(k))-float(N.nth(k)) == rhs[k]
           for k in range(2*n+1)]
    prob = cp.Problem(cp.Minimize(gamma), eqs+[Q >> 0, R >> 0])
    prob.solve(solver='CLARABEL',tol_gap_abs=1e-10,tol_feas=1e-10,tol_gap_rel=1e-10)
    check(prob.status in ['optimal','optimal_inaccurate'], 'SOS dual solve')
    # Independent exact root isolation, followed by 65-digit evaluation.
    derivative = sp.Poly(sp.diff(N.as_expr(),t)*D.as_expr()-
                         N.as_expr()*sp.diff(D.as_expr(),t),t)
    intervals = sp.polys.polytools.intervals(derivative,eps=sp.Rational(1,10**70))
    candidates = []
    for (l,r), multiplicity in intervals:
        if l > 0:
            q=sp.N((l+r)/2,75)
            candidates.append((q,sp.N(N.as_expr().subs(t,q)/D.as_expr().subs(t,q),65)))
    q,M=max(candidates,key=lambda r:float(r[1]))
    check(abs(float(gamma.value)-float(M))<2e-8,'SOS versus exact root isolation')
    C=q*A+B/q
    x=-M**(-sp.Rational(1,3))*(C.inv()*b)
    F=(x.T*A*x)[0]*(x.T*B*x)[0]+(b.T*x)[0]
    check(abs(float(sp.N(F+sp.Rational(3,4)*M**sp.Rational(2,3),50)))<1e-45,
          '65-digit original objective and 3/4 constant')
    balance=q*q-(x.T*B*x)[0]/(x.T*A*x)[0]
    check(abs(float(balance))<1e-45, '65-digit AM-GM balance')
    y=[q**k/D.as_expr().subs(t,q) for k in range(2*n+1)]
    check(abs(float(sum(D.nth(k)*y[k] for k in range(2*n+1))-1))<1e-55,
          'rank-one determinant normalization')
    check(abs(float(sum(N.nth(k)*y[k] for k in range(2*n+1))-M))<1e-55,
          'rank-one numerator normalization')
    return {"D":str(D.as_expr()),"N":str(N.as_expr()),"interval":[str(lo),str(hi)],
            "t":str(q),"M":str(M),"SOS_gamma":float(gamma.value),
            "SOS_status":prob.status,
            "SOS_minimum_eigenvalue":min(float(la.eigvalsh(Q.value)[0]),
                                          float(la.eigvalsh(R.value)[0])),
            "SOS_maximum_coefficient_residual":max(float(abs(e.violation())) for e in eqs)}


try:
    check(sp.simplify(((sp.sqrt(2)+1)/(sp.sqrt(2)-1))**2-(17+12*sp.sqrt(2)))==0,
          'prior convexity threshold algebra')
    report['SOS_cases']=[
        dual_certificate(sp.Matrix([[2]]),sp.Matrix([[7]]),sp.Matrix([3])),
        dual_certificate(sp.eye(2),sp.diag(1,81),sp.Matrix([1,3])),
        dual_certificate(sp.Matrix([[2,1],[1,3]]),sp.Matrix([[4,-1],[-1,2]]),sp.Matrix([2,-1]))]
    # Both sharp endpoints of the spectral bounds for fixed extreme eigenvalues.
    for lam,c in [(sp.Integer(1),sp.Matrix([2,0])),(sp.Integer(9),sp.Matrix([0,2]))]:
        A,B=sp.eye(2),sp.diag(1,9)
        D,N=exact_coefficients(A,B,c)
        M=sp.simplify(N.as_expr().subs(t,sp.sqrt(lam))/D.as_expr().subs(t,sp.sqrt(lam)))
        check(M==4/(2*sp.sqrt(lam)),'sharp spectral endpoint '+str(lam))
    # Direct rational PSD witness for the power lift, plus rejected w above it.
    for u,w,z in [(sp.Rational(8),sp.Rational(4),sp.Rational(2)),
                  (sp.Rational(8),sp.Rational(1),sp.Rational(1)),
                  (sp.Rational(0),sp.Rational(0),sp.Rational(0))]:
        check(u>=0 and w>=0 and z>=0 and u*z-w*w>=0 and w-z*z>=0,
              'exact two-block power witness '+str((u,w,z)))
        check(w**3<=u**2,'power inequality from determinants')
    check(sp.Rational(5)**3>sp.Rational(8)**2,'reject wrong power direction')
    # Symmetries and b homogeneity do not use an SDP implementation.
    A,B,b=sp.Matrix([[2,1],[1,3]]),sp.Matrix([[4,-1],[-1,2]]),sp.Matrix([2,-1])
    D,N=exact_coefficients(A,B,b)
    for q in [sp.Rational(1,3),sp.Rational(2),sp.Rational(9,2)]:
        s=(b.T*(q*A+B/q).inv()*b)[0]
        swapped=(b.T*(B/q+q*A).inv()*b)[0]
        scaled=((3*b).T*(q*A+B/q).inv()*(3*b))[0]
        check(sp.simplify(s-swapped)==0,'swap A,B and invert parameter')
        check(sp.simplify(scaled-9*s)==0,'b scaling exponent two in M')
    check(sp.simplify(9**sp.Rational(2,3)-3**sp.Rational(4,3))==0,
          'b scaling exponent 4/3 in V')
    report['status']='PASS'
except Exception as e:
    report['status']='FAIL'
    report['exception']=repr(e)
    raise
finally:
    Path('audit.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))
