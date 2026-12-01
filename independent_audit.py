#!/usr/bin/env python3
"""Independent hostile audit, independent verification. Standalone verification script.
Run: OPENBLAS_NUM_THREADS=1 python3 independent_audit.py > independent_audit.txt 2>&1
Dependencies: numpy scipy sympy mpmath cvxpy/CLARABEL.
Exact assertions and high precision checks are distinguished from numerical SDPs.
A failed floating point conic solve is not a mathematical counterexample.
"""
from pathlib import Path
import hashlib, json, math, time, warnings
import numpy as np
import scipy.linalg as la
from scipy.optimize import minimize
import sympy as s
import mpmath as mp
import cvxpy as cp
from numpy.polynomial import Polynomial as P
from numpy.polynomial import chebyshev as ch
mp.mp.dps = 90
RNG = np.random.default_rng(35620261201)
t, v = s.symbols('t v')
REPORT = {'seed':35620261201, 'exact_checks':[], 'cases':[], 'failures':[]}
START = time.time()

def check(ok, label):
    if not bool(ok):
        REPORT['failures'].append(label)
        raise AssertionError(label)
    REPORT['exact_checks'].append(label)

def mm(x):
    return mp.mpf(str(s.N(x,95)))

def matrix_json(M):
    return [[str(M[i,j]) for j in range(M.cols)] for i in range(M.rows)]

def exact_example():
    A,B,b=s.eye(2),s.diag(1,81),s.Matrix([1,3])
    K=t*t*A+B
    D=s.Poly(K.det(),t); N=s.Poly(t*(b.T*K.adjugate()*b)[0],t)
    q=t*t-8*t+9
    check(s.expand(s.Rational(5,8)*D.as_expr()-N.as_expr()-s.Rational(5,8)*q*q)==0,'example global squared-polynomial upper certificate')
    check(s.expand(s.diff(N.as_expr(),t)*D.as_expr()-N.as_expr()*s.diff(D.as_expr(),t)+10*(t-3)*(t+3)*(t*t-8*t+9)*(t*t+8*t+9)) == 0,'example all stationary factors')
    xs=[]
    M=s.Rational(5,8); k=M**(-s.Rational(1,3)); expected=-3*5**s.Rational(2,3)/16
    for r in [4-s.sqrt(7),4+s.sqrt(7)]:
        C=r*A+B/r; x=s.simplify(-k*C.inv()*b)
        a=s.simplify((x.T*A*x)[0]); d=s.simplify((x.T*B*x)[0])
        F=s.simplify(a*d+(b.T*x)[0])
        g=s.simplify(2*(d*A*x+a*B*x)+b)
        check(s.simplify(F-expected)==0,'example exact original objective at '+str(r))
        check(g==s.zeros(2,1),'example exact original gradient at '+str(r))
        check(s.simplify(d-r*r*a)==0,'example exact AM-GM balance at '+str(r))
        xs.append([str(z) for z in x])
    check(s.simplify(-s.Rational(3,4)*M**s.Rational(2,3)-expected)==0,'example minimum and 3/4 constant')
    moments=[s.simplify(sum(r**i/D.eval(r) for r in [4-s.sqrt(7),4+s.sqrt(7)])/2) for i in range(5)]
    H=s.Matrix(3,3,lambda i,j:moments[i+j])
    check(H.rank()==2,'example optimal mixture has rank two')
    mean=s.simplify(moments[1]/moments[0])
    check(mean==s.Rational(36,23) and N.eval(mean)/D.eval(mean)<M,'example moment-mean recovery fails')
    # Exact radial elimination: min_r k r^4 + d r = -3 |d|^(4/3)/(4^(4/3) k^(1/3)).
    aa,bb,cc=s.Integer(2),s.Integer(7),s.Integer(3)
    x=-(cc/(4*aa*bb))**s.Rational(1,3)
    check(s.simplify(aa*bb*x**4+cc*x+3*cc**s.Rational(4,3)/(4**s.Rational(4,3)*(aa*bb)**s.Rational(1,3)))==0,'independent radial constant')
    return {'D':str(D.as_expr()),'N':str(N.as_expr()),'M':'5/8','minimum':str(expected),'t':['4-sqrt(7)','4+sqrt(7)'],'x':xs,'mixture_mean':str(mean)}

def instance(n,rep):
    # Exact rational congruences; known diagonal coordinates are a check,
    # not a floating point generalized eigensolver used as ground truth.
    ex=np.rint(np.linspace(-5,5,n)).astype(int)
    a=[s.Rational(10)**int(e) for e in ex]
    d=[s.Rational(10)**int(e) for e in ex[::-1]]
    R=s.eye(n)
    if rep in [4,5,6,7,8,10,11]:
        for i in range(n-1): R[i,i+1]=s.Rational((-1)**i,2)
        if n>2: R[n-1,0]=s.Rational(1,3)
    if rep in [0,1,2,9]: a=[s.Integer(1)]*n
    if rep in [0,1,2]: d=[s.Rational(10)**int(e) for e in ex]
    if rep==3: d=list(reversed(a))
    if rep==6:
        d=[s.Rational(10)**int(e) for e in RNG.integers(-5,6,n)]
    if rep==7: d=[7*z for z in a]
    if rep==8: d=[s.Rational(100+i,100)*z for i,z in enumerate(a)]
    if rep==9:
        d=[s.Integer(9)]*n;d[0]=s.Integer(1);d[-1]=s.Integer(81)
    if rep==10:
        a=[s.Rational(i+2,3) for i in range(n)]
        d=[s.Rational(2*i+3,5) for i in range(n)]
    linear=s.Matrix([s.Integer((-1)**i*(i+1)) for i in range(n)])
    if rep in [0,1,2]:
        linear=s.zeros(n,1); linear[[0,n-1,n//2][rep]]=1
    if rep==9:
        linear=s.zeros(n,1);linear[0]=1;linear[n-1]=3
    if rep==11: linear*=s.Rational(10)**(5 if n%2 else -5)
    A=R.T*s.diag(*a)*R; B=R.T*s.diag(*d)*R
    b=R.T*linear
    if rep==5:
        b=s.zeros(n,1);b[0]=1;linear=R.T.inv()*b
    lam=[d[i]/a[i] for i in range(n)]
    weights=[linear[i]**2/a[i] for i in range(n)]
    return A,B,b,R,a,d,linear,lam,weights

def exact_polynomials(A,B,b,lam,weights):
    n=A.rows
    # Polynomial-time determinant interpolation, no determinant expansion by permutations.
    points=[]; nums=[]
    for j in range(n+1):
        K=B+j*A
        dj=K.det(method='domain-ge')
        # Matrix determinant lemma avoids explicitly constructing n^2 adjugate entries.
        nj=(K+b*b.T).det(method='domain-ge')-dj
        points.append((s.Integer(j),dj));nums.append((s.Integer(j),nj))
    dv=s.Poly(s.interpolate(points,v),v)
    nv=s.Poly(s.interpolate(nums,v),v)
    D=s.Poly(dv.as_expr().subs(v,t*t),t)
    N=s.Poly(t*nv.as_expr().subs(v,t*t),t)
    check(D.degree()==2*n and N.degree()==2*n-1,'interpolated determinant degrees n='+str(n))
    # Independently check interpolated coefficients using the known congruence.
    ds=s.Poly(1,t)
    for z in lam: ds*=s.Poly(t*t+z,t)
    ns=s.Poly(0,t)
    for i,w in enumerate(weights):
        if w: ns+=s.Poly(w*t,t)*ds.exquo(s.Poly(t*t+lam[i],t))
    check(D==s.Poly(A.det()*ds.as_expr(),t),'D interpolation versus exact congruence')
    check(N==s.Poly(A.det()*ns.as_expr(),t),'N interpolation versus exact congruence')
    return D,N

def isolate_and_recover(A,B,b,D,N,L,U):
    numer=s.Poly(s.cancel(N.as_expr()/D.as_expr()).as_numer_denom()[0],t)
    denom=s.Poly(s.cancel(N.as_expr()/D.as_expr()).as_numer_denom()[1],t)
    derivative=numer.diff()*denom-numer*denom.diff()
    # Exact positive t root isolation, including multiplicities, NOT numpy.roots.
    boxes=s.polys.polytools.intervals(derivative,eps=s.Rational(1,10**68))
    candidates=[]; roots=[]; rational_bounds=[]
    for (l,r),mult in boxes:
        if r<=0: continue
        check(l>0 and l>L and r<U,'exact stationary-root interval strictly inside trace bounds')
        z=mm((l+r)/2)
        M=mm(numer.eval((l+r)/2))/mm(denom.eval((l+r)/2))
        rational_bounds.append((N.eval(l)/D.eval(r),N.eval(r)/D.eval(l)))
        candidates.append((M,z)); roots.append({'box':[str(l),str(r)],'multiplicity':mult})
    # Positive coefficients imply a rigorous rational enclosure on every root box.
    # All stationary roots are isolated, and s tends to zero at both ends.
    check(all(D.nth(k)>=0 and N.nth(k)>=0 for k in range(2*A.rows+1)),
          'positive determinant and numerator coefficients')
    ml=max(a for a,b in rational_bounds);mu=max(b for a,b in rational_bounds)
    check(ml>0 and (mu-ml)/ml<s.Rational(1,10**50),'exact rational global-M enclosure')
    def cube_floor(q):
        pp,qq=map(int,s.fraction(q));dd=10**60
        rr,_=s.integer_nthroot(pp*qq*qq*dd**3,3)
        return s.Rational(rr,qq*dd),s.Rational(1,qq*dd)
    wl,_=cube_floor(ml*ml);wu,eps= cube_floor(mu*mu)
    vlo=-s.Rational(3,4)*(wu+eps);vhi=-s.Rational(3,4)*wl
    check((vhi-vlo)/(-vhi)<s.Rational(1,10**48),'exact rational global-original-value enclosure')
    enclosure={'M':[str(ml),str(mu)],'V':[str(vlo),str(vhi)]}
    M,z=max(candidates)
    Am=mp.matrix([[mm(x) for x in row] for row in A.tolist()])
    Bm=mp.matrix([[mm(x) for x in row] for row in B.tolist()])
    bm=mp.matrix([mm(x) for x in b]); C=z*Am+Bm/z
    x=-M**(-mp.mpf(1)/3)*mp.lu_solve(C,bm)
    aa=(x.T*Am*x)[0];bb=(x.T*Bm*x)[0]
    F=aa*bb+(bm.T*x)[0]; V=-mp.mpf(3)/4*M**(mp.mpf(2)/3)
    g=2*(bb*Am*x+aa*Bm*x)+bm
    err=abs(F-V)/max(abs(V),mp.mpf('1e-90'))
    grad=max(abs(z) for z in g)/max(abs(z) for z in bm)
    check(err<mp.mpf('1e-45'),'90-digit original objective from isolated global candidate')
    check(grad<mp.mpf('1e-40'),'90-digit original gradient from isolated global candidate')
    return float(z),float(M),float(V),roots,float(err),float(grad),enclosure

def independent_original(a,d,linear):
    # Invertible coordinate scaling only. Optimize the original quartic directly;
    # no scalar t, recovered minimizer, or SDP solution is used as a starting point.
    av=np.array(list(map(float,a)));dv=np.array(list(map(float,d)))
    bv=np.array(list(map(float,linear)))
    lam=dv/av; c=bv/np.sqrt(av)
    # Normalize independent quartic using a nonoptimal diagonal coordinate trial.
    ub=sum(c*c/(2*np.sqrt(lam)))
    scale=ub**(1/3)
    def objective(z):
        q=z@z; p=z@(lam*z)
        return (scale**4*q*p+scale*c@z)/(scale**4)
    def jac(z):
        q=z@z;p=z@(lam*z)
        return 2*p*z+2*q*lam*z+c/scale**3
    starts=[]
    for j in range(len(a)):
        x=np.zeros(len(a));x[j]=np.cbrt(-c[j]/(4*lam[j]))/scale
        starts.append(x)
    for _ in range(12):
        direction=RNG.normal(size=len(a));direction/=la.norm(direction)
        quart=(direction@direction)*(direction@(lam*direction))
        radius=np.cbrt(-(c@direction)/(4*quart))/scale
        starts.append(radius*direction)
    values=[];statuses=[]
    for x in starts:
        opt=minimize(objective,x,jac=jac,method='BFGS',options={'gtol':1e-11,'maxiter':1200})
        values.append(float(opt.fun)*scale**4);statuses.append(bool(opt.success))
    return min(values),sum(statuses),len(starts)

def moment_block(y,n,cheb=False,lo=-1.,hi=1.):
    if not cheb:
        H=cp.bmat([[y[i+j] for j in range(n+1)] for i in range(n+1)])
        K=cp.bmat([[-y[i+j+2]+(lo+hi)*y[i+j+1]-lo*hi*y[i+j] for j in range(n)] for i in range(n)])
    else:
        H=cp.bmat([[(y[i+j]+y[abs(i-j)])/2 for j in range(n+1)] for i in range(n+1)])
        W=np.zeros((2*n+1,2*n+1))
        for k in range(2*n-1):
            e=np.zeros(k+1);e[k]=1
            co=ch.chebmul(e,[.5,0,-.5]);W[k,:len(co)]=co
        K=cp.bmat([[((W[i+j]+W[abs(i-j)])@y)/2 for j in range(n)] for i in range(n)])
    return H,K

def solve_sdp(D,N,L,U,n,scaleM,charts=None):
    u,w,z=cp.Variable(),cp.Variable(),cp.Variable()
    blocks=[];eqd=0;eqn=0;ys=[]
    if charts is None:
        ts=float(s.sqrt(L*U))
        # Scale without translation to retain positive D coefficients.
        norm=mm(D.eval(s.Rational(str(ts))))
        dc=np.array([float(mm(D.nth(k))*mp.mpf(ts)**k/norm) for k in range(2*n+1)])
        nc=np.array([float(mm(N.nth(k))*mp.mpf(ts)**k/norm/scaleM) for k in range(2*n+1)])
        y=cp.Variable(2*n+1);ys.append(y)
        H,K=moment_block(y,n,False,float(L)/ts,float(U)/ts)
        blocks.extend([H,K]);eqd=dc@y;eqn=nc@y
    else:
        for low,high in charts:
            mid=(low+high)/2;radius=(high-low)/2
            Dq=s.Poly(D.as_expr().subs(t,mid+radius*v),v)
            Nq=s.Poly(N.as_expr().subs(t,mid+radius*v),v)
            norm=mm(Dq.nth(0))
            dc=ch.poly2cheb([float(mm(Dq.nth(k))/norm) for k in range(2*n+1)])
            nc=ch.poly2cheb([float(mm(Nq.nth(k))/norm/scaleM) for k in range(2*n+1)])
            dc=np.pad(dc,(0,2*n+1-len(dc)));nc=np.pad(nc,(0,2*n+1-len(nc)))
            y=cp.Variable(2*n+1);ys.append(y)
            H,K=moment_block(y,n,True);blocks.extend([H,K]);eqd+=dc@y;eqn+=nc@y
    blocks.extend([cp.bmat([[u,w],[w,z]]),cp.bmat([[w,z],[z,1.]])])
    eqs=[eqd==1,u==eqn]
    prob=cp.Problem(cp.Minimize(-.75*w),eqs+[X>>0 for X in blocks])
    result={'charts':1 if charts is None else len(charts),'block_orders':[int(X.shape[0]) for X in blocks]}
    try:
        with warnings.catch_warnings(record=True) as caught:
            prob.solve(solver='CLARABEL',max_iter=350,tol_gap_abs=1e-9,tol_gap_rel=1e-9,tol_feas=1e-9)
        result.update(status=prob.status,warnings=[str(w.message) for w in caught])
        if w.value is not None:
            result.update(value=float(prob.value)*scaleM**(2/3),u=float(u.value)*scaleM,
                          residual=max(float(abs(eq.violation())) for eq in eqs),
                          min_eigenvalue=min(float(la.eigvalsh(X.value)[0]) for X in blocks))
    except Exception as e: result.update(status='exception',exception=repr(e))
    return result

def rational_charts(lam,weights):
    active=[z for z,w in zip(lam,weights) if w]
    k0=math.floor(float(mp.log(min(map(mm,active)),2)/2))-1
    k1=math.ceil(float(mp.log(max(map(mm,active)),2)/2))+1
    intervals=[(s.Rational(2)**k,s.Rational(2)**(k+1)) for k in range(k0,k1)]
    sf=lambda q:sum(w*q/(q*q+z) for z,w in zip(lam,weights))
    lower=max(sf((a+b)/2) for a,b in intervals)
    retained=[];bounds=[]
    for a,b in intervals:
        bound=s.Rational(0)
        for z,w in zip(lam,weights):
            if not w: continue
            if b*b<=z: bound+=w*b/(b*b+z)
            elif a*a>=z: bound+=w*a/(a*a+z)
            else:
                # Certified rational lower bound for sqrt(z), hence upper bound on peak.
                p,q=map(int,s.fraction(z));den=10**35
                sqrtlo=s.Rational(math.isqrt(p*q*den*den),q*den)
                bound+=w/(2*sqrtlo)
        bounds.append(str(bound))
        if bound>=lower: retained.append((a,b))
    return retained,lower,len(intervals),bounds

def audit_case(n,rep):
    A,B,b,R,a,d,linear,lam,weights=instance(n,rep)
    L=1/(1+s.trace(B.inv()*A));U=1+s.trace(A.inv()*B)
    check(L>0 and L*L<min(lam) and U*U>max(lam),'exact rational strict trace containment')
    D,N=exact_polynomials(A,B,b,lam,weights)
    z,M,V,roots,re,ge,enclosure=isolate_and_recover(A,B,b,D,N,L,U)
    if rep==10 or (n==8 and rep==4):
        raw=[(U**(k+1)-L**(k+1))/(k+1) for k in range(2*n+1)]
        norm=sum(D.nth(k)*raw[k] for k in range(2*n+1))
        y=[q/norm for q in raw]
        Hu=s.Matrix(n+1,n+1,lambda i,j:y[i+j])
        Ku=s.Matrix(n,n,lambda i,j:-y[i+j+2]+(L+U)*y[i+j+1]-L*U*y[i+j])
        for mat in [Hu,Ku]:
            check(all(mat[:k,:k].det(method='domain-ge')>0 for k in range(1,mat.rows+1)),
                  'exact rational uniform-moment Slater principal minors')
        uu=sum(N.nth(k)*y[k] for k in range(2*n+1))
        ww=min(s.Integer(1),uu)/4;zz=ww/2
        check(uu*zz-ww*ww>0 and ww-zz*zz>0,'exact rational small-block Slater determinants')
    direct,success,starts=independent_original(a,d,linear)
    direct_error=abs(direct-V)/abs(V)
    charts,lower,total,bounds=rational_charts(lam,weights)
    scaleM=float(lower)
    full=solve_sdp(D,N,L,U,n,scaleM)
    chart=solve_sdp(D,N,L,U,n,scaleM,charts)
    for res in [full,chart]:
        res['relative_error']=abs(res['value']-V)/abs(V) if 'value' in res else None
        res['numerical_agreement']=bool(res.get('status') in ['optimal','optimal_inaccurate'] and
             res.get('relative_error',math.inf)<2e-5 and res.get('residual',math.inf)<2e-6 and res.get('min_eigenvalue',-math.inf)>-2e-5)
    out={'n':n,'rep':rep,'A':matrix_json(A),'B':matrix_json(B),'b':matrix_json(b),
         'noncommuting':bool(A*B!=B*A),'original_b_nonzero_entries':sum(x!=0 for x in b),
         'lambda_range':[str(min(lam)),str(max(lam))],'trace_interval':[str(L),str(U)],
         'D':str(D.as_expr()),'N':str(N.as_expr()),'exact_global_enclosure':enclosure,'t':z,'M':M,'V':V,'root_boxes':roots,
         'high_precision_original_relative_error':re,'high_precision_gradient_relative_error':ge,
         'independent_multistart':{'value':direct,'relative_error':direct_error,'successful':success,'starts':starts},
         'full_trace_sdp':full,'charted_sdp':chart,'dyadic_intervals_total':total,
         'retained_intervals':[[str(a),str(b)] for a,b in charts],
         'rational_feasible_lower':str(lower),'rational_chart_upper_bounds':bounds}
    return out

def main():
    REPORT['example']=exact_example()
    for n in [2,3,4,5,8]:
        for rep in range(12):
            start=time.time(); case=audit_case(n,rep);REPORT['cases'].append(case)
            print(json.dumps({'n':n,'rep':rep,'seconds':round(time.time()-start,2),
                 't':case['t'],'V':case['V'],'direct_error':case['independent_multistart']['relative_error'],
                 'full_status':case['full_trace_sdp']['status'],'full_error':case['full_trace_sdp']['relative_error'],
                 'charted_status':case['charted_sdp']['status'],'charted_error':case['charted_sdp']['relative_error'],
                 'charts':case['charted_sdp']['charts']}),flush=True)
            Path('independent_audit.json').write_text(json.dumps(REPORT,indent=2)+'\n')
    cases=REPORT['cases']
    REPORT['summary']={'cases':len(cases),'n':[2,3,4,5,8],
       'assertions':len(REPORT['exact_checks']),
       'exact_assertions':sum(not q.startswith('90-digit') for q in REPORT['exact_checks']),
       'high_precision_assertions':sum(q.startswith('90-digit') for q in REPORT['exact_checks']),
       'full_trace_numerical_agreements':sum(c['full_trace_sdp']['numerical_agreement'] for c in cases),
       'charted_numerical_agreements':sum(c['charted_sdp']['numerical_agreement'] for c in cases),
       'max_charted_relative_error':max(c['charted_sdp']['relative_error'] or 0 for c in cases),
       'max_original_high_precision_relative_error':max(c['high_precision_original_relative_error'] for c in cases),
       'max_independent_multistart_relative_error':max(c['independent_multistart']['relative_error'] for c in cases),
       'noncommuting_cases':sum(c['noncommuting'] for c in cases),
       'seconds':time.time()-START,
       'status':'EXACT_ASSERTIONS_PASS_NUMERICAL_LIMITATIONS_RECORDED'}
    print(json.dumps(REPORT['summary'],indent=2),flush=True)

if __name__=='__main__':
    try: main()
    except Exception as exc:
        REPORT['exception']=repr(exc);raise
    finally:
        REPORT['script_sha256']=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
        Path('independent_audit.json').write_text(json.dumps(REPORT,indent=2)+'\n')
