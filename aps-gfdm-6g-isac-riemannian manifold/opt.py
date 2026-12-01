import numpy as np, sys, time
sys.path.insert(0,'.')
from core import *

def riemannian_ao(H0, p0, prob, iters=40, eta0=0.5, power=None, variant='correct', log=None, ls=True):
    """Alternating optimiser. power: dict(a=gains, Ptot, Rmin, tau) or None (p fixed).
    variant 'correct': H <- rownorm(H - eta*Pt(G)) with Armijo backtracking.
    variant 'submitted': H <- rownorm((I - eta*G H^T) H)  [left-multiplicative rule of the submitted version]"""
    H, p = H0.copy(), p0.copy()
    hist = []
    J, Lp, mi, GH, gp = prob.evaluate(H, p)
    hist.append((J, Lp, mi))
    eta = eta0
    for t in range(iters):
        if variant == 'correct':
            xi = proj_tangent(H, GH)
            g2 = np.sum(xi*xi)
            eta = min(eta*2, 4.0) if ls else eta0/(1+0.05*t)
            while True:
                Hn = retract(H, -eta*xi)
                Jn = prob.evaluate(Hn, p, False)[0]
                if not ls or Jn <= J - 1e-4*eta*g2 or eta < 1e-8: break
                eta *= 0.5
            H = Hn
        else:
            et = eta0/(1+0.05*t)
            H = rownorm((np.eye(K) - et*(GH @ H.T)) @ H)
        if power is not None:
            J, Lp, mi, GH, gp = prob.evaluate(H, p)
            p = sca_power(p, gp, power['tau'], power['a'], power['Ptot'], power['Rmin'])
        J, Lp, mi, GH, gp = prob.evaluate(H, p)
        hist.append((J, Lp, mi))
        if log: log(t, J, Lp, mi)
    return H, p, np.array(hist)

def rcg(X0, p0, prob, iters=300, power=None, log=None, tol=1e-10):
    """Riemannian conjugate gradient (PR+, projection transport, Armijo backtracking) on the
    oblique manifold, alternated with one exact SCA power step per iteration."""
    X, p = X0.copy(), p0.copy()
    J, Lp, mi, G, gp = prob.evaluate(X, p)
    hist=[(J,Lp,mi)]
    xi = proj_tangent(X, G); d = -xi; eta = 1.0
    for t in range(iters):
        slope = np.sum(xi*d)
        if slope >= 0: d = -xi; slope = -np.sum(xi*xi)
        eta = min(eta*2, 8.0)
        while True:
            Xn = retract(X, eta*d)
            Jn = prob.evaluate(Xn, p, False)[0]
            if Jn <= J + 1e-4*eta*slope or eta < 1e-10: break
            eta *= 0.5
        X = Xn
        if power is not None:
            _,_,_,_,gp = prob.evaluate(X, p)
            p = sca_power(p, gp, power['tau'], power['a'], power['Ptot'], power['Rmin'])
        J, Lp, mi, G, gp = prob.evaluate(X, p)
        xin = proj_tangent(X, G)
        dT = proj_tangent(X, d); xiT = proj_tangent(X, xi)
        beta = max(0.0, np.sum(xin*(xin-xiT))/max(np.sum(xi*xi),1e-30))
        d = -xin + beta*dT
        xi = xin
        hist.append((J,Lp,mi))
        if log: log(t,J,Lp,mi)
        if np.sum(xi*xi) < tol: 
            hist += [(J,Lp,mi)]*(iters-t-1); break
    return X, p, np.array(hist)

def ralm(X0, p0, gp, wrap=None, outer=6, inner=150, power=None, log=None):
    """Riemannian augmented-Lagrangian method: RCG on the AL merit, then dual update of nu."""
    X, p = X0.copy(), p0.copy(); H_all=[]
    prob = wrap if wrap is not None else gp
    for o in range(outer):
        X, p, h = rcg(X, p, prob, iters=inner, power=power)
        H = wrap.toH(X) if wrap is not None else X
        Ic = comm_mi_val(H, p, gp.rho_c)
        g = (gp.Imin - Ic)/gp.Imin
        gp.nu = max(0.0, gp.nu + gp.rho_a*g)
        H_all.append(h)
        if log: log(o, Ic, gp.nu, h[-1])
    return X, p, np.vstack(H_all)
def comm_mi_val(H, p, rho):
    from expected import comm_mi
    return comm_mi(H, p, rho, False)
