"""Closed-form (data-averaged) objectives for APS-GFDM.
s = sum_i sqrt(p_i) a_i d_i, d_i iid circular, E|d|^2=1, E|d|^4=mu4 (16-QAM: 1.32), kappa = mu4-2."""
import numpy as np
from core import *
MU4 = np.mean(np.abs(QAM16)**4)
KAP = MU4 - 2.0

def Umat():
    I = np.eye(N, dtype=complex)
    return upsample(I)            # (LN, N)
U = Umat()
F = np.fft.fft(np.eye(N), axis=0)/np.sqrt(N)

def gradA_to_H(WA):
    """WA = dJ/dA* (N, KM)  ->  dJ/dH (K,N) for real filters."""
    G = np.zeros((K, N))
    WA = WA.reshape(N, K, M)
    for m in range(M):
        idx = (np.arange(N) + m*K) % N          # n = l + mK
        G += 2*np.real(np.conj(WA[idx, :, m]).T * PH[:, idx])
    return G

class ExpProblem:
    def __init__(self, lam, gam, ref, Rinfo=None):
        self.lam, self.gam, self.ref = lam, gam, ref

    def parts(self, H, p, need_grad=True):
        A = mod_matrix(H)
        pi = np.repeat(p, M)
        u = U @ A; f = F @ A
        au2 = np.abs(u)**2; af2 = np.abs(f)**2
        LN = u.shape[0]
        # ---- PAPR surrogate (expected 4th-moment ratio of oversampled envelope)
        mu = au2 @ pi
        al = (au2**2) @ (pi**2)
        mbar = mu.mean()
        num = np.mean(2*mu**2 + KAP*al)
        Lp = num/mbar**2
        # ---- sensing MI (delta method)
        g = self.gam
        nu = af2 @ pi
        be = (af2**2) @ (pi**2)
        V = nu**2 + KAP*be
        z = 1 + g*nu
        mi = np.mean(np.log2(z) - g**2*V/(2*np.log(2)*z**2))
        if not need_grad:
            return Lp, mi, None
        # dLp/d(mu), d(al), dmbar
        dmu = (4*mu/LN)/mbar**2 - 2*num/mbar**3*(1/LN)
        dal = (KAP/LN)/mbar**2
        Wu = dmu[:,None]*pi[None,:]*u + dal*2*(pi**2)[None,:]*au2*u     # dLp/du*
        gp_L = dmu @ au2 + dal*2*pi*(au2**2).sum(0)
        dnu = (g/z - g**2*nu/z**2 + g**3*V/z**3 - 0*g)/(N*np.log(2))
        # careful: d/dnu of -g^2 V/(2 z^2) = -g^2 (2nu)/(2z^2) + g^2 V g / z^3
        dbe = -(g**2*KAP/(2*z**2))/(N*np.log(2))
        Wf = dnu[:,None]*pi[None,:]*f + dbe[:,None]*2*(pi**2)[None,:]*af2*f
        gp_M = dnu @ af2 + (dbe @ (af2**2))*2*pi
        return Lp, mi, (Wu, gp_L, Wf, gp_M)

    def evaluate(self, H, p, need_grad=True):
        Lp0, MI0 = self.ref
        Lp, mi, gr = self.parts(H, p, need_grad)
        J = (1-self.lam)*Lp/Lp0 - self.lam*mi/MI0
        if not need_grad: return J, Lp, mi
        Wu, gpL, Wf, gpM = gr
        WA = (1-self.lam)/Lp0*(U.conj().T @ Wu) - self.lam/MI0*(F.conj().T @ Wf)
        GH = gradA_to_H(WA)
        gpi = (1-self.lam)/Lp0*gpL - self.lam/MI0*gpM
        gp = gpi.reshape(K, M).sum(1)
        return J, Lp, mi, GH, gp

# ---------------- band-limited oblique manifold ----------------
def bl_basis(Q):
    n = np.arange(N)
    cols = [np.ones(N)/np.sqrt(N)]
    for q in range(1, Q+1):
        cols.append(np.sqrt(2/N)*np.cos(2*np.pi*q*n/N))
        cols.append(np.sqrt(2/N)*np.sin(2*np.pi*q*n/N))
    return np.stack(cols, 1)          # N x (2Q+1), orthonormal

class BLProblem:
    """Wraps ExpProblem: variables C (K x (2Q+1)) on OB(K,2Q+1); H = C B^T."""
    def __init__(self, base, Q):
        self.base, self.B = base, bl_basis(Q)
    def toH(self, C): return C @ self.B.T
    def toC(self, H): return rownorm(H @ self.B)
    def evaluate(self, C, p, need_grad=True):
        r = self.base.evaluate(self.toH(C), p, need_grad)
        if not need_grad: return r
        J, Lp, mi, GH, gp = r
        return J, Lp, mi, GH @ self.B, gp

# ---------------- communication guard: AWGN link MI of the GFDM modulator ----------------
def comm_mi(H, p, rho, need_grad=True):
    """I_c = (1/N) log2 det(I + rho * Abar^H Abar), Abar = A diag(sqrt p_i)."""
    A = mod_matrix(H); pi = np.repeat(p, M); Ab = A*np.sqrt(pi)[None,:]
    Gm = np.eye(K*M) + rho*(Ab.conj().T @ Ab)
    sign, ld = np.linalg.slogdet(Gm)
    Ic = ld/(N*np.log(2))
    if not need_grad: return Ic
    Gi = np.linalg.inv(Gm)
    WAb = rho*(Ab @ Gi)/(N*np.log(2))          # dI/dAbar*
    WA = WAb*np.sqrt(pi)[None,:]
    GH = gradA_to_H(WA)
    # dI/dp_i = rho a_i^H (I + rho A P A^H)^{-1} a_i/(N ln2) = (1/p_i) * [rho Abar^H Abar Gi]_ii/(N ln2)
    T = rho*(Ab.conj().T @ Ab) @ Gi
    gpi = np.real(np.diag(T))/(pi*N*np.log(2))
    return Ic, GH, gpi.reshape(K, M).sum(1)

class GuardedProblem:
    """Augmented-Lagrangian merit for  min J  s.t.  Ic(H,p) >= Imin  (g = (Imin-Ic)/Imin <= 0)."""
    def __init__(self, base, rho_c, Imin, nu=0.0, rho_a=10.0):
        self.base, self.rho_c, self.Imin, self.nu, self.rho_a = base, rho_c, Imin, nu, rho_a
    def evaluate(self, H, p, need_grad=True):
        r = self.base.evaluate(H, p, need_grad)
        if need_grad:
            J, Lp, mi, GH, gp = r
            Ic, GHc, gpc = comm_mi(H, p, self.rho_c)
        else:
            J, Lp, mi = r; Ic = comm_mi(H, p, self.rho_c, False)
        g = (self.Imin - Ic)/self.Imin
        t = max(0.0, self.nu + self.rho_a*g)
        Phi = J + (t**2 - self.nu**2)/(2*self.rho_a)
        self.last_Ic = Ic
        if not need_grad: return Phi, Lp, mi
        # dPhi = t * dg = -t/Imin * dIc
        return Phi, Lp, mi, GH - t/self.Imin*GHc, gp - t/self.Imin*gpc

class BLWrap:
    """band-limited parametrisation for any problem with evaluate(H,p)."""
    def __init__(self, prob, Q):
        self.p, self.B = prob, bl_basis(Q)
    def toH(self, C): return C @ self.B.T
    def toC(self, H): return rownorm(H @ self.B)
    def evaluate(self, C, p, need_grad=True):
        r = self.p.evaluate(self.toH(C), p, need_grad)
        if not need_grad: return r
        J, Lp, mi, GH, gp = r
        return J, Lp, mi, GH @ self.B, gp
