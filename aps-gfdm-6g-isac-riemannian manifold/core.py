"""APS-GFDM ISAC core: signal model, losses, analytic gradients, oblique-manifold
optimiser, SCA power allocation.  All quantities follow the notation of the revised paper."""
import numpy as np

# ---------------- system parameters ----------------
K, M = 16, 7
N = K * M
NCP = 32
TDLC = np.array([  # 3GPP TR 38.901 Table 7.7.2-3 (TDL-C): normalised delay, power (dB)
 [0.0,-4.4],[0.2099,-1.2],[0.2219,-3.5],[0.2329,-5.2],[0.2176,-2.5],[0.6366,0.0],
 [0.6448,-2.2],[0.6560,-3.9],[0.6584,-7.4],[0.7935,-7.1],[0.8213,-10.7],[0.9336,-11.1],
 [1.2285,-5.1],[1.3083,-6.8],[2.1704,-8.7],[2.7105,-13.2],[4.2589,-13.9],[4.6003,-13.9],
 [5.4902,-15.8],[5.6077,-17.1],[6.3065,-16.0],[6.6374,-15.7],[7.0427,-21.6],[8.6523,-22.8]])
FS = 100e6          # sampling rate = occupied bandwidth (Hz)
DS = 30e-9          # rms delay spread (s), TR 38.901 "short" profile
FC = 28e9           # carrier frequency
C0 = 3e8

QAM16 = (np.array([-3,-1,1,3])[:,None] + 1j*np.array([-3,-1,1,3])[None,:]).ravel()/np.sqrt(10)

def tdlc_pdp():
    """Sample-spaced power-delay profile: each tap power assigned to nearest sample; sum = 1."""
    d = np.round(TDLC[:,0]*DS*FS).astype(int)
    p = 10**(TDLC[:,1]/10)
    L = d.max()+1
    pdp = np.zeros(L)
    np.add.at(pdp, d, p)
    return pdp/pdp.sum()
PDP = tdlc_pdp()

def draw_channel(rng):
    """Rayleigh block-fading TDL-C realisation, E||h||^2 = 1."""
    return np.sqrt(PDP/2)*(rng.standard_normal(PDP.size)+1j*rng.standard_normal(PDP.size))

def qam_symbols(rng, shape):
    idx = rng.integers(0, 16, size=shape)
    return QAM16[idx], idx

# ---------------- filters ----------------
def circ_dist(n=N):
    i = np.arange(n); return np.minimum(i, n-i).astype(float)

def rc_pulse(beta):
    t = np.arange(N); t = np.where(t > N//2, t-N, t).astype(float)/K
    with np.errstate(divide='ignore', invalid='ignore'):
        g = np.sinc(t)*np.cos(np.pi*beta*t)/(1-(2*beta*t)**2)
    sing = np.isclose(np.abs(2*beta*t), 1.0)
    if beta > 0:
        g[sing] = (np.pi/4)*np.sinc(1/(2*beta))
    return g

def gauss_pulse(sig):
    return np.exp(-circ_dist()**2/(2*(sig*K)**2))

def hybrid_filter(a, b, s):
    g = a*rc_pulse(b) + (1-a)*gauss_pulse(s)
    return g/np.linalg.norm(g)

def hybrid_bank(alpha, beta, sigma):
    return np.stack([hybrid_filter(alpha[k],beta[k],sigma[k]) for k in range(K)])

def rownorm(H):
    return H/np.linalg.norm(H, axis=1, keepdims=True)

# ---------------- modulation ----------------
PH = np.exp(2j*np.pi*np.outer(np.arange(K), np.arange(N))/K)  # K x N

def mod_matrix(H):
    """A in C^{N x KM}, column k*M+m = circshift(g_k, mK) .* e^{j2pi k n/K}."""
    A = np.empty((N, K*M), complex)
    for k in range(K):
        for m in range(M):
            A[:, k*M+m] = np.roll(H[k], m*K)*PH[k]
    return A

def transmit(H, p, D):
    """D: (K, M, B) unit-energy symbols. Returns s (N,B), per-subcarrier parts not formed."""
    A = mod_matrix(H)
    X = (np.sqrt(p)[:,None,None]*D).reshape(K*M, -1)
    return A @ X

def sub_signals(H, p, D):
    """x_k (K, N, B): contribution of subcarrier k (includes sqrt p_k)."""
    A = mod_matrix(H).reshape(N, K, M).transpose(1,0,2)  # K,N,M
    return np.einsum('knm,kmb->knb', A, np.sqrt(p)[:,None,None]*D)

# ---------------- objectives ----------------
def papr_db(s):
    pw = np.abs(s)**2
    return 10*np.log10(pw.max(0)/pw.mean(0))

def Lpapr(s, q):
    """smooth PAPR surrogate (E|s|^{2q})^{1/q}/E|s|^2 and dL/ds*"""
    T = s.size
    a2 = np.abs(s)**2
    u = np.mean(a2**q); v = np.mean(a2)
    L = u**(1/q)/v
    W = (1/q)*u**(1/q-1)*(q*a2**(q-1)*s/T)/v - u**(1/q)/v**2*(s/T)
    return L, W

def MIs(s, gam):
    """ergodic sensing MI (bits per bin, averaged over bins and data blocks) and dMI/ds*.
    S = unitary DFT of s;  MI = E_b (1/N) sum_q log2(1 + gam_q |S_q|^2)."""
    B = s.shape[1]
    S = np.fft.fft(s, axis=0)/np.sqrt(N)
    g = gam if np.ndim(gam) else gam*np.ones(N)
    g = g[:,None]
    a = np.abs(S)**2
    MI = np.mean(np.log2(1+g*a))
    WS = g*S/((1+g*a)*np.log(2))/(N*B)
    W = np.fft.ifft(WS, axis=0)*np.sqrt(N)   # F^H W_S
    return MI, W

def grad_H(W, D, p):
    """dL/dg_k[l] for real filters, given W = dL/ds* (N,B) and symbols D (K,M,B)."""
    Wc = np.conj(W)
    Dp = np.sqrt(p)[:,None,None]*D
    T = np.zeros((K, N), complex)
    for m in range(M):
        T += Dp[:, m, :] @ np.roll(Wc, -m*K, axis=0).T
    return 2*np.real(T*PH)

def grad_p(W, xk, p):
    """dL/dp_k given W and subcarrier signals xk (K,N,B) which include sqrt(p_k)."""
    return np.real(np.einsum('nb,knb->k', np.conj(W), xk))/p

# ---------------- joint objective ----------------
class Problem:
    def __init__(self, D, lam, gam, q=4, ref=None):
        self.D, self.lam, self.gam, self.q = D, lam, gam, q
        self.ref = ref  # (Lp0, MI0) normalisers

    def evaluate(self, H, p, need_grad=True):
        s = transmit(H, p, self.D)
        Lp, Wp = Lpapr_os(s, self.q)
        mi, Wm = MIs(s, self.gam)
        Lp0, MI0 = self.ref
        J = (1-self.lam)*Lp/Lp0 - self.lam*mi/MI0
        if not need_grad:
            return J, Lp, mi
        W = (1-self.lam)*Wp/Lp0 - self.lam*Wm/MI0
        GH = grad_H(W, self.D, p)
        xk = sub_signals(H, p, self.D)
        gp = grad_p(W, xk, p)
        return J, Lp, mi, GH, gp

# ---------------- manifold tools ----------------
def proj_tangent(H, G):
    """Oblique-manifold tangent projection: remove radial component row by row."""
    return G - np.sum(G*H, axis=1, keepdims=True)*H

def retract(H, xi):
    return rownorm(H + xi)

# ---------------- power: SCA subproblem with comm QoS ----------------
def sca_power(pt, c, tau, a, Ptot, Rmin, eps=1e-3):
    """argmin_p c^T p + tau/2||p-pt||^2  s.t. sum p = Ptot, p>=eps, (1/K)sum log2(1+a p) >= Rmin.
    Exact solution by dual bisection (nu: sum-power, kappa: rate)."""
    def p_of(nu, kap):
        # stationarity: (c+nu+tau(p-pt))(1+a p) ln2 = kap a
        b0 = c + nu - tau*pt
        if kap == 0:
            p = -b0/tau
        else:
            # tau a p^2 + (tau + b0 a) p + b0 - kap a/ln2 = 0
            A2 = tau*a; B2 = tau + b0*a; C2 = b0 - kap*a/np.log(2)
            disc = np.maximum(B2**2-4*A2*C2, 0)
            p = (-B2+np.sqrt(disc))/(2*A2)
        return np.maximum(p, eps)
    def solve_nu(kap):
        lo, hi = -1e4, 1e4
        for _ in range(100):
            mid = 0.5*(lo+hi)
            if p_of(mid, kap).sum() > Ptot: lo = mid
            else: hi = mid
        return p_of(0.5*(lo+hi), kap)
    rate = lambda p: np.mean(np.log2(1+a*p))
    p = solve_nu(0.0)
    if rate(p) >= Rmin - 1e-9:
        return p
    lo, hi = 0.0, 1.0
    while rate(solve_nu(hi)) < Rmin and hi < 1e8: hi *= 2
    for _ in range(60):
        mid = 0.5*(lo+hi)
        if rate(solve_nu(mid)) < Rmin: lo = mid
        else: hi = mid
    return solve_nu(hi)

def subcarrier_gains(h):
    Hf = np.fft.fft(h, N)
    G = np.abs(Hf)**2
    # subcarrier k occupies bins kM-floor(M/2) .. kM+floor(M/2) (circular)
    idx = (np.arange(K)[:,None]*M + np.arange(-(M//2), M//2+1)[None,:]) % N
    return G[idx].mean(1)

# ---------------- oversampling (PAPR is measured on L-times oversampled signal) ----------------
LOS = 4
def upsample(s, L=LOS):
    """ideal band-limited interpolation by zero-padding the N-point DFT (s: (N,B))."""
    S = np.fft.fft(s, axis=0)
    Z = np.zeros((L*N, s.shape[1]), complex)
    h = N//2
    Z[:h] = S[:h]; Z[-(N-h):] = S[h:]
    return np.fft.ifft(Z, axis=0)*L
def upsample_adj(W, L=LOS):
    """adjoint of upsample (maps dL/ds_os* to dL/ds*)."""
    Z = np.fft.fft(W, axis=0)*L/(L*N)*1.0
    h = N//2
    S = np.concatenate([Z[:h], Z[-(N-h):]], 0)
    return np.fft.ifft(S, axis=0)*N

def Lpapr_os(s, q):
    so = upsample(s)
    L, Wo = Lpapr(so, q)
    return L, upsample_adj(Wo)

def papr_os_db(s):
    return papr_db(upsample(s))
