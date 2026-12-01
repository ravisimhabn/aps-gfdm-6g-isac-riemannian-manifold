"""Transmit/receive models for all compared schemes (common N=112 symbols/block, CP=32)."""
import numpy as np
from core import *

def tx_gfdm(H, p, D):           # D (K,M,B)
    return transmit(H, p, D)
def tx_ofdm(D):                 # N subcarriers, unitary IDFT
    return np.fft.ifft(D.reshape(N, -1), axis=0)*np.sqrt(N)
def tx_dfts(D):                 # full-band DFT-s-OFDM == CP single carrier (sinc interpolation)
    return D.reshape(N, -1).copy()

def slm(H, D, U, rng):
    """Selected mapping on GFDM: U candidate phase vectors in {±1,±j} on the KM symbols (U includes identity)."""
    B = D.shape[2]
    ph = np.exp(1j*np.pi/2*rng.integers(0,4,size=(U,K,M))); ph[0] = 1
    best = None; bestp = np.full(B, np.inf)
    A = mod_matrix(H)
    for u in range(U):
        s = A @ (ph[u][:,:,None]*D).reshape(K*M,-1)
        pa = papr_os_db(s)
        sel = pa < bestp
        if best is None: best = s.copy()
        best[:, sel] = s[:, sel]; bestp = np.minimum(bestp, pa)
    return best

def clip_filter(s, cr_db, iters=2):
    """Repeated clipping (oversampled) and in-band filtering, Armstrong-type. cr: clip level rel. to rms."""
    for _ in range(iters):
        so = upsample(s)
        A = np.sqrt(np.mean(np.abs(so)**2, 0, keepdims=True))*10**(cr_db/20)
        mag = np.abs(so); so = np.where(mag > A, so*A/np.maximum(mag,1e-12), so)
        # back to in-band N samples (ideal filtering = keep the N in-band bins)
        S = np.fft.fft(so, axis=0)/LOS; h = N//2
        s = np.fft.ifft(np.concatenate([S[:h], S[-(N-h):]],0), axis=0)
    return s

# ---------------- power amplifier models ----------------
def rapp(x, Asat, pp=2.0):
    r = np.abs(x)
    return x/(1+(r/Asat)**(2*pp))**(1/(2*pp))
def saleh(x, Asat, aa=2.0, ba=1.0, ap=np.pi/3, bp=1.0):
    """Saleh TWTA (alpha_a=2, beta_a=1, alpha_phi=pi/3, beta_phi=1); r normalised to input saturation."""
    r = np.abs(x)/Asat
    return Asat*(aa*r/(1+ba*r**2))*np.exp(1j*(np.angle(x) + ap*r**2/(1+bp*r**2)))
def pa_apply(s, ibo_db, model='rapp2'):
    """apply PA on 4x oversampled signal; returns in-band N-sample signal and output/peak info.
    IBO defined w.r.t. input saturation amplitude: IBO = 10log10(Asat^2 / E|x|^2)."""
    so = upsample(s)
    Pin = np.mean(np.abs(so)**2)
    Asat = np.sqrt(Pin*10**(ibo_db/10))
    if model == 'rapp2': yo = rapp(so, Asat, 2.0)
    elif model == 'rapp3': yo = rapp(so, Asat, 3.0)
    elif model == 'rapp1': yo = rapp(so, Asat, 1.0)
    elif model == 'saleh': yo = saleh(so, Asat)
    S = np.fft.fft(yo, axis=0)/LOS; h = N//2
    y = np.fft.ifft(np.concatenate([S[:h], S[-(N-h):]],0), axis=0)
    return y, yo, Asat
