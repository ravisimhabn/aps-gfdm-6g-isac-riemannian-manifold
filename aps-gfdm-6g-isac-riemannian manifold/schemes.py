import numpy as np, sys; sys.path.insert(0,'.')
from core import *; from waveforms import *
P1=np.ones(K)
def load_designs():
    d={'GFDM-RC':np.load('out/Hrc.npy')}
    for Q in [14,28,56]:
        d[f'Proposed (Q={Q})']=np.load(f'out/Hfinal_Q{Q}.npy')
    return d
def make(name, D, rng, des):
    """returns transmitted N x B block and the N x KM modulation matrix used by the receiver"""
    if name=='CP-OFDM': A=np.fft.ifft(np.eye(N),axis=0)*np.sqrt(N)
    elif name=='DFT-s-OFDM': A=np.eye(N, dtype=complex)
    elif name=='GFDM-RC + SLM (U=4)':
        A=mod_matrix(des['GFDM-RC']); return slm(des['GFDM-RC'],D,4,rng), A
    elif name=='GFDM-RC + CF (CR=4 dB)':
        A=mod_matrix(des['GFDM-RC']); s=clip_filter(A@D.reshape(N,-1),4.0); return s/np.sqrt(np.mean(np.abs(s)**2)), A
    else: A=mod_matrix(des[name])
    return A@D.reshape(N,-1), A
