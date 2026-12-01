import numpy as np, sys, json, time; sys.path.insert(0,'.')
from core import *; from waveforms import *
rng=np.random.default_rng(7)
SNRdB=np.arange(-5,35.1,2.5); NCH=300; NB=8
Hrc=np.load('out/Hrc.npy'); H14=np.load('out/Hfinal_Q14.npy'); H28=np.load('out/Hfinal_Q28.npy'); H56=np.load('out/Hfinal_Q56.npy'); p1=np.ones(K)
Fu=np.fft.fft(np.eye(N),axis=0)/np.sqrt(N)
mods={'CP-OFDM':Fu.conj().T, 'DFT-s-OFDM':np.eye(N), 'GFDM-RC':mod_matrix(Hrc),
      'Proposed (Q=14)':mod_matrix(H14),'Proposed (Q=28)':mod_matrix(H28), 'Proposed (Q=56)':mod_matrix(H56)}
names=list(mods)+['GFDM-RC + CF (CR=4 dB)']
err={k:np.zeros(len(SNRdB)) for k in names}; se={k:np.zeros(len(SNRdB)) for k in names}
nbits=0
def demod(z):
    return np.argmin(np.abs(z[...,None]-QAM16[None,None,:]),-1)
BITS=np.array([[ (i>>b)&1 for b in range(4)] for i in range(16)])
# Gray map: re index 0..3 and im index 0..3 -> gray bits
gray=np.array([0,1,3,2])
def bits_of(idx):
    r=idx//4; i=idx%4
    return np.concatenate([np.stack([(gray[r]>>1)&1,gray[r]&1],-1),np.stack([(gray[i]>>1)&1,gray[i]&1],-1)],-1)
t0=time.time()
for c in range(NCH):
    h=draw_channel(rng); hf=np.fft.fft(h,N)
    C=np.fft.ifft(hf[:,None]*np.fft.fft(np.eye(N),axis=0),axis=0)   # circulant
    D,idx=qam_symbols(rng,(K,M,NB)); d=D.reshape(N,NB); idx=idx.reshape(N,NB)
    tb=bits_of(idx)
    for k in names:
        if k.startswith('GFDM-RC + CF'):
            A=mods['GFDM-RC']; s=clip_filter(A@d,4.0); s/=np.sqrt(np.mean(np.abs(s)**2)); Ab=C@A
        else:
            A=mods[k]; s=A@d; Ab=C@A
        G=Ab.conj().T@Ab
        noise=(rng.standard_normal((N,NB))+1j*rng.standard_normal((N,NB)))/np.sqrt(2)
        for j,sn in enumerate(SNRdB):
            s2=10**(-sn/10)                      # E|s[n]|^2 = 1 for all schemes
            y=C@s+np.sqrt(s2)*noise
            Wm=np.linalg.solve(G+s2*np.eye(N),Ab.conj().T)
            WA=np.real(np.einsum('ij,ji->i',Wm,Ab))
            z=(Wm@y)/WA[:,None]
            sinr=WA/(1-WA)
            se[k][j]+=np.mean(np.minimum(np.log2(1+sinr),4))/NCH
            dec=demod(z); err[k][j]+=np.sum(bits_of(dec)!=tb)
    nbits+=tb.size
    if c%50==0: print(c, time.time()-t0, flush=True)
ber={k:(err[k]/nbits).tolist() for k in names}
json.dump(dict(snr=SNRdB.tolist(),ber=ber,se={k:v.tolist() for k,v in se.items()},nbits=nbits),open('out/e2.json','w'))
for k in names: print(k, np.round(np.log10(np.maximum(err[k]/nbits,1e-9)),2))
