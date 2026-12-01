"""Monostatic sensing with the transmitted ISAC blocks: per-block matched filtering in frequency,
range IDFT, Doppler FFT over NB blocks, 2-D OS-CFAR, Monte Carlo ROC with random targets."""
import numpy as np, sys, json, time; sys.path.insert(0,'.')
from schemes import *
from scipy.ndimage import rank_filter
TB=(N+NCP)/FS; NB=256; LAM=C0/FC
dr=C0/(2*FS); dv=LAM/(2*NB*TB)
def frame(name, rng, des, ibo=None, pam='rapp2'):
    D,_=qam_symbols(rng,(K,M,NB)); s,A=make(name,D,rng,des)
    if ibo is not None:
        s=s/np.sqrt(np.mean(np.abs(s)**2))
        y,_,Asat=pa_apply(s,ibo,pam)
        s=y/Asat          # referred to the PA output saturation power (Psat = 1)
    return s     # (N, NB) transmitted (PA output, in-band) -- also the sensing reference
def rd_map(s, targets, snr_lin, rng):
    """targets: list of (range_m, vel_mps, complex amp^2 scale). Echo modelled in the frequency domain
    (delay < CP): Y_b[q] = sum_p beta_p S_b[q] e^{-j2pi q tau_p/N} e^{j2pi fD_p b TB} + W_b[q]."""
    S=np.fft.fft(s,axis=0)/np.sqrt(N)
    q=np.fft.fftfreq(N)*N; b=np.arange(NB)
    Y=np.zeros_like(S)
    for (r,v,beta) in targets:
        tau=2*r/C0*FS; fd=2*v/LAM
        Y+=beta*S*np.exp(-2j*np.pi*q[:,None]*tau/N)*np.exp(2j*np.pi*fd*b[None,:]*TB)
    W=(rng.standard_normal(S.shape)+1j*rng.standard_normal(S.shape))/np.sqrt(2)/np.sqrt(snr_lin)
    Y+=W
    Z=Y*np.conj(S)                                   # matched filter per bin
    rp=np.fft.ifft(Z,axis=0)                          # range profiles (N range bins)
    win=np.hanning(NB)[None,:]
    RD=np.fft.fftshift(np.fft.fft(rp*win,axis=1),axes=1)
    return np.abs(RD)**2
FOOT=None
def os_cfar(P, kfrac=0.75, tr=(4,8), gd=(1,2)):
    global FOOT
    if FOOT is None:
        f=np.ones((2*(tr[0]+gd[0])+1,2*(tr[1]+gd[1])+1),bool)
        c0,c1=tr[0]+gd[0],tr[1]+gd[1]; f[c0-gd[0]:c0+gd[0]+1,c1-gd[1]:c1+gd[1]+1]=False; FOOT=f
    n=FOOT.sum(); rk=int(kfrac*n)
    Zs=rank_filter(P,rank=rk,footprint=FOOT,mode='wrap')
    return P/np.maximum(Zs,1e-30)
def trial_stats(name, rng, des, snr_db, ibo=None, pgain_db=0.0, ntg=3):
    s=frame(name,rng,des,ibo)
    if ibo is None: s=s/np.sqrt(np.mean(np.abs(s)**2))
    # peak-power-limited case: s is PA output referred to Psat=1 (output power below 1 by OBO)
    tg=[]
    for _ in range(ntg):
        r=rng.uniform(3,45); v=rng.uniform(-60,60); amp=np.sqrt(rng.exponential(1.0))*np.exp(2j*np.pi*rng.random())
        tg.append((r,v,amp))
    P=rd_map(s,tg,10**(snr_db/10),rng)
    T=os_cfar(P)
    vb=np.fft.fftshift(np.fft.fftfreq(NB))*NB    # doppler bin index (centered)
    det=[]; mask=np.ones_like(T,bool)
    for (r,v,_) in tg:
        ri=r/dr; di=2*v/LAM*TB*NB
        ri0=int(np.round(ri)); di0=int(np.round(di))+NB//2
        rr=np.arange(ri0-1,ri0+2)%N; dd=np.arange(di0-1,di0+2)%NB
        det.append(T[np.ix_(rr,dd)].max())
        rr2=np.arange(ri0-3,ri0+4)%N; dd2=np.arange(di0-4,di0+5)%NB
        mask[np.ix_(rr2,dd2)]=False
    return np.array(det), T[mask]
def roc(name, des, snr_db, ntr, seed, ibo=None):
    rng=np.random.default_rng(seed)
    D=[];F=[]
    for t in range(ntr):
        d,f=trial_stats(name,rng,des,snr_db,ibo); D.append(d); F.append(f)
    D=np.concatenate(D); F=np.concatenate(F)
    th=np.logspace(0,4,400)
    pd=[(D>t).mean() for t in th]; pf=[(F>t).mean() for t in th]
    return dict(pd=pd,pf=pf,th=th.tolist())
if __name__=='__main__':
    des=load_designs()
    mode=sys.argv[1]
    out={}
    names=['CP-OFDM','DFT-s-OFDM','GFDM-RC','Proposed (Q=28)','Proposed (Q=56)']
    if mode=='equal':
        for nm in names:
            t=time.time(); out[nm]=roc(nm,des,float(sys.argv[3]),int(sys.argv[2]),1); print(nm,time.time()-t,flush=True)
    else:
        ops=json.load(open('out/e3_ops.json'))   # required IBO per scheme (EVM-constrained)
        for nm in names:
            t=time.time(); out[nm]=roc(nm,des,-38.0,int(sys.argv[2]),1,ibo=ops[nm]['ibo']) if False else roc(nm,des,float(sys.argv[3]),int(sys.argv[2]),1,ibo=ops[nm]['ibo']); print(nm,time.time()-t,flush=True)
    json.dump(out,open(f'out/e5_{mode}.json','w'))
