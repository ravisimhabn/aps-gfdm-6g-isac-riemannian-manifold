import numpy as np, sys, json; sys.path.insert(0,'.')
from schemes import *
from scipy.signal import resample_poly, welch
rng=np.random.default_rng(5); NBLK=600; OS=8
des=load_designs()
names=['CP-OFDM','DFT-s-OFDM','GFDM-RC','Proposed (Q=14)','Proposed (Q=28)','Proposed (Q=56)']
out={}
for pa in [None, 6.0]:
    key='linear' if pa is None else 'rapp2_ibo6'
    out[key]={}
    for nm in names:
        D,_=qam_symbols(rng,(K,M,NBLK)); s,_=make(nm,D,rng,des)
        s=s/np.sqrt(np.mean(np.abs(s)**2))
        x=np.concatenate([s[-NCP:],s],0).T.ravel()      # CP-prefixed stream
        xo=resample_poly(x,OS,1,window=('kaiser',10.0))
        if pa is not None:
            Pin=np.mean(np.abs(xo)**2); xo=rapp(xo,np.sqrt(Pin*10**(pa/10)),2.0)
        f,P=welch(xo,fs=OS,nperseg=4096,return_onesided=False,window='hann')
        o=np.argsort(f); f=f[o]; P=P[o]
        P=10*np.log10(P/np.max(P))
        out[key][nm]=P[::4].tolist(); out[key]['f']=f[::4].tolist()
        oob=np.mean(10**(np.array(P)[np.abs(f)>0.6]/10)); print(key,nm,'mean OOB (|f|>0.6 B) %.1f dB'%(10*np.log10(oob)))
json.dump(out,open('out/e7.json','w'))
