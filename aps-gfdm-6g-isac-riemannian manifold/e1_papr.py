import numpy as np, sys, json; sys.path.insert(0,'.')
from core import *; from waveforms import *
rng=np.random.default_rng(2026)
B=20000
D,_=qam_symbols(rng,(K,M,B)); p1=np.ones(K); GAM=10.0
Hrc=np.load('out/Hrc.npy')
sch={}
sch['CP-OFDM']=tx_ofdm(D)
sch['DFT-s-OFDM']=tx_dfts(D)
sch['GFDM-RC']=tx_gfdm(Hrc,p1,D)
sch['GFDM-RC + SLM (U=4)']=slm(Hrc,D,4,rng)
_c=clip_filter(tx_gfdm(Hrc,p1,D),4.0); sch['GFDM-RC + CF (CR=4 dB)']=_c/np.sqrt(np.mean(np.abs(_c)**2))
sch['Proposed (Q=28) + SLM (U=4)']=slm(np.load('out/Hfinal_Q28.npy'),D,4,rng)
for Q in [7,14,21,28,56]:
    sch[f'Proposed (Q={Q})']=tx_gfdm(np.load(f'out/Hfinal_Q{Q}.npy'),p1,D)
res={}; ccdf={}
grid=np.arange(3,13.01,0.05)
for k,s in sch.items():
    pa=papr_os_db(s)
    ccdf[k]=[float(np.mean(pa>g)) for g in grid]
    mi=MIs(s[:,:5000],GAM)[0]
    mi0=MIs(s[:,:5000],1.0)[0]; mi20=MIs(s[:,:5000],100.0)[0]
    A=None
    res[k]=dict(mean=float(pa.mean()),p1e2=float(np.quantile(pa,0.99)),p1e3=float(np.quantile(pa,0.999)),MI0=float(mi0),MI10=float(mi),MI20=float(mi20))
    print(f"{k:28s} mean {pa.mean():.2f}  1e-2 {np.quantile(pa,.99):.2f}  1e-3 {np.quantile(pa,.999):.2f}  MI(0/10/20 dB) {mi0:.4f} {mi:.4f} {mi20:.4f}")
import numpy as _n
from expected import comm_mi
for Q in [7,14,21,28,56]:
    H=np.load(f'out/Hfinal_Q{Q}.npy'); Am=mod_matrix(H); ev=np.linalg.eigvalsh(Am.conj().T@Am); res[f'Proposed (Q={Q})'].update(Ic=float(comm_mi(H,p1,100.,False)),cond=float(ev.max()/ev.min()))
Am=mod_matrix(Hrc); ev=np.linalg.eigvalsh(Am.conj().T@Am); res['GFDM-RC'].update(Ic=float(comm_mi(Hrc,p1,100.,False)),cond=float(ev.max()/ev.min()))
print({k:(v.get('Ic'),v.get('cond')) for k,v in res.items()})
json.dump(dict(res=res,ccdf=ccdf,grid=grid.tolist()),open('out/e1.json','w'))
