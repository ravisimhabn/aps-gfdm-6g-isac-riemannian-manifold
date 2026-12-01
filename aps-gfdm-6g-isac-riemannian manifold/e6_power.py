import numpy as np, sys, json, time; sys.path.insert(0,'.')
from expected import *; from opt import rcg
from waveforms import *
GAM=10.0; RHO=100.0
sm=json.load(open('out/desg/summary.json')); REF=tuple(sm['REF']); IMIN=sm['IMIN']
Q=int(sys.argv[1]); LAM=0.3
Hf=np.load(f'out/Hfinal_Q{Q}.npy')
gp=GuardedProblem(ExpProblem(LAM,GAM,REF),RHO,IMIN,nu=json.load(open('out/final_meta.json'))[str(Q)]['nu'],rho_a=50.)
w=BLWrap(gp,Q)
rng=np.random.default_rng(21); Dte,_=qam_symbols(rng,(K,M,2000))
def gains(H,h):
    G=np.abs(np.fft.fft(H,axis=1))**2; Hc=np.abs(np.fft.fft(h,N))**2
    out=np.zeros(K)
    for k in range(K):
        Gk=np.roll(G[k],k*M); out[k]=np.sum(Gk*Hc)/np.sum(Gk)
    return out
def wf(a,P):
    lo,hi=0,1e3
    for _ in range(100):
        mu=(lo+hi)/2; p=np.maximum(mu-1/a,0)
        lo,hi=(mu,hi) if p.sum()<P else (lo,mu)
    return np.maximum((lo+hi)/2-1/a,0)
snr_c=float(sys.argv[2]); rc=10**(snr_c/10)
zetas=[0,0.25,0.5,0.75,1.0]; NCH=int(sys.argv[3])
res={z:dict(R=[],MI=[],PAPR=[],kkt=[]) for z in zetas}; base={'uniform':dict(R=[],MI=[],PAPR=[]),'waterfill':dict(R=[],MI=[],PAPR=[])}
def ev(H,p):
    s=transmit(H,p,Dte); return MIs(s,GAM)[0], np.quantile(papr_os_db(s),0.99)
t0=time.time()
for c in range(NCH):
    h=draw_channel(rng); a=rc*gains(Hf,h)
    Ru=np.mean(np.log2(1+a)); pw=wf(a,K); pw=np.maximum(pw,1e-3); pw*=K/pw.sum(); Rw=np.mean(np.log2(1+a*pw))
    for nm,p in [('uniform',np.ones(K)),('waterfill',pw)]:
        mi,pa=ev(Hf,p); base[nm]['R'].append(np.mean(np.log2(1+a*p))); base[nm]['MI'].append(mi); base[nm]['PAPR'].append(pa)
    for z in zetas:
        Rmin=Ru+z*(Rw-Ru)-1e-6
        X=w.toC(Hf); p=np.ones(K)
        X,p,h_=rcg(X,p,w,iters=30,power=dict(tau=5.0,a=a,Ptot=K,Rmin=Rmin))
        H=w.toH(X); mi,pa=ev(H,p)
        res[z]['R'].append(np.mean(np.log2(1+a*p))); res[z]['MI'].append(mi); res[z]['PAPR'].append(pa)
        res[z]['kkt'].append(dict(sum=float(p.sum()),minp=float(p.min()),Rgap=float(np.mean(np.log2(1+a*p))-Rmin),maxinc=float(np.max(np.diff(h_[:,0]))),maxinc2=float(np.max(np.diff(h_[1:,0])))))
    if c%10==0: print(c,time.time()-t0,flush=True)
summ={'zeta':zetas,'prop':{str(z):{k:float(np.mean(v)) for k,v in res[z].items() if k!='kkt'} for z in zetas},
      'base':{k:{kk:float(np.mean(vv)) for kk,vv in v.items()} for k,v in base.items()},
      'kkt_worst':{str(z):dict(sumdev=float(max(abs(x['sum']-K) for x in res[z]['kkt'])),minp=float(min(x['minp'] for x in res[z]['kkt'])),Rgap=float(min(x['Rgap'] for x in res[z]['kkt'])),maxinc=float(max(x['maxinc'] for x in res[z]['kkt'])),maxinc2=float(max(x['maxinc2'] for x in res[z]['kkt']))) for z in zetas}}
json.dump(summ,open(f'out/e6_Q{Q}_snr{int(snr_c)}.json','w')); print(json.dumps(summ,indent=1))
