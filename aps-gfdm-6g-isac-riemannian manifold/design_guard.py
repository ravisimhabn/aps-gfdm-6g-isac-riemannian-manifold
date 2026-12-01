import numpy as np, sys, time, json; sys.path.insert(0,'.')
from expected import *; from opt import ralm
from multiprocessing import Pool
GAM=10.0; RHO=100.0; EPS=0.01
Hrc=np.load('out/Hrc.npy'); p0=np.ones(K)
REF=ExpProblem(0,GAM,(1,1)).parts(Hrc,p0,False)[:2]
IRC=comm_mi(Hrc,p0,RHO,False); IMIN=(1-EPS)*IRC
def job(a):
    Q,lam,seed=a
    r=np.random.default_rng(100+seed); H0=hybrid_bank(r.uniform(.3,.7,K),r.uniform(.15,.45,K),r.uniform(.25,.55,K))
    gp=GuardedProblem(ExpProblem(lam,GAM,REF),RHO,IMIN,rho_a=50.)
    w=BLWrap(gp,Q) if Q<56 else None
    X0=w.toC(H0) if w else H0
    t=time.time(); X,p,h=ralm(X0,p0,gp,w,outer=6,inner=150); dt=time.time()-t
    H=w.toH(X) if w else X
    np.save(f'out/desg/H_Q{Q}_l{lam}_s{seed}.npy',H); np.save(f'out/desg/h_Q{Q}_l{lam}_s{seed}.npy',h)
    _,Lp,mi=ExpProblem(lam,GAM,REF).evaluate(H,p0,False)
    return dict(Q=Q,lam=lam,seed=seed,t=dt,Lp=float(Lp),mi=float(mi),Ic=float(comm_mi(H,p0,RHO,False)),nu=gp.nu)
if __name__=='__main__':
    import os; os.makedirs('out/desg',exist_ok=True)
    jobs=[(Q,l,s) for Q in [7,14,21,28,56] for l in [0.0,0.15,0.3,0.45,0.6,0.75,0.9] for s in range(3)]
    with Pool(2) as P: res=P.map(job,jobs,chunksize=1)
    json.dump(dict(res=res,IRC=IRC,IMIN=IMIN,REF=REF),open('out/desg/summary.json','w')); print('done')
