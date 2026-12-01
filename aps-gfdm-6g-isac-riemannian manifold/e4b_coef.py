import numpy as np, sys, time, json; sys.path.insert(0,'.')
from expected import *; from evo import *
S=json.load(open('out/desg/summary.json')); REF=tuple(S['REF']); IMIN=S['IMIN']
GAM=10.0; Q=28; LAM=0.3; RHO=100.0; NU=json.load(open('out/final_meta.json'))[str(Q)]['nu']; p0=np.ones(K)
m=GuardedProblem(ExpProblem(LAM,GAM,REF),RHO,IMIN,nu=NU,rho_a=50.); wC=BLWrap(m,Q); dC=K*(2*Q+1)
def init(n,seed):
    r=np.random.default_rng(seed); X=[]
    for i in range(n):
        H0=hybrid_bank(r.uniform(.3,.7,K),r.uniform(.15,.45,K),r.uniform(.25,.55,K)); X.append(wC.toC(H0).ravel())
    return np.array(X)
fC=lambda x: m.evaluate(wC.toH(rownorm(x.reshape(K,-1))),p0,False)[0]
lo,hi=-np.ones(dC),np.ones(dC)
out=json.load(open('out/e4.json'))
for alg in ['GA','PSO']:
    r=np.random.default_rng(5); t=time.time()
    xb,Fb,h,nev=(ga if alg=='GA' else pso)(fC,lo,hi,pop=40,gens=100,rng=r,X0=init(40,7)); dt=time.time()-t
    np.save(f'out/H_{alg}_coef.npy',wC.toH(rownorm(xb.reshape(K,-1))))
    out[f'{alg}-coef']=dict(J=h.tolist(),t=dt,nev=nev); print(alg,'coef J %.5f t %.1f'%(Fb,dt),flush=True)
base=ExpProblem(LAM,GAM,REF)
def fm(x):
    H=wC.toH(rownorm(x.reshape(K,-1))); _,Lp,mi=base.evaluate(H,p0,False); v=max(0.0,(IMIN-comm_mi(H,p0,RHO,False))/IMIN)
    return np.array([Lp+100*v,-mi+100*v])
r=np.random.default_rng(9); t=time.time(); X,F,nev=nsga2(fm,lo,hi,pop=60,gens=100,rng=r,X0=init(60,8)); dt=time.time()-t
out['NSGA2-coef']=dict(F=F.tolist(),t=dt,nev=nev); print('NSGA2 coef',dt,len(F),F[:,0].min(),(-F[:,1]).max())
json.dump(out,open('out/e4.json','w'))
