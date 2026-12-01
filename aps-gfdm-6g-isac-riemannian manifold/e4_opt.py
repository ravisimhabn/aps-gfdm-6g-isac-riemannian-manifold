import numpy as np, sys, time, json; sys.path.insert(0,'.')
from expected import *; from opt import rcg, riemannian_ao, ralm; from evo import *
S=json.load(open('out/desg/summary.json')); REF=tuple(S['REF']); IMIN=S['IMIN']
GAM=10.0; Q=28; LAM=0.3; RHO=100.0
meta=json.load(open('out/final_meta.json')); NU=meta[str(Q)]['nu']
p0=np.ones(K)
rng=np.random.default_rng(101)   # seed 1 start (same as selected design)
H0=hybrid_bank(rng.uniform(.3,.7,K),rng.uniform(.15,.45,K),rng.uniform(.25,.55,K))
out={}
class Cnt:
    def __init__(s,p): s.p=p; s.n=0
    def evaluate(s,X,p,g=True): s.n+=1; return s.p.evaluate(X,p,g)
    def toH(s,X): return s.p.toH(X)
    def toC(s,H): return s.p.toC(H)
# ---- (a) full RALM run (as used for the design) -> merit/Lp/MI traces
gp=GuardedProblem(ExpProblem(LAM,GAM,REF),RHO,IMIN,rho_a=50.); w=BLWrap(gp,Q)
t=time.time(); X,p,h=ralm(w.toC(H0),p0,gp,w,outer=6,inner=150); dt=time.time()-t
out['RALM-RCG']=dict(J=h[:,0].tolist(),Lp=h[:,1].tolist(),mi=h[:,2].tolist(),t=dt,Ic=float(comm_mi(w.toH(X),p0,RHO,False)))
print('RALM',dt,h[-1],flush=True)
# ---- (b) fixed-multiplier merit (nu of the final design): RCG vs RGD vs row-mixing update
def merit(): return GuardedProblem(ExpProblem(LAM,GAM,REF),RHO,IMIN,nu=NU,rho_a=50.)
for name in ['RCG','RGD','Row-mixing update']:
    m=merit(); P=Cnt(BLWrap(m,Q)); C0=P.toC(H0); t=time.time()
    if name=='RCG': X,p,h=rcg(C0,p0,P,iters=900)
    elif name=='RGD': X,p,h=riemannian_ao(C0,p0,P,iters=900,variant='correct')
    else: X,p,h=riemannian_ao(C0,p0,P,iters=900,variant='submitted',eta0=0.05)
    dt=time.time()-t; out[name]=dict(J=h[:,0].tolist(),Lp=h[:,1].tolist(),mi=h[:,2].tolist(),t=dt,nev=P.n)
    print(name,'J %.5f t %.2f nev %d'%(h[-1,0],dt,P.n),flush=True)
# ---- (c) MI-only weighting (lambda=1): proper retraction vs row-mixing update
b1=ExpProblem(1.0,GAM,REF); w1=BLWrap(b1,Q)
X,p,h=rcg(w1.toC(H0),p0,w1,iters=200); out['RCG lambda=1']=dict(mi=h[:,2].tolist())
X,p,h2=riemannian_ao(w1.toC(H0),p0,w1,iters=200,variant='submitted',eta0=0.05); out['Row-mixing lambda=1']=dict(mi=h2[:,2].tolist())
print('lam1',h[0,2],h[-1,2],h2[-1,2],flush=True)
# ---- (d) GA / PSO on the same merit: coefficient space and hybrid-parametric space
m=merit(); wC=BLWrap(m,Q); dC=K*(2*Q+1)
fC=lambda x: m.evaluate(wC.toH(rownorm(x.reshape(K,-1))),p0,False)[0]
fP=lambda x: m.evaluate(hybrid_bank(x[:K],x[K:2*K],x[2*K:]),p0,False)[0]
loP=np.concatenate([np.zeros(K),np.zeros(K),0.1*np.ones(K)]); hiP=np.concatenate([np.ones(K),np.ones(K),np.ones(K)])
for sp,f,lo,hi in [('coef',fC,-np.ones(dC),np.ones(dC)),('param',fP,loP,hiP)]:
    for alg in ['GA','PSO']:
        r=np.random.default_rng(5); t=time.time()
        xb,Fb,h,nev=(ga if alg=='GA' else pso)(f,lo,hi,pop=40,gens=100,rng=r); dt=time.time()-t
        Hb=wC.toH(rownorm(xb.reshape(K,-1))) if sp=='coef' else hybrid_bank(xb[:K],xb[K:2*K],xb[2*K:])
        np.save(f'out/H_{alg}_{sp}.npy',Hb)
        out[f'{alg}-{sp}']=dict(J=h.tolist(),t=dt,nev=nev); print(alg,sp,'J %.5f t %.1f nev %d'%(Fb,dt,nev),flush=True)
# ---- (e) NSGA-II on (Lp, -MI) with constraint C5 via constraint-violation penalty
base=ExpProblem(LAM,GAM,REF)
def mk(toH):
    def fm(x):
        H=toH(x); _,Lp,mi=base.evaluate(H,p0,False); v=max(0.0,(IMIN-comm_mi(H,p0,RHO,False))/IMIN)
        return np.array([Lp+100*v,-mi+100*v])
    return fm
for sp,f,lo,hi in [('coef',mk(lambda x: wC.toH(rownorm(x.reshape(K,-1)))),-np.ones(dC),np.ones(dC)),
                   ('param',mk(lambda x: hybrid_bank(x[:K],x[K:2*K],x[2*K:])),loP,hiP)]:
    r=np.random.default_rng(9); t=time.time(); X,F,nev=nsga2(f,lo,hi,pop=60,gens=100,rng=r); dt=time.time()-t
    out[f'NSGA2-{sp}']=dict(F=F.tolist(),t=dt,nev=nev); print('NSGA2',sp,'t %.1f'%dt,'front',len(F),F[:,0].min(),(-F[:,1]).max(),flush=True)
json.dump(out,open('out/e4.json','w'))
