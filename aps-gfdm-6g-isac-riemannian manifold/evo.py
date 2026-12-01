import numpy as np
def ga(f, lo, hi, pop=40, gens=100, rng=None, pc=0.9, eta_c=15, eta_m=20, log=None, X0=None):
    """real-coded GA: binary tournament, SBX, polynomial mutation, elitism (best 2 kept)."""
    d=lo.size; X=rng.uniform(lo,hi,(pop,d)) if X0 is None else X0.copy(); F=np.array([f(x) for x in X]); nev=pop
    hist=[F.min()]
    for g in range(gens):
        def tour():
            i,j=rng.integers(0,pop,2); return X[i] if F[i]<F[j] else X[j]
        kids=[]
        while len(kids)<pop-2:
            a,b=tour().copy(),tour().copy()
            if rng.random()<pc:
                u=rng.random(d); beta=np.where(u<=.5,(2*u)**(1/(eta_c+1)),(1/(2*(1-u)))**(1/(eta_c+1)))
                c1=.5*((1+beta)*a+(1-beta)*b); c2=.5*((1-beta)*a+(1+beta)*b); a,b=c1,c2
            for c in (a,b):
                m=rng.random(d)<1/d
                u=rng.random(d); dl=np.where(u<.5,(2*u)**(1/(eta_m+1))-1,1-(2*(1-u))**(1/(eta_m+1)))
                c[m]+=dl[m]*(hi-lo)[m]; np.clip(c,lo,hi,out=c); kids.append(c)
        kids=np.array(kids[:pop-2]); Fk=np.array([f(x) for x in kids]); nev+=len(kids)
        el=np.argsort(F)[:2]; X=np.vstack([X[el],kids]); F=np.concatenate([F[el],Fk])
        hist.append(F.min())
    return X[np.argmin(F)], F.min(), np.array(hist), nev
def pso(f, lo, hi, pop=40, gens=100, rng=None, w=0.72, c1=1.49, c2=1.49, X0=None):
    d=lo.size; X=rng.uniform(lo,hi,(pop,d)) if X0 is None else X0.copy(); V=np.zeros_like(X); F=np.array([f(x) for x in X]); nev=pop
    P=X.copy(); PF=F.copy(); gb=P[np.argmin(PF)].copy(); hist=[PF.min()]
    vmax=0.2*(hi-lo)
    for g in range(gens):
        r1,r2=rng.random((2,pop,d))
        V=np.clip(w*V+c1*r1*(P-X)+c2*r2*(gb-X),-vmax,vmax); X=np.clip(X+V,lo,hi)
        F=np.array([f(x) for x in X]); nev+=pop
        imp=F<PF; P[imp]=X[imp]; PF[imp]=F[imp]; gb=P[np.argmin(PF)].copy(); hist.append(PF.min())
    return gb, PF.min(), np.array(hist), nev
def nondom(F):
    n=len(F); S=[[] for _ in range(n)]; cnt=np.zeros(n,int); fronts=[[]]; rank=np.zeros(n,int)
    for i in range(n):
        for j in range(n):
            if np.all(F[i]<=F[j]) and np.any(F[i]<F[j]): S[i].append(j)
            elif np.all(F[j]<=F[i]) and np.any(F[j]<F[i]): cnt[i]+=1
        if cnt[i]==0: fronts[0].append(i)
    k=0
    while fronts[k]:
        nxt=[]
        for i in fronts[k]:
            for j in S[i]:
                cnt[j]-=1
                if cnt[j]==0: rank[j]=k+1; nxt.append(j)
        k+=1; fronts.append(nxt)
    return fronts[:-1], rank
def crowd(F):
    n,m=F.shape; d=np.zeros(n)
    for k in range(m):
        o=np.argsort(F[:,k]); d[o[0]]=d[o[-1]]=np.inf
        rngk=F[o[-1],k]-F[o[0],k]+1e-12
        d[o[1:-1]]+=(F[o[2:],k]-F[o[:-2],k])/rngk
    return d
def nsga2(fm, lo, hi, pop=60, gens=100, rng=None, eta_c=15, eta_m=20, X0=None):
    d=lo.size; X=rng.uniform(lo,hi,(pop,d)) if X0 is None else X0.copy(); F=np.array([fm(x) for x in X]); nev=pop
    for g in range(gens):
        fr,rank=nondom(F); cd=np.zeros(pop)
        for f_ in fr: cd[f_]=crowd(F[f_])
        def tour():
            i,j=rng.integers(0,pop,2)
            if rank[i]!=rank[j]: return X[i] if rank[i]<rank[j] else X[j]
            return X[i] if cd[i]>cd[j] else X[j]
        kids=[]
        while len(kids)<pop:
            a,b=tour().copy(),tour().copy()
            u=rng.random(d); beta=np.where(u<=.5,(2*u)**(1/(eta_c+1)),(1/(2*(1-u)))**(1/(eta_c+1)))
            c1=.5*((1+beta)*a+(1-beta)*b); c2=.5*((1-beta)*a+(1+beta)*b)
            for c in (c1,c2):
                m=rng.random(d)<1/d; u=rng.random(d)
                dl=np.where(u<.5,(2*u)**(1/(eta_m+1))-1,1-(2*(1-u))**(1/(eta_m+1)))
                c[m]+=dl[m]*(hi-lo)[m]; np.clip(c,lo,hi,out=c); kids.append(c)
        kids=np.array(kids[:pop]); Fk=np.array([fm(x) for x in kids]); nev+=pop
        XX=np.vstack([X,kids]); FF=np.vstack([F,Fk]); fr,_=nondom(FF); sel=[]
        for f_ in fr:
            if len(sel)+len(f_)<=pop: sel+=f_
            else:
                c=crowd(FF[f_]); o=np.argsort(-c); sel+=[f_[i] for i in o[:pop-len(sel)]]; break
        X,F=XX[sel],FF[sel]
    fr,_=nondom(F)
    return X[fr[0]], F[fr[0]], nev
