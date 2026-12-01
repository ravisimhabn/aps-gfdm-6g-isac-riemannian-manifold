import numpy as np, sys, json; sys.path.insert(0,'.')
from expected import *
S=json.load(open('out/desg/summary.json')); REF=tuple(S['REF']); IMIN=S['IMIN']
NU=json.load(open('out/final_meta.json'))['28']['nu']
m=GuardedProblem(ExpProblem(0.3,10.,REF),100.,IMIN,nu=NU,rho_a=50.)
rng=np.random.default_rng(2027); D,_=qam_symbols(rng,(K,M,10000)); p1=np.ones(K)
e4=json.load(open('out/e4.json'))
rows={}
for nm,f,key in [('GFDM-RC (reference)','out/Hrc.npy',None),('RALM-RCG (proposed)','out/Hfinal_Q28.npy','RALM-RCG'),
                 ('GA, hybrid param.','out/H_GA_param.npy','GA-param'),('PSO, hybrid param.','out/H_PSO_param.npy','PSO-param'),
                 ('GA, C space','out/H_GA_coef.npy','GA-coef'),('PSO, C space','out/H_PSO_coef.npy','PSO-coef')]:
    H=np.load(f); L,Lp,mi=m.evaluate(H,p1,False); s=transmit(H,p1,D); pa=papr_os_db(s)
    r=dict(merit=float(L),Lp=float(Lp),p1e2=float(np.quantile(pa,.99)),MI=float(MIs(s[:,:5000],10.)[0]),Ic=float(comm_mi(H,p1,100.,False)))
    if key: r.update(t=e4[key]['t'],nev=e4[key].get('nev',None))
    rows[nm]=r; print(nm,r)
json.dump(rows,open('out/e4c.json','w'))
