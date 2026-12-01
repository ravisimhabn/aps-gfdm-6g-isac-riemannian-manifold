import numpy as np, sys, json; sys.path.insert(0,'.')
from expected import *
rng=np.random.default_rng(42)
S=json.load(open('out/desg/summary.json')); REF=tuple(S['REF'])
H=np.load('out/Hfinal_Q28.npy'); p=rng.uniform(.6,1.4,K); p*=K/p.sum()
res={}
def rel(fd,an): return abs(fd-an)/max(abs(fd),1e-12)
terms={'PAPR surrogate':ExpProblem(0.0,10.,(1,1)), 'Sensing MI':ExpProblem(1.0,10.,(1,-1)), 'Merit (lambda=0.3, guard)':GuardedProblem(ExpProblem(0.3,10.,REF),100.,S['IMIN']*1.02,nu=0.8,rho_a=50.)}
for nm,pr in terms.items():
    J,_,_,GH,gp=pr.evaluate(H,p)
    eH=[];ep=[]
    for t in range(20):
        V=rng.standard_normal(H.shape); e=1e-6
        fd=(pr.evaluate(H+e*V,p,False)[0]-pr.evaluate(H-e*V,p,False)[0])/(2*e); eH.append(rel(fd,np.sum(GH*V)))
        v=rng.standard_normal(K); fd=(pr.evaluate(H,p+e*v,False)[0]-pr.evaluate(H,p-e*v,False)[0])/(2*e); ep.append(rel(fd,gp@v))
    res[nm]=dict(H=max(eH),p=max(ep)); print(nm,max(eH),max(ep))
Ic,GH,gp=comm_mi(H,p,100.); eH=[];ep=[]
for t in range(20):
    V=rng.standard_normal(H.shape); e=1e-6
    eH.append(rel((comm_mi(H+e*V,p,100.,False)-comm_mi(H-e*V,p,100.,False))/(2*e),np.sum(GH*V)))
    v=rng.standard_normal(K); ep.append(rel((comm_mi(H,p+e*v,100.,False)-comm_mi(H,p-e*v,100.,False))/(2*e),gp@v))
res['Communication MI']=dict(H=max(eH),p=max(ep)); print('Ic',max(eH),max(ep))
# closed form vs Monte Carlo
D,_=qam_symbols(rng,(K,M,40000)); s=transmit(H,p,D); so=upsample(s)
Lmc=np.mean(np.abs(so)**4)/np.mean(np.abs(so)**2)**2; Lcf=ExpProblem(0,10.,(1,1)).parts(H,p,False)[0]
res['Lp_mc']=float(Lmc); res['Lp_cf']=float(Lcf)
for g in [0,10,20]:
    res[f'MI_mc_{g}']=float(MIs(s[:,:20000],10**(g/10))[0]); res[f'MI_cf_{g}']=float(ExpProblem(1,10**(g/10),(1,1)).parts(H,p,False)[1])
print(res); json.dump(res,open('out/e0.json','w'))
