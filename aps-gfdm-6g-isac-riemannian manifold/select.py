import numpy as np, json, sys; sys.path.insert(0,'.')
from expected import *
GAM=10.0
Hrc = rownorm(np.tile(rc_pulse(0.3),(K,1))); p0=np.ones(K)
REF = ExpProblem(0,GAM,(1,1)).parts(Hrc,p0,False)[:2]
def best(Q, lam=0.3):
    bestJ=np.inf
    for s in range(5):
        H=np.load(f'out/desg/H_Q{Q}_l{lam}_s{s}.npy')
        J=ExpProblem(lam,GAM,REF).evaluate(H,p0,False)[0]
        if J<bestJ: bestJ, Hb = J, H
    return Hb
if __name__=='__main__':
    for Q in [7,14,21,28,56]:
        np.save(f'out/Hsel_Q{Q}.npy', best(Q))
    np.save('out/Hrc.npy', Hrc)
    print(REF)
