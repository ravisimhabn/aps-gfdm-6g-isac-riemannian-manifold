import numpy as np, sys, json; sys.path.insert(0,'.')
from schemes import *
rng=np.random.default_rng(11); B=3000
D,_=qam_symbols(rng,(K,M,B)); d=D.reshape(N,-1)
des=load_designs()
names=['CP-OFDM','DFT-s-OFDM','GFDM-RC','GFDM-RC + SLM (U=4)']+[k for k in des if k.startswith('Proposed')]
IBO=np.arange(0,12.01,0.5); out={'ibo':IBO.tolist()}
for pam in ['rapp2','rapp3','saleh']:
    out[pam]={}
    for nm in names:
        s,A=make(nm,D,rng,des); Ap=np.linalg.pinv(A)
        if nm=='GFDM-RC + SLM (U=4)':  # receiver knows the selected phases (ideal SI): evaluate EVM on s directly
            ref=s
        evm=[];aclr=[];obo=[]
        for ibo in IBO:
            y,yo,Asat=pa_apply(s,ibo,pam)
            if nm=='GFDM-RC + SLM (U=4)':
                al=np.vdot(ref,y)/np.vdot(ref,ref); e=np.linalg.norm(y/al-ref)/np.linalg.norm(ref)
            else:
                dh=Ap@y; al=np.vdot(d,dh)/np.vdot(d,d); e=np.linalg.norm(dh/al-d)/np.linalg.norm(d)
            evm.append(100*e)
            So=np.abs(np.fft.fft(yo,axis=0))**2; h=N//2
            inb=So[:h].sum()+So[-(N-h):].sum(); adj=So[h:h+N].sum()+So[-(N-h)-N:-(N-h)].sum()
            aclr.append(10*np.log10(inb/(adj/2)))
            # output back-off: Psat_out / mean output power ; Psat_out = output power at input amplitude -> inf (Rapp) or at r=1 (Saleh)
            Psat_out = Asat**2
            obo.append(10*np.log10(Psat_out/np.mean(np.abs(yo)**2)))
        out[pam][nm]=dict(evm=evm,aclr=aclr,obo=obo)
        print(pam,nm,'EVM@IBO=4,6,8:',np.round([evm[8],evm[12],evm[16]],2),'ACLR@6:',round(aclr[12],1))
json.dump(out,open('out/e3.json','w'))
