import numpy as np, json, sys
sys.path.insert(0,'.')
from plots import *
which=sys.argv[1:] if len(sys.argv)>1 else ['opt','ccdf','trade','ber','pa','psd','roc','power','rd']
def fig_opt():
    d=json.load(open('out/e4.json'))
    fig,ax=plt.subplots(1,3,figsize=(7.2,2.35))
    for k,c,ls in [('RCG','#d62728','-'),('RGD','#1f77b4','--'),('Row-mixing update','#7f7f7f',':')]:
        J=np.array(d[k]['J']); ax[0].plot(np.arange(len(J)),J,color=c,ls=ls,label={'RCG':'RCG (proposed)','RGD':'Riemannian GD','Row-mixing update':'Row-mixing update'}[k])
    JRC=json.load(open('out/e4c.json'))['GFDM-RC (reference)']['merit']; ax[0].axhline(JRC,color='k',lw=0.8,ls='-.'); ax[0].text(560,JRC-0.006,'GFDM-RC',fontsize=7)
    ax[0].set_xlabel('Iteration'); ax[0].set_ylabel(r'Merit $\mathcal{L}$'); ax[0].set_ylim(0.34,0.44); ax[0].legend(loc='upper right',bbox_to_anchor=(1,0.9)); ax[0].set_title('(a) manifold updates',fontsize=8.5)
    nev_r=d['RCG']['nev']; J=np.array(d['RCG']['J']); ax[1].semilogx(np.linspace(1,nev_r,len(J)),J,color='#d62728',label='RCG (proposed)')
    for k,c,ls in [('GA-param','#2ca02c','--'),('PSO-param','#9467bd','--'),('GA-coef','#2ca02c',':'),('PSO-coef','#9467bd',':')]:
        J=np.array(d[k]['J']); nev=d[k]['nev']; x=np.linspace(40,nev,len(J)); ax[1].semilogx(x,J,color=c,ls=ls,label=k.replace('-param',' (hybrid param.)').replace('-coef',r' ($\mathbf{C}$ space)'))
    ax[1].axhline(JRC,color='k',lw=0.8,ls='-.')
    ax[1].set_xlabel('Objective evaluations'); ax[1].set_ylim(0.34,0.44); ax[1].legend(fontsize=6.0,loc='lower left'); ax[1].set_title('(b) vs. GA / PSO',fontsize=8.5)
    a=np.array(d['RCG lambda=1']['mi']); b=np.array(d['Row-mixing lambda=1']['mi'])
    ax[2].plot(a,color='#d62728',label='row-wise retraction'); ax[2].plot(b,color='#7f7f7f',ls=':',label='row-mixing update')
    ax[2].set_xlabel('Iteration'); ax[2].set_ylabel(r'$\bar I_{\rm s}$ (bits/bin), $\lambda=1$'); ax[2].legend(); ax[2].set_title(r'(c) sensing-only weighting',fontsize=8.5)
    fig.tight_layout(w_pad=0.6); save(fig,'Fig2_optimiser')
def fig_ccdf():
    d=json.load(open('out/e1.json')); g=np.array(d['grid'])
    fig,ax=plt.subplots(figsize=(4.4,3.1))
    order=['CP-OFDM','GFDM-RC','GFDM-RC + SLM (U=4)','GFDM-RC + CF (CR=4 dB)','DFT-s-OFDM','Proposed (Q=14)','Proposed (Q=28)','Proposed (Q=56)','Proposed (Q=28) + SLM (U=4)']
    for k in order:
        c=np.array(d['ccdf'][k]); m=c>0
        st=sty(k,me=20) if k in STY else dict(color='#d62728',ls=':',marker='*',markevery=20,markersize=4.5)
        ax.semilogy(g[m],c[m],label=k,**st)
    ax.set_ylim(1e-4,1); ax.set_xlim(4,11.5); ax.set_xlabel(r'PAPR threshold $\gamma_0$ (dB), $L=4$'); ax.set_ylabel(r'$\Pr\{\mathrm{PAPR}>\gamma_0\}$')
    ax.legend(fontsize=6.4,loc='lower left',ncol=1); save(fig,'Fig3_PAPR_CCDF')
def fig_trade():
    e1=json.load(open('out/e1.json'))['res']; S=json.load(open('out/desg/summary.json')); e4=json.load(open('out/e4.json'))
    fig,ax=plt.subplots(1,2,figsize=(7.2,2.7))
    Qs=[7,14,21,28,56]; pa=[e1[f'Proposed (Q={q})']['p1e2'] for q in Qs]; mi=[e1[f'Proposed (Q={q})']['MI10'] for q in Qs]
    ic=[e1[f'Proposed (Q={q})']['Ic'] for q in Qs]
    ax[0].plot(Qs,pa,'-o',color='#d62728',label='Proposed: PAPR at $10^{-2}$'); ax[0].axhline(e1['GFDM-RC']['p1e2'],color='#7f7f7f',ls='--',label='GFDM-RC'); ax[0].axhline(e1['DFT-s-OFDM']['p1e2'],color='#9467bd',ls=':',label='DFT-s-OFDM')
    ax[0].set_xlabel('Spectral support $Q$ (bins)'); ax[0].set_ylabel('PAPR at CCDF $10^{-2}$ (dB)'); ax[0].set_xticks(Qs)
    a2=ax[0].twinx(); a2.plot(Qs,100*(np.array(mi)/e1['GFDM-RC']['MI10']-1),'-s',color='#1f77b4',ms=4,label=r'$\Delta\bar I_{\rm s}$'); a2.plot(Qs,100*(np.array(ic)/e1['GFDM-RC']['Ic']-1),'-^',color='#2ca02c',ms=4,label=r'$\Delta I_{\rm c}^{(0)}$')
    a2.set_ylabel('Change vs GFDM-RC (%)'); a2.set_ylim(-3,3); a2.grid(False)
    h1,l1=ax[0].get_legend_handles_labels(); h2,l2=a2.get_legend_handles_labels(); ax[0].legend(h1+h2,l1+l2,fontsize=6.2,loc='upper right',bbox_to_anchor=(0.88,0.93)); ax[0].set_title('(a) effect of the spectral support',fontsize=8.5)
    # Pareto plane (closed-form objectives, Q=28 feasible set)
    REF=S['REF']
    for Q,c,mk in [(28,'#d62728','*'),(14,'#17becf','<'),(56,'#ff7f0e','P')]:
        P=[(x['Lp'],x['mi']) for x in S['res'] if x['Q']==Q and x['Ic']>=S['IMIN']*0.998]
        P=np.array(P); ax[1].scatter(P[:,0],P[:,1],s=34,marker=mk,facecolors=c,edgecolors='k',linewidths=0.3,alpha=1.0,label=f'Proposed, $\\lambda$ sweep ($Q={Q}$)',zorder=3)
    for k,c,mk in [('NSGA2-coef','#2ca02c','o'),('NSGA2-param','#9467bd','s')]:
        F=np.array(e4[k]['F']); ok=F[:,0]<10; ax[1].scatter(F[ok,0],-F[ok,1],s=9,marker=mk,facecolors='none',edgecolors=c,label=k.replace('NSGA2-coef',r'NSGA-II ($\mathbf{C}$ space, $Q=28$)').replace('NSGA2-param','NSGA-II (hybrid param.)'))
    ax[1].scatter([REF[0]],[REF[1]],marker='s',color='k',s=22,label='GFDM-RC',zorder=4)
    ax[1].set_xlabel(r'PAPR surrogate $\Lambda_{\rm P}$'); ax[1].set_ylabel(r'$\bar I_{\rm s}$ (bits/bin, closed form)'); ax[1].legend(fontsize=5.8,loc='upper left'); ax[1].set_title('(b) Pareto plane, guard C5 enforced',fontsize=8.5)
    fig.tight_layout(w_pad=0.8); save(fig,'Fig4_tradeoff')
def fig_ber():
    d=json.load(open('out/e2.json')); s=np.array(d['snr'])
    fig,ax=plt.subplots(1,2,figsize=(7.2,2.8))
    for k,v in d['ber'].items():
        v=np.array(v); m=v>0; ax[0].semilogy(s[m],v[m],label=k,**sty(k))
    ax[0].set_ylim(1e-6,0.5); ax[0].set_xlabel('SNR (dB)'); ax[0].set_ylabel('BER'); ax[0].legend(fontsize=6.3,loc='lower left'); ax[0].set_title('(a) uncoded 16-QAM, TDL-C, MMSE',fontsize=8.5)
    for k,v in d['se'].items():
        if 'CF' in k: continue
        ax[1].plot(s,v,label=k,**sty(k))
    ax[1].set_xlabel('SNR (dB)'); ax[1].set_ylabel('SE (bit/s/Hz)'); ax[1].legend(fontsize=6.3,loc='lower right'); ax[1].set_title('(b) post-MMSE spectral efficiency',fontsize=8.5)
    fig.tight_layout(w_pad=0.8); save(fig,'Fig5_BER_SE')
def fig_pa():
    d=json.load(open('out/e3.json')); ibo=np.array(d['ibo'])
    fig,ax=plt.subplots(1,2,figsize=(7.2,2.7))
    for k,v in d['rapp2'].items():
        ax[0].plot(ibo,v['evm'],label=k,**sty(k,me=3)); ax[1].plot(ibo,v['aclr'],label=k,**sty(k,me=3))
    ax[0].axhline(8,color='k',lw=0.8,ls='-.'); ax[0].text(9.2,8.6,'EVM target 8%',fontsize=7)
    ax[0].set_xlabel('Input back-off (dB)'); ax[0].set_ylabel('EVM (%)'); ax[0].set_ylim(0,20); ax[0].legend(fontsize=6.2); ax[0].set_title('(a) Rapp PA, $p=2$',fontsize=8.5)
    ax[1].set_xlabel('Input back-off (dB)'); ax[1].set_ylabel('ACLR (dB)'); ax[1].set_title('(b) adjacent-channel leakage ratio',fontsize=8.5)
    fig.tight_layout(w_pad=0.8); save(fig,'Fig6_PA')
def fig_psd():
    d=json.load(open('out/e7.json'))
    fig,ax=plt.subplots(1,2,figsize=(7.2,2.6),sharey=True)
    for i,(key,tt) in enumerate([('linear','(a) linear transmitter'),('rapp2_ibo6','(b) Rapp PA, $p=2$, IBO = 6 dB')]):
        f=np.array(d[key]['f'])
        for k,v in d[key].items():
            if k=='f': continue
            st=sty(k); st.pop('marker'); ax[i].plot(f,v,label=k,lw=1.0,**st)
        ax[i].set_xlim(-1.5,1.5); ax[i].set_xticks([-1.5,-1,-0.5,0,0.5,1,1.5]); ax[i].set_ylim(-90,5); ax[i].set_xlabel('Normalised frequency $f/B$'); ax[i].set_title(tt,fontsize=8.5)
    ax[0].set_ylabel('PSD (dB, normalised)'); ax[1].legend(fontsize=6.2,loc='upper right')
    fig.tight_layout(w_pad=0.6); save(fig,'Fig7_PSD')
def fig_roc():
    fig,ax=plt.subplots(1,2,figsize=(7.2,2.7),sharey=True)
    for i,(fn,tt) in enumerate([('out/e5_equal.json','(a) equal mean transmit power'),('out/e5_peak.json','(b) peak-power limited (Rapp PA, EVM 8%)')]):
        d=json.load(open(fn))
        for k,v in d.items():
            pf=np.array(v['pf']); pd=np.array(v['pd']); m=pf>0
            ax[i].semilogx(pf[m],pd[m],label=k,**sty(k,me=25))
        ax[i].set_xlim(1e-6,1e-1); ax[i].set_xlabel(r'$P_{\rm FA}$'); ax[i].set_title(tt,fontsize=8.5)
    ax[0].set_ylabel(r'$P_{\rm D}$'); ax[0].legend(fontsize=6.4,loc='upper left')
    fig.tight_layout(w_pad=0.6); save(fig,'Fig9_ROC')
def fig_power():
    fig,ax=plt.subplots(figsize=(4.4,3.0))
    for Q,c,mk in [(7,'#2ca02c','^'),(28,'#d62728','*')]:
        d=json.load(open(f'out/e6_Q{Q}_snr0.json')); z=d['zeta']
        R=[d['prop'][str(x)]['R'] for x in z]; MI=[d['prop'][str(x)]['MI'] for x in z]
        ax.plot(R,MI,'-',marker=mk,color=c,ms=6,label=f'Proposed AO, $R_{{\\min}}$ sweep ($Q={Q}$)')
        for x,r,m in zip(z,R,MI): ax.annotate(f'{x}',(r,m),textcoords='offset points',xytext=(4,2),fontsize=6.5,color=c)
        for k,mk2 in [('uniform','s'),('waterfill','o')]:
            b=d['base'][k]; ax.scatter([b['R']],[b['MI']],marker=mk2,facecolors='none',edgecolors=c,s=40,zorder=4)
    ax.scatter([],[],marker='s',facecolors='none',edgecolors='k',label='uniform power'); ax.scatter([],[],marker='o',facecolors='none',edgecolors='k',label='water-filling')
    ax.set_xlabel(r'Communication rate $R(\mathbf{p})$ (bit/s/Hz), SNR 0 dB'); ax.set_ylabel(r'$\bar I_{\rm s}$ (bits/bin, Monte Carlo)'); ax.legend(fontsize=6.5,loc='lower left')
    save(fig,'Fig10_power')
def fig_rd_impl():
    from e5_sense import rd_map, frame, dr, LAM, TB, NB, load_designs, N
    des=load_designs(); rng=np.random.default_rng(77)
    s=frame('Proposed (Q=28)',rng,des); s=s/np.sqrt(np.mean(np.abs(s)**2))
    tg=[(12.3,-35.0,1.0),(13.8,-21.0,0.8),(27.6,18.0,0.6),(41.2,44.0,0.5)]
    P=rd_map(s,tg,10**(-12/10),rng)
    P=10*np.log10(P/P.max()); nr=34
    vax=(np.arange(NB)-NB//2)/(NB*TB)*LAM/2; rax=np.arange(N)*dr
    fig,ax=plt.subplots(figsize=(4.4,3.0))
    im=ax.imshow(P[:nr,:].T,origin='lower',aspect='auto',extent=[rax[0]-dr/2,rax[nr-1]+dr/2,vax[0],vax[-1]],vmin=-50,vmax=0,cmap='viridis')
    for (r,v,_) in tg: ax.plot(r,v,'o',mfc='none',mec='w',ms=9,mew=0.9)
    ax.set_ylim(-80,80); ax.set_xlabel('Range (m)'); ax.set_ylabel('Radial velocity (m/s)'); ax.grid(False)
    cb=fig.colorbar(im,ax=ax); cb.set_label('Normalised power (dB)')
    save(fig,'Fig8_RangeDoppler')
fig_rd=fig_rd_impl

for w in which: globals()['fig_'+w]()
