import numpy as np, json, sys, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.family':'serif','font.serif':['STIXGeneral','DejaVu Serif'],'mathtext.fontset':'stix',
 'font.size':9,'axes.labelsize':9,'legend.fontsize':7.5,'xtick.labelsize':8,'ytick.labelsize':8,
 'axes.grid':True,'grid.alpha':0.3,'grid.linestyle':':','lines.linewidth':1.4,'savefig.bbox':'tight','savefig.pad_inches':0.02,'pdf.fonttype':42,'ps.fonttype':42})
OUT='/home/claude/work/figs/'
STY={'CP-OFDM':dict(color='#1f77b4',ls='-',marker='o'),
     'DFT-s-OFDM':dict(color='#9467bd',ls='-',marker='v'),
     'GFDM-RC':dict(color='#7f7f7f',ls='-',marker='s'),
     'GFDM-RC + SLM (U=4)':dict(color='#8c564b',ls='--',marker='D'),
     'GFDM-RC + CF (CR=4 dB)':dict(color='#e377c2',ls='--',marker='x'),
     'Proposed (Q=7)':dict(color='#2ca02c',ls='-.',marker='^'),
     'Proposed (Q=14)':dict(color='#17becf',ls='-.',marker='<'),
     'Proposed (Q=21)':dict(color='#d62728',ls='-',marker='*'),
     'Proposed (Q=28)':dict(color='#bcbd22',ls='-.',marker='>'),
     'Proposed (Q=56)':dict(color='#ff7f0e',ls='--',marker='P')}
def sty(k,me=None):
    d=dict(STY.get(k,dict(color='k')))
    if me: d['markevery']=me
    d['markersize']=4.5; return d
def save(fig,name):
    fig.savefig(OUT+name+'.pdf'); fig.savefig(OUT+name+'.png',dpi=300); plt.close(fig)
