"""Figure 3 (NISQ resilience): draw from the tables written by prepare.py.

Sparse-RS / quantum first-hit cost ratio against marked-state density for BBHT and Vanilla
Grover at four noise levels; shaded band = noise envelope. The bootstrap intervals are kept
in data/main_figure_data.csv and not drawn.
Output: panel_bbht_noise_classic_no_errorbars.{pdf,svg,png} in this directory.
"""
from pathlib import Path
import csv,math
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import NullFormatter

OUT=Path(__file__).resolve().parent
SETTINGS=[
    ('CIFAR10-RGB111-WRN28-10-Adv-1pixel','CIFAR-10','WRN-28-10 (adv. trained)',13),
    ('Tiny-RGB111-ResNet50-1pixel','Tiny-ImageNet','ResNet-50 (transfer)',15),
    ('ImageNet-RGB111-ResNet50-Adv-1pixel','ImageNet','ResNet-50 (adv. trained)',19)]
NOISE=[(0.,'-',r'$p=0$ (clean)'),(.001,(0,(5,2.2)),r'$p=10^{-3}$'),
       (.005,(0,(5,2,1.1,2)),r'$p=5\times10^{-3}$'),
       (.01,(0,(1.1,1.7)),r'$p=10^{-2}$')]
COLORS={'BBHTOnly':'#67000d','VanillaGrover':'#00441b','GASBBHT':'#67000d'}
SHADES={'BBHTOnly':['#67000d','#a50f15','#de2d26','#fb6a4a'],
        'GASBBHT':['#67000d','#a50f15','#de2d26','#fb6a4a'],
        'VanillaGrover':['#00441b','#1b6f3a','#3aa55a','#74c476']}
ENVELOPE_COLORS={'BBHTOnly':'#a50f15','GASBBHT':'#a50f15','VanillaGrover':'#1b5e20'}
plt.rcParams.update({'font.family':'serif','font.serif':['DejaVu Serif'],'mathtext.fontset':'dejavuserif',
    'font.size':8.0,'axes.labelsize':8.5,'xtick.labelsize':7.8,'ytick.labelsize':7.8,
    'axes.linewidth':.8,'axes.spines.top':True,'axes.spines.right':True,
    'svg.fonttype':'none','pdf.fonttype':42,'ps.fonttype':42,
    'savefig.dpi':600,'xtick.direction':'out','ytick.direction':'out',
    'legend.frameon':False})

def read(name):
    with (OUT/'data'/name).open() as f:return list(csv.DictReader(f))

def draw(rows,component=False):
    stem='appendix_gas_bbht_noise_envelope' if component else 'panel_bbht_noise_classic_no_errorbars'
    methods=['GASBBHT'] if component else ['VanillaGrover','BBHTOnly']
    # Figure width is fixed at 180 mm; no tight-bbox crop changes its physical size.
    fig,axs=plt.subplots(1,3,figsize=(180/25.4,92/25.4))
    fig.subplots_adjust(left=.105,right=.982,bottom=.34,top=.845,wspace=.40)
    values=[float(r['mean_ratio']) for r in rows]
    extents=values+[float(r[k]) for r in rows for k in ['ci_low','ci_high'] if r[k]!='']
    assert all(math.isfinite(x) and x>0 for x in extents)
    if min(extents) <= 0:
        raise ValueError('All ratios and interval endpoints must be strictly positive for logarithmic axes')
    # Panel-specific limits retain every confidence interval and classical parity.
    # Show y-axis labels on every panel so the different scales remain explicit.
    limits=[(.02,100.),(.01,150.),(.003,150.)]
    plotted=intervals=0
    for a,(ax,(ds,title,model,n)) in enumerate(zip(axs,SETTINGS)):
        ymin,ymax=limits[a]
        ticks=[10.**e for e in range(-12,13) if ymin<=10.**e<=ymax]
        xmin=1e-4 if a==0 and not component else 1e-5
        ax.set(xscale='log',yscale='log',xlim=(xmin,.75),ylim=(ymin,ymax),
               xlabel=r'Marked-state density, $\rho$')
        ax.set_xticks([x for x in [1e-5,1e-4,1e-3,1e-2,1e-1] if x>=xmin]);ax.set_yticks(ticks)
        ax.xaxis.set_minor_formatter(NullFormatter());ax.yaxis.set_minor_formatter(NullFormatter())
        ax.tick_params(which='major',length=3.2,width=.8,pad=3)
        ax.tick_params(which='minor',length=1.7,width=.45)
        ax.set_axisbelow(True)
        ax.grid(which='major',color='#bfc2c5',lw=.45,alpha=.65,zorder=0)
        ax.grid(which='minor',color='#d3d5d7',lw=.28,alpha=.55,zorder=0)
        ax.axhline(1,color='#227BB5',lw=.8,zorder=1)
        for method in methods:
            primary=method!='VanillaGrover'
            marker='s' if primary else 'o'
            ee=sorted([r for r in read('noise_envelopes.csv') if r['dataset']==ds and r['method']==method],key=lambda r:int(r['decade']))
            assert len(ee)==(4 if a==0 else 5)
            ex=[float(r['bin_center']) for r in ee]
            lo_env=[float(r['lower']) for r in ee];hi_env=[float(r['upper']) for r in ee]
            assert all(x>0 for x in ex) and all(ymin<v<ymax for v in lo_env+hi_env)
            ax.fill_between(ex,lo_env,hi_env,color=ENVELOPE_COLORS[method],alpha=.09,linewidth=0,zorder=.6)
            for noise_index,(p,ls,label) in enumerate(NOISE):
                col=SHADES[method][noise_index]
                rr=sorted([r for r in rows if r['dataset']==ds and r['method']==method and float(r['p'])==p],
                          key=lambda r:int(r['decade']))
                assert len(rr)==(4 if a==0 else 5)
                xx=[float(r['bin_center']) for r in rr];yy=[float(r['mean_ratio']) for r in rr]
                assert all(x>0 for x in xx) and all(ymin<y<ymax for y in yy)
                z=5 if primary else 2
                ax.plot(xx,yy,color=col,ls=ls,lw=(1.65 if p==0 else 1.15) if primary else (1.3 if p==0 else .95),zorder=z)
                for r,x,y in zip(rr,xx,yy):
                    filled=int(r['images'])>=5
                    if filled:
                        lo,hi=float(r['ci_low']),float(r['ci_high'])
                        assert ymin<lo<=y<=hi<ymax
                        # Intervals are kept in the data but not drawn.
                        intervals+=1
                    ax.plot(x,y,ls='none',marker=marker,ms=(4.0 if p==0 else 2.8) if primary else (3.5 if p==0 else 2.5),
                            mec=col,mew=.75,mfc=col if filled else 'white',zorder=z+.2)
                    plotted+=1
        rr=sorted([r for r in rows if r['dataset']==ds and r['method']==methods[-1] and float(r['p'])==0],
                  key=lambda r:int(r['decade']))
        for r in rr:
            ax.text(float(r['bin_center']),1.035,r['images'],ha='center',va='bottom',
                    transform=ax.get_xaxis_transform(),fontsize=7.5,color='#555555')
        ax.text(.5,1.15,title+r' ($n=%d$)'%n,ha='center',va='bottom',transform=ax.transAxes,fontsize=9.0)
        ax.annotate('abc'[a],xy=(0,1),xycoords='axes fraction',xytext=(-17,25),
                    textcoords='offset points',ha='left',va='bottom',fontsize=10,fontweight='bold')
    ylabel=('First-hit cost ratio\nGAS-BBHT / BBHT-only' if component else
            r'First-hit cost ratio, $r_H$'+'\nSparse-RS (clean) / quantum')
    axs[0].set_ylabel(ylabel,rotation=90,rotation_mode='anchor')
    # A method-by-noise legend uses the exact colours, markers and styles
    # used by each plotted curve, including the lighter p=0.01 colours.
    legend_columns=[.40,.56,.72,.88]
    legend_rows=[('BBHTOnly','BBHT','s',.158),
                 ('VanillaGrover','Vanilla Grover','o',.112)]
    for x,(_,_,label) in zip(legend_columns,NOISE):
        fig.text(x,.205,label,ha='center',va='center',fontsize=7.8)
    legend_entries=[]
    for method,label,marker,y in legend_rows:
        fig.text(.275,y,label,ha='right',va='center',fontsize=7.8)
        for noise_index,(x,(p,ls,_)) in enumerate(zip(legend_columns,NOISE)):
            col=SHADES[method][noise_index]
            primary=method=='BBHTOnly'
            lw=(1.65 if p==0 else 1.15) if primary else (1.3 if p==0 else .95)
            ms=(4.0 if p==0 else 2.8) if primary else (3.5 if p==0 else 2.5)
            fig.add_artist(Line2D([x-.032,x+.032],[y,y],transform=fig.transFigure,
                                 color=col,ls=ls,lw=lw))
            fig.add_artist(Line2D([x],[y],transform=fig.transFigure,color=col,
                                 ls='none',marker=marker,ms=ms,mec=col,mfc=col,mew=.7))
            legend_entries.append(dict(method=method,p=p,color=col,marker=marker,style=ls))
    reference_handles=[Line2D([0],[0],color='#227BB5',lw=.8,label='Classical parity'),
                       Patch(facecolor='#777777',alpha=.14,edgecolor='none',label='Noise envelope')]
    fig.legend(handles=reference_handles,loc='lower center',bbox_to_anchor=(.54,.012),
               ncol=2,fontsize=7.8,handlelength=2.2,columnspacing=1.8)
    expected=56 if component else 112
    assert plotted==expected
    assert all(not ax.containers for ax in axs), 'No error-bar containers should be present'
    fig.savefig(OUT/(stem+'.pdf'),facecolor='white')
    fig.savefig(OUT/(stem+'.svg'),facecolor='white')
    fig.savefig(OUT/(stem+'.png'),facecolor='white',dpi=600)
    plt.close(fig)
    return plotted

print('Figure 3:', draw(read('main_figure_data.csv')), 'points.')
