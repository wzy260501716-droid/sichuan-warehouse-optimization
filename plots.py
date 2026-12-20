"""生成报告所用图形。请先运行 summarize.py。"""
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.font_manager import fontManager
from matplotlib.ticker import PercentFormatter
base=Path(__file__).resolve().parent
F=base/'figures'
F.mkdir(exist_ok=True)
fonts={x.name for x in fontManager.ttflist}
font=next((f for f in ['Microsoft YaHei','Noto Sans CJK SC','Noto Sans CJK JP','PingFang SC','SimHei','Source Han Sans SC'] if f in fonts),None)
if not font: raise SystemExit('请先安装思源黑体或 Noto Sans CJK SC，刷新 matplotlib 字体缓存。')
mpl.rcParams.update({'font.family':[font,'DejaVu Sans'],'font.size':11,'axes.unicode_minus':False,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.edgecolor':'#B5C6CE','axes.labelcolor':'#214463','xtick.color':'#344D65','ytick.color':'#344D65','text.color':'#163552','axes.axisbelow':True})
blue,teal,red='#174A76','#007E76','#C65028'
source=base/'results'/'联合优化'
def new(h=3.1):
    f,ax=plt.subplots(figsize=(8.5,h),layout='constrained')
    ax.grid(axis='y',color='#e1e8ee')
    ax.tick_params(length=0,pad=6)
    return ax
def end(name):
    plt.savefig(F/(name+'.png'),dpi=210,facecolor='white')
    plt.close()
def leg(a,n=2):
    a.legend(ncol=n,loc='lower center',bbox_to_anchor=(.5,1.0),frameon=False)
def days(a):
    a.set_xticks([1,4,7,10,13,16,18,20,23,26,30]);a.set_xlim(.4,30.6);a.set_xlabel('规划日')
d=pd.read_csv(source/'每日汇总.csv')
p=pd.read_csv(base/'summary'/'策略配对.csv')
r=pd.read_csv(base/'summary'/'分组长表.csv')
a=new(3.6);days(a)
a.axvspan(17.5,20.5,color='#FBE5DC')
a.plot(d.日,d.需求/10000,drawstyle='steps-mid',label='每日需求',lw=2.3,color=blue)
a.plot(d.日,d.日末库存/10000,'o-',ms=3.5,label='全网日末库存',lw=2,color=teal)
a.annotate('第17天   3.675万',xy=(17,3.675),xytext=(7,4.08),arrowprops=dict(arrowstyle='->',color=teal))
a.set_ylabel('万标准单位');a.set_ylim(0,4.35);leg(a);end('01_inventory')
a=new();days(a);a.bar(d.日,d.前置仓履约/1e4,color=blue,label='前置仓发货');a.bar(d.日,d.上游直发/1e4,bottom=d.前置仓履约/1e4,color=red,label='上游直发')
a.axhline(1.95,ls='--',color=teal,label='四仓上限 1.95万单')
a.set_ylabel('万单 / 日');leg(a,3);end('02_fulfil')
w=pd.read_csv(source/'前置仓.csv')
w['占比']=w.出库/(1.8*w.常规处理上限)
s=pd.read_csv(source/'时效.csv')
for data,m,col,nm,h in [(w,'仓','占比','03_load',2.3),(s[s.类型=='当日达'],'城市','达标率','04_service',3.45)]:
    mat=data.pivot(index=m,columns='日',values=col)
    f,a=plt.subplots(figsize=(8.5,h),layout='constrained')
    im=a.imshow(mat,aspect='auto',vmin=0,vmax=1,cmap=LinearSegmentedColormap.from_list('map',['#b84d32','#f9d9a6','#f0f2eb','#83c4c4','#02536a'] if m=='城市' else ['#f3f7f8','#acdace','#06786f','#113b63']))
    a.set_yticks(range(len(mat)),mat.index);a.set_xticks([0,3,6,9,12,15,17,19,22,25,29],[1,4,7,10,13,16,18,20,23,26,30]);a.set_xlabel('规划日')
    f.colorbar(im,ax=a,format=PercentFormatter(1.0));end(nm)
a=new();cost=pd.read_csv(source/'成本.csv').iloc[:-1].sort_values('元')
a.grid(False);a.barh(cost.费用,cost.元/1e4,color=[teal]*6+[blue]*2,height=.62)
for n,y in enumerate(cost.元/1e4):a.text(y+1,n,f'{y:.2f}',va='center',fontsize=10)
a.set_xlim(0,134);a.set_xlabel('万元 / 30天');end('05_cost')
for g,xl,nm,mult in [('扩容比例','前置仓额外处理上限（%）','06_capacity',100),('加班单价','额外处理单价（元 / 单）','07_fee',1)]:
    t=p[p.分析==g].sort_values('取值');a=new()
    a.plot(t.取值*mult,t.增仓节约/1e4,'o-',ms=4,color=teal,lw=2.1)
    a.set_xlabel(xl);a.set_ylabel('允许增仓节约额（万元）')
    if mult==100:a.axvspan(47,48,color=red,alpha=.25);a.text(51,6,'47% 至 48%\n由五仓切换为四仓',color=red)
    else:a.axvspan(2.1,2.2,color=red,alpha=.25);a.text(2.4,4.6,'2.10 至 2.20 元\n开始选用乐山仓',color=red)
    end(nm)
a=new()
for limit,c in [(.25,blue),(.80,teal)]:
    t=r[(r.group=='同量峰值')&(r['add'])&(r.alpha==limit)].sort_values('peak')
    a.plot(t.peak,t.仓数,'o-',ms=4,color=c,lw=2,label=f'前置仓上限 +{limit:.0%}')
a.set_xlabel('连续三天的峰值倍率');a.set_ylabel('启用仓数（个）');a.set_yticks(range(4,10));leg(a);end('08_peak')
a=new(2.9);t=r[r.group=='持有单价'].sort_values('hold')
a.plot(t.hold,t.累计库存单位夜/10000,'o-',lw=2,color=teal)
a.set_xlabel('持有费（元 / 标准单位 / 夜）');a.set_ylabel('累计库存（万单位夜）');end('09_hold')
# 当前最优方案的全月仓间流向。线路仅为示意，按来源分别标注。
q=pd.read_csv(source/'补货.csv').groupby(['上游仓','前置仓']).数量.sum()
a=new(3.1);a.axis('off');a.set_xlim(0,10);a.set_ylim(-.6,3.8)
for idx,(name,y) in enumerate([('内江',3.2),('眉山',2.2),('成都',1.2),('绵阳',.2)]):
    a.text(6.5,y,name,ha='center',va='center',bbox=dict(fc='#dcefea',ec='none',pad=6))
    a.text(8.65,y,f'{q.xs(name, level=1).sum()/10000:.2f} 万',ha='center',va='center',color=teal)
    for city,ys,c in [('重庆',2.65,blue),('西安',.65,teal)]:
        z=q.get((city,name),0)/1e4
        if z>0:
            a.annotate('',(6.07,y),(1.6,ys),arrowprops=dict(arrowstyle='->',lw=1+z*.15,color=c))
            a.text(4.13,ys+(y-ys)*.565,f'{z:.2f}',ha='center',va='center',color=c,bbox=dict(fc='white',ec='none',pad=1))
for name,y,c in [('重庆',2.65,blue),('西安',.65,teal)]:
    a.text(1.1,y,name,ha='center',va='center',color='white',bbox=dict(fc=c,ec='none',pad=8))
end('10_network')
