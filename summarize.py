"""独立检查求解输出，生成可离线浏览的汇总页及 CSV。仅需 pandas。"""
from pathlib import Path
import pandas as pd
ROOT=Path(__file__).resolve().parent
O=ROOT/'summary'
main,extra,shift=[ROOT/d for d in ['sensitivity_out','refine_out','transition_out']]
def read(p):
    return pd.read_csv(p,encoding='utf-8-sig')
def dump(d,name):
    d.to_csv(O/(name+'.csv'),encoding='utf-8-sig',index=False,float_format='%.8f')
def stack(name):
    return pd.concat([read(p/(name+'.csv')).assign(目录=p.name) for p in (main,extra)],ignore_index=True)
def audit():
    O.mkdir(exist_ok=True)
    configs=stack('独立配置')
    assert configs.key.is_unique
    groups=stack('分组结果')
    pairs=stack('策略配对').sort_values(['分析','上限','取值'])
    pairs=pairs.rename(columns={'固定成本合计':'固定四仓总成本','可增成本合计':'允许增仓总成本'})
    transition=read(shift/'分日承诺.csv')
    cases=['平销复现','原供货上限','不提前备货','四仓限扩','限扩可增仓','四仓弹性','联合优化']
    base=pd.concat([read(ROOT/'results'/s/'状态.csv') for s in cases],ignore_index=True)
    ev=read(ROOT/'情景结果.csv')
    allruns=pd.concat([d.assign(目录=path.name if path!=ROOT else '.') for d,path in [(base,ROOT),(ev,ROOT),(transition,shift)]]+[configs],ignore_index=True)
    checks=[]
    for _,r in allruns.iterrows():
        folder=ROOT/r.目录/'results'/r.场景
        s=read(folder/'状态.csv').iloc[0]
        assert s.状态==r.状态
        if s.状态=='infeasible':
            assert pd.isna(r.总成本) and not (folder/'成本.csv').exists()
            checks.append([r.目录,r.场景,s.状态,None,None,'仅记录无解状态'])
            continue
        assert s.状态=='optimal' and r.复核=='通过'
        costs=read(folder/'成本.csv').元
        day=read(folder/'每日汇总.csv')
        assert len(day)==30 and len(costs)==9
        err=max(abs(costs.iloc[:-1].sum()-r.总成本),abs(costs.iloc[-1]-r.总成本))
        residual=(day.需求-day.前置仓履约-day.上游直发).abs().max()
        assert err<.001 and residual<.0001 and abs(day.需求.sum()-r.需求)<.0001
        assert (day.日末库存.shift(1,fill_value=0)+day.当日到货-day.前置仓履约-day.日末库存).abs().max()<.0001
        checks.append([r.目录,r.场景,s.状态,err,residual,'通过'])
    for g in ['扩容比例','库存空间','上游扩容','持有单价','加班单价','全网当日达','城市当日达']:
        for allow in [True,False]:
            a=groups[(groups.group==g)&(groups['add']==allow)&(groups.状态=='optimal')].copy()
            a['num']=a.level.astype(float)
            sign=-1 if g in ['扩容比例','库存空间','上游扩容'] else 1
            assert (sign*a.sort_values('num').总成本.diff().dropna()>=-.001).all(),g
    assert (pairs.增仓节约.dropna()>=-.0001).all()
    assert abs(base.总成本.iloc[0]-2190489.692)<.01
    assert abs(base.总成本.iloc[-1]-3088115.159)<.01
    assert len(allruns)==260 and len(configs)==225 and len(transition)==12
    groups['n']=pd.to_numeric(groups.level,errors='coerce')
    groups=groups.sort_values(['group','alpha','n','add']).drop(columns='n')
    dump(pd.DataFrame(checks,columns=['目录','场景','状态','成本最大差额元','日需求最大残差','核对']),'逐项核对')
    for d,name in [(base,'七个原场景'),(configs,'225组配置'),(pairs,'策略配对'),(groups,'分组长表'),(transition,'分日承诺'),(ev,'原16组')]:
        dump(d,name)
    print('归档求解记录',len(allruns),allruns.状态.value_counts().to_dict())
    print('灵敏度含分日诊断',pd.concat([configs,transition]).状态.value_counts().to_dict())
    return base,ev,groups,pairs,transition

def browse(data):
    base,ev,groups,pairs,tr=data
    style="""body{font:15px/1.65 'Microsoft YaHei',sans-serif;color:#193452;max-width:1160px;margin:auto;padding:4vw;background:#f4f8fb}
    h1{line-height:1.35}h2{margin-top:2em}a{color:#00685b;padding:4px 12px;display:inline-block}nav{background:#def1ee;padding:8px}
    div{overflow:auto;max-height:72vh}table{width:100%;border-collapse:collapse;background:white;white-space:nowrap}
    th{position:sticky;top:0;text-align:left;background:#154467;color:white}td,th{padding:6px 12px;border-bottom:1px solid #dbe4ea;text-align:right}
    td:first-child,th:first-child{text-align:left}tr:hover{background:#dcf5ec}p{max-width:900px}b{color:#05685c}summary{cursor:pointer;font-weight:bold;padding:12px 0}"""
    def table(d):
        return '<div>'+d.to_html(index=False,border=0,na_rep='—',float_format=lambda x:f'{x:,.2f}').replace('optimal','最优').replace('infeasible','不可行')+'</div>'
    sections=[]
    def item(title,body):sections.append((title,body))
    fields=['场景','状态','总成本','单均成本','启用仓','峰值日末库存','上游直发量']
    item('原场景',table(base[fields]))
    item('四条需求曲线',table(ev[fields]))
    descriptions={'扩容比例':'额外处理上限，100% 代表常规吞吐翻倍。','同量峰值':'固定 35.5 万单，三天峰值相对平销日的倍数。','加班单价':'前置仓每单额外处理费，元。','全网当日达':'全网逐日当日达服务下限。','城市当日达':'各城市逐日当日达服务下限，保留全网 95%。','库存空间':'库容相当于几天的常规处理量。','上游扩容':'两座上游仓的额外出库比例。','补货天数':'重庆 / 西安的补货提前期，天。','持有单价':'元 / 标准单位 / 夜。','隔夜开关':'0 禁止、1 允许。'}
    for g,ex in descriptions.items():
        p=pairs[pairs.分析==g].copy()
        d=groups[groups.group==g].copy()
        def level(x):
            return f'{float(x):.3%}' if g in ['全网当日达','城市当日达','扩容比例','上游扩容'] else str(x)
        body='<p>'+ex+'</p>'
        if len(p):
            p['取值']=p.取值.map(level)
            p['上限']=p['上限'].map(lambda x:f'{x:.0%}')
            p['节约率']=p.节约率.map(lambda x:'—' if pd.isna(x) else f'{x:.3%}')
            body+=table(p[['取值','上限','固定四仓总成本','允许增仓总成本','增仓节约','节约率','可增方案']])
        d['level']=d.level.map(level)
        d['策略']=d['add'].map({True:'可增',False:'固定'})
        d['上限']=d.alpha.map(lambda x:f'{x:.0%}')
        d['level']=d.level.astype(str)
        detail=table(d[['level','策略','上限']+fields+['目录']].rename(columns={'level':'取值'}))
        body+=('<details><summary>展开配置编号与库存明细</summary>'+detail+'</details>' if len(p) else detail)
        item(g,body)
    for col in ['目标','首日全网','后续全网最低','后续城市最低']:
        tr[col]=tr[col].map(lambda x:'—' if pd.isna(x) else f'{x:.3%}')
    item('分日承诺','<p>第 1 天全网 95%，第 2 天起增加新标准。成本变化相对原版 80% 联合优化。</p>'+table(tr[['场景','状态','总成本','相对原口径成本变化','首日全网','后续全网最低','后续城市最低','启用仓']]))
    html='<!DOCTYPE html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>四川十城仓网灵敏度实验</title><style>'+style+'</style><body id="top"><h1>四川十城仓网与库存联合优化<br>灵敏度实验结果</h1><p>225 组参数配置与 12 组分日承诺实验。金额单位为元，库存按标准单位计。除同量峰值和历史对照外，月需求为 38.4 万单。<b>上限</b>指前置仓额外处理比例。节约额等于固定四仓成本减去允许增仓成本。横线表示无可行方案或无法计算。</p><nav>'
    for n,(title,_) in enumerate(sections):html+=f'<a href="#s{n}">{title}</a>'
    html+='</nav>'
    for n,(title,body) in enumerate(sections):html+=f'<h2 id="s{n}">{title}</h2>{body}<a href="#top">回到目录</a>'
    (O/'实验结果.html').write_text(html+'</body></html>',encoding='utf8')
if __name__=='__main__': browse(audit())
