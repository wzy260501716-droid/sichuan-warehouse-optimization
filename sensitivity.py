"""四川十城 V2.1 | python sensitivity.py --jobs 3
同一配置只求一次。每个任务独立建模，跨进程并行，勿改成线程池。
"""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from contextlib import redirect_stdout
import argparse, io, hashlib, json
import pandas as pd
import pyomo.environ as pyo
import solve_sichuan_v2 as v
from results_v2 import export_results

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'sensitivity_out'
D_STAGES = tuple(v.STAGES)
DEFAULT = dict(curve='D', peak=2.5, alpha=.8, add=True, fee=1.8, target=.95,
               floor=0., cq=1, xa=2, hold=.10, upstream=.25, carry=True, space=6.)
def calendar(c):
    if c['curve']=='D':
        return list(D_STAGES)
    # 8天平销、22天旺季，固定35.5万单。峰值3天，其余19天均匀回填。
    p=c['peak']
    b=(27.5-3*p)/19
    return [('平销',4,1.),('旺季',13,b),('爆发',3,p),('旺季',6,b),('回落',4,1.)]

def design():
    rows=[]
    def add(group, x, **kwargs):
        c={**DEFAULT,**kwargs}
        key='S'+hashlib.sha256(json.dumps(c,sort_keys=True).encode()).hexdigest()[:10]
        rows.append(dict(group=group,level=x,key=key,**c))
    for allow in (False,True):
        for a in [0,10,20,25,30,35,40,45,50,55,60,65,70,75,80,90,100]:
            add('扩容比例',a/100,alpha=a/100,add=allow)
        for p in [1.5,1.75,2.,2.1,2.2,2.3,2.4,2.5,2.6,2.75,3.,3.25,3.5]:
            for a in [.25,.8]:
                add('同量峰值',p,curve='等量',peak=p,alpha=a,add=allow)
        for f in [.5,1.,1.5,1.8,2.,2.5,3.,3.5,4.,5.,6.,8.]:
            add('加班单价',f,fee=f,add=allow)
        for rate in [.90,.93,.95,.96,.96456,.965,.97,.98,.99,1.]:
            add('全网当日达',rate,target=rate,add=allow)
        for floor in [0.,.01,.5,.8,.9,.95,1.]:
            add('城市当日达',floor,floor=floor,add=allow)
    for cq,xa in [(1,1),(1,2),(1,3),(2,2),(2,3),(3,3)]:
        add('补货天数',f'{cq}/{xa}',cq=cq,xa=xa)
    for h in [.01,.05,.1,.15,.2,.3,.5,1.]:
        add('持有单价',h,hold=h)
    for u in [0.,.05,.1,.15,.2,.25,.3,.4,.5,.6]:
        add('上游扩容',u,upstream=u)
    for space in [1.,2.,3.,4.,5.,6.,7.,8.]:
        add('库存空间',space,space=space)
    add('隔夜开关',0,carry=False)
    add('隔夜开关',1,carry=True)
    # REFINE
    return rows

def solve(job):
    key,c=job
    v.STAGES=calendar(c)
    v.STORAGE_DAYS=c['space']
    v.LEAD={'重庆':c['cq'],'西安':c['xa']}
    v.FDC_FEE,v.HOLD_FEE=c['fee'],c['hold']
    v.SERVICE['当日达']=(.2,12,c['target'])
    v.CASES['敏感性']=(True,c['add'],c['alpha'],c['upstream'],c['carry'])
    m=v.build_model('敏感性')
    if c['floor']>0:
        # 城市最低标准在原全网时效条件的基础上追加
        def floor_rule(m,i,t):
            k='当日达'
            served=sum(m.local_ok[j,i,k]*m.x[j,i,k,t] for j in m.J)
            served+=sum(m.direct_ok[r,i,k]*m.z[r,i,k,t] for r in m.R)
            return served>=c['floor']*m.demand[i,k,t]
        m.CityMin=pyo.Constraint(m.I,m.T,rule=floor_rule)
    solver=pyo.SolverFactory('appsi_highs')
    solver.options['mip_rel_gap']=0.
    solver.options['threads']=1
    result=solver.solve(m,load_solutions=False)
    status=str(result.solver.termination_condition)
    demand=sum(pyo.value(m.demand[a]) for a in m.demand)
    expected=384000 if c['curve']=='D' else 355000
    if abs(demand-expected)>1e-4 or status not in ['optimal','infeasible']:
        raise RuntimeError((key,status,demand))
    report={'场景':key,'状态':status,'需求':round(demand,5)}
    if status=='optimal':
        m.solutions.load_from(result)
        sites=[j for j in m.J if pyo.value(m.y[j])>.5]
        if not set(v.BASE)<=set(sites) or (not c['add'] and len(sites)!=4):
            raise ValueError('开仓检查失败')
        cost=pyo.value(m.TotalCost)
        report.update(启用仓='、'.join(sites),仓数=len(sites),总成本=cost,单均成本=cost/demand)
    with redirect_stdout(io.StringIO()):
        export_results(m,report,OUT,(v.HOLD_FEE,v.FDC_FEE,v.RDC_FEE))
    folder=OUT/'results'/key
    if status=='optimal':
        service=pd.read_csv(folder/'时效.csv').query("类型=='当日达'")
        daily=pd.read_csv(folder/'每日汇总.csv')
        if service['达标率'].min()+1e-6<c['floor']:
            raise ValueError('城市达标复核失败')
        report.update(城市单日最低=service['达标率'].min(),全网单日最低=daily['当日达达标率'].min(),
                       遂宁全月达标=service.query("城市=='遂宁'")['达标'].sum()/service.query("城市=='遂宁'")['需求'].sum(),
                       累计库存单位夜=daily['日末库存'].sum(),直发比例=report['上游直发量']/demand)
        report.update(pd.read_csv(folder/'成本.csv',index_col=0)['元'].drop('合计').to_dict())
    return {'key':key,**c,**report}

def save(df,name,path=OUT):
    df.to_csv(path/(name+'.csv'),index=False,encoding='utf-8-sig',float_format='%.9f')

def summarize(df,rows,path):
    data=pd.DataFrame(rows)[['group','level','key']].merge(df,on='key',how='left',validate='many_to_one')
    save(df,'独立配置',path)
    save(data,'分组结果',path)
    pair=[]
    for (g,x,a),part in data.groupby(['group','level','alpha'],sort=False):
        if len(part)!=2: continue
        s,t=part.sort_values('add').to_dict('records')
        assert not s['add'] and t['add']
        delta=rate=None
        if s['状态']=='optimal':
            assert t['状态']=='optimal'
            delta=s['总成本']-t['总成本']
            if delta<-.001: raise ValueError((g,x,a))
            if abs(delta)<.0001: delta=0.
            rate=delta/s['总成本']
        pair.append(dict(分析=g,取值=x,上限=a,固定编号=s['key'],可增编号=t['key'],固定状态=s['状态'],
                         可增状态=t['状态'],固定成本合计=s['总成本'],可增成本合计=t['总成本'],
                         增仓节约=delta,节约率=rate,可增方案=t['启用仓']))
    save(pd.DataFrame(pair),'策略配对',path)
    save(pd.DataFrame([dict(key=r['key'],**{f'D{t}':x for t,x in enumerate(
        [p for _,n,p in calendar(r) for _ in range(n)],1)}) for r in df.to_dict('records')]),'日倍率',path)

def main():
    global OUT
    parser=argparse.ArgumentParser()
    parser.add_argument('--jobs',type=int,default=1)
    parser.add_argument('--quick',action='store_true',help='只跑25%、80%四个原版对照，输出 quick_out')
    args=parser.parse_args()
    rows=design()
    if args.quick:
        rows=[r for r in rows if r['group']=='扩容比例' and r['alpha'] in [.25,.8]]
        OUT=ROOT/'quick_out'
    jobs={r['key']:{k:r[k] for k in DEFAULT} for r in rows}
    OUT.mkdir(exist_ok=True)
    import shutil
    shutil.copytree(ROOT/"data",OUT/"data",dirs_exist_ok=True)
    with ProcessPoolExecutor(max_workers=max(1,args.jobs),initializer=set_out,initargs=(OUT,)) as pool:
        answer=[]
        for n,r in enumerate(pool.map(solve,jobs.items()),1):
            answer.append(r)
            print(n,len(jobs),r['key'],r['状态'],r.get('总成本',''),flush=True)
    summarize(pd.DataFrame(answer),rows,OUT)
    print('独立配置',len(jobs),'分组行数',len(rows),'结果目录',OUT)

def set_out(path):
    global OUT
    OUT=path

if __name__=='__main__':
    main()
