"""诊断初始在途和新仓冷启动。第1天沿用原约束，第2天起提高标准。"""
import pandas as pd
from pathlib import Path
import pyomo.environ as pyo
from shutil import copytree
from results_v2 import export_results
import solve_sichuan_v2 as v
from sensitivity import save
root=Path(__file__).resolve().parent
out=root/'transition_out'

def solve(group,level,add):
    key=f"{group}{level:03d}_{'可增' if add else '固定'}"
    m=v.build_model('联合优化' if add else '四仓弹性')
    k='当日达'
    def good(i,t):
        return sum(m.local_ok[j,i,k]*m.x[j,i,k,t] for j in m.J)+sum(m.direct_ok[r,i,k]*m.z[r,i,k,t] for r in m.R)
    m.Raised=pyo.ConstraintList()
    for t in range(2,31):
        if group=='全网':
            m.Raised.add(sum(good(i,t) for i in m.I)>=level/100*sum(m.demand[i,k,t] for i in m.I))
        else:
            for i in m.I:
                m.Raised.add(good(i,t)>=level/100*m.demand[i,k,t])
    solver=pyo.SolverFactory('appsi_highs')
    solver.options['mip_rel_gap']=0.
    result=solver.solve(m,load_solutions=False)
    status=str(result.solver.termination_condition)
    assert status in ['optimal','infeasible']
    report={'场景':key,'类别':group,'目标':level/100,'允许增仓':add,'状态':status,'需求':384000}
    if status=='optimal':
        m.solutions.load_from(result)
        report.update(总成本=pyo.value(m.TotalCost),启用仓='、'.join(j for j in m.J if pyo.value(m.y[j])>.5))
    export_results(m,report,out,(v.HOLD_FEE,v.FDC_FEE,v.RDC_FEE))
    if status=='optimal':
        folder=out/'results'/key
        days=pd.read_csv(folder/'每日汇总.csv')
        rates=pd.read_csv(folder/'时效.csv').query("类型=='当日达' and 日>=2")
        report.update(首日全网=days.当日达达标率.iloc[0],后续全网最低=days.当日达达标率.iloc[1:].min(),
                      后续城市最低=rates.达标率.min(),相对原口径成本变化=report['总成本']-3088115.15901567)
        assert report['后续全网最低' if group=='全网' else '后续城市最低']+1e-6>=level/100
    return report
if __name__=='__main__':
    copytree(root/'data',out/'data',dirs_exist_ok=True)
    rows=[solve(g,x,a) for g,levels in [('全网',[97,99,100]),('城市',[50,80,95])] for x in levels for a in [False,True]]
    save(pd.DataFrame(rows),'分日承诺',out)
