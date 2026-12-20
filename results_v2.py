"""直接从决策变量和原表复核，不使用模型中的到货、可用量或成本表达式。"""
from pathlib import Path
import pandas as pd
from pyomo.environ import value

EPS = 1e-4


def check(condition, message):
    if not condition:
        raise ValueError("结果复核失败：" + str(message))


def save(path, name, rows, columns=None):
    pd.DataFrame(rows, columns=columns).to_csv(
        path / (name + ".csv"), index=False, encoding="utf-8-sig", float_format="%.8f")


def export_results(m, report, root, fees):
    folder = Path(root) / "results" / report["场景"]
    folder.mkdir(parents=True, exist_ok=True)
    if report["状态"] != "optimal":
        # 明确移除本工具旧的相应明细，避免把上次的方案误读为本次输出。
        for name in ["每日汇总","前置仓","上游仓","补货","履约","时效","成本"]:
            (folder / (name + ".csv")).unlink(missing_ok=True)
        save(folder, "状态", [report])
        return

    def data(name):
        return pd.read_csv(root / "data" / (name + ".csv"), index_col=0)

    fixed = data("fdc")["fixed_cost"]
    handling = data("fdc")["handling_cost"]
    ct, cl, cd = [data(s + "_cost").stack().to_dict() for s in ("trunk","local","direct")]
    h, fe, ru = fees
    e_max, u_max, carry, add_sites = m.limits
    y, q, x, z, inv, e, u = [v.get_values() for v in (m.y,m.q,m.x,m.z,m.inv,m.e,m.u)]
    for var in (q,x,z,inv,e,u):
        check(min(var.values()) >= -EPS, "非负性")
    last = max(m.T)
    for j in m.J:
        check(abs(y[j] - round(y[j])) < EPS and round(y[j]) in (0,1), j)
        check(abs(inv[j,last]) < EPS, ("期末库存", j))
        for r in m.R:
            for t in range(last - m.lead[r] + 1, last + 1):
                check(abs(q[r,j,t] - m.pipe[r,j]) < EPS, ("期末在途",r,j,t))

    days, fdc, rdc, replenishment, flows, service = [], [], [], [], [], []
    for t in m.T:
        total, direct, fdc_out, received, overnight, extra, upstream, supply = [0.0]*8
        rates = {}
        for k in m.K:
            orders, good = 0.0, 0.0
            for i in m.I:
                d = value(m.demand[i,k,t])
                a = sum(x[j,i,k,t] for j in m.J)
                b = sum(z[r,i,k,t] for r in m.R)
                check(abs(a+b-d) < EPS, ("需求",i,k,t))
                on = sum(x[j,i,k,t]*m.local_ok[j,i,k] for j in m.J)
                on += sum(z[r,i,k,t]*m.direct_ok[r,i,k] for r in m.R)
                service.append([t,i,k,d,on,max(0,d-on),on/d if d else None])
                orders += d
                good += on
                direct += b
            check(good + EPS >= orders*m.beta[k], ("时效",k,t))
            total += orders
            rates[k+"达标率"] = good/orders if orders else None

        for j in m.J:
            start = 0 if t == 1 else inv[j,t-1]
            inbound = sum(q.get((r,j,t-m.lead[r]), m.pipe[r,j]) for r in m.R)
            out = sum(x[j,i,k,t] for i in m.I for k in m.K)
            check(abs(start+inbound-out-inv[j,t]) < EPS, ("库存",j,t))
            check(start+inbound <= m.B[j]*y[j]+EPS, ("库容",j,t))
            check(carry or abs(inv[j,t]) < EPS, ("隔夜",j,t))
            check(e[j,t] <= e_max*m.P[j]*y[j]+EPS, ("前置扩容",j,t))
            check(abs(e[j,t]-max(0,out-m.P[j]*y[j])) < EPS or fe==0, ("加班费",j,t))
            check(out <= m.P[j]*y[j]+e[j,t]+EPS, ("处理量",j,t))
            received += inbound
            fdc_out += out
            overnight += inv[j,t]
            extra += e[j,t]
            if y[j] > .5:
                fdc.append([t,j,start,inbound,start+inbound,m.B[j],out,inv[j,t],m.P[j],e[j,t]])

        for r in m.R:
            shipped = sum(q[r,j,t] for j in m.J)
            routed = sum(z[r,i,k,t] for i in m.I for k in m.K)
            check(u[r,t] <= u_max*m.S[r]+EPS, ("上游加班",r,t))
            check(shipped+routed <= m.S[r]+u[r,t]+EPS, ("供货",r,t))
            check(abs(u[r,t]-max(0,shipped+routed-m.S[r])) < EPS or ru==0, ("上游费用",r,t))
            upstream += u[r,t]
            supply += shipped
            rdc.append([t,r,shipped,routed,shipped+routed,m.S[r],u[r,t]])
            for j in m.J:
                if q[r,j,t] > 1e-7:
                    replenishment.append([t,r,j,q[r,j,t],t+m.lead[r]])
        days.append({"日":t,"阶段":m.stage[t],"倍率":m.factor[t],"需求":total,"当日发补货":supply,
                     "当日到货":received,"前置仓履约":fdc_out,"上游直发":direct,"日末库存":overnight,
                     "前置仓额外处理":extra,"上游额外出库":upstream,**rates})

    for kind, values, ok in [("前置仓",x,m.local_ok),("上游直发",z,m.direct_ok)]:
        for (origin,i,k,t),amount in values.items():
            if amount > 1e-7:
                flows.append([t,kind,origin,i,k,amount,ok[origin,i,k]])
    costs = {
        "固定费":sum(fixed[j]*y[j] for j in m.J),
        "干线":sum(ct[r,j]*v for (r,j,t),v in q.items()),
        "仓内操作":sum(handling[j]*v for (j,i,k,t),v in x.items()),
        "前置仓配送":sum(cl[j,i]*v for (j,i,k,t),v in x.items()),
        "上游直发":sum(cd[r,i]*v for (r,i,k,t),v in z.items()),
        "隔夜持有":h*sum(inv.values()),
        "前置仓临时处理":fe*sum(e.values()),
        "上游临时出库":ru*sum(u.values()),
    }
    check(abs(sum(costs.values()) - value(m.TotalCost)) < EPS, "总成本")
    check(abs(sum(q.values()) - sum(x.values())) < EPS, "全月补货与前置仓出库")
    peak = max(days, key=lambda row: row["日末库存"])
    report.update({"峰值日末库存":round(peak["日末库存"],3),
                   "库存峰值日":peak["日"] if peak["日末库存"]>EPS else None,
                   "上游直发量":round(sum(z.values()),3),
                   "前置仓额外处理":round(sum(e.values()),3),
                   "上游额外出库":round(sum(u.values()),3),"复核":"通过"})
    save(folder,"每日汇总",days)
    save(folder,"前置仓",fdc,["日","仓","期初","到货","出库前库存","库容","出库","期末","常规处理上限","额外处理"])
    save(folder,"上游仓",rdc,["日","仓","发补货","直发","合计","常规供货上限","额外出库"])
    save(folder,"补货",replenishment,["发运日","上游仓","前置仓","数量","到货日"])
    save(folder,"履约",flows,["日","方式","发货地","目的地","类型","数量","达标"])
    save(folder,"时效",service,["日","城市","类型","需求","达标","超时","达标率"])
    save(folder,"成本",list(costs.items())+[("合计",sum(costs.values()))],["费用","元"])
    save(folder,"状态",[report])
    print("库存、容量、履约和成本复核通过。结果目录",folder)
