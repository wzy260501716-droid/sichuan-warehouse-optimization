"""四川十城 V2.0。运行会在 results/场景名 下生成结果。"""
from pathlib import Path
import pandas as pd
import pyomo.environ as pyo

ROOT = Path(__file__).resolve().parent
CASE = "联合优化"  # 在下方 CASES 选一项，改完从头运行

# %% 01 沿用 V1.1，新增 30 天、六个阶段。倍率作用于每日基准量。
DAYS = 30
STAGES = [
    ("平销", 7, 1.0), ("集中备货", 5, 1.0), ("预热", 5, 1.3),
    ("爆发", 3, 2.5), ("返场", 4, 1.6), ("回落", 6, 1.0),
]
# 每类的占比、模拟时限（小时）、每天全网本类最低达标率。
SERVICE = {"当日达": (0.2, 12, 0.95), "次日达": (0.6, 24, 0.95),
           "普通配送": (0.2, 48, 1.00)}
BASE = ("成都", "眉山", "绵阳", "内江")
LEAD = {"重庆": 1, "西安": 2}  # 第 t 日发出，第 t+L 日开仓时可用
# 来自 V1.1 基础方案的月补货量，除以 30 后代表每个期前发运日的在途量。
BASE_Q = {("重庆", "成都"): 135742, ("重庆", "眉山"): 32027,
          ("重庆", "内江"): 42231, ("西安", "成都"): 40912,
          ("西安", "绵阳"): 49088}

# 新增参数均为实验假设。加班只提高当天吞吐，不增加仓库可存放的数量。
STORAGE_DAYS = 6.0      # 仓储空间 = 常规日处理能力 × 6，含当天刚到的货
HOLD_FEE = 0.10         # 元/标准单位/夜
FDC_FEE = 1.80          # 元/额外处理一单，在原操作费之外计
RDC_FEE = 3.00          # 元/额外发一单，补货和直发共用上游出库能力

# 每行依次为 大促、允许新增仓、前置仓额外处理比例、上游额外供货比例、允许隔夜库存
CASES = {
    "平销复现": (False, False, 0.00, 0.00, True),
    "原供货上限": (True, True, 0.80, 0.00, True),
    "不提前备货": (True, True, 0.80, 0.25, False),
    "四仓限扩": (True, False, 0.25, 0.25, True),
    "限扩可增仓": (True, True, 0.25, 0.25, True),
    "四仓弹性": (True, False, 0.80, 0.25, True),
    "联合优化": (True, True, 0.80, 0.25, True),
}


# %% 02 生成日度需求。每座城市月度平销量先除以 30，再乘当天倍率和服务占比。
def read_table(name):
    return pd.read_csv(ROOT / "data" / (name + ".csv"), index_col=0)


def build_model(case):
    promo, add_sites, fdc_extra, rdc_extra, carry = CASES[case]
    customers, fdc, rdc = map(read_table, ["customers", "fdc", "rdc"])
    trunk, local, direct = map(read_table, ["trunk_cost", "local_cost", "direct_cost"])
    lt, dt = map(read_table, ["local_time", "direct_time"])
    calendar = []
    for label, duration, multiplier in STAGES:
        day = (label, multiplier) if promo else ("平销", 1.0)
        calendar.extend([day] * duration)
    if len(calendar) != DAYS or abs(sum(a[0] for a in SERVICE.values()) - 1) > 1e-9:
        raise ValueError("阶段天数或服务比例之和错误")
    if min(LEAD.values()) < 1 or min(HOLD_FEE, FDC_FEE, RDC_FEE, STORAGE_DAYS) < 0:
        raise ValueError("提前期至少一天，费率和库容须非负")

    m = pyo.ConcreteModel()
    m.R = pyo.Set(initialize=rdc.index.tolist())
    m.J = pyo.Set(initialize=fdc.index.tolist())
    m.I = pyo.Set(initialize=customers.index.tolist())
    m.K = pyo.Set(initialize=list(SERVICE))
    m.T = pyo.RangeSet(1, DAYS)
    m.stage = {t: calendar[t-1][0] for t in m.T}
    m.factor = {t: calendar[t-1][1] for t in m.T}
    m.P = {j: fdc.loc[j, "capacity"] / DAYS for j in m.J}  # 前置仓常规日处理量
    m.B = {j: STORAGE_DAYS * m.P[j] for j in m.J}           # 静态库容
    m.S = {r: rdc.loc[r, "capacity"] / DAYS for r in m.R}  # 上游日供货量
    m.pipe = {(r, j): BASE_Q.get((r, j), 0) / DAYS for r in m.R for j in m.J}
    m.lead = LEAD.copy()
    m.limits = (fdc_extra, rdc_extra, carry, add_sites)
    m.beta = {k: SERVICE[k][2] for k in m.K}
    m.local_ok = {(j,i,k): int(lt.loc[j,i] <= SERVICE[k][1])
                  for j in m.J for i in m.I for k in m.K}
    m.direct_ok = {(r,i,k): int(dt.loc[r,i] <= SERVICE[k][1])
                   for r in m.R for i in m.I for k in m.K}

    def demand_rule(m, i, k, t):
        return customers.loc[i, "demand"] / DAYS * m.factor[t] * SERVICE[k][0]

    m.demand = pyo.Param(m.I, m.K, m.T, initialize=demand_rule)

    # %% 03 选址只做一次。补货、订单、库存和额外用工逐日决策。
    m.y = pyo.Var(m.J, domain=pyo.Binary)
    m.q = pyo.Var(m.R, m.J, m.T, domain=pyo.NonNegativeReals)       # 发出量
    m.x = pyo.Var(m.J, m.I, m.K, m.T, domain=pyo.NonNegativeReals)
    m.z = pyo.Var(m.R, m.I, m.K, m.T, domain=pyo.NonNegativeReals)
    m.inv = pyo.Var(m.J, m.T, domain=pyo.NonNegativeReals)          # 日末库存
    m.e = pyo.Var(m.J, m.T, domain=pyo.NonNegativeReals)            # 前置仓额外处理
    m.u = pyo.Var(m.R, m.T, domain=pyo.NonNegativeReals)            # 上游额外出库

    for j in m.J:
        if j in BASE:
            m.y[j].fix(1)
        elif not add_sites:
            m.y[j].fix(0)
        # 起点和终点日末库存均为 0。禁止备货时，任何一天都不能留库存。
        m.inv[j, DAYS].fix(0)
        if not carry:
            for t in m.T:
                m.inv[j, t].fix(0)

    # 期末尚在路上的每批货必须与期初同线路、同剩余天数的在途量一致。
    # 比如西安需要固定第 29、30 天的发运。这些货占能力、计成本，次月到。
    for r in m.R:
        for j in m.J:
            for t in range(DAYS - m.lead[r] + 1, DAYS + 1):
                m.q[r, j, t].fix(m.pipe[r, j])

    # %% 04 本版核心。当天到货与当天发货必须分开。到货 → 入库 → 履约 → 结存。
    def arrival_rule(m, j, t):
        total = 0
        for r in m.R:
            dispatch_day = t - m.lead[r]
            if dispatch_day <= 0:
                total += m.pipe[r, j]  # 月初收到上月发出的货
            else:
                total += m.q[r, j, dispatch_day]
        return total

    def available_rule(m, j, t):
        opening = 0 if t == 1 else m.inv[j, t-1]
        return opening + m.arrival[j, t]

    def outbound_rule(m, j, t):
        return sum(m.x[j, i, k, t] for i in m.I for k in m.K)

    m.arrival = pyo.Expression(m.J, m.T, rule=arrival_rule)
    m.available = pyo.Expression(m.J, m.T, rule=available_rule)
    m.outbound = pyo.Expression(m.J, m.T, rule=outbound_rule)

    def inventory_rule(m, j, t):
        return m.inv[j, t] == m.available[j, t] - m.outbound[j, t]

    def storage_rule(m, j, t):
        return m.available[j, t] <= m.B[j] * m.y[j]

    m.Inventory = pyo.Constraint(m.J, m.T, rule=inventory_rule)
    m.Storage = pyo.Constraint(m.J, m.T, rule=storage_rule)

    # %% 05 每天的处理能力。上游 q 在发出日占用能力，x 在前置仓出库日占用能力。
    def fdc_rule(m, j, t):
        return m.outbound[j,t] <= m.P[j] * m.y[j] + m.e[j,t]

    def extra_rule(m, j, t):
        return m.e[j,t] <= fdc_extra * m.P[j] * m.y[j]

    def rdc_rule(m, r, t):
        replenishment = sum(m.q[r,j,t] for j in m.J)
        direct_ship = sum(m.z[r,i,k,t] for i in m.I for k in m.K)
        return replenishment + direct_ship <= m.S[r] + m.u[r,t]

    def upstream_extra_rule(m, r, t):
        return m.u[r,t] <= rdc_extra * m.S[r]

    m.FDC = pyo.Constraint(m.J, m.T, rule=fdc_rule)
    m.Extra = pyo.Constraint(m.J, m.T, rule=extra_rule)
    m.RDC = pyo.Constraint(m.R, m.T, rule=rdc_rule)
    m.UpstreamExtra = pyo.Constraint(m.R, m.T, rule=upstream_extra_rule)

    # %% 06 每个城市每类订单当天分派完。时效按发货线路、按天分别考核。
    def demand_balance(m, i, k, t):
        via_fdc = sum(m.x[j,i,k,t] for j in m.J)
        via_rdc = sum(m.z[r,i,k,t] for r in m.R)
        return via_fdc + via_rdc == m.demand[i,k,t]

    def service_rule(m, k, t):
        good_x = sum(m.local_ok[j,i,k] * m.x[j,i,k,t] for j in m.J for i in m.I)
        good_z = sum(m.direct_ok[r,i,k] * m.z[r,i,k,t] for r in m.R for i in m.I)
        return good_x + good_z >= m.beta[k] * sum(m.demand[i,k,t] for i in m.I)

    m.DemandBalance = pyo.Constraint(m.I, m.K, m.T, rule=demand_balance)
    m.Service = pyo.Constraint(m.K, m.T, rule=service_rule)

    # %% 07 成本。固定费整月计一次，处理量按实际出库收费，库存按过夜量收费。
    fixed = fdc["fixed_cost"].to_dict()
    handling = fdc["handling_cost"].to_dict()
    ct, cl, cd = trunk.stack().to_dict(), local.stack().to_dict(), direct.stack().to_dict()
    m.C_fixed = pyo.Expression(expr=sum(fixed[j]*m.y[j] for j in m.J))
    m.C_trunk = pyo.Expression(expr=sum(ct[r,j]*m.q[r,j,t] for r,j,t in m.q))
    m.C_handling = pyo.Expression(expr=sum(handling[j]*m.outbound[j,t] for j,t in m.outbound))
    m.C_local = pyo.Expression(expr=sum(cl[j,i]*m.x[j,i,k,t] for j,i,k,t in m.x))
    m.C_direct = pyo.Expression(expr=sum(cd[r,i]*m.z[r,i,k,t] for r,i,k,t in m.z))
    m.C_hold = pyo.Expression(expr=HOLD_FEE * sum(m.inv.values()))
    m.C_fdc_extra = pyo.Expression(expr=FDC_FEE * sum(m.e.values()))
    m.C_rdc_extra = pyo.Expression(expr=RDC_FEE * sum(m.u.values()))
    m.TotalCost = pyo.Objective(
        expr=m.C_fixed + m.C_trunk + m.C_handling + m.C_local + m.C_direct
             + m.C_hold + m.C_fdc_extra + m.C_rdc_extra, sense=pyo.minimize)
    return m


# %% 08 工具入口。只传场景名称即可调用，求解状态先于目标值检查。
def solve_case(case=CASE, *, tee=False, export=True):
    m = build_model(case)
    nvar = sum(1 for _ in m.component_data_objects(pyo.Var))
    ncon = sum(1 for _ in m.component_data_objects(pyo.Constraint))
    total = float(sum(pyo.value(m.demand[a]) for a in m.demand))
    print(f"\n{case} | {total:,.0f} 单 | 变量 {nvar} | 约束 {ncon}", flush=True)
    solver = pyo.SolverFactory("appsi_highs")
    solver.options["mip_rel_gap"] = 0.0
    result = solver.solve(m, tee=tee, load_solutions=False)
    status = str(result.solver.termination_condition)
    report = {"场景": case, "状态": status, "需求": round(total, 5)}
    if pyo.check_optimal_termination(result):
        m.solutions.load_from(result)
        report["启用仓"] = "、".join(j for j in m.J if pyo.value(m.y[j]) > 0.5)
        report["总成本"] = round(pyo.value(m.TotalCost), 4)
        report["单均成本"] = round(pyo.value(m.TotalCost) / total, 5)
    print(report, flush=True)
    if export:
        from results_v2 import export_results
        export_results(m, report, ROOT, (HOLD_FEE, FDC_FEE, RDC_FEE))
    return report


if __name__ == "__main__":
    solve_case()
