"""四川十城 V2.0 参数对照。保持原目标和约束不变，只换日需求曲线和前置仓策略。
运行 python run_evidence.py。读取与脚本同级的 data，输出 results。无需联网或京东微观数据。
"""
import math
from pathlib import Path
import pandas as pd
import solve_sichuan_v2 as v2

ROOT = Path(__file__).resolve().parent
# 《乐山统计年鉴2025》表20-6。按十城加总重新归一化，单位亿元。
RETAIL = {"成都":10835.3,"自贡":770.1,"德阳":1141.0,"绵阳":1869.9,"遂宁":652.1,
          "内江":756.6,"乐山":942.5,"眉山":691.2,"雅安":330.7,"资阳":411.5}

def verify_weights():
    d = pd.read_csv(ROOT / "data" / "customers.csv").set_index("city")
    assert set(d.index) == set(RETAIL)
    d["yearbook"] = pd.Series(RETAIL)
    assert (d.retail_sales_2024-d.yearbook).abs().max() < 1e-6
    d["recomputed_weight"] = d.yearbook / d.yearbook.sum()
    d["share_error"] = d.recomputed_weight - d.weight
    d["order_rounding_delta"] = d.demand - d.recomputed_weight * 300000
    assert d.demand.sum() == 300000
    d.to_csv(ROOT / "十城核对.csv", encoding="utf-8-sig",float_format="%.10f")

def profiles():
    # A. 30天从10月17日起算。10月21日—11月11日共22天，其余8天按1倍。
    # 2024年全国处理量的相对强度。用总量和窗口日均倍率反推日常量。
    base = 127.83 / 22 / 1.25
    oct22, nov11 = 7.29/base, 1.51
    other = (22*1.25 - oct22 - nov11)/20
    a = [1.]*4 + [other, oct22] + [other]*19 + [nov11] + [1.]*4
    assert len(a)==30 and math.isclose(sum(a[4:26]), 22*1.25)
    # B/C. 与 A 同总量，在同一22日窗口安排3天连续峰值，改变其余19天的强度。
    # 2倍来自京东青岛单仓报道的量级，连续三天是测试假设；2.5倍为自设压力。
    def concentrated(peak):
        background = (22*1.25-3*peak)/19
        return [1.]*4+[background]*13+[peak]*3+[background]*6+[1.]*4
    # D. 保留原版六阶段，用于回归。
    legacy = [factor for _,span,factor in v2.STAGES for _ in range(span)]
    return {"A_行业参考": a, "B_同量两倍": concentrated(2.0),
            "C_同量两点五倍": concentrated(2.5), "D_原版压力": legacy}

if __name__ == "__main__":
    verify_weights()
    curves = profiles()
    daily = pd.DataFrame(curves, index=range(1,31))
    daily.index.name = "计划日"
    daily.to_csv(ROOT/"逐日倍率.csv",encoding="utf-8-sig",float_format="%.10f")
    original = v2.STAGES
    result = []
    try:
        for name, curve in curves.items():
            assert len(curve)==30
            v2.STAGES = [(name,1,x) for x in curve]
            for policy in ["四仓限扩","限扩可增仓","四仓弹性","联合优化"]:
                key = name + "_" + policy
                v2.CASES[key] = v2.CASES[policy]
                r = v2.solve_case(key)
                r["需求曲线"],r["仓网策略"] = name,policy
                result.append(r)
                pd.DataFrame(result).to_csv(ROOT/"情景结果.csv",index=False,encoding="utf-8-sig")
    finally:
        v2.STAGES = original
    for row in result:
        assert row["状态"]=="optimal" and row["复核"]=="通过"
        assert abs(row["需求"]-(384000 if row["需求曲线"].startswith("D_") else 355000))<1e-4
    assert abs(result[-1]["总成本"]-3088115.159)<.05
    print("完成 16 次求解，全部通过复核。")
