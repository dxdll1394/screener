#!/usr/bin/env python3
"""
A股量化选股筛选器 v3
━━━━━━━━━━━━━━━━━━━━━
季报 + 年报独立筛选，分别输出结果
加入综合打分 + 可视化

筛选条件：
  季报(Q1 2026): 净利增速>=30%, 营收增速>=0% (环比跳过)
  年报(FY2025): 净利增速>=30%, 营收增速>=0%
  共同条件: 资产负债率<=80%, 经营现金流>0, 市值>100亿
  扣非净利润: 本期跳过

打分权重：
  净利增速 30% | 营收增速 15% | ROE 20% | 毛利率 15% | PE倒数 15% | 负债率倒数 5%
"""

import akshare as ak
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import warnings
warnings.filterwarnings("ignore")

# ========== 配置 ==========
import json, os
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
OUTDIR = SCRIPT_DIR

# 读取配置文件
with open(f"{SCRIPT_DIR}/config.json", 'r') as f:
    cfg = json.load(f)

Q_DATE = "20260331"
Y_DATE = "20251231"

# 从 config.json 读取筛选参数
SC = cfg['screening']
MIN_MCAP = SC['市值下限_亿'] * 1e8

# 毛利率阈值
QOQ_THRESHOLD_Q = SC['季报_Q1']['净利环比_下限']
QOQ_THRESHOLD_Y = SC['年报_FY']['净利环比_下限']

# 打分权重
W = cfg['scoring']
WEIGHTS = {
    'profit_yoy': W['净利增速'],
    'profit_qoq': W['净利环比'],
    'revenue_yoy': W['营收增速'],
    'roe': W['ROE'],
    'gross_margin': W['毛利率'],
    'pe_inv': W['PE倒数'],
    'debt_inv': W['负债率倒数'],
}

# ================================================================
# 通用函数
# ================================================================

def fetch_financial(date_str, label):
    """获取业绩报表 + 资产负债表 + 现金流 + 实时行情"""
    print(f"\n{'='*50}")
    print(f"📊 获取 {label} 数据 ({date_str})")
    print(f"{'='*50}")

    # 业绩报表
    yj = ak.stock_yjbb_em(date=date_str)
    yj['代码'] = yj['股票代码'].astype(str).str.zfill(6)
    print(f"  业绩报表: {len(yj)} 条")

    # 资产负债表
    zc = ak.stock_zcfz_em(date=date_str)
    zc['代码'] = zc['股票代码'].astype(str).str.zfill(6)
    print(f"  资产负债表: {len(zc)} 条")

    # 现金流量表
    xj = ak.stock_xjll_em(date=date_str)
    xj['代码'] = xj['股票代码'].astype(str).str.zfill(6)
    print(f"  现金流量表: {len(xj)} 条")

    # 实时行情 (市值/PE/PB)
    spot = ak.stock_zh_a_spot_em()
    spot['代码'] = spot['代码'].astype(str).str.zfill(6)
    print(f"  实时行情: {len(spot)} 条")

    return yj, zc, xj, spot


def screen_and_merge(yj, zc, xj, spot, label, use_qoq=False):
    """筛选 + 合并 + 打分"""

    # 重命名
    yj = yj.rename(columns={
        '净利润-同比增长': '净利增速',
        '净利润-季度环比增长': '净利环比',
        '营业总收入-同比增长': '营收增速',
        '营业总收入-季度环比增长': '营收环比',
        '净资产收益率': 'ROE',
        '销售毛利率': '毛利率',
        '每股收益': 'EPS',
        '每股净资产': 'BPS',
        '净利润-净利润': '净利润',
        '营业总收入-营业总收入': '营业总收入',
    })

    # === 增速筛选 ===
    # 根据季报/年报读取不同阈值
    if 'Q1' in label:
        cfg_period = SC['季报_Q1']
    else:
        cfg_period = SC['年报_FY']
    
    mask = (yj['净利增速'] >= cfg_period['净利增速_下限']) & \
           (yj['净利环比'] >= cfg_period['净利环比_下限']) & \
           (yj['营收增速'] >= cfg_period['营收增速_下限'])
    
    # 如果启用营收环比筛选
    if cfg_period.get('营收环比_启用'):
        mask = mask & (yj['营收环比'] >= cfg_period['营收环比_下限'])

    filtered = yj[mask].copy()
    print(f"\n  增速筛选后: {len(filtered)} 只")

    # === 合并资产负债表 ===
    zc = zc.rename(columns={'资产负债率': '资产负债率'})
    filtered = filtered.merge(
        zc[['代码', '资产负债率']], on='代码', how='left'
    )

    # === 合并现金流 ===
    xj = xj.rename(columns={'经营性现金流-现金流量净额': '经营现金流'})
    filtered = filtered.merge(
        xj[['代码', '经营现金流']], on='代码', how='left'
    )

    # === 合并实时行情 ===
    spot_sub = spot.rename(columns={
        '总市值': '市值',
        '市盈率-动态': 'PE',
        '市净率': 'PB',
    })
    filtered = filtered.merge(
        spot_sub[['代码', '市值', 'PE', 'PB']], on='代码', how='left'
    )

    # === 条件3筛选 ===
    mask3 = (
        (filtered['资产负债率'] <= SC['财务安全']['资产负债率_上限']) &
        (filtered['经营现金流'] >= SC['财务安全']['经营现金流_下限']) &
        (filtered['市值'] > MIN_MCAP)
    )
    result = filtered[mask3].copy()
    print(f"  条件3筛选后: {len(result)} 只 (资产负债率≤80%, 现金流>0, 市值>100亿)")

    if len(result) == 0:
        return result

    # === 打分 ===
    result = calc_score(result, label)

    return result


def calc_score(df, label):
    """综合打分：各指标百分位排名 → 加权求和"""

    # PE 和 资产负债率越低越好 → 取倒数
    df['PE_inv'] = 1 / df['PE'].replace(0, np.nan).clip(lower=0.1)
    df['负债率_inv'] = 1 / df['资产负债率'].clip(lower=1)

    score_cols = {
        '净利增速': '净利增速',
        '净利环比': '净利环比',
        '营收增速': '营收增速',
        'ROE': 'ROE',
        '毛利率': '毛利率',
        'PE_inv': 'PE_inv',
        '负债率_inv': '负债率_inv',
    }

    # 百分位排名 (0~100)
    for col, key in score_cols.items():
        rank_col = f'{key}_rank'
        df[rank_col] = df[col].rank(pct=True) * 100

    # 加权总分
    df['总分'] = (
        df['净利增速_rank'] * WEIGHTS['profit_yoy'] +
        df['净利环比_rank'] * WEIGHTS['profit_qoq'] +
        df['营收增速_rank'] * WEIGHTS['revenue_yoy'] +
        df['ROE_rank'] * WEIGHTS['roe'] +
        df['毛利率_rank'] * WEIGHTS['gross_margin'] +
        df['PE_inv_rank'] * WEIGHTS['pe_inv'] +
        df['负债率_inv_rank'] * WEIGHTS['debt_inv']
    )

    # 行业内排名：按行业分组，总分越高排名越靠前
    df['行业内排名'] = df.groupby('所处行业')['总分'].rank(ascending=False, method='min').fillna(1).astype(int)

    df = df.sort_values('总分', ascending=False)

    # 格式化数值
    df['市值_亿'] = (df['市值'] / 1e8).round(2)
    df['现金流_亿'] = (df['经营现金流'] / 1e8).round(2)
    df['净利_亿'] = (df['净利润'] / 1e8).round(2)
    df['营收_亿'] = (df['营业总收入'] / 1e8).round(2)

    df['排名'] = range(1, len(df) + 1)

    return df


def save_and_print(result, label, filename):
    """输出结果"""
    output_cols = [
        '排名', '行业内排名', '代码', '股票简称', '所处行业',
        '净利增速', '净利环比', '营收增速', '营收环比',
        'ROE', '毛利率', 'EPS', 'BPS',
        '资产负债率', '经营现金流', '市值', 'PE', 'PB',
        '总分', '净利_亿', '营收_亿', '市值_亿', '现金流_亿',
    ]
    avail = [c for c in output_cols if c in result.columns]
    out = result[avail].copy()
    out.to_csv(f"{OUTDIR}/{filename}", index=False, encoding='utf-8-sig')

    print(f"\n{'─'*100}")
    print(f"🏆 {label} TOP 20")
    print(f"{'─'*100}")
    show_cols = ['排名','行业内排名','代码','股票简称','净利增速','净利环比','营收增速','ROE','毛利率','PE','PB','市值_亿','总分']
    top20 = out[show_cols].head(20)
    print(top20.to_string(index=False))
    print(f"\n✅ 共 {len(out)} 只 | 已保存: {filename}")
    return out


# ================================================================
# 可视化
# ================================================================

def visualize(result, label, prefix):
    """生成三张图：散点图、TOP20柱状图、雷达图"""
    if len(result) == 0:
        return

    plt.rcParams['font.family'] = ['Arial Unicode MS', 'Heiti SC', 'PingFang SC']
    plt.rcParams['axes.unicode_minus'] = False

    top20 = result.head(20)

    # ── 图1: 成长-估值散点图 ──
    fig, ax = plt.subplots(figsize=(12, 8))
    sc = ax.scatter(
        top20['净利增速'], top20['PE'],
        c=top20['总分'], cmap='RdYlGn', s=top20['市值_亿']/10,
        alpha=0.7, edgecolors='#333', linewidth=0.5
    )
    for _, row in top20.iterrows():
        ax.annotate(row['股票简称'], (row['净利增速'], row['PE']),
                    fontsize=7, alpha=0.8,
                    xytext=(5, 5), textcoords='offset points')
    ax.set_xlabel('净利润增速 (%)', fontsize=12)
    ax.set_ylabel('PE (TTM)', fontsize=12)
    ax.set_title(f'{label} — 成长 vs 估值 (气泡大小=市值, 颜色=总分)', fontsize=14)
    cbar = plt.colorbar(sc, ax=ax)
    cbar.set_label('综合得分', fontsize=11)
    ax.axhline(y=top20['PE'].median(), color='gray', linestyle='--', alpha=0.5)
    ax.axvline(x=top20['净利增速'].median(), color='gray', linestyle='--', alpha=0.5)
    plt.tight_layout()
    fig.savefig(f"{OUTDIR}/{prefix}_scatter.png", dpi=150, bbox_inches='tight')
    plt.close()

    # ── 图2: 综合得分 TOP20 ──
    fig, ax = plt.subplots(figsize=(12, 8))
    colors = plt.cm.RdYlGn(np.linspace(0.3, 0.9, 20))
    bars = ax.barh(range(20), top20['总分'].values[::-1], color=colors[::-1])
    ax.set_yticks(range(20))
    ax.set_yticklabels(top20[['股票简称','代码']].iloc[::-1]
                       .apply(lambda x: f"{x['股票简称']}({x['代码']})", axis=1))
    ax.set_xlabel('综合得分', fontsize=12)
    ax.set_title(f'{label} — TOP 20 综合得分', fontsize=14)
    for i, (bar, score) in enumerate(zip(bars, top20['总分'].values[::-1])):
        ax.text(bar.get_width() + 0.3, bar.get_y() + bar.get_height()/2,
                f'{score:.1f}', va='center', fontsize=9)
    plt.tight_layout()
    fig.savefig(f"{OUTDIR}/{prefix}_ranking.png", dpi=150, bbox_inches='tight')
    plt.close()

    # ── 图3: TOP5 雷达图 ──
    top5 = result.head(5)
    categories = ['净利增速', '净利环比', '营收增速', 'ROE', '毛利率', '低PE', '低负债']
    N = len(categories)
    angles = np.linspace(0, 2 * np.pi, N, endpoint=False).tolist()
    angles += angles[:1]

    fig, ax = plt.subplots(figsize=(8, 8), subplot_kw=dict(polar=True))
    for idx, (_, row) in enumerate(top5.iterrows()):
        values = [
            min(row['净利增速_rank'], 100),
            min(row['净利环比_rank'], 100),
            min(row['营收增速_rank'], 100),
            min(row['ROE_rank'], 100),
            min(row['毛利率_rank'], 100),
            min(row['PE_inv_rank'], 100),
            min(row['负债率_inv_rank'], 100),
        ]
        values += values[:1]
        ax.fill(angles, values, alpha=0.15)
        ax.plot(angles, values, 'o-', linewidth=2, label=f"{row['股票简称']}({row['总分']:.1f})")

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(categories, fontsize=11)
    ax.set_ylim(0, 100)
    ax.set_title(f'{label} — TOP 5 雷达图', fontsize=14, pad=20)
    ax.legend(loc='upper right', bbox_to_anchor=(1.35, 1.1), fontsize=9)
    plt.tight_layout()
    fig.savefig(f"{OUTDIR}/{prefix}_radar.png", dpi=150, bbox_inches='tight')
    plt.close()

    print(f"📈 图表已保存: {prefix}_scatter.png, {prefix}_ranking.png, {prefix}_radar.png")


# ================================================================
# 主流程
# ================================================================

if __name__ == '__main__':
    print("╔═══════════════════════════════════════╗")
    print("║   A股选股 v3 — 季报/年报独立筛选+打分  ║")
    print("╚═══════════════════════════════════════╝")

    # ━━━ 季报 ━━━
    yj_q, zc_q, xj_q, spot_q = fetch_financial(Q_DATE, "Q1季报")
    result_q = screen_and_merge(yj_q, zc_q, xj_q, spot_q, "Q1季报", use_qoq=False)
    if len(result_q) > 0:
        save_and_print(result_q, "Q1季报", "pool_quarterly.csv")
        visualize(result_q, "Q1季报(2026)", "quarterly")

    # ━━━ 年报 ━━━
    yj_y, zc_y, xj_y, spot_y = fetch_financial(Y_DATE, "FY年报")
    result_y = screen_and_merge(yj_y, zc_y, xj_y, spot_y, "FY年报", use_qoq=False)
    if len(result_y) > 0:
        save_and_print(result_y, "FY年报", "pool_annual.csv")
        visualize(result_y, "FY年报(2025)", "annual")

    # ━━━ 汇总：交集 ━━━
    if len(result_q) > 0 and len(result_y) > 0:
        q_codes = set(result_q['代码'])
        y_codes = set(result_y['代码'])
        both = q_codes & y_codes

        both_q = result_q[result_q['代码'].isin(both)].copy()
        both_q['来源'] = '季报+年报均通过'

        print(f"\n{'='*60}")
        print(f"🔗 季报/年报交集: {len(both)} 只")
        print(f"{'='*60}")
        both_q.to_csv(f"{OUTDIR}/pool_intersection.csv", index=False, encoding='utf-8-sig')
        print(f"✅ 交集已保存: pool_intersection.csv")

    print(f"\n{'='*60}")
    print(f"📊 汇总:")
    print(f"  季报池: {len(result_q) if len(result_q)>0 else 0} 只")
    print(f"  年报池: {len(result_y) if len(result_y)>0 else 0} 只")
    print(f"  交集:   {len(both) if 'both' in dir() else 'N/A'} 只")
    print(f"{'='*60}")
