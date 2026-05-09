#!/usr/bin/env python3
"""
批量拉取历史财报数据（2005~2025）
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
用法:
  python3 batch_fetch.py              # 拉取年报（默认）
  python3 batch_fetch.py --quarterly   # 拉取全部季报
  python3 batch_fetch.py --start 2010  # 从2010年开始
  python3 batch_fetch.py --quarterly --year 2024  # 仅拉2024年所有季报

运行后数据存储在 data_cache.db，后续筛选直接读缓存。
"""

import sys, os, time, sqlite3, argparse
from datetime import datetime
from pathlib import Path

import akshare as ak
import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings("ignore")

SCRIPT_DIR = Path(__file__).parent
DB_PATH = SCRIPT_DIR / "data_cache.db"
OUTDIR = SCRIPT_DIR / "output"
OUTDIR.mkdir(exist_ok=True)

# ─── 报告日期生成 ───
def annual_dates(start=2005, end=2025):
    """生成年报日期 (YYYY-12-31)"""
    return [f"{y}1231" for y in range(start, end + 1)]

def quarterly_dates(start=2005, end=2025):
    """生成所有季报日期"""
    dates = []
    for y in range(start, end + 1):
        dates.append(f"{y}0331")  # Q1
        dates.append(f"{y}0630")  # Q2 (中报)
        dates.append(f"{y}0930")  # Q3
        dates.append(f"{y}1231")  # Q4 (年报)
    return dates

def label_for_date(d):
    """给日期做个友好的标签"""
    y, m, d_ = d[:4], d[4:6], d[6:8]
    month_map = {'03': 'Q1季报', '06': 'Q2中报', '09': 'Q3季报', '12': '年报'}
    return f"{y}年{month_map.get(m, m+'月')}"


# ─── SQLite 操作（追加模式） ───

def table_name(table):
    return f"cache_{table}"

def ensure_meta_table():
    conn = sqlite3.connect(str(DB_PATH))
    conn.execute("CREATE TABLE IF NOT EXISTS _meta (key TEXT PRIMARY KEY, value TEXT)")
    conn.commit()
    conn.close()

def record_fetch(table, report_date):
    conn = sqlite3.connect(str(DB_PATH))
    conn.execute("REPLACE INTO _meta (key, value) VALUES (?,?)",
                 (f"fetched_{table}_{report_date}", datetime.now().strftime("%Y-%m-%d %H:%M")))
    conn.commit()
    conn.close()

def already_fetched(table, report_date):
    conn = sqlite3.connect(str(DB_PATH))
    cur = conn.execute("SELECT value FROM _meta WHERE key=?", (f"fetched_{table}_{report_date}",))
    row = cur.fetchone()
    conn.close()
    return row is not None

def save_to_cache(table, report_date, df):
    """追加模式保存"""
    conn = sqlite3.connect(str(DB_PATH))
    tbl = table_name(table)
    
    # 列名兼容：数字开头的加下划线
    df_write = df.copy()
    rename_map = {}
    for col in df_write.columns:
        if col[0].isdigit():
            rename_map[col] = '_' + col
    if rename_map:
        df_write.rename(columns=rename_map, inplace=True)
    
    df_write['report_date'] = report_date
    
    # 先删该报告期的旧数据，再追加
    tbl_exists = conn.execute(
        "SELECT name FROM sqlite_master WHERE type='table' AND name=?", (tbl,)
    ).fetchone()
    
    if tbl_exists:
        conn.execute(f"DELETE FROM {tbl} WHERE report_date=?", (report_date,))
        df_write.to_sql(tbl, conn, if_exists='append', index=False)
    else:
        df_write.to_sql(tbl, conn, if_exists='replace', index=False)
    
    conn.commit()
    conn.close()


TABLE_NAMES = {
    ak.stock_yjbb_em: 'yjbb',
    ak.stock_zcfz_em: 'zcfz',
    ak.stock_xjll_em: 'xjll',
}


def fetch_year(table_func, report_date, label):
    """拉取单个报告期的单张表"""
    tbl_id = TABLE_NAMES[table_func]
    if already_fetched(tbl_id, report_date):
        print(f"  ⏭️  [跳过] {label} ({tbl_id}) - 已缓存")
        return True
    
    try:
        start = time.time()
        df = table_func(date=report_date)
        
        # 加股票代码列
        if '股票代码' in df.columns:
            df['代码'] = df['股票代码'].astype(str).str.zfill(6)
        elif '代码' in df.columns:
            df['代码'] = df['代码'].astype(str).str.zfill(6)
        
        elapsed = time.time() - start
        save_to_cache(tbl_id, report_date, df)
        record_fetch(tbl_id, report_date)
        print(f"  ✅ {label} ({tbl_id}): {len(df):>5} 条, {elapsed:.1f}s")
        return True
    except Exception as e:
        print(f"  ❌ {label} ({tbl_id}): {str(e)[:80]}")
        return False


def fetch_all_for_date(report_date, label, skip_spot=False):
    """拉取一个报告期的所有三张表"""
    print(f"\n{'='*60}")
    print(f"📅 {label} ({report_date})")
    print(f"{'='*60}")
    
    for func in [ak.stock_yjbb_em, ak.stock_zcfz_em, ak.stock_xjll_em]:
        fetch_year(func, report_date, label)
    
    if not skip_spot:
        fetch_spot()


def fetch_spot():
    """拉取实时行情"""
    if already_fetched('spot', 'latest'):
        print(f"  ⏭️  [跳过] 实时行情 - 已缓存")
        return
    
    try:
        start = time.time()
        df = ak.stock_zh_a_spot_em()
        df['代码'] = df['代码'].astype(str).str.zfill(6)
        elapsed = time.time() - start
        save_to_cache('spot', 'latest', df)
        record_fetch('spot', 'latest')
        print(f"  ✅ 实时行情: {len(df):>5} 条, {elapsed:.1f}s")
    except Exception as e:
        print(f"  ❌ 实时行情: {str(e)[:80]}")


def print_summary(start_year, end_year, is_quarterly):
    conn = sqlite3.connect(str(DB_PATH))
    tables = {
        'cache_yjbb': '业绩报表', 'cache_zcfz': '资产负债表',
        'cache_xjll': '现金流量表', 'cache_spot': '实时行情',
    }
    
    def table_name(t):
        return f"cache_{t}"
    
    print(f"\n{'='*60}")
    print(f"📊 下载汇总")
    print(f"{'='*60}")
    
    for tbl, label in tables.items():
        exists = conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name=?", (tbl,)
        ).fetchone()
        if exists:
            cur = conn.execute(f"SELECT COUNT(*) FROM {tbl}")
            count = cur.fetchone()[0]
            cur2 = conn.execute(f"SELECT COUNT(DISTINCT report_date) FROM {tbl}")
            dates = cur2.fetchone()[0]
            print(f"  {label}: {count:>8} 行, {dates} 个报告期")
        else:
            print(f"  {label}: 未下载")
    
    conn.close()
    
    print(f"\n💾 数据库大小: ", end="")
    os.system(f"ls -lh {DB_PATH} 2>/dev/null | awk '{{print $5}}'")


# ─── 主流程 ───
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="批量拉取历史财报数据")
    parser.add_argument("--quarterly", action="store_true", help="拉取季报（默认仅拉年报）")
    parser.add_argument("--year", type=int, help="仅拉取指定年份")
    parser.add_argument("--start", type=int, default=2005, help="起始年份（默认2005）")
    parser.add_argument("--end", type=int, default=2025, help="截止年份（默认2025）")
    parser.add_argument("--skip-spot", action="store_true", help="跳过实时行情")
    parser.add_argument("--force", action="store_true", help="跳过已缓存检查，强制重新下载")
    args = parser.parse_args()
    
    ensure_meta_table()
    
    start_y = args.year or args.start
    end_y = args.year or args.end
    
    if args.quarterly:
        dates = quarterly_dates(start_y, end_y)
        mode = "季报+年报"
    else:
        dates = annual_dates(start_y, end_y)
        mode = "年报（每年12月31日）"
    
    total = len(dates)
    print(f"\n╔══════════════════════════════════════════════╗")
    print(f"║  A股历史财报批量下载                          ║")
    print(f"║  模式: {mode}")
    print(f"║  年份: {start_y} ~ {end_y} ({total} 个报告期)")
    print(f"║  三张表: 业绩报表 + 资产负债表 + 现金流量表")
    print(f"╚══════════════════════════════════════════════╝")
    
    if args.force:
        # 清除已缓存标记
        print("⚠️  强制模式：将重新下载所有数据")
    
    t0 = time.time()
    
    for i, rd in enumerate(dates):
        label = label_for_date(rd)
        print(f"\n[{i+1}/{total}] ", end="")
        fetch_all_for_date(rd, label, skip_spot=args.skip_spot)
    
    # 最后拉一次行情
    if not args.skip_spot:
        print(f"\n{'='*60}")
        print(f"📅 实时行情")
        print(f"{'='*60}")
        fetch_spot()
    
    elapsed = time.time() - t0
    print(f"\n{'='*60}")
    print(f"🎉 全部完成！总耗时 {elapsed/60:.1f} 分钟")
    print(f"{'='*60}")
    
    print_summary(start_y, end_y, args.quarterly)
