#!/usr/bin/env python3
"""
A股量化选股筛选器 — FastAPI 后端服务 v3.1
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
本地 SQLite 数据缓存，参数调优秒出结果。
"""

import json, os, time, threading, sqlite3
from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional

import akshare as ak
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings("ignore")
import logging
logging.getLogger('matplotlib.font_manager').setLevel(logging.ERROR)
logging.getLogger('matplotlib').setLevel(logging.WARNING)
os.environ['MPLBACKEND'] = 'Agg' 

from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import uvicorn

# ========== 路径 ==========
SCRIPT_DIR = Path(__file__).parent
OUTDIR = SCRIPT_DIR / "output"
OUTDIR.mkdir(exist_ok=True)
CONFIG_PATH = SCRIPT_DIR / "config.json"
DB_PATH = SCRIPT_DIR / "data_cache.db"

# ========== 全局状态 ==========
job_state = {
    "running": False, "progress": "", "error": None,
    "last_run": None, "last_stats": None,
}
_job_lock = threading.Lock()

# ====================================================================
#  DataCache — SQLite 本地数据缓存
# ====================================================================
class DataCache:
    """将 akshare 原始数据缓存到 SQLite，避免重复下载"""
    
    TABLE_MAP = {
        'yjbb': 'cache_yjbb',   # 业绩报表
        'zcfz': 'cache_zcfz',   # 资产负债表
        'xjll': 'cache_xjll',   # 现金流量表
        'spot': 'cache_spot',   # 实时行情
        'pe_hist': 'cache_pe_history',  # PE/PB历史快照
    }
    LABELS = {
        'yjbb': '业绩报表', 'zcfz': '资产负债表',
        'xjll': '现金流量表', 'spot': '实时行情',
        'pe_hist': '估值历史',
    }

    def __init__(self, db_path: str):
        self.db_path = db_path
        self._init_db()

    # ── 建表 ──
    def _init_db(self):
        conn = sqlite3.connect(self.db_path)
        conn.execute("CREATE TABLE IF NOT EXISTS _meta (key TEXT PRIMARY KEY, value TEXT)")
        conn.commit()
        self._ensure_indexes(conn)
        conn.close()

    def _ensure_indexes(self, conn):
        """确保所有缓存表都有 report_date 索引（迁移存量表）"""
        for tbl_id, tbl_name in self.TABLE_MAP.items():
            if tbl_id in ('spot', 'pe_hist'):
                continue
            exists = conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name=?", (tbl_name,)
            ).fetchone()
            if not exists:
                continue
            idx_name = f"idx_{tbl_id}_date"
            has_idx = conn.execute(
                "SELECT name FROM sqlite_master WHERE type='index' AND name=?", (idx_name,)
            ).fetchone()
            if not has_idx:
                conn.execute(
                    f"CREATE INDEX {idx_name} ON {tbl_name}(report_date)"
                )
                print(f"  📇 为 {tbl_name} 创建索引 {idx_name}")

    # ── 元数据 ──
    def _get_meta(self, key: str) -> Optional[str]:
        conn = sqlite3.connect(self.db_path)
        cur = conn.execute("SELECT value FROM _meta WHERE key=?", (key,))
        row = cur.fetchone()
        conn.close()
        return row[0] if row else None

    def _set_meta(self, key: str, value: str):
        conn = sqlite3.connect(self.db_path)
        conn.execute("REPLACE INTO _meta (key, value) VALUES (?,?)", (key, value))
        conn.commit(); conn.close()

    # ── 检查缓存 ──
    def has_data(self, table: str, report_date: str) -> bool:
        tbl = self.TABLE_MAP[table]
        conn = sqlite3.connect(self.db_path)
        # 检查表是否存在
        cur = conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name=?", (tbl,)
        )
        if not cur.fetchone():
            conn.close()
            return False
        cur = conn.execute(f"SELECT COUNT(*) FROM {tbl} WHERE report_date=?", (report_date,))
        count = cur.fetchone()[0]
        conn.close()
        return count > 0

    def has_spot(self) -> bool:
        conn = sqlite3.connect(self.db_path)
        cur = conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name='cache_spot'"
        )
        if not cur.fetchone():
            conn.close()
            return False
        cur = conn.execute("SELECT COUNT(*) FROM cache_spot")
        count = cur.fetchone()[0]
        conn.close()
        return count > 0

    def get_fetch_time(self, label: str) -> Optional[str]:
        return self._get_meta(f"fetched_{label}")

    # ── 读取缓存 → DataFrame ──
    def read(self, table: str, report_date: str) -> pd.DataFrame:
        tbl = self.TABLE_MAP[table]
        if not self.has_data(table, report_date):
            return pd.DataFrame()
        conn = sqlite3.connect(self.db_path)
        df = pd.read_sql_query(
            f"SELECT * FROM {tbl} WHERE report_date=?",
            conn, params=(report_date,)
        )
        conn.close()
        for c in ['_fetched_at', 'rowid']:
            if c in df.columns:
                df.drop(columns=[c], inplace=True)
        return df

    def read_spot(self) -> pd.DataFrame:
        if not self.has_spot():
            return pd.DataFrame()
        conn = sqlite3.connect(self.db_path)
        df = pd.read_sql_query("SELECT * FROM cache_spot", conn)
        conn.close()
        for c in ['_fetched_at', 'rowid']:
            if c in df.columns:
                df.drop(columns=[c], inplace=True)
        return df

    # ── 写入缓存（追加模式，保留历史数据）──
    def write(self, table: str, report_date: str, df: pd.DataFrame):
        """写入缓存，追加模式：只替换该报告期的数据，保留其他历史数据"""
        conn = sqlite3.connect(self.db_path)
        tbl = self.TABLE_MAP[table]
        # 列名兼容：SQLite 不支持数字开头的列名
        df_write = df.copy()
        rename_map = {}
        for col in df_write.columns:
            if col[0].isdigit():
                rename_map[col] = '_' + col
        if rename_map:
            df_write.rename(columns=rename_map, inplace=True)
        df_write['report_date'] = report_date
        
        # 检查表是否存在
        cur = conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name=?", (tbl,)
        )
        if cur.fetchone():
            # 表已存在 → 删除该报告期旧数据，追加新数据
            conn.execute(f"DELETE FROM {tbl} WHERE report_date=?", (report_date,))
            df_write.to_sql(tbl, conn, if_exists='append', index=False)
        else:
            # 新表 → 直接创建
            df_write.to_sql(tbl, conn, if_exists='replace', index=False)
            conn.execute(f"CREATE INDEX IF NOT EXISTS idx_{table}_date ON {tbl}(report_date)")
        
        conn.commit(); conn.close()
        self._set_meta(f"fetched_{table}_{report_date}", datetime.now().strftime("%Y-%m-%d %H:%M"))

    def write_spot(self, df: pd.DataFrame):
        conn = sqlite3.connect(self.db_path)
        # 列名兼容：SQLite 不支持数字开头的列名
        df_write = df.copy()
        rename_map = {}
        for col in df_write.columns:
            if col[0].isdigit():
                rename_map[col] = '_' + col
        if rename_map:
            df_write.rename(columns=rename_map, inplace=True)
        conn.execute("DROP TABLE IF EXISTS cache_spot")
        df_write.to_sql('cache_spot', conn, if_exists='replace', index=False)
        conn.commit(); conn.close()
        self._set_meta("fetched_spot", datetime.now().strftime("%Y-%m-%d %H:%M"))

    # ── 清空缓存 ──
    def clear(self):
        conn = sqlite3.connect(self.db_path)
        for tbl in self.TABLE_MAP.values():
            conn.execute(f"DROP TABLE IF EXISTS {tbl}")
        conn.execute("DELETE FROM _meta")
        conn.commit(); conn.close()

    # ── 缓存状态 ──
    def status(self) -> dict:
        return {
            "yjbb_Q1": self.has_data('yjbb', '20260331'),
            "yjbb_FY": self.has_data('yjbb', '20251231'),
            "zcfz_Q1": self.has_data('zcfz', '20260331'),
            "zcfz_FY": self.has_data('zcfz', '20251231'),
            "xjll_Q1": self.has_data('xjll', '20260331'),
            "xjll_FY": self.has_data('xjll', '20251231'),
            "spot": self.has_spot(),
            "fetched_at": self._get_meta("fetched_yjbb_20260331") or "",
        }
    
    def save_pe_snapshot(self, df: pd.DataFrame):
        """保存PE/PB快照到历史表，用于计算分位数"""
        if df.empty or '代码' not in df.columns:
            return
        conn = sqlite3.connect(self.db_path)
        today = datetime.now().strftime("%Y-%m-%d")
        conn.execute("""CREATE TABLE IF NOT EXISTS cache_pe_history
            (代码 TEXT, date TEXT, pe REAL, pb REAL, mcap REAL,
             PRIMARY KEY (代码, date))""")
        for _, row in df.iterrows():
            code = str(row.get('代码', '')).zfill(6)
            pe = row.get('PE', np.nan)
            pb = row.get('PB', np.nan)
            mcap = row.get('市值', np.nan)
            if not code or (pd.isna(pe) and pd.isna(pb)):
                continue
            conn.execute(
                "INSERT OR REPLACE INTO cache_pe_history (代码, date, pe, pb, mcap) VALUES (?,?,?,?,?)",
                (code, today, float(pe) if not pd.isna(pe) else None,
                 float(pb) if not pd.isna(pb) else None,
                 float(mcap) if not pd.isna(mcap) else None)
            )
        conn.commit()
        conn.close()

    def get_pe_percentile(self, code: str, current_pe: float) -> float:
        """计算当前PE在历史中的分位数（0~100），值越低越低估"""
        conn = sqlite3.connect(self.db_path)
        exists = conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name='cache_pe_history'"
        ).fetchone()
        if not exists:
            conn.close()
            return np.nan
        cur = conn.execute("SELECT pe FROM cache_pe_history WHERE 代码=? AND pe IS NOT NULL ORDER BY date", (code,))
        pe_list = [r[0] for r in cur.fetchall()]
        conn.close()
        if len(pe_list) < 5:
            return np.nan
        rank = sum(1 for p in pe_list if p <= current_pe)
        return round(rank / len(pe_list) * 100, 1)

    def get_pb_percentile(self, code: str, current_pb: float) -> float:
        """计算当前PB在历史中的分位数"""
        conn = sqlite3.connect(self.db_path)
        exists = conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name='cache_pe_history'"
        ).fetchone()
        if not exists:
            conn.close()
            return np.nan
        cur = conn.execute("SELECT pb FROM cache_pe_history WHERE 代码=? AND pb IS NOT NULL ORDER BY date", (code,))
        pb_list = [r[0] for r in cur.fetchall()]
        conn.close()
        if len(pb_list) < 5:
            return np.nan
        rank = sum(1 for p in pb_list if p <= current_pb)
        return round(rank / len(pb_list) * 100, 1)

    def available_years(self) -> dict:
        """返回各表可用的报告期列表（跳过 spot 表）"""
        result = {}
        conn = sqlite3.connect(self.db_path)
        for tbl_id, tbl_name in self.TABLE_MAP.items():
            if tbl_id == 'spot':
                result[tbl_id] = []
                continue
            cur = conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name=?", (tbl_name,)
            )
            if cur.fetchone():
                try:
                    cur2 = conn.execute(f"SELECT DISTINCT report_date FROM {tbl_name} ORDER BY report_date DESC")
                    dates = [r[0] for r in cur2.fetchall() if r[0] != 'latest']
                    result[tbl_id] = dates
                except:
                    result[tbl_id] = []
            else:
                result[tbl_id] = []
        conn.close()
        return result

# ─── 全局缓存实例 ───
cache = DataCache(str(DB_PATH))

# ========== FastAPI ==========
app = FastAPI(title="A股选股筛选器", description="季报+年报指标筛选+综合打分+可视化", version="3.1.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

class ConfigUpdate(BaseModel):
    screening: Optional[dict] = None
    scoring: Optional[dict] = None

# ====================================================================
#  配置管理
# ====================================================================
def load_config() -> dict:
    with open(CONFIG_PATH, 'r', encoding='utf-8') as f:
        return json.load(f)

def save_config(cfg: dict):
    with open(CONFIG_PATH, 'w', encoding='utf-8') as f:
        json.dump(cfg, f, ensure_ascii=False, indent=2)

# ====================================================================
#  数据获取（优先缓存）
# ====================================================================
def _get_or_fetch(label: str, report_date: str, force_refresh: bool = False):
    """
    通用：检查缓存 → 若无或强刷则从 akshare 拉取 → 写入缓存 → 返回
    返回 (yj_df, zc_df, xj_df, spot_df)
    """
    spot = None
    
    # ── 业绩报表 ──
    if not force_refresh and cache.has_data('yjbb', report_date):
        yj = cache.read('yjbb', report_date)
        print(f"  📦 [缓存] 业绩报表({report_date}): {len(yj)} 条")
    else:
        yj = ak.stock_yjbb_em(date=report_date)
        yj['代码'] = yj['股票代码'].astype(str).str.zfill(6)
        cache.write('yjbb', report_date, yj)
        print(f"  🌐 [下载] 业绩报表({report_date}): {len(yj)} 条")

    # ── 资产负债表 ──
    if not force_refresh and cache.has_data('zcfz', report_date):
        zc = cache.read('zcfz', report_date)
        print(f"  📦 [缓存] 资产负债表({report_date}): {len(zc)} 条")
    else:
        zc = ak.stock_zcfz_em(date=report_date)
        zc['代码'] = zc['股票代码'].astype(str).str.zfill(6)
        cache.write('zcfz', report_date, zc)
        print(f"  🌐 [下载] 资产负债表({report_date}): {len(zc)} 条")

    # ── 现金流量表 ──
    if not force_refresh and cache.has_data('xjll', report_date):
        xj = cache.read('xjll', report_date)
        print(f"  📦 [缓存] 现金流量表({report_date}): {len(xj)} 条")
    else:
        xj = ak.stock_xjll_em(date=report_date)
        xj['代码'] = xj['股票代码'].astype(str).str.zfill(6)
        cache.write('xjll', report_date, xj)
        print(f"  🌐 [下载] 现金流量表({report_date}): {len(xj)} 条")

    # ── 实时行情（共用一个） ──
    if not force_refresh and cache.has_spot():
        spot = cache.read_spot()
        print(f"  📦 [缓存] 实时行情: {len(spot)} 条")
    else:
        spot = ak.stock_zh_a_spot_em()
        spot['代码'] = spot['代码'].astype(str).str.zfill(6)
        cache.write_spot(spot)
        print(f"  🌐 [下载] 实时行情: {len(spot)} 条")

    return yj, zc, xj, spot


def _get_or_fetch_single(table: str, report_date: str) -> pd.DataFrame:
    """只读取缓存中的单张表，无缓存返回空 DataFrame"""
    if cache.has_data(table, report_date):
        return cache.read(table, report_date)
    return pd.DataFrame()


# ====================================================================
#  核心选股逻辑
# ====================================================================

# ====================================================================
#  核心选股逻辑
# ====================================================================

def screen_and_merge(yj, zc, xj, spot, label, cfg, prior_yj=None, prior_zc=None):
    sc = cfg['screening']
    MIN_MCAP = sc['市值下限_亿'] * 1e8
    cfg_period = sc['季报_Q1'] if 'Q1' in label else sc['年报_FY']

    yj = yj.rename(columns={
        '净利润-同比增长': '净利增速', '净利润-季度环比增长': '净利环比',
        '营业总收入-同比增长': '营收增速', '营业总收入-季度环比增长': '营收环比',
        '净资产收益率': 'ROE', '销售毛利率': '毛利率',
        '每股收益': 'EPS', '每股净资产': 'BPS',
        '净利润-净利润': '净利润', '营业总收入-营业总收入': '营业总收入',
    })

    mask = (yj['净利增速'] >= cfg_period['净利增速_下限']) & \
           (yj['净利环比'] >= cfg_period['净利环比_下限']) & \
           (yj['营收增速'] >= cfg_period['营收增速_下限'])
    if cfg_period.get('营收环比_启用'):
        mask = mask & (yj['营收环比'] >= cfg_period['营收环比_下限'])
    filtered = yj[mask].copy()
    print(f"  → 增速筛选后: {len(filtered)} 只")

    # ── 合并资产负债表（扩展：总资产+股东权益用于杜邦）──
    zc_cols = ['代码', '资产负债率']
    for src, dst in [('资产-总资产', '总资产'), ('股东权益合计', '股东权益'), ('资产-总资产同比', '总资产同比'), ('负债-总负债同比', '总负债同比')]:
        if src in zc.columns:
            zc = zc.rename(columns={src: dst})
            zc_cols.append(dst)
    filtered = filtered.merge(zc[zc_cols], on='代码', how='left')

    # ── 合并现金流量表（扩展：投资现金流用于FCF）──
    xj_cols = ['代码', '经营性现金流-现金流量净额']
    for src, dst in [('投资性现金流-现金流量净额', '投资现金流')]:
        if src in xj.columns:
            xj = xj.rename(columns={src: dst})
            xj_cols.append(dst)
    filtered = filtered.merge(xj[['代码', '经营性现金流-现金流量净额']].rename(columns={'经营性现金流-现金流量净额': '经营现金流'}), on='代码', how='left')
    if '投资现金流' in xj.columns:
        filtered = filtered.merge(xj[['代码', '投资现金流']], on='代码', how='left')
    else:
        filtered['投资现金流'] = np.nan

    # ── 合并实时行情 ──
    spot_sub = spot.rename(columns={'总市值': '市值', '市盈率-动态': 'PE', '市净率': 'PB'})
    filtered = filtered.merge(spot_sub[['代码', '市值', 'PE', 'PB']], on='代码', how='left')

    # ── 财务安全筛选 ──
    mask3 = (
        (filtered['资产负债率'] <= sc['财务安全']['资产负债率_上限']) &
        (filtered['经营现金流'] >= sc['财务安全']['经营现金流_下限']) &
        (filtered['市值'] > MIN_MCAP)
    )
    result = filtered[mask3].copy()
    print(f"  → 条件3筛选后: {len(result)} 只")
    if len(result) == 0:
        return result

    return calc_score(result, cfg, prior_yj=prior_yj, prior_zc=prior_zc)


def calc_score(df, cfg, prior_yj=None, prior_zc=None):
    w = cfg['scoring']

    # ── PEG ──
    df['PEG'] = (df['PE'] / df['净利增速'].clip(lower=1)).round(2)

    # ── 自由现金流 FCF ──
    df['自由现金流'] = df['经营现金流'].fillna(0) + df['投资现金流'].fillna(0)
    df['FCF_亿'] = (df['自由现金流'] / 1e8).round(2)

    # ── 杜邦分析 ──
    if '总资产' in df.columns and '股东权益' in df.columns and df['股东权益'].notna().any():
        df['净利率'] = (df['净利润'] / df['营业总收入'].replace(0, np.nan) * 100).round(2)
        df['权益乘数'] = (df['总资产'] / df['股东权益'].replace(0, np.nan)).round(2)
        df['总资产周转率'] = (df['营业总收入'] / df['总资产'].replace(0, np.nan)).round(4)

    # ── 盈利质量 ──
    df['盈利质量'] = (df['经营现金流'].fillna(0) / df['净利润'].replace(0, np.nan)).round(2)
    df['盈利质量'] = df['盈利质量'].clip(-10, 10)

    # ── Piotroski F-Score (7分制) ──
    fscore = np.zeros(len(df), dtype=int)
    fscore += (df['净利润'].fillna(0) > 0).astype(int).values                 # 1. 净利润>0
    fscore += (df['经营现金流'].fillna(0) > 0).astype(int).values             # 2. 经营现金流>0
    fscore += (df['经营现金流'].fillna(0) > df['净利润'].fillna(0)).astype(int).values  # 3. 现金流>净利润

    if prior_yj is not None and not prior_yj.empty:
        prior_yj_r = prior_yj.rename(columns={
            '净资产收益率': 'ROE_prior', '销售毛利率': '毛利率_prior',
            '营业总收入-同比增长': '营收增速_prior', '净利润-净利润': '净利润_prior',
        })[['代码', 'ROE_prior', '毛利率_prior', '营收增速_prior', '净利润_prior']]
        prior_yj_r = prior_yj_r.drop_duplicates(subset='代码', keep='first')
        df = df.merge(prior_yj_r, on='代码', how='left')
        fscore += (df['ROE'].fillna(0) > df['ROE_prior'].fillna(0)).astype(int).values     # 4. ROE同比上升
        fscore += (df['毛利率'].fillna(0) > df['毛利率_prior'].fillna(0)).astype(int).values  # 5. 毛利率同比上升
        fscore += (df['净利增速'].fillna(0) > df['营收增速_prior'].fillna(0)).astype(int).values  # 6. 营收增速同比改善

    if prior_zc is not None and not prior_zc.empty:
        prior_zc_r = prior_zc.rename(columns={'资产负债率': '资产负债率_prior'})[['代码', '资产负债率_prior']]
        prior_zc_r = prior_zc_r.drop_duplicates(subset='代码', keep='first')
        df = df.merge(prior_zc_r, on='代码', how='left')
        fscore += (df['资产负债率'].fillna(100) < df['资产负债率_prior'].fillna(100)).astype(int).values  # 7. 负债率同比下降
    else:
        fscore += 1

    df['Piotroski'] = fscore

    # ── 估值分位数 ──
    # 截面分位：当前PE/PB在全部候选股中的百分位（越低越低估）
    df['PE_截面分位'] = df['PE'].rank(pct=True) * 100
    df['PB_截面分位'] = df['PB'].rank(pct=True) * 100
    # 历史分位：与自身历史对比（需积累 5+ 次快照）
    df['PE_历史分位'] = df.apply(lambda row: cache.get_pe_percentile(str(row['代码']).zfill(6), row['PE'])
                                if pd.notna(row.get('PE')) else np.nan, axis=1)
    df['PB_历史分位'] = df.apply(lambda row: cache.get_pb_percentile(str(row['代码']).zfill(6), row['PB'])
                                if pd.notna(row.get('PB')) else np.nan, axis=1)

    # ── 打分准备 ──
    df['PE_inv'] = 1 / df['PE'].replace(0, np.nan).clip(lower=0.1)
    df['负债率_inv'] = 1 / df['资产负债率'].clip(lower=1)
    df['PEG_inv'] = 1 / df['PEG'].replace(0, np.nan).clip(lower=0.01)
    df['FCF_收益率'] = (df['自由现金流'] / df['市值'].replace(0, np.nan)).clip(-0.5, 0.5)

    # 行业归一化打分
    for col in ['净利增速', '净利环比', '营收增速', 'ROE', '毛利率', 'PE_inv', '负债率_inv',
                'PEG_inv', 'FCF_收益率', '盈利质量', 'Piotroski']:
        if col in df.columns:
            df[f'{col}_rank'] = df[col].rank(pct=True) * 100

    # ── 权重（兼容新旧 config） ──
    weight_map = {
        '净利增速': ('净利增速_rank', w.get('净利增速', 0)),
        '净利环比': ('净利环比_rank', w.get('净利环比', 0)),
        '营收增速': ('营收增速_rank', w.get('营收增速', 0)),
        'ROE': ('ROE_rank', w.get('ROE', 0)),
        '毛利率': ('毛利率_rank', w.get('毛利率', 0)),
        'PE倒数': ('PE_inv_rank', w.get('PE倒数', 0)),
        '负债率倒数': ('负债率_inv_rank', w.get('负债率倒数', 0)),
        'PEG倒数': ('PEG_inv_rank', w.get('PEG倒数', 0)),
        '自由现金流': ('FCF_收益率_rank', w.get('自由现金流', 0)),
        '盈利质量': ('盈利质量_rank', w.get('盈利质量', 0)),
        'Piotroski得分': ('Piotroski_rank', w.get('Piotroski得分', 0)),
    }

    df['总分'] = 0.0
    for key, (rank_col, weight) in weight_map.items():
        if weight > 0 and rank_col in df.columns:
            df['总分'] += df[rank_col] * weight

    # 行业内排名
    df['行业内排名'] = df.groupby('所处行业')['总分'].rank(ascending=False, method='min').fillna(1).astype(int)

    # 行业内百分位
    df['行业内得分'] = df.groupby('所处行业')['总分'].rank(pct=True) * 100

    df = df.sort_values('总分', ascending=False)
    df['市值_亿'] = (df['市值'] / 1e8).round(2)
    df['现金流_亿'] = (df['经营现金流'] / 1e8).round(2)
    df['净利_亿'] = (df['净利润'] / 1e8).round(2)
    df['营收_亿'] = (df['营业总收入'] / 1e8).round(2)
    df['排名'] = range(1, len(df) + 1)
    return df


def visualize(result, label, prefix):
    if len(result) == 0:
        return
    plt.rcParams['font.family'] = ['Arial Unicode MS', 'Heiti SC', 'PingFang SC']
    plt.rcParams['axes.unicode_minus'] = False
    top20 = result.head(20).copy()
    top20 = top20[top20['净利增速'].notna() & top20['PE'].notna() & (~np.isinf(top20['PE'])) & top20['总分'].notna()]
    top20 = top20[top20['市值_亿'].notna() & (~np.isinf(top20['市值_亿']))]
    if len(top20) == 0:
        return

    # 散点图
    fig, ax = plt.subplots(figsize=(12, 8))
    sc = ax.scatter(top20['净利增速'], top20['PE'], c=top20['总分'],
                    cmap='RdYlGn', s=top20['市值_亿']/10, alpha=0.7,
                    edgecolors='#333', linewidth=0.5)
    for _, row in top20.iterrows():
        ax.annotate(row['股票简称'], (row['净利增速'], row['PE']),
                    fontsize=7, alpha=0.8, xytext=(5, 5), textcoords='offset points')
    ax.set_xlabel('净利润增速 (%)', fontsize=12)
    ax.set_ylabel('PE (TTM)', fontsize=12)
    ax.set_title(f'{label} — 成长 vs 估值', fontsize=14)
    plt.colorbar(sc, ax=ax).set_label('综合得分', fontsize=11)
    ax.axhline(y=top20['PE'].median(), color='gray', linestyle='--', alpha=0.5)
    ax.axvline(x=top20['净利增速'].median(), color='gray', linestyle='--', alpha=0.5)
    plt.tight_layout()
    fig.savefig(OUTDIR / f"{prefix}_scatter.png", dpi=150, bbox_inches='tight')
    plt.close()

    # 柱状图
    fig, ax = plt.subplots(figsize=(12, 8))
    colors = plt.cm.RdYlGn(np.linspace(0.3, 0.9, 20))
    bars = ax.barh(range(20), top20['总分'].values[::-1], color=colors[::-1])
    ax.set_yticks(range(20))
    ax.set_yticklabels(top20[['股票简称','代码']].iloc[::-1]
                       .apply(lambda x: f"{x['股票简称']}({x['代码']})", axis=1))
    ax.set_xlabel('综合得分', fontsize=12)
    ax.set_title(f'{label} — TOP 20', fontsize=14)
    for bar, score in zip(bars, top20['总分'].values[::-1]):
        ax.text(bar.get_width() + 0.3, bar.get_y() + bar.get_height()/2,
                f'{score:.1f}', va='center', fontsize=9)
    plt.tight_layout()
    fig.savefig(OUTDIR / f"{prefix}_ranking.png", dpi=150, bbox_inches='tight')
    plt.close()

    # 雷达图
    top5 = result.head(5)
    categories = ['净利增速', '净利环比', '营收增速', 'ROE', '毛利率', '低PE', '低负债']
    N = len(categories)
    angles = np.linspace(0, 2*np.pi, N, endpoint=False).tolist() + [0]
    fig, ax = plt.subplots(figsize=(8, 8), subplot_kw=dict(polar=True))
    for _, row in top5.iterrows():
        vals = [min(row[f'{c}_rank'], 100) for c in
                ['净利增速', '净利环比', '营收增速', 'ROE', '毛利率', 'PE_inv', '负债率_inv']]
        vals += vals[:1]
        ax.fill(angles, vals, alpha=0.15)
        ax.plot(angles, vals, 'o-', linewidth=2, label=f"{row['股票简称']}({row['总分']:.1f})")
    ax.set_xticks(angles[:-1]); ax.set_xticklabels(categories, fontsize=11)
    ax.set_ylim(0, 100)
    ax.set_title(f'{label} — TOP 5', fontsize=14, pad=20)
    ax.legend(loc='upper right', bbox_to_anchor=(1.35, 1.1), fontsize=9)
    plt.tight_layout()
    fig.savefig(OUTDIR / f"{prefix}_radar.png", dpi=150, bbox_inches='tight')
    plt.close()


def run_screening(force_refresh: bool = False, q_date: str = "20260331", y_date: str = "20251231"):
    try:
        cfg = load_config()
        with _job_lock:
            job_state["running"] = True
            job_state["error"] = None

        # ━━ 季报（Q1 2026） ━━
        with _job_lock:
            job_state["progress"] = "正在获取季报数据..."
        yj_q, zc_q, xj_q, spot_q = _get_or_fetch("Q1", q_date, force_refresh)
        prior_q_date = str(int(q_date[:4]) - 1) + q_date[4:]
        prior_yj_q = _get_or_fetch_single('yjbb', prior_q_date)
        prior_zc_q = _get_or_fetch_single('zcfz', prior_q_date)
        with _job_lock:
            job_state["progress"] = "正在筛选季报..."
        result_q = screen_and_merge(yj_q, zc_q, xj_q, spot_q, "Q1季报", cfg,
                                     prior_yj=prior_yj_q, prior_zc=prior_zc_q)
        if len(result_q) > 0:
            result_q = filter_multi_year(result_q, "Q1季报", cfg, cache)
            cache.save_pe_snapshot(result_q)
            save_result_csv(result_q, "pool_quarterly.csv")
            visualize(result_q, f"Q1季报({q_date[:4]})", "quarterly")
        q_count = len(result_q)

        # ━━ 年报（FY 2025） ━━
        with _job_lock:
            job_state["progress"] = "正在获取年报数据..."
        yj_y, zc_y, xj_y, spot_y = _get_or_fetch("FY", y_date, force_refresh)
        prior_y_date = str(int(y_date[:4]) - 1) + y_date[4:]
        prior_yj_y = _get_or_fetch_single('yjbb', prior_y_date)
        prior_zc_y = _get_or_fetch_single('zcfz', prior_y_date)
        with _job_lock:
            job_state["progress"] = "正在筛选年报..."
        result_y = screen_and_merge(yj_y, zc_y, xj_y, spot_y, "FY年报", cfg,
                                     prior_yj=prior_yj_y, prior_zc=prior_zc_y)
        if len(result_y) > 0:
            result_y = filter_multi_year(result_y, "FY年报", cfg, cache)
            cache.save_pe_snapshot(result_y)
            save_result_csv(result_y, "pool_annual.csv")
            visualize(result_y, f"FY年报({y_date[:4]})", "annual")
        y_count = len(result_y)

        # ━━ 交集 ━━
        both_count = 0
        if len(result_q) > 0 and len(result_y) > 0:
            both = set(result_q['代码']) & set(result_y['代码'])
            both_count = len(both)
            both_q = result_q[result_q['代码'].isin(both)].copy()
            both_q['来源'] = '季报+年报均通过'
            save_result_csv(both_q, "pool_intersection.csv")

        with _job_lock:
            job_state["progress"] = "完成！"
            job_state["last_run"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            job_state["last_stats"] = {"quarterly": q_count, "annual": y_count, "intersection": both_count}
        print(f"\n✅ 完成！季报{q_count}只 年报{y_count}只 交集{both_count}只")

    except Exception as e:
        with _job_lock:
            job_state["error"] = str(e)
            job_state["progress"] = f"错误: {e}"
        print(f"\n❌ 错误: {e}")
    finally:
        with _job_lock:
            job_state["running"] = False


def run_screening_fast(q_date: str = "20260331", y_date: str = "20251231"):
    """仅用缓存数据重跑筛选（调参后秒出）"""
    try:
        cfg = load_config()
        with _job_lock:
            job_state["running"] = True
            job_state["error"] = None

        with _job_lock:
            job_state["progress"] = "读取缓存..."
        for label, rd in [("Q1", q_date), ("FY", y_date)]:
            if not cache.has_data('yjbb', rd):
                run_screening(force_refresh=False, q_date=q_date, y_date=y_date)
                return

        yj_q, zc_q, xj_q = cache.read('yjbb', q_date), cache.read('zcfz', q_date), cache.read('xjll', q_date)
        yj_y, zc_y, xj_y = cache.read('yjbb', y_date), cache.read('zcfz', y_date), cache.read('xjll', y_date)

        # 去年同期数据（Piotroski 对比用）
        prior_q_date = str(int(q_date[:4]) - 1) + q_date[4:]
        prior_y_date = str(int(y_date[:4]) - 1) + y_date[4:]
        prior_yj_q = cache.read('yjbb', prior_q_date) if cache.has_data('yjbb', prior_q_date) else pd.DataFrame()
        prior_zc_q = cache.read('zcfz', prior_q_date) if cache.has_data('zcfz', prior_q_date) else pd.DataFrame()
        prior_yj_y = cache.read('yjbb', prior_y_date) if cache.has_data('yjbb', prior_y_date) else pd.DataFrame()
        prior_zc_y = cache.read('zcfz', prior_y_date) if cache.has_data('zcfz', prior_y_date) else pd.DataFrame()

        spot = cache.read_spot()

        with _job_lock:
            job_state["progress"] = "筛选季报..."
        result_q = screen_and_merge(yj_q, zc_q, xj_q, spot, "Q1季报", cfg,
                                     prior_yj=prior_yj_q, prior_zc=prior_zc_q)
        if len(result_q) > 0:
            result_q = filter_multi_year(result_q, "Q1季报", cfg, cache)
            cache.save_pe_snapshot(result_q)
            save_result_csv(result_q, "pool_quarterly.csv")
            visualize(result_q, f"Q1季报({q_date[:4]})", "quarterly")

        with _job_lock:
            job_state["progress"] = "筛选年报..."
        result_y = screen_and_merge(yj_y, zc_y, xj_y, spot, "FY年报", cfg,
                                     prior_yj=prior_yj_y, prior_zc=prior_zc_y)
        if len(result_y) > 0:
            result_y = filter_multi_year(result_y, "FY年报", cfg, cache)
            cache.save_pe_snapshot(result_y)
            save_result_csv(result_y, "pool_annual.csv")
            visualize(result_y, f"FY年报({y_date[:4]})", "annual")

        both_count = 0
        if len(result_q) > 0 and len(result_y) > 0:
            both = set(result_q['代码']) & set(result_y['代码'])
            both_count = len(both)
            both_q = result_q[result_q['代码'].isin(both)].copy()
            both_q['来源'] = '季报+年报均通过'
            save_result_csv(both_q, "pool_intersection.csv")

        with _job_lock:
            job_state["progress"] = "完成！"
            job_state["last_run"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            job_state["last_stats"] = {"quarterly": len(result_q), "annual": len(result_y), "intersection": both_count}
        print(f"\n✅ [快速] 完成！季报{len(result_q)}只 年报{len(result_y)}只 交集{both_count}只")

    except Exception as e:
        with _job_lock:
            job_state["error"] = str(e)
            job_state["progress"] = f"错误: {e}"
    finally:
        with _job_lock:
            job_state["running"] = False


def filter_multi_year(result_df, label, cfg, cache):
    """多周期连续增长筛选：只保留连续N年达标的股票"""
    multi_cfg = cfg['screening'].get('多周期', {})
    years = multi_cfg.get('连续增长年数', 0)
    if years < 2 or len(result_df) == 0:
        return result_df

    indicator = multi_cfg.get('连续增长_指标', '净利增速')
    cfg_period = cfg['screening']['季报_Q1'] if 'Q1' in label else cfg['screening']['年报_FY']
    threshold = cfg_period.get('净利增速_下限', 30)

    # 推断报告期日期模式
    report_date = '20260331' if 'Q1' in label else '20251231'
    base_year = int(report_date[:4])

    print(f"  🔗 多周期筛选: 连续 {years} 年 {indicator} >= {threshold}%")
    passing_codes = set(result_df['代码'])

    for offset in range(1, years):
        year = base_year - offset
        rd = f"{year}{report_date[4:]}"
        if not cache.has_data('yjbb', rd):
            print(f"    ⚠️ 缺少 {year} 年数据，跳过该年筛选")
            continue
        prev = cache.read('yjbb', rd)
        prev = prev.rename(columns={
            '净利润-同比增长': '净利增速',
            '营业总收入-同比增长': '营收增速',
        })
        if indicator not in prev.columns:
            continue
        prev['代码'] = prev['股票代码'].astype(str).str.zfill(6)
        prev_passing = set(prev[prev[indicator] >= threshold]['代码'])
        passing_codes &= prev_passing
        print(f"    {year}年: {len(prev_passing)} 只达标 → 交集 {len(passing_codes)} 只")

    result = result_df[result_df['代码'].isin(passing_codes)].copy()
    dropped = len(result_df) - len(result)
    if dropped > 0:
        print(f"  → 多周期筛选剔除 {dropped} 只，剩余 {len(result)} 只")
    return result


def save_result_csv(df, filename):
    df.to_csv(OUTDIR / filename, index=False, encoding='utf-8-sig')

def df_to_json(df, max_rows=500):
    if df is None or len(df) == 0:
        return []
    df = df.head(max_rows)
    cols = ['排名','行业内排名','行业内得分','代码','股票简称','所处行业',
            '净利增速','净利环比','营收增速','营收环比',
            'ROE','毛利率','EPS','BPS','资产负债率','PE','PB','PEG',
            'Piotroski','盈利质量','FCF_亿','净利率','权益乘数','总资产周转率',
            'PE_截面分位','PB_截面分位','PE_历史分位','PB_历史分位',
            '总分','净利_亿','营收_亿','市值_亿','现金流_亿']
    avail = [c for c in cols if c in df.columns]
    sub = df[avail].copy()
    for c in sub.select_dtypes(include=[np.number]).columns:
        sub[c] = sub[c].apply(lambda x: round(float(x), 4) if pd.notna(x) and not np.isinf(x) else None)
    # 替换所有 NaN/Inf 为 None（JSON 可序列化）
    sub = sub.where(pd.notna(sub), None)
    return json.loads(sub.to_json(orient='records', force_ascii=False))

def load_result_csv(filename):
    path = OUTDIR / filename
    return pd.read_csv(path) if path.exists() else pd.DataFrame()

# ====================================================================
#  API 路由
# ====================================================================

@app.get("/api/status")
def get_status():
    with _job_lock:
        state_copy = dict(job_state)
    state_copy["cache_ready"] = (
        cache.has_data('yjbb', '20260331') and
        cache.has_data('yjbb', '20251231') and
        cache.has_spot()
    )
    return state_copy

@app.get("/api/cache/status")
def get_cache_status():
    return cache.status()

@app.get("/api/cache/years")
def get_cache_years():
    """获取缓存中各表的可用报告期列表"""
    return cache.available_years()

@app.post("/api/cache/clear")
def clear_cache():
    with _job_lock:
        if job_state["running"]:
            raise HTTPException(400, "正在运行中，请等待完成")
    cache.clear()
    return {"ok": True, "message": "缓存已清空"}

@app.get("/api/config")
def get_config():
    return load_config()

@app.post("/api/config")
def update_config(update: ConfigUpdate):
    cfg = load_config()
    if update.screening:
        cfg['screening'].update(update.screening)
    if update.scoring:
        cfg['scoring'].update(update.scoring)
    save_config(cfg)
    return {"ok": True, "config": cfg}

@app.post("/api/run")
def start_screening(q_date: str = "20260331", y_date: str = "20251231"):
    with _job_lock:
        if job_state["running"]:
            raise HTTPException(400, "已有任务正在运行")
        job_state["running"] = True
        job_state["error"] = None
        job_state["progress"] = "启动中..."

    # 始终后台线程执行，不阻塞请求
    use_fast = cache.has_data('yjbb', q_date) and cache.has_data('yjbb', y_date)
    target = run_screening_fast if use_fast else run_screening
    kwargs = {"q_date": q_date, "y_date": y_date}
    thread = threading.Thread(target=lambda: target(**kwargs), daemon=True)
    thread.start()
    return {"ok": True, "message": "筛选已启动", "mode": "fast" if use_fast else "full"}

@app.post("/api/refresh")
def refresh_data():
    """强制刷新数据（重新从 akshare 下载）"""
    with _job_lock:
        if job_state["running"]:
            raise HTTPException(400, "正在运行中，请等待完成")
        job_state["running"] = True
        job_state["error"] = None
        job_state["progress"] = "启动强制刷新..."
    thread = threading.Thread(target=lambda: run_screening(force_refresh=True), daemon=True)
    thread.start()
    return {"ok": True, "message": "数据刷新已启动"}

@app.get("/api/results/quarterly")
def get_quarterly():
    return df_to_json(load_result_csv("pool_quarterly.csv"))

@app.get("/api/results/annual")
def get_annual():
    return df_to_json(load_result_csv("pool_annual.csv"))

@app.get("/api/results/intersection")
def get_intersection():
    return df_to_json(load_result_csv("pool_intersection.csv"))

@app.get("/api/results/stats")
def get_stats():
    def count(path):
        if path.exists():
            return sum(1 for _ in open(path)) - 1
        return 0
    return {
        "quarterly": count(OUTDIR / "pool_quarterly.csv"),
        "annual": count(OUTDIR / "pool_annual.csv"),
        "intersection": count(OUTDIR / "pool_intersection.csv"),
        "last_run": job_state["last_run"],
    }

def _safe_float(v, default=None):
    """安全转换 float，处理 NaN/Inf"""
    try:
        f = float(v) if v is not None else default
        if np.isnan(f) or np.isinf(f):
            return default
        return f
    except (ValueError, TypeError):
        return default


@app.get("/api/stock/{code}")
def get_stock_detail(code: str):
    """返回单只股票所有历史财务数据"""
    code = code.zfill(6)
    result = {"code": code, "name": "", "industry": "", "quarters": []}

    conn = sqlite3.connect(str(DB_PATH))
    for tbl_src, tbl_name in [('yjbb', 'cache_yjbb'), ('zcfz', 'cache_zcfz'), ('xjll', 'cache_xjll')]:
        cur = conn.execute(
            f"SELECT name FROM sqlite_master WHERE type='table' AND name=?", (tbl_name,)
        )
        if not cur.fetchone():
            continue
        df = pd.read_sql_query(
            f"SELECT * FROM {tbl_name} WHERE 代码=? ORDER BY report_date DESC LIMIT 80",
            conn, params=(code,)
        )
        if df.empty:
            continue
        for c in ['_fetched_at', 'rowid']:
            if c in df.columns:
                df.drop(columns=[c], inplace=True)
        if tbl_src == 'yjbb':
            if not result["name"] and '股票简称' in df.columns:
                result["name"] = str(df['股票简称'].iloc[0])
            if not result["industry"] and '所处行业' in df.columns:
                result["industry"] = str(df['所处行业'].iloc[0])
            for _, row in df.iterrows():
                result["quarters"].append({
                    "date": str(row.get("report_date", "")),
                    "eps": _safe_float(row.get("每股收益")),
                    "bps": _safe_float(row.get("每股净资产")),
                    "revenue": _safe_float(row.get("营业总收入-营业总收入")),
                    "revenue_yoy": _safe_float(row.get("营业总收入-同比增长")),
                    "profit": _safe_float(row.get("净利润-净利润")),
                    "profit_yoy": _safe_float(row.get("净利润-同比增长")),
                    "profit_qoq": _safe_float(row.get("净利润-季度环比增长")),
                    "roe": _safe_float(row.get("净资产收益率")),
                    "gross_margin": _safe_float(row.get("销售毛利率")),
                })
        elif tbl_src == 'zcfz':
            for i, row in df.iterrows():
                rd = str(row.get("report_date", ""))
                entry = next((q for q in result["quarters"] if q["date"] == rd), None)
                if entry:
                    entry["total_assets"] = _safe_float(row.get("资产-总资产"))
                    entry["debt_ratio"] = _safe_float(row.get("资产负债率"))
                    entry["equity"] = _safe_float(row.get("股东权益合计"))
        elif tbl_src == 'xjll':
            for i, row in df.iterrows():
                rd = str(row.get("report_date", ""))
                entry = next((q for q in result["quarters"] if q["date"] == rd), None)
                if entry:
                    entry["operating_cf"] = _safe_float(row.get("经营性现金流-现金流量净额"))
                    entry["investing_cf"] = _safe_float(row.get("投资性现金流-现金流量净额"))
    conn.close()

    # 检查是否有实时行情
    spot = cache.read_spot()
    if not spot.empty:
        spot_row = spot[spot['代码'] == code]
        if not spot_row.empty:
            result["spot"] = {
                "pe": _safe_float(spot_row['市盈率-动态'].iloc[0]) if '市盈率-动态' in spot_row.columns else None,
                "pb": _safe_float(spot_row['市净率'].iloc[0]) if '市净率' in spot_row.columns else None,
                "market_cap": _safe_float(spot_row['总市值'].iloc[0]) if '总市值' in spot_row.columns else None,
            }

    return result


@app.get("/api/results/industry-stats")
def get_industry_stats():
    """返回当前结果池的行业分布统计"""
    stats = {}
    for prefix, filename in [("quarterly", "pool_quarterly.csv"), ("annual", "pool_annual.csv"),
                              ("intersection", "pool_intersection.csv")]:
        df = load_result_csv(filename)
        if df.empty:
            stats[prefix] = []
            continue
        # 清洗 NaN
        for col in df.select_dtypes(include=[np.number]).columns:
            df[col] = df[col].fillna(0).replace([np.inf, -np.inf], 0)
        ind = df.groupby('所处行业').agg(
            count=('代码', 'count'),
            avg_score=('总分', 'mean'),
            avg_roe=('ROE', 'mean'),
            avg_peg=('PEG', 'mean') if 'PEG' in df.columns else ('PE', 'mean'),
        ).reset_index()
        ind['avg_score'] = ind['avg_score'].round(1)
        ind['avg_roe'] = ind['avg_roe'].round(1)
        if 'avg_peg' in ind.columns:
            ind['avg_peg'] = ind['avg_peg'].round(2)
        # 替换 NaN 为 0 保证 JSON 可序列化
        ind = ind.fillna(0)
        stats[prefix] = ind.sort_values('count', ascending=False).to_dict(orient='records')
    return stats


# ====================================================================
#  股价缓存（回测用真实收益）
# ====================================================================
def _ensure_price_cache():
    conn = sqlite3.connect(str(DB_PATH))
    conn.execute("""CREATE TABLE IF NOT EXISTS cache_stock_prices
        (code TEXT, date TEXT, close REAL, PRIMARY KEY (code, date))""")
    conn.commit()
    conn.close()


def _get_stock_price(code, target_date):
    """获取股票在某日附近的收盘价（从缓存或akshare拉取）"""
    conn = sqlite3.connect(str(DB_PATH))
    # 查缓存
    cur = conn.execute(
        "SELECT date, close FROM cache_stock_prices WHERE code=? ORDER BY date", (code,)
    )
    cached = {r[0]: r[1] for r in cur.fetchall()}
    target = str(target_date)

    if target in cached:
        conn.close()
        return cached[target]

    # 未命中：从akshare拉全年日线
    try:
        import akshare as ak
        df = ak.stock_zh_a_hist(symbol=code, period='daily',
                                start_date=f"{target[:4]}0101",
                                end_date=f"{target[:4]}1231",
                                adjust='qfq')
        if df is not None and not df.empty:
            for _, row in df.iterrows():
                d = str(row['日期']).replace('-', '')[:8]
                close = float(row['收盘'])
                conn.execute(
                    "INSERT OR REPLACE INTO cache_stock_prices (code, date, close) VALUES (?,?,?)",
                    (code, d, close)
                )
                cached[d] = close
            conn.commit()
    except Exception as e:
        pass  # 静默失败

    conn.close()
    # 找最近交易日
    if target in cached:
        return cached[target]
    nearby = sorted([d for d in cached.keys() if d <= target], reverse=True)
    return cached[nearby[0]] if nearby else None


def _get_annual_price_return(code, year):
    """返回股票在 year 年 4/1 ~ year+1 年 4/1 的持仓收益（%），失败返回 None"""
    try:
        entry = _get_stock_price(code, f"{year}0401")
        exit_ = _get_stock_price(code, f"{year + 1}0401")
        if entry and exit_ and entry > 0:
            return round((exit_ - entry) / entry * 100, 2)
    except Exception:
        pass
    return None


# ====================================================================
#  回测引擎
# ====================================================================
def _load_benchmark_returns():
    """加载沪深300年度收益（缓存到SQLite）"""
    conn = sqlite3.connect(str(DB_PATH))
    conn.execute("""CREATE TABLE IF NOT EXISTS cache_benchmark
        (year INTEGER PRIMARY KEY, return_pct REAL)""")
    cur = conn.execute("SELECT COUNT(*) FROM cache_benchmark")
    if cur.fetchone()[0] > 0:
        cur = conn.execute("SELECT year, return_pct FROM cache_benchmark ORDER BY year")
        data = {row[0]: row[1] for row in cur.fetchall()}
        conn.close()
        return data

    # 首次拉取沪深300年度数据
    try:
        import akshare as ak
        df = ak.stock_zh_index_daily_em(symbol="sh000300")
        df['date'] = pd.to_datetime(df['date'])
        df['year'] = df['date'].dt.year
        yearly = df.groupby('year').agg(first=('close', 'first'), last=('close', 'last'))
        yearly['return_pct'] = ((yearly['last'] - yearly['first']) / yearly['first'] * 100).round(2)
        for yr, row in yearly.iterrows():
            conn.execute("INSERT OR REPLACE INTO cache_benchmark (year, return_pct) VALUES (?,?)",
                         (int(yr), float(row['return_pct'])))
        conn.commit()
        data = {int(yr): float(row['return_pct']) for yr, row in yearly.iterrows()}
    except Exception as e:
        print(f"  ⚠️ 拉取沪深300基准失败: {e}")
        data = {}
    conn.close()
    return data


def run_backtest(start_year=2016, end_year=2024, top_n=20, period='FY', return_source='auto'):
    """历史回测：按侧边栏配置筛选 + 完整评分公式选股 + 真实股价收益"""
    cfg = load_config()
    sc = cfg['screening']

    # 根据报告期类型选择对应配置和日期后缀
    period_config_map = {'Q1': ('季报_Q1', '0331'), 'S1': ('季报_Q1', '0630'), 'FY': ('年报_FY', '1231')}
    cfg_key, date_suffix = period_config_map.get(period, ('年报_FY', '1231'))
    cfg_period = sc[cfg_key]
    w = cfg['scoring']

    benchmark = _load_benchmark_returns()
    results = []
    diag = {"total_years": 0, "years_no_data": 0, "years_no_pass": 0, "empty_years": [],
            "thresholds_used": {"净利增速": cfg_period['净利增速_下限'],
                                "净利环比": cfg_period['净利环比_下限'],
                                "营收增速": cfg_period['营收增速_下限'],
                                "负债率上限": sc['财务安全']['资产负债率_上限']}}

    # 可用评分维度（历史数据中一定存在的列）
    score_dims = [
        ('净利增速', w.get('净利增速', 0)),
        ('净利环比', w.get('净利环比', 0)),
        ('营收增速', w.get('营收增速', 0)),
        ('ROE', w.get('ROE', 0)),
        ('毛利率', w.get('毛利率', 0)),
        ('负债率_inv', w.get('负债率倒数', 0)),
    ]

    for year in range(start_year, end_year + 1):
        diag["total_years"] += 1
        rd = f"{year}{date_suffix}"
        if not cache.has_data('yjbb', rd) or not cache.has_data('zcfz', rd):
            diag["years_no_data"] += 1
            diag["empty_years"].append({"year": year, "reason": "缺少财务数据"})
            continue

        yj = cache.read('yjbb', rd)
        zc = cache.read('zcfz', rd)
        total_stocks = len(yj)

        yj = yj.rename(columns={
            '净利润-同比增长': '净利增速', '净利润-季度环比增长': '净利环比',
            '营业总收入-同比增长': '营收增速', '净资产收益率': 'ROE', '销售毛利率': '毛利率',
            '净利润-净利润': '净利润', '营业总收入-营业总收入': '营业总收入',
        })

        mask = (yj['净利增速'] >= cfg_period['净利增速_下限']) & \
               (yj['净利环比'] >= cfg_period['净利环比_下限']) & \
               (yj['营收增速'] >= cfg_period['营收增速_下限'])
        if cfg_period.get('营收环比_启用'):
            yj_renamed = yj.rename(columns={'营业总收入-季度环比增长': '营收环比'}) if '营业总收入-季度环比增长' not in yj.columns else yj
            if '营收环比' in yj_renamed.columns:
                mask = mask & (yj_renamed['营收环比'] >= cfg_period['营收环比_下限'])
        after_growth = mask.sum()

        zc_r = zc.rename(columns={'资产负债率': '资产负债率'})
        filtered = yj[mask].copy()
        if filtered.empty:
            diag["years_no_pass"] += 1
            diag["empty_years"].append({"year": year, "total": total_stocks, "pass_growth": int(after_growth),
                                        "pass_debt": 0, "pass_final": 0})
            continue

        filtered = filtered.merge(zc_r[['代码', '资产负债率']], on='代码', how='left')
        debt_mask = filtered['资产负债率'] <= sc['财务安全']['资产负债率_上限']
        after_debt = debt_mask.sum()
        filtered = filtered[debt_mask]
        if filtered.empty:
            diag["years_no_pass"] += 1
            diag["empty_years"].append({"year": year, "total": total_stocks, "pass_growth": int(after_growth),
                                        "pass_debt": int(after_debt), "pass_final": 0})
            continue

        # ── 完整打分公式（仅用历史数据中可用的维度） ──
        score_df = filtered.copy()
        score_df['负债率_inv'] = 1 / score_df['资产负债率'].clip(lower=1)
        total_weight = sum(dim[1] for dim in score_dims)

        score_df['总分'] = 0.0
        for col, weight in score_dims:
            if weight > 0 and col in score_df.columns:
                score_df[f'{col}_rank'] = score_df[col].rank(pct=True) * 100
                if col == '负债率_inv':
                    score_df['总分'] += score_df['负债率_inv_rank'] * weight
                else:
                    score_df['总分'] += score_df[f'{col}_rank'] * weight

        picks = score_df.nlargest(min(top_n, len(score_df)), '总分')
        stocks = []
        returns = []

        _ensure_price_cache()
        for _, row in picks.iterrows():
            code = str(row['代码']).zfill(6)
            ret = _get_annual_price_return(code, year)
            stocks.append({
                "code": code, "name": str(row.get('股票简称', '')),
                "roe": round(float(row['ROE']), 2) if pd.notna(row.get('ROE')) else None,
                "profit_yoy": round(float(row['净利增速']), 2) if pd.notna(row.get('净利增速')) else None,
                "ret": ret,
                "source": "price",
            })
            if ret is not None:
                returns.append(ret)

        # 根据 return_source 决定用股价还是利润增速
        use_profit = (return_source == 'profit') or (return_source == 'auto' and len(returns) < max(3, top_n // 3))
        if use_profit:
            next_rd = f"{year + 1}{date_suffix}"
            if cache.has_data('yjbb', next_rd):
                next_yj = cache.read('yjbb', next_rd)
                next_yj = next_yj.rename(columns={'净利润-同比增长': '净利增速_next'})
                next_yj['代码'] = next_yj['股票代码'].astype(str).str.zfill(6)
                next_map = dict(zip(next_yj['代码'], next_yj['净利增速_next']))
                returns = []
                for s in stocks:
                    profit_ret = next_map.get(s['code'])
                    s['ret'] = round(float(profit_ret), 2) if pd.notna(profit_ret) else None
                    s['source'] = 'profit_growth'
                    if s['ret'] is not None:
                        returns.append(s['ret'])

        if returns:
            avg_ret = np.mean(returns)
            win_rate = sum(1 for r in returns if r > 0) / len(returns)
            bench_ret = benchmark.get(year)
            results.append({
                "year": year, "picks": len(returns),
                "avg_return": round(avg_ret, 2), "median_return": round(np.median(returns), 2),
                "win_rate": round(win_rate * 100, 1),
                "best": round(max(returns), 2), "worst": round(min(returns), 2),
                "benchmark": bench_ret,
                "excess": round(avg_ret - bench_ret, 2) if bench_ret is not None else None,
                "stocks": stocks,
                "pass_growth": int(after_growth), "pass_debt": int(after_debt),
            })
        else:
            diag["years_no_pass"] += 1
            diag["empty_years"].append({"year": year, "total": total_stocks,
                                        "pass_growth": int(after_growth), "pass_debt": int(after_debt),
                                        "pass_final": len(filtered)})

    if not results:
        # 给出诊断建议
        hint = ""
        if diag["years_no_pass"] > 0:
            empty_details = diag["empty_years"][:3]
            hint_parts = [f"{e['year']}年: {e.get('total','?')}只全市场 → 增速通过{e.get('pass_growth',0)}只"
                          for e in empty_details if 'pass_growth' in e]
            hint = "增速筛选后几乎无票。建议降低侧边栏「季报Q1条件」中净利增速/环比/营收增速门槛。" + " 例: " + "; ".join(hint_parts)
        return {"error": "全部年份无符合条件的个股", "hint": hint, "diag": diag,
                "results": [], "summary": {}, "years": [], "returns": [], "benchmark": [], "excess": [], "cumulative": [], "drawdown": []}

    all_rets = [r["avg_return"] for r in results if r["avg_return"] is not None and not np.isnan(r["avg_return"])]
    bench_rets = [r["benchmark"] for r in results if r["benchmark"] is not None]
    excess_rets = [r["excess"] for r in results if r["excess"] is not None]

    if not all_rets:
        return {"error": "无有效收益数据", "results": results, "summary": {}, "years": [], "returns": [], "benchmark": [], "excess": [], "cumulative": [], "drawdown": []}

    years_with_data = [r["year"] for r in results]
    excess_arr = np.array(excess_rets) if excess_rets else np.array(all_rets)

    sharpe = float(np.mean(excess_arr - 2) / np.std(excess_arr)) if np.std(excess_arr) > 0 else 0

    cumulative = np.cumprod([1 + r / 100 for r in all_rets])
    peak = np.maximum.accumulate(cumulative)
    drawdown = np.where(peak > 0, (cumulative - peak) / peak, 0)
    max_dd = float(np.min(drawdown)) if len(drawdown) > 0 else 0

    annual_return = float((cumulative[-1] ** (1 / len(all_rets)) - 1) * 100) if len(all_rets) > 0 and cumulative[-1] > 0 else 0

    # 超额收益统计
    beat_pct = round(sum(1 for x in excess_rets if x and x > 0) / len(excess_rets) * 100, 1) if excess_rets else 0

    return {
        "results": results,
        "summary": {
            "start_year": start_year, "end_year": end_year,
            "years_tested": len(results),
            "annual_return": round(float(annual_return), 2),
            "sharpe_ratio": round(float(sharpe), 2),
            "max_drawdown": round(float(max_dd) * 100, 2),
            "win_rate": round(float(np.mean([r["win_rate"] for r in results])), 1),
            "beat_benchmark": beat_pct,
        },
        "years": years_with_data,
        "returns": [round(float(r), 2) for r in all_rets],
        "benchmark": bench_rets if bench_rets else [],
        "excess": [round(float(r), 2) for r in excess_rets] if excess_rets else [],
        "cumulative": [round(float(c - 1) * 100, 2) for c in cumulative.tolist()],
        "drawdown": [round(float(d) * 100, 2) for d in drawdown.tolist()],
    }


@app.post("/api/backtest")
def api_backtest(start_year: int = 2016, end_year: int = 2024, top_n: int = 20, period: str = "FY", return_source: str = "auto"):
    with _job_lock:
        if job_state["running"]:
            raise HTTPException(400, "正在运行中，请等待完成")
    if period not in ("Q1", "S1", "FY"):
        raise HTTPException(400, "报告期必须是 Q1/S1/FY")
    if return_source not in ("auto", "price", "profit"):
        raise HTTPException(400, "return_source 必须是 auto/price/profit")
    return run_backtest(start_year=start_year, end_year=end_year, top_n=top_n, period=period, return_source=return_source)


@app.get("/api/charts/{filename}")
async def get_chart(filename: str):
    from fastapi.responses import FileResponse
    if not filename.endswith(".png"):
        raise HTTPException(400, "只支持 PNG 格式")
    path = OUTDIR / filename
    if not path.exists():
        raise HTTPException(404, "图表文件不存在")
    return FileResponse(str(path), media_type="image/png")

# ───── 前端静态文件 ─────
static_dir = SCRIPT_DIR / "static"
static_dir.mkdir(exist_ok=True)
app.mount("/", StaticFiles(directory=str(static_dir), html=True), name="static")

# ========== 启动 ==========
if __name__ == "__main__":
    port = int(os.environ.get("SCREENER_PORT", 8765))
    print(f"╔══════════════════════════════════════════╗")
    print(f"║  A股选股筛选器 v3.1 — 本地缓存版        ║")
    print(f"║  http://localhost:{port}                    ║")
    print(f"║  缓存: {DB_PATH}            ║")
    print(f"╚══════════════════════════════════════════╝")
    uvicorn.run(app, host="0.0.0.0", port=port, log_level="info")
