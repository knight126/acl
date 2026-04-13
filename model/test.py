"""
test.py — 推断与可疑度分析模块

对每条新行为记录，综合三个维度输出最终可疑分：

  ① 全局异常分   (global_score)
       与所有用户的历史基线对比，识别绝对异常行为

  ② 用户自身对比分 (personal_score)
       与该用户自己的历史习惯对比，发现"账号被盗/行为突变"场景
       （若用户模型不存在则等于全局分）

  ③ 路由轨迹分    (route_score)
       分析本次会话路由转移序列，与该用户历史路径模式比较
       （若无路由数据则为 0）

  最终分 = weighted_sum(①, ②, ③)  →  suspicious_score ∈ [0, 1]
  风险等级：LOW < 0.35 / MEDIUM < 0.65 / HIGH ≥ 0.65
"""

import joblib
import warnings
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Optional

from train import (
    BehaviorAnomalyDetector,
    FEATURE_COLS,
    MODEL_DIR,
    GLOBAL_MODEL_PATH,
    USER_MODEL_DIR,
    compute_route_entropy,
    compute_transition_anomaly,
)

# ── 权重（三维度之和为 1）────────────────────────────────────────────
W_GLOBAL   = 0.35
W_PERSONAL = 0.45
W_ROUTE    = 0.20

# ── 风险阈值 ─────────────────────────────────────────────────────────
RISK_LOW    = 0.35
RISK_HIGH   = 0.65


# ── 模型缓存（避免重复磁盘 I/O）─────────────────────────────────────
_global_detector: Optional[BehaviorAnomalyDetector] = None
_user_detectors:  dict[str, BehaviorAnomalyDetector] = {}
_transition_mats: dict[str, dict]                    = {}


def _load_global() -> BehaviorAnomalyDetector:
    global _global_detector
    if _global_detector is None:
        if not GLOBAL_MODEL_PATH.exists():
            raise FileNotFoundError(
                f"全局模型不存在: {GLOBAL_MODEL_PATH}\n请先运行 main.py 训练模型。"
            )
        _global_detector = BehaviorAnomalyDetector.load(GLOBAL_MODEL_PATH)
    return _global_detector


def _load_user(uid: str) -> Optional[BehaviorAnomalyDetector]:
    if uid not in _user_detectors:
        path = USER_MODEL_DIR / f"{uid}.pkl"
        if path.exists():
            _user_detectors[uid] = BehaviorAnomalyDetector.load(path)
        else:
            return None
    return _user_detectors[uid]


def _load_transitions() -> dict:
    global _transition_mats
    if not _transition_mats:
        path = MODEL_DIR / "transition_matrices.pkl"
        if path.exists():
            _transition_mats = joblib.load(str(path))
    return _transition_mats


def reload_models() -> None:
    """强制清空缓存，重新从磁盘加载（模型更新后调用）。"""
    global _global_detector, _user_detectors, _transition_mats
    _global_detector = None
    _user_detectors  = {}
    _transition_mats = {}


# ── 风险等级 ──────────────────────────────────────────────────────────
def risk_level(score: float) -> str:
    if score < RISK_LOW:
        return "LOW   ✅"
    if score < RISK_HIGH:
        return "MEDIUM ⚠️"
    return "HIGH  🚨"


# ── 核心分析函数 ──────────────────────────────────────────────────────
def analyze(
    event: dict,
    route_seq: Optional[list[str]] = None,
    verbose: bool = True,
) -> dict:
    """
    分析单条用户行为事件的可疑度。

    :param event:     必须含 FEATURE_COLS 中的字段，以及 'user_id'
    :param route_seq: 本次会话路由列表，如 ['/login', '/dashboard', '/api/secret']
                      若为 None 则跳过路由分析
    :param verbose:   是否打印详情
    :return: {
        'user_id'         : str,
        'global_score'    : float,   # 全局异常分
        'personal_score'  : float,   # 用户自身对比分
        'route_score'     : float,   # 路由轨迹分
        'suspicious_score': float,   # 综合可疑分
        'risk_level'      : str,
        'is_anomaly'      : int,     # 最终判决 0/1
        'details'         : dict,    # 各维度原始信息
    }
    """
    uid = str(event.get("user_id", "unknown"))
    row = pd.DataFrame([event])[FEATURE_COLS]

    # ── ① 全局分 ─────────────────────────────────────────────────────
    global_det    = _load_global()
    global_result = global_det.predict_risk(row)
    g_score       = float(global_result["risk_score"].iloc[0])

    # ── ② 用户自身对比分 ──────────────────────────────────────────────
    user_det = _load_user(uid)
    if user_det is not None:
        personal_result = user_det.predict_risk(row)
        p_score         = float(personal_result["risk_score"].iloc[0])
        p_source        = "用户个性化模型"
    else:
        p_score  = g_score   # 无用户模型，退回全局
        p_source = "全局模型（用户样本不足）"

    # ── ③ 路由轨迹分 ─────────────────────────────────────────────────
    r_score      = 0.0
    route_detail = {}
    if route_seq and len(route_seq) >= 2:
        entropy = compute_route_entropy(route_seq)
        transitions = _load_transitions().get(uid, {})
        transition_anom = compute_transition_anomaly(route_seq, transitions)

        # 路由分 = 转移异常占 70% + 熵归一化占 30%（熵上限取 4 bit）
        entropy_norm = min(entropy / 4.0, 1.0)
        r_score = 0.70 * transition_anom + 0.30 * entropy_norm

        route_detail = {
            "route_seq"        : route_seq,
            "entropy"          : round(entropy, 4),
            "transition_anomaly": round(transition_anom, 4),
        }

    # ── 综合加权分 ────────────────────────────────────────────────────
    if route_seq:
        final = W_GLOBAL * g_score + W_PERSONAL * p_score + W_ROUTE * r_score
    else:
        # 无路由数据：将权重重新分配给前两项
        w_g = W_GLOBAL   / (W_GLOBAL + W_PERSONAL)
        w_p = W_PERSONAL / (W_GLOBAL + W_PERSONAL)
        final = w_g * g_score + w_p * p_score

    final      = round(float(final), 6)
    is_anomaly = int(final >= RISK_HIGH)

    result = {
        "user_id"         : uid,
        "global_score"    : round(g_score, 6),
        "personal_score"  : round(p_score, 6),
        "route_score"     : round(r_score, 6),
        "suspicious_score": final,
        "risk_level"      : risk_level(final),
        "is_anomaly"      : is_anomaly,
        "details"         : {
            "personal_model_source": p_source,
            **route_detail,
            **{k: event.get(k) for k in FEATURE_COLS},
        },
    }

    if verbose:
        _print_result(result)

    return result


def analyze_batch(
    events_df: pd.DataFrame,
    route_seqs: Optional[list[Optional[list[str]]]] = None,
    verbose: bool = False,
) -> pd.DataFrame:
    """
    批量分析，返回 DataFrame 含所有打分列。

    :param events_df:  每行一条事件，必须含 FEATURE_COLS + 'user_id'
    :param route_seqs: 与 events_df 等长的路由序列列表，None 表示该行无路由
    """
    records = []
    for i, (_, row) in enumerate(events_df.iterrows()):
        seq = route_seqs[i] if route_seqs else None
        r = analyze(row.to_dict(), route_seq=seq, verbose=verbose)
        records.append(r)

    out = pd.DataFrame(records)
    # 展开 details 字段为独立列
    details_df = pd.json_normalize(out["details"])
    out = pd.concat([out.drop(columns=["details"]), details_df], axis=1)
    return out


# ── 打印辅助 ──────────────────────────────────────────────────────────
def _print_result(r: dict) -> None:
    bar_len  = int(r["suspicious_score"] * 30)
    bar      = "█" * bar_len + "░" * (30 - bar_len)
    print(f"\n{'─'*52}")
    print(f"  用户        : {r['user_id']}")
    print(f"  全局异常分   : {r['global_score']:.4f}")
    print(f"  用户自身对比 : {r['personal_score']:.4f}  ({r['details'].get('personal_model_source','')})")
    print(f"  路由轨迹分   : {r['route_score']:.4f}")
    print(f"  综合可疑分   : {r['suspicious_score']:.4f}  [{bar}]")
    print(f"  风险等级     : {r['risk_level']}")
    if r["details"].get("route_seq"):
        print(f"  路由路径     : {' → '.join(r['details']['route_seq'])}")
        print(f"  路由熵       : {r['details'].get('entropy','—')}")
        print(f"  转移异常     : {r['details'].get('transition_anomaly','—')}")
    print(f"{'─'*52}")


# ── CLI 快速测试 ──────────────────────────────────────────────────────
if __name__ == "__main__":
    # 模拟一条新到达的事件（实际由 main.py 从"数据库"读取后调用）
    test_events = [
        {
            "user_id"         : "u001",
            "req_count"       : 12,
            "avg_size"        : 510,
            "url_diversity"   : 6,
            "freq"            : 1.1,
            "session_duration": 320,
            "error_rate"      : 0.02,
            "route_entropy"   : 1.8,
        },
        {
            "user_id"         : "u001",
            "req_count"       : 480,   # 异常！
            "avg_size"        : 15,
            "url_diversity"   : 55,
            "freq"            : 18.0,
            "session_duration": 60,
            "error_rate"      : 0.45,
            "route_entropy"   : 3.9,
        },
        {
            "user_id"         : "u002",
            "req_count"       : 8,
            "avg_size"        : 600,
            "url_diversity"   : 4,
            "freq"            : 0.9,
            "session_duration": 400,
            "error_rate"      : 0.01,
            "route_entropy"   : 1.5,
        },
    ]

    test_routes = [
        ["/login", "/dashboard", "/profile"],
        ["/login", "/api/users", "/api/users", "/api/admin", "/export"],  # 可疑路径
        None,
    ]

    print("=" * 52)
    print("  行为异常检测 — 推断测试")
    print("=" * 52)

    for event, route in zip(test_events, test_routes):
        analyze(event, route_seq=route, verbose=True)