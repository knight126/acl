"""
main.py — 系统入口（已接入 MySQL）

流程：
  1. 测试数据库连接
  2. load_history_db()    → 从 user_events_history 读取历史数据
  3. train_all()          → 训练全局 + 用户级模型 + 路由转移矩阵
  4. load_new_events_db() → 从 user_events_new 读取待处理事件
  5. analyze_batch()      → 推断评分
  6. mark_processed()     → 把评分结果写回数据库
"""

import sys
import pandas as pd

from db    import test_connection, load_history_db, load_new_events_db, mark_processed
from train import train_all, FEATURE_COLS
from test  import analyze_batch, reload_models


def main(retrain: bool = True):
    print("=" * 60)
    print("  用户行为异常检测系统")
    print("=" * 60)

    # ── Step 1: 测试数据库连接 ───────────────────────────────────────
    if not test_connection():
        print("无法连接数据库，请检查 db.py 中的连接配置后重试。")
        sys.exit(1)

    # ── Step 2: 加载历史数据 ─────────────────────────────────────────
    history_df = load_history_db()

    if history_df.empty:
        print("\n历史表为空，无法训练模型。")
        print("请先向 user_events_history 插入正常行为数据，或运行 seed.py 写入示例数据。")
        sys.exit(0)

    # ── Step 3: 训练 ─────────────────────────────────────────────────
    if retrain:
        print("\n[主流程] 开始训练...")
        train_all(history_df, contamination=0.05, n_estimators=150, verbose=True)
        reload_models()
    else:
        print("\n[主流程] 跳过训练，使用已有模型")

    # ── Step 4: 加载新事件 ───────────────────────────────────────────
    new_events, route_seqs = load_new_events_db()

    if new_events.empty:
        print("\n没有待处理的新事件，流程结束。")
        return

    # ── Step 5: 批量推断 ─────────────────────────────────────────────
    print("\n[主流程] 开始推断分析...\n")

    event_ids = new_events["id"].tolist()
    events_df = new_events.drop(columns=["id"])

    results = analyze_batch(events_df, route_seqs=route_seqs, verbose=True)

    # ── Step 6: 写回数据库 ───────────────────────────────────────────
    mark_processed(
        ids    = event_ids,
        scores = results["suspicious_score"].tolist(),
        levels = results["risk_level"].tolist(),
    )

    # ── Step 7: 汇总报告 ─────────────────────────────────────────────
    summary_cols = ["user_id", "suspicious_score", "risk_level",
                    "global_score", "personal_score", "route_score", "is_anomaly"]
    print("\n" + "=" * 60)
    print("  汇总报告（按可疑分降序）")
    print("=" * 60)
    summary = results[summary_cols].sort_values("suspicious_score", ascending=False)
    print(summary.to_string(index=False))

    # ── Step 8: 高风险告警 ───────────────────────────────────────────
    high_risk = results[results["is_anomaly"] == 1]
    if not high_risk.empty:
        print(f"\n🚨  检测到 {len(high_risk)} 条高风险事件！")
        print(high_risk[["user_id", "suspicious_score", "risk_level"]].to_string(index=False))
        # TODO: 接入告警系统（邮件 / Slack / 写日志）
    else:
        print("\n✅  未检测到高风险事件")

    return results


if __name__ == "__main__":
    retrain = "--no-retrain" not in sys.argv
    main(retrain=retrain)