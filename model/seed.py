"""
seed.py — 示例数据写入脚本

第一次使用时运行此脚本，向数据库写入：
  - 212 条历史正常行为（用于训练）
  - 6 条待检测新事件（含正常和异常）

之后可以删除或不再使用此文件，改由真实业务数据填充。

运行方式：
    python seed.py
"""

import numpy as np
from db import insert_history, insert_new_event, test_connection

def seed_history():
    """生成并插入历史正常行为数据。"""
    rng = np.random.default_rng(42)
    records = []

    def c(val, lo, hi):
        """把标量裁剪到 [lo, hi]，兼容 float 和 int。"""
        return max(lo, min(hi, val))

    # u001：低请求量，集中路由
    for _ in range(120):
        routes = rng.choice(
            ["/login", "/dashboard", "/profile", "/settings", "/api/data"],
            size=rng.integers(2, 5)
        )
        records.append({
            "user_id"         : "u001",
            "req_count"       : int(c(rng.normal(10, 2), 1, 30)),
            "avg_size"        : float(c(rng.normal(500, 60), 100, 1500)),
            "url_diversity"   : int(c(rng.normal(5, 1.5), 1, 15)),
            "freq"            : float(c(rng.normal(1.0, 0.2), 0.1, 3)),
            "session_duration": float(c(rng.normal(300, 60), 30, 900)),
            "error_rate"      : float(rng.beta(1, 20)),
            "route_entropy"   : float(c(rng.normal(1.8, 0.3), 0, 4)),
            "route_seq"       : "→".join(routes),
            "label"           : "normal",
        })

    # u002：稍高流量，API 为主
    for _ in range(80):
        routes = rng.choice(
            ["/api/list", "/api/detail", "/api/update", "/api/create", "/dashboard"],
            size=rng.integers(3, 6)
        )
        records.append({
            "user_id"         : "u002",
            "req_count"       : int(c(rng.normal(25, 5), 5, 60)),
            "avg_size"        : float(c(rng.normal(800, 100), 200, 2000)),
            "url_diversity"   : int(c(rng.normal(8, 2), 2, 20)),
            "freq"            : float(c(rng.normal(2.0, 0.4), 0.5, 5)),
            "session_duration": float(c(rng.normal(600, 120), 60, 1800)),
            "error_rate"      : float(rng.beta(1, 30)),
            "route_entropy"   : float(c(rng.normal(2.2, 0.3), 0, 4)),
            "route_seq"       : "→".join(routes),
            "label"           : "normal",
        })

    # u003：样本偏少
    for _ in range(12):
        routes = rng.choice(["/login", "/home", "/logout"], size=2)
        records.append({
            "user_id"         : "u003",
            "req_count"       : int(c(rng.normal(8, 2), 1, 20)),
            "avg_size"        : float(c(rng.normal(450, 50), 100, 1000)),
            "url_diversity"   : int(c(rng.normal(4, 1), 1, 10)),
            "freq"            : float(c(rng.normal(0.8, 0.2), 0.1, 2)),
            "session_duration": float(c(rng.normal(250, 50), 30, 600)),
            "error_rate"      : float(rng.beta(1, 20)),
            "route_entropy"   : float(c(rng.normal(1.5, 0.3), 0, 4)),
            "route_seq"       : "→".join(routes),
            "label"           : "normal",
        })

    insert_history(records)
    print(f"  历史数据写入完成，共 {len(records)} 条")


def seed_new_events():
    """写入 6 条待检测事件（含正常与异常）。"""
    events = [
        # 正常
        {
            "user_id": "u001", "req_count": 11, "avg_size": 495.0,
            "url_diversity": 5, "freq": 1.05, "session_duration": 310.0,
            "error_rate": 0.01, "route_entropy": 1.75,
            "route_seq": "/login→/dashboard→/profile",
        },
        {
            "user_id": "u002", "req_count": 27, "avg_size": 820.0,
            "url_diversity": 9, "freq": 2.1, "session_duration": 580.0,
            "error_rate": 0.02, "route_entropy": 2.25,
            "route_seq": "/api/list→/api/detail→/api/update",
        },
        # 高频扫描异常
        {
            "user_id": "u001", "req_count": 520, "avg_size": 12.0,
            "url_diversity": 60, "freq": 22.0, "session_duration": 45.0,
            "error_rate": 0.50, "route_entropy": 3.95,
            "route_seq": "/login→/api/users→/api/admin→/api/admin→/export",
        },
        # 行为突变
        {
            "user_id": "u001", "req_count": 80, "avg_size": 900.0,
            "url_diversity": 25, "freq": 5.5, "session_duration": 700.0,
            "error_rate": 0.08, "route_entropy": 3.1,
            "route_seq": "/login→/api/secret→/admin/config",
        },
        # 样本少用户
        {
            "user_id": "u003", "req_count": 9, "avg_size": 440.0,
            "url_diversity": 4, "freq": 0.85, "session_duration": 260.0,
            "error_rate": 0.02, "route_entropy": 1.4,
            "route_seq": "/login→/home",
        },
        # 可疑路径
        {
            "user_id": "u002", "req_count": 22, "avg_size": 780.0,
            "url_diversity": 7, "freq": 1.9, "session_duration": 560.0,
            "error_rate": 0.03, "route_entropy": 2.0,
            "route_seq": "/login→/api/list→/api/admin→/admin/delete→/logout",
        },
    ]

    for event in events:
        insert_new_event(event)
    print(f"  新事件写入完成，共 {len(events)} 条")


if __name__ == "__main__":
    print("=" * 50)
    print("  seed.py — 写入示例数据")
    print("=" * 50)

    if not test_connection():
        print("数据库连接失败，请检查 db.py 配置")
        exit(1)

    print("\n[1/2] 写入历史训练数据...")
    seed_history()

    print("\n[2/2] 写入待检测新事件...")
    seed_new_events()

    print("\n✅  全部完成，现在可以运行 main.py")