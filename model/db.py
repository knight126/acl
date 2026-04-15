"""
db.py — 数据库连接与读写模块

负责所有与 MySQL 的交互：
  - 读取历史数据用于训练
  - 读取新事件用于推断
  - 推断完成后把结果写回数据库

修改 DB_URL 中的密码后即可使用。
"""

import pandas as pd
from sqlalchemy import create_engine, text

# ── 连接配置 ──────────────────────────────────────────────────────────
DB_HOST = "localhost"
DB_PORT = 3306
DB_NAME = "behavior_db"
DB_USER = "behavior_user"
DB_PASS = "123456"       # ← 改成你自己的密码

DB_URL = f"mysql+pymysql://{DB_USER}:{DB_PASS}@{DB_HOST}:{DB_PORT}/{DB_NAME}"

# 创建全局引擎（连接池，整个程序共用一个）
engine = create_engine(
    DB_URL,
    pool_pre_ping=True,     # 每次使用前检查连接是否还活着
    pool_recycle=3600,      # 超过 1 小时的连接自动重建，防止 MySQL 断开
)


# ── 读取函数 ──────────────────────────────────────────────────────────

def load_history_db() -> pd.DataFrame:
    """
    从 user_events_history 读取历史正常行为数据（用于训练）。
    只读取 label='normal' 的记录。
    """
    query = """
        SELECT
            user_id,
            req_count,
            avg_size,
            url_diversity,
            freq,
            session_duration,
            error_rate,
            route_entropy,
            route_seq
        FROM user_events_history
        WHERE label = 'normal'
        ORDER BY created_at ASC
    """
    with engine.connect() as conn:
        df = pd.read_sql(text(query), conn)

    print(f"[数据库] 历史数据加载完成  总样本={len(df)}")
    if not df.empty:
        print(f"  用户分布: {df['user_id'].value_counts().to_dict()}")
    else:
        print("  ⚠️  历史表为空，请先插入训练数据")

    return df


def load_new_events_db() -> tuple[pd.DataFrame, list]:
    """
    从 user_events_new 读取尚未处理的新事件（used=0）。

    返回：
        events_df  : DataFrame，含特征列 + user_id + id
        route_seqs : 与 events_df 等长的列表，每项是路由列表或 None
    """
    query = """
        SELECT
            id,
            user_id,
            req_count,
            avg_size,
            url_diversity,
            freq,
            session_duration,
            error_rate,
            route_entropy,
            route_seq
        FROM user_events_new
        WHERE processed = 0
        ORDER BY created_at ASC
    """
    with engine.connect() as conn:
        df = pd.read_sql(text(query), conn)

    if df.empty:
        print("[数据库] 没有待处理的新事件")
        return df, []

    # 把 route_seq 字符串（如 "/login→/dashboard→/api"）拆成列表
    route_seqs = [
        r.split("→") if isinstance(r, str) and "→" in r else None
        for r in df["route_seq"]
    ]

    print(f"[数据库] 新事件加载完成  条数={len(df)}")
    return df, route_seqs


# ── 写回函数 ──────────────────────────────────────────────────────────

def mark_processed(ids: list, scores: list, levels: list) -> None:
    """
    推断完成后，把评分结果写回 user_events_new。

    :param ids    : 事件 id 列表
    :param scores : 对应的 suspicious_score 列表
    :param levels : 对应的 risk_level 字符串列表
    """
    if not ids:
        return

    update_sql = text("""
        UPDATE user_events_new
        SET processed = 1,
            suspicious_score = :score,
            risk_level = :level
        WHERE id = :id
    """)

    with engine.begin() as conn:   # begin() 自动提交或回滚
        for id_, score, level in zip(ids, scores, levels):
            # risk_level 字段只有 16 字符，截掉 emoji 后缀再存
            level_clean = level.split()[0] if level else "UNKNOWN"
            conn.execute(update_sql, {"score": score, "level": level_clean, "id": id_})

    print(f"[数据库] 已写回 {len(ids)} 条推断结果 ✓")


def insert_history(records: list[dict]) -> None:
    """
    向历史表插入新的正常行为记录（可用于持续更新训练集）。

    :param records: 字典列表，key 对应表字段名
    """
    if not records:
        return

    insert_sql = text("""
        INSERT INTO user_events_history
            (user_id, req_count, avg_size, url_diversity, freq,
             session_duration, error_rate, route_entropy, route_seq, label)
        VALUES
            (:user_id, :req_count, :avg_size, :url_diversity, :freq,
             :session_duration, :error_rate, :route_entropy, :route_seq, :label)
    """)

    with engine.begin() as conn:
        conn.execute(insert_sql, records)

    print(f"[数据库] 已插入 {len(records)} 条历史记录 ✓")


def insert_new_event(record: dict) -> None:
    """
    向新事件表插入单条待检测事件。

    :param record: 字典，key 对应表字段名（不含 id / processed / score / level）
    """
    insert_sql = text("""
        INSERT INTO user_events_new
            (user_id, req_count, avg_size, url_diversity, freq,
             session_duration, error_rate, route_entropy, route_seq)
        VALUES
            (:user_id, :req_count, :avg_size, :url_diversity, :freq,
             :session_duration, :error_rate, :route_entropy, :route_seq)
    """)

    with engine.begin() as conn:
        conn.execute(insert_sql, record)

    print(f"[数据库] 已插入新事件  user_id={record.get('user_id')} ✓")


# ── 连接测试 ──────────────────────────────────────────────────────────

def test_connection() -> bool:
    """测试数据库连接是否正常，返回 True/False。"""
    try:
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
        print("[数据库] 连接正常 ✓")
        return True
    except Exception as e:
        print(f"[数据库] 连接失败 ✗  {e}")
        return False


if __name__ == "__main__":
    test_connection()