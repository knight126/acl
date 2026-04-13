"""
train.py — 模型训练模块

支持两种训练模式：
  1. 全局基线模型：用所有历史数据训练，捕获整体正常分布
  2. 用户级个性化模型：按 user_id 分组，学习每个用户自己的行为基线
     （样本不足时自动退回全局模型）

特征说明：
  - req_count      : 单位时间请求次数
  - avg_size       : 平均请求体大小（字节）
  - url_diversity  : 访问不同 URL 的数量
  - freq           : 平均请求频率（次/秒）
  - session_duration: 会话时长（秒）
  - error_rate     : HTTP 4xx/5xx 比例
  - route_entropy  : 路由访问熵（越高越分散）
"""

import warnings
import numpy as np
import pandas as pd
import joblib
from pathlib import Path
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
from typing import Optional

# ── 常量 ──────────────────────────────────────────────────────────────
MODEL_DIR = Path("models")
GLOBAL_MODEL_PATH = MODEL_DIR / "global_detector.pkl"
USER_MODEL_DIR = MODEL_DIR / "users"

FEATURE_COLS = [
    "req_count",
    "avg_size",
    "url_diversity",
    "freq",
    "session_duration",
    "error_rate",
    "route_entropy",
]

MIN_USER_SAMPLES = 20   # 用户样本数低于此值时，退回全局模型
SIGMOID_SCALE    = 3.0


# ── 核心检测器 ────────────────────────────────────────────────────────
class BehaviorAnomalyDetector:
    """孤立森林异常检测器（可序列化为单文件）。"""

    def __init__(self, contamination: float = 0.05, n_estimators: int = 150):
        if not (0 < contamination <= 0.5):
            raise ValueError("contamination 必须在 (0, 0.5] 之间")
        self.contamination = contamination
        self.n_estimators  = n_estimators
        self.model         = IsolationForest(
            n_estimators=n_estimators,
            contamination=contamination,
            random_state=42,
            bootstrap=True,
            n_jobs=-1,
        )
        self.scaler        = StandardScaler()
        self.is_trained    = False
        self._feature_names: Optional[list] = None

    # ── 内部 ──────────────────────────────────────────────────────────
    def _validate_and_align(self, df: pd.DataFrame) -> pd.DataFrame:
        num_df  = df.select_dtypes(include=[np.number])
        dropped = set(df.columns) - set(num_df.columns)
        if dropped:
            warnings.warn(f"非数值列已忽略: {sorted(dropped)}", UserWarning, stacklevel=3)
        if self._feature_names is not None:
            missing = set(self._feature_names) - set(num_df.columns)
            if missing:
                raise ValueError(f"推断数据缺少训练特征列: {missing}")
            num_df = num_df[self._feature_names]
        return num_df

    @staticmethod
    def _sigmoid(raw: np.ndarray, scale: float = SIGMOID_SCALE) -> np.ndarray:
        """decision_function 负值越小越异常 → sigmoid 映射到 [0,1]，越高越可疑。"""
        return 1.0 / (1.0 + np.exp(scale * raw))

    # ── 公开接口 ──────────────────────────────────────────────────────
    def train(self, feature_df: pd.DataFrame) -> "BehaviorAnomalyDetector":
        if len(feature_df) < 10:
            warnings.warn("训练样本过少（<10），模型可靠性存疑", UserWarning)
        num_df = self._validate_and_align(feature_df)
        self._feature_names = num_df.columns.tolist()
        scaled = self.scaler.fit_transform(num_df)
        self.model.fit(scaled)
        self.is_trained = True
        return self

    def predict_risk(self, feature_df: pd.DataFrame) -> pd.DataFrame:
        if not self.is_trained:
            raise RuntimeError("模型尚未训练，请先调用 train()")
        num_df      = self._validate_and_align(feature_df)
        scaled      = self.scaler.transform(num_df)
        raw_scores  = self.model.decision_function(scaled)
        risk_scores = self._sigmoid(raw_scores)
        predictions = self.model.predict(scaled)          # 1=正常, -1=异常
        result = feature_df.copy()
        result["is_anomaly"] = (predictions == -1).astype(int)
        result["risk_score"] = np.round(risk_scores, 6)
        return result

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, str(path))

    @classmethod
    def load(cls, path: str | Path) -> "BehaviorAnomalyDetector":
        obj = joblib.load(str(path))
        if not isinstance(obj, cls):
            raise TypeError(f"文件不是 {cls.__name__} 实例")
        return obj

    def __repr__(self) -> str:
        status = "已训练" if self.is_trained else "未训练"
        return (f"BehaviorAnomalyDetector(status={status}, "
                f"contamination={self.contamination}, features={self._feature_names})")


# ── 路由轨迹分析 ──────────────────────────────────────────────────────
def compute_route_entropy(route_seq: list[str]) -> float:
    """
    计算访问路由序列的 Shannon 熵。
    熵越高 → 访问越分散（可能正常探索，也可能扫描攻击）。
    熵越低 → 访问高度集中（可能正常重复，也可能定向爆破）。
    结合其他特征综合判断。
    """
    if not route_seq:
        return 0.0
    routes, counts = np.unique(route_seq, return_counts=True)
    probs = counts / counts.sum()
    return float(-np.sum(probs * np.log2(probs + 1e-12)))


def compute_transition_anomaly(route_seq: list[str],
                               normal_transitions: dict[tuple, float]) -> float:
    """
    计算路由转移异常分：
    对比当前会话的路由跳转与历史正常转移概率矩阵。
    返回 [0,1] 分数，越高表示路径越异常。

    :param route_seq: 当前会话路由列表，如 ['/login', '/dashboard', '/api/data']
    :param normal_transitions: 历史正常转移概率 {('A','B'): prob, ...}
    """
    if len(route_seq) < 2 or not normal_transitions:
        return 0.0
    penalties = []
    for a, b in zip(route_seq[:-1], route_seq[1:]):
        prob = normal_transitions.get((a, b), 0.0)
        penalties.append(1.0 - prob)  # 未见过的跳转惩罚最大
    return float(np.mean(penalties))


def build_transition_matrix(sessions: list[list[str]]) -> dict[tuple, float]:
    """
    从历史会话路由序列构建转移概率矩阵。

    :param sessions: 每个元素是一次会话的路由列表
    :return: {('A','B'): 条件概率 P(B|A), ...}
    """
    counts: dict[tuple, int] = {}
    totals: dict[str, int]   = {}
    for seq in sessions:
        for a, b in zip(seq[:-1], seq[1:]):
            counts[(a, b)]   = counts.get((a, b), 0) + 1
            totals[a]        = totals.get(a, 0) + 1
    return {
        pair: cnt / totals[pair[0]]
        for pair, cnt in counts.items()
    }


# ── 训练入口 ──────────────────────────────────────────────────────────
def train_all(history_df: pd.DataFrame,
              contamination: float = 0.05,
              n_estimators: int    = 150,
              verbose: bool        = True) -> dict:
    """
    训练全局模型 + 各用户个性化模型。

    :param history_df: 历史数据，必须含 FEATURE_COLS + 'user_id' 列
    :return: {
        'global': BehaviorAnomalyDetector,
        'users' : {user_id: BehaviorAnomalyDetector},
        'transition_matrix': {user_id: {(route_a, route_b): prob}}
    }
    """
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    USER_MODEL_DIR.mkdir(parents=True, exist_ok=True)

    # ── 1. 全局模型 ───────────────────────────────────────────────────
    if verbose:
        print(f"[训练] 全局模型  样本数={len(history_df)}")
    global_detector = BehaviorAnomalyDetector(contamination, n_estimators)
    global_detector.train(history_df[FEATURE_COLS])
    global_detector.save(GLOBAL_MODEL_PATH)
    if verbose:
        print(f"  ✓ 已保存 → {GLOBAL_MODEL_PATH}")

    # ── 2. 用户级模型 ─────────────────────────────────────────────────
    user_detectors: dict[str, BehaviorAnomalyDetector] = {}
    if "user_id" in history_df.columns:
        groups = history_df.groupby("user_id")
        for uid, grp in groups:
            if len(grp) < MIN_USER_SAMPLES:
                if verbose:
                    print(f"  [用户 {uid}] 样本不足({len(grp)}<{MIN_USER_SAMPLES})，退回全局模型")
                continue
            det = BehaviorAnomalyDetector(contamination, n_estimators)
            det.train(grp[FEATURE_COLS])
            save_path = USER_MODEL_DIR / f"{uid}.pkl"
            det.save(save_path)
            user_detectors[uid] = det
            if verbose:
                print(f"  [用户 {uid}] ✓  样本={len(grp)}  → {save_path}")

    # ── 3. 路由转移矩阵 ───────────────────────────────────────────────
    transition_matrices: dict[str, dict] = {}
    if "route_seq" in history_df.columns and "user_id" in history_df.columns:
        for uid, grp in history_df.groupby("user_id"):
            sessions = [
                r.split("→") for r in grp["route_seq"].dropna()
                if isinstance(r, str) and "→" in r
            ]
            if sessions:
                transition_matrices[uid] = build_transition_matrix(sessions)
        if verbose:
            print(f"[训练] 路由转移矩阵  用户数={len(transition_matrices)}")

    # 持久化转移矩阵
    joblib.dump(transition_matrices, MODEL_DIR / "transition_matrices.pkl")

    if verbose:
        print("\n[训练] 全部完成 ✓")

    return {
        "global"            : global_detector,
        "users"             : user_detectors,
        "transition_matrix" : transition_matrices,
    }


if __name__ == "__main__":
    # 快速自测（正常不会从这里调用，由 main.py 统一驱动）
    from main import load_history_db
    history = load_history_db()
    train_all(history, verbose=True)