import warnings
import numpy as np
import pandas as pd
import joblib
from pathlib import Path
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
from typing import Optional


class BehaviorAnomalyDetector:
    """
    基于孤立森林的用户行为异常检测器。

    设计原则：
    - 训练阶段记录特征列名，推断阶段强制对齐，防止列顺序不一致引发的静默错误。
    - risk_score 使用 sigmoid 映射而非 min-max 归一化，
      避免单样本 / 极端样本时分母趋零导致分数失真。
    - save/load 对称，整个对象序列化为单文件，消除多文件版本不匹配风险。
    """

    # sigmoid 陡峭度：值越大，分数分布越向 0/1 两端集中
    _SIGMOID_SCALE = 3.0

    def __init__(self, contamination: float = 0.05, n_estimators: int = 100):
        """
        :param contamination: 预期异常比例，取值 (0, 0.5]，影响决策边界
        :param n_estimators:  树的数量，越多越稳定，建议 100-300
        """
        if not (0 < contamination <= 0.5):
            raise ValueError("contamination 必须在 (0, 0.5] 之间")

        self.contamination = contamination
        self.n_estimators = n_estimators

        self.model = IsolationForest(
            n_estimators=n_estimators,
            contamination=contamination,
            random_state=42,
            bootstrap=True,  # 增加随机性，提高鲁棒性
            n_jobs=-1,  # [优化] 并行训练，充分利用多核
        )
        self.scaler = StandardScaler()
        self.is_trained: bool = False
        self._feature_names: Optional[list] = None  # [新增] 记录训练时的特征列

    # ------------------------------------------------------------------
    # 内部工具
    # ------------------------------------------------------------------

    def _validate_and_align(self, feature_df: pd.DataFrame) -> pd.DataFrame:
        """
        对齐并校验特征列：
        - 只保留数值列
        - 推断时强制按训练顺序排列，列缺失则报错
        """
        numeric_df = feature_df.select_dtypes(include=[np.number])

        # 非数值列存在时给出明确警告，不再静默丢弃
        dropped = set(feature_df.columns) - set(numeric_df.columns)
        if dropped:
            warnings.warn(
                f"以下非数值列已被忽略，不参与模型计算: {sorted(dropped)}",
                UserWarning,
                stacklevel=3,
            )

        if self._feature_names is not None:
            missing = set(self._feature_names) - set(numeric_df.columns)
            if missing:
                raise ValueError(f"推断数据缺少训练时的特征列: {missing}")
            # 强制按训练时列顺序切片：
            # - DataFrame 传入时 sklearn 会按列名自动对齐，切片为显式保障
            # - ndarray 传入（无列名）时切片防止列错位，是真正的防护线
            numeric_df = numeric_df[self._feature_names]

        return numeric_df

    @staticmethod
    def _sigmoid_score(raw_scores: np.ndarray, scale: float = _SIGMOID_SCALE) -> np.ndarray:
        """
       用 sigmoid 替代 min-max 归一化。

        IsolationForest.decision_function 返回负值（越小越异常），
        经 sigmoid 映射后：
          - 接近 0 的正常分 → risk_score 接近 0
          - 负值异常分越大 → risk_score 越接近 1

        好处：不依赖批次内的 min/max，单样本也能得到可比较的绝对分数。
        """
        # 翻转符号：异常 → 高值；再 sigmoid 压缩到 [0,1]
        return 1.0 / (1.0 + np.exp(scale * raw_scores))

    # ------------------------------------------------------------------
    # 公开接口
    # ------------------------------------------------------------------

    def train(self, feature_df: pd.DataFrame) -> "BehaviorAnomalyDetector":
        """
        训练基准模型（仅用正常行为数据训练效果最佳）。

        :param feature_df: 特征 DataFrame，仅数值列参与训练
        :return: self，支持链式调用
        """
        if len(feature_df) < 10:
            warnings.warn("训练样本过少（<10），模型可靠性存疑", UserWarning)

        numeric_df = self._validate_and_align(feature_df)
        self._feature_names = numeric_df.columns.tolist()  # 记录特征顺序

        print(f"[训练] 样本数: {len(numeric_df)}，特征数: {len(self._feature_names)}")
        print(f"[训练] 特征列: {self._feature_names}")

        scaled = self.scaler.fit_transform(numeric_df)
        self.model.fit(scaled)
        self.is_trained = True
        print("[训练] 完成 ✓")
        return self

    def predict_risk(self, feature_df: pd.DataFrame) -> pd.DataFrame:
        """
        对新数据进行风险评分。

        :param feature_df: 特征 DataFrame（可含非数值列，会自动忽略并警告）
        :return: 原始 DataFrame + 两列：
                 - is_anomaly (0/1)
                 - risk_score (0~1, 越高越可疑)
        """
        if not self.is_trained:
            raise RuntimeError("模型尚未训练，请先调用 train()")

        numeric_df = self._validate_and_align(feature_df)
        scaled = self.scaler.transform(numeric_df)

        #  sigmoid 归一化，单样本/极端样本不再失真
        raw_scores = self.model.decision_function(scaled)
        risk_scores = self._sigmoid_score(raw_scores)

        predictions = self.model.predict(scaled)  # 1=正常, -1=异常

        result = feature_df.copy()
        result["is_anomaly"] = (predictions == -1).astype(int)
        result["risk_score"] = np.round(risk_scores, 6)
        return result

    def feature_importance_approx(
            self, feature_df: pd.DataFrame, n_repeats: int = 5
    ) -> pd.Series:
        """
        近似特征重要性（排列重要性）：
        逐一打乱每个特征列，观察 risk_score 均值变化幅度。
        幅度越大说明该特征对异常检测贡献越大。

        :param feature_df: 用于估计重要性的样本集（建议 50+ 条）
        :param n_repeats:  每个特征打乱的重复次数，取均值以降低随机性
        """
        if not self.is_trained:
            raise RuntimeError("模型尚未训练")

        baseline = self.predict_risk(feature_df)["risk_score"].mean()
        importances = {}

        for col in self._feature_names:
            deltas = []
            for _ in range(n_repeats):
                shuffled = feature_df.copy()
                shuffled[col] = shuffled[col].sample(frac=1).values
                score = self.predict_risk(shuffled)["risk_score"].mean()
                deltas.append(abs(score - baseline))
            importances[col] = float(np.mean(deltas))

        series = pd.Series(importances).sort_values(ascending=False)
        return series

    # ------------------------------------------------------------------
    # 持久化 —— 对称的 save / load
    # ------------------------------------------------------------------

    def save(self, path: str = "anomaly_detector.pkl") -> None:
        """
        将整个检测器（含 scaler、特征名）序列化为单文件，
        消除多文件版本不同步风险。
        """
        joblib.dump(self, path)
        print(f"[保存] 模型已保存至 {path}")

    @classmethod
    def load(cls, path: str = "anomaly_detector.pkl") -> "BehaviorAnomalyDetector":
        """
        [新增] 从单文件反序列化，与 save 严格对称。
        """
        obj = joblib.load(path)
        if not isinstance(obj, cls):
            raise TypeError(f"文件内容不是 {cls.__name__} 实例")
        print(f"[加载] 模型已从 {path} 加载 ✓")
        return obj

    # ------------------------------------------------------------------
    # 调试辅助
    # ------------------------------------------------------------------

    def __repr__(self) -> str:
        status = "已训练" if self.is_trained else "未训练"
        feats = self._feature_names if self._feature_names else "—"
        return (
            f"BehaviorAnomalyDetector("
            f"status={status}, "
            f"contamination={self.contamination}, "
            f"n_estimators={self.n_estimators}, "
            f"features={feats})"
        )


# ======================================================================
# 演示运行
# ======================================================================
if __name__ == "__main__":
    rng = np.random.default_rng(42)

    # 1. 构造模拟数据
    normal = rng.normal(loc=[10, 500, 5, 1], scale=[2, 50, 1, 0.2], size=(200, 4))
    columns = ["req_count", "avg_size", "url_diversity", "freq"]
    train_df = pd.DataFrame(normal, columns=columns)

    attack = pd.DataFrame(
        {
            "req_count": [500, 5, 8, 12],
            "avg_size": [10, 50000, 480, 520],
            "url_diversity": [50, 2, 5, 4],
            "freq": [20, 0.5, 1.1, 0.9],
        }
    )
    # 混入正常样本做对照
    test_df = pd.concat(
        [train_df.sample(10, random_state=1), attack], ignore_index=True
    )

    # 2. 训练
    detector = BehaviorAnomalyDetector(contamination=0.05, n_estimators=150)
    detector.train(train_df)
    print(detector)

    # 3. 批量预测
    results = detector.predict_risk(test_df)
    print("\n── 检测结果（按风险分数降序）──")
    print(results.sort_values("risk_score", ascending=False).head(8).to_string(index=False))

    # 4.  单样本预测
    print("\n── 单样本预测 ──")
    single = pd.DataFrame([[500, 10, 50, 20]], columns=columns)
    print(detector.predict_risk(single).to_string(index=False))

    normal_single = pd.DataFrame([[10, 500, 5, 1]], columns=columns)
    print(detector.predict_risk(normal_single).to_string(index=False))

    # 5.  含非数值列时给出 Warning 而非静默丢弃
    print("\n── 含非数值列（应有 UserWarning）──")
    test_with_meta = test_df.copy()
    test_with_meta["user_id"] = "u001"
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        r = detector.predict_risk(test_with_meta)
        if w:
            print(f"  ⚠️  {w[0].message}")
    print("  结果含 user_id 列:", "user_id" in r.columns)

    # 6.  列顺序不一致时报错
    print("\n── 列顺序错乱（应报错）──")
    wrong_order = test_df[["freq", "url_diversity", "avg_size", "req_count"]]
    try:
        detector.predict_risk(wrong_order)
    except Exception as e:
        print(f"  ✓ 正确拦截: {e}")

    # 7.  save / load 对称
    print("\n── save / load 验证 ──")
    detector.save("anomaly_detector.pkl")
    loaded = BehaviorAnomalyDetector.load("../anomaly_detector.pkl")
    r2 = loaded.predict_risk(single)
    print(f"  加载后单样本 risk_score: {r2['risk_score'].values[0]:.6f}")

    # 8. 特征重要性
    print("\n── 特征重要性（近似）──")
    importance = detector.feature_importance_approx(test_df, n_repeats=10)
    print(importance.to_string())