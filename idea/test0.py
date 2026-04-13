import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
# 假设我们使用 HuggingFace 的 sentence-transformers，这是目前做语义匹配最常用的轻量化库
from sentence_transformers import SentenceTransformer

# 1. 加载预训练的 Embedding 模型
# 在实际工程中，这可以替换为 Qwen, BERT 或 OpenAI 的 text-embedding-3 模型
model = SentenceTransformer('all-MiniLM-L6-v2')

# 2. 定义授权白名单策略（策略向量化）
white_list_policies = [
    "允许研发部在工作时间内通过内网访问数据库服务器",
    "系统管理员拥有在紧急情况下对生产环境进行配置修改的权限",
    "财务专员可以查阅当季的电子发票和报销记录"
]
# 将白名单中的策略转化为向量
policy_embeddings = model.encode(white_list_policies)
def check_access_permission(user_request, threshold=0.85):
    """
    语义判定函数
    :param user_request: 用户当前的访问行为描述
    :param threshold: 相似度阈值（通常设定在 0.8 以上）
    """
    # 3. 将当前请求向量化
    request_embedding = model.encode([user_request])
    # 4. 计算请求向量与所有白名单策略向量的余弦相似度
    # cosine_similarity 返回的是一个矩阵，取最大值
    similarities = cosine_similarity(request_embedding, policy_embeddings)
    max_similarity = np.max(similarities)

    print(f"当前请求: '{user_request}'")
    print(f"最大语义相似度: {max_similarity:.4f}")

    if max_similarity >= threshold:
        return "✅ 匹配白名单：准予访问"
    else:
        return "❌ 无匹配策略：触发零信任拦截/需二次认证"


# --- 测试场景 ---
# 场景 A: 语义高度相近（即便用词不同）
print(check_access_permission("开发人员正在通过内部网络连接 SQL Server"))

# 场景 B: 语义不相关（潜在攻击或越权）
print(check_access_permission("尝试从外部 IP 扫描生产环境端口"))