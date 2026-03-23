import os
import uuid

from langchain.agents import create_agent
from pydantic import BaseModel, Field
from typing import List, Optional, Dict, Any, Union
from datetime import datetime
import chromadb
from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction
from chromadb.api.models.Collection import Collection
from langchain.tools import tool

from smartHome.m_agent.agent.langchain_middleware import log_response, log_before, log_before_agent, log_after_agent, \
    AgentContext
from smartHome.m_agent.common.get_llm import get_llm



def get_short_uuid_by_cut(length: int = 12) -> str:
    """
    截取uuid的hex值生成短字符串
    :param length: 要生成的短字符串长度（建议4-16位，过长失去缩短意义，过短易冲突）
    :return: 简短字符串（十六进制，0-9a-f）
    """
    if not (4 <= length <= 32):
        raise ValueError("长度建议在4-32之间")
    full_hex = uuid.uuid4().hex
    return full_hex[:length]  # 截取前length位（也可截取后length位：full_hex[-length:]）
# 1. 数据模型（保持不变）
class TextWithMeta(BaseModel):
    """单条文本的数据模型（含内容、多标签、元信息）"""
    text_id: str = Field(default_factory=lambda: get_short_uuid_by_cut(12),description="文本唯一标识（方便后续更新/删除）")
    # content: str  # 核心文本内容（用于生成向量）
    # 方案1：必填字符串，默认空字符串（推荐）
    content: str = Field(default="", description="文本内容，非空字符串")

    # 标签，表示这个content是什么类型的信息
    states: bool=False
    capabilities: bool=False
    usage_habits: bool=False
    supplementary_info: bool=False
    device_id:str
    device_name:str

    # 修正1：create_time 用Field设置实时默认值（lambda确保实例化时实时计算）
    create_time: datetime = Field(default_factory=lambda: datetime.now(), description="创建时间")
    update_time: datetime = Field(default_factory=lambda: datetime.now(), description="更新时间")  # 更新时间（元信息，可选）
    source:  Optional[str] = None
    other_meta: Optional[dict] = None  # 其他自定义元信息（如作者、来源等）

class VectorDB():
    def __init__(self):
        # import os
        #
        # os.environ["CHROMA_LOG_LEVEL"] = "DEBUG"  # 开启 DEBUG 级别日志
        # os.environ["CHROMA_VERBOSE"] = "1"

        from smartHome.m_agent.common.global_config import GLOBALCONFIG
        self.devicesDbName="devicesInfo"
        # 初始化文本嵌入函数（保持不变）
        self.embedding_func = SentenceTransformerEmbeddingFunction(
            model_name="all-MiniLM-L6-v2"  # 轻量高效，支持中英文
        )
        # 初始化Chroma向量数据库（保持不变，支持持久化）
        current_dir = os.path.dirname(os.path.abspath(__file__))
        db_dir=f"{GLOBALCONFIG.provider}_{GLOBALCONFIG.model}_chroma_text_db"
        file_path = os.path.join(current_dir, db_dir)
        self.client = chromadb.PersistentClient(path=file_path)
        # 定义极小值，避免除零错误（保证d>0）
        self.epsilon = 1e-6
        # 定义默认距离（无匹配/空集合时使用，代表低匹配度）
        self.default_distance = 1.0

    def get_or_create_collection(self, collection_name: str) -> Collection:
        """

        """
        return self.client.get_or_create_collection(
            name=collection_name,
            embedding_function=self.embedding_func,
            metadata={
                "description": "存储设备信息"
            }
        )

    def add_text_to_vector_db(self,text_data: TextWithMeta, collection_name: str):
        """将单条文本（含标签、元信息）存入向量数据库，tags列表拆分为独立字段"""
        # 1. 处理自定义元信息，避免内部包含None值
        other_meta = text_data.other_meta or {}
        cleaned_other_meta = {k: v if v is not None else "N/A" for k, v in other_meta.items()}

        # 2. 初始化元数据字典（补充source字段，统一占位符为N/A）
        metadata = {
            "create_time": (text_data.create_time or datetime.now()).isoformat(),
            "update_time": text_data.update_time.isoformat() if text_data.update_time else "N/A",
            "source": text_data.source or "N/A",  # 处理新增source字段，None转为N/A
            "states": text_data.states,
            "capabilities": text_data.capabilities,
            "usage_habits": text_data.usage_habits,
            "supplementary_info": text_data.supplementary_info,
            "device_id": text_data.device_id,
            "device_name": text_data.device_name,
            **cleaned_other_meta
        }

        #参数合法性校验
        if not isinstance(collection_name, str) or len(collection_name.strip()) == 0:
            raise ValueError("集合名称（collection_name）不能为空且必须为字符串")

        collection = self.get_or_create_collection(collection_name=collection_name)
        # 入库操作
        collection.add(
            ids=[text_data.text_id],
            documents=[text_data.content],
            metadatas=[metadata]
        )
        print(f"✅ 文本「{text_data.text_id}」已成功存入向量数据库")

    def retrieve_similar_content(
            self,
            collection_name: str,
            old_content: str,
            topk: int = 5,
            # 新增多标签检索参数，支持布尔型标签和字符串型标签
            states: Optional[bool] = None,
            capabilities: Optional[bool] = None,
            usage_habits: Optional[bool] = None,
            supplementary_info: Optional[bool] = None,
            device_id: Optional[str] = None,
            device_name: Optional[str] = None
    ) -> List[Dict]:
        """
        从指定集合中检索与old_content最相似的TopK条内容，支持多元数据标签组合检索
        :param collection_name: 目标集合名称
        :param old_content: 待匹配的原始文本内容
        :param topk: 要返回的最相似结果条数，默认5
        :param states: 筛选states标签为指定布尔值的文档（None表示不筛选）
        :param capabilities: 筛选capabilities标签为指定布尔值的文档（None表示不筛选）
        :param usage_habits: 筛选usage_habits标签为指定布尔值的文档（None表示不筛选）
        :param supplementary_info: 筛选supplementary_info标签为指定布尔值的文档（None表示不筛选）
        :param device_id: 筛选device_id标签完全匹配的文档（None表示不筛选）
        :param device_name: 筛选device_name标签完全匹配的文档（None表示不筛选）
        :return: 格式化的相似结果列表，每个元素包含id、content、distance、metadata
        """
        # 步骤1：输入参数校验（保留原有逻辑）
        if not isinstance(collection_name, str) or len(collection_name.strip()) == 0:
            raise ValueError("集合名称（collection_name）不能为空且必须为字符串")
        # if not isinstance(old_content, str) or len(old_content.strip()) == 0:
        #     raise ValueError("待匹配文本（old_content）不能为空且必须为字符串")
        if not isinstance(topk, int) or topk <= 0:
            raise ValueError("TopK（topk）必须为正整数")

        # 步骤2：构建多标签组合过滤条件（核心修复）
        filter_conditions = []  # 存储单个过滤条件的列表

        # 处理布尔型标签（states/capabilities等）
        bool_tags = [
            ("states", states),
            ("capabilities", capabilities),
            ("usage_habits", usage_habits),
            ("supplementary_info", supplementary_info)
        ]
        for tag_name, tag_value in bool_tags:
            if tag_value is not None:
                if not isinstance(tag_value, bool):
                    raise ValueError(f"标签{tag_name}必须为布尔值（True/False）或None")
                filter_conditions.append({tag_name: {"$eq": tag_value}})

        # 处理字符串型标签（device_id/device_name）
        str_tags = [
            ("device_id", device_id),
            ("device_name", device_name)
        ]
        for tag_name, tag_value in str_tags:
            if tag_value is not None:
                if not isinstance(tag_value, str) or len(tag_value.strip()) == 0:
                    raise ValueError(f"标签{tag_name}必须为非空字符串或None")
                filter_conditions.append({tag_name: {"$eq": tag_value.strip()}})

        # 构建最终的where过滤条件（核心修复）
        where_filter = None
        if len(filter_conditions) == 1:
            # 单条件：直接使用该条件
            where_filter = filter_conditions[0]
        elif len(filter_conditions) > 1:
            # 多条件：用 $and 包裹（表示同时满足所有条件）
            where_filter = {"$and": filter_conditions}
        # 无条件：where_filter为None（检索全部）

        # 步骤3：获取目标集合（保留原有逻辑）
        target_collection = self.get_or_create_collection(collection_name=collection_name)

        # 步骤4：判断集合是否有文档（保留原有逻辑）
        if target_collection.count() == 0:
            print(f"提示：集合「{collection_name}」中无任何文档，无法进行相似性检索")
            return []

        # 步骤5：执行相似性检索（使用修复后的where_filter）
        try:
            retrieve_result = target_collection.query(
                query_texts=[old_content.strip()],
                where=where_filter,  # 修复后的过滤条件
                n_results=topk,
                include=["documents", "distances", "metadatas"]
            )
        except Exception as e:
            raise RuntimeError(f"相似性检索失败：{str(e)}") from e

        # 步骤6：格式化检索结果（保留原有逻辑）
        formatted_results = []
        ids = retrieve_result.get("ids", [[]])[0]
        documents = retrieve_result.get("documents", [[]])[0]
        distances = retrieve_result.get("distances", [[]])[0]
        metadatas = retrieve_result.get("metadatas", [[]])[0]

        for doc_id, content, distance, meta in zip(ids, documents, distances, metadatas):
            safe_distance = max(distance, self.epsilon) if distance is not None else self.default_distance
            safe_meta = meta if isinstance(meta, dict) else {}

            formatted_results.append({
                "doc_id": doc_id,
                "content": content,
                "distance": safe_distance,
                "metadata": safe_meta
            })

        return formatted_results

    def update_document_content(self,
                                collection_name: str,
                                doc_id: str,
                                new_content: str) -> str:
        """
        更新指定集合中指定doc_id的文档内容为new_content（自动重新生成向量）
        :param collection_name: 目标集合名称（设备ID）
        :param doc_id: 待更新文档的唯一ID
        :param new_content: 文档的新内容（替换原有内容）
        :return: 更新结果说明
        """
        # 步骤1：输入参数合法性校验
        if not isinstance(collection_name, str) or len(collection_name.strip()) == 0:
            raise ValueError("集合名称（collection_name）不能为空且必须为字符串")
        if not isinstance(doc_id, str) or len(doc_id.strip()) == 0:
            raise ValueError("文档ID（doc_id）不能为空且必须为字符串")
        if not isinstance(new_content, str) or len(new_content.strip()) == 0:
            raise ValueError("新文档内容（new_content）不能为空且必须为字符串")

        # 步骤2：获取目标集合（复用已有方法）
        target_collection = self.get_or_create_collection(collection_name=collection_name)

        # 步骤3：校验集合是否有文档，无文档直接返回失败结果
        if target_collection.count() == 0:
            return f"更新失败：集合「{collection_name}」中无任何文档，不存在文档「{doc_id}」"
        # 步骤4：校验待更新文档（doc_id）是否存在【核心修复部分】
        try:
            # 修复点1：去掉include=["ids"]，改为合法的include（或不指定include，默认返回ids+其他必要字段）
            # 仅传入ids=[doc_id.strip()]，查询指定文档，include传入["documents"]（合法字段，仅为验证存在性）
            existing_doc = target_collection.get(
                ids=[doc_id.strip()],
                include=["documents"]  # 传入合法字段，无需指定ids（返回结果默认包含ids）
            )
        except Exception as e:
            raise RuntimeError(f"查询待更新文档失败：{str(e)}") from e

        # 修复点2：判断返回的ids列表是否非空，验证文档是否存在
        existing_ids = existing_doc.get("ids", [])
        if not existing_ids or len(existing_ids) == 0:
            return f"更新失败：集合「{collection_name}」中不存在文档「{doc_id}」"

        # 步骤5：执行文档内容更新（Chroma自动重新生成向量）
        try:
            target_collection.update(
                ids=[doc_id.strip()],  # 指定待更新的文档ID（列表格式，支持批量更新）
                documents=[new_content.strip()]  # 新文档内容（与ids一一对应）
            )
        except Exception as e:
            raise RuntimeError(f"文档内容更新失败：{str(e)}") from e

        # 步骤6：返回成功结果
        return f"更新成功：集合「{collection_name}」中的文档「{doc_id}」内容已替换为新内容"

    def delete_document(self,collection_name: str,doc_id: str) -> str:
        """
        从指定集合中精准删除doc_id对应的文档（完整移除内容、向量、元数据）
        :param collection_name: 目标集合名称（设备ID）
        :param doc_id: 待删除文档的唯一ID
        :return: 格式化的删除结果字典，包含是否成功、提示信息、删除详情
        """
        # 步骤1：输入参数合法性校验
        if not isinstance(collection_name, str) or len(collection_name.strip()) == 0:
            raise ValueError("集合名称（collection_name）不能为空且必须为字符串")
        if not isinstance(doc_id, str) or len(doc_id.strip()) == 0:
            raise ValueError("文档ID（doc_id）不能为空且必须为字符串")

        # 步骤2：获取目标集合（复用已有方法，集合不存在则创建空集合，后续校验会拦截）
        target_collection = self.get_or_create_collection(collection_name=collection_name)

        # 步骤3：校验集合是否有文档，无文档直接返回失败结果
        if target_collection.count() == 0:
            return f"删除失败：集合「{collection_name}」中无任何文档，不存在文档「{doc_id}」"

        # 步骤4：校验待删除文档（doc_id）是否存在（沿用修复后的get方法逻辑，避免报错）
        try:
            # 省略include参数，默认返回ids；或指定合法include字段，仅为验证存在性
            existing_doc = target_collection.get(ids=[doc_id.strip()])
        except Exception as e:
            raise RuntimeError(f"查询待删除文档失败：{str(e)}") from e

        existing_ids = existing_doc.get("ids", [])
        if not existing_ids or len(existing_ids) == 0:
            return f"删除失败：集合「{collection_name}」中不存在文档「{doc_id}」"

        # 步骤5：执行文档删除（Chroma的delete方法，通过ids精准删除，支持批量）
        try:
            target_collection.delete(
                ids=[doc_id.strip()]  # 列表格式，支持批量删除（如["doc_001", "doc_002"]）
            )
        except Exception as e:
            raise RuntimeError(f"文档删除失败：{str(e)}") from e

        # 步骤6：返回格式化的成功结果
        return f"删除成功：集合「{collection_name}」中的文档「{doc_id}」已被完整移除"

    def print_all_collections_content(self):
        """
        格式化打印向量库中所有集合的基本信息，以及每个集合内的所有文档详情
        用于调试、数据验证和结果查看，格式清晰易读
        """
        print("=" * 80)
        print("📋 开始打印向量库所有集合及内容")
        print("=" * 80)

        # 步骤1：获取所有集合
        all_collections = self.client.list_collections()
        if not all_collections:
            print("⚠️  向量库中无任何集合，打印结束")
            print("=" * 80)
            return

        # 步骤2：遍历每个集合，打印详情
        for idx, collection in enumerate(all_collections, 1):
            coll_name = collection.name
            coll_metadata = collection.metadata or {}
            coll_doc_count = collection.count()

            # 打印集合基本信息
            print(f"\n【{idx}】集合基本信息")
            print(f"  - 集合名称（设备ID）：{coll_name}")
            print(f"  - 集合元数据：{coll_metadata}")
            print(f"  - 集合内文档数量：{coll_doc_count}")
            print(f"  - {'-' * 60}")

            # 步骤3：空集合处理，跳过文档打印
            if coll_doc_count == 0:
                print(f"  ⚠️  该集合无文档，跳过文档打印")
                continue

            # 步骤4：非空集合，获取所有文档（include指定返回所有字段）
            try:
                all_docs = collection.get(
                    include=["documents", "metadatas"]  # 包含文档ID、内容、元数据
                )
            except Exception as e:
                print(f"  ❌  获取该集合文档失败：{e}")
                continue

            # 步骤5：提取文档数据并格式化打印
            doc_ids = all_docs.get("ids", [])
            doc_contents = all_docs.get("documents", [])
            doc_metadatas = all_docs.get("metadatas", [])

            for doc_idx, (doc_id, doc_content, doc_meta) in enumerate(zip(doc_ids, doc_contents, doc_metadatas), 1):
                print(f"  【文档{doc_idx}】")
                print(f"    - 文档ID：{doc_id}")
                # 文档内容过长时截取前100字，避免打印冗余
                doc_content_show = doc_content[:100] + "..." if len(doc_content) > 100 else doc_content
                print(f"    - 文档内容：{doc_content_show}")
                print(f"    - 文档元数据：{doc_meta or '无元数据'}")
                print(f"    {'-' * 50}")

        # 步骤6：打印结束标识
        print("\n" + "=" * 80)
        print("✅  向量库所有集合及内容打印完成")
        print("=" * 80)

VECTORDB=VectorDB()


def format_collections_to_string(sorted_collections):
    """
    格式化 VECTORDB.search_topK_device_by_clues()的结果成字符串，以提供给LLM
    :param sorted_collections:
    :return:
    """
    # 初始化最终的格式化字符串（用列表存储各设备信息，最后拼接，效率高于字符串直接累加）
    result_lines = []
    # 添加上下文标题，提升可读性
    result_lines.append("=== TopK 最优设备匹配结果汇总 ===")

    # 步骤1：遍历sorted_collections中的每个设备（嵌套字典）
    for idx, collection in enumerate(sorted_collections, start=1):
        device_id = collection["collection_name"]

        clue_best_docs = collection["clue_best_docs"]
        # 3.2 格式化线索与最佳匹配文本（遍历clue_best_docs，展示对应关系）
        result_lines.append(f"{device_id}与各线索的最佳匹配文本详情：")
        for clue, best_doc in clue_best_docs.items():
            # 处理最佳文本可能为None/空字符串的边界情况，避免展示混乱
            best_content=best_doc["content"]
            doc_content = best_content if best_content else "无匹配有效文本"
            # 缩进展示，提升可读性
            result_lines.append(f"  - 线索「{clue}」：{doc_content}")

    # 步骤4：将列表中的所有行拼接为一个完整字符串（用换行符\n连接）
    final_formatted_str = "\n".join(result_lines)

    return final_formatted_str
@tool
def update_db_content(
                        doc_id: str,
                        new_content: str):
    """
    更新指定集合中指定doc_id的文档内容为new_content（自动重新生成向量）
    :param doc_id: 待更新文档的唯一ID
    :param new_content: 文档的新内容（替换原有内容）
    """
    VECTORDB.update_document_content(VECTORDB.devicesDbName,doc_id=doc_id,new_content=new_content)
    return "更新成功"
@tool
def retrieve_content_from_db(
            content: str,
            topk: int = 5,
            # 新增多标签检索参数，支持布尔型标签和字符串型标签
            states: Optional[bool] = None,
            capabilities: Optional[bool] = None,
            usage_habits: Optional[bool] = None,
            supplementary_info: Optional[bool] = None,
            device_id: Optional[str] = None,
            device_name: Optional[str] = None):
    """
    从指定集合中检索与content最相似的TopK条内容，支持多元数据标签组合检索

    states:该设备可采集/上报的事实性状态信息（如开关状态、亮度、温度等）
    capabilities:设备自身可执行的功能
    usage_habits:用户使用该设备的行为习惯，包含时间、频率、操作偏好等事实性信息
    supplementary_info:通过用户对话中得知的关于该设备的事实性信息（这些信息要求是有助于区别同类型设备的），比如用户对设备的称呼、设备的放置位置、设备连接着冰箱
    :param collection_name: 目标集合名称
    :param old_content: 待匹配的原始文本内容
    :param topk: 要返回的最相似结果条数，默认5
    :param states: 筛选states标签为指定布尔值的文档（None表示不筛选）
    :param capabilities: 筛选capabilities标签为指定布尔值的文档（None表示不筛选）
    :param usage_habits: 筛选usage_habits标签为指定布尔值的文档（None表示不筛选）
    :param supplementary_info: 筛选supplementary_info标签为指定布尔值的文档（None表示不筛选）
    :param device_id: 筛选device_id标签完全匹配的文档（None表示不筛选）
    :param device_name: 筛选device_name标签完全匹配的文档（None表示不筛选）
    :return: 格式化的相似结果列表，每个元素包含id、content、distance、metadata
    """
    return VECTORDB.retrieve_similar_content(collection_name=VECTORDB.devicesDbName,old_content=content,topk=topk,states=states,capabilities=capabilities,
                                             usage_habits=usage_habits,supplementary_info=supplementary_info,device_id=device_id,device_name=device_name)

def old_test_01():
    # 步骤1：初始化VectorDB实例
    vector_db = VectorDB()
    print("=== 初始化VectorDB完成，开始构造测试数据 ===")

    # 步骤2：定义当前时间（用于赋值create_time/update_time）
    current_time = datetime.now()
    update_time = datetime.now()

    # 步骤3：构造2个设备集合，每个集合存入2条测试数据
    ## 3.1 设备1：集合名（设备ID）= "DEVICE_001"，设备名称= "飞利浦床边位置传感器"
    coll_001 = vector_db.get_or_create_collection(
        collection_name="DEVICE_001",
        device_name="飞利浦床边位置传感器"
    )
    # 构造DEVICE_001的测试数据1
    text_001_01 = TextWithMeta(
        text_id="DEVICE_001_doc_01",
        content="飞利浦床边位置传感器：支持人体红外感应，靠近自动唤醒，在线运行稳定",
        states=True,  # 在线状态
        capabilities=True,  # 具备位置感知能力
        device_id_clues=True,  # 包含床边设备标识
        usage_habits=True,  # 符合床边使用习惯
        others=True,  # 适配飞利浦生态
        create_time=current_time,
        update_time=update_time,
        source="飞利浦官网",
        other_meta={"model": "PH-Bed001", "price": 199.99}
    )
    # 构造DEVICE_001的测试数据2
    text_001_02 = TextWithMeta(
        text_id="DEVICE_001_doc_02",
        content="飞利浦床边传感器维护说明：定期清洁感应窗口，避免遮挡影响精度",
        states=False,  # 离线（维护状态）
        capabilities=True,
        device_id_clues=True,
        usage_habits=True,
        others=True,
        create_time=current_time,
        source="飞利浦售后手册",
        other_meta={"maintain_cycle": "3个月", "contact": "400-888-8888"}
    )
    # 存入DEVICE_001集合
    vector_db.add_text_to_vector_db(text_001_01, coll_001)
    vector_db.add_text_to_vector_db(text_001_02, coll_001)

    ## 3.2 设备2：集合名（设备ID）= "DEVICE_002"，设备名称= "小米客厅普通吸顶灯"
    coll_002 = vector_db.get_or_create_collection(
        collection_name="DEVICE_002",
        device_name="小米客厅普通吸顶灯"
    )
    # 构造DEVICE_002的测试数据1（无床边标识，过滤时会被排除）
    text_002_01 = TextWithMeta(
        text_id="DEVICE_002_doc_01",
        content="小米客厅吸顶灯：遥控调光，色温可调，离线待机功耗低",
        states=False,
        capabilities=False,  # 无位置感知能力
        device_id_clues=False,  # 无床边设备标识
        usage_habits=False,  # 不符合床边使用习惯
        others=False,
        create_time=current_time,
        source="小米商城",
        other_meta={"model": "MI-Light005", "max_brightness": "500流明"}
    )
    # 存入DEVICE_002集合
    vector_db.add_text_to_vector_db(text_002_01, coll_002)

    # 步骤4：构造查询线索，执行TopK检索（topk=2）
    query_clues = ["床边位置感知设备", "飞利浦在线设备"]
    print("\n=== 开始执行多线索检索 ===")
    print(f"查询线索：{query_clues}")
    print(f"返回TopK数量：2")
    try:
        topk_results = vector_db.search_topK_device_by_clues(
            clues=query_clues,
            topk=2
        )
    except Exception as e:
        print(f"❌ 检索失败：{e}")
        topk_results = []

    # 步骤5：格式化打印检索结果
    print("\n=== 检索结果（TopK）解析 ===")
    if not topk_results:
        print("⚠️  无符合条件的检索结果")
    else:
        for idx, result in enumerate(topk_results, 1):
            print(f"\n【第 {idx} 条结果（综合相似度第 {idx}）】")
            print(f"  1. 集合信息（设备ID）：{result['collection_name']}")
            print(f"  2. 设备名称：{result['collection_metadata'].get('device_name', 'N/A')}")
            print(f"  3. 集合内文档数量：{result['document_count']}")
            print(f"  4. 综合调和得分（越小越相似）：{result['synthetic_score']:.6f}")

            print(f"  5. 各线索匹配距离（越小越相似）：")
            for clue, distance in result['clue_distances'].items():
                print(f"     - 线索「{clue}」：{distance:.6f}")

            print(f"  6. 各线索最优匹配文档详情：")
            for clue, doc_info in result['clue_best_docs'].items():
                print(f"     - 线索「{clue}」最优文档：")
                print(f"       > 文档ID：{doc_info['doc_id']}")
                print(f"       > 文档内容：{doc_info['content'][:50]}..." if len(
                    doc_info['content']) > 50 else f"       > 文档内容：{doc_info['content']}")
                print(f"       > 文档匹配距离：{doc_info['match_distance']:.6f}")
                print(f"       > 文档元数据（布尔标签）：")
                doc_meta = doc_info['metadata']
                print(f"         - 在线状态（states）：{doc_meta.get('states', 'N/A')}")
                print(f"         - 位置感知能力（capabilities）：{doc_meta.get('capabilities', 'N/A')}")
                print(f"         - 床边标识（device_id_clues）：{doc_meta.get('device_id_clues', 'N/A')}")

if __name__ == "__main__":
    # clues=['音箱', '播放音乐']
    # sorted_collections = VECTORDB.search_topK_device_by_clues(clues=clues, topk=20)
    # print(sorted_collections)
    # text=TextWithMeta(
    #     content="一条简单测试，该设备可查看温度",
    #     states=True,
    #     device_id="001",
    #     device_name="冰箱"
    # )
    # VECTORDB.add_text_to_vector_db(text_data=text,collection_name="device_info")
    # print(VECTORDB.retrieve_similar_content(collection_name="device_info", old_content="温度", topk=5, states=True))
    # VECTORDB.update_document_content(VECTORDB.devicesDbName,
    #                                  doc_id="c9f7f84e6e0545dd81150278df0997a7",
    #                                  new_content="被用户叫做泥马"
    #                                  )

    # print(VECTORDB.retrieve_similar_content(collection_name=VECTORDB.devicesDbName, old_content="",
    #                                         device_id="21ab4b42c3e6a3fb27f93385082d4075"))
    VECTORDB.print_all_collections_content()
