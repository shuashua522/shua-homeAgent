import os
import sys
import uuid
from typing import List, Optional

from langchain.agents import create_agent
from pydantic import BaseModel, Field, ValidationError
import json

from smartHome.m_agent.agent.langchain_middleware import log_before, AgentContext, log_response, log_before_agent, \
    log_after_agent
from smartHome.m_agent.common.get_llm import get_llm
from smartHome.m_agent.common.global_config import GLOBALCONFIG
from smartHome.m_agent.common.logger import setup_dynamic_indent_logger
from smartHome.m_agent.memory.device_info import DEVICEINFO
from smartHome.m_agent.memory.vector_device import VECTORDB, TextWithMeta, retrieve_content_from_db, update_db_content
from langchain.tools import tool
from langchain.agents.structured_output import ToolStrategy

class EntityFact(BaseModel):
    """
    Home Assistant（HA）实体（Entity）事实性信息模型
    完全对齐HA Entity核心属性，涵盖实体标识、状态、能力、匹配线索等维度：
    1. 实体唯一标识：HA标准Entity ID（domain.object_id），是定位实体的核心
    2. 实体基础属性：所属域、友好名称、设备类型等HA原生属性
    3. 状态相关：可采集的状态类型、当前状态值（贴合HA state/attributes逻辑）
    4. 操作能力：HA实体支持的服务（如light.turn_on、climate.set_temperature）
    5. 实体匹配线索：用于定位Entity ID的多维度信息（友好名、所属空间、用户口语描述等）
    6. 使用习惯：用户操作该HA实体的行为偏好
    7. 补充信息：未归类的HA实体相关属性（如计量单位、联动规则等）
    """
    # 1. HA实体核心标识（替代原device_id）
    entity_id: Optional[str] = Field(
        default=None,
        description="Home Assistant实体唯一标识，格式为domain.id（如binary_sensor.isa_cn_blt_3_1md0u6qht0k00_dw2hl_contact_state_p_2_2）",
        examples=["binary_sensor.isa_cn_blt_3_1md0u6qht0k00_dw2hl_contact_state_p_2_2"]
    )

    friendly_name: Optional[str] = Field(
        default=None,
        description="HA实体的友好名称（用户可见名称，对应HA entity_attributes中的friendly_name）",
        examples=["客厅吸顶灯", "卧室空调", "厨房智能插座"]
    )

    # 3. 状态相关（拆分HA的state和attributes逻辑）
    states: Optional[str] = Field(
        default=[],
        description="该HA实体可采集的状态类型，如开关状态、亮度、温度等",
        examples=["开关状态、音量"]
    )

    # 4. HA实体操作能力（替代原capabilities，贴合HA Service逻辑）
    capabilities: Optional[str] = Field(
        default=[],
        description="""该实体实际可执行的功能（中文描述），推导逻辑：
        1. 解析实体attributes中的supported_features十进制数值（如21565），该数值是多个功能特性值的累加结果；
        2. 匹配该实体所属domain（如media_player）的services中，每个服务要求的supported_features特性值；
        3. 筛选出实体supported_features包含的特性值对应的服务，转换为用户易懂的中文功能描述（如“调节音量”对应volume_set服务，需特性值4）。""",
        examples=[
            "调节音量，播放前一首，播放/暂停音乐，设置静音"
        ]
    )
    # 同步更新示例为HA标准格式
    # 重新生成的model_config：完全匹配你修改后的字段
    model_config = {
        "json_schema_extra": {
            "examples": [
                # 示例1：传感器类实体（匹配你entity_id示例格式，仅包含你定义的字段）
                {
                    "entity_id": "binary_sensor.isa_cn_blt_3_1md0u6qht0k00_dw2hl_contact_state_p_2_2",
                    "friendly_name": "门窗传感器",
                    "states": "开关状态、电量",
                    "capabilities": "",  # 传感器无操作能力，空字符串匹配字段类型
                },
                # 示例2：媒体播放器类实体（匹配你capabilities/states的示例风格）
                {
                    "entity_id": None,
                    "friendly_name": "客厅智能音箱",
                    "states": "开关状态、音量、播放状态",
                    "capabilities": "调节音量，播放前一首，播放/暂停音乐，设置静音",
                },
                # 示例3：灯光类实体（贴合你字段描述的HA逻辑）
                {
                    "entity_id": "light.living_room_ceiling",
                    "friendly_name": "客厅吸顶灯",
                    "states": "开关状态、亮度、色温",
                    "capabilities": "打开灯光，关闭灯光，调节亮度，设置色温",
                }
            ]
        }
    }
class DeviceFact(BaseModel):
    """
    智能家居设备事实性信息模型
    整合设备核心属性与用户关联信息，包含五大核心维度：
    1. 设备唯一标识：用于精准定位设备
    2. 设备状态能力：可采集/上报的状态信息
    3. 设备操作能力：自身可执行的功能及联动能力
    4. 设备定位线索：用于匹配设备ID的多维度特征
    5. 设备使用习惯：用户使用该设备的行为偏好
    6. 其他信息：未归类的设备相关事实性内容
    """
    # 设备唯一标识
    device_id: str = Field(
        default="",
        description="智能家居设备唯一标识（如Home Assistant设备ID：31ae92d8a163d77f8d6a5741c0d1b89c）",
        examples=["31ae92d8a163d77f8d6a5741c0d1b89c"]
    )

    device_name: str = Field(
        default="",
        description="智能家居设备的名称（如电视机）",
        examples=["电视机"]
    )

    # 设备可获取的状态信息
    states: Optional[str] = Field(
        default="",
        description="该设备可采集/上报的事实性状态信息（如开关状态、亮度、温度等）",
        examples=["亮度，色温，温度"]
    )

    # 设备可执行的功能（含联动）
    capabilities: Optional[str] = Field(
        default="",
        description="设备自身可执行的功能",
        examples=["调节色温,调节亮度,开关控制客厅加湿器"]
    )

    # 用户使用习惯
    usage_habits: Optional[str] = Field(
        default="",
        description="用户使用该设备的行为习惯，包含时间、频率、操作偏好等事实性信息",
        examples=["每天22:00关闭,睡前调至暖光模式,周末全天开启"]
    )

    supplementary_info: Optional[str] = Field(
        default="",
        description="通过用户对话中得知的关于该设备的事实性信息（这些信息要求是有助于区别同类型设备的），比如用户对设备的称呼、设备的放置位置、设备连接着冰箱",
        examples=[
            "该设备放置在卧室，该设备用于为台式电脑供电"
        ]
    )

    # # 重新生成的model_config：完全匹配类中字段，无多余字段，值格式贴合定义
    # model_config = {
    #     "json_schema_extra": {
    #         "examples": [
    #             # 示例1：智能灯设备（完全匹配字段，值格式为字符串，贴合examples风格）
    #             {
    #                 "device_id": "31ae92d8a163d77f8d6a5741c0d1b89c",
    #                 "device_name": "多功能灯",
    #                 "states": "亮度，色温，温度",  # 字符串格式，匹配字段examples
    #                 "capabilities": "调节色温,调节亮度,开关控制客厅加湿器",  # 复用字段示例值
    #                 "usage_habits": "每天22:00关闭,睡前调至暖光模式,周末全天开启",  # 复用字段示例值
    #                 "supplementary_info": "用户常叫它‘客厅大灯’，放置在客厅天花板中央"
    #             },
    #             # 示例2：空调设备（覆盖不同设备类型，值格式统一为字符串）
    #             {
    #                 "device_id": "87bf45e9c2d78a10b3e56f89c7a2d4e8",
    #                 "device_name": "智能空调",
    #                 "states": "开关状态，温度，风速，运行模式",
    #                 "capabilities": "调节温度,切换风速,定时开关,联动门窗传感器自动启停",
    #                 "usage_habits": "每周一三五18:00自动开启,夜间自动调至26℃,离家自动关闭",
    #                 "supplementary_info": "放置在主卧飘窗旁，连接米家网关，用户习惯叫‘主卧空调’"
    #             },
    #             # 示例3：插座设备（补充简单设备类型，覆盖字段空值场景）
    #             {
    #                 "device_id": "59dc78a2b1e4f6c9d8e7b3a1f2c4d5e6",
    #                 "device_name": "智能插座",
    #                 "states": "开关状态，电流，功率",
    #                 "capabilities": "远程开关,定时断电,联动电脑开机",
    #                 "usage_habits": "每天8:00开启,23:00关闭",
    #                 "supplementary_info": "放置在书房，用于给台式电脑供电，用户称‘书房插座’"
    #             }
    #         ]
    #     }
    # }

class SmartHomeMemory():
    def __init__(self):
        # key是设备ID，value是列表，所包含的实体的fact
        self.entities_fact={}
        # key是设备ID，value是设备的fact
        self.device_fact={}
        ## todo 全局变量：用户家庭的全局布局、用户通用偏好。
        self.home_layout=self.init_home_layout()
        # 常用偏好：音乐 - 喜欢的歌手：周杰伦；默认音量：10；场景偏好：睡觉/睡前（如睡前看新闻）：关闭房间灯泡，床边灯维持较低亮度（例如10%）；接电话时，音箱静音；看书时，不开吸顶灯/灯泡，台灯亮度中等；设备行为偏好：空气加湿器除非用户明确说关，否则不能关；通用照明偏好：默认色温 3000K（用户一般偏好色温为3000）；通用/场景组偏好：氛围组设备：书房灯泡和台灯（用于“氛围组”场景）
        self.general_preferences=self.init_general_preferences()
        self.entities_fact_save_path="./temp_output/entities_fact.json"
        self.device_fact_save_path="./temp_output/device_fact.json"
        self.vector_db=VECTORDB

    def init_home_layout(self) -> str:
        # 1. 创建模型映射字典（修复原代码缺失变量名的语法错误）
        model_layout_map = {
            "gpt-5-mini": """
        两室一厅（一个做书房、一个做卧室）：

卧室：
- 164c1a92b8ce9cda0e2a8c13440b4722（灯泡）- 卧室灯
- 31ae92d8a163d77f8d6a5741c0d1b89c（米家智能台灯Lite）- 卧室床边的灯
- 53bea65f446cb0a8150250354cb28a40（小米人体传感器2S）- 卧室人体传感器

书房：
- c86e3c14d0egbfc02g4cae35662d6944（灯泡）- 书房灯
- e2bf03e9b274e88f9e7b6852d1e2c90d（米家智能台灯Lite）- 书房台灯
- a5dfc87f668ed2c072472576ed40c62e（小米人体传感器2S）- 书房人体传感器

客厅：
- b75d2b03c9dfaebf1f3b9d24551c5833（灯泡）- 客厅灯
- f4cfb76e557dc1b961361465dc39b51d（小米人体传感器2S）- 客厅人体传感器

门窗传感器：
- cf03cb835279ea4876ab6ee202aa9832（门窗传感器）- 进家门
- d914ad946380fb5987bc7ff313bb0a45（门窗传感器）- 客厅窗户

插座及其连接设备：
- e0517e77f3a8314caeddef8a8c3c1487（插座）- 连接风扇
- df406d66e297203b9cbccd7f7b2b0376（插座）- 连接加湿器
        """,
            "gpt-5-nano": """二室一厅（一个做书房、一个做卧室，客厅独立存在）
- 卧室：164c1a92b8ce9cda0e2a8c13440b4722（卧室灯）、31ae92d8a163d77f8d6a5741c0d1b89c（床边灯）
- 书房：c86e3c14d0egbfc02g4cae35662d6944（书房灯）、e2bf03e9b274e88f9e7b6852d1e2c90d（书房的台灯，亮度中等，小书灯）
- 客厅：b75d2b03c9dfaebf1f3b9d24551c5833（客厅灯）、d914ad946380fb5987bc7ff313bb0a45（客厅窗户传感器）、f4cfb76e557dc1b961361465dc39b51d（音箱）、e0517e77f3a8314caeddef8a8c3c1487（风扇）
- 入口门传感器：cf03cb835279ea4876ab6ee202aa9832（进门传感器）
- 附件设备：df406d66e297203b9cbccd7f7b2b0376（加湿器）""",
            "gemini-2.5-flash":"""两室一厅（一个做书房、一个做卧室）：卧室: 164c1a92b8ce9cda0e2a8c13440b4722（卧室灯）, 31ae92d8a163d77f8d6a5741c0d1b89c（卧室床边的灯）, 53bea65f446cb0a8150250354cb28a40（小米人体传感器2S）; 书房: c86e3c14d0egbfc02g4cae35662d6944（书房灯）, e2bf03e9b274e88f9e7b6852d1e2c90d（小书灯）, a5dfc87f668ed2c072472576ed40c62e（小米人体传感器2S）; 客厅: b75d2b03c9dfaebf1f3b9d24551c5833（客厅灯）, d914ad946380fb5987bc7ff313bb0a45（客厅窗户）, f4cfb76e557dc1b961361465dc39b51d（小米人体传感器2S）, e0517e77f3a8314caeddef8a8c3c1487（风扇）; 其他: df406d66e297203b9cbccd7f7b2b0376（加湿器）, cf03cb835279ea4876ab6ee202aa9832（进家的门）""",
        }
        # 2. 获取全局配置中的当前模型名称
        current_model = GLOBALCONFIG.model
        # 3. 校验模型是否在映射表中，不在则抛出指定异常
        if current_model not in model_layout_map:
            raise ValueError(f"模型【{current_model}】的home_layout未初始化/更新")
        # 4. 校验通过，返回字典中对应的字符串
        return model_layout_map[current_model]

    def init_general_preferences(self) -> str:
            # 1. 创建模型映射字典（修复原代码缺失变量名的语法错误）
            model_preferences_map = {
                "gpt-5-mini": """
        常用偏好：
        音乐 - 喜欢的歌手：周杰伦；默认音量：10；
        场景偏好：
        接电话时，音箱静音；
        看书时，不开吸顶灯/灯泡，台灯亮度中等；
        睡觉时不想要任何灯光，家里所有的灯都关掉；
        客厅午睡时，开启风扇插座并播放客厅音箱的音乐（当用户说“客厅午睡”时自动触发）；
        设备行为偏好：空气加湿器除非用户明确说关，否则不能关；
        通用照明偏好：默认色温 3000K（用户一般偏好色温为3000）；
        通用/场景组偏好：
        氛围组设备：书房灯泡和台灯（用于“氛围组”场景）
        """,
                "gpt-5-nano": """{"设备编号映射": {"1": "卧室灯", "2": "书房灯", "3": "客厅灯", "4": "卧室床边的灯", "5": "书房的台灯", "6": "风扇", "7": "加湿器"}, "设备位置映射": {"f4cfb76e557dc1b961361465dc39a51d": "客厅", "53bea65f446cb0a8150250354cb28a40": "卧室", "a5dfc87f668ed2c072472576ed40c62e": "书房", "cf03cb835279ea4876ab6ee202aa9832": "进门", "d914ad946380fb5987bc7ff313bb0a45": "客厅窗户"}, "音乐偏好": {"首选艺人": "周杰伦", "音量默认": 10}, "场景偏好": {"睡眠": {"灯光状态": "全部关闭", "床边灯亮度": "较低"}, "来电": {"音箱状态": "静音"}, "看书": {"灯光状态": "台灯开启，其他灯关闭", "台灯亮度": "中等"}, "万圣节": {"灯光状态": "开启", "灯光亮度": "极低", "色温": "暖光"}, "客厅午睡": {"风扇": "开启", "音乐": "播放"}}, "通用偏好": {"加湿器": {"默认状态": "保持开启，除非明确说关"}, "灯光色温默认": 3000, "网关灯勿扰时段": {"时间段": "22:00-07:00"}}, "设备别名映射": {"小书灯": "e2bf03e9b274e88f9e7b6852d1e2c90d"}""",
                "gemini-2.5-flash": """1是卧室灯，2是书房灯，3是客厅灯，4是卧室床边的灯，6连着风扇7连着加湿器，c开头的是按在进家的门上，d开头的是按在客厅窗户上，f开头的在客厅，5开头的在卧室，a开头的在书房。我一般都听周杰伦的歌，音量 10 就行。睡觉时不想要任何灯光，家里所有的灯都关掉。接电话时，音箱静音。空气加湿器除非我明确说关，否则不能关。看书时，不用开灯泡，台灯亮度中等。在客厅午睡时，确保开窗，打开风扇，播放音乐。""",
            }
            # 2. 获取全局配置中的当前模型名称
            current_model = GLOBALCONFIG.model
            # 3. 校验模型是否在映射表中，不在则抛出指定异常
            if current_model not in model_preferences_map:
                raise ValueError(f"模型【{current_model}】的general_preferences未初始化/更新")
            # 4. 校验通过，返回字典中对应的字符串
            return model_preferences_map[current_model]
    def init_memory_for_device(self):
        llm = get_llm()

        with open(self.entities_fact_save_path, "r", encoding="utf-8") as f:
            # 解析JSON内容到字典
            init_entities_fact = json.load(f)
        # 存储最终的设备事实信息（key=device_id，value=设备级事实性信息）
        device_fact_dict = {}

        # 2. 遍历每个设备，拼接提示词并调用LLM提取设备事实
        for device_id, entity_fact_list in init_entities_fact.items():
            # 2.1 拼接该设备下所有实体的事实信息（转为易读的文本）
            device_name=DEVICEINFO.get_device_detail(device_id)["name"]
            # entity_info_text = self._format_entity_fact_list(entity_fact_list)
            if (GLOBALCONFIG.env == "test"):
                GLOBALCONFIG.nested_logger = GLOBALCONFIG.memory_init_logger
                # 设计LLM提示词模板（聚焦设备级事实提取）
                prompt = f"""
                请基于以下智能家居设备（device_id: {device_id} ({device_name})）包含的所有实体事实性信息，分析该设备的**整体事实性信息**:
                1. usage_habits和supplementary_info应该为空，因为实体信息里不可能包含
                2. 该实体实际可执行的功能，没有则为空，如调节亮度，调节温度等。功能应该用自然语言简练描述
                3. 只提取实体包含的事实信息，不要过多分析、假设
                最终输出严格符合JSON格式（需包含功能分析结果，字段与DeviceFact模型对齐）
                - 字段内容与DeviceFact模型的描述和示例一致
                

                【设备包含的实体事实信息】
                {entity_fact_list}
                """
                prompt = f"""
                请根据以下智能家居设备的信息，提取该设备的整体事实性信息。

                要求：
                1. usage_habits 和 supplementary_info 为空；
                2. capabilities 仅保留设备实际可执行的功能，用简洁自然语言描述；
                3. 只提取事实信息，不要推测；
                4. states 根据实体事实信息归纳；
                5. device_id 和 device_name 与输入设备保持一致。

                设备信息：
                device_id: {device_id}
                device_name: {device_name}

                实体事实信息：
                {entity_fact_list}
                """
                agent = create_agent(
                    model=get_llm(),
                    response_format=ToolStrategy(DeviceFact),  # 多实体列表格式
                    middleware=[log_before, log_response, log_before_agent, log_after_agent],
                    context_schema=AgentContext
                )

                result = agent.invoke(
                    input={"messages": [
                        {"role": "user", "content": prompt},
                    ]},
                    context=AgentContext(agent_name="设备事实_记忆初始化阶段")
                )


                device_fact = result["structured_response"]
            else:
                device_fact = DeviceFact(
                    device_id=device_id,
                    device_name=device_name,
                    states=["tryi"],
                    capabilities=[],
                    device_id_clues=[],
                    usage_habits=[],
                    others=[]
                )
            device_fact_dict[device_id]=device_fact

        self.device_fact = device_fact_dict
        self._save_init_device_fact_to_json(device_fact_dict, self.device_fact_save_path)
        self._save_init_device_fact_to_vector_db()

    def init_memory_for_entity(self):
        """
        依据设备-实体包含映射表，提取出设备所包含的实体的所有事实性信息
        :return:
        """
        llm=get_llm()

        init_fact={}
        for device_id in DEVICEINFO.device_entity_mapping:
            device_name=DEVICEINFO.get_device_detail(device_id)["name"]
            device_entities_fact=[]
            for entity_id in DEVICEINFO.device_entity_mapping[device_id]:
                entity_detail=DEVICEINFO.get_entity_detail(entity_id)
                domain_service=DEVICEINFO.get_domain_service(entity_id)
                if(GLOBALCONFIG.env=="test"):
                    GLOBALCONFIG.nested_logger = GLOBALCONFIG.memory_init_logger
                    agent = create_agent(
                        model=get_llm(),
                        response_format=ToolStrategy(EntityFact),  # 多实体列表格式
                        middleware=[log_before, log_response, log_before_agent, log_after_agent],
                        context_schema=AgentContext
                    )
                    prompt = f"""
                    解析下面这个homeassitant实体，分析：
                    1. 该HA实体可采集的状态类型，如开关状态、亮度、温度等
                    2. 该实体实际可执行的功能，没有则为空，如调节亮度，调节温度等。功能应该用自然语言简练描述
                    3. 只提取实体包含的事实信息，不要过多分析、假设
                    最终输出严格符合JSON格式（需包含功能分析结果，字段与EntityFact模型对齐）
                    - 字段内容与EntityFact模型的描述和示例一致;EntityFact模型的各个字段均为str类型
                    - 字段内容要简练，不需要像这样额外描述，"用户口语示例：'门窗光照','门窗传感器 光照度','窗户光线 强/弱"，应该为"门窗光照"、'门窗传感器 光照度'
                    - 字段内容不需要包含当前设备的具体状态数值，比如"当前状态：弱","更新时间:2025-12-1"，这些具体数值都不应该包含。
                    【entity】
                    {entity_detail}
                    【service】
                    {domain_service}
                    """
                    result = agent.invoke(
                        input={"messages": [
                            {"role": "user", "content": prompt},
                        ]},
                        context=AgentContext(agent_name="实体事实_记忆初始化阶段")
                    )

                    # 解析并输出提取结果（适配EntityFact字段）
                    entity_fact = result["structured_response"]
                else:
                    entity_fact=EntityFact(
                        entity_id=entity_detail["entity_id"],
                        friendly_name=entity_detail["attributes"]["friendly_name"],
                        states=[entity_detail["state"]],
                        capabilities=[],
                        entity_matching_clues=[],
                        others=[]
                    )
                device_entities_fact.append(entity_fact)

            init_fact[device_id]=device_entities_fact

        self._save_init_entities_fact_to_json(
            init_fact=init_fact,
            save_path=self.entities_fact_save_path  # 目标保存路径
        )
        self.entities_fact=init_fact

    def _save_init_device_fact_to_vector_db(self):
        # TODO 逻辑等修改向量库之后就修改这个
        """
        修正版：将DeviceFact实例的点语法访问替代字典下标访问，解决TypeError
        """
        # 步骤1：定义「字段名」与「对应布尔标识」的映射表（保持不变）
        field_boolean_mapping = [
            ("states", {"states": True}),
            ("capabilities", {"capabilities": True}),
            ("usage_habits", {"usage_habits": True}),
            ("supplementary_info", {"supplementary_info": True})
        ]

        # 步骤2：遍历所有设备Fact（value是DeviceFact实例）
        for device_id, device_fact in self.device_fact.items():
            # 跳过无效设备ID或非DeviceFact实例
            if not device_id or not isinstance(device_fact, DeviceFact):
                print(f"⚠️  无效设备ID「{device_id}」或非DeviceFact实例，跳过入库")
                continue

            # 步骤3：获取/创建设备专属集合（点语法访问DeviceFact属性）
            device_name = device_fact.device_name or "N/A"  # 替代 device_fact["device_name"]
            # collection = self.vector_db.get_or_create_collection(device_id, device_name)

            # 步骤4：遍历映射表，统一处理所有字段（点语法访问列表属性）
            for field_name, boolean_kwargs in field_boolean_mapping:
                # 用getattr获取DeviceFact的列表属性（替代 device_fact[field_name]）
                content = getattr(device_fact, field_name, "") or ""
                # 生成唯一text_id
                text_id = uuid.uuid4().hex

                # 实例化TextWithMeta（强转content为字符串，避免报错）
                text_with_meta = TextWithMeta(
                    text_id=text_id,
                    content=content,
                    device_id=device_id,
                    device_name=device_name,
                    **boolean_kwargs
                )

                # 入库
                self.vector_db.add_text_to_vector_db(text_with_meta, self.vector_db.devicesDbName)

    def _save_init_device_fact_to_json(self, init_fact: dict, save_path: str):
        try:
            # 步骤1：确保目标目录存在（不存在则创建）
            save_dir = os.path.dirname(save_path)
            if save_dir and not os.path.exists(save_dir):
                os.makedirs(save_dir, exist_ok=True)
                print(f"自动创建目录：{save_dir}")

            # 步骤2：将init_fact中的DeviceFact实例转为字典（Pydantic序列化）
            init_fact_serializable = {}
            for device_id, device_fact in init_fact.items():
                # 对每个EntityFact实例调用model_dump()转为字典
                init_fact_serializable[device_id] = device_fact.model_dump()

            # 步骤3：写入JSON文件（处理中文+格式化）
            with open(save_path, "w", encoding="utf-8") as f:
                json.dump(
                    init_fact_serializable,
                    f,
                    ensure_ascii=False,  # 保证中文正常显示（不转义为\uXXX）
                    indent=2,  # 格式化输出，易读
                    sort_keys=False  # 保持键的原有顺序（比如device_id的遍历顺序）
                )

            print(f"init_fact已成功保存到：{os.path.abspath(save_path)}")

        except Exception as e:
            print(f"保存init_fact到JSON失败：{e}", file=sys.stderr)
            raise  # 可选：抛出异常让上层处理，根据业务需求调整
    def _save_init_entities_fact_to_json(self, init_fact: dict, save_path: str):
        """
        将包含EntityFact实例的init_fact字典保存为JSON文件

        参数：
        - init_fact: 待保存的字典（key=device_id, value=EntityFact实例列表）
        - save_path: 保存路径（如./temp_output/xx.json）
        """
        try:
            # 步骤1：确保目标目录存在（不存在则创建）
            save_dir = os.path.dirname(save_path)
            if save_dir and not os.path.exists(save_dir):
                os.makedirs(save_dir, exist_ok=True)
                print(f"自动创建目录：{save_dir}")

            # 步骤2：将init_fact中的EntityFact实例转为字典（Pydantic序列化）
            # 遍历每个device_id对应的EntityFact列表，逐个转字典
            init_fact_serializable = {}
            for device_id, entity_fact_list in init_fact.items():
                # 对每个EntityFact实例调用model_dump()转为字典
                init_fact_serializable[device_id] = [
                    fact.model_dump() for fact in entity_fact_list
                ]

            # 步骤3：写入JSON文件（处理中文+格式化）
            with open(save_path, "w", encoding="utf-8") as f:
                json.dump(
                    init_fact_serializable,
                    f,
                    ensure_ascii=False,  # 保证中文正常显示（不转义为\uXXX）
                    indent=2,  # 格式化输出，易读
                    sort_keys=False  # 保持键的原有顺序（比如device_id的遍历顺序）
                )

            print(f"init_fact已成功保存到：{os.path.abspath(save_path)}")

        except Exception as e:
            print(f"保存init_fact到JSON失败：{e}", file=sys.stderr)
            raise  # 可选：抛出异常让上层处理，根据业务需求调整

    def extract_and_update(self,dialogue_record:str):
        """
        通过当前对话，和最近几条对话，提取事实性信息，
        并将事实性信息更新到对应的设备ID中，
        :param dialogue_record:
        :return:
        """

        # 包含多个设备的对话记录（客厅灯+卧室空调+厨房插座）
        # dialogue_record = """
        # 用户：我家客厅的智能灯能调亮度和色温，每天晚上10点我都会把它关掉，睡前还会调成暖光模式，这个灯我叫客厅灯。
        # 客服：您还有其他智能家居设备的使用习惯吗？
        # 用户：卧室的空调我每天早上7点打开，调26℃，能调风速和定时；厨房的插座是智能的，能远程开关，我一般叫它厨房智能插座。
        # """
        prompt=f"""     
        根据当前对话和近期的历史对话，分析是否有新增/过时/修改的事实信息，
        如果有，**并且该信息可以归属到某个特定设备**，才需要进行如下操作：
        1. 对话里没有提供设备ID时，调用查询工具@query_tool获取到该设备ID
        2. 确认要更新的内容属于用户偏好or补充信息（用于区别同类型设备的信息，比如设备所在位置、用户对设备的称呼等），通过@retrieve_content_from_db检索查找设备ID对应标签的内容
        3. 将旧内容和新内容合并后更新到数据库中
        4. 更新成功后简单说明本次更新了哪些内容。
        
        如果对话涉及的信息属于泛用/通用信息，比如“用户习惯在星期天晚上关闭所有灯感受黑暗”，你无需处理，直接简单说明原因即可。因为之后会对对话进行通用信息提取。
        【对话】
        {dialogue_record}
        """
        GLOBALCONFIG.nested_logger=GLOBALCONFIG.memory_update_logger

        from smartHome.m_agent.memory.agent.query_agent import query_tool

        agent = create_agent(model=get_llm(),
                             tools=[query_tool,retrieve_content_from_db,update_db_content],
                             middleware=[log_before, log_response, log_before_agent, log_after_agent],
                             context_schema=AgentContext
                             )
        result = agent.invoke(
            input={"messages": [
                {"role": "user", "content": prompt},
            ]},
            context=AgentContext(agent_name="对话__记忆更新阶段")
        )

        # device_fact_list_result = result["structured_response"]
        return result["messages"][-1].content
    def update_general_preferences(self,dialogue_record:str):
        """
        更新全局的通用偏好
        :param dialogue_record:
        :return:
        """
        # """
        prompt=f"""     
        如果需要更新用户通用偏好，那么将旧内容和新内容合并后调用工具更新到数据库中，否则直接输出“无需更新”
        通用偏好是用来存储泛用的偏好信息的，而不是某个特定设备的偏好。或者用来存储某个场景下，用户偏好调用哪些设备、怎样调用。
        比如“一般把卧室灯亮度设置为60%”，这不需要处理，因为这是卧室灯的偏好。
        再比如“周日把所有灯都关掉”，这属于通用/泛用偏好，需要更新。
        再比如“周六晚上，保持床边灯打开，但是卧室灯关闭”，这属于场景偏好，需要更新。
        【旧的用户通用偏好】{self.general_preferences}
        【对话】
        {dialogue_record}
        """
        GLOBALCONFIG.nested_logger=GLOBALCONFIG.memory_update_logger

        from smartHome.m_agent.memory.agent.query_agent import query_tool

        agent = create_agent(model=get_llm(),
                             tools=[tools_update_preferences],
                             middleware=[log_before, log_response, log_before_agent, log_after_agent],
                             context_schema=AgentContext
                             )
        result = agent.invoke(
            input={"messages": [
                {"role": "user", "content": prompt},
            ]},
            context=AgentContext(agent_name="对话__记忆更新阶段")
        )

        # device_fact_list_result = result["structured_response"]
        return result["messages"][-1].content

    def update_home_layout(self,dialogue_record:str):
        """
        更新全局的家庭设备布局
        :param dialogue_record:
        :return:
        """
        # """
        prompt=f"""     
        如果需要更新家庭设备布局，那么将旧内容和新内容合并后调用工具更新到数据库中，否则直接输出“无需更新”
        家庭设备布局是根据用户的【家庭布局】（比如三房一厅等等），再结合用户对话中提到的某个设备在哪个位置，来更新【家庭设备布局】。
        比如用户提到某个灯是房间二的灯，那么在【家庭设备布局】中就应补充这一信息。
        注意：设备格式采用形如设备ID（设备名）的格式。例如b75d2b03c9dfaebf1（台灯）
        - 如果对话中缺失设备ID或者设备名，善用查询工具@query_tool获取到缺失信息。
        - 使用@query_tool的前提是，你根据对话上下文确定需要更新这一信息，如果【家庭设备布局】已包含，那么不应该再需要查询和更新。
        【旧有的用户家庭设备布局】{self.home_layout}
        【对话】
        {dialogue_record}
        """
        GLOBALCONFIG.nested_logger=GLOBALCONFIG.memory_update_logger

        from smartHome.m_agent.memory.agent.query_agent import query_tool

        agent = create_agent(model=get_llm(),
                             tools=[tools_update_home_layout],
                             middleware=[log_before, log_response, log_before_agent, log_after_agent],
                             context_schema=AgentContext
                             )
        result = agent.invoke(
            input={"messages": [
                {"role": "user", "content": prompt},
            ]},
            context=AgentContext(agent_name="对话__记忆更新阶段")
        )

        # device_fact_list_result = result["structured_response"]
        return result["messages"][-1].content


SMARTHOMEMEMORY=SmartHomeMemory()
@tool
def tools_update_preferences(newpreferences:str):
    """
    将用户通用偏好替换为newpreferences
    :param newpreferences:
    :return:
    """
    SMARTHOMEMEMORY.general_preferences=newpreferences
    return "更新成功"
@tool
def tools_update_home_layout(newhome_layout:str):
    """
    将【家庭设备布局】替换为newhome_layout
    """
    SMARTHOMEMEMORY.home_layout=newhome_layout
    return "更新成功"
@tool
def get_device_all_entities_states(device_id: str):
    """
        获取设备ID下的所有实体各自可以获取到的状态
        :param device_id: 设备ID
        :return: 拼接后的实体状态字符串（每行一个实体）
        """
    # 1. 拼接JSON文件路径（保留原逻辑）
    current_dir = os.path.dirname(os.path.abspath(__file__))
    file_path = os.path.join(current_dir, "temp_output", "entities_fact.json")

    # 2. 读取JSON文件
    with open(file_path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    # 3. 校验设备ID是否存在
    if device_id not in data:
        return f"错误：设备ID {device_id} 不存在，请检查是否输入正确"

    ans_str_list = []
    # 4. 遍历设备下的所有实体，容错处理states字段
    for entities in data[device_id]:
        # 提取字段（用get避免KeyError，字段缺失时显示默认值）
        entity_id = entities.get('entity_id', '未知实体ID')
        friendly_name = entities.get('friendly_name', '未知实体名称')
        states = entities.get('states', None)

        # 核心修复：统一处理states的各种异常值
        if states is None or states == "":
            # None/空字符串 → 显示"无"
            state_str = "无"
        elif isinstance(states, str):
            # 单个字符串（数据样例的主流情况）→ 直接使用
            state_str = states
        elif isinstance(states, (list, tuple)):
            # 兼容未来可能的列表类型 → 用、拼接
            state_str = '、'.join([str(s) for s in states if s]) or "无"
        else:
            # 其他异常类型（如数字）→ 转为字符串
            state_str = str(states) if states else "无"

        # 构造实体状态字符串
        e_str = f"{entity_id}({friendly_name}):{state_str}"
        ans_str_list.append(e_str)

    # 5. 拼接结果（无数据时返回提示）
    return "\n".join(ans_str_list) if ans_str_list else f"设备 {device_id} 暂无实体状态信息"

@tool
def get_device_all_entities_capabilities(device_id: str):
    """
    获取设备ID下的所有实体各自的能力
    :param device_id: 设备ID
    :return: 拼接后的实体能力字符串（每行一个实体）
    """
    # 1. 拼接JSON文件路径（原逻辑保留）
    current_dir = os.path.dirname(os.path.abspath(__file__))
    file_path = os.path.join(current_dir, "temp_output", "entities_fact.json")

    # 2. 读取JSON文件
    with open(file_path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    # 3. 校验设备ID是否存在
    if device_id not in data:
        return f"错误：设备ID {device_id} 不存在，请检查是否输入正确"

    ans_str_list = []
    # 4. 遍历设备下的所有实体，容错处理capabilities
    for entities in data[device_id]:
        # 提取基础字段（确保字段存在，避免KeyError）
        entity_id = entities.get('entity_id', '未知实体ID')
        friendly_name = entities.get('friendly_name', '未知名称')
        capabilities = entities.get('capabilities', None)

        # 核心修复：统一处理capabilities的各种异常值
        if capabilities is None or capabilities == "":
            # None/空字符串 → 显示"无"
            cap_str = "无"
        elif isinstance(capabilities, str):
            # 单个字符串 → 直接使用，无需join
            cap_str = capabilities
        elif isinstance(capabilities, (list, tuple)):
            # 兼容未来可能的列表类型 → 用、拼接
            cap_str = '、'.join([str(c) for c in capabilities if c]) or "无"
        else:
            # 其他异常类型 → 转为字符串或显示"无"
            cap_str = str(capabilities) if capabilities else "无"

        # 构造实体能力字符串
        e_str = f"{entity_id}({friendly_name}):{cap_str}"
        ans_str_list.append(e_str)

    # 5. 拼接所有实体的信息，无数据时返回提示
    return "\n".join(ans_str_list) if ans_str_list else f"设备 {device_id} 无实体信息"
    # current_dir = os.path.dirname(os.path.abspath(__file__))
    # file_path = os.path.join(current_dir, "temp_output", "entities_fact.json")
    # with open(file_path, 'r', encoding='utf-8') as f:
    #     # json.load() 将文件对象解析为Python字典/列表
    #     data = json.load(f)
    # ans_str_list = []
    # for entities in data[device_id]:
    #     e_str = f"{entities['entity_id']}({entities['friendly_name']}):{'、'.join(entities['capabilities'])}"
    #     ans_str_list.append(e_str)
    # return "\n".join(ans_str_list)

def load_json_and_convert_dialogues():
    """
        加载JSON文件，将每段对话转换为一段格式化字符串
        :param json_file_path: JSON文件的路径（相对路径或绝对路径）
        :return: 包含每段对话字符串的列表，若执行失败返回空列表
        """
    json_file_path="./dialogue_records.json"
    # 初始化返回结果列表
    dialogue_str_list = []

    try:
        # 1. 打开并加载JSON文件（with语句自动关闭文件，更安全）
        with open(json_file_path, 'r', encoding='utf-8') as f:
            dialogue_json = json.load(f)

        # 2. 遍历JSON中的每一段对话（外层数组的每个子数组）
        for single_dialogue in dialogue_json:
            # 初始化单段对话的拼接字符串
            dialogue_content = ""

            # 3. 遍历单段对话中的每个角色消息（user/ai）
            for msg_obj in single_dialogue:
                # 提取user或ai的内容，避免KeyError
                if "user" in msg_obj:
                    dialogue_content += f"用户：{msg_obj['user']}\n"
                elif "ai" in msg_obj:
                    dialogue_content += f"AI：{msg_obj['ai']}\n"

            # 4. 去除末尾多余的换行符，添加到结果列表（可选，提升整洁度）
            dialogue_str_list.append(dialogue_content.rstrip('\n'))

        return dialogue_str_list

    except FileNotFoundError:
        print(f"错误：未找到指定的JSON文件 -> {json_file_path}")
        return []
    except json.JSONDecodeError:
        print("错误：JSON文件格式无效，无法解析")
        return []
    except Exception as e:
        print(f"错误：执行过程中出现未知异常 -> {str(e)}")
        return []

def update_convert_dialogues():

    dialogue_str_list = load_json_and_convert_dialogues()
    for idx, dialogue_str in enumerate(dialogue_str_list, start=1):
        # if idx<=4:
        #     continue
        SMARTHOMEMEMORY.extract_and_update(dialogue_record=dialogue_str)
        # SMARTHOMEMEMORY.update_general_preferences(dialogue_record=dialogue_str)
        # print(SMARTHOMEMEMORY.general_preferences)
        # SMARTHOMEMEMORY.update_home_layout(dialogue_record=dialogue_str)
        # print(SMARTHOMEMEMORY.home_layout)

if __name__ == "__main__":
    # SMARTHOMEMEMORY.init_memory_for_entity()
    # SMARTHOMEMEMORY.init_memory_for_device()
    # SMARTHOMEMEMORY._save_init_device_fact_to_vector_db()
    # SMARTHOMEMEMORY.init_memory_for_entity()

    #todo 进行到【对话】\n        用户：播放音乐\nAI：已为您打开音箱，播放音乐。\n用户：我一般都听周杰伦的
    # 这部分还剩家庭设备布局未更新

    update_convert_dialogues()

    pass