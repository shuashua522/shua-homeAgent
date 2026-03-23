from langchain.agents import create_agent

from langchain.chat_models import init_chat_model
from langchain_core.callbacks import CallbackManager

from smartHome.m_agent.agent.langchain_middleware import AgentContext, log_before, log_response, log_before_agent, \
    log_after_agent
from smartHome.m_agent.common.global_config import GLOBALCONFIG
from pydantic import BaseModel, Field
from typing import List  # 推荐导入List，规范类型注解

class DeviceInfo(BaseModel):
    """单个智能家居设备的完整信息模型（包含ID、名称、选择理由）"""
    device_id: str = Field(
        description="设备唯一标识ID",
        examples=["31ae92d8a163d77f8d6a5741c0d1b89c"]
    )
    device_name: str = Field(
        description="设备名称",
        examples=["客厅智能吸顶灯"]
    )

class DeviceIdList(BaseModel):
    """多个智能家居设备的事实性信息列表模型"""
    devices: List[DeviceInfo] = Field(
        default=[],
        description="所有候选设备的完整信息列表（ID、名称）",
        examples=[
            [
                {
                    "device_id": "31ae92d8a163d77f8d6a5741c0d1b89c",
                    "device_name": "客厅智能吸顶灯",
                },
                {
                    "device_id": "31ae92d8a163d77f8d6a54856d1b89c",
                    "device_name": "卧室智能窗帘",
                }
            ]
        ]
    )

def get_llm():
    # max_tokens: int = 1000
    provider=GLOBALCONFIG.provider
    model = GLOBALCONFIG.model
    base_url = GLOBALCONFIG.base_url
    api_key = GLOBALCONFIG.api_key

    llm = init_chat_model(
        model=model,
        model_provider="openai",
        api_key=api_key,
        base_url=base_url,
        temperature=0,
        # max_tokens=max_tokens  # 配置max_tokens
    )
    return llm

info_str="""
卧室灯的设备ID是w458712i，
t87934s是房间台灯。
"""
prompt = f"""
    【文本】：{info_str}
    结构化输出文本中的设备信息
    """
agent = create_agent(model=get_llm(),
                     tools=[
                            # query_tool,
                            # ask_human
                            ],
                     response_format=DeviceIdList,
                     middleware=[log_before, log_response, log_before_agent, log_after_agent],
                     context_schema=AgentContext
                     )
result = agent.invoke(
    input={"messages": [
        {"role": "user", "content": prompt},
    ]},
    context = AgentContext(agent_name="home_过滤节点")
)

deviceInfoList = result["structured_response"]
# # 无缩进（紧凑格式，适合传输/存储）
# json_str_compact = deviceInfoList.model_dump_json()
# # 带缩进（美化格式，适合调试/查看）
# json_str_pretty = deviceInfoList.model_dump_json(indent=4)
# ans=result["messages"][-1].content
print(deviceInfoList)
"""
根因大概率不是 DeviceIdList，而是你这次 agent.invoke() 传进去的 messages 里只有一条 system，没有真正的 user 消息。

LangChain 的 create_agent 文档里，system_prompt 应该通过 create_agent(..., system_prompt=...) 传；而真正调用时，invoke 里要传新的用户消息，官方示例也是 {"messages": [{"role": "user", "content": "..."}]}。

同时，Gemini 的 OpenAI 兼容文档示例里，messages 也都是带实际用户内容的；底层原生接口报错 GenerateContentRequest.contents: contents is not specified，基本就是转换后没有拿到有效的对话内容。
"""