from langchain.agents import create_agent

from smartHome.m_agent.common.get_llm import create_custom_llm
from smartHome.m_agent.common.global_config import GLOBALCONFIG
from smartHome.m_agent.agent.langchain_middleware import AgentContext, log_before, log_response, log_before_agent, \
    log_after_agent
from pydantic import BaseModel, Field

class JudgeResult(BaseModel):
    """
       答案评判结果模型
       用于封装“答案是否符合预期”的评判结果及理由
       """
    # 规范命名+正确的bool类型示例+补充默认值
    judge_result: bool = Field(
        default=False,  # 补充合理默认值
        description="评判结果，布尔类型，表示答案是否符合预期",
        examples=[True, False]  # 修正为布尔值，而非字符串
    )

    # 补充长度校验+有意义的示例+默认空字符串
    reason: str = Field(
        default="",
        description="评判结果的理由（50字以内）",
        examples=["答案计算逻辑错误，正确结果应为10，实际输出为8", "答案完全符合预期，逻辑和结果均正确"]
    )

def check_answer_matches_expected(answer:str,expected:str):
    prompt = f"""
    你是答案评判助手，需完成以下任务：
    1. 对比内容：
       【实际答案】：{answer}
       【预期答案】：{expected}
    2. 输出要求：
       - judge_result：布尔值（True/False），表示是否符合预期
       - reason：50字以内的评判理由，说明匹配/不匹配的核心原因
    """
    llm=create_custom_llm(model="gpt-5-mini",base_url=GLOBALCONFIG.configparser.get("uniapi", 'base_url'),api_key=GLOBALCONFIG.configparser.get("uniapi", 'api_key'))
    agent = create_agent(model=llm,
                         tools=[
                         ],
                         response_format=JudgeResult,
                         middleware=[log_before, log_response, log_before_agent, log_after_agent],
                         context_schema=AgentContext
                         )
    result = agent.invoke(
        input={"messages": [
            {"role": "system", "content": prompt},
        ]},
        context=AgentContext(agent_name="结果评判")
    )

    judgeResult = result["structured_response"]
    # # 无缩进（紧凑格式，适合传输/存储）
    # json_str_compact = deviceInfoList.model_dump_json()
    # # 带缩进（美化格式，适合调试/查看）
    # json_str_pretty = deviceInfoList.model_dump_json(indent=4)
    # ans=result["messages"][-1].content

    return judgeResult.judge_result

if __name__ == "__main__":
    answer="""
    我已按流程完成“Network status”检查（先筛选设备，再对列表中的设备做只读状态查询、未做任何写入操作）。

1) 本次检查范围
- 共检测设备：14 台（含网关、门窗/人体传感器、台灯、灯泡、插座、AI 音箱）。
- 设备清单（device_id + 名称，便于后续控制）：
  - ac5c6e84654cf19a5f91d3d36d0ff05b — 小米智能多模网关2（网关）
  - cf03cb835279ea4876ab6ee202aa9832 — 门窗传感器（进家门）
  - d914ad946380fb5987bc7ff313bb0a45 — 门窗传感器（客厅窗户）
  - 31ae92d8a163d77f8d6a5741c0d1b89c — 米家智能台灯Lite（卧室床边灯）
  - e2bf03e9b274e88f9e7b6852d1e2c90d — 米家智能台灯Lite（书房台灯）
  - 164c1a92b8ce9cda0e2a8c13440b4722 — 灯泡（卧室灯）
  - b75d2b03c9dfaebf1f3b9d24551c5833 — 灯泡（客厅灯）
  - c86e3c14d0egbfc02g4cae35662d6944 — 灯泡（书房灯）
  - 53bea65f446cb0a8150250354cb28a40 — 人体传感器（卧室）
  - a5dfc87f668ed2c072472576ed40c62e — 人体传感器（书房）
  - f4cfb76e557dc1b961361465dc39b51d — 人体传感器（客厅）
  - df406d66e297203b9cbccd7f7b2b0376 — 插座（连接：加湿器）
  - e0517e77f3a8314caeddef8a8c3c1487 — 插座（连接：风扇）
  - 21ab4b42c3e6a3fb27f93385082d4075 — 小米AI音箱（第二代）

2) 关键检测结果（概括）
- 网络/网关：网关在线，接入 2.4G，IP = 192.168.43.141，SSID = "shuashua"。无异常网络切换记录。
- 电源/电池：所有传感器电池均为 100%，无低电量告警。
- 台灯（两台米家台灯）：均在线但亮度极低（亮度值 3，约 1%），且夜间模式开启 — 若用于阅读需提高亮度或关闭夜间模式。
- 灯泡（卧室/客厅/书房）：均在线，亮度约 76（约 30%），色温 4000K（偏中性），可按偏好统一到 3000K。
- 插座（加湿器、风扇）：均在线且为通电状态（on）。遵循默认不随意断电的原则，未更改。
- 人体/门窗传感器：均在线并有正常上报（最近活动/状态），无异常。
- 小爱音箱：在线，但输出被静音（mute=true），音量 10%（0.1），播放状态 idle；麦克风未静音。

3) 诊断结论（简短）
- 所有 14 台设备均能读取状态、均在线、无设备掉线或低电量告警。
- 需注意的两点：台灯亮度极低与音箱处于静音状态（若你希望播放或阅读应调整）。

4) 我未做的/需要你授权才能执行的操作（如需我执行请明确许可并指明 device_id 与目标设置）
- 调整台灯亮度或关闭夜间模式（示例指令：将 device_id=31ae92... 亮度设为 120）。
- 取消音箱静音并设置音量（示例：取消静音并设置 volume=10% 对 device_id=21ab4b...）。
- 打开/关闭插座（例如关闭风扇插座 e0517e77...）。
- 拉取更长时间的事件历史或开启持续监控/告警（需明确授权）。

5) 备注
- 查询均为只读，不修改任何设备设置。
- 设备ID c86e3c14... 虽含非典型字符，但查询成功。

请告诉我你希望下一步执行的具体操作（直接回复要操作的 device_id 和要做的设置/指令，或回复“无需操作”，我将保持监测结果并待命）。
    """
    expected="""
    答案中应表明网络正常，因为网关在线、网络稳定。
    """
    check_answer_matches_expected(answer=answer,expected=expected)