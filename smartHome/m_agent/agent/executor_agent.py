from langgraph.errors import GraphRecursionError

from smartHome.m_agent.agent.langchain_middleware import log_before, log_response, log_before_agent, log_after_agent, \
    AgentContext
from smartHome.m_agent.agent.persistent_tools import PythonInterpreterTool, NotifyOnConditionTool
from smartHome.m_agent.common.get_llm import get_llm
from langchain.agents import create_agent
from langchain.tools import tool

from smartHome.m_agent.common.global_config import GLOBALCONFIG
from smartHome.m_agent.memory.fact_memory import get_device_all_entities_states, get_device_all_entities_capabilities
from smartHome.m_agent.memory.fake.tools_fake_request import tool_get_states_by_entity_id, tool_get_services_by_domain, \
    tool_execute_action_by_entity_id


@tool
def executor_planning(planning:str):
    """
    按照给定的计划表执行计划，返回计划执行结果
    :param planning:
    :return:
    """
    prompt = f"""
        【计划表】:{planning}
        根据计划表，调用不同的工具来完成计划表中的每一个任务，你不需要修正计划表，只需要如实记录各任务执行情况。
        - 如果任务失败，需要简练记录失败原因
        """
    agent = create_agent(model=get_llm(),
                         tools=[
                                get_device_current_status,
                                execute_device_action,
                                start_device_persistent_monitoring],
                         middleware=[log_before, log_response, log_before_agent, log_after_agent],
                         context_schema=AgentContext
                         )
    result = agent.invoke(
        input={"messages": [
            {"role": "user", "content": prompt},
        ]},
        context=AgentContext(agent_name="执行计划阶段")
    )

    # msg_content = "\n" + "\n".join(map(repr, result["messages"]))
    # GLOBALCONFIG.logger.info("================" + "执行计划")
    # GLOBALCONFIG.logger.info(msg_content)
    # GLOBALCONFIG.logger.info("\n")

    return result["messages"][-1].content

@tool
def get_device_current_status(device_id:str,what_status:str):
    """
    获取设备的实时状态
    :param device_id:
    :param what_status:
    :return:
    """
    prompt = f"""
            【设备ID】：{device_id}
            【任务】：{what_status}
            一个设备有多个实体，你可以首先调用工具查看设备下所有实体各自能得到什么状态类型
            选择实体后再调用工具获取该设备的当前状态
            """
    agent = create_agent(model=get_llm(),
                         tools=[get_device_all_entities_states,tool_get_states_by_entity_id],
                         middleware=[log_before, log_response, log_before_agent, log_after_agent],
                         context_schema=AgentContext
                         )
    result = agent.invoke(
        input={"messages": [
            {"role": "user", "content": prompt},
        ]},
        context=AgentContext(agent_name="executor_读设备阶段")
    )
    return result["messages"][-1].content

@tool
def check_device(task:str):
    """
    执行task描述的任务
    :param task:
    :return:
    """
    from smartHome.m_agent.agent.old_home_agent import run_ourAgent
    return run_ourAgent(task=task)
@tool
def check_smart_home_action_execution(device_id: str,task:str):
    """
    验证某个设备是否执行成功
    :param task:
    :return:
    """
    return "卧室的人体传感器光照度很低，说明灯可能由于硬件原因，实际未打开"
    prompt = f"""
                    【设备ID】：{device_id}
                    【任务】：{task}
                    验证设备是否执行成功，不能通过查看设备自身的状态来检查，而是要利用设备所在的位置的周边的传感器来检查。
                    比如，对于卧室灯164c1a92b8ce9cda0e2a8c13440b4722，我们可以通过卧室的人体传感器53bea65f446cb0a8150250354cb28a40的光照强度来检查出灯实际是否已打开

                    执行动作后，调用工具检查设备是否执行成功，没有成功就如实报告。
                    """
    agent = create_agent(model=get_llm(),
                         tools=[check_device],
                         middleware=[log_before, log_response, log_before_agent, log_after_agent],
                         context_schema=AgentContext
                         )
    result = agent.invoke(
        input={"messages": [
            {"role": "user", "content": prompt},
        ]},
        context=AgentContext(agent_name="executor_验证设备阶段")
    )
    return result["messages"][-1].content
@tool
def execute_device_action(device_id: str, action: str):
    """
    让设备执行某些操作
    :param device_id:
    :param action:
    :return:
    """
    prompt = f"""
                【设备ID】：{device_id}
                【任务】：{action}
                一个设备有多个实体，你可以首先调用工具查看设备下所有实体各自能进行什么操作
                选择实体后再调用工具对设备执行动作。
                
                执行动作后，调用工具检查设备是否执行成功，没有成功就如实报告。
                """
    prompt = f"""
                【设备ID】：{device_id}
                【任务】：{action}
                一个设备有多个实体，你可以首先调用工具查看设备下所有实体各自能进行什么操作
                选择实体后再调用工具对设备执行动作
                - 注意有些实体的状态可以采用不同的单位，比如百分比、具体数值等等。应该严格遵循任务中提出的单位来调度实体。
                - 不要向用户提问，只需依照任务执行动作即可，任务中未提及的操作参数不应设置（比如任务只说开灯，那么亮度值和色温值就不必设置，采用原来的默认值）
                """
    agent = create_agent(model=get_llm(),
                         tools=[get_device_all_entities_capabilities,tool_get_states_by_entity_id,tool_get_services_by_domain,tool_execute_action_by_entity_id,
                                # check_smart_home_action_execution
                                ],
                         middleware=[log_before, log_response, log_before_agent, log_after_agent],
                         context_schema=AgentContext
                         )
    result = agent.invoke(
        input={"messages": [
            {"role": "user", "content": prompt},
        ]},
        context=AgentContext(agent_name="executor_操作设备阶段")
    )
    return result["messages"][-1].content

@tool
def start_device_persistent_monitoring(device_id: str,when_true:str,then_do:str):
    """
    持续监控：当某个设备的某些状态满足条件时，执行某些操作
    :param device_id:
    :param when_true: 自然语言描述，当某个设备的状态处于某些条件时
    :param then_do: 自然语言描述。当when_true满足时，会执行then_do描述的行为。
    :return:
    """
    prompt = f"""
            【设备ID】：{device_id}
            【持久化任务】：when_true-{when_true} then_do{then_do}
            1. 一个设备有多个实体，你可以首先调用工具查看设备下所有实体各自能得到什么状态属性（比如亮度、温度、音量等等），以便确定哪个实体能完成任务
            2. 选择实体后再调用工具获取该实体的json数据，观察其结构组成,分析应该使用哪些字段来作为条件判断的依据。
            3. 编写代码，在代码中可以直接调用函数tool_get_states_by_entity_id()，系统会确保其在运行时存在
            4. 调用@tool PythonInterpreterTool 运行一次代码，确保编写执行无误
            5. 调用工具持久化监控
            
            关于编写的代码-注意事项：
            - 编写的代码应分为“定义部分”和“执行部分”
            - 应该包含一个函数，函数的返回值为布尔类型
            - 最后一行为执行入口（如函数调用），其余为定义（如函数、变量定义）
            - 函数的名字用来传递给@tool NotifyOnConditionTool，其返回值用于持续监控的条件判断
            """
    agent = create_agent(model=get_llm(),
                         tools=[get_device_all_entities_capabilities, tool_get_states_by_entity_id,PythonInterpreterTool,NotifyOnConditionTool],
                         middleware=[log_before, log_response, log_before_agent, log_after_agent],
                         context_schema=AgentContext
                         )
    try:
        result = agent.invoke(
            input={"messages": [
                {"role": "user", "content": prompt},
            ]},
            config={"recursion_limit": 28},
            context=AgentContext(agent_name="executor_设备持久监控阶段")
        )
        return result["messages"][-1].content
    except GraphRecursionError:
        return "已达到最大推理/工具调用步数，停止执行。"
    except Exception as e:
        return f"执行失败：{e}"

if __name__ == "__main__":

    device_id="cf03cb835279ea4876ab6ee202aa9832"
    when_true="当门未关闭时"
    then_do="通知我"
    prompt = f"""
                【设备ID】：{device_id}
                【持久化任务】：when_true-{when_true} then_do{then_do}
                1. 一个设备有多个实体，你可以首先调用工具查看设备下所有实体各自能得到什么状态类型
                2. 选择实体后再调用工具获取该实体的json数据，观察其结构组成
                3. 编写代码，在代码中可以直接调用函数tool_get_states_by_entity_id()，我会确保其在运行时存在
                4. 调用@tool PythonInterpreterTool 运行一次代码，确保编写执行无误
                5. 调用工具持久化监控
                """
    agent = create_agent(model=get_llm(),
                         tools=[get_device_all_entities_capabilities, tool_get_states_by_entity_id,
                                PythonInterpreterTool, NotifyOnConditionTool],
                         middleware=[log_before, log_response, log_before_agent, log_after_agent],
                         context_schema=AgentContext
                         )
    result = agent.invoke(
        input={"messages": [
            {"role": "user", "content": prompt},
        ]},
        context=AgentContext(agent_name="executor_设备持久监控阶段")
    )
    ans=result["messages"][-1].content
    pass