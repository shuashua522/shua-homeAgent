import json
import os

from smartHome.m_agent.agent.langchain_middleware import log_before, log_response, log_before_agent, log_after_agent, \
    AgentContext
from smartHome.m_agent.common.get_llm import get_llm
from langchain.agents import create_agent
from langchain.tools import tool

from smartHome.m_agent.memory.device_fact_const import DEVICEBASECONST
from smartHome.m_agent.memory.fact_memory import SMARTHOMEMEMORY
from smartHome.m_agent.memory.vector_device import retrieve_content_from_db


@tool
def query_tool(query:str):
    """
    从记忆中检索出与query有关的信息。
    注意：**本工具无法得知设备的实时状态信息。**
    对同一问题，一般只需调用该方法一次便能从记忆库中检索出关于其的所有有用信息。
    如果没有找到，很可能是记忆库中并没有关于query的信息。
    :param planning:
    :return:
    """
    # device_str = extract_device_ids_and_names()
    device_ids_and_names_str = DEVICEBASECONST.device_ids_and_names
    prompt = f"""
        你需要先思考对于"{query}",目前还应该获取什么信息，然后调用检索工具从记忆库中获取相关记忆。
        如果记忆库中，没有相关消息，那么你需要结合现有信息推断是否能回答问题，如果不能，直接回复没有相关记忆。      
        
        注意：记忆库中不会包含设备的实时状态
        """
    # 下面是参考信息(如果能利用下面信息作答，那么就没必要再去记忆库检索，记忆库中包含的是各个设备的属性、功能、设备独有的偏好、设备的特定信息）：
    #         [目前家庭中的所有设备简要]：{device_ids_and_names_str}
    #         [用户的通用偏好（不会存储特定与某个设备的偏好）]：{SMARTHOMEMEMORY.general_preferences}
    #         [用户的家庭设备布局]：{SMARTHOMEMEMORY.home_layout}
    agent = create_agent(model=get_llm(),
                         tools=[retrieval_db_tool],
                         middleware=[log_before, log_response, log_before_agent, log_after_agent],
                         context_schema=AgentContext
                         )
    result = agent.invoke(
        input={"messages": [
            {"role": "system", "content": prompt},
        ]},
        context=AgentContext(agent_name="查询记忆_反思阶段")
    )
    return result["messages"][-1].content

@tool
def retrieval_db_tool(query:str):
    """
    从记忆中检索出与query有关的信息。
    query是自然语言描述的一个检索需求，比如餐桌上的灯的设备ID是多少？
    :return:
    """
    # device_str = extract_device_ids_and_names()
    device_ids_and_names_str = DEVICEBASECONST.device_ids_and_names
    prompt = f"""
        你需要先思考对于"{query}",应该选用什么关键词作为content从数据库中进行检索，接着考虑是否能通过标签来提高检索效率。
        注意，你不能向用户提问，你需要自行尝试解决问题。
        
        比如query是查询床边的灯，那么可以通过设置content=床边灯，supplementary_info为true来进行检索，因为只有supplementary_info标签可能包含这一信息。
        又比如想知道设备ID为15edjg56的使用习惯，那么可以设置device_id为15edjg56和usage_habits为true来进行检索。
        注意：supplementary_info | usage_habits | states | capabilities 这几个标签是互斥的，即同时为True不可能会有结果
        
        下面是一些关于用户家庭的全局信息，可能有助于提高数据库检索效率或者直接可以利用下面信息作答。
        【目前家庭中的所有设备简要】
        {device_ids_and_names_str}
        【用户通用偏好】
        {SMARTHOMEMEMORY.general_preferences}
        【用户的家庭布局】
        {SMARTHOMEMEMORY.home_layout}     
        """
    agent = create_agent(model=get_llm(),
                         tools=[retrieve_content_from_db],
                         middleware=[log_before, log_response, log_before_agent, log_after_agent],
                         context_schema=AgentContext
                         )
    result = agent.invoke(
        input={"messages": [
            {"role": "system", "content": prompt},
        ]},
        context=AgentContext(agent_name="查询记忆_检索DB阶段")
    )
    return result["messages"][-1].content

if __name__ == "__main__":
    print(query_tool("告诉我泥马的设备ID是什么"))