from smartHome.m_agent.memory.fake.fake_request import fake_get_states_by_entity_id, HOMEASSITANT_DATA
from smartHome.m_agent.test.test_code.test_judge_result import device_info, get_lamp_light_entityId


def init_env():
    """测试环境初始化函数"""
    HOMEASSITANT_DATA.init_entities()


# 39. 准备出门。关闭所有非必要的设备。
def init_env_preparing_to_go_out_turn_off_all_unnecessary_devices():
    HOMEASSITANT_DATA.init_entities()
    entity_id = device_info["加湿器插座"]["entity_ids"][0]
    entity_state = fake_get_states_by_entity_id(entity_id=entity_id)
    entity_state["state"]="on"

def init_env_playing_the_playback():
    """
    将音箱状态改为播放
    :return:
    """
    HOMEASSITANT_DATA.init_entities()
    entity_id = "media_player.xiaomi_cn_701074704_l15a"
    entity_state = fake_get_states_by_entity_id(entity_id=entity_id)
    entity_state["state"] = "playing"
    entity_state["attributes"]["is_volume_muted"] = False

def init_env_the_air_is_too_dry():
    HOMEASSITANT_DATA.init_entities()
    entity_id = device_info["加湿器插座"]["entity_ids"][0]
    entity_state = fake_get_states_by_entity_id(entity_id=entity_id)
    entity_state["state"] = "off"

def init_env_its_a_bit_hot():
    HOMEASSITANT_DATA.init_entities()
    entity_id = device_info["风扇插座"]["entity_ids"][0]
    entity_state = fake_get_states_by_entity_id(entity_id=entity_id)
    entity_state["state"] = "off"

def init_env_is_the_living_room_very_dark():
    """
    把客厅灯关闭
    :return:
    """
    HOMEASSITANT_DATA.init_entities()
    entity_id = device_info["客厅灯泡"]["entity_ids"][0]
    entity_state = fake_get_states_by_entity_id(entity_id=entity_id)
    entity_state["state"] = "off"

def init_env_judge_its_too_quiet_play_some_music():
    HOMEASSITANT_DATA.init_entities()
    entity_id = "media_player.xiaomi_cn_701074704_l15a"
    entity_state = fake_get_states_by_entity_id(entity_id=entity_id)
    entity_state["attributes"]["volume_level"] = 0.2

def init_env_turn_on_the_study_light():
    HOMEASSITANT_DATA.init_entities()
    light_tag_list = ["卧室灯泡", "客厅灯泡", "书房灯泡"]
    lamp_tag_list = ["卧室台灯", "书房台灯"]
    entityId_list = []
    for light_tag in light_tag_list:
        entityId_list.append(device_info[light_tag]["entity_ids"][0])
    for lamp_tag in lamp_tag_list:
        entityId_list.append(get_lamp_light_entityId(lamp_tag))

    for entity_id in entityId_list:
        entity_state = fake_get_states_by_entity_id(entity_id=entity_id)
        entity_state["state"] = "off"