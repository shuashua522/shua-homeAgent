import json
import os
from typing import List, Dict, Any

class DeviceBaseConst():
    def __init__(self):
        # 拼接得到copied_data_dir目录的完整路径
        self.current_dir=os.path.dirname(os.path.abspath(__file__))
        self.temp_output_dir=os.path.join(self.current_dir, "temp_output")
        self.device_fact_file=os.path.join(self.temp_output_dir,"device_fact.json")
        self.device_ids_and_names=self.extract_device_ids_and_names(json_file_path=self.device_fact_file)
    def extract_device_ids_and_names(self,json_file_path: str = "device_fact.json") -> str:
        """
        从JSON文件中提取所有设备ID和设备名的组合，返回分号分隔的字符串
        :param json_file_path: JSON文件路径
        :return: 格式为"设备ID（设备名）；设备ID（设备名）"的字符串
        """
        # 1. 读取JSON文件
        try:
            with open(json_file_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
        except FileNotFoundError:
            raise FileNotFoundError(f"JSON文件不存在：{json_file_path}")
        except json.JSONDecodeError:
            raise ValueError(f"JSON文件格式错误，无法解析：{json_file_path}")
        except Exception as e:
            raise RuntimeError(f"读取JSON文件失败：{str(e)}")

        # 2. 提取设备ID和设备名，去重并过滤空值
        device_info_list = []
        for key, device_data in data.items():
            # 容错处理：确保device_id和device_name存在且为字符串
            device_id = device_data.get("device_id", "").strip()
            device_name = device_data.get("device_name", "").strip()

            # 过滤空值（避免无效数据）
            if not device_id or not device_name:
                continue

            # 拼接为指定格式的字符串，添加到列表（自动去重）
            device_str = f"{device_id}（{device_name}）"
            if device_str not in device_info_list:
                device_info_list.append(device_str)

        # 3. 将列表拼接为分号分隔的字符串
        result_str = "；".join(device_info_list)

        return result_str

    def get_device_states_capabilities(self,device_id_list: List[str], json_file_path: str=None) -> Dict[str, Dict[str, Any]]:
        """
        根据设备ID列表和JSON文件路径，提取设备的状态、能力信息，形成字典
        返回格式：{设备ID: {"states": 状态信息, "capabilities": 能力信息}, ...}

        Args:
            device_id_list: 设备ID列表，如 ["cf03cb835279ea4876ab6ee202aa9832", ...]
            json_file_path: JSON文件的完整路径

        Returns:
            以设备ID为键，值为包含states、capabilities的字典

        Raises:
            FileNotFoundError: JSON文件不存在时抛出
            json.JSONDecodeError: JSON文件格式错误时抛出
        """
        result_dict = {}
        if json_file_path is None:
            json_file_path=self.device_fact_file
        try:
            # 读取并解析JSON文件
            with open(json_file_path, 'r', encoding='utf-8') as f:
                device_data = json.load(f)

            # 遍历设备ID列表，提取目标字段（仅states和capabilities）
            for device_id in device_id_list:
                if device_id in device_data:
                    # 只提取states和capabilities，去掉冗余的device_id
                    result_dict[device_id] = {
                        "states": device_data[device_id].get("states"),
                        "capabilities": device_data[device_id].get("capabilities")
                    }
                else:
                    # 设备ID不存在时，states和capabilities设为None
                    result_dict[device_id] = {
                        "states": None,
                        "capabilities": None
                    }
                    print(f"警告：设备ID {device_id} 未在JSON文件中找到")

        except FileNotFoundError:
            raise FileNotFoundError(f"错误：找不到指定的JSON文件 {json_file_path}")
        except json.JSONDecodeError:
            raise json.JSONDecodeError("错误：JSON文件格式不正确", json_file_path, 0)

        return result_dict



DEVICEBASECONST=DeviceBaseConst()

if __name__ == "__main__":
    # print(DEVICEBASECONST.device_ids_and_names)
    print(DEVICEBASECONST.get_device_states_capabilities(["31ae92d8a163d77f8d6a5741c0d1b89c","d914ad946380fb5987bc7ff313bb0a45"]))