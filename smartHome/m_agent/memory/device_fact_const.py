import json
import os


class DeviceBaseConst():
    def __init__(self):
        # 拼接得到copied_data_dir目录的完整路径
        self.current_dir=os.path.dirname(os.path.abspath(__file__))
        self.copied_data_dir=os.path.join(self.current_dir, "copied_data_dir")
        self.device_ids_and_names=self.extract_device_ids_and_names(json_file_path=os.path.join(self.copied_data_dir,"device_fact.json"))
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

DEVICEBASECONST=DeviceBaseConst()

if __name__ == "__main__":
    print(DEVICEBASECONST.device_ids_and_names)