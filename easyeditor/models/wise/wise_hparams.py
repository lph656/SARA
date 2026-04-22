from dataclasses import dataclass
from typing import List, Union
from ...util.hparams import HyperParams
import yaml


@dataclass
class WISEHyperParams(HyperParams):
    # --- 1. 必填参数 (无默认值) ---
    # Experiments
    edit_lr: float  # 学习率
    n_iter: int # 迭代次数
    # Method
    objective_optimization: str # 目标函数优化策略
    mask_ratio: float   # 掩码比例
    alpha: float    # act_margin[0]
    beta: float  # act_margin[1]
    gamma: float  # act_margin[2]
    act_ratio: float    # 激活阈值
    merge_freq: int # 合并频次
    retrieve: bool  # 检索机制
    replay: bool    # 经验重放
    save_freq: Union[int, None] # 保存频率
    merge_alg: str  # 合并算法
    norm_constraint: float  # 范数约束

    # Module templates
    inner_params: List[str] # 需要被编辑的模型内部参数名称列表
    weights: Union[float, None] # 权重参数
    densities: Union[float, None]   # 密度参数

    device: int # GPU id
    alg_name: str   # 算法名
    model_name: str # 模型名称

    # --- 2. 选填参数 (有默认值) ---
    # Defaults
    batch_size: int = 1     # batch_size
    max_length: int = 30    # 最大生成长度
    window_size: int = 3
    model_parallel: bool = False    # 是否使用模型并行
    use_chat_template: bool = False # 是否使用聊天模板
    sequential_edit: bool = False   # 是否顺序执行多次编辑
    
    # --- 【创新点：语义锚点阈值】 ---
    cosine_threshold: float = 0.8  # 默认阈值，可在 yaml 中覆盖 
    # SOAR-v2 consistency regularization
    consistency_lambda: float = 0.0
    
    # Save and Load
    save_path: str = None   # 保存路径
    load_path: str = None   # 加载路径

    @classmethod
    def from_hparams(cls, hparams_name_or_path: str):
        if '.yaml' not in hparams_name_or_path:
            hparams_name_or_path = hparams_name_or_path + '.yaml'

        with open(hparams_name_or_path, "r") as stream:
            config = yaml.safe_load(stream)
            config = super().construct_float_from_scientific_notation(config)

        assert config['merge_freq'] % config['save_freq'] == 0, 'merge_freq need to be divisible by save_freq (like 1000 / 500)'
        assert len(config['act_margin']) == 3
        config['alpha'], config['beta'], config['gamma'] = config['act_margin'][0], config['act_margin'][1], config['act_margin'][2]
        config.pop('act_margin')

        assert (config and config['alg_name'] == 'WISE'), \
            f'WISEHyperParams can not load from {hparams_name_or_path}. alg_name is {config["alg_name"]}'
        # 将 config 字典解包成参数，返回一个WISEHyperParams对象
        return cls(**config)
