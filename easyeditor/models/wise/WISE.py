import copy
import random

import torch
from torch.nn import functional as F
from .utils import parent_module, brackets_to_periods, EarlyStopMeter, EditingMeanAct
import transformers
import numpy as np
from torch import Tensor
from torch.nn import CrossEntropyLoss
from transformers.activations import ACT2FN
from .merge import slerp, GTA, linear
import torch.nn as nn
import gc
from .utils import find_sublist_start_index

merge_dict = {
    'slerp': slerp(),
    'ties': GTA('magnitude', 'sum', normalize=True),
    'magnitude_norm': GTA('magnitude', None, normalize=True),
    'magnitude': GTA('magnitude', None, normalize=False),
    'sign': GTA(None, 'sum', normalize=True),
    'dare_ties': GTA('rescaled_random', 'sum'),
    'dare_linear': GTA('random', None),
    'linear': linear()
}

edit_history = []
merge_group_edit_history = []

# baseline
def euc(query, key, config, act_mask=None, infer=False):
    # Euclidean distance

    act_fn = ACT2FN[config.hidden_act]
    l2_norm = torch.norm(act_fn(key) - act_fn(query), dim=-1)
    if l2_norm.dim() == 1:
        l2_norm = l2_norm.unsqueeze(0)
    if infer and l2_norm.size(1) > 100:
        topk = torch.topk(l2_norm, k=1, largest=True)
        return topk.values.mean()

    if act_mask is not None:
        return torch.sum(l2_norm * act_mask, dim=1) / torch.sum(act_mask, dim=1)
    else:
        return torch.mean(l2_norm, dim=-1)


class WISE(torch.nn.Module):
    def __init__(self, config, model, device):
        super(WISE, self).__init__()
        self.config = config
        # 将传入的配置和模型保存为类成员
        self.model = model
        self.config = config

        # 尝试从模型配置中获取激活函数类型
        if hasattr(self.model.config, 'hidden_act'):
            self.config.hidden_act = self.model.config.hidden_act
        elif hasattr(self.model.config, 'activation_function'):
            self.config.hidden_act = self.model.config.activation_function
        # self.tokenizer = model.tokenizer
        # 从超参数中提取需要编辑的目标层字符串
        layer = config.inner_params[0]
        self.device = device
        self.adapter_layer = None
        self.original_layer = None

        # --- ensure proper formatting (WISE edits weights matrices) ---
        # 定义权重和偏置的后缀
        suffixes = [".weight", ".bias"]
        # 如果路径以.weight结尾，则去掉它，只保留模块路径
        self.layer = layer.rsplit(".", 1)[0] if any(layer.endswith(x) for x in suffixes) else layer

        # 全模型冻结
        for n, p in self.model.named_parameters():
            p.requires_grad = False

        # 权重转置逻辑
        if isinstance(self.model, transformers.models.gpt2.modeling_gpt2.GPT2LMHeadModel):
            transpose = False
        else:
            transpose = True

        # --- Add WISE to chosen layers ---
        # 调用工具函数找到目标层所在的父模块
        self.edit_module = parent_module(self.model, brackets_to_periods(self.layer))
        # 获取目标层在父模块中的名称
        self.layer_name = self.layer.rsplit(".", 1)[-1]
        # 获取当前模型中的原始的Linear层对象
        adapter_layer = getattr(self.edit_module, self.layer_name)

        # 如果是非顺序编辑：每次编辑都是独立的
        if not config.sequential_edit:
        # if type(adapter_layer) is not WISEAdapter:
            if type(adapter_layer) is WISEAdapter:
                base_layer = adapter_layer.original_layer
            else:
                base_layer = adapter_layer
            
            setattr(self.edit_module, self.layer_name, WISEAdapter(config, base_layer, transpose=transpose))
            self.original_layer = copy.deepcopy(base_layer)
            print(f"New weights successfully inserted into {layer}")
        # 如果是顺序编辑：知识需要累计
        # 只有当目标层还不是WISEAdapter时，才进行替换
        elif type(adapter_layer) is not WISEAdapter:
            # 将原来的线性层包装成一个具有额外逻辑的WISEAdapter模块
            setattr(self.edit_module, self.layer_name, WISEAdapter(config, adapter_layer, transpose=transpose))
            # 深拷贝原始层并保存起来
            self.original_layer = copy.deepcopy(adapter_layer)
            print(f"New weights successfully inserted into {layer}")
        
        # 强制执行Python垃圾回收
        gc.collect()
        # 清理PyTorch占用的显存
        torch.cuda.empty_cache()
        gc.collect()

    """
    # baseline
    def __call__(self, *args, **kwargs):
        if not self.config.retrieve:
            adapter = self.get_adapter_layer()
            if hasattr(adapter, 'editing') and not adapter.editing:
                if (not adapter.original_layer.weight.equal(adapter.new_weight)
                        and adapter.editing_total_cnt >= self.config.save_freq):
                    adapter.memory_weight.append(adapter.new_weight)

                if len(adapter.memory_weight) > 0 and adapter.editing_total_cnt >= self.config.save_freq:
                    print('length of memory is ', len(adapter.memory_weight), '!!!!!!')
                    adapter.merge_weight()
        # 1. 如果用户传入 model(batch)
        if len(args) == 1 and isinstance(args[0], dict):
            return self.model(args[0])
        # 2. 如果用户传入 model(batch=batch)
        elif "batch" in kwargs and isinstance(kwargs["batch"], dict):
            batch = kwargs.pop("batch")
            return self.model(**batch, **kwargs)
        # 3. 普通 HuggingFace 风格，如 model(input_ids=..., pixel_values=...)
        else:
            return self.model(**kwargs)
    """

    # SOAR
    def __call__(self, *args, **kwargs):
        # --- 【创新点：捕获并同步推理阶段的 input_ids】 ---
        input_ids = None
        if len(args) > 0 and isinstance(args[0], dict):
            input_ids = args[0].get("input_ids")
        elif "input_ids" in kwargs:
            input_ids = kwargs["input_ids"]
        elif "batch" in kwargs and isinstance(kwargs["batch"], dict):
            input_ids = kwargs["batch"].get("input_ids")
        
        if input_ids is not None:
            try:
                adapter = self.get_adapter_layer()
                adapter.current_input_ids = input_ids
            except:
                pass

        if not self.config.retrieve:
            adapter = self.get_adapter_layer()
            if hasattr(adapter, 'editing') and not adapter.editing:
                if (not adapter.original_layer.weight.equal(adapter.new_weight)
                        and adapter.editing_total_cnt >= self.config.save_freq):
                    adapter.memory_weight.append(adapter.new_weight)

                if len(adapter.memory_weight) > 0 and adapter.editing_total_cnt >= self.config.save_freq:
                    adapter.merge_weight()

        if len(args) == 1 and isinstance(args[0], dict):
            return self.model(args[0])
        elif "batch" in kwargs and isinstance(kwargs["batch"], dict):
            batch = kwargs.pop("batch")
            return self.model(**batch, **kwargs)
        else:
            return self.model(**kwargs)
    

    def reset_layer(self):
        layer = getattr(self.edit_module, self.layer_name)
        del layer
        setattr(self.edit_module, self.layer_name, self.get_adapter_layer().original_layer)

    def get_adapter_layer(self):
        adapter_layer = getattr(self.edit_module, self.layer_name)
        assert type(adapter_layer) is WISEAdapter, print('Adapter Layer is not added correctly....')
        return adapter_layer.to(self.model.device)

    # TODO: generation
    def generate(self, *args, **kwargs):
        setattr(eval(f"self.model.{self.layer}"), "key_id", -1)
        return self.model.generate(*args, **kwargs)
    
    """
    # baseline
    def edit(self, config, tokens, act_mask=None, deact_mask=None):
        global edit_history
        global merge_group_edit_history
        edit_history.append([{f"{k1}" : v1.to('cpu') for k1, v1 in tokens.items()}, False])
        last_prompt_token_loc = (tokens["labels"] == -100).sum(dim=-1) - 1

        setattr(eval(f"self.model.{self.layer}"), "training", True)
        setattr(eval(f"self.model.{self.layer}"), "editing", True)
        self.get_adapter_layer().set_parameter_tunable()
        if getattr(eval(f"self.model.{self.layer}"), "editing_total_cnt") % self.config.save_freq == 0:
            self.get_adapter_layer().generate_activation_mask(self.config.mask_ratio)

        loss_meter = EarlyStopMeter()
        for i in range(config.n_iter):
            if i == 0:
                optimizer = torch.optim.SGD([self.get_adapter_layer().new_weight], config.edit_lr, weight_decay=1e-5)

            ft_loss = self._cal_ft_loss(tokens, last_prompt_token_loc)
            act_loss = self._cal_activation_loss(self.get_adapter_layer().original_layer_output, self.get_adapter_layer().new_weight_layer_output,
                                                  config=config, act_mask=act_mask, deact_mask=deact_mask)
            loss = ft_loss + act_loss.to(ft_loss.device)

            if loss_meter.stop():
                self.get_adapter_layer().save_editing_activation()
                break
            if i == config.n_iter - 1:
                self.get_adapter_layer().save_editing_activation()
            
            if self.config.retrieve and self.get_adapter_layer().merge_cnt > 0 and self.config.replay:
                memory_loss = []
                for _ in merge_group_edit_history:
                    idx = 0
                    while True:
                        memo_input, is_used = _[idx]
                        if not is_used:
                            _[idx][1] = True
                            break
                        idx += 1
                        if idx == len(_): ## re Assign
                            for m in range(len(_)):
                                _[m][1] = False
                            idx = 0

                    memo_input = {f"{k1}" : v1.to(self.config.device) for k1, v1 in memo_input.items()}
                    self.model(**memo_input)

                    memory_act_loss = self._cal_memory_neg_activation_loss(self.get_adapter_layer().original_layer_output,
                                                    self.get_adapter_layer().new_weight_layer_output, config=config,
                                                    act_mask=act_mask, deact_mask=deact_mask)
                    memory_loss.append(memory_act_loss.to(ft_loss.device))
                    del memo_input
                neg_memo_loss = torch.stack(memory_loss).mean()
                loss += neg_memo_loss
                if len(edit_history) > 0:
                    memo_input = random.choice(edit_history)[0]
                    memo_input = {f"{k1}" : v1.to(self.config.device) for k1, v1 in memo_input.items()}
                    self.model(**memo_input)

                    pos_memo_loss = self._cal_memory_pos_activation_loss(self.get_adapter_layer().original_layer_output,
                                                    self.get_adapter_layer().new_weight_layer_output, config=config,
                                                    act_mask=act_mask, deact_mask=deact_mask)
                    del memo_input
                    loss += pos_memo_loss.to(ft_loss.device)
            # for replay Appendix B.3

            optimizer.zero_grad()
            loss.backward()
            self.get_adapter_layer().mask_new_weight_gradient()

            if self.config.retrieve and self.get_adapter_layer().merge_cnt > 0 and self.config.replay:
                print(
                    f"loss {np.round(loss.item(), 3)} = {np.round(ft_loss.item(), 3)} + {np.round(act_loss.item(), 3)} + {np.round(neg_memo_loss.item(), 3)} + {np.round(pos_memo_loss.item(), 3)}"
                )
            else:
                print(
                    f"loss {np.round(loss.item(), 3)} = {np.round(ft_loss.item(), 3)} + {np.round(act_loss.item(), 3)}"
                )

            optimizer.step()
            loss_meter.update(loss.item())

            if type(self.config.norm_constraint) is float:
                self._norm_constraint(self.config.norm_constraint)

        setattr(eval(f"self.model.{self.layer}"), "editing", False)
        setattr(eval(f"self.model.{self.layer}"), "training", False)
        editing_total_cnt = getattr(eval(f"self.model.{self.layer}"), "editing_total_cnt") + 1
        setattr(eval(f"self.model.{self.layer}"), "editing_total_cnt", editing_total_cnt)
        
        if self.config.save_freq is not None and editing_total_cnt % self.config.save_freq == 0:
            self.get_adapter_layer().save_weight()
            print(f'Add New Weight to Memory...')
        if editing_total_cnt % self.config.merge_freq == 0:
            merge_group_edit_history.append(edit_history)
            edit_history = []
            self.get_adapter_layer().merge_weight()
            print(f'Merge Weight of (New, Original) Matrix... with {self.config.merge_alg}')
    """

    """
    # SOAR-v1
    # 修改后的 SOAR plus 纯净版 edit 函数
    def edit(self, config, tokens, requests, tok, act_mask=None, deact_mask=None):
        
        # 改进后的训练方法：仅依靠 ft_loss 进行纯净知识学习，不再强求激活位移。
        
        subjects = [r['subject'] for r in requests]
        adapter = self.get_adapter_layer()
        
        # 1. 捕获语义锚点表征 (保持不变，这是 SOAR 的核心)
        subj_inputs = tok(subjects, return_tensors="pt", padding=True).to(self.device)
        
        with torch.no_grad():
            adapter.capture_anchor = True
            self.model(**subj_inputs)
            adapter.anchor_bank.append({
                'subject': subjects[0],
                'anchor_embedding': adapter.anchor_embedding.clone()
            })
            adapter.capture_anchor = False
        
        # 2. 准备侧枝训练
        global edit_history, merge_group_edit_history
        edit_history.append([{f"{k1}" : v1.to('cpu') for k1, v1 in tokens.items()}, False])
        last_prompt_token_loc = (tokens["labels"] == -100).sum(dim=-1) - 1

        setattr(eval(f"self.model.{self.layer}"), "training", True)
        setattr(eval(f"self.model.{self.layer}"), "editing", True)
        adapter.set_parameter_tunable()
        
        if adapter.editing_total_cnt % self.config.save_freq == 0:
            adapter.generate_activation_mask(self.config.mask_ratio)

        loss_meter = EarlyStopMeter()
        for i in range(config.n_iter):
            if i == 0:
                # 提示：由于目标函数简化，甚至可以尝试适当调小学习率，如 0.5 或 0.8
                optimizer = torch.optim.SGD([adapter.new_weight], config.edit_lr, weight_decay=1e-5)

            # --- 【核心修改：只保留 ft_loss】 ---
            ft_loss = self._cal_ft_loss(tokens, last_prompt_token_loc)
            
            # 不再计算 act_loss，梯度完全由知识目标的交叉熵驱动
            loss = ft_loss 

            if loss_meter.stop():
                # 注意：save_editing_activation 内部涉及能量计算，
                # 如果你想彻底纯净，可以把该函数也置空，或仅保留用于监控。
                adapter.save_editing_activation()
                break
            
            optimizer.zero_grad()
            loss.backward()
            adapter.mask_new_weight_gradient()
            optimizer.step()
            loss_meter.update(loss.item())

            if type(self.config.norm_constraint) is float:
                self._norm_constraint(self.config.norm_constraint)

        setattr(eval(f"self.model.{self.layer}"), "editing", False)
        setattr(eval(f"self.model.{self.layer}"), "training", False)
        adapter.editing_total_cnt += 1
        
        if self.config.save_freq is not None and adapter.editing_total_cnt % self.config.save_freq == 0:
            adapter.save_weight()
        if adapter.editing_total_cnt % self.config.merge_freq == 0:
            merge_group_edit_history.append(edit_history)
            edit_history = []
            adapter.merge_weight()
    """
    # SOAR-v2
    def edit(self, config, tokens, requests, tok, act_mask=None, deact_mask=None, aug_tokens=None):
    
    # 改进后的训练方法：
    # 1. 仍然以 ft_loss 进行知识写入
    # 2. 额外加入 consistency regularization
    #    让 src 与其轻微扰动版本在答案 token 上的输出分布保持一致
    #    以提升 Gen. 而不依赖 rephrase
    
        subjects = [r['subject'] for r in requests]
        adapter = self.get_adapter_layer()

        # 1. 捕获语义锚点表征（保持不变）
        subj_inputs = tok(subjects, return_tensors="pt", padding=True).to(self.device)

        with torch.no_grad():
            adapter.capture_anchor = True
            self.model(**subj_inputs)
            adapter.anchor_bank.append({
                'subject': subjects[0],
                'anchor_embedding': adapter.anchor_embedding.clone()
            })
            adapter.capture_anchor = False
    
        # 2. 准备侧枝训练
        global edit_history, merge_group_edit_history
        edit_history.append([{f"{k1}" : v1.to('cpu') for k1, v1 in tokens.items()}, False])

        last_prompt_token_loc = (tokens["labels"] == -100).sum(dim=-1) - 1
        aug_last_prompt_token_loc = None
        if aug_tokens is not None:
            aug_last_prompt_token_loc = (aug_tokens["labels"] == -100).sum(dim=-1) - 1

        setattr(eval(f"self.model.{self.layer}"), "training", True)
        setattr(eval(f"self.model.{self.layer}"), "editing", True)
        adapter.set_parameter_tunable()

        if adapter.editing_total_cnt % self.config.save_freq == 0:
            adapter.generate_activation_mask(self.config.mask_ratio)

        consistency_lambda = getattr(config, 'consistency_lambda', 0.0)

        loss_meter = EarlyStopMeter()
        for i in range(config.n_iter):
            if i == 0:
                optimizer = torch.optim.SGD([adapter.new_weight], config.edit_lr, weight_decay=1e-5)

            # 原始编辑目标
            ft_loss = self._cal_ft_loss(tokens, last_prompt_token_loc)

            # consistency regularization
            if aug_tokens is not None and consistency_lambda > 0:
                consistency_loss = self._cal_consistency_loss(
                    tokens=tokens,
                    aug_tokens=aug_tokens,
                    last_prompt_token_loc=last_prompt_token_loc,
                    aug_last_prompt_token_loc=aug_last_prompt_token_loc
                )
                loss = ft_loss + consistency_lambda * consistency_loss
            else:
                consistency_loss = torch.tensor(0.0, device=ft_loss.device)
                loss = ft_loss

            if loss_meter.stop():
                adapter.save_editing_activation()
                break

            optimizer.zero_grad()
            loss.backward()
            adapter.mask_new_weight_gradient()
            optimizer.step()
            loss_meter.update(loss.item())

            if type(self.config.norm_constraint) is float:
                self._norm_constraint(self.config.norm_constraint)

            if aug_tokens is not None and consistency_lambda > 0:
                print(
                    f"loss {np.round(loss.item(), 3)} = "
                    f"{np.round(ft_loss.item(), 3)} + "
                    f"{np.round((consistency_lambda * consistency_loss).item(), 3)}"
                )
            else:
                print(
                    f"loss {np.round(loss.item(), 3)} = {np.round(ft_loss.item(), 3)}"
                )

        setattr(eval(f"self.model.{self.layer}"), "editing", False)
        setattr(eval(f"self.model.{self.layer}"), "training", False)
        adapter.editing_total_cnt += 1

        if self.config.save_freq is not None and adapter.editing_total_cnt % self.config.save_freq == 0:
            adapter.save_weight()
        if adapter.editing_total_cnt % self.config.merge_freq == 0:
            merge_group_edit_history.append(edit_history)
            edit_history = []
            adapter.merge_weight()

    def _norm_constraint(self, norm_constraint):
        new_weight = self.get_adapter_layer().new_weight
        original_weight = self.get_adapter_layer().weight
        with torch.no_grad():
            new_weight[...] = torch.clamp(
                new_weight, min=original_weight - norm_constraint, max=original_weight + norm_constraint
            )

    def _cal_ft_loss(self, tokens, last_prompt_token_loc):
        if hasattr(self.model.config, 'batch_size'):
            k = self.config.batch_size
        else:
            # 在tokens张量中，一个原始编辑请求生成了多少行数据。
            k = 1
        # bs代表真正用于计算Loss的有效样本数量
        bs = tokens["input_ids"].shape[0] - k
        # 模型前向传播
        logits = self.model(**tokens).logits
        # Logits和Labels的"Shift"操作
        shift_logits = logits[:-k, :-1, :].contiguous()
        shift_labels = tokens['labels'][:-k, 1:].contiguous()

        # 标准的分类损失函数
        loss_fct = CrossEntropyLoss(reduction='none')
        # 交叉熵损失计算
        loss = loss_fct(shift_logits.view(-1, shift_logits.size(-1)), shift_labels.view(-1))
        loss = loss.view(bs, -1)

        # 初始化一个与loss形状相同的全False布尔张量
        label_mask = torch.zeros_like(loss, dtype=torch.bool)

        # 构建布尔掩码，标记出哪些位置需要计算出Loss
        for i, col_index in enumerate(last_prompt_token_loc[:-k]):
            label_mask[i, col_index - 1:] = True

        # 加权计算最终的平均Loss
        ft_loss = ((loss * label_mask).sum(1) / label_mask.sum(1)).mean()
        return ft_loss
    
    # SOAR-v2
    def _cal_consistency_loss(self, tokens, aug_tokens, last_prompt_token_loc, aug_last_prompt_token_loc):
        """
        对原始 src 与其轻微扰动版本 aug_src，
        在 target_new 对应的答案 token 位置上，约束输出分布一致。
    
        这样不会使用 rephrase，
        但会增强 edited branch 对表述变化的鲁棒性，从而提升 Gen.
        """
        if hasattr(self.model.config, 'batch_size'):
            k = self.config.batch_size
        else:
            k = 1
    
        # 原始前向
        logits = self.model(**tokens).logits
        shift_logits = logits[:-k, :-1, :].contiguous()
        shift_labels = tokens['labels'][:-k, 1:].contiguous()
    
        # 增强前向
        aug_logits = self.model(**aug_tokens).logits
        aug_shift_logits = aug_logits[:-k, :-1, :].contiguous()
        aug_shift_labels = aug_tokens['labels'][:-k, 1:].contiguous()
    
        total_kl = []
        num_samples = shift_logits.size(0)

        for i in range(num_samples):
            # 原始样本中 target_new 起始位置
            start_i = int(last_prompt_token_loc[i].item()) - 1
            aug_start_i = int(aug_last_prompt_token_loc[i].item()) - 1

            # 取 target answer 段
            cur_logits = shift_logits[i, start_i:, :]
            cur_labels = shift_labels[i, start_i:]

            aug_cur_logits = aug_shift_logits[i, aug_start_i:, :]
            aug_cur_labels = aug_shift_labels[i, aug_start_i:]

            # 只保留真实答案 token（非 -100）
            cur_mask = cur_labels != -100
            aug_mask = aug_cur_labels != -100

            cur_logits = cur_logits[cur_mask]
            aug_cur_logits = aug_cur_logits[aug_mask]

            if cur_logits.size(0) == 0 or aug_cur_logits.size(0) == 0:
                continue

            # 两边长度理论上应一致；稳妥起见取最短
            min_len = min(cur_logits.size(0), aug_cur_logits.size(0))
            cur_logits = cur_logits[:min_len]
            aug_cur_logits = aug_cur_logits[:min_len]

            # 对称 KL，避免单向约束过强
            p_log = F.log_softmax(cur_logits, dim=-1)
            q = F.softmax(aug_cur_logits, dim=-1)

            q_log = F.log_softmax(aug_cur_logits, dim=-1)
            p = F.softmax(cur_logits, dim=-1)

            kl_pq = F.kl_div(p_log, q, reduction='batchmean')
            kl_qp = F.kl_div(q_log, p, reduction='batchmean')

            total_kl.append(0.5 * (kl_pq + kl_qp))

        if len(total_kl) == 0:
            return torch.tensor(0.0, device=logits.device)

        return torch.stack(total_kl).mean()

    
    # baseline
    def _cal_activation_loss(self, original_layer_output, new_weight_layer_output, config=None, act_mask=None,
                              deact_mask=None):
        if hasattr(self.model.config, 'batch_size'):
            k = self.config.batch_size
        else:
            k = 1
        total_loss = []
        if self.config.model_name == "blip2":
            original_layer_output = original_layer_output.reshape(2, -1, original_layer_output.size(-1))
            new_weight_layer_output = new_weight_layer_output.reshape(2, -1, new_weight_layer_output.size(-1))
        len_temp = original_layer_output.shape[0] / k - 1
        # if len_temp == 0:
        #     len_temp = 1
        # print(len_temp)
        # print(act_mask)
        for i,act_mk in enumerate(act_mask):
            if act_mk is not None:
                in_scope_dist = euc(original_layer_output[int(i*len_temp):int((i+1)*len_temp), ...], new_weight_layer_output[int(i*len_temp):int((i+1)*len_temp), ...], config,
                                    act_mask=act_mk)
                out_scope_dist = euc(original_layer_output[int(i*len_temp):int((i+1)*len_temp), ...], new_weight_layer_output[int(i*len_temp):int((i+1)*len_temp), ...], config,
                                    act_mask=deact_mask[i])
            else:
                in_scope_dist = euc(original_layer_output[int(i*len_temp):int((i+1)*len_temp), ...], new_weight_layer_output[int(i*len_temp):int((i+1)*len_temp), ...], config)
                if (i==k-1):
                    out_scope_dist = euc(original_layer_output[int(i-k):, ...], new_weight_layer_output[int(i-k):, ...], config)
                else:
                    out_scope_dist = euc(original_layer_output[int(i-k):int(i+1-k), ...], new_weight_layer_output[int(i-k):int(i+1-k), ...], config)
                # print("in_scope_dist: ", in_scope_dist)
                # print("out_scope_dist: ", out_scope_dist)
            loss = out_scope_dist.view(-1,1) - in_scope_dist + config.gamma
            loss2 = out_scope_dist - config.alpha
            loss3 = config.beta - in_scope_dist
            loss3 = torch.mean(loss3[loss3 > 0]) if min(loss3[loss3 > 0].size()) > 0 else torch.tensor(0.).to(original_layer_output.device)
            loss2 = torch.mean(loss2[loss2 > 0]) if min(loss2[loss2 > 0].size()) > 0 else torch.tensor(0.).to(original_layer_output.device)
            loss = torch.mean(loss[loss > 0]) if min(loss[loss > 0].size()) > 0 else torch.tensor(0.).to(original_layer_output.device)
            total_loss.append(loss + loss2 + loss3)
        return sum(total_loss) / len(total_loss)
    
    def _cal_memory_pos_activation_loss(self, original_layer_output, new_weight_layer_output, config=None, act_mask=None,
                              deact_mask=None):
        if hasattr(self.model.config, 'batch_size'):
            k = self.config.batch_size
        else:
            k = 1
        in_scope_dist = euc(original_layer_output[:-k, ...], new_weight_layer_output[:-k, ...], config)
        loss4 = 20 - in_scope_dist

        return torch.mean(loss4[loss4 > 0]) if min(loss4[loss4 > 0].size()) > 0 else torch.tensor(0.)

    def _cal_memory_neg_activation_loss(self, original_layer_output, new_weight_layer_output, config=None, act_mask=None,
                              deact_mask=None):
        if hasattr(self.model.config, 'batch_size'):
            k = self.config.batch_size
        else:
            k = 1
        in_scope_dist = euc(original_layer_output[:-k, ...], new_weight_layer_output[:-k, ...], config)
        loss4 = in_scope_dist - 5

        return torch.mean(loss4[loss4 > 0]) if min(loss4[loss4 > 0].size()) > 0 else torch.tensor(0.)

    """
    # baseline
    def save(self, save_path):
        import os
        directory = os.path.dirname(save_path)
        if directory and not os.path.exists(directory):
            os.makedirs(directory)  # Create the directory if it doesn't exist

        # Save additional information, such as memory_weight, memory_mean_act, etc.
        additional_info = {
            'memory_weight': self.get_adapter_layer().memory_weight,
            'memory_mean_act': self.get_adapter_layer().memory_mean_act,
            'merge_cnt': self.get_adapter_layer().merge_cnt,
            'editing_mean_act': self.get_adapter_layer().editing_mean_act,
            'editing_total_cnt': self.get_adapter_layer().editing_total_cnt,
            'weight_mask': self.get_adapter_layer().weight_mask,
            # Add other variables that need to be saved
        }
        if hasattr(self.get_adapter_layer(), 'key_id') and self.get_adapter_layer().key_id is not None:
            additional_info['key_id'] = self.get_adapter_layer().key_id
        # Save all information to the file
        torch.save({
            'adapter_state_dict': self.get_adapter_layer().state_dict(),
            'config': self.config,
            'additional_info': additional_info,
            'edit_history': edit_history,
            'merge_group_edit_history': merge_group_edit_history
        }, save_path)
    """

    # SOAR
    def save(self, save_path):
        import os
        directory = os.path.dirname(save_path)
        if directory and not os.path.exists(directory):
            os.makedirs(directory)  # Create the directory if it doesn't exist

        # Save additional information, such as memory_weight, memory_mean_act, etc.
        additional_info = {
            'memory_weight': self.get_adapter_layer().memory_weight,
            'memory_mean_act': self.get_adapter_layer().memory_mean_act,
            'merge_cnt': self.get_adapter_layer().merge_cnt,
            'editing_mean_act': self.get_adapter_layer().editing_mean_act,
            'editing_total_cnt': self.get_adapter_layer().editing_total_cnt,
            'weight_mask': self.get_adapter_layer().weight_mask,
            'anchor_bank': self.get_adapter_layer().anchor_bank # 核心修改
        }
        if hasattr(self.get_adapter_layer(), 'key_id') and self.get_adapter_layer().key_id is not None:
            additional_info['key_id'] = self.get_adapter_layer().key_id
        # Save all information to the file
        torch.save({
            'adapter_state_dict': self.get_adapter_layer().state_dict(),
            'config': self.config,
            'additional_info': additional_info,
            'edit_history': edit_history,
            'merge_group_edit_history': merge_group_edit_history
        }, save_path)
    
    

    """
    # baseline
    def load(self, load_path):
        import os
        if not os.path.exists(load_path):
            raise FileNotFoundError(f"Checkpoint file not found: {load_path}")

        # Load all previously saved information
        saved_data = torch.load(load_path)
        if hasattr(self.model.config, 'hidden_act'):
            saved_data['config'].hidden_act = self.model.config.hidden_act
        elif hasattr(self.model.config, 'activation_function'):
            saved_data['config'].hidden_act = self.model.config.activation_function
        if saved_data['config'] != self.config:
            print("Warning: The loaded WISE config is different from the original config")

        # Restore the state dictionary of the WISE Adapter instance
        self.get_adapter_layer().load_state_dict(saved_data['adapter_state_dict'])
        # Restore additional information
        adapter_layer = self.get_adapter_layer()
        for key, value in saved_data['additional_info'].items():
            setattr(adapter_layer, key, value)
        
        # Restore editing history
        global edit_history, merge_group_edit_history
        edit_history = saved_data['edit_history']
        merge_group_edit_history = saved_data['merge_group_edit_history']
        print(f"Model configuration and WISE state loaded from {load_path}")
    """
    # SOAR
    def load(self, load_path):
        import os
        if not os.path.exists(load_path):
            raise FileNotFoundError(f"Checkpoint file not found: {load_path}")

        # Load all previously saved information
        saved_data = torch.load(load_path)
        if hasattr(self.model.config, 'hidden_act'):
            saved_data['config'].hidden_act = self.model.config.hidden_act
        elif hasattr(self.model.config, 'activation_function'):
            saved_data['config'].hidden_act = self.model.config.activation_function
        if saved_data['config'] != self.config:
            print("Warning: The loaded WISE config is different from the original config")

        # Restore the state dictionary of the WISE Adapter instance
        self.get_adapter_layer().load_state_dict(saved_data['adapter_state_dict'])
        # Restore additional information
        adapter_layer = self.get_adapter_layer()
        for key, value in saved_data['additional_info'].items():
            setattr(adapter_layer, key, value)
        
        # Restore editing history
        global edit_history, merge_group_edit_history
        edit_history = saved_data['edit_history']
        merge_group_edit_history = saved_data['merge_group_edit_history']
        print(f"Model configuration and WISE state loaded from {load_path}")
    

    # 调试
    def get_routing_diagnostics(self):
        """
        供评估函数调用，提取当前 Adapter 中的诊断数据并清空缓冲区。
        """
        adapter = self.get_adapter_layer()
        if hasattr(adapter, 'routing_diagnostics'):
            data = list(adapter.routing_diagnostics)
            adapter.routing_diagnostics = [] # 提取后重置
            return data
        return []


class WISEAdapter(torch.nn.Module):
    
    """
    # baseline
    def __init__(self, config, layer, transpose):
        super(WISEAdapter, self).__init__()

        self.layer = layer
        self.weight = self.layer.weight
        self.device = layer.weight.device
        self.config = config
        self.new_weight = copy.deepcopy(self.weight)
        self.original_layer = copy.deepcopy(self.layer)
        self.memory_weight = []
        self.memory_mean_act = []
        if 'gpt2' in self.config.model_name:
            self.bias = self.layer.bias
        else:
            self.bias = None
        self.merge_cnt = 0
        assert not self.weight.requires_grad, print('Original Layer can not be tunable....')

        self.used_mask = None 

        if transpose:
            self.key_shape = layer.weight.shape[1]
            self.value_shape = layer.weight.shape[0]
        else:
            self.key_shape = layer.weight.shape[0]
            self.value_shape = layer.weight.shape[1]
        self.training = False
        self.editing = False
        
        self.editing_mean_act = EditingMeanAct()
        self.editing_total_cnt = 0
    """
    # SOAR plus

    def __init__(self, config, layer, transpose):
        super(WISEAdapter, self).__init__()

        self.layer = layer
        self.weight = self.layer.weight
        self.device = layer.weight.device
        self.config = config
        self.new_weight = copy.deepcopy(self.weight)
        self.original_layer = copy.deepcopy(self.layer)
        self.memory_weight = []
        self.memory_mean_act = []
        if 'gpt2' in self.config.model_name:
            self.bias = self.layer.bias
        else:
            self.bias = None
        self.merge_cnt = 0
        assert not self.weight.requires_grad

        if transpose:
            self.key_shape = layer.weight.shape[1]
            self.value_shape = layer.weight.shape[0]
        else:
            self.key_shape = layer.weight.shape[0]
            self.value_shape = layer.weight.shape[1]
        self.training = False
        self.editing = False
        
        self.editing_mean_act = EditingMeanAct()
        self.editing_total_cnt = 0
        
        # --- 【SOAR 状态初始化】 ---
        self.routing_diagnostics = []
        self.anchor_bank = []           # 增量存储主体指纹
        self.capture_anchor = False     # 捕获模式开关
        self.anchor_embedding = None    # 临时特征存储
        self.current_input_ids = None   # 实时推理捕获

    

    def set_parameter_tunable(self):
        self.new_weight.requires_grad = True

    # 将当前训练好的侧向参数和对应的激活阈值保存到长期记忆列表中，防止丢失
    # 将当前的工作变量恢复初始状态，为处理下一个全新的编辑请求做好准备
    def save_weight(self):
        self.memory_weight.append(copy.deepcopy(self.new_weight))
        self.new_weight = copy.deepcopy(self.original_layer.weight)
        if self.config.retrieve:
            self.memory_mean_act.append(copy.deepcopy(self.editing_mean_act))
            self.editing_mean_act = EditingMeanAct()

    # 将临时学到的、分散的多个侧向记忆，通过特定的数学算法，合并成一个统一的、更强大的参数矩阵
    def merge_weight(self):
        if self.config.save_freq is not None:  # for ties dare dare_ties
            if not self.config.retrieve:
                merge_alg = merge_dict[self.config.merge_alg]
                if self.original_layer.weight.equal(self.layer.weight):
                    cur_new_weight = merge_alg.execute([self.config.weights / len(self.memory_weight) for _ in range(len(self.memory_weight))], self.original_layer.weight, self.memory_weight, densities=self.config.densities)
                else:
                    cur_new_weight = merge_alg.execute([0.4 / len(self.memory_weight) for _ in range(len(self.memory_weight))] + [0.6], self.original_layer.weight, self.memory_weight + [self.layer.weight], densities=self.config.densities)
                self.layer.weight = torch.nn.Parameter(cur_new_weight.to(self.layer.weight.device), requires_grad=False)
                self.new_weight = copy.deepcopy(self.original_layer.weight)
                del self.memory_weight
                self.memory_weight = []
            else:
                merge_alg = merge_dict[self.config.merge_alg]
                merge_num = self.config.merge_freq // self.config.save_freq
                assert len(self.memory_weight) >= merge_num
                new_merge_weight = merge_alg.execute([self.config.weights / merge_num for _ in range(merge_num)], self.original_layer.weight, self.memory_weight[-merge_num:], densities=self.config.densities)
                min_a = 1e9
                for _ in range(merge_num):
                    self.memory_weight.pop()
                    edit_act = self.memory_mean_act.pop()
                    min_a = min(min_a, edit_act.min_act())
                self.new_weight = copy.deepcopy(self.original_layer.weight)
                self.memory_weight.append(new_merge_weight)
                self.memory_mean_act.append(EditingMeanAct(min_a=min_a))
                print(len(self.memory_weight))
                assert len(self.memory_mean_act) == len(self.memory_weight)
                self.merge_cnt += 1
        else:
            merge_alg = merge_dict[self.config.merge_alg]
            cur_new_weight = merge_alg.execute(0.5, self.layer.weight, [self.new_weight],
                                               densities=self.config.densities)
            self.layer.weight = torch.nn.Parameter(cur_new_weight.to(self.layer.weight.device), requires_grad=False)
            self.new_weight = copy.deepcopy(self.original_layer.weight)

    def save_editing_activation(self):
        in_scope_dist = euc(self.original_layer_output[:-1, ...], self.new_weight_layer_output[:-1, ...], self.config)
        self.editing_mean_act.update(in_scope_dist.mean().item())

    def generate_activation_mask(self, mask_ratio):
        # 将二维的权重矩阵拉平成一维向量
        p_grad = self.new_weight.reshape(-1)
        # 生成一个由0和1组成的numpy数组，其中1的比例大约等于mask_ratio
        p_mask = np.random.choice([1, 0], size=p_grad.size()[0], p=[mask_ratio, 1 - mask_ratio])
        # 格式转换与搬运
        p_mask = torch.from_numpy(p_mask).to(p_grad.device)
        # 将生成好的掩码保存到self.weight_mask属性中
        self.weight_mask = p_mask

    def generate_non_overlapping_mask(self, mask_ratio):
        p_grad = self.new_weight.reshape(-1)
        mask_size = int(mask_ratio * p_grad.size()[0])
        if self.used_mask is None:
            self.used_mask = np.zeros(p_grad.size()[0], dtype=bool)
        available_indices = np.where(~self.used_mask)[0]  # 获取未被遮罩的元素索引
        if len(available_indices) < mask_size:
            raise ValueError("Not enough unused elements to generate a new mask.")
        chosen_indices = np.random.choice(available_indices, size=mask_size, replace=False)
        mask_array = np.zeros(p_grad.size()[0], dtype=int)
        mask_array[chosen_indices] = 1
        self.used_mask[chosen_indices] = True  # 更新遮罩状态
        self.weight_mask = torch.from_numpy(mask_array).to(p_grad.device)

    def new_weight_forward(self, input: Tensor) -> Tensor:
        return F.linear(input, self.new_weight) if self.bias is None else torch.addmm(self.bias, input.view(-1, input.size(-1)), self.new_weight).view(input.size()[:-1] + (self.layer.nf,))

    # 在计算出梯度之后，但在Optimizer更新参数之前，强制将未被授权区域的梯度归零
    def mask_new_weight_gradient(self):
        assert self.new_weight.grad is not None, print('Gradient Collection for New Weight error, gradient not found')
        # Add gradient mask after the loss updates
        p_size = self.new_weight.grad.size()
        p_grad = self.new_weight.grad.reshape(-1)

        # mask = torch.from_numpy(np.random.choice([0, 1], size=p_grad.size()[0], p=[.1, .9])).cuda()
        p_grad = p_grad * self.weight_mask
        self.new_weight.grad = p_grad.view(p_size).to(self.new_weight.grad.dtype)
    """
    # baseline
    def forward(self, *args):
        if self.editing:
            layer_out = self.new_weight_forward(*args)
            self.new_weight_layer_output = layer_out
            self.original_layer_output = self.original_layer(*args)
        else:
            if not self.config.retrieve:
                original_layer_output = self.original_layer(*args)
                layer_output = self.layer(*args)
                new_weight_layer_output = self.new_weight_forward(*args)
                
                # 推理时 euc 必须返回标量
                dist2 = euc(original_layer_output, new_weight_layer_output, self.config, infer=True)
                dist1 = euc(original_layer_output, layer_output, self.config, infer=True)
                threshold = self.editing_mean_act.min_act() * self.config.act_ratio

                if dist1.item() < threshold and dist2.item() < threshold:
                    layer_out = original_layer_output
                elif dist1.item() > dist2.item():
                    layer_out = layer_output
                else:
                    layer_out = new_weight_layer_output
            else:
                original_layer_output = self.original_layer(*args)
                new_weight_layer_output = self.new_weight_forward(*args)
                dist1 = euc(original_layer_output, new_weight_layer_output, self.config, infer=True)
                threshold = self.editing_mean_act.min_act() * self.config.act_ratio
                
                min_dist = dist1
                if min_dist.dim() > 0:  
                    min_dist = min_dist.mean()
                
                if min_dist.item() < threshold:
                    layer_out = original_layer_output
                else:
                    layer_out = new_weight_layer_output

                for i in range(len(self.memory_weight)):
                    memory_retrieve_weight = self.memory_weight[i]
                    memory_weight_layer_output = F.linear(*args, memory_retrieve_weight)
                    dist = euc(original_layer_output, memory_weight_layer_output, self.config, infer=True)
                    if dist > min_dist and dist > self.memory_mean_act[i].min_act() * self.config.act_ratio:
                        layer_out = memory_weight_layer_output
                        min_dist = dist
        return layer_out
    """
    # 修改后的 SOAR plus 簇匹配 forward 函数（纯语义筛选版）
    def forward(self, *args):
        input_h = args[0] # [batch, seq, hidden]
        
        # 获取当前输入的 Token ID 序列，用于后续将索引映射回具体的词
        # 假设 batch_size=1，取第一个样本的 IDs
        input_ids = self.current_input_ids[0].detach().cpu().numpy().tolist() if self.current_input_ids is not None else []

        if self.capture_anchor:
            # 捕获模式：改用 Mean Pooling 提取主体的整体质心
            self.anchor_embedding = input_h.detach().mean(dim=1).squeeze(0)
            return self.original_layer(*args)

        if self.editing:
            # 训练阶段逻辑保持不变
            layer_out = self.new_weight_forward(*args)
            self.new_weight_layer_output = layer_out
            self.original_layer_output = self.original_layer(*args)
            return layer_out
        else:
            # 推理阶段：SOAR 滑动窗口语义扫描 + 证据捕获
            original_layer_output = self.original_layer(*args)
            new_weight_layer_output = self.new_weight_forward(*args)
            
            # --- 【诊断保留：计算位移与阈值仅用于记录，不再参与路由决策】 ---
            dist_to_new = euc(original_layer_output, new_weight_layer_output, self.config, infer=True)
            threshold = self.editing_mean_act.min_act() * self.config.act_ratio

            cos_sim = 0.0
            matched_subject = "None"
            
            # 诊断字段：记录触发高相似度的证据
            trigger_details = {
                "max_sim_window_tokens": [], # 导致最高分的 Token ID 序列
                "max_sim_window_idx": -1,     # 窗口在句子中的起始位置
                "all_bank_sims": {}           # 记录与 Bank 中每个主体的最高匹配分
            }
            
            window_size = getattr(self.config, "window_size") # 保持与之前一致的窗口大小
            
            if self.anchor_bank:
                batch_size = input_h.size(0)
                batch_max_sims = []
                
                for b in range(batch_size):
                    # 跳过第 0 个 Token (Bos)，从第 1 个开始，减少起始符干扰
                    sample_h = input_h[b, 1:] 
                    seq_len = sample_h.size(0)
                    sample_best_sim = 0.0
                    
                    if seq_len >= window_size:
                        # 构造滑动窗口表示 [num_windows, hidden]
                        windows = sample_h.unfold(0, window_size, 1)
                        window_reps = windows.mean(dim=-1)
                        
                        for anchor_data in self.anchor_bank:
                            anchor_emb = anchor_data['anchor_embedding']
                            # 计算当前所有窗口与该锚点的相似度 [num_windows]
                            sims = F.cosine_similarity(window_reps, anchor_emb.unsqueeze(0))
                            
                            # 找到该锚点匹配到的最大值及其所在的窗口索引
                            max_win_sim, max_win_idx = sims.max(dim=0)
                            max_win_sim = max_win_sim.item()
                            
                            # 记录该锚点在当前样本中的表现
                            if b == 0:
                                trigger_details["all_bank_sims"][anchor_data['subject']] = max_win_sim

                            if max_win_sim > sample_best_sim:
                                sample_best_sim = max_win_sim
                                matched_subject = anchor_data['subject']
                                
                                # 捕获证据：映射回原始 Token
                                start_pos = max_win_idx.item() + 1
                                if len(input_ids) >= start_pos + window_size:
                                    trigger_details["max_sim_window_tokens"] = input_ids[start_pos : start_pos + window_size]
                                    trigger_details["max_sim_window_idx"] = start_pos
                    
                    batch_max_sims.append(sample_best_sim)
                
                # 取 Batch 的平均最大相似度作为路由因子
                cos_sim = np.mean(batch_max_sims) if batch_max_sims else 0.0

            # --- 【核心逻辑修改：纯语义筛选】 ---
            decision = "original"
            # 移除了 dist_to_new.item() >= threshold 的判断条件
            if cos_sim >= self.config.cosine_threshold:
                layer_out = new_weight_layer_output
                decision = "side_memory"
            else:
                layer_out = original_layer_output
                decision = "original"
            
            # 在诊断信息中增加证据字段（即便不影响决策，数据依然会被记录）
            self.routing_diagnostics.append({
                "dist_to_new": dist_to_new.item(),
                "cos_sim": cos_sim,
                "matched_subject": matched_subject,
                "threshold": threshold,
                "cos_threshold": self.config.cosine_threshold,
                "decision": decision,
                "trigger_tokens": trigger_details["max_sim_window_tokens"],
                "trigger_idx": trigger_details["max_sim_window_idx"],
                "bank_sim_dist": trigger_details["all_bank_sims"]
            })
            return layer_out
    
class WISEMultimodal(WISE):
    def edit(self, config, multimodal_inputs, text_tokens, ans_token_len, act_mask=None, deact_mask=None):
        global edit_history
        global merge_group_edit_history
        edit_history.append([{f"{k1}" : v1.to('cpu') for k1, v1 in text_tokens.items()}, False])
        last_prompt_token_loc = (text_tokens["labels"] == -100).sum(dim=-1) - 1
        
        setattr(eval(f"self.model.{self.layer}"), "training", True)
        setattr(eval(f"self.model.{self.layer}"), "editing", True)
        self.get_adapter_layer().set_parameter_tunable()
        if getattr(eval(f"self.model.{self.layer}"), "editing_total_cnt") % self.config.save_freq == 0:
            self.get_adapter_layer().generate_activation_mask(self.config.mask_ratio)        
        
        # --- train Wise value ---
        loss_meter = EarlyStopMeter()
        for i in range(config.n_iter):
            if i == 0:
                # --- we only need to create an optimizer for the first iteration (but forward pass instantiates the key, so optimzer is passed after first inference) ---
                optimizer = torch.optim.SGD([super().get_adapter_layer().new_weight], config.edit_lr, weight_decay=1e-5)

            ft_loss = self._cal_ft_loss(multimodal_inputs, text_tokens, last_prompt_token_loc, ans_token_len)

            act_loss = super()._cal_activation_loss(super().get_adapter_layer().original_layer_output, super().get_adapter_layer().new_weight_layer_output,
                                                    config=config, act_mask=act_mask, deact_mask=deact_mask)
            loss = ft_loss + act_loss.to(ft_loss.device)
            # if self.config.model_name == "blip2":
            #     print(self.model.generate(multimodal_inputs[0]))
            # elif self.config.model_name == "minigpt4":
            #     print(self.model.predict_answers(multimodal_inputs))

            if loss_meter.stop():
                super().get_adapter_layer().save_editing_activation()  # add last gradient
                break
            if i == config.n_iter - 1:
                super().get_adapter_layer().save_editing_activation()  # add last gradient

            if self.config.retrieve and super().get_adapter_layer().merge_cnt > 0 and self.config.replay:
                memory_loss = []
                for _ in merge_group_edit_history:
                    idx = 0
                    while True:
                        memo_input, is_used = _[idx]
                        if not is_used:
                            _[idx][1] = True
                            break
                        idx += 1
                        if idx == len(_): ## re Assign
                            for m in range(len(_)):
                                _[m][1] = False
                            idx = 0

                    memo_input = {f"{k1}" : v1.to(self.config.device) for k1, v1 in memo_input.items()}
                    self.model(**memo_input)

                    memory_act_loss = super()._cal_memory_neg_activation_loss(super().get_adapter_layer().original_layer_output,
                                                    super().get_adapter_layer().new_weight_layer_output, config=config,
                                                    act_mask=act_mask, deact_mask=deact_mask)
                    memory_loss.append(memory_act_loss.to(ft_loss.device))
                    del memo_input
                neg_memo_loss = torch.stack(memory_loss).mean()
                loss += neg_memo_loss
                if len(edit_history) > 0:
                    memo_input = random.choice(edit_history)[0]
                    memo_input = {f"{k1}" : v1.to(self.config.device) for k1, v1 in memo_input.items()}
                    self.model(**memo_input)

                    pos_memo_loss = super()._cal_memory_pos_activation_loss(super().get_adapter_layer().original_layer_output,
                                                    super().get_adapter_layer().new_weight_layer_output, config=config,
                                                    act_mask=act_mask, deact_mask=deact_mask)
                    del memo_input
                    loss += pos_memo_loss.to(ft_loss.device)
            # for replay Appendix B.3

            optimizer.zero_grad()

            loss.backward()
            super().get_adapter_layer().mask_new_weight_gradient()

            if self.config.retrieve and super().get_adapter_layer().merge_cnt > 0 and self.config.replay:
                print(
                    f"loss {np.round(loss.item(), 3)} = {np.round(ft_loss.item(), 3)} + {np.round(act_loss.item(), 3)} + {np.round(neg_memo_loss.item(), 3)} + {np.round(pos_memo_loss.item(), 3)}"
                )
            else:
                print(
                    f"loss {np.round(loss.item(), 3)} = {np.round(ft_loss.item(), 3)} + {np.round(act_loss.item(), 3)}"
                )

            optimizer.step()
            loss_meter.update(loss.item())

            if type(self.config.norm_constraint) is float:
                super()._norm_constraint(self.config.norm_constraint)

        # --- pull out info we want to log from the Wise layer ---
        setattr(eval(f"self.model.{self.layer}"), "editing", False)
        setattr(eval(f"self.model.{self.layer}"), "training", False)

        editing_total_cnt = getattr(eval(f"self.model.{self.layer}"), "editing_total_cnt") + 1
        setattr(eval(f"self.model.{self.layer}"), "editing_total_cnt", editing_total_cnt)
        if self.config.save_freq is not None and editing_total_cnt % self.config.save_freq == 0:
            super().get_adapter_layer().save_weight()
            print(f'Add New Weight to Memory...')
        if editing_total_cnt % self.config.merge_freq == 0:
            # for retrieve ##
            merge_group_edit_history.append(edit_history)
            edit_history = []
            # for retrieve ##

            super().get_adapter_layer().merge_weight()
            print(f'Merge Weight of (New, Original) Matrix... with {self.config.merge_alg}')

    def _cal_ft_loss(self, multimodal_inputs, text_tokens, last_prompt_token_loc, ans_token_len):
        if hasattr(self.model.config, 'batch_size'):
            k = self.config.batch_size
        else:
            k = 1
        
        if k != 1:
            raise AssertionError("Not support Batch Edit")
        
        if self.config.model_name == "blip2" or self.config.model_name == "minigpt4":
            logits = self.model(multimodal_inputs).logits
            labels = text_tokens["labels"]
            shift_labels = labels[:, 1:].contiguous()
            shift_logits = logits[:-k, :-1, :].contiguous()
            bs = text_tokens["labels"].shape[0]
        else: 
            logits = self.model(**multimodal_inputs).logits
            shift_labels = multimodal_inputs['input_ids'][:-k, 1:].contiguous()
            shift_logits = logits[:-k, :-1, :].contiguous()
            bs = text_tokens["input_ids"].shape[0] - k
        # only cal loss of target text tokens
        loss_fct = CrossEntropyLoss(reduction='none')
        a = shift_logits.view(-1, shift_logits.size(-1))
        b = shift_labels.view(-1)[-ans_token_len:]
        a = a[-b.size(0):,:]
        loss = loss_fct(a, b)
        loss = loss.view(bs, -1)
        label_mask = torch.ones_like(loss, dtype=torch.bool)        
        ft_loss = ((loss * label_mask).sum(1) / label_mask.sum(1)).mean()
        return ft_loss