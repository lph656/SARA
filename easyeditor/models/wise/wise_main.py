from typing import Any, Dict, List, Tuple
from copy import deepcopy
from transformers import AutoModelForCausalLM, AutoTokenizer
from .WISE import WISE, WISEMultimodal
from .utils import tokenize, multimodal_tokenize, get_context_templates, blip2_multimodal_tokenize
from .wise_hparams import WISEHyperParams

WISEload = True

"""
# SOAR-v1
def apply_wise_to_model(
        model: AutoModelForCausalLM,
        tok: AutoTokenizer,
        requests: List[Dict],
        hparams: WISEHyperParams,
        copy=False,
        **kwargs: Any,
) -> Tuple[AutoModelForCausalLM, Dict[str, Any]]:
    if copy:
        model = deepcopy(model)
    device = f'cuda:{hparams.device}'
    
    # 上下文增强模板
    context_templates = get_context_templates(model, tok, length_params=[[5,5], [10,5]], device=device)
    
    # 实例化编辑器
    editor = WISE(model=model, config=hparams, device=device)
    
    import os
    global WISEload
    if hasattr(hparams, 'load_path') and hparams.load_path and os.path.exists(hparams.load_path) and WISEload:
        print("Start loading the WISE model!")
        editor.load(hparams.load_path)
        WISEload = False
        
    print(f"Executing WISE algorithm for the update: ")
    for request in requests:
        print(f"[{request['prompt']}] -> [{request['target_new']}]")
        
    # 分词
    tokens, act_mask, deact_mask = tokenize(requests, tokenizer=tok, device=device, context_templates=context_templates, hparams=hparams)
    
    # --- 【修改：传递 requests 以提取 subject 锚点】 ---
    editor.edit(config=hparams, tokens=tokens, requests=requests, tok=tok, act_mask=act_mask, deact_mask=deact_mask)

    # baseline
    # editor.edit(config=hparams, tokens=tokens, act_mask=act_mask, deact_mask=deact_mask)

    weights_copy = editor.reset_layer
    return editor, weights_copy
"""

# SOAR-v2
def apply_wise_to_model(
        model: AutoModelForCausalLM,
        tok: AutoTokenizer,
        requests: List[Dict],
        hparams: WISEHyperParams,
        copy=False,
        **kwargs: Any,
) -> Tuple[AutoModelForCausalLM, Dict[str, Any]]:
    if copy:
        model = deepcopy(model)
    device = f'cuda:{hparams.device}'
    
    # 上下文增强模板
    context_templates = get_context_templates(model, tok, length_params=[[5,5], [10,5]], device=device)
    
    # 实例化编辑器
    editor = WISE(model=model, config=hparams, device=device)
    
    import os
    global WISEload
    if hasattr(hparams, 'load_path') and hparams.load_path and os.path.exists(hparams.load_path) and WISEload:
        print("Start loading the WISE model!")
        editor.load(hparams.load_path)
        WISEload = False
        
    print(f"Executing WISE algorithm for the update: ")
    for request in requests:
        print(f"[{request['prompt']}] -> [{request['target_new']}]")
        
    # 原始分词
    tokens, act_mask, deact_mask = tokenize(
        requests,
        tokenizer=tok,
        device=device,
        context_templates=context_templates,
        hparams=hparams
    )

    # =========================
    # consistency regularization:
    # 基于 src 构造一个“轻微扰动”的增强版本，不使用 rephrase
    # =========================
    def _simple_prompt_augment(prompt: str, subject: str = None) -> str:
        """
        轻量语义扰动：
        1. 去掉末尾问号 / 多余标点
        2. 将部分高频功能短语做等价弱化
        3. 尽量不破坏 subject
        """
        aug = prompt.strip()

        # 去掉尾部问号与多余空格
        if aug.endswith("?"):
            aug = aug[:-1].strip()

        # 非侵入式弱扰动：仅做非常轻量的模板变化
        replacements = [
            ("What is ", "What's "),
            ("What are ", "What're "),
            ("Which structure contains ", "Which structure has "),
            ("is detected using ", "is detected by "),
            ("is used for ", "is prescribed for "),
            ("in the first year", "during the first year"),
            ("present in whole blood", "in whole blood"),
        ]

        for src_text, dst_text in replacements:
            if src_text in aug:
                aug = aug.replace(src_text, dst_text, 1)
                break

        # 如果增强后过短或异常，则回退为原 prompt 去问号版本
        if len(aug.split()) < max(3, len(prompt.split()) // 2):
            aug = prompt.strip()
            if aug.endswith("?"):
                aug = aug[:-1].strip()

        # 保底：如果 subject 丢了，直接回退
        if subject is not None and len(subject) > 0 and subject not in aug and subject in prompt:
            aug = prompt.strip()
            if aug.endswith("?"):
                aug = aug[:-1].strip()

        return aug

    consistency_lambda = getattr(hparams, 'consistency_lambda', 0.0)
    aug_tokens = None

    if consistency_lambda > 0:
        aug_requests = []
        for req in requests:
            aug_req = dict(req)
            aug_req['prompt'] = _simple_prompt_augment(
                req['prompt'],
                req.get('subject', None)
            )
            aug_requests.append(aug_req)

        aug_tokens, _, _ = tokenize(
            aug_requests,
            tokenizer=tok,
            device=device,
            context_templates=context_templates,
            hparams=hparams
        )
    
    # 编辑
    editor.edit(
        config=hparams,
        tokens=tokens,
        requests=requests,
        tok=tok,
        act_mask=act_mask,
        deact_mask=deact_mask,
        aug_tokens=aug_tokens
    )

    weights_copy = editor.reset_layer
    return editor, weights_copy


def apply_wise_to_multimodal_model(
        model: AutoModelForCausalLM,
        tok: AutoTokenizer,
        requests: List[Dict],
        hparams: WISEHyperParams,
        copy=False,
        **kwargs: Any,
) -> Tuple[AutoModelForCausalLM, Dict[str, Any]]:
    device = f'cuda:{hparams.device}'    
    if copy:
        model = deepcopy(model)
        model.to(device)

    editor = WISEMultimodal(model=model, config=hparams, device=device)
    import os
    global WISEload
    if hasattr(hparams, 'load_path') and hparams.load_path and os.path.exists(hparams.load_path) and WISEload:
        print("Start loading the WISE model!")
        editor.load(hparams.load_path)
        WISEload = False
        
    print(f"Executing WISE algorithm for the update: ")
    for request in requests:
        print(f"[{request['prompt']}] -> [{request['target']}]")
        
    if hparams.model_name == "blip2" or hparams.model_name == "minigpt4":
        multimodal_inputs, text_tokens, ans_token_len, act_mask, deact_mask = blip2_multimodal_tokenize(requests, processor=tok, device=device, context_templates=None, hparams=hparams)
    else: 
        multimodal_inputs, text_tokens, ans_token_len, act_mask, deact_mask = multimodal_tokenize(requests, processor=tok, device=device, context_templates=None, hparams=hparams)
    
    # 多模态同样需要处理（此处暂保持逻辑一致）
    editor.edit(config=hparams, multimodal_inputs=multimodal_inputs, ans_token_len=ans_token_len, text_tokens=text_tokens, act_mask=act_mask, deact_mask=deact_mask)
    
    weights_copy = editor.reset_layer
    return editor, weights_copy
