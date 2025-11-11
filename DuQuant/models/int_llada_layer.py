import torch
from torch import nn
from typing import Optional, Tuple, List
from quantize.int_linear import QuantLinear
from quantize.int_matmul import QuantMatMul
import torch.nn.functional as F
from quantize.du_norm import DuLladaRMSNorm
from collections import OrderedDict
import math
import os
import csv
from transformers.models.llama.modeling_llama import LlamaRotaryEmbedding,apply_rotary_pos_emb,LlamaRMSNorm,repeat_kv
from transformers.activations import ACT2FN
import pdb
import copy
from models.configuration_llada import LLaDAConfig
from models.transformation import *
from models.modeling_llada import LLaDABlock
from models.modeling_llada import ModelConfig, LayerNorm, init_weights, BufferCache
from dataclasses import fields
from datetime import date
import sys

torch.set_printoptions(linewidth=sys.maxsize)


def fake_quant_int4_per_token(x: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """将最后一维按 token 做对称 INT4 假量化（[-7,7]）并反量化回浮点。"""
    amax  = x.abs().amax(dim=-1, keepdim=True).clamp_min(eps)
    scale = amax / 7.0
    return torch.round(x / scale).clamp_(-7, 7) * scale

def rel_err_pct(q: torch.Tensor, q1: torch.Tensor, eps: float = 1e-12) -> float:
    den = torch.clamp(torch.maximum(q.abs(), q1.abs()), min=eps)
    out=((q - q1) / den).abs().mean().item() * 100
    return round(out,2)

def count_ratio(input_tensor, need_bit):
    """
    统计 input_tensor 中数值落入有符号 int{bits} 可表示范围 [-2^(bits-1), 2^(bits-1)-1] 的比例。
    支持 need_bit 为单个整数或可迭代（如 [1,2,4,8]）。
    - 若 need_bit 为单个整数，返回 float 比例。
    - 若 need_bit 为可迭代，返回 dict: {"test_int{b}": ratio}
    """
    x = input_tensor.to(torch.float32)
    n = x.numel()
    if n == 0:
        return 0.0 if isinstance(need_bit, int) else {f"test_int{b}": 0.0 for b in need_bit}

    def prop_for_bits(bits: int) -> float:
        lo = -(1 << (bits - 1))
        hi = (1 << (bits - 1)) - 1
        mask = (x >= lo) & (x <= hi)
        return mask.float().mean().item()

    if isinstance(need_bit, int):
        return prop_for_bits(int(need_bit))
    else:
        out = {}
        for b in need_bit:
            b = int(b)
            out[f"test_int{b}"] = prop_for_bits(b)
        return out


def create_model_config_from_pretrained_config(config: LLaDAConfig):
    """
    Utility function
    """

    kwargs = {}
    for field in fields(ModelConfig):
        kwargs[field.name] = getattr(config, field.name)

    model_config = ModelConfig(**kwargs)
    return model_config

class QuantLLadaDecoderLayer(nn.Module):
    """
    This is a transformer block where the output is computed as ``MLP(LN(x + Attention(LN(x))))``
    (plus another skip connection). This block is similar to `LLaDASequentialBlock`
    but some operations have slightly different implementations to imitate the
    behavior of Llama.
    """

    # def __init__(self, layer_id: int, config: ModelConfig, cache: BufferCache):
    def __init__(self,
                 config: LLaDAConfig,
                 ori_layer,
                 args):
        super().__init__()
        config = create_model_config_from_pretrained_config(config)
        if not isinstance(config, ModelConfig):
            raise TypeError(
                f"Expected `config` to be an instance of `ModelConfig`, but got {type(config)}."
            )
        self.config = config
        self.ori_layer = ori_layer
        self.args = args
        self.dropout = nn.Dropout(config.residual_dropout)

        self.attn_norm = DuLladaRMSNorm(ori_layer.attn_norm, eps=config.rms_norm_eps)
        self.ff_norm = DuLladaRMSNorm(ori_layer.ff_norm, eps=config.rms_norm_eps)

        self.q_proj = QuantLinear(ori_layer.q_proj,
                                args.q_weight_quant_params,
                                args.q_act_quant_params)
        self.k_proj = QuantLinear(ori_layer.k_proj,
                                args.k_weight_quant_params,
                                args.k_act_quant_params)
        self.v_proj = QuantLinear(ori_layer.v_proj,
                                args.v_weight_quant_params,
                                args.v_act_quant_params)
        self.attn_out = QuantLinear(ori_layer.attn_out,
                                args.o_weight_quant_params,
                                args.o_act_quant_params)
        self.ff_proj = QuantLinear(ori_layer.ff_proj,
                                args.gate_weight_quant_params,
                                args.gate_act_quant_params)
        self.up_proj = QuantLinear(ori_layer.up_proj,
                                args.up_weight_quant_params,
                                args.up_act_quant_params)
        self.ff_out = QuantLinear(ori_layer.ff_out,
                                args.down_weight_quant_params,
                                args.down_act_quant_params)

        # self.q_proj = copy.deepcopy(ori_layer.q_proj)
        # self.k_proj = copy.deepcopy(ori_layer.k_proj)
        # self.v_proj = copy.deepcopy(ori_layer.v_proj)
        # self.attn_out = copy.deepcopy(ori_layer.attn_out)
        # self.ff_proj = copy.deepcopy(ori_layer.ff_proj)
        # self.up_proj = copy.deepcopy(ori_layer.up_proj)
        # self.ff_out = copy.deepcopy(ori_layer.ff_out)


        self.qkt_matmul = QuantMatMul(
            args.q_quant_params, args.k_quant_params, matmul_func=torch.matmul, rotate=None
        )
        self.pv_matmul = QuantMatMul(
            args.p_quant_params, args.v_quant_params, matmul_func=torch.matmul, rotate=None
        )

        self.act = copy.deepcopy(ori_layer.act)
        self.ff_out._is_residual = True
        self.rotary_emb = copy.deepcopy(ori_layer.rotary_emb) if hasattr(ori_layer, 'rotary_emb') else None

        self.flash_attn_func = None

        self._activation_checkpoint_fn = copy.deepcopy(ori_layer._activation_checkpoint_fn) if hasattr(ori_layer, '_activation_checkpoint_fn') else None

        if config.flash_attention:
            try:
                from flash_attn import flash_attn_func  # type: ignore

                self.flash_attn_func = flash_attn_func
            except ModuleNotFoundError:
                pass

        self.init_duquant_params = torch.tensor(0) if args.gate_weight_quant_params['quant_method'] == 'duquant' else torch.tensor(1)

        # super().__init__(layer_id, config, cache)
        # # Layer norms.
        # self.attn_norm = LayerNorm.build(config)
        # self.ff_norm = LayerNorm.build(config)
        # self.__cache = cache

        # # Attention input projection. Projects x -> (q, k, v)
        # head_dim = config.d_model // config.n_heads
        # q_proj_out_dim = config.d_model
        # k_proj_out_dim = config.effective_n_kv_heads * head_dim
        # v_proj_out_dim = config.effective_n_kv_heads * head_dim
        # self.q_proj = nn.Linear(
        #     config.d_model, q_proj_out_dim, bias=config.include_bias | config.include_qkv_bias, device=config.init_device
        # )
        # self.k_proj = nn.Linear(
        #     config.d_model, k_proj_out_dim, bias=config.include_bias | config.include_qkv_bias, device=config.init_device
        # )
        # self.v_proj = nn.Linear(
        #     config.d_model, v_proj_out_dim, bias=config.include_bias | config.include_qkv_bias, device=config.init_device
        # )

        # # Feed-forward input projection.
        # self.ff_proj = nn.Linear(
        #     config.d_model, self.hidden_size, bias=config.include_bias, device=config.init_device
        # )
        # # new add
        # self.up_proj = nn.Linear(
        #     config.d_model, self.hidden_size, bias=config.include_bias, device=config.init_device
        # )

        # self.ff_out = nn.Linear(
        #     int(self.act.output_multiplier * self.hidden_size),
        #     config.d_model,
        #     bias=config.include_bias,
        #     device=config.init_device,
        # )

        # self.attn_out = nn.Linear(
        #     config.d_model, config.d_model, bias=config.include_bias, device=config.init_device
        # )

    def reset_parameters(self):
        super().reset_parameters()
        self.attn_norm.reset_parameters()
        self.ff_norm.reset_parameters()
        # NOTE: the standard deviation for these weights does not depend on the layer.
        init_weights(self.config, self.q_proj, d=self.config.d_model, layer_id=None)
        init_weights(self.config, self.k_proj, d=self.config.d_model, layer_id=None)
        init_weights(self.config, self.v_proj, d=self.config.d_model, layer_id=None)
        init_weights(self.config, self.ff_proj, d=self.config.d_model, layer_id=None)
        init_weights(self.config, self.up_proj, d=self.config.d_model, layer_id=None)  # new add

    def forward(
        self,
        x: torch.Tensor,
        attention_bias: Optional[torch.Tensor] = None,
        layer_past: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        use_cache: bool = False,
        EN_data: Optional[dict[str, any]] = None,
        **kwargs: Optional[dict],
    ) -> Tuple[torch.Tensor, Optional[Tuple[torch.Tensor, torch.Tensor]]]:
        # Get query, key, value projections.
        # shape:
        #  - for regular attn q, k, v: (batch_size, seq_len, d_model)
        #  - for multi-query attn q: (batch_size, seq_len, d_model)
        #                      k, v: (batch_size, seq_len, d_model // n_heads)
        #  - for group query attn q: (batch_size, seq_len, d_model)
        #                      k, v: (batch_size, seq_len, d_model // n_kv_heads)
        # import ipdb; ipdb.set_trace()

        if EN_data and EN_data.get('start'):
            EN_block, EN_step, EN_layer, EN_len, EN_gen= \
            EN_data['block'], EN_data['step'], EN_data['layer'], EN_data['len'], EN_data['gen']
            EN_prompt=int(EN_len - EN_gen)
            #print(f"block={EN_block}, step={EN_step}, layer={EN_layer}, len={x_normed.shape[-2]}")

        #================================
        x_normed = self.attn_norm(x)
        # import ipdb; ipdb.set_trace()
        #================================


        #=======================================================================
        # prompt skip by [layer and step]
        #=======================================================================
        #'''
        if EN_data and EN_data.get('start'):
            if EN_data['step']>=1 and EN_data['layer']>=1:
                x_normed_pre = EN_data['atten_x1'][EN_layer]
                x_normed_prompt_pre=x_normed_pre[:, :EN_prompt, :]
                x_normed_prompt_cur=x_normed[:, :EN_prompt, :]

                with torch.no_grad():#用于 告诉 PyTorch：我现在不训练模型，只做推理，不要计算梯度也不要建立计算图
                    # #1）前10个layer全部skip
                    # if EN_layer > 0 and EN_layer < EN_data['skip_prompt_layer']:
                    #     x_normed_prompt_cur = x_normed_prompt_pre
                    # #2）后续的11~31个layer，如果是5的倍数，就使用当前的x值去计算。（相当于全计算）
                    # elif (EN_step + EN_block * EN_data['steps_per_block']) % EN_data['skip_prompt_step'] == 0:#非指定步数的时候，那就复用。
                    #     x_normed_prompt_cur = x_normed_prompt_cur
                    # #3）后续的11~31个layer，不是5的倍数，复用
                    # else:
                    #     x_normed_prompt_cur = x_normed_prompt_pre
                    
                    if (EN_step + EN_block * EN_data['steps_per_block']) % EN_data['skip_prompt_step'] == 0:#非指定步数的时候，那就复用。
                        x_normed_prompt_cur = x_normed_prompt_cur
                    elif EN_layer < EN_data['skip_prompt_layer']:
                        x_normed_prompt_cur = x_normed_prompt_pre
        #'''


        threshold_int1=None#先随便定义一下变量名
        threshold_int2=None#先随便定义一下变量名
        threshold_int4=None#先随便定义一下变量名
        threshold_int8=None#先随便定义一下变量名

        #=======================================================================
        # 为了去挑选response的输入x，根据档次来聚集起来
        #=======================================================================
        if EN_data and EN_data.get('start'):
            if EN_data['step']>=1 and EN_data['layer']>=1:
                #---------------------------------------------
                #截取response部分的，对应的当前x和上一步的x
                response_x_normed_pre=EN_data['atten_x1'][EN_layer][:, EN_prompt:, :]
                response_x_normed_cur=x_normed[:, EN_prompt:, :]
                #---------------------------------------------
                #获取上一步response部分的V，并计算当前步response部分的V
                response_v_pre=EN_data['atten_v'][EN_layer][:, EN_prompt:, :]
                if not self.init_duquant_params:
                    self.v_proj.copy_quantizers_duquant_params(self.q_proj)

                #----------------------------------------------
                response_v_cur=self.v_proj(response_x_normed_cur)
                #---------------------------------------------
                #获得两个V的相似度
                response_v_sim_per_token = torch.nn.functional.cosine_similarity(
                    response_v_pre,
                    response_v_cur,
                    dim=-1)
                sim = response_v_sim_per_token.squeeze(0)#[S]

                #---------------------------------------------
                #根据阈值进行划分4个等级
                threshold_int1 =  sim >= EN_data['skip_response_threshold_int1']
                threshold_int2 = (sim >= EN_data['skip_response_threshold_int2']) & ~threshold_int1
                threshold_int4 = (sim >= EN_data['skip_response_threshold_int4']) & ~threshold_int1 & ~threshold_int2
                threshold_int8 = ~(threshold_int1 | threshold_int2 | threshold_int4)
                #---------------------------------------------
                #根根据4个等级的mask，去挑选response_x部分对应的x
                response_x_normed_int1_resue = response_x_normed_pre[:, threshold_int1, :]  # >0.9。复用

                response_x_normed_int2_delta = response_x_normed_cur[:, threshold_int2, :]-\
                                               response_x_normed_pre[:, threshold_int2, :]  # (0.8, 0.9]，做delta

                response_x_normed_int4_delta = response_x_normed_cur[:, threshold_int4, :]-\
                                               response_x_normed_pre[:, threshold_int4, :]  # (0.7, 0.8]，做delta

                response_x_normed_int8_no    = response_x_normed_cur[:, threshold_int8, :]  # ≤0.7，不做delta
                #---------------------------------------------
                #根根据4个等级的mask，去挑选整个x部分对应的x
                false_tensor = torch.full((EN_prompt,), False, dtype=threshold_int1.dtype).to(threshold_int1.device)
                threshold_int1_full = torch.cat([false_tensor, threshold_int1])
                threshold_int2_full = torch.cat([false_tensor, threshold_int2])
                threshold_int4_full = torch.cat([false_tensor, threshold_int4])

                delta_x = (x_normed - x_normed_pre).half()
                # #---------------------------------------------
                # #输出response部分部分，每个档次的比例。
                # int1_ratio=threshold_int1.float().mean().item()
                # int2_ratio=threshold_int2.float().mean().item()
                # int4_ratio=threshold_int4.float().mean().item()
                # int8_ratio=threshold_int8.float().mean().item()

                # #---------------------------------------------
                # #保存到csv文件。
                # if EN_data['gen_file']:
                #     with open(EN_data['file'], "a", newline="", encoding="utf-8") as f:
                #         csv.writer(f).writerow([
                #             EN_block, EN_step, EN_layer, EN_len, EN_gen,
                #             int1_ratio, int2_ratio, int4_ratio, int8_ratio
                # ])

        #========================
        #q = self.q_proj(x_normed)
        #if not self.init_duquant_params:
        #    self.k_proj.copy_quantizers_duquant_params(self.q_proj)
        #    self.v_proj.copy_quantizers_duquant_params(self.q_proj)
        #k = self.k_proj(x_normed)
        #v = self.v_proj(x_normed)
        #========================


        #=======================================================================
        # response skip by [step]
        #=======================================================================
        if EN_data and EN_data.get('start'):
            if EN_data['step']>=1 and EN_data['layer']>=1:
                #---------------------------------------------------------
                #Q,K,V的计算
                #注意1：复用实际上是相当于使用相同的输入x，走一遍proj。效果是跟拿上一步是一样的
                #注意2：做delta的地方，要加上上一步的，相应区间的值
                #注意3：全集算的话，就相当于把当前的值直接走proj就行了

                #=========================================================
                # Q的处理
                #=========================================================
                #1)新增：使用上一个x去走一遍proj，为了保存scale和zero点
                _= self.q_proj(EN_data['atten_x1'][EN_layer],proj_name='get_scale_zero_point',EN_data=EN_data)

                #2)提示词部分，cur在前面处理过了，要么cur=cur(全计算)，要么cur=pre(skip过)
                # q_prompt= self.q_proj(x_normed_prompt_cur,proj_name='q_prompt',EN_data=EN_data)
                q_prompt= self.q_proj(x_normed_prompt_cur)

                #3)如果是2的倍数，那就要全计算（全局混合模式，跨block连续计数）
                if (EN_step + EN_block * EN_data['steps_per_block']) % EN_data['skip_response_step'] == 0:
                    # q_response= self.q_proj(response_x_normed_cur,proj_name='q_response',EN_data=EN_data)
                    q_response= self.q_proj(x_normed)[:,EN_prompt:,:]
                #4)如果要做delta，并且是非全计算的情况下：
                elif EN_data['is_use_response_delta']:
                    q_response= self.q_proj(x_normed)[:,EN_prompt:,:]#站位而已，会被覆盖

                    q_response[:, threshold_int1, :] = EN_data['atten_q'][EN_layer][:,EN_prompt:,:][:,threshold_int1,:]
                    # q_response[:, threshold_int2, :] = self.q_proj(delta_x,proj_name='delta_int2_full',EN_data=EN_data)[:,threshold_int2_full,:] + EN_data['atten_q'][EN_layer][:,EN_prompt:,:][:,threshold_int2,:]
                    # q_response[:, threshold_int4, :] = self.q_proj(delta_x,proj_name='delta_int4_full',EN_data=EN_data)[:,threshold_int4_full,:] + EN_data['atten_q'][EN_layer][:,EN_prompt:,:][:,threshold_int4,:]
                    q_response[:, threshold_int2, :] = self.q_proj(response_x_normed_int2_delta,proj_name='delta_int2',EN_data=EN_data,threshold=threshold_int2)+EN_data['atten_q'][EN_layer][:,EN_prompt:,:][:,threshold_int2,:]
                    q_response[:, threshold_int4, :] = self.q_proj(response_x_normed_int4_delta,proj_name='delta_int4',EN_data=EN_data,threshold=threshold_int4)+EN_data['atten_q'][EN_layer][:,EN_prompt:,:][:,threshold_int4,:]
                    # q_response[:, threshold_int8, :]= self.q_proj(response_x_normed_int8_no   ,proj_name='delta_int8',EN_data=EN_data,threshold=threshold_int8)
                #5)如果非全计算，并且也不做delta，那就干脆做全计算。
                else:
                    q_response= self.q_proj(x_normed)[:,EN_prompt:,:]

                #6）最后，两部分拼接起来
                q = torch.cat([q_prompt, q_response], dim=1)

                #这是源版本的代码，其实也没执行
                if not self.init_duquant_params:
                    self.k_proj.copy_quantizers_duquant_params(self.q_proj)
                    self.v_proj.copy_quantizers_duquant_params(self.q_proj)

                #=========================================================
                # K的处理
                #=========================================================
                #1)新增：使用上一个x去走一遍proj，为了保存scale和zero点
                _= self.k_proj(EN_data['atten_x1'][EN_layer],proj_name='get_scale_zero_point',EN_data=EN_data)

                #2)提示词部分，cur在前面处理过了，要么cur=cur(全计算)，要么cur=pre(skip过)
                # k_prompt= self.k_proj(x_normed_prompt_cur,proj_name='k_prompt',EN_data=EN_data)
                k_prompt= self.k_proj(x_normed_prompt_cur)

                #3)如果是2的倍数，那就要全计算（全局混合模式，跨block连续计数）
                if (EN_step + EN_block * EN_data['steps_per_block']) % EN_data['skip_response_step'] == 0:
                    # k_response= self.k_proj(response_x_normed_cur,proj_name='k_response',EN_data=EN_data)
                    k_response= self.k_proj(x_normed)[:,EN_prompt:,:]
                #4)如果要做delta，并且是非全计算的情况下：
                elif EN_data['is_use_response_delta']:
                    k_response= self.k_proj(x_normed)[:,EN_prompt:,:]#站位而已，会被覆盖
                    # ---------------------------------------------
                    k_response[:, threshold_int1, :] = EN_data['atten_k'][EN_layer][:,EN_prompt:,:][:,threshold_int1,:]
                    # k_response[:, threshold_int2, :] = self.k_proj(delta_x,proj_name='delta_int2_full',EN_data=EN_data)[:,threshold_int2_full,:] + EN_data['atten_k'][EN_layer][:,EN_prompt:,:][:,threshold_int2,:]
                    # k_response[:, threshold_int4, :] = self.k_proj(delta_x,proj_name='delta_int4_full',EN_data=EN_data)[:,threshold_int4_full,:] + EN_data['atten_k'][EN_layer][:,EN_prompt:,:][:,threshold_int4,:]
                    # ---------------------------------------------
                    # k_response[:, threshold_int1, :]= self.k_proj(response_x_normed_int1_resue,proj_name='delta_int1',EN_data=EN_data,threshold=threshold_int1)
                    k_response[:, threshold_int2, :]= self.k_proj(response_x_normed_int2_delta,proj_name='delta_int2',EN_data=EN_data,threshold=threshold_int2)+EN_data['atten_k'][EN_layer][:,EN_prompt:,:][:,threshold_int2,:]
                    k_response[:, threshold_int4, :]= self.k_proj(response_x_normed_int4_delta,proj_name='delta_int4',EN_data=EN_data,threshold=threshold_int4)+EN_data['atten_k'][EN_layer][:,EN_prompt:,:][:,threshold_int4,:]
                    # k_response[:, threshold_int8, :]= self.k_proj(response_x_normed_int8_no   ,proj_name='delta_int8',EN_data=EN_data,threshold=threshold_int8)
                #5)如果非全计算，并且也不做delta，那就干脆做全计算。
                else:
                    # k_response= self.k_proj(response_x_normed_cur,proj_name='k_response',EN_data=EN_data)
                    k_response= self.k_proj(x_normed)[:,EN_prompt:,:]

                #6）最后，两部分拼接起来
                k = torch.cat([k_prompt, k_response], dim=1)

                #=========================================================
                # V的处理
                #=========================================================
                #1)新增：使用上一个x去走一遍proj，为了保存scale和zero点
                _= self.v_proj(EN_data['atten_x1'][EN_layer],proj_name='get_scale_zero_point',EN_data=EN_data)

                #2)提示词部分，cur在前面处理过了，要么cur=cur(全计算)，要么cur=pre(skip过)
                # v_prompt= self.v_proj(x_normed_prompt_cur,proj_name='v_prompt',EN_data=EN_data)
                v_prompt= self.v_proj(x_normed_prompt_cur)

                #3)如果是2的倍数，那就要全计算（全局混合模式，跨block连续计数）
                if (EN_step + EN_block * EN_data['steps_per_block']) % EN_data['skip_response_step'] == 0:
                    # v_response= self.v_proj(response_x_normed_cur,proj_name='v_response',EN_data=EN_data)
                    v_response= self.v_proj(x_normed)[:,EN_prompt:,:]
                #4)如果要做delta，并且是非全计算的情况下：
                elif EN_data['is_use_response_delta']:
                    v_response= self.v_proj(x_normed)[:,EN_prompt:,:]#站位而已，会被覆盖
                    # ---------------------------------------------
                    v_response[:, threshold_int1, :] = EN_data['atten_v'][EN_layer][:,EN_prompt:,:][:,threshold_int1,:]
                    # v_response[:, threshold_int2, :] = self.v_proj(delta_x,proj_name='delta_int2_full',EN_data=EN_data)[:,threshold_int2_full,:] + EN_data['atten_v'][EN_layer][:,EN_prompt:,:][:,threshold_int2,:]
                    # v_response[:, threshold_int4, :] = self.v_proj(delta_x,proj_name='delta_int4_full',EN_data=EN_data)[:,threshold_int4_full,:] + EN_data['atten_v'][EN_layer][:,EN_prompt:,:][:,threshold_int4,:]
                    # ---------------------------------------------
                    # v_response[:, threshold_int1, :]= self.v_proj(response_x_normed_int1_resue,proj_name='delta_int1',EN_data=EN_data,threshold=threshold_int1)
                    v_response[:, threshold_int2, :]= self.v_proj(response_x_normed_int2_delta,proj_name='delta_int2',EN_data=EN_data,threshold=threshold_int2)+EN_data['atten_v'][EN_layer][:,EN_prompt:,:][:,threshold_int2,:]
                    v_response[:, threshold_int4, :]= self.v_proj(response_x_normed_int4_delta,proj_name='delta_int4',EN_data=EN_data,threshold=threshold_int4)+EN_data['atten_v'][EN_layer][:,EN_prompt:,:][:,threshold_int4,:]
                    # v_response[:, threshold_int8, :]= self.v_proj(response_x_normed_int8_no   ,proj_name='delta_int8',EN_data=EN_data,threshold=threshold_int8)
                #5)如果非全计算，并且也不做delta，那就干脆做全计算。
                else:
                    # v_response= self.v_proj(response_x_normed_cur,proj_name='v_response',EN_data=EN_data)
                    v_response= self.v_proj(x_normed)[:,EN_prompt:,:]

                #6）最后，两部分拼接起来
                v = torch.cat([v_prompt, v_response], dim=1)
            #---------------------------------------------------------------------
            else:
                q = self.q_proj(x_normed)
                if not self.init_duquant_params:
                    self.k_proj.copy_quantizers_duquant_params(self.q_proj)
                    self.v_proj.copy_quantizers_duquant_params(self.q_proj)
                k = self.k_proj(x_normed)
                v = self.v_proj(x_normed)
        else:
            q = self.q_proj(x_normed)
            if not self.init_duquant_params:
                self.k_proj.copy_quantizers_duquant_params(self.q_proj)
                self.v_proj.copy_quantizers_duquant_params(self.q_proj)
            k = self.k_proj(x_normed)
            v = self.v_proj(x_normed)

        if EN_data and EN_data.get('debug') == 1:
            q_debug = self.q_proj(x_normed)
            err = q_debug - q
            print(f"block={EN_block}, step={EN_step}, layer={EN_layer}, self.q_proj err = {torch.abs(err).mean(dim=-1)}")

        if EN_data and EN_data.get('debug') == 1:
            k_debug = self.k_proj(x_normed)
            err = k_debug - k
            print(f"block={EN_block}, step={EN_step}, layer={EN_layer}, self.k_proj err = {torch.abs(err).mean(dim=-1)}")

        if EN_data and EN_data.get('debug') == 1:
            v_debug = self.v_proj(x_normed)
            err = v_debug - v
            print(f"block={EN_block}, step={EN_step}, layer={EN_layer}, self.v_proj err = {torch.abs(err).mean(dim=-1)}")

        if EN_data and EN_data.get('start'):
            EN_data.setdefault('atten_q', {})[EN_layer] = q
            EN_data.setdefault('atten_k', {})[EN_layer] = k
            EN_data.setdefault('atten_v', {})[EN_layer] = v

            #==============================================
            if EN_data['step']>=1 and EN_data['layer']>=1:
                #1）prompt部分：如果复用，则cur=pre的，在前面已经做了，如果不复用，cur=cur
                atten_x1_prompt=x_normed_prompt_cur

                #2）如果要全计算，那就保留最新的这个x输入（全局混合模式，跨block连续计数）
                if (EN_step + EN_block * EN_data['steps_per_block']) % EN_data['skip_response_step'] == 0:
                    atten_x1_response=response_x_normed_cur.clone()
                #3) 除此之外，如果想做delta，那int1复用，int2和int4要用最新的，int8全计算也用最新的
                elif EN_data['is_use_response_delta']:
                    atten_x1_response=response_x_normed_cur.clone()#先站位，后面可能会被覆盖
                    atten_x1_response[:, threshold_int1, :]=response_x_normed_pre[:, threshold_int1, :]
                    #其余int2/int4，以及int8都使用最新的就行了。
                #4）否则，不是全计算的的时候，且也不想做delta，那就当全计算来得了
                else:
                    atten_x1_response=response_x_normed_cur.clone()

                #-----------------------------------------------
                #5）最后拼接起来。其实prompt部分要么用cur，要么用pre。
                # response部分只有int1这种复用的要用pre，其余的都要用cur
                EN_data.setdefault('atten_x1',{})[EN_layer]=torch.cat([atten_x1_prompt, atten_x1_response], dim=1)
            else:
                #刚开始第0步的时候
                EN_data.setdefault('atten_x1',{})[EN_layer] = x_normed

        
        # print(f"Before attention call: EN_data = {EN_data}")

        # Get attention scores.
        if self._activation_checkpoint_fn is not None:
            att, cache = self._activation_checkpoint_fn(  # type: ignore
                self.attention, q, k, v, attention_bias, layer_past=layer_past, use_cache=use_cache
            )
        else:
            #========================================================
            att, cache = self.attention(
                q, k, v,
                attention_bias,
                layer_past=layer_past,
                use_cache=use_cache,
                EN_data=EN_data,
                threshold_int1= threshold_int1,
                threshold_int2= threshold_int2,
                threshold_int4= threshold_int4,
                threshold_int8= threshold_int8,
                )
            #========================================================


        # Add attention scores.
        # shape: (B, T, C)
        x = x + self.dropout(att)
        # Add feed-forward projection.
        # shape: (batch_size, seq_len, d_model)
        og_x = x
        if self._activation_checkpoint_fn is not None:
            x = self._activation_checkpoint_fn(self.ff_norm, x)  # type: ignore
        else:
            x = self.ff_norm(x)

        #==================================================================

        #===================================
        #用户增加的变量
        #===================================
        if EN_data and EN_data.get('start'):
            ffn_x1=x

        #========================
        #x_ff = self.ff_proj(x)
        #========================
        if EN_data and EN_data.get('start'):
            if EN_data['step']>=1 and EN_data['layer']>=1:


                #----------------------------------------------------------------
                # 输入的ffn1的x
                ffn_x1_prompt_cur=ffn_x1[:, :EN_prompt, :]
                ffn_x1_prompt_pre=EN_data['ffn_x1'][EN_layer][:, :EN_prompt, :]
                ffn_x1_response_cur=ffn_x1[:, EN_prompt:, :]
                ffn_x1_response_pre=EN_data['ffn_x1'][EN_layer][:, EN_prompt:, :]

                delta_ffn_x1 = (ffn_x1 - EN_data['ffn_x1'][EN_layer]).half()
                #---------------------------------------------------------------
                #处理prompt部分
                #---------------------------------------------------------------
                with torch.no_grad():
                    # #1）前10个layer全部skip
                    # if EN_layer > 0 and EN_layer < EN_data['skip_prompt_layer']:
                    #     ffn_x1_prompt_cur = ffn_x1_prompt_pre
                    # #2）后续的11~31个layer，如果是5的倍数，那就全部计算。
                    # elif (EN_step + EN_block * EN_data['steps_per_block']) % EN_data['skip_prompt_step'] == 0:
                    #     ffn_x1_prompt_cur = ffn_x1_prompt_cur
                    # #3) 后续11~31个layer，不是计算的情况的话，就会被全复用
                    # else:
                    #     ffn_x1_prompt_cur = ffn_x1_prompt_pre
                    
                    if (EN_step + EN_block * EN_data['steps_per_block']) % EN_data['skip_prompt_step'] == 0:#非指定步数的时候，那就复用。
                        ffn_x1_prompt_cur = ffn_x1_prompt_cur
                    elif EN_layer < EN_data['skip_prompt_layer']:
                        ffn_x1_prompt_cur = ffn_x1_prompt_pre

                #---------------------------------------------------------------
                #处理response部分
                #---------------------------------------------------------------
                ffn_x1_response_int1_resue = ffn_x1_response_pre[:, threshold_int1, :]  # >0.9。复用
                ffn_x1_response_int2_delta = ffn_x1_response_cur[:, threshold_int2, :]-\
                                            ffn_x1_response_pre[:, threshold_int2, :]  # (0.8, 0.9]，做delta
                ffn_x1_response_int4_delta = ffn_x1_response_cur[:, threshold_int4, :]-\
                                            ffn_x1_response_pre[:, threshold_int4, :]  # (0.7, 0.8]，做delta
                ffn_x1_response_int8_no    = ffn_x1_response_cur[:, threshold_int8, :]  # ≤0.7，不做delta

    

                #=========================================================
                # FF_Proj的处理
                #=========================================================
                #1)新增：使用上一个x去走一遍proj，为了保存scale和zero点
                _= self.ff_proj(EN_data['ffn_x1'][EN_layer],proj_name='get_scale_zero_point',EN_data=EN_data)

                #2)提示词部分，cur在前面处理过了，要么cur=cur(全计算)，要么cur=pre(skip过)
                # ff_prompt = self.ff_proj(ffn_x1_prompt_cur,proj_name='ff_prompt',EN_data=EN_data)
                ff_prompt = self.ff_proj(ffn_x1_prompt_cur)

                #3)如果是2的倍数，那就要全计算（全局混合模式，跨block连续计数）
                if (EN_step + EN_block * EN_data['steps_per_block']) % EN_data['skip_response_step'] == 0:
                    # ff_response= self.ff_proj(ffn_x1_response_cur,proj_name='ff_response',EN_data=EN_data)
                    ff_response= self.ff_proj(ffn_x1)[:,EN_prompt:,:]
                #4)如果要做delta，并且是非全计算的情况下：
                elif EN_data['is_use_response_delta']:
                    ff_response= self.ff_proj(ffn_x1)[:,EN_prompt:,:]#站位而已，会被覆盖
                    #---------------------------------------------
                    ff_response[:, threshold_int1, :] = EN_data['ffn_ff'][EN_layer][:,EN_prompt:,:][:,threshold_int1,:]
                    # ff_response[:, threshold_int2, :] = self.ff_proj(delta_ffn_x1,proj_name='delta_int2_full',EN_data=EN_data)[:,threshold_int2_full,:] + EN_data['ffn_ff'][EN_layer][:,EN_prompt:,:][:,threshold_int2,:]
                    # ff_response[:, threshold_int4, :] = self.ff_proj(delta_ffn_x1,proj_name='delta_int4_full',EN_data=EN_data)[:,threshold_int4_full,:] + EN_data['ffn_ff'][EN_layer][:,EN_prompt:,:][:,threshold_int4,:]
                    # ---------------------------------------------
                    # ff_response[:, threshold_int1, :]= self.ff_proj(ffn_x1_response_int1_resue,proj_name='delta_int1',EN_data=EN_data,threshold=threshold_int1)
                    ff_response[:, threshold_int2, :]= self.ff_proj(ffn_x1_response_int2_delta,proj_name='delta_int2',EN_data=EN_data,threshold=threshold_int2)+EN_data['ffn_ff'][EN_layer][:,EN_prompt:,:][:,threshold_int2,:]
                    ff_response[:, threshold_int4, :]= self.ff_proj(ffn_x1_response_int4_delta,proj_name='delta_int4',EN_data=EN_data,threshold=threshold_int4)+EN_data['ffn_ff'][EN_layer][:,EN_prompt:,:][:,threshold_int4,:]
                    # ff_response[:, threshold_int8, :]= self.ff_proj(ffn_x1_response_int8_no   ,proj_name='delta_int8',EN_data=EN_data,threshold=threshold_int8)
                #5)如果非全计算，并且也不做delta，那就干脆做全计算。
                else:
                    # ff_response= self.ff_proj(ffn_x1_response_cur,proj_name='ff_response',EN_data=EN_data)
                    ff_response= self.ff_proj(ffn_x1)[:,EN_prompt:,:]

                #6）最后，两部分拼接起来
                x_ff = torch.cat([ff_prompt, ff_response], dim=1)
            #------------------------------
            else:#第0步骤的时候
                x_ff = self.ff_proj(x)
        else:#不做优化的时候
            x_ff = self.ff_proj(x)

        if EN_data and EN_data.get('debug') == 1:
            x_ff_debug = self.ff_proj(x)
            err = x_ff_debug - x_ff
            print(f"block={EN_block}, step={EN_step}, layer={EN_layer}, self.ff_proj err = {torch.abs(err).mean(dim=-1)}")






        #========================
        if not self.init_duquant_params:
            self.up_proj.copy_quantizers_duquant_params(self.ff_proj)
        #x = self.up_proj(x)  # new add
        #========================
        if EN_data and EN_data.get('start'):
            if EN_data['step']>=1 and EN_data['layer']>=1:

                #=========================================================
                # UP_Proj的处理
                #=========================================================
                #1)新增：使用上一个x去走一遍proj，为了保存scale和zero点
                _= self.up_proj(EN_data['ffn_x1'][EN_layer],proj_name='get_scale_zero_point',EN_data=EN_data)

                #2)提示词部分，cur在前面处理过了，要么cur=cur(全计算)，要么cur=pre(skip过)
                # up_prompt = self.up_proj(ffn_x1_prompt_cur,proj_name='up_prompt',EN_data=EN_data)
                up_prompt = self.up_proj(ffn_x1_prompt_cur)

                #3)如果是2的倍数，那就要全计算（全局混合模式，跨block连续计数）
                if (EN_step + EN_block * EN_data['steps_per_block']) % EN_data['skip_response_step'] == 0:
                    # up_response= self.up_proj(ffn_x1_response_cur,proj_name='up_response',EN_data=EN_data)
                    up_response= self.up_proj(ffn_x1)[:,EN_prompt:,:]
                #4)如果要做delta，并且是非全计算的情况下：
                elif EN_data['is_use_response_delta']:
                    up_response= self.up_proj(ffn_x1)[:,EN_prompt:,:]#站位而已，会被覆盖
                    #---------------------------------------------
                    up_response[:, threshold_int1, :] = EN_data['ffn_up'][EN_layer][:,EN_prompt:,:][:,threshold_int1,:]
                    # up_response[:, threshold_int2, :] = self.up_proj(delta_ffn_x1,proj_name='delta_int2_full',EN_data=EN_data)[:,threshold_int2_full,:] + EN_data['ffn_up'][EN_layer][:,EN_prompt:,:][:,threshold_int2,:]
                    # up_response[:, threshold_int4, :] = self.up_proj(delta_ffn_x1,proj_name='delta_int4_full',EN_data=EN_data)[:,threshold_int4_full,:] + EN_data['ffn_up'][EN_layer][:,EN_prompt:,:][:,threshold_int4,:]
                    # ---------------------------------------------
                    # up_response[:, threshold_int1, :]= self.up_proj(ffn_x1_response_int1_resue,proj_name='delta_int1',EN_data=EN_data,threshold=threshold_int1)
                    up_response[:, threshold_int2, :]= self.up_proj(ffn_x1_response_int2_delta,proj_name='delta_int2',EN_data=EN_data,threshold=threshold_int2)+EN_data['ffn_up'][EN_layer][:,EN_prompt:,:][:,threshold_int2,:]
                    up_response[:, threshold_int4, :]= self.up_proj(ffn_x1_response_int4_delta,proj_name='delta_int4',EN_data=EN_data,threshold=threshold_int4)+EN_data['ffn_up'][EN_layer][:,EN_prompt:,:][:,threshold_int4,:]
                    # up_response[:, threshold_int8, :]= self.up_proj(ffn_x1_response_int8_no   ,proj_name='delta_int8',EN_data=EN_data,threshold=threshold_int8)
                #5)如果非全计算，并且也不做delta，那就干脆做全计算。
                else:
                    # up_response= self.up_proj(ffn_x1_response_cur,proj_name='up_response',EN_data=EN_data)
                    up_response= self.up_proj(ffn_x1)[:,EN_prompt:,:]

                #6）最后，两部分拼接起来
                x_up = torch.cat([up_prompt, up_response], dim=1)
            #------------------------------
            else:#第0步骤的时候
                x_up = self.up_proj(x)
        else:#不做优化的时候
            x_up = self.up_proj(x)

        if EN_data and EN_data.get('debug') == 1:
            x_up_debug = self.up_proj(x)
            err = x_up_debug - x_up
            print(f"block={EN_block}, step={EN_step}, layer={EN_layer}, self.up_proj err = {torch.abs(err).mean(dim=-1)}")
        #===================================
        x=x_up#增加
        #===================================


        if EN_data and EN_data.get('start'):
            EN_data.setdefault('ffn_ff', {})[EN_layer] = x_ff
            EN_data.setdefault('ffn_up', {})[EN_layer] = x_up

            #==============================================
            if EN_data['step']>=1 and EN_data['layer']>=1:
                #1）prompt部分：如果复用，则cur=pre的，在前面已经做了，如果不复用，cur=cur
                ffn_x1_prompt=ffn_x1_prompt_cur

                #2）如果要全计算，那就保留最新的这个x输入（全局混合模式，跨block连续计数）
                if (EN_step + EN_block * EN_data['steps_per_block']) % EN_data['skip_response_step'] == 0:
                    ffn_x1_response=ffn_x1_response_cur.clone()
                #3) 除此之外，如果想做delta，那int1复用，int2和int4要用最新的，int8全计算也用最新的
                elif EN_data['is_use_response_delta']:
                    ffn_x1_response=ffn_x1_response_cur.clone()#先站位，后面可能会被覆盖
                    ffn_x1_response[:, threshold_int1, :]=ffn_x1_response_pre[:, threshold_int1, :]
                    #其余int2/int4，以及int8都使用最新的就行了。
                #4）否则，不是全计算的的时候，且也不想做delta，那就当全计算来得了
                else:
                    ffn_x1_response=ffn_x1_response_cur.clone()

                #-----------------------------------------------
                #5）最后拼接起来。其实prompt部分要么用cur，要么用pre。
                # response部分只有int1这种复用的要用pre，其余的都要用cur
                EN_data.setdefault('ffn_x1',{})[EN_layer]=torch.cat([ffn_x1_prompt, ffn_x1_response], dim=1)
            else:
                #刚开始第0步的时候
                EN_data.setdefault('ffn_x1',{})[EN_layer] = ffn_x1

        #------------------------------------
        #原始的代码
        # x, x_up = self.ff_proj(x), self.up_proj(x) # new add
        if self._activation_checkpoint_fn is not None:
            x_ff = self._activation_checkpoint_fn(self.act, x_ff)  # type: ignore
        else:
            x_ff = self.act(x_ff)
        x = x_ff * x # new add
        #------------------------------------




        #===================================
        #用户增加的变量
        #===================================
        if EN_data and EN_data.get('start'):
            ffn_x2=x


        #========================
        #x = self.ff_out(x)
        #========================
        if EN_data and EN_data.get('start'):
            if EN_data['step']>=1 and EN_data['layer']>=1:


                #----------------------------------------------------------------
                # 输入的ffn1的x
                ffn_x2_prompt_cur=ffn_x2[:, :EN_prompt, :]
                ffn_x2_prompt_pre=EN_data['ffn_x2'][EN_layer][:, :EN_prompt, :]
                ffn_x2_response_cur=ffn_x2[:, EN_prompt:, :]
                ffn_x2_response_pre=EN_data['ffn_x2'][EN_layer][:, EN_prompt:, :]

                delta_ffn_x2 = (ffn_x2 - EN_data['ffn_x2'][EN_layer]).half()
                #---------------------------------------------------------------
                #处理prompt部分
                #---------------------------------------------------------------
                with torch.no_grad():
                    # #1）前10个layer全部skip
                    # if EN_layer > 0 and EN_layer < EN_data['skip_prompt_layer']:
                    #     ffn_x2_prompt_cur = ffn_x2_prompt_pre
                    # #2）后续的11~31个layer，如果是5的倍数，那就全部计算。
                    # elif (EN_step + EN_block * EN_data['steps_per_block']) % EN_data['skip_prompt_step'] == 0:
                    #     ffn_x2_prompt_cur = ffn_x2_prompt_cur
                    # #3) 后续11~31个layer，不是计算的情况的话，就会被全复用
                    # else:
                    #     ffn_x2_prompt_cur = ffn_x2_prompt_pre
                    
                    if (EN_step + EN_block * EN_data['steps_per_block']) % EN_data['skip_prompt_step'] == 0:#非指定步数的时候，那就复用。
                        ffn_x2_prompt_cur = ffn_x2_prompt_cur
                    elif EN_layer < EN_data['skip_prompt_layer']:
                        ffn_x2_prompt_cur = ffn_x2_prompt_pre

                #---------------------------------------------------------------
                #处理response部分
                #---------------------------------------------------------------
                ffn_x2_response_int1_resue = ffn_x2_response_pre[:, threshold_int1, :]  # >0.9。复用
                ffn_x2_response_int2_delta = ffn_x2_response_cur[:, threshold_int2, :]-\
                                            ffn_x2_response_pre[:, threshold_int2, :]  # (0.8, 0.9]，做delta
                ffn_x2_response_int4_delta = ffn_x2_response_cur[:, threshold_int4, :]-\
                                            ffn_x2_response_pre[:, threshold_int4, :]  # (0.7, 0.8]，做delta
                ffn_x2_response_int8_no    = ffn_x2_response_cur[:, threshold_int8, :]  # ≤0.7，不做delta



                #=========================================================
                # FF_Proj的处理
                #=========================================================
                #1)新增：使用上一个x去走一遍proj，为了保存scale和zero点
                _= self.ff_out(EN_data['ffn_x2'][EN_layer],proj_name='get_scale_zero_point',EN_data=EN_data)

                #2)提示词部分，cur在前面处理过了，要么cur=cur(全计算)，要么cur=pre(skip过)
                # ffout_prompt = self.ff_out(ffn_x2_prompt_cur,proj_name='ffout_prompt',EN_data=EN_data)
                ffout_prompt = self.ff_out(ffn_x2_prompt_cur)


                #3)如果是2的倍数，那就要全计算（全局混合模式，跨block连续计数）
                if (EN_step + EN_block * EN_data['steps_per_block']) % EN_data['skip_response_step'] == 0:
                    # ffout_response= self.ff_out(ffn_x2_response_cur,proj_name='ffout_response',EN_data=EN_data)
                    ffout_response= self.ff_out(ffn_x2)[:,EN_prompt:,:]
                #4)如果要做delta，并且是非全计算的情况下：
                elif EN_data['is_use_response_delta']:
                    ffout_response= self.ff_out(ffn_x2)[:,EN_prompt:,:]#站位而已，会被覆盖
                    #---------------------------------------------
                    ffout_response[:, threshold_int1, :] = EN_data['ffn_ou'][EN_layer][:,EN_prompt:,:][:,threshold_int1,:]
                    # ffout_response[:, threshold_int2, :] = self.ff_out(delta_ffn_x2,proj_name='delta_int2_full',EN_data=EN_data)[:,threshold_int2_full,:] + EN_data['ffn_ou'][EN_layer][:,EN_prompt:,:][:,threshold_int2,:]
                    # ffout_response[:, threshold_int4, :] = self.ff_out(delta_ffn_x2,proj_name='delta_int4_full',EN_data=EN_data)[:,threshold_int4_full,:] + EN_data['ffn_ou'][EN_layer][:,EN_prompt:,:][:,threshold_int4,:]
                    # ---------------------------------------------
                    # ffout_response[:, threshold_int1, :]= self.ff_out(ffn_x2_response_int1_resue,proj_name='delta_int1',EN_data=EN_data,threshold=threshold_int1)
                    ffout_response[:, threshold_int2, :]= self.ff_out(ffn_x2_response_int2_delta,proj_name='delta_int2',EN_data=EN_data,threshold=threshold_int2)+EN_data['ffn_ou'][EN_layer][:,EN_prompt:,:][:,threshold_int2,:]
                    ffout_response[:, threshold_int4, :]= self.ff_out(ffn_x2_response_int4_delta,proj_name='delta_int4',EN_data=EN_data,threshold=threshold_int4)+EN_data['ffn_ou'][EN_layer][:,EN_prompt:,:][:,threshold_int4,:]
                    # ffout_response[:, threshold_int8, :]= self.ff_out(ffn_x2_response_int8_no   ,proj_name='delta_int8',EN_data=EN_data,threshold=threshold_int8)
                #5)如果非全计算，并且也不做delta，那就干脆做全计算。
                else:
                    # ffout_response= self.ff_out(ffn_x2_response_cur,proj_name='ffout_response',EN_data=EN_data)
                    ffout_response= self.ff_out(ffn_x2)[:,EN_prompt:,:]

                #6）最后，两部分拼接起来
                ffn_ou = torch.cat([ffout_prompt, ffout_response], dim=1)
            #------------------------------
            else:#第0步骤的时候
                ffn_ou = self.ff_out(x)
        else:#不做优化的时候
            ffn_ou = self.ff_out(x)

        if EN_data and EN_data.get('debug') == 1:
            ffn_ou_debug = self.ff_out(x)
            err = ffn_ou_debug - ffn_ou
            print(f"block={EN_block}, step={EN_step}, layer={EN_layer}, self.ff_out err = {torch.abs(err).mean(dim=-1)}")
        #===================================
        x=ffn_ou#增加
        #===================================

        if EN_data and EN_data.get('start'):
            EN_data.setdefault('ffn_ou', {})[EN_layer] = ffn_ou
            #==============================================
            if EN_data['step']>=1 and EN_data['layer']>=1:

                #1）prompt部分：如果复用，则cur=pre的，在前面已经做了，如果不复用，cur=cur
                ffn_x2_prompt=ffn_x2_prompt_cur

                #2）如果要全计算，那就保留最新的这个x输入（全局混合模式，跨block连续计数）
                if (EN_step + EN_block * EN_data['steps_per_block']) % EN_data['skip_response_step'] == 0:
                    ffn_x2_response=ffn_x2_response_cur.clone()
                #3) 除此之外，如果想做delta，那int1复用，int2和int4要用最新的，int8全计算也用最新的
                elif EN_data['is_use_response_delta']:
                    ffn_x2_response=ffn_x2_response_cur.clone()#先站位，后面可能会被覆盖
                    ffn_x2_response[:, threshold_int1, :]=ffn_x2_response_pre[:, threshold_int1, :]
                    #其余int2/int4，以及int8都使用最新的就行了。
                #4）否则，不是全计算的的时候，且也不想做delta，那就当全计算来得了
                else:
                    ffn_x2_response=ffn_x2_response_cur.clone()

                #-----------------------------------------------
                #5）最后拼接起来。其实prompt部分要么用cur，要么用pre。
                # response部分只有int1这种复用的要用pre，其余的都要用cur
                EN_data.setdefault('ffn_x2',{})[EN_layer]=torch.cat([ffn_x2_prompt, ffn_x2_response], dim=1)
            else:
                #刚开始第0步的时候
                EN_data.setdefault('ffn_x2',{})[EN_layer] = ffn_x2



        x = self.dropout(x)
        x = og_x + x

        self.init_duquant_params = torch.tensor(1)

        return x, cache


    def attention(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        attention_bias: Optional[torch.Tensor] = None,
        layer_past: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        use_cache: bool = False,
        EN_data: Optional[dict[str, any]] = None,
        threshold_int1= None,
        threshold_int2= None,
        threshold_int4= None,
        threshold_int8= None,

    ) -> Tuple[torch.Tensor, Optional[Tuple[torch.Tensor, torch.Tensor]]]:
        B, T, C = q.size()  # batch size, sequence length, d_model
        dtype = k.dtype

        # Optionally apply layer norm to keys and queries.
        if self.config.attention_layer_norm:
            if self.q_norm is not None and self.k_norm is not None:
                q = self.q_norm(q).to(dtype=dtype)
                k = self.k_norm(k).to(dtype=dtype)

        # Move head forward to be next to the batch dim.
        # shape: (B, nh, T, hs)
        q = q.view(B, T, self.config.n_heads, C // self.config.n_heads).transpose(1, 2)
        # shape: (B, n_kv_h, T, hs)
        k = k.view(B, T, self.config.effective_n_kv_heads, C // self.config.n_heads).transpose(1, 2)
        # shape: (B, n_kv_h, T, hs)
        v = v.view(B, T, self.config.effective_n_kv_heads, C // self.config.n_heads).transpose(1, 2)

        if layer_past is not None:
            past_key, past_value = layer_past
            k = torch.cat((past_key, k), dim=-2)
            v = torch.cat((past_value, v), dim=-2)

        present = (k, v) if use_cache else None
        query_len, key_len = q.shape[-2], k.shape[-2]  # could be different if layer_past not None

        if self.config.rope:
            # Apply rotary embeddings.
            q, k = self.rotary_emb(q, k)

        if attention_bias is not None:
            # Resize and cast attention bias.
            # The current dtype of the attention bias might not match the dtype that the SDP attn function will
            # run in if AMP is enabled, and this can be a problem if some tokens are masked out due to padding
            # as down-casting the attention bias to the autocast precision will result in -infs, which will
            # cause the SDP attn function to produce NaNs.
            attention_bias = self._cast_attn_bias(
                attention_bias[:, :, key_len - query_len : key_len, :key_len], dtype
            )

        if EN_data and EN_data.get('start'):
            EN_block, EN_step, EN_layer, EN_len, EN_gen= \
            EN_data['block'], EN_data['step'], EN_data['layer'], EN_data['len'], EN_data['gen']
        # Get the attention scores.
        # shape: (B, nh, T, hs)
        # print(f"Before _scaled_dot_product_attention call: EN_data = {EN_data}")

        att = self._scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=None,
            dropout_p=0.0 if not self.training else self.config.attention_dropout,
            is_causal=False,
            EN_data=EN_data,
            threshold_int1= threshold_int1,
            threshold_int2= threshold_int2,
            threshold_int4= threshold_int4,
            threshold_int8= threshold_int8,
        )

        if EN_data and EN_data.get('start'):
            EN_data.setdefault('atten_q_head', {})[EN_layer] = q
            EN_data.setdefault('atten_k_head', {})[EN_layer] = k
            EN_data.setdefault('atten_v_head', {})[EN_layer] = v

        # Re-assemble all head outputs side-by-side.
        att = att.transpose(1, 2).contiguous().view(B, T, C)

        # ====================================================================
        # Apply output projection.
        atten_x2=att
        #==========================
        #result_att=self.attn_out(att)
        #==========================

        if EN_data and EN_data.get('start'):
            EN_block, EN_step, EN_layer, EN_len, EN_gen= \
            EN_data['block'], EN_data['step'], EN_data['layer'], EN_data['len'], EN_data['gen']
            EN_prompt=int(EN_len - EN_gen)
            #print(f"block={EN_block}, step={EN_step}, layer={EN_layer}, len={x_normed.shape[-2]}")
            if EN_data['step']>=1 and EN_data['layer']>=1:
                #----------------------------------------------------------------
                # 输入的ffn1的x
                atten_x2_prompt_cur=atten_x2[:, :EN_prompt, :]
                atten_x2_prompt_pre=EN_data['atten_x2'][EN_layer][:, :EN_prompt, :]
                atten_x2_response_cur=atten_x2[:, EN_prompt:, :]
                atten_x2_response_pre=EN_data['atten_x2'][EN_layer][:, EN_prompt:, :]

                atten_x2_delta = (atten_x2 - EN_data['atten_x2'][EN_layer]).half()
                # atten_x2_prompt_cur_debug=atten_x2[:, :EN_prompt, :]
                # atten_x2_response_cur_debug=atten_x2[:, EN_prompt:, :]
                
                #---------------------------------------------------------------
                #处理prompt部分
                #---------------------------------------------------------------
                with torch.no_grad():
                    # #1）前10个layer全部skip
                    # if EN_layer > 0 and EN_layer < EN_data['skip_prompt_layer']:
                    #     atten_x2_prompt_cur = atten_x2_prompt_pre
                    # #2）后续的11~31个layer，如果是5的倍数，那就全部计算。
                    # elif (EN_step + EN_block * EN_data['steps_per_block']) % EN_data['skip_prompt_step'] == 0:
                    #     atten_x2_prompt_cur = atten_x2_prompt_cur
                    # else:#3) 后续11~31个layer，不是计算的情况的话，就会被全复用
                    #     atten_x2_prompt_cur = atten_x2_prompt_pre

                    if (EN_step + EN_block * EN_data['steps_per_block']) % EN_data['skip_prompt_step'] == 0:#非指定步数的时候，那就复用。
                        atten_x2_prompt_cur = atten_x2_prompt_cur
                    elif EN_layer < EN_data['skip_prompt_layer']:
                        atten_x2_prompt_cur = atten_x2_prompt_pre

                #---------------------------------------------------------------
                #处理response部分
                #---------------------------------------------------------------
                atten_x2_response_int1_resue = atten_x2_response_pre[:, threshold_int1, :]  # >0.9。复用
                atten_x2_response_int2_delta = atten_x2_response_cur[:, threshold_int2, :]-\
                                               atten_x2_response_pre[:, threshold_int2, :]  # (0.8, 0.9]，做delta
                atten_x2_response_int4_delta = atten_x2_response_cur[:, threshold_int4, :]-\
                                               atten_x2_response_pre[:, threshold_int4, :]  # (0.7, 0.8]，做delta
                atten_x2_response_int8_no    = atten_x2_response_cur[:, threshold_int8, :]  # ≤0.7，不做delta

                false_tensor = torch.full((EN_prompt,), False, dtype=threshold_int1.dtype).to(threshold_int1.device)
                threshold_int1_full = torch.cat([false_tensor, threshold_int1])
                threshold_int2_full = torch.cat([false_tensor, threshold_int2])
                threshold_int4_full = torch.cat([false_tensor, threshold_int4])

                #=========================================================
                # ATT_Proj的处理
                #=========================================================
                #1)新增：使用上一个x去走一遍proj，为了保存scale和zero点
                _= self.attn_out(EN_data['atten_x2'][EN_layer],proj_name='get_scale_zero_point',EN_data=EN_data)

                #=========================================================
                # # debug
                # att_prompt_debug = self.attn_out(atten_x2_prompt_cur_debug,proj_name='att_prompt',EN_data=EN_data)
                # att_response_debug = self.attn_out(atten_x2_response_cur_debug,proj_name='att_response',EN_data=EN_data)
                # atten_o_debug = torch.cat([att_prompt_debug, att_response_debug], dim=1)
                #=========================================================

                #2)提示词部分，cur在前面处理过了，要么cur=cur(全计算)，要么cur=pre(skip过)
                # att_prompt = self.attn_out(atten_x2_prompt_cur,proj_name='att_prompt',EN_data=EN_data)
                att_prompt = self.attn_out(atten_x2_prompt_cur)


                #3)如果是2的倍数，那就要全计算（全局混合模式，跨block连续计数）
                if (EN_step + EN_block * EN_data['steps_per_block']) % EN_data['skip_response_step'] == 0:
                    # att_response= self.attn_out(atten_x2_response_cur,proj_name='att_response',EN_data=EN_data)
                    att_response= self.attn_out(atten_x2)[:,EN_prompt:,:]
                #4)如果要做delta，并且是非全计算的情况下：
                elif EN_data['is_use_response_delta']:
                    att_response= self.attn_out(atten_x2)[:,EN_prompt:,:]#站位而已，会被覆盖
                    #---------------------------------------------
                    att_response[:, threshold_int1, :] = EN_data['atten_o'][EN_layer][:,EN_prompt:,:][:,threshold_int1,:]
                    # att_response[:, threshold_int2, :] = self.attn_out(atten_x2_delta,proj_name='delta_int2_full',EN_data=EN_data)[:,threshold_int2_full,:] + EN_data['atten_o'][EN_layer][:,EN_prompt:,:][:,threshold_int2,:]
                    # att_response[:, threshold_int4, :] = self.attn_out(atten_x2_delta,proj_name='delta_int4_full',EN_data=EN_data)[:,threshold_int4_full,:] + EN_data['atten_o'][EN_layer][:,EN_prompt:,:][:,threshold_int4,:]
                    # ---------------------------------------------
                    # att_response[:, threshold_int1, :]= self.attn_out(atten_x2_response_int1_resue,proj_name='delta_int1',EN_data=EN_data,threshold=threshold_int1)
                    att_response[:, threshold_int2, :]= self.attn_out(atten_x2_response_int2_delta,proj_name='delta_int2',EN_data=EN_data,threshold=threshold_int2)+EN_data['atten_o'][EN_layer][:,EN_prompt:,:][:,threshold_int2,:]
                    att_response[:, threshold_int4, :]= self.attn_out(atten_x2_response_int4_delta,proj_name='delta_int4',EN_data=EN_data,threshold=threshold_int4)+EN_data['atten_o'][EN_layer][:,EN_prompt:,:][:,threshold_int4,:]
                    # att_response[:, threshold_int8, :]= self.attn_out(atten_x2_response_int8_no   ,proj_name='delta_int8',EN_data=EN_data,threshold=threshold_int8)
                #5)如果非全计算，并且也不做delta，那就干脆做全计算。
                else:
                    # att_response= self.attn_out(atten_x2_response_cur,proj_name='att_response',EN_data=EN_data)
                    att_response= self.attn_out(atten_x2)[:,EN_prompt:,:]

                #6）最后，两部分拼接起来
                atten_o = torch.cat([att_prompt, att_response], dim=1)
            #------------------------------
            else:#第0步骤的时候
                atten_o = self.attn_out(att)
        else:#不做优化的时候
            atten_o = self.attn_out(att)

        if EN_data and EN_data.get('debug') == 1:
            atten_o_debug = self.attn_out(att)
            err = atten_o_debug - atten_o
            print(f"block={EN_block}, step={EN_step}, layer={EN_layer}, self.attn_out(att) err = {torch.abs(err).mean(dim=-1)}")


        if EN_data and EN_data.get('start'):
            EN_data.setdefault('atten_o', {})[EN_layer] = atten_o

            #==============================================
            if EN_data['step']>=1 and EN_data['layer']>=1:
                #1）prompt部分：如果复用，则cur=pre的，在前面已经做了，如果不复用，cur=cur
                atten_x2_prompt=atten_x2_prompt_cur

                #2）如果要全计算，那就保留最新的这个x输入（全局混合模式，跨block连续计数）
                if (EN_step + EN_block * EN_data['steps_per_block']) % EN_data['skip_response_step'] == 0:
                    atten_x2_response=atten_x2_response_cur.clone()
                #3) 除此之外，如果想做delta，那int1复用，int2和int4要用最新的，int8全计算也用最新的
                elif EN_data['is_use_response_delta']:
                    atten_x2_response=atten_x2_response_cur.clone()#先站位，后面可能会被覆盖
                    atten_x2_response[:, threshold_int1, :]=atten_x2_response_pre[:, threshold_int1, :]
                    #其余int2/int4，以及int8都使用最新的就行了。
                #4）否则，不是全计算的的时候，且也不想做delta，那就当全计算来得了
                else:
                    atten_x2_response=atten_x2_response_cur.clone()

                #-----------------------------------------------
                #5）最后拼接起来。其实prompt部分要么用cur，要么用pre。
                # response部分只有int1这种复用的要用pre，其余的都要用cur
                EN_data.setdefault('atten_x2',{})[EN_layer]=torch.cat([atten_x2_prompt, atten_x2_response], dim=1)
            else:
                #刚开始第0步的时候
                EN_data.setdefault('atten_x2',{})[EN_layer] = atten_x2

        #-------------------------
        return atten_o, present
        # ====================================================================

        # # original
        # return self.attn_out(att), present

    def _scaled_dot_product_attention(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        attn_mask: Optional[torch.Tensor] = None,
        dropout_p: float = 0.0,
        is_causal: bool = False,
        EN_data: Optional[dict[str, any]] = None,

        threshold_int1=None,
        threshold_int2=None,
        threshold_int4=None,
        threshold_int8=None,


    ) -> torch.Tensor:
        """
        Computes scaled dot product attention on query, key and value tensors, using an optional
        attention mask if passed, and applying dropout if a probability greater than 0.0 is specified.
        """
        if self.flash_attn_func is not None and attn_mask is None:
            assert 0
            r = self.flash_attn_func(
                q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), dropout_p=dropout_p, causal=False
            )
            return r.transpose(1, 2)
        else:
            # torch's sdpa doesn't support GQA, so we're doing this
            assert k.size(1) == v.size(1)
            num_kv_heads = k.size(1)
            num_q_heads  = q.size(1)
            # import ipdb; ipdb.set_trace()
            if num_q_heads != num_kv_heads:
                assert num_q_heads % num_kv_heads == 0
                k = k.repeat_interleave(num_q_heads // num_kv_heads, dim=1, output_size=num_q_heads)
                v = v.repeat_interleave(num_q_heads // num_kv_heads, dim=1, output_size=num_q_heads)

            # Modify: MDM set causal to False, and with no attn_mask.
            # return F.scaled_dot_product_attention(
            #     q,
            #     k,
            #     v,
            #     attn_mask=None,
            #     dropout_p=dropout_p,
            #     is_causal=False,
            # )

            L, S = q.size(-2), k.size(-2)#----------1160,1160
            scale_factor = 1 / math.sqrt(q.size(-1)) #----------0.08838834764831843
            attn_bias = torch.zeros(L, S, dtype=q.dtype, device=q.device)#----------全是0

            #-----------------------------------------------------------
            #用户代码
            if EN_data and EN_data.get('start'):
                EN_block, EN_step, EN_layer, EN_len, EN_gen= \
                EN_data['block'], EN_data['step'], EN_data['layer'], EN_data['len'], EN_data['gen']
                EN_prompt=int(EN_len - EN_gen)
                #print(f"block={EN_block}, step={EN_step}, layer={EN_layer}, len={EN_len}") 
            
            #q=torch.Size([1, 32, 1160, 128])
            #k=torch.Size([1, 32, 128, 1160])#专置了

            #===========================================================
            #原始代码1：atten_qk=Q*Kt
            # attn_weight = q @ k.transpose(-2, -1) * scale_factor
            #q = self.qkt_matmul.quant_x1(q)
            #k = self.qkt_matmul.quant_x2(k).transpose(-2, -1)
            #attn_weight = self.qkt_matmul(q, k)
            #===========================================================






            #===========================================================
            #用户代码(zeyu)：
            # Q*KT = q_pre @ k_pre.T + q_pre @ Δk.T + Δq @ k_pre.T + Δq @ Δk.T
            #      = qk_pre          + q     @ Δk.T + Δq @ k_pre.T
            #shaoqiang
            #q = self.qkt_matmul.quant_x1(q)-------------------对x1进行正常的动态激活量化，正常的乘以Hadamard矩阵
            #k = self.qkt_matmul.quant_x2(k).transpose(-2, -1)-对x1进行正常的动态激活量化，正常的乘以Hadamard矩阵
            #attn_weight = self.qkt_matmul(q, k)---------------单纯的矩阵乘法

            if EN_data and EN_data.get('start'):
                if EN_data['step']>=1 and EN_data['layer']>=1:
                    #----------------------------------------
                    #1）数据准备
                    qk_pre = EN_data['atten_qk'][EN_layer]
                    q_pre = EN_data['atten_q_head'][EN_layer]
                    k_pre = EN_data['atten_k_head'][EN_layer]

                    delta_q = q - q_pre
                    delta_k = k - k_pre

                    atten_qk_right = self.qkt_matmul(self.qkt_matmul.quant_x1(q), self.qkt_matmul.quant_x2(k).transpose(-2, -1))

                    #=============================================================
                    # prompt部分
                    #=============================================================
                    #用于 告诉 PyTorch：现在不训练模型只做推理，不要计算梯度和建立计算图
                    with torch.no_grad():
                        # #1）前10个layer全部skip
                        # if EN_layer < EN_data['skip_prompt_layer']:
                        #     atten_qk_prompt=qk_pre[:,:,:EN_prompt,:]
                        # #2）后续的11~31个layer，如果是5的倍数，那就全计算
                        # elif EN_step % EN_data['skip_prompt_step'] == 0:
                        #     q_prompt = self.qkt_matmul.quant_x1(q)#------------------量化
                        #     k_tr_prompt= self.qkt_matmul.quant_x2(k).transpose(-2, -1)#------------------量化
                        #     atten_qk_prompt = self.qkt_matmul(q_prompt, k_tr_prompt)[:,:,:EN_prompt,:]
                        # else:#否则就，既不skip，到步数也不全计算，那就只能复用了
                        #     atten_qk_prompt=qk_pre[:,:,:EN_prompt,:]

                        # 是5的倍数时，全layer都不跳
                        if (EN_step + EN_block * EN_data['steps_per_block']) % EN_data['skip_prompt_step'] == 0:
                            atten_qk_prompt = atten_qk_right[:,:,:EN_prompt,:]
                        # 不是5的倍数时，全layer都跳
                        else:
                            atten_qk_prompt=qk_pre[:,:,:EN_prompt,:]

                    #=============================================================
                    # response部分
                    #=============================================================
                    # 1）这是要全计算的情况下
                    if EN_step % EN_data['skip_response_step'] == 0:
                        atten_qk_response = atten_qk_right[:,:,EN_prompt:,:]
                    # 2) 除此之外，如果想做delta，那int1复用，int2和int4要用最新的，int8全计算也用最新的
                    elif EN_data['is_use_response_delta']:
                        #第一项，的数据的计算
                        atten_qk_response_1=qk_pre[:,:,EN_prompt:,:]

                        # 占位，以及计算8bit结果
                        atten_qk_response = atten_qk_right[:,:,EN_prompt:,:]

                        #第二项，的数据的计算
                        # q_cur_response = q[:,:,EN_prompt:,:]#第二项，的数据准备
                        # q_cur_response = self.qkt_matmul.quant_x1(q_cur_response)#-------------------量化，ok的直接用

                        q_cur = q   #第二项，的数据准备
                        q_cur_quant = self.qkt_matmul.quant_x1(q_cur)#-------------------量化，ok的直接用


                        _=self.qkt_matmul.quant_x2(k_pre,proj_name='get_scale_zero_point',EN_data=EN_data)

                        # atten_qk_response_2 = self.qkt_matmul(q_cur_quant, self.qkt_matmul.quant_x2(delta_k,proj_name='qkt_delta_int2_k').transpose(-2, -1))#占位而已啊，会被覆盖的
                        # 占位以及计算8bit结果
                        k_pre_tr= self.qkt_matmul.quant_x2(k_pre).transpose(-2, -1)
                        atten_qk_response_2 = (atten_qk_right - self.qkt_matmul(q_cur_quant, k_pre_tr))

                        false_tensor = torch.full((EN_prompt,), False, dtype=threshold_int2.dtype).to(threshold_int2.device)
                        threshold_int2_full = torch.cat([false_tensor, threshold_int2])
                        threshold_int4_full = torch.cat([false_tensor, threshold_int4])
                        threshold_int8_full = torch.cat([false_tensor, threshold_int8])
                        #1）如果是int1，那就相当于

                        #2）int2的情况
                        # 这里问题，delta_k是整个seq_length
                        # q_cur_response.shape: torch.Size([1, 32, 256, 128])
                        # self.qkt_matmul.quant_x2(delta_k,proj_name='qkt_delta_int2_k',threshold=threshold_int2,EN_data=EN_data).transpose(-2, -1).shape
                        # torch.Size([1, 32, 128, 1160])
                        # 上面两个乘积的shape: torch.Size([1, 32, 256, 1160])
                        # atten_qk_response_2.shape: torch.Size([1, 32, 256, 1160])
                        # atten_qk_response_2[:,:,threshold_int2,:]=self.qkt_matmul(q_cur_response, 
                        #     self.qkt_matmul.quant_x2(delta_k,proj_name='qkt_delta_int2_k',threshold=threshold_int2,EN_data=EN_data).transpose(-2, -1)
                        #     )[:,:,threshold_int2,:]
                        # 从全计算结果中去切片
                        atten_qk_response_2[:,:,threshold_int2_full,:]=self.qkt_matmul(q_cur_quant, 
                            self.qkt_matmul.quant_x2(delta_k,proj_name='qkt_delta_int2_k',threshold=threshold_int2,EN_data=EN_data).transpose(-2, -1)
                            )[:,:,threshold_int2_full,:]
                        #3）int4的情况
                        # atten_qk_response_2[:,:,threshold_int4,:]=self.qkt_matmul(q_cur_response, 
                        #     self.qkt_matmul.quant_x2(delta_k,proj_name='qkt_delta_int4_k',threshold=threshold_int4,EN_data=EN_data).transpose(-2, -1)
                        #     )[:,:,threshold_int4,:]
                        # 从全计算结果中去切片
                        atten_qk_response_2[:,:,threshold_int4_full,:]=self.qkt_matmul(q_cur_quant, 
                            self.qkt_matmul.quant_x2(delta_k,proj_name='qkt_delta_int4_k',threshold=threshold_int4,EN_data=EN_data).transpose(-2, -1)
                            )[:,:,threshold_int4_full,:]
                        #4）int8的情况
                        # atten_qk_response_2[:,:,threshold_int8_full,:]=self.qkt_matmul(q_cur_quant, 
                        #     self.qkt_matmul.quant_x2(delta_k,proj_name='qkt_delta_int8_k',threshold=threshold_int8,EN_data=EN_data).transpose(-2, -1)
                        #     )[:,:,threshold_int8_full,:]

                        atten_qk_response_2 = atten_qk_response_2[:,:,EN_prompt:,:]
                        # atten_qk_response_2[:,:,threshold_int8,:]=self.qkt_matmul(q_cur_response, 
                        #     self.qkt_matmul.quant_x2(delta_k,proj_name='qkt_delta_int8_k',threshold=threshold_int8,EN_data=EN_data).transpose(-2, -1)
                        #     )[:,:,threshold_int8,:]

                        #第三项，的数据的计算
                        # delta_q_response.shape: torch.Size([1, 32, 256, 128])
                        # delta_q_response = delta_q[:,:,EN_prompt:,:]#第三项，的数据准备
                        delta_q_cur = delta_q
                        # shape: torch.Size([1, 32, 1160, 128])
                        _= self.qkt_matmul.quant_x1(q_pre,proj_name='get_scale_zero_point',EN_data=EN_data)
                        # k_pre_tr.shape: torch.Size([1, 32, 128, 1160])
                        k_pre_tr= self.qkt_matmul.quant_x2(k_pre).transpose(-2, -1)#-----------------量化，ok的直接用
                        # atten_qk_response_3.shape: torch.Size([1, 32, 256, 1160])
                        # atten_qk_response_3 = self.qkt_matmul(self.qkt_matmul.quant_x1(delta_q_cur,proj_name='qkt_delta_int2_k'), k_pre_tr)#占位

                        atten_qk_response_3 = (self.qkt_matmul(self.qkt_matmul.quant_x1(q), k_pre_tr) - self.qkt_matmul(self.qkt_matmul.quant_x1(q_pre), k_pre_tr))
                        
                        #1）如果是int1，那就相当于乘法起来是0
                        #2）int2的情况
                        # delta_q_response的长度是response
                        # 
                        # atten_qk_response_3[:,:,threshold_int2,:]=self.qkt_matmul(
                        #     self.qkt_matmul.quant_x1(delta_q_response,proj_name='qkt_delta_int2_q',threshold=threshold_int2,EN_data=EN_data),
                        #     k_pre_tr
                        #     )[:,:,threshold_int2,:]

                        # 从全计算结果中去切片
                        atten_qk_response_3[:,:,threshold_int2_full,:]=self.qkt_matmul(
                            self.qkt_matmul.quant_x1(delta_q_cur,proj_name='qkt_delta_int2_k',threshold=threshold_int2,EN_data=EN_data),
                            k_pre_tr
                            )[:,:,threshold_int2_full,:]
                        #3）int4的情况
                        # atten_qk_response_3[:,:,threshold_int4,:]=self.qkt_matmul(
                        #     self.qkt_matmul.quant_x1(delta_q_response,proj_name='qkt_delta_int4_q',threshold=threshold_int4,EN_data=EN_data),#-------------因为delta，需要上一步的scale和zero
                        #     k_pre_tr
                        #     )[:,:,threshold_int4,:]

                        # 从全计算结果中去切片
                        atten_qk_response_3[:,:,threshold_int4_full,:]=self.qkt_matmul(
                            self.qkt_matmul.quant_x1(delta_q_cur,proj_name='qkt_delta_int4_k',threshold=threshold_int4,EN_data=EN_data),#-------------因为delta，需要上一步的scale和zero
                            k_pre_tr
                            )[:,:,threshold_int4_full,:]
                        #4）int8的情况
                        atten_qk_response_3 = atten_qk_response_3[:,:,EN_prompt:,:]

                        # atten_qk_response_3[:,:,threshold_int8,:]=self.qkt_matmul(
                        #     self.qkt_matmul.quant_x1(delta_q_response,proj_name='qkt_delta_int8_q',threshold=threshold_int8,EN_data=EN_data),#-------------因为delta，需要上一步的scale和zero
                        #     k_pre_tr
                        #     )[:,:,threshold_int8,:]  

                        atten_qk_response=atten_qk_response_1+atten_qk_response_2+atten_qk_response_3
                        
                    #3）否则，不是该全计算的的时候，且也不想做delta，那就当全计算来得了
                    else:
                        q_no_delta = self.qkt_matmul.quant_x1(q)
                        k_tr_no_delta = self.qkt_matmul.quant_x2(k).transpose(-2, -1)
                        atten_qk_response = self.qkt_matmul(q_no_delta, k_tr_no_delta)[:,:,EN_prompt:,:]
                
                    #--------------------------------------
                    #最后把两部分拼接起来，第三个维度，[1,32,1160,128]
                    atten_qk = torch.cat([atten_qk_prompt, atten_qk_response], dim=2)

                #-------------------------------------------------------------
                else:#第step为0的时候
                    atten_qk = self.qkt_matmul(self.qkt_matmul.quant_x1(q), self.qkt_matmul.quant_x2(k).transpose(-2, -1))
            else:#不做任何优化的时候
                atten_qk = self.qkt_matmul(self.qkt_matmul.quant_x1(q), self.qkt_matmul.quant_x2(k).transpose(-2, -1))

            if EN_data and EN_data.get('debug') == 1:
                atten_qk_debug = self.qkt_matmul(self.qkt_matmul.quant_x1(q), self.qkt_matmul.quant_x2(k).transpose(-2, -1))
                err = atten_qk_debug - atten_qk
                print(f"block={EN_block}, step={EN_step}, layer={EN_layer}, atten_qk err = {torch.abs(err).mean(dim=-1)}")

            #-----------------------------------------------------------
            #原始代码
            attn_weight=atten_qk
            attn_weight=attn_weight* scale_factor
            attn_weight += attn_bias
            attn_weight = torch.softmax(attn_weight, dim=-1)
            attn_weight = torch.dropout(attn_weight, dropout_p, train=True)

            #===========================================================
            #原始代码2：atten_p=atten_qk*V
            attn_weight = self.pv_matmul.quant_x1(attn_weight)
            v = self.pv_matmul.quant_x2(v)
            result=self.pv_matmul(attn_weight, v)
            #===========================================================

            #===========================================================
            #用户代码(zeyu)：
            # atten_qk*v = atten_qk_pre @ v_pre + atten_qk_pre @ Δv + Δatten_qk @ v_pre + Δatten_qk @ Δv
            #            = result_pre           + atten_qk     @ Δv + Δatten_qk @ v_pre
            #shaoqiang
            #attn_weight = self.pv_matmul.quant_x1(attn_weight)-----------只对他进行量化。
            #v = self.pv_matmul.quant_x2(v)-----------右矩阵不进行动态量化。
            #result=self.pv_matmul(attn_weight, v)

            # if EN_data and EN_data.get('start'):
            #     if EN_data['step']>=1 and EN_data['layer']>=1:
            #         #----------------------------------------
            #         #1）数据准备
            #         result_pre= EN_data['atten_result'][EN_layer]
            #         qk_pre = EN_data['atten_qk'][EN_layer]
            #         v_pre  = EN_data['atten_k'][EN_layer].view(1, S, 32, 128).transpose(1, 2)

            #         delta_atten_qk = atten_qk - qk_pre
            #         delta_v = v - v_pre

            #         #=============================================================
            #         # prompt部分
            #         #=============================================================
            #         #用于 告诉 PyTorch：现在不训练模型只做推理，不要计算梯度和建立计算图
            #         with torch.no_grad():
            #             #1）前10个layer全部skip
            #             if EN_layer < EN_data['skip_prompt_layer']:
            #                 result_prompt=result_pre[:,:,:EN_prompt,:]
            #             #2）后续的11~31个layer，如果是5的倍数，那就全计算
            #             elif EN_step % EN_data['skip_prompt_step'] == 0:
            #                 atten_qk_cur_prompt=atten_qk[:,:,:EN_prompt,:]#第二项，的数据准备
            #                 atten_qk_cur_prompt = self.pv_matmul.quant_x1(atten_qk_cur_prompt)
            #                 v= self.pv_matmul.quant_x2(v)
            #                 result_prompt = self.pv_matmul(atten_qk_cur_prompt, v)
            #             else:#否则就，既不skip，到步数也不全计算，那就只能复用了
            #                 result_prompt=result_pre[:,:,:EN_prompt,:]

            #         #=============================================================
            #         # response部分
            #         #=============================================================
            #         #1）这是要全计算的情况下
            #         if EN_step % EN_data['skip_response_step'] == 0:
            #             attn_weight = self.pv_matmul.quant_x1(attn_weight)
            #             v = self.pv_matmul.quant_x2(v)
            #             result_response = self.pv_matmul(attn_weight, v)[:,:,EN_prompt:,:]
            #         #2) 除此之外，如果想做delta，那int1复用，int2和int4要用最新的，int8全计算也用最新的
            #         elif EN_data['is_use_response_delta']:
            #             # =======================================================
            #             #第一项，的数据的计算
            #             result_response_1=result_pre[:,:,EN_prompt:,:]

            #             # =======================================================
            #             #第二项，的数据的计算
            #             atten_qk_cur_response=atten_qk[:,:,EN_prompt:,:]#第二项，的数据准备
            #             atten_qk_cur_response = self.pv_matmul.quant_x1(atten_qk_cur_response)#---------------------不进行量化，ok的直接用
            #             delta_v= self.pv_matmul.quant_x2(delta_v)#-----------------量化
            #             result_response_2 = self.pv_matmul(atten_qk_cur_response, delta_v)

            #             # =======================================================
            #             #第三项，的数据的计算
            #             delta_atten_qk_response=delta_atten_qk[:,:,EN_prompt:,:]#第三项，的数据准备
            #             delta_atten_qk_response = self.pv_matmul.quant_x1(delta_atten_qk_response)#-----------------不进行量化，ok的直接用
            #             v_pre= self.pv_matmul.quant_x2(v_pre)#------------------------------------------------量化，因为delta，需要上一步的scale和zero
            #             result_response_3 = self.pv_matmul(delta_atten_qk_response, v_pre)

            #             result_response=result_response_1+result_response_2+result_response_3
                        
            #         #3）否则，不是该全计算的的时候，且也不想做delta，那就当全计算来得了
            #         else:
            #             attn_weight = self.pv_matmul.quant_x1(attn_weight)
            #             v = self.pv_matmul.quant_x2(v)
            #             result_response = self.pv_matmul(attn_weight, v)[:,:,EN_prompt:,:]
                
            #         #---------------------------------------------
            #         #最后把两部分拼接起来，第三个维度，[1,32,1160,128]
            #         result=torch.cat([result_prompt, result_response], dim=2)
            #     #-------------------------------------------------------------
            #     else:#第step为0的时候
            #         attn_weight = self.pv_matmul.quant_x1(attn_weight)
            #         v = self.pv_matmul.quant_x2(v)
            #         result=self.pv_matmul(attn_weight, v)
            # else:#不做任何优化的时候
            #     attn_weight = self.pv_matmul.quant_x1(attn_weight)
            #     v = self.pv_matmul.quant_x2(v)
            #     result=self.pv_matmul(attn_weight, v)

            # if EN_data and EN_data.get('debug') == 1:
            #     attn_weight = self.pv_matmul.quant_x1(attn_weight)
            #     v = self.pv_matmul.quant_x2(v)
            #     result_debug = self.pv_matmul(attn_weight, v)
            #     err = result_debug - result
            #     print(f"block={EN_block}, step={EN_step}, layer={EN_layer}, atten_pv err = {torch.abs(err).mean(dim=-1)}")

            #=========================================================
            #把中间结果保存下来
            if EN_data and EN_data.get('start'):
                EN_data.setdefault('atten_qk',{})[EN_layer] = atten_qk
                # EN_data.setdefault('atten_result',{})[EN_layer] = result


        
            return result

    # def _scaled_dot_product_attention(
    #     self,
    #     q: torch.Tensor,
    #     k: torch.Tensor,
    #     v: torch.Tensor,
    #     attn_mask: Optional[torch.Tensor] = None,
    #     dropout_p: float = 0.0,
    #     is_causal: bool = False,
    #     EN_data: Optional[dict[str, any]] = None,
    #     threshold_int1=None,
    #     threshold_int2=None,
    #     threshold_int4=None,
    #     threshold_int8=None,
    # ) -> torch.Tensor:
    #     """
    #     Computes scaled dot product attention on query, key and value tensors, using an optional
    #     attention mask if passed, and applying dropout if a probability greater than 0.0 is specified.
    #     """
    #     if self.flash_attn_func is not None and attn_mask is None:
    #         assert 0
    #         r = self.flash_attn_func(
    #             q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), dropout_p=dropout_p, causal=False
    #         )
    #         return r.transpose(1, 2)
    #     else:
    #         # torch's sdpa doesn't support GQA, so we're doing this
    #         assert k.size(1) == v.size(1)
    #         num_kv_heads = k.size(1)
    #         num_q_heads = q.size(1)
    #         # import ipdb; ipdb.set_trace()
    #         if num_q_heads != num_kv_heads:
    #             assert num_q_heads % num_kv_heads == 0
    #             k = k.repeat_interleave(num_q_heads // num_kv_heads, dim=1, output_size=num_q_heads)
    #             v = v.repeat_interleave(num_q_heads // num_kv_heads, dim=1, output_size=num_q_heads)

    #         # Modify: MDM set causal to False, and with no attn_mask.
    #         # return F.scaled_dot_product_attention(
    #         #     q,
    #         #     k,
    #         #     v,
    #         #     attn_mask=None,
    #         #     dropout_p=dropout_p,
    #         #     is_causal=False,
    #         # )

    #         L, S = q.size(-2), k.size(-2)
    #         scale_factor = 1 / math.sqrt(q.size(-1))
    #         attn_bias = torch.zeros(L, S, dtype=q.dtype, device=q.device)

    #         # attn_weight = q @ k.transpose(-2, -1) * scale_factor
    #         # print("=================jump into self.qkt_matmul.quant_x1==================")
    #         q = self.qkt_matmul.quant_x1(q)
    #         # print("=================jump into self.qkt_matmul.quant_x2==================")
    #         k = self.qkt_matmul.quant_x2(k).transpose(-2, -1)
    #         attn_weight = self.qkt_matmul(q, k) * scale_factor

    #         attn_weight += attn_bias
    #         attn_weight = torch.softmax(attn_weight, dim=-1)
    #         attn_weight = torch.dropout(attn_weight, dropout_p, train=True)

    #         #========================
    #         # return attn_weight @ v
    #         #========================
    #         attn_weight = self.pv_matmul.quant_x1(attn_weight)
    #         v = self.pv_matmul.quant_x2(v)

    #         out=self.pv_matmul(attn_weight, v)
    #         return out

    def set_quant_state(self, weight_quant: bool = False, act_quant: bool = False):
        # setting weight quantization here does not affect actual forward pass
        self.use_weight_quant = weight_quant
        self.use_act_quant = act_quant
        names = []
        for name, m in self.named_modules():
            if isinstance(m, (QuantLinear, QuantMatMul)):
                names.append(name)
                m.set_quant_state(weight_quant, act_quant)


    def clear_temp_variable(self):
       for name, module in self.named_modules():
            if isinstance(module, QuantLinear):
                del module.temp_weight
                del module.temp_bias

    def let_parameters(self, use_shift=True):
        params = []
        template = "smooth" if use_shift else "smooth_scale"
        for n, m in self.named_parameters():
            if n.find(template) > -1:
                params.append(m)
        return iter(params)

    def lwc_parameters(self):
        params = []
        for n, m in self.named_parameters():
            if n.find('bound_factor') > -1:
                params.append(m)
        return iter(params)

    def duquant_parameters(self, use_shift=True):
        params = []
        template = "smooth" if use_shift else "smooth_scale"
        for n, m in self.named_parameters():
            if n.find('bound_factor') > -1 or n.find(template) > -1:
                params.append(m)
        return iter(params)

    def duquant_state_dict(self, destination=None, prefix='', keep_vars=False):
        if destination is None:
            destination = OrderedDict()
        for name, param in self.named_parameters():
            if name.find('smooth') > -1 or name.find('bound_factor') > -1:
                destination[prefix + name] = param if keep_vars else param.detach()
        return destination

    def register_scales_and_zeros(self):
        for name, module in self.named_modules():
            if isinstance(module, QuantLinear):
                module.weight_quantizer.register_scales_and_zeros()

    def register_duquant_params(self):
        for name, module in self.named_modules():
            # if isinstance(module, QuantLladaMLP) or isinstance(module, QuantLlamaAttention):
            #     delattr(module, 'init_duquant_params')
            #     module.register_buffer('init_duquant_params', torch.tensor(1))
            if isinstance(module, QuantLinear):
                module.weight_quantizer.register_duquant_params()
                module.act_quantizer.register_duquant_params()

    def load_duquant_params(self, state_dict, device):
        for k, v in state_dict.items():
            if k.find('R') > -1 or k.find('permutation_list') > -1 or k.find('init_duquant_params') > -1:
                exec(f'self.{k} = v.to(device)')

    def load_smooth_params(self, state_dict, device):
        for k, v in state_dict.items():
            if k.find('smooth') > -1:
                # exec(f'self.{k} = v')
                self.register_parameter(k, torch.nn.Parameter(v.to(device), requires_grad=False))

    def load_post_params(self, state_dict, device):
        for k, v in state_dict.items():
            if k.find('post') > -1:
                # exec(f'self.{k} = v')
                rg = False if k.find('down') > -1 else True
                self.register_parameter(k, torch.nn.Parameter(v.to(device), requires_grad=rg))

    def load_lwc_params(self, state_dict, device):
        for k, v in state_dict.items():
            if k.find('bound_factor') > -1:
                v = torch.nn.Parameter(v.to(device))
                exec(f'self.{k} = v.to(device)')