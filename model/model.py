from transformers import PretrainedConfig
import math, torch, torch.nn.functional as F

class MokioMindConfig(PretrainedConfig):
    model_type = "mokiomind"

    def __init__(
        self,
        dropout: float = 0.0,
        bos_token_id: int = 1,
        eos_token_id: int = 2,
        hidden_act: str = "silu",
        hidden_size: int = 512,
        intermediate_size: int = None,
        max_position_embeddings: int = 32768,
        num_attention_heads: int = 8,
        num_hidden_layers: int = 8,
        num_key_value_heads: int = 2,
        vocab_size: int = 6400,
        rms_norm_eps: float = 1e-05,
        rope_theta: int = 1000000,
        inference_rope_scaling: bool = False,
        flash_attention: bool = True,
        ############ MoE ############
        use_moe: bool = False,
        num_experts_per_tok: int = 2,
        n_routed_experts: int = 4,
        n_shared_experts: int = 1,
        scoring_func: str = "softmax",
        aux_loss_alpha: float = 0.01,
        seq_aux: bool = True,
        norm_topk_prob: bool = True,
        **kwargs,
    ):
        super().__init__(**kwargs)

        self.dropout = dropout
        self.bos_token_id = bos_token_id
        self.eos_token_id = eos_token_id
        self.hidden_act = hidden_act
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.max_position_embeddings = max_position_embeddings
        self.num_attention_heads = num_attention_heads
        self.num_hidden_layers = num_hidden_layers
        self.num_key_value_heads = num_key_value_heads
        self.vocab_size = vocab_size
        self.rms_norm_eps = rms_norm_eps
        self.rope_theta = rope_theta
        self.inference_rope_scaling = inference_rope_scaling
        self.flash_attention = flash_attention
        self.use_moe = use_moe
        self.num_experts_per_tok = num_experts_per_tok
        self.n_routed_experts = n_routed_experts
        self.n_shared_experts = n_shared_experts
        self.seq_aux = seq_aux
        self.norm_topk_prob = norm_topk_prob
        self.aux_loss_alpha = aux_loss_alpha
        self.scoring_func = scoring_func

        self.rope_scaling = (
            {
                "beta_fast": 32,
                "beta_slow": 1,
                "factor": 16,
                "original_max_position_embeddings": 2048,
                "attention_factor": 1.0,
                "type": "yarn",
            }
            if self.inference_rope_scaling
            else None
        )


import torch
import math
import torch.nn as nn
from torch.nn import init
from typing import Optional, Tuple, List, Union
import torch.nn.functional as F
from transformers.activations import ACT2FN
from transformers import PreTrainedModel, GenerationMixin, PretrainedConfig
from transformers.modeling_outputs import CausalLMOutputWithPast

class RMSNorm(nn.Module):
    def __init__(self,dim:int,eps:1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))
    def _norm(self,x):
        return x*torch.rsqrt(x.pow(2).mean(-1,keepdim=True)+self.eps)
    def forward(self,x):
        return self.weight*self._norm(x.float()).type_as(x)


def precompute_freqs(dim:int,end:int=int(32*1024),rope_base:float=1e6,rope_scaling:Optional[dict]=None):
    # 1. 初始化标准 RoPE 频率。
    freqs, attn_factor = (
        1.0/(rope_base**(torch.arange(0,dim,2)[:dim//2].float()/dim)),
        1.0,
    )
    if rope_scaling is not None:
        # 2. 从配置字典中提取 YaRN 的超参数
        """
        yarn配置参数
        orig_max模型预训练时的原始最大长度
        factor要扩展的倍数
        beta_fast高频边界，波长比例大于此值的维度不缩放
        beta_slow低频边界，波长比例小于此值的维度全量缩放
        attn_factor注意力温度补偿，由于距离拉长导致注意力分布发散（变平缓），需要乘上一个系数让注意力重新“聚焦”
        """
        orig_max, factor, beta_fast, beta_slow, attn_factor = (
            rope_scaling.get("original_max_position_embeddings", 2048),
            rope_scaling.get("factor", 16),
            rope_scaling.get("beta_fast", 32),
            rope_scaling.get("beta_slow", 1),
            rope_scaling.get("attention_factor", 1.0),
        )
        if end > orig_max:
            # 3. 使用前文推导的公式，定义波长比例 b 到维度索引 i 的映射函数
            inv_dim = lambda b:(dim*math.log(orig_max/(b*2*math.pi))) / 2*math.log(rope_base)
            # low: 不需要缩放的高频部分的最高索引
            # high: 需要完全缩放的低频部分的最低索引
            # 4. 计算高频区和低频区的维度切分点
            low,high = (
                max(math.floor(inv_dim(beta_fast)),0),
                min(math.ceil(inv_dim(beta_slow)),dim//2-1),
            )
            # 5. 计算混合因子 γ (Ramp)
            # 在 low 之前，ramp 为 0；在 high 之后，ramp 为 1；在 low 和 high 之间，线性过渡。
            # clamp 函数限制了数值只能在 [0, 1] 之间。
            ramp = torch.clamp(
                (torch.arange(dim//2,device=freqs.device).float()-low) / max(high-low,0.001),
                0.0,1.0,
            )
            # 6. 频率融合公式：f'(i) = f(i) * ((1-γ) + γ/s)
            freqs = freqs * (1.0-ramp+ramp/factor)
    # 7. 根据目标长度 end，生成位置索引向量 t
    t = torch.arange(end,device=freqs.device)
    # 8. 计算外积：将位置 t 与处理好的频率 freqs 相乘，得到每个位置的旋转角度 θ
    freqs = torch.outer(t,freqs).float()
    # 9. 计算 Cos 和 Sin，并应用注意力补偿系数 (attn_factor)
    freqs_cos = torch.cat([torch.cos(freqs),torch.cos(freqs)],dim=-1)*attn_factor
    freqs_sin = torch.cat([torch.sin(freqs),torch.sin(freqs)],dim=-1)*attn_factor
    return freqs_cos,freqs_sin
#编写rope旋转位置编码
def apply_rotary_pos_emb(q,k,cos,sin,position_id=None,unsqueeze_dim=1):
    def rotate_half(x):
        return torch.cat(
        (-x[..., x.shape[-1] // 2 :], x[..., : x.shape[-1] // 2]), dim=-1
    )
    q_embed = (q * cos.unsqueeze(unsqueeze_dim)) + (rotate_half(q) * sin.unsqueeze(unsqueeze_dim))
    k_embed = (k * cos.unsqueeze(unsqueeze_dim)) + (rotate_half(k) * sin.unsqueeze(unsqueeze_dim))
    return q_embed,k_embed
    
def repeat_kv(x:torch.Tensor,n_rep:int)->torch.Tensor:
    bs,slen,num_key_value_heads,head_dim = x.shape
    if n_rep == 1:
        return x
    return (
        x[:,:,:,None,:]
        .expand(bs,slen,num_key_value_heads,n_rep,head_dim)
        .reshape(bs,slen,num_key_value_heads*n_rep,head_dim)
    )
class Attention(nn.Module):
    def __init__(self,args:MokioMindConfig):
        super().__init__()
        self.num_key_value_heads = (
            args.nums_attention_heads
            if args.self.num_key_value_heads is None 
            else args.num_key_value_heads
        )
        assert args.num_attention_heads % self.num_key_value_heads == 0
        self.n_local_heads = args.num_attention_heads
        self.n_local_kv_heads = self.num_key_value_heads
        self.n_rep = self.n_local_heads // self.n_local_kv_heads
        self.head_dim = args.hidden_size // args.num_attention_heads
        self.q_proj = nn.Linear(args.hidden_size,args.num_attention_heads*self.head_dim,bias=False)
        self.k_proj = nn.Linear(args.hidden_size,self.num_key_value_heads*self.head_dim,bias=False)
        self.v_proj = nn.Linear(args.hidden_size,self.num_key_value_heads*self.head_dim,bias=False)
        self.o_proj = nn.Linear(args.num_attention_heads*self.head_dim,args.hidden_size,bias=False)
        self.q_norm = RMSNorm(self.head_dim,eps=args.rms_norm_eps)
        self.k_norm = RMSNorm(self.head_dim,eps=args.rms_norm_eps)
        self.attn_dropout = nn.Dropout(args.dropout)
        self.resid_dropout = nn.Dropout(args.dropout)
        self.attn_dropout = nn.Dropout(args.dropout)
        self.flash = hasattr(torch.nn.functional,"scaled_dot_product_attention") and args.flash_attention

    def forward(self,x,posstion_embddings,past_key_value=None,use_cache=False,attention_mask=None):
        bsz,seq_len,_ = x.shape
        #投影
        xq,xk,xv = self.q_proj(x),self.k_proj(x),self.v_proj(x)
        xq = xq.view(bsz,seq_len,self.n_local_heads,self.head_dim)
        xk = xk.view(bsz,seq_len,self.n_local_kv_heads,self.head_dim)
        xv = xv.view(bsz,seq_len,self.n_local_kv_heads,self.head_dim)
        #归一化
        xq = self.q_norm(xq)
        xk = self.k_norm(xk)
        cos,sin = posstion_embddings
        #应用rope旋转位置编码
        xq, xk = apply_rotary_pos_emb(xq,xk,cos,sin)
        #缓存机制：如果 past_key_value 不为 None，说明当前是在生成阶段的后续步骤，此时需要将之前的键值对与当前的键值对进行拼接，以便模型能够利用之前的上下文信息。
        if past_key_value is not None:
            xk = torch.cat([past_key_value[0],xk],dim=1)
            xv = torch.cat([past_key_value[1],xv],dim=1)
        past_kv = (xk,xv) if use_cache else None
        # 重复键值以匹配查询的头数
        xq,xk,xv = (xq.transpose(1,2),repeat_kv(xk,self.n_rep).transpose(1,2),repeat_kv(xv,self.n_rep).transpose(1,2))
        # 注意力计算：如果满足使用 Flash Attention 的条件（即 PyTorch 版本支持且配置允许），则直接调用 F.scaled_dot_product_attention 函数进行计算，这个函数在内部已经优化了计算过程，
        # 能够更高效地利用 GPU 资源。否则，按照传统的方式计算注意力分数，并应用掩码和 dropout。
        if self.flash and (seq_len>1) and (past_key_value is None) and (attention_mask is None or torch.all(attention_mask==1)):
            output = F.scaled_dot_product_attention(xq,xk,xv,dropout_p=self.attn_dropout.p if self.training else 0.0,is_causal=True)
        else:
            scores = (xq @ xk.transpose(-2,-1)) / math.sqrt(self.head_dim)
            scores[:,:,:,-seq_len:] += torch.full((seq_len,seq_len),float("-inf"),device=scores.device).triu(diagonal=1)
            if attention_mask is not None:
                scores += (1.0 -attention_mask.unsqueeze(1).unsqueeze(2)) * -1e9
            output = self.attn_dropout(F.softmax(scores.float(),dim=-1).type_as(xq)) @ xv
        output = output.transpose(1,2).reshape(bsz,seq_len,-1)
        output = self.resid_dropout(self.o_proj(output))
        return output,past_kv
class FeedForward(nn.Module):
    def __init__(self,config:MokioMindConfig,intermediate_size:int=None):
        super().__init__()
        if config.intermediate_size is None:
            intermediate_size = int(config.hidden_size * 8 / 3)
            config.intermediate_size = 64 * ((intermediate_size + 64 - 1) // 64)
        intermediate_size = intermediate_size or config.intermediate_size
        self.gate_proj = nn.Linear(config.hidden_size,intermediate_size,bias=False)
        self.down_proj = nn.Linear(intermediate_size,config.hidden_size,bias=False)
        self.up_proj = nn.Linear(config.hidden_size,intermediate_size,bias=False)
        self.dropout = nn.Dropout(config.dropout)
        self.act_fn = ACT2FN[config.hidden_act]
    def forward(self,x):
        return self.dropout(self.down_proj(self.act_fn(self.gate_proj(x))*self.up_proj(x)))

class MoEGate(nn.Module):
    def __init__(self,config:MokioMindConfig):
        super().__init__()
        self.config = config
        self.top_k = config.num_experts_per_tok
        self.n_routed_experts = config.n_routed_experts

        self.scoring_func = config.scoring_func
        self.alpha = config.aux_loss_alpha
        self.seq_aux = config.seq_aux

        self.norm_topk_prob = config.norm_topk_prob
        self.gating_dim = config.hidden_size
        self.weight = nn.Parameter(
            torch.empty(self.n_routed_experts,self.gating_dim)
        )
    def reset_parameters(self):
         init.kaiming_uniform_(self.weight, a=math.sqrt(5))
    def forward(self, hidden_states):
        """
        MoE门控前向传播

        Args:
            hidden_states: 输入hidden states, shape [bsz, seq_len, hidden_dim]

        Returns:
            topk_idx: 每个token选中的专家索引, shape [bsz*seq_len, top_k]
            topk_weight: 每个token选中专家的归一化权重, shape [bsz*seq_len, top_k]
            aux_loss: 专家均衡辅助损失 (仅训练时)
        """
        bsz, seq_len, h = hidden_states.shape
        # 展平: (bsz, seq_len, h) -> (bsz*seq_len, h)，便于批量矩阵运算
        hidden_states = hidden_states.view(-1, h)
        # logits: hidden_states @ weight.T -> (bsz*seq_len, n_routed_experts)
        logits = F.linear(hidden_states, self.weight, None)

        # softmax评分: 将logits转换为各专家的概率分布
        if self.scoring_func == "softmax":
            scores = F.softmax(logits, dim=-1)
        else:
            raise NotImplementedError(
                f"insupportable scoring function for MoE gating: {self.scoring_func}"
            )
        # 选出概率最高的 top_k 个专家
        topk_weight, topk_idx = torch.topk(scores, k=self.top_k, dim=-1, sorted=False)
        # 归一化 top_k 权重，使权重和为1
        if self.top_k > 1 and self.norm_topk_prob:
            denominator = topk_weight.sum(dim=-1, keepdim=True) + 1e-20
            topk_weight = topk_weight / denominator

        # ==================== 辅助损失计算 (专家均衡) ====================
        # 目的: 防止只有少数专家被频繁选中，导致其他专家无法得到有效训练
        if self.training and self.alpha > 0.0:
            scores_for_aux = scores  # (bsz*seq_len, n_experts)
            aux_topk = self.top_k
            # 展平专家索引: (bsz, seq_len*aux_topk)
            topk_idx_for_aux_loss = topk_idx.view(bsz, -1)
            if self.seq_aux:
                # --------------- 序列级别均衡 (Sequence-level Aux) ---------------
                # 统计每个batch中，每个专家被选中的**频率**（看次数）

                # 重塑: (bsz*seq_len, n_experts) -> (bsz, seq_len, n_experts)
                scores_for_seq_aux = scores_for_aux.view(bsz, self.seq_len, -1)

                # (bsz, n_experts) - 初始化为全1，用于scatter_add计数
                ce = torch.ones(bsz, self.n_routed_experts, device=hidden_states.device)

                # scatter_add: 按batch维度，把top_k个专家的选中次数累加到对应位置
                # topk_idx_for_aux_loss: (bsz, seq_len*aux_topk) 每个位置要填充的专家索引
                # 填充值全为1，所以实际是统计每个专家被选中了多少次
                ce.scatter_add_(
                    1,  # dim=1, 沿着专家维度累加
                    topk_idx_for_aux_loss,  # indices: 要填充到的专家位置
                    torch.ones(bsz, seq_len * aux_topk, device=hidden_states.device),  # 填充值
                )

                # 归一化: 实际频率 / 期望频率
                # seq_len * aux_topk = 总选择次数 (每个token选top_k个)
                # / n_routed_experts = 期望每个专家被选中的次数
                ce = ce.div(seq_len * aux_topk / self.n_routed_experts)
                # ce[i][j] = 第i个batch第j个专家的频率是期望的多少倍

                # aux_loss = sum(ce * 平均概率) / batch
                # 目的: 让频率高的专家同时有高的softmax分数
                aux_loss = (ce * scores_for_seq_aux.mean(dim=1)).sum(dim=1).mean() * self.alpha
            else:
                # --------------- Token级别均衡 (Token-level Aux) ---------------
                # 统计每个token中，每个专家被选中的**比例**（看概率）

                # (bsz*seq_len*aux_topk, n_experts) - one-hot编码
                mask_ce = F.one_hot(
                    topk_idx_for_aux_loss.view(-1), num_classes=self.n_routed_experts
                )

                # (n_experts) - 每个专家被选中的平均比例
                ce = mask_ce.float().mean(0)

                # (n_experts) - 每个专家的平均softmax分数（不看是否被选中）
                Pi = scores_for_aux.mean(0)

                # fi = 选中比例 * 专家数 = 相对频率
                # 例如: 0.5 * 4 = 2，表示被选中比例是均匀分布的2倍
                fi = ce * self.n_routed_experts

                # aux_loss = sum(概率 * 频率)
                # 类似交叉熵: 惩罚"概率高但选中少"或"概率低但选中多"
                aux_loss = (Pi * fi).sum() * self.alpha
        else:
            # 推理时或 alpha<=0 时，辅助损失为0
            aux_loss = scores.new_zeros(1).squeeze()
        return topk_idx, topk_weight, aux_loss
class MoEFeedForward(nn.Module):
    def __init__(self,config:MokioMindConfig):
        super().__init__()
        self.config = config
        self.experts = nn.ModuleList(
            [FeedForward(config) for _ in range(config.n_routed_experts)]
        )
        self.gate = MoEGate(config)
        if  config.n_shared_experts > 0 :
            self.shared_experts = nn.ModuleList(
                [FeedForward(config) for _ in range(config.n_shared_experts)]
            )
    def forward(self,x):
        identity = x
        orig_shape = x.shape
        bsz,seq_len,h = orig_shape
        #使用门控机制选择专家
        topk_idx, topk_weight, aux_loss = self.gate(x)
        #展开x处理
        x = x.view(-1,x.shape[-1])

        flat_topk_idx = topk_idx.view(-1)
        if self.training:
            # 按照定义的num_experts_per_tok重复输入token
            # 每个token安排num_experts_per_tok个专家处理
            x = x.repeat_interleave(self.config.num_experts_per_tok, dim=0)
            # y是空张量，和x形状相同
            y = torch.empty_like(x, dtype=x.dtype)
            # 遍历所有专家
            for i, expert in enumerate(self.experts):
                # 找到所有指向专家i的token
                # 然后将这些token输入专家i进行处理
                # 最后将结果放回y对应位置
                expert_out = expert(x[flat_topk_idx == i])
                if expert_out.shape[0] > 0:
                    y[flat_topk_idx == i] = expert_out.to(y.dtype)
                else:
                    y[flat_topk_idx == i] = expert_out.to(y.dtype) + 0 * sum(
                        p.sum() for p in expert.parameters()
                    )
            # 加权求和
            # 最后的y意义是每个token经过专家处理后的加权结果
            y = (y.view(*topk_weight.shape, -1) * topk_weight.unsqueeze(-1)).sum(dim=1)
            y = y.view(*orig_shape)
        # 如果是推理阶段
        else:
            y = self.moe_infer(x, flat_topk_idx, topk_weight.view(-1, 1)).view(
                *orig_shape
            )
        if self.config.n_shared_experts > 0:
            for expert in self.shared_experts:
                y = y + expert(identity)
        self.aux_loss = aux_loss
        return y

    @torch.no_grad()
    # MoE推理方法
    def moe_infer(self, x, flat_expert_indices, flat_expert_weights):
        # 使用cache，创建一个和x形状相同的零张量
        expert_cache = torch.zeros_like(x)
        # 对专家索引进行排序，最后是[0,0,0,1,1,2,2,2,...]这样的顺序
        # 分拣
        idxs = flat_expert_indices.argsort()
        # 统计每个专家被分配到的token数量
        # 打包
        tokens_per_expert = flat_expert_indices.bincount().cpu().numpy().cumsum(0)
        # 计算每个token对应的专家索引
        token_idxs = idxs // self.config.num_experts_per_tok
        # 对每个打包好的包进行处理
        for i, end_idx in enumerate(tokens_per_expert):
            # 计算当前包的起始位置
            start_idx = 0 if i == 0 else tokens_per_expert[i - 1]
            if start_idx == end_idx:
                continue
            # 取出当前包对应的专家
            expert = self.experts[i]
            # 取出token对应的原始id
            exp_token_idx = token_idxs[start_idx:end_idx]
            # 取出token对应的数据
            expert_tokens = x[exp_token_idx]
            # 计算专家输出，一次性处理当前包的所有token
            expert_out = expert(expert_tokens).to(expert_cache.dtype)
            # 加权
            expert_out.mul_(flat_expert_weights[idxs[start_idx:end_idx]])
            # 将结果散点加到缓存中对应位置
            expert_cache.scatter_add_(
                0, exp_token_idx.view(-1, 1).repeat(1, x.shape[-1]), expert_out
            )

        return expert_cache
class MokioMindBlock(nn.Module):
    def __init__(self,layer_id:int,config:MokioMindConfig):
        super().__init__()
        self.num_attention_heads = config.num_attention_heads
        self.hidden_size = config.hidden_size
        self.head_dim = self.hidden_size // self.num_attention_heads
        self.self_attention = Attention(config)

        self.layer_id = layer_id
        self.input_layernorm = RMSNorm(config.hidden_size,ep=config.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(
            config.hidden_size, eps = config.rms_norm_eps
        )
        self.mlp = (
            FeedForward(config)
            if not config.use_moe
            else MoEFeedForward(config)
        )
        
        def forward(
                self,
                hidden_states,
                position_embddings:Tuple[torch.Tensor, torch.Tensor],
                past_key_value:Optional[Tuple[torch.Tensor, torch.Tensor]]=None,
                use_cache:bool=False,
                attention_mask:Optional[torch.Tensor] = None,
        ):
            res = hidden_states
            hidden_states,present_key_value = self.self_attention(
                self.input_layernorm(hidden_states),
                position_embddings,
                past_key_value,
                use_cache,
                attention_mask,
            )
            hidden_states = res + hidden_states
            hidden_states = hidden_states + self.mlp(self.post_attention_layernorm(hidden_states))
            return hidden_states,present_key_value


class MokioMindModel(nn.Module):
    def __init__(self,config:MokioMindConfig):
        super().__init__()
        self.config = config
        self.vocab_size,self.num_hidden_layers = (
            config.vocab_size,
            config.num_hidden_layers,
        )
        self.embed_tokens = nn.Embedding(config.vocab_size,config.hidden_size)
        self.dropout = nn.Dropout(config.dropout)
        self.layers = nn.ModuleList(
            [MokioMindBlock(l,config) for l in range(config.num_hidden_layers)]
        )
        self.norm = RMSNorm(config.hidden_size,eps=config.rms_norm_eps)
        freq_cos, freq_sin = precompute_freqs(
            dim = config.hidden_size // config.num_attention_heads,
            end = config.max_position_embeddings,
            rope_base = config.rope_theta,
            rope_scaling = config.rope_scaling,
        )
        self.register_buffer("freq_cos", freq_cos, persistent=False)
        self.register_buffer("freq_sin", freq_sin, persistent=False)
    def forward(
            self,
            input_ids:Optional[torch.Tensor] = None,
            attention_mask:Optional[torch.Tensor] = None,
            past_key_values:Optional[List[Tuple[torch.Tensor, torch.Tensor]]] = None,
            use_cache:bool = False,
            **kwargs,
    ):
        batch_size, seq_length = input_ids.shape
        if hasattr(past_key_values,"layer"):
            past_key_values = None
        past_key_values = past_key_values or [None] * len(self.layers)
        # 计算start_pos：如果存在past，则start_pos为已有past序列长度
        start_pos = (
            past_key_values[0][0].shape[1] if past_key_values[0] is not None else 0
        )
        #Embedding+dropout
        hidden_states = self.dropout(
            self.embed_tokens(input_ids)
        ) # [bsz, seq_len, hidden]
        position_embddings = (
            self.freq_cos[start_pos : start_pos + seq_length],
            self.freq_sin[start_pos : start_pos + seq_length],
        )
        presents = []
        for layer_idx,(layer,past_key_value) in enumerate(zip(self.layers,past_key_values)):
            hidden_states,present = layer(
                hidden_states,
                position_embddings,
                past_key_value,
                use_cache,
                attention_mask,
            )
            presents.append(present)
        hidden_states = self.norm(hidden_states)
        aux_loss = sum(
            [
                layer.mlp.aux_loss
                for layer in self.layers
                if isinstance(layer.mlp, MoEFeedForward)
            ],
            hidden_states.new_zeros(1).squeeze(),
        )

        return hidden_states,presents,aux_loss
class MokioMindForCausalLM(PreTrainedModel, GenerationMixin):
    config_class = MokioMindConfig
    def __init__(self,config:MokioMindConfig):
        super().__init__(config)
        self.model = MokioMindModel
        self.lm_head = nn.Linear(config.hidden_size,config.vocab_size,bias=False)
        self.model.embed_tokens.weight = self.lm_head.weight
    def forward(self,
                input_ids:Optional[torch.Tensor]=None,
                attention_mask:Optional[torch.Tensor]=None,
                labels:Optional[torch.Tensor]=None,
                past_key_values:Optional[List[Tuple[torch.Tensor,torch.Tensor]]]=None,
                use_cache:bool = False,
                logits_to_keep: Union[int, torch.Tensor] = 0,
                **args
                ):
        hidden_states, past_key_values, aux_loss = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            past_key_values=past_key_values,
            use_cache=use_cache,
            **args,
        )
        slice_indices = (
            slice(-logits_to_keep,None)
            if isinstance(logits_to_keep,int)
            else logits_to_keep
        )
        logits = self.lm_head(hidden_states[:, slice_indices, :])
        loss = None
        if labels is not None:
            shift_logits = logits[..., :-1, :].contiguous()
            shift_labels = labels[..., 1:].contiguous()
            loss = F.cross_entropy(
                shift_logits.view(-1, shift_logits.size(-1)),
                shift_labels.view(-1),
                ignore_index=-100,
            )

        output = CausalLMOutputWithPast(
            loss=loss,
            logits=logits,
            past_key_values=past_key_values,
            hidden_states=hidden_states,
        )
        output.aux_loss = aux_loss
        return output