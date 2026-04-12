minimind是基于Llama的Decoder-only架构
minimind的架构
[图片]
model部分：
第一步对input进行RMSNorm
RMSNorm相比于LayerNorm的区别
LayerNorm
第一步：计算均值

[图片]
第二步：计算方差
[图片]
第三步：归一化
[图片]
第四步：再缩放与偏移
[图片]
RMSNorm
第一步：计算均方根RMS
[图片]
第二步：归一化
[图片]
第三步：再缩放（去掉了偏执项）
[图片]
RMSNorm的优点：
效率更高： 由于不需要计算均值和均值相关的减法操作，计算复杂度更低，在 GPU 上的并行效率更高。
数值稳定性： 研究表明，去掉均值对模型的表达能力几乎没有负面影响，但在长序列和大模型训练中，RMSNorm 能够提供相似甚至更好的数值稳定性。
简化结构： 它减少了模型参数量（去掉了偏执项），符合现在大模型追求极致效率的设计趋势。

为什么要引入位置编码：
第一个词和最后一个词就应该注意力得分低，而第五个词和第六个词分数就应该高
原本q.k           而旋转位置编码 q.R(n-m)k
天然的和n-m也就是两个位置之间的角度有联系了

位置编码的通用公式：
[图片]
从左到右依次表示为：输入向量，位置变换逻辑，频率变换逻辑
transformer中位置编码的公式：
[图片]
其中：m为位置索引，W为线性投影矩阵，用于变换向量
[图片]
ROPE-旋转位置编码（二维实例）：
[图片]
两个位置复数域上的标准写法：
[图片]
而两个位置编码点积：
[图片]
可以看出只与相对位置有关，在实际情况中多个维度下就要进行分组1-2维，3-4维分别进行计算
为了让模型感知不同尺度的距离，设置旋转因子，每一组的旋转频率是不同的：
高频部分： 旋转飞快，对微小的位置变化非常敏感（捕捉局部关系）。
低频部分： 旋转缓慢，即便位置差了几百个 token，角度变化也不大（捕捉长程关系）。
代码如下：
class RMSNorm(nn.Module):
    def init(self,dim:int,eps:1e-5):
        super().init()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))
    def _norm(self,x):
        return xtorch.rsqrt(x.pow(2).mean(-1,keepdim=True)+self.eps)
    def forward(self,x):
        return self.weightself._norm(x.float()).type_as(x)


    def precompute_freqs(dim:int,end:int=int(321024),rope_base:float=1e6,rope_scaling:Optional[dict]=None):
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
                inv_dim = lambda b:(dimmath.log(orig_max/(b*2*math.pi))) / 2*math.log(rope_base)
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


注意力机制：
直接上代码（GQA）
class Attention(nn.Module):
    def init(self,args:MokioMindConfig):
        super().init()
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
        self.q_proj = nn.Linear(args.hidden_size,args.num_attention_headsself.head_dim,bias=False)
        self.k_proj = nn.Linear(args.hidden_size,self.num_key_value_headsself.head_dim,bias=False)
        self.v_proj = nn.Linear(args.hidden_size,self.num_key_value_headsself.head_dim,bias=False)
        self.o_proj = nn.Linear(args.num_attention_headsself.head_dim,args.hidden_size,bias=False)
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
[图片]
FFN模块
class FeedForward(nn.Module):
    def init(self,config:MokioMindConfig,intermediate_size:int=None):
        super().init()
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
Moe模块
MoeGate
input:token.   output:topk_idx,topk_weight,aux_loss
解决的问题就是：给定的输入 Token，应该交给哪几个专家（Expert）来处理，权重分别是多少？
1线性变换：将输入维度映射hidden_size转成专家总数n_routed_expert
hidden_states = hidden_states.view(-1, h)
logits = F.linear(hidden_states, self.weight, None)
2softmax变换：将原始得分转换成概率分布，代表模型认为每个专家处理token的擅长程度
if self.scoring_func == "softmax":
            scores = F.softmax(logits, dim=-1)
        else:
            raise NotImplementedError(
                f"insupportable scoring function for MoE gating: {self.scoring_func}"
            )
3竞争机制：torch.topk选出得分最高的专家
topk_weight, topk_idx = torch.topk(scores, k=self.top_k, dim=-1, sorted=False)
4动态权重归一化
if self.top_k > 1 and self.norm_topk_prob:
            denominator = topk_weight.sum(dim=-1, keepdim=True) + 1e-20
            topk_weight = topk_weight / denominator
5辅助损失
目的: 防止只有少数专家被频繁选中，导致其他专家无法得到有效训练
两个均衡策略：
一序列级别均衡：在一个 Batch 内，统计每个专家被点名的次数，计算它相对于“理想平均值”的偏移倍数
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
二token级别均衡：计算所有 Token 选择专家  的实际比例  与其预测概率  的乘积。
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
Moe前向传播
整体架构设计：路由专家+共享专家
路由专家：由MoeGate动态分配，相关的 top_k 个专家会被激活。这负责捕获高度专业化的知识。
共享专家：共享专家负责学习序列中的公共知识（Common Knowledge），减少路由专家之间的冗余，从而缓解 MoE 架构中常见的“专家知识重叠”问题。
训练逻辑：
1repeat_interleave：将输入 Token 复制 num_experts_per_tok 份，因为一个 Token 可能要去往多个专家。
2掩码过滤：通过 x[flat_topk_idx == i] 找出所有被分配给专家 i 的 Token 集合。
3梯度保护：0 * sum(p.sum() for p in expert.parameters())。这是为了防止在某个训练 Step 中，专家 i 没有被任何 Token 选中。如果没有这行，该专家的参数将不会出现在计算图中，可能导致分布式训练（如 DDP）因梯度缺失而报错。通过加一个“0 * 参数和”，强行挂载梯度。
if self.training:
            # 按照定义的num_experts_per_tok重复输入token
            # 每个token安排num_experts_per_tok个专家处理
            x = x.repeat_interleave(self.config.num_experts_per_tok,dim=0)
            y = torch.empty_like(x,dtype=x.dtype)
            for i,expert in enumerate(self.experts):
                # 找到所有指向专家i的token
                # 然后将这些token输入专家i进行处理
                # 最后将结果放回y对应位置
                expert_out = expert(x[flat_topk_idx==i])
                if expert_out.shape[0] > 0:
                    y[flat_topk_idx==i] = expert_out.to(y.dtype)
                else:
                    y[flat_topk_idx==i] = expert_out.to(y.dtype)+0*sum(
                        p.sum() for p in expert.parameters()
                    )
            # 加权求和
            # 最后的y意义是每个token经过专家处理后的加权结果
            y = (y.view(*topk_weight.shape,-1)*topk_weight.unsqueeze(-1)).sum(dim=1)
            y = y.view(*orig_shape)
moe推理阶段：
如果直接按 Token 顺序遍历，每个 Token 都要切换专家，计算效率极低。
- argsort 排序：将分配给同一个专家的 Token 在逻辑上排在一起。比如索引从 [2, 0, 2, 1] 变成 [0, 1, 2, 2]。
- bincount 与 cumsum：通过统计每个专家分到了多少个 Token，确定每个专家在排序后向量中的“起始位置”和“结束位置”。
- 批量处理：循环遍历专家，一次性把分配给该专家的所有 Token 送入计算。这极大提高了张量核心（Tensor Cores）的利用率。
#使用cache，创建一个和x形状相同的零张量
        expert_cache = torch.zeros_like(x)
        # 对专家索引进行排序，最后是[0,0,0,1,1,2,2,2,...]这样的顺序
        idxs = flat_expert_indices.argsort()
        # 统计每个专家被分配到的token数量
        # 打包
        tokens_per_expert = flat_expert_indices.bincount().cpu().numpy().cumsum(0)
        # 计算每个token对应的专家索引
        token_idx = idxs // self.config.num_experts_per_tok
        for i, end_idx in enumerate(tokens_per_expert):
            #计算当前包的起始位置
            start_idx = 0 if i==0 else tokens_per_expert[i-1]
            if start_idx==end_idx:
                continue
            #取出当前包对应的专家
            expert = self.experts[i]
            #取出token对应的原始id
            exp_token_idx = token_idx[start_idx:end_idx]
            #取出token对应的数据
            expert_tokens = x[exp_token_idx]
            #计算专家输出
            expert_out = expert(expert_tokens).to(expert_cache.dtype)
            #加权
            expert_out.mul_(flat_expert_weights[idxs[start_idx:end_idx]])
            # 将结果散点加到缓存中对应位置
            expert_cache.scatter_add_(
                0,exp_token_idx.view(-1,1).repeat(1,x.shape[-1]),expert_out
            )
            return expert_cache
Decoder Layer：Transformer 解码器层       GQA+MoeFFN
位置处于 Embedding 层之后、输出层（Head）之前。它是模型进行特征提取和逻辑推理的最核心单元。
前向传播顺序：
预归一化 (Pre-Norm)：首先对输入的 hidden_states 进行 RMSNorm。
注意力计算：进入 self_attention。它会根据位置编码（RoPE）计算 Token 之间的关系，并支持 use_cache（用于推理加速的 KV Cache）。
第一层残差：将注意力的输出与原始输入 res 相加。
第二层归一化与前馈：再次归一化后进入 mlp（或是 MoE 路由到不同的专家层），进行高维空间的特征转换。
第二层残差：将 MLP 的结果与上一阶段结果相加，得到最终输出。
整体代码：
class MokioMindBlock(nn.Module):
    def init(self,layer_id:int,config:MokioMindConfig):
        super().init()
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
在大型语言模型（LLM）的架构中，它是构成模型主体的“砖块”。模型通常由 12、24 甚至更多个这样的 MokioMindBlock 堆叠而成。

model部分：
class MokioMindModel(nn.Module):
    def init(self,config:MokioMindConfig):
        super().init()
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
最终：
class MokioMindForCausalLM(PreTrainedModel, GenerationMixin):
    config_class = MokioMindConfig
    def init(self,config:MokioMindConfig):
        super().init(config)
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
总结流程图
token_ids
    ↓
MokioMindModel.forward()
    ↓
hidden_states [bsz, seq, hidden]
    ↓
lm_head 投影
    ↓
logits [bsz, keep_len, vocab]
    ↓ (labels存在时)
shift + cross_entropy → loss
    ↓
CausalLMOutputWithPast(loss, logits, past_kv, aux_loss)
LoRA部分
假设模型中有一个很大的线性层参数矩阵W，它的维度是d*d
在传统的全量微调中，更新这个矩阵要训练和保存数百万个参数
因此LoRA的思想就是将增量矩阵换成两个极小矩阵A，B相乘
A的维度是d*r
B的维度是r*d
这样就实现了微调
整体训练流程：
1冻结：原始权重锁死，不参与梯度计算
2旁路训练：主路：经过W得到原始输出
        旁路：经过A降维，再经过B升维，得到微调增量
3相加：最终输出y=Wx+BAx
推理阶段：
权重合并：W0=W+BA
import torch
from torch import optim, nn

#定义lora网络结构
class LoRA(nn.Module):
    def init(self,in_features,out_features,rank):
        super().init()
        self.rank = rank
        self.A = nn.Linear(in_features,rank,bias=False)
        self.B = nn.Linear(rank,out_features,bias=False)
        self.A.weight.data.normal_(mean=0.0,std=0.02)#矩阵A高斯初始化
        self.B.weight.data.zero_()#矩阵B全0初始化
    def forward(self,x):
        return self.B(self.A(x))
    

def apply_lora(model,rank=8):
    device = next(model.parameters()).device
    model.requires_grad_(False)
    for name,module in model.named_modules():
        if isinstance(module,nn.Linear) and module.weight.shape[0] == module.weight.shape[1]:
            lora = LoRA(module.weight.shape[0],module.weight.shape[1],rank=rank).to(device)
            setattr(module,"lora",lora)
            original_forward = module.forward

            #显式绑定
            def forward_with_lora(x,layer1=original_forward,layer2=lora):
                return layer1(x) + layer2(x)

            module.forward = forward_with_lora

def load_lora(model,path):
    state_dict = torch.load(path,map_location=model.device)
    state_dict = {(k[7:]if k.startswith('module')else k):v for k,v in state_dict.items()}
    for name,module in model.named_modules():
        if hasattr(module,'lora'):
            lora_state = {k.replace(f'{name}.lora.',''):v for k,v in state_dict.items() if f'{name}.lora.' in k}
            module.lora.load_state_dict(lora_state)

def save_lora(model,path):
    raw_model = getattr(model,'_orig_mod',model)
    state_dict = {}
    for name, module in raw_model.named_modules():
        if hasattr(module,'lora'):
            clean_name = name[7:] if name.startswith("module.") else name
            lora_state = {f'{clean_name}.lora.{k}': v.cpu().half() for k, v in module.lora.state_dict().items()}
            state_dict.update(lora_state)
    torch.save(state_dict, path)

def merge_lora(model, lora_path, save_path):
    load_lora(model,lora_path)
    raw_model = getattr(model,'_orig_mod',model)
    state_dict = {k: v.cpu().half() for k, v in raw_model.state_dict().items() if '.lora.' not in k}
    for name, module in raw_model.named_modules():
        if isinstance(module, nn.Linear) and '.lora.' not in name:
            state_dict[f'{name}.weight'] = module.weight.data.clone().cpu().half()
            if hasattr(module, 'lora'):
                state_dict[f'{name}.weight'] += (module.lora.B.weight.data @ module.lora.A.weight.data).cpu().half()
    torch.save(state_dict, save_path)




Pretraindataset部分：
数据集的预处理：将原始文本进行分词，padding，截断，返回input_ids和labels两个列表
class PretrainDataset(Dataset):
    def init(self,data_path,tokenizer,max_length=512):
        super().init()
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.samples = load_dataset('json',data_files=data_path,split='train')
    def len(self):
        return len(self.samples)
    def __getitem(self,index):
        sample = self.samples[index]
        tokens = self.tokenizer(str(sample['text']),add_sepecial_tokens=False,max_length=self.max_length-2,truncation=True).input_ids
        tokens = [self.tokenizer.bos_token_id] + tokens + [self.tokenizer.eos_token_id]
        input_ids = tokens + [self.tokenizer.pad_token_id] * (self.max_length - len(tokens))
        input_ids = torch.tensor(input_ids, dtype=torch.long)
        labels = input_ids.clone()
        #将原本padding位置的数设置为-100，原因：让模型跳过这些位置，避免刷分
        labels[input_ids == self.tokenizer.pad_token_id] = -100
        return input_ids, labels


pretrain部分：
学习率更新
[图片]
def get_lr(current_step, total_steps, lr):
    return lr * (0.1 + 0.45 * (1 + math.cos(math.pi * current_step / total_steps)))
具体的更新历程：
step=0         lr ≈ 1.0 * base_lr
step=一半      lr ≈ 0.55 * base_lr
step=结束      lr ≈ 0.1 * base_lr

def train_epoch(epoch,loader,iters,start_step=0,wandb=None):
参数：epoch循环次数iters，iters期望/设定每一个epoch多少step结束
训练的基本流程
forward → 计算 loss
↓
backward → 计算梯度（param.grad）
↓
step → 用梯度更新参数
↓
zero_grad → 清空梯度

具体训练代码
    # ========== 8. 开始训练 ==========
从start_epoch开始运算
    for epoch in range(start_epoch,args.epochs):
        train_sampler and train_sampler.set_epoch(epoch)
设置随机种子和生成打乱后的样本索引列表————————        
#设置随机种子控制随机性（保证可复现），打乱样本顺序防止模型学偏
        setup_seed (42+epoch); indices = torch.randperm(len(train_ds)).tolist()
跳过之前训练过的step
        skip = start_step if (epoch == start_epoch and start_step > 0) else 0
生成 batch 时，前面已经训练过的那些 batch 不再返回，直接从后面开始。
        batch_sampler = SkipBatchSampler(train_sampler or indices, args.batch_size, skip)
        loader = DataLoader(train_ds, batch_sampler=batch_sampler, num_workers=args.num_workers, pin_memory=True)
        if skip > 0:
            Logger(f'Epoch [{epoch + 1}/{args.epochs}]: 跳过前{start_step}个step，从step {start_step + 1}开始')
            train_epoch(epoch, loader, len(loader) + skip, start_step, wandb)
        else:
            train_epoch(epoch, loader, len(loader), 0, wandb)
train_epoch代码：
整体流程
取数据 → 前向计算 → 算 loss → 反向传播累积梯度 → 到时更新参数 → 打日志 → 定期保存 → 处理最后残余梯度

初始化
遍历每个 batch
数据搬到设备上
动态调整学习率
前向计算 + loss
反向传播 + 梯度累积
满足条件时更新参数
日志、保存、收尾补更新

def train_epoch(epoch,loader,iters,start_step=0,wandb=None):
    #epoch表示循环次数，iters期望/设定每一个epoch多少step结束
    start_time = time.time()
    last_step = start_step
    for step,(input_ids,labels) in enumerate(loader,start=start_step+1):
        input_ids = input_ids.to(args.device)
        labels = labels.to(args.device)
        last_step = step
        #学习率更新
        lr = get_lr(epoch*iters+step,args.epochs*iters,args.learning_rate)
        #将每一层的参数的学习率换成lr
        for param_group in optimizer.param_groups:
            param_group['lr'] = lr
        #将结果的主loss和moeloss相加
        with autocast_ctx:
            res = model(input_ids,labels=labels)
            loss = res.loss + res.aux_loss
            #为梯度累积做缩放，每次更新一点：多个 batch 的梯度先“攒起来”，再一次性更新参数
            loss = loss / args.accmulation_steps
        scaler.scale(loss).backward()
        if step % args.accumulation_steps == 0:
            #反缩放梯度，回归正常梯度
            scaler.unscale_(optimizer)
            #梯度裁剪防止梯度爆炸
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            #参数更新
            scaler.step(optimizer)
            scaler.update()
            #清空梯度
            optimizer.zero_grad(set_to_none=True)
        #打印日志
        if step % args.log_interval == 0 or step == iters:
            spend_time = time.time() - start_time
            current_loss = loss.item() * args.accumulation_steps
            current_aux_loss = res.aux_loss.item() if res.aux_loss is not None else 0.0
            current_logits_loss = current_loss - current_aux_loss
            current_lr = optimizer.param_groups[-1]['lr']
            eta_min = spend_time / max(step - start_step, 1) * (iters - step) // 60
            Logger(f'Epoch:[{epoch + 1}/{args.epochs}]({step}/{iters}), loss: {current_loss:.4f}, logits_loss: {current_logits_loss:.4f}, aux_loss: {current_aux_loss:.4f}, lr: {current_lr:.8f}, epoch_time: {eta_min:.1f}min')
            if wandb: wandb.log({"loss": current_loss, "logits_loss": current_logits_loss, "aux_loss": current_aux_loss, "learning_rate": current_lr, "epoch_time": eta_min})
        #定期保存模型
        if (step % args.save_interval == 0 or step == iters) and is_main_process():
            model.eval()
            moe_suffix = 'moe' if lm_config.use_moe else ''
            ckp = f'{args.save_dir}/{args.save_weight}{lm_config.hidden_size}{moe_suffix}.pth'
            raw_model = model.module if isinstance(model, DistributedDataParallel) else model
            raw_model = getattr(raw_model, 'orig_mod', raw_model)
            state_dict = raw_model.state_dict()
            torch.save({k: v.half().cpu() for k, v in state_dict.items()}, ckp)
            #保存checkpoint
            lm_checkpoint(lm_config, weight=args.save_weight, model=model, optimizer=optimizer, scaler=scaler, epoch=epoch, step=step, wandb=wandb, save_dir='../checkpoints')
            model.train()
            del state_dict
        del input_ids, labels, res, loss
    #如果最后一轮没凑满梯度
    if last_step > start_step and last_step % args.accumulation_steps != 0:
        scaler.unscale(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad(set_to_none=True)
sft部分
#sft训练不考虑用户问题，关注的是模型的回答部分
原始对话数据
    ↓
prompt（字符串）
    ↓
input_ids（token）
    ↓
labels（只保留assistant部分）
构造输入转成prompt
def create_chat_prompt(self,conversations):
        messages = []
        tools = None
        for message in conversations:
            message = dict(message)
            #解析tools
            if message.get('role') == 'system' and message.get('tools'):
                tools = json.loads(message['tools']) if isinstance(message['tools'],str) else message['tools']
            if message.get('tool_calls') and isinstance(message['tool_calls'],str):
                message['tool_calls'] = json.loads(message['tool_calls'])
            messages.append(message)
        #转成prompt
        return self.tokenizer.apply_chat_template(
            messages,
            tokenize = False,
            add_generation_prompt = False,
            tools = tools
        )
将回答部分转为labels，其余部分为-100
def generate_labels(self,input_ids):
        labels = [-100] * len(input_ids)
        i = 0
        while i<len(input_ids):
            if input_ids[i:i+len(self.bos_id)] == self.bos_id:
                start = i + len(self.bos_id)
                end = start
                while end<len(input_ids):
                    if input_ids[end:end+len(self.eos_id)]==self.eos_id:
                        break
                    end+=1
                for j in range(start,min(end+len(self.eos_id),self.max_length)):
                    labels[j] = input_ids[j]
                i = end + len(self.eos_id) if end <len(input_ids) else len(input_ids)
            else:
                i+=1
        return labels