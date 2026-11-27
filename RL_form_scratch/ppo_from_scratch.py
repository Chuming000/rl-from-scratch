import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from transformers import (
    AutoModelForCausalLM,
    AutoModel,
    AutoModelForSequenceClassification,
    AutoTokenizer,
)
import random
from typing import Optional, Union, Tuple
import torch.nn.functional as F
from torch.utils.tensorboard import SummaryWriter
from dataclasses import dataclass

# Dataset
class PPODataset(Dataset):
    def __init__(self, prompts, tokenizer, apply_chat_template=False):
        self.prompts = prompts
        self.tokenizer = tokenizer
        self.final_prompts = []
        
        for prompt in prompts:
            if apply_chat_template:
                content = [{"role": "user", "content": prompt}]
                prompt = self.tokenizer.apply_chat_template(content, tokenize=False,add_generation_prompt=True)
            else:
                prompt = self.tokenizer.bos_token + prompt
                
            self.final_prompts.append(prompt)
    
    
# Value Model
class Critic(nn.Module):
    def __init__(self, base_model):
        super().__init__()
        self.base_model = base_model
        self.base_model.eval() # close the dropout
        self.value_head = nn.Linear(self.base_model.config.hidden_size, 1)
        
    def forward(self, input_ids, attention_mask, num_actions):
        
        hidden_state = self.base_model(input_ids, attention_mask=attention_mask).last_hidden_state
        value_model_output = self.value_head(hidden_state)
        
        value = value_model_output.squeeze(-1)[:,:-1][:,-num_actions:]
        # 1. 去掉最后一维 [batch_size, seq_len, 1] -> [batch_size, seq_len]
        # 2. 去掉最后一个value, 我们要的是执行动作之前的状态价值, 最后一个状态, 我们默认为 0, 因为已经结束, 未来无法获得奖励, 状态价值为0
        # 3. 提取出一共做了多少动作, 避免Prompt进入
        return value
    
# Policy Loss
def compute_policy_loss(log_probs, old_log_probs, advantages, action_mask=None, clip_eps=0.2):
    IS = (log_probs - old_log_probs).exp()
    surr1 = IS * advantages
    surr2 = IS.clamp(1.0 - clip_eps, 1.0 + clip_eps) * advantages
    loss = - torch.min(surr1, surr2)
    if action_mask is None:
        return loss.mean(-1).mean()
    # 如果没有action_mask: 
        # 1. 先对最后一维度取平均
        # 2. 再对batch维度取平均
        # 3. 得到标量loss, 用于反向传播
    # 有action_mask:
        # 1. 计算每条回答的有效 Loss 总和。
        # 2. 计算每条回答的有效 token 数量。
        # 3. 相除，得到每条回答的平均 Loss。对 Batch 取平均。
        # 4. 对 Batch 取平均。
    return ((loss * action_mask).sum(-1) / action_mask.sum(-1)).mean()

# Value Loss
def compute_value_loss(values, old_values, returns, action_mask=None, clip_eps: float = None):
    if clip_eps is not None:
        
        values_clipped = old_values + (values - old_values).clamp(-clip_eps, clip_eps)
        surr1 = (values_clipped - returns) ** 2
        surr2 = (values - returns) ** 2
        loss = torch.max(surr1, surr2)
        
    else:
        
        loss = (values - returns) ** 2
        
    if action_mask is None:
        return loss.mean(-1).mean()

    return ((loss * action_mask).sum(-1) / action_mask.sum(-1)).mean()

# KL penalty
def compute_approx_kl(log_probs, reg_log_probs, action_mask=None):
    log_ratio = log_probs.float() - reg_log_probs.float()
    if action_mask is not None:
        log_ratio = log_ratio * action_mask
        
    return log_ratio

def GAE(values, rewards, gamma, lambd, action_mask=None):
    lastgaelam = 0 # 初始化下一个时间步的优势 At+1, 终止状态的优势为 0
    advantages_reversed = [] # 创建空列表, 用于保存从后往前计算的每个 token 的 优势
    response_length = rewards.size(1) # 获取 Response 的序列长度, rewards.shape = [batch_size, response_length]
    
    if action_mask is not None:
        values = action_mask * values
        rewards = action_mask * rewards
    
    for t in reversed(range(response_length)):
        nextvalues = values[:, t+1] if t < response_length - 1 else 0.0
        delta = rewards[:, t] + gamma * nextvalues - values[:, t]
        lastgaelam = delta + gamma * lambd * lastgaelam
        advantages_reversed.append(lastgaelam)
        
    # 恢复 token 的正向顺序，并沿序列维度堆叠
    # 得到形状为 [batch_size, response_length] 的优势张量
    advantages = torch.stack(advantages_reversed[::-1], dim=1)
    returns = advantages + values
    
    return advantages.detach(), returns

def compute_rewards(kl,r,action_mask,beta,clip_reward_value):
    '''
    kl	每个 token 的 KL 散度估计值
    r	Reward Model 给整条 Response 的奖励
    action_mask	标记哪些 token 是有效动作
    beta	KL 惩罚系数
    clip_reward_value	奖励裁剪的最大绝对值
    '''
    kl_divergence_estimate = -beta * kl
    rewards = kl_divergence_estimate
    ends = action_mask.sum(1)
    if not isinstance(clip_reward_value, torch.Tensor):
        clip_reward_value = torch.tensor(clip_reward_value).to(r.device)
    
    reward_clip = torch.clamp(r, -clip_reward_value, clip_reward_value)
    batch_size = r.size(0)
    for j in range(batch_size):
        rewards[j, :ends[j]][-1] += reward_clip[j, 0]
        
    return rewards

class ExperienceBuffer:
    def __init__(self, limit):
        self.limit = limit # 最大存储经验数量 如 limit=1024, 代表最多存储1024条采样经验
        self.buffer = [] # 存储经验的列表
    
    def append(self, experiences):
        batch = [{} for _ in range(len(experiences))]
        keys = (
            "seqs",
            "action_log_probs",
            "values",
            "returns",
            "advantages",
            "attention_mask",
            "action_mask",
            "num_actions"
        )
        for key in keys:
            for i, experience in enumerate(experiences):
                value = getattr(experience, key)
                batch[i][key] = value

        self.buffer.extend(batch)
        if len(self.buffer) >= self.limit:
            self.buffer = self.buffer[len(self.buffer) - self.limit:]
            # 假设最大容量为 5，原本已经存了 4 条经验，现在又加入 3 条，会删除最早的两条经验
        
    def get_batches(self, batch_size):
        return random.sample(self.buffer, batch_size)
    
    def clear(self):
        self.buffer = []
        
    def __len__(self):
        return len(self.buffer)
    
    def __getitem__(self, index):
        return self.buffer[index]
    
@dataclass
class Experience:
    
    seqs: torch.Tensor
    action_log_probs: torch.Tensor
    values: torch.Tensor
    returns: Optional[torch.Tensor]
    advantages: Optional[torch.Tensor]
    attention_mask: Optional[torch.LongTensor]
    action_mask: Optional[torch.BoolTensor]
    reward: torch.Tensor
    response_length: torch.Tensor
    total_length: torch.Tensor
    num_actions: Union[int, torch.Tensor]
    kl: Optional[torch.Tensor] = None

@dataclass
class Samples:
    
    seqs: torch.Tensor
    attention_mask: Optional[torch.LongTensor]
    action_mask: Optional[torch.BoolTensor]
    num_actions: Union[int, torch.Tensor]
    packed_seq_lens: Optional[torch.Tensor]
    response_length: torch.Tensor
    total_length: torch.Tensor
    
