from transformers import (
    AutoModelForCausalLM,
    AutoModel,
    AutoModelForSequenceClassification,
    AutoTokenizer,
    PreTrainedModel,
)
from dataclasses import dataclass
from typing import Optional, Union, Tuple
import random
import torch
import torch.nn.functional as F
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torch.utils.tensorboard import SummaryWriter
from typing import Callable, Dict, List, Optional, Tuple, Union, Any
from copy import deepcopy
from datasets import load_dataset
from reward_func import *
import glob
import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "2")


def load_data(data_path):
    """把 data_path 读成 DatasetDict / Dataset。

    兼容三种形态：
      1) 本地 save_to_disk 目录 → load_from_disk
      2) 本地 parquet/json 文件或目录 → load_dataset 对应 builder
      3) 其余按 Hub 上的数据集名处理 → load_dataset(data_path)
    """
    if os.path.isdir(data_path):
        if os.path.exists(os.path.join(data_path, "dataset_dict.json")) or \
           os.path.exists(os.path.join(data_path, "dataset_info.json")):
            from datasets import load_from_disk
            return load_from_disk(data_path)
        for builder, pattern in (("parquet", "*.parquet"), ("json", "*.json")):
            if glob.glob(os.path.join(data_path, pattern)):
                return load_dataset(builder, data_files=os.path.join(data_path, pattern))
    return load_dataset(data_path)


class GSM8KDataset(Dataset):
    def __init__(self, data_path, tokenizer):
        self.tokenizer = tokenizer
        data = load_data(data_path)
        self.data = data['train']
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, index):
        sample = self.data[index]
        # prompt = self.tokenizer.apply_chat_template(sample['prompt'], tokenize=False, add_generation_prompt=True)
        answer = sample['answer_only']
        prompt = sample['question_zh-cn']
        return {'prompt': prompt, 'answer': answer}
    
@dataclass
class Samples:
    prompt_response_ids: torch.Tensor
    response_ids: torch.Tensor
    prompt: Any
    answer: Any
    attention_mask: Optional[torch.LongTensor]
    action_mask: Optional[torch.BoolTensor]
    num_actions: Union[int, torch.Tensor]
    response_length: int

class GRPOArguments:
    
    output_dir = "./output"
    device = "cuda" if torch.cuda.is_available() else "cpu"
    lr = 0.000001
    save_steps = 100
    epoch = 3
    num_generations = 4  # 组内样本数
    max_prompt_length = 256  # 最大输入长度
    max_generate_length = 256  # 最大输出长度
    reward_weights: List[float] = None  # 奖励的权重（多个奖励函数）
    beta = 0.0  # KL散度的系数，为0则忽略KL散度，即不使用参考模型
    clip_eps = 0.2
    gradient_accumulation_steps = 2  # 梯度累加
    num_iterations = 1  # 采样一次样本训练模型轮数
    batch_size = 1
    
class GRPOTrainer:
    def __init__(self,
                 model = None, # 需要训练的策略模型 Actor
                 reward_funcs: Union[List[str], List[Callable]] = None, # 奖励函数或奖励模型
                 args = None, # GRPO训练超参数
                 train_dataset: Optional[Union[Dataset]] = None, # 训练数据集
                 eval_dataset: Optional[Union[Dataset]] = None, # 评测数据集
                 tokenizer = None, # 策略模型的分词器
                 reward_tokenizers = None # 奖励模型的分词器
                 ):
        # Union 表示这个参数允许传入两种类型的数据
        # Union[List[str], List[Callable]]: 第一种是字符串列表，例如奖励模型的地址 | 第二种是可调用函数的列表
        # Optional 
        # Optional[Union[Dataset]] = None: 表示这个参数可以是 Dataset，也可以是 None
        
        # 加载策略模型 Actor
        self.args = args # 将传入的训练参数保存下来，方便后面的函数调用
        
        if isinstance(model, str):  # isinstance() 用于判断一个变量是不是某种数据类型。
            model = AutoModelForCausalLM.from_pretrained(model)
        self.model = model.to(self.args.device)
        
        # 是否使用参考模型
        self.ref_model = None
        if self.args.beta != 0.0:
            self.ref_model = deepcopy(model)
            self.ref_model.eval()  # 将参考模型设置为评估模式，关闭 Dropout 等训练模式下的随机行为。
            # deepcopy: 深拷贝，复制一个独立的模型对象及其参数。
            # 如果直接写 self.ref_model = model -> 两个变量指向的是同一个模型对象。策略模型更新之后，参考模型也跟着改变，就失去了参考模型的意义。

        # 加载策略模型的Tokenizer
        if isinstance(tokenizer, str):
            tokenizer = AutoTokenizer.from_pretrained(tokenizer)

        self.tokenizer = self.get_tokenizer(tokenizer)

        if isinstance(reward_funcs, str):
            reward_funcs = [reward_funcs]

        for i, reward_func in enumerate(reward_funcs):
            # 如果奖励函数为字符串，表示使用的是奖励模型，则加载模型
            if isinstance(reward_func, str):
                reward_funcs[i] = AutoModelForSequenceClassification.from_pretrained(
                    reward_func, num_labels=1
                ).to(self.args.device)
        
        self.reward_funcs = reward_funcs
        
        # 初始化奖励模型的 Tokenizer
        if reward_tokenizers is None:
            reward_tokenizers = [None] * len(reward_funcs)

        elif isinstance(reward_tokenizers, str):
            reward_tokenizers = [reward_tokenizers]

        else:
            if len(reward_tokenizers) != len(reward_funcs):
                raise ValueError(
                    "Length of reward_tokenizers must be equal to the number of reward_funcs."
                )
        for i, (reward_tokenizer, reward_func) in enumerate(
            zip(reward_tokenizers, reward_funcs)
        ):
            if isinstance(reward_func, PreTrainedModel):
                if reward_tokenizer is None:
                    reward_tokenizer = AutoTokenizer.from_pretrained(
                        reward_func.config._name_or_path
                    )
                if reward_tokenizer.pad_token_id is None:
                    reward_tokenizer.pad_token = reward_tokenizer.eos_token

                reward_func.config.pad_token_id = reward_tokenizer.pad_token_id
                reward_tokenizers[i] = reward_tokenizer
        self.reward_tokenizers = reward_tokenizers
        # # TODO ============================================================================================= # #
        
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=self.args.lr)
        self.writer = None  # 由调用方注入 SummaryWriter，缺省不记录
        self.train_dataset = train_dataset
        self.eval_dataset = eval_dataset

        # 缓存已经生成的数据的一个批次的数据，可供模型多次训练迭代，无需重新生成
        self.input_buffer = [None] * self.args.gradient_accumulation_steps

        # 模型更新的次数
        self.update_steps = 0

    # 将Tokenizer设置为左侧填充
    """
    因为 Qwen 属于 Decoder-only 自回归模型，在常见的 Hugging Face 批量 generate() 实现中，会使用最后一个位置的 Logits 来预测下一个 token。
    所以批量生成时通常使用 Left Padding。
    左侧填充: 所有输入的最后一个位置都是真实 token。
    右侧填充: 可能有的输入的最后一个位置是PAD
    """
    def get_tokenizer(self, tokenizer):
        tokenizer.padding_side = "left"
        # Qwen 系列默认没有 pad_token，padding="max_length" 会直接报错
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token = tokenizer.eos_token
        return tokenizer

    def generate_samples(self, inputs):
        pass

    def get_action_log_probs(self, model, input_ids, attention_mask, num_actions):
        # 模型前向传播
        output = model(input_ids, attention_mask=attention_mask)

        # 获取每个位置对整个词表的预测分数
        # [B, L, V]
        logits = output.logits

        # 删除最后一个位置，完成自回归预测对齐
        # 并将 logits 转换为对数概率
        # [B, L-1, V]
        log_probs = F.log_softmax(logits[:, :-1, :], dim=-1)

        # 根据实际的下一个 token ID，
        # 提取该 token 对应的对数概率
        # [B, L-1, 1]
        log_probs_labels = log_probs.gather(dim=-1, index=input_ids[:, 1:].unsqueeze(-1))
        # gather 的作用是：沿着指定维度，根据索引提取对应位置的元素。

        # 删除最后一个维度
        # 并截取 Response 区域的 token 概率
        # [B, num_actions]
        action_log_probs = log_probs_labels.squeeze(-1)[:, -num_actions:]

        return action_log_probs
    
    def compute_loss(self, model, inputs):

        prompt_response_ids = inputs["prompt_response_ids"]
        attention_mask = inputs["attention_mask"]
        action_mask = inputs["action_mask"]
        num_actions = action_mask.size(1)
        action_log_probs = self.get_action_log_probs(
            model, prompt_response_ids, attention_mask, num_actions
        )
        """
        attention_mask：用于模型前向传播 -- 模型在生成答案时，需要看到前面的题目以及已经生成的回答，但不应该关注 PAD。
        action_mask：用于计算强化学习 Loss
        Q: 为什么不能只用 attention_mask？
        A: 因为 Prompt 虽然需要被模型看到，但它不是模型自己选择的动作。
            强化学习应该奖励或惩罚模型自己生成的内容，而不是用户输入的问题。
        """
        
        if self.args.beta != 0.0:
            ref_action_log_probs = inputs["ref_action_log_probs"]
            log_ratio = ref_action_log_probs - action_log_probs
            log_ratio = log_ratio * action_mask

            # k3: log_ratio.exp() - 1 - log_ratio
            k3 = log_ratio.exp() - 1 - log_ratio
        
        advantages = inputs['advantages']
        
        old_action_log_probs = (
            inputs["old_action_log_probs"]
            if self.args.num_iterations > 1
            else action_log_probs.detach()
        )
        """
        num_iterations 表示 同一批 Rollout 数据用于更新模型多少次
            如果 num_iterations > 1:
                old_action_log_probs = inputs["old_action_log_probs"]
                旧策略始终保持为采样时的策略，而当前策略随着参数更新不断变化。
                必须使用 Rollout 时提前保存的旧策略概率。
            如果 num_iteration = 1:
                old_action_log_probs = action_log_probs.detach()
                因为采样完成之后，模型还没有更新参数，所以在这份代码的同步训练设置下，可以直接将当前策略视为旧策略。
                Ratio 永远是 1
                Q: 那模型怎么学习呢？
                A: detach() 会保留张量的数值，但切断它的梯度计算路径。
        """
        
        coef_1 = torch.exp(action_log_probs - old_action_log_probs)  # 重要性采样 shape: [batch_size * num_generations, num_actions]
        coef_2 = torch.clamp(coef_1, 1 - self.args.clip_eps, 1 + self.args.clip_eps)
        per_token_loss1 = coef_1 * advantages.unsqueeze(1)  # 一个序列中每个token的优势是一样的
        per_token_loss2 = coef_2 * advantages.unsqueeze(1)
        per_token_loss = -torch.min(per_token_loss1, per_token_loss2)
        per_token_loss = per_token_loss * action_mask
        if self.args.beta != 0.0:
            per_token_loss = per_token_loss + self.args.beta * k3

        # Token级别取平均
        loss = per_token_loss.sum(dim=1) / action_mask.sum(dim=1)  # shape: [batch_size * num_generations]
        # Response级别取平均
        loss = loss.mean()
        # 以上：无论回答有多长，每条回答的整体权重相同。
        
        # 对所有token取一次平均 ：每个有效 token 权重相同，回答越长，整体权重越大。
        # loss = per_token_loss.sum() / action_mask.sum()
        return loss
    
    def generate_samples(self, inputs):
        # 负责生成回答，收集 Rollout 原始数据。
        
        samples_list = []
        self.model.eval()
        prompts = [prompt for prompt in inputs['prompt']]
        answers = [None] * len(prompts)
        
        if 'answer' in inputs:
            answers = [answer for answer in inputs['answer']]
        
        max_length = self.args.max_generate_length + self.args.max_prompt_length
        
        for prompt, answer in zip(prompts, answers):
            # zip() 是 Python 的一个内置函数，作用是：将多个列表中的元素按照位置一一配对。
            
            # 应用聊天模板, 加入系统提示词
            input_text = self.tokenizer.apply_chat_template([{"role": "system", 'content': SYSTEM_PROMPT}, {"role": "user", 'content': prompt}], add_generation_prompt=True, tokenize=False)
            
            # 生成一个group的输入数据
            inputs = self.tokenizer(
                [input_text]
                * self.args.num_generations,  # 将同一道题复制 num_generations 次
                padding="max_length",  # 将所有输入填充到指定的最大长度
                max_length=self.args.max_prompt_length,
                truncation=True,  # 表示如果输入长度超过 max_length，就进行截断。
                return_tensors="pt",  # 表示返回 PyTorch Tensor，而不是普通的 Python List
            )
            # Key	            Value 类型	     Shape	                                 含义
            # input_ids	        torch.Tensor	[num_generations, max_prompt_length]	 分词后的 Token ID
            # attention_mask	torch.Tensor	[num_generations, max_prompt_length]	 标记哪些 token 是 PAD
            prompt_ids = inputs["input_ids"]  # 从 Tokenizer 返回的结果中提取 Token ID
            
            with torch.no_grad():  # 表示在这个代码块中不记录梯度计算图。
                prompt_response_ids = self.model.generate(
                    **inputs.to(self.args.device), # 将 input_ids 和 attention_mask 移动到 GPU 并解包
                    max_new_tokens=self.args.max_generate_length, # 最多生成 256 个新 token
                    temperature=0.9, # 温度
                    top_p=1,  # top-p
                    top_k=50, # top-k
                )
                
            # 情况一：长度超过限制，进行截断
            if prompt_response_ids.size(1) >= max_length: 
                # generate() 返回的结果包含 原始 Prompt + 新生成的 Response。
                prompt_response_ids = prompt_response_ids[:, :max_length]
            else:
                # 情况二：长度不足，进行 Padding（重点）
                prompt_response_ids = torch.cat(
                    [
                        prompt_response_ids,
                        torch.full(  # 用于创建一个指定形状、所有元素都是指定值的张量
                            (
                                prompt_response_ids.size(0),
                                max_length - prompt_response_ids.size(1),  # 计算还缺多少个token
                            ),
                            fill_value=self.tokenizer.pad_token_id,
                            device=prompt_response_ids.device,  # 保证两个张量处于同一个设备，否则后面的拼接可能报错。
                        ),
                    ],
                    dim=1,
                )
            # ne 是 Not Equal（不等于）的缩写，相当于 !=。
            # 将 PAD 的位置标记为 0，其他位置标记为 1。
            attention_mask = (prompt_response_ids.ne(self.tokenizer.pad_token_id)).to(dtype=torch.long)
            # 通过切片去掉 Prompt，只保留 Response。
            response_ids = prompt_response_ids[:, prompt_ids.size(1) :]
            # & 表示逐元素的逻辑与（AND），即两个条件必须同时满足：
            # - 不是 EOS。
            # - 不是 PAD。
            action_mask = (response_ids.ne(self.tokenizer.eos_token_id) & response_ids.ne(self.tokenizer.pad_token_id)).to(dtype=torch.long)

            # 存储的是一个group的数据
            samples = Samples(
                prompt_response_ids=prompt_response_ids,  # 完整的Prompt + Response
                response_ids=response_ids,  # 生成区域的 Token ID
                prompt=prompt,  # 原始问题
                answer=answer,  # 标准答案, 用于计算Reward
                attention_mask=attention_mask,  # 前向传播的掩码
                action_mask=action_mask,  # Loss计算的掩码
                num_actions=action_mask.size(1),  # Response区域的固定长度
                response_length=action_mask.float().sum(dim=-1),  # 每条回答的有效动作 token 数量
            )
            samples_list.append(samples)

        return samples_list
    
    def generate_experience(self, inputs):
        # 负责给回答打分，计算 Advantage 和旧策略概率，构造能够用于强化学习的训练数据。
        self.model.eval()
        samples_list = self.generate_samples(inputs)

        batch_prompt_response_ids = []
        batch_attention_mask = []
        batch_action_mask = []
        batch_advantages = []
        batch_old_action_log_probs = []
        batch_ref_action_log_probs = []

        for samples in samples_list:
            prompt_response_ids = samples.prompt_response_ids  # shape: (num_generations, seq_len)
            response_ids = samples.response_ids  # shape: (num_generations, seq_len)
            answer = samples.answer
            attention_mask = samples.attention_mask  # shape: (num_generations, seq_len)
            action_mask = samples.action_mask  # shape: (num_generations, seq_len)
            num_actions = samples.num_actions
            prompt = samples.prompt
            batch_prompt_response_ids.append(prompt_response_ids)
            batch_attention_mask.append(attention_mask)
            batch_action_mask.append(action_mask)
        
            with torch.no_grad():
                # 计算策略模型输出token的概率
                old_action_log_probs = self.get_action_log_probs(self.model, prompt_response_ids, attention_mask, num_actions)
                batch_old_action_log_probs.append(old_action_log_probs)

                # 是否使用参考模型
                if self.ref_model:
                    # 计算参考模型输出token的概率
                    ref_action_log_probs = self.get_action_log_probs(self.ref_model, prompt_response_ids, attention_mask, num_actions)
                    batch_ref_action_log_probs.append(ref_action_log_probs)
                
                # 存储各个奖励函数在一个group内各个响应的奖励
                rewards_per_func = (
                    torch.zeros(  # 每一行代表一个奖励函数，每一列代表一条生成的回答
                        len(self.reward_funcs),  # 奖励函数的数量
                        self.args.num_generations,  # 表示一个Group中生成的回答数量
                        device=self.args.device,
                    )
                )
                
                # 将输出转换成文本
                response_texts = self.tokenizer.batch_decode(response_ids, skip_special_tokens=True)  # 转换后不再是 Tensor，而是 List[str]，即字符串列表
                prompt_texts = [prompt] * len(response_texts)  # 让每条回答都有对应的 Prompt
                prompt_response_texts = [prompt + response for prompt, response in zip(prompt_texts, response_texts)] # 拼接

                # 遍历所有奖励函数
                for i, (reward_func, reward_tokenizer) in enumerate(
                    zip(self.reward_funcs, self.reward_tokenizers)
                ): 
                    if isinstance(reward_func, PreTrainedModel):
                        with torch.inference_mode():  # 关闭梯度计算 使用推理模式 inference_mode() 还会关闭一些额外的 Autograd 跟踪机制，通常更适合纯推理任务。
                            # 将 Prompt + Response 转换成奖励模型自己的 Token ID。
                            reward_model_inputs = reward_tokenizer(prompt_response_texts, return_tensors="pt", padding=True)
                            # 奖励模型进行 Forward
                            rewards_per_func[i] = reward_func(**reward_model_inputs.to(self.args.device)).logits.squeeze(-1)
                    
                    else:
                        # 复制标准答案
                        answers = [answer] * len(prompt_texts)
                        # 调用奖励函数
                        output_reward_func = reward_func(prompts=prompt_texts, responses=response_texts, answers=answers)
                        # 如果某个奖励函数无法对某条回答打分
                        output_reward_func = [reward if reward is not None else torch.nan for reward in output_reward_func]
                        # 转换成 Tensor
                        rewards_per_func[i] = torch.tensor(output_reward_func, dtype=torch.float32, device=self.args.device)
                
                # rewards_per_func: [num_funcs, num_generations]
                if not self.args.reward_weights:
                    self.args.reward_weights = [1.0] * len(self.reward_funcs)
                if len(self.args.reward_weights) != len(self.reward_funcs):
                    raise ValueError("The number of reward weights must be equal to the number of reward functions.")
                # 乘以各个奖励函数的权重
                rewards = rewards_per_func * torch.tensor(self.args.reward_weights, dtype=torch.float32, device=rewards_per_func.device).unsqueeze(1)
                
                # rewards: [num_funcs, num_generations]
                rewards = rewards.sum(dim=0) # shape: [num_generations]
                print(f'rewards: {rewards}')
                mean_group_rewards = rewards.mean()
                std_group_rewards = rewards.std()
                # GRPO的优势是句子粒度的，而非token粒度的
                advantages = (rewards - mean_group_rewards) / (std_group_rewards + 1e-8)  # shape: [num_generations]
                batch_advantages.append(advantages)

        return {
            "prompt_response_ids": torch.cat(batch_prompt_response_ids, dim=0),
            "attention_mask": torch.cat(batch_attention_mask, dim=0),
            "action_mask": torch.cat(batch_action_mask, dim=0),
            "old_action_log_probs": torch.cat(batch_old_action_log_probs, dim=0),
            "ref_action_log_probs": torch.cat(batch_ref_action_log_probs, dim=0)
            if self.ref_model
            else None,
            "advantages": torch.cat(batch_advantages, dim=0),
        }

    def train_step(self, model, inputs, optimizer, step):
        model.train()
        # scaler = torch.amp.GradScaler()
        # with torch.amp.autocast(device_type='cuda'):
        loss = self.compute_loss(model, inputs)
        loss = loss / self.args.gradient_accumulation_steps
        # loss = scaler.scale(loss)
        loss.backward()

        if (step + 1) % self.args.gradient_accumulation_steps == 0:
            optimizer.step()
            optimizer.zero_grad()
            # scaler.unscale_(optimizer)
            # scaler.step(optimizer)
            # scaler.update()

            if getattr(self, "writer", None) is not None:
                self.writer.add_scalar("grpo_loss", loss.item(), self.update_steps)
            print(
                f"step: {self.update_steps}/{self.global_steps}  grpo_loss: {loss.item():.8f}"
            )
        torch.cuda.empty_cache()

    def train(self):
        self.global_steps = (
            self.args.num_iterations
            * self.args.epoch
            * len(self.train_dataset)
            // (self.args.batch_size * self.args.gradient_accumulation_steps)
        )
        for _ in range(self.args.epoch):
            dataloader = DataLoader(
                self.train_dataset, batch_size=self.args.batch_size, shuffle=True
            )
            for idx, batch in enumerate(dataloader):
                inputs = self.generate_experience(batch)
                self.input_buffer[idx % self.args.gradient_accumulation_steps] = inputs
                if (idx + 1) % self.args.gradient_accumulation_steps == 0:
                    for _ in range(self.args.num_iterations):
                        for step, inputs in enumerate(self.input_buffer):
                            self.train_step(self.model, inputs, self.optimizer, step)

                        self.update_steps += 1
                        if self.update_steps % self.args.save_steps == 0:
                            self.model.save_pretrained(
                                self.args.output_dir
                                + f"/checkpoint_{self.update_steps}"
                            )
                            self.tokenizer.save_pretrained(
                                self.args.output_dir
                                + f"/checkpoint_{self.update_steps}"
                            )

                del inputs

    def save_model(self):
        self.model.save_pretrained(self.args.output_dir)
        self.tokenizer.save_pretrained(self.args.output_dir) 
        
        
if __name__ == "__main__":
    import os

    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "2")

    SYSTEM_PROMPT = """
按照如下格式回答问题：
<think>
你的思考过程
</think>
<answer>
你的回答
</answer>
"""

    args = GRPOArguments()

    writer = SummaryWriter("./runs")
    # 策略模型
    tokenizer = AutoTokenizer.from_pretrained(
        "/home/user/Downloads/Qwen2.5-1.5B-Instruct"
    )
    model = AutoModelForCausalLM.from_pretrained(
        "/home/user/Downloads/Qwen2.5-1.5B-Instruct"
    )
    # 奖励函数
    # reward_model = '/home/user/Downloads/reward-model-deberta-v3-large-v2'
    # reward_tokenizer = AutoTokenizer.from_pretrained('/home/user/Downloads/reward-model-deberta-v3-large-v2')

    prompts_dataset = GSM8KDataset(
        "/home/user/wyf/deepseek_learn/gsm8k_chinese", tokenizer
    )

    trainer = GRPOTrainer(
        model=model,
        reward_funcs=[
            correctness_reward,
            digit_reward,
            hard_format_reward,
            mark_reward,
        ],
        args=args,
        train_dataset=prompts_dataset,
        tokenizer=tokenizer,
    )
    trainer.train()
    trainer.save_model()