# rl-from-scratch

从零手搓强化学习对齐算法 —— 论文精读 + 最小可运行实现。

## 目录

```
rl-from-scratch/
├── PPO.pdf                      # Proximal Policy Optimization
├── DPO.pdf                      # Direct Preference Optimization
├── GRPO.pdf                     # Group Relative Policy Optimization (DeepSeekMath)
├── Re++.pdf                     # Re++ (强化学习相关)
├── Search-R1.pdf                # Search-R1（带检索的 RL 训练）
├── NIPS/
│   └── GAVE.pdf                 # GAVE (NIPS)
└── RL_form_scratch/
    ├── ppo_from_scratch.py      # PPO 核心组件（手写，不调现成 RL 库）
    ├── grpo_from_scratch.py     # GRPO 训练器（GSM8K + 组内采样 + 多路奖励）
    ├── reward_func.py           # GSM8K 奖励函数（答案正确性 / 数字 / 格式 / 标记）
    └── .vscode/settings.json    # 本地 conda 环境配置（可忽略）
```

## ppo_from_scratch.py 里有什么

| 组件 | 说明 |
|---|---|
| `PPODataset` | prompt 数据集，支持原生 `bos_token` 拼接与 `apply_chat_template` 两种模式 |
| `Critic` | 在冻结的 base model 上加 `value_head`，取**动作 token 之前**的状态价值（末位 value 固定为 0，prompt 段被切掉） |
| `compute_policy_loss` | 带 clip 的 PPO surrogate loss，`clip_eps=0.2`，支持 action mask 屏蔽 prompt |
| `compute_value_loss` | value 的 clip loss（可选），同样支持 mask |
| `compute_approx_kl` | 策略与参考策略的近似 KL（用于 KL penalty） |
| `GAE` | 广义优势估计，`gamma` / `lambd` 可调，支持 mask |
| `compute_rewards` | 每 token 的 `-β·KL` 惩罚 + 响应末尾叠加 RM 标量奖励，带 reward clip |
| `Experience` / `Samples` | rollout 的数据结构定义 |
| `ExperienceBuffer` | 定长滑窗存储 + 随机采样 minibatch |

设计取向：**教学实现**。每个函数独立、无隐藏状态、不依赖 TRL / verl / OpenRLHF，
方便逐行对照论文读。

## grpo_from_scratch.py + reward_func.py

GRPO 不需要 value model，用**同一 prompt 的多条采样**做组内基线：

| 组件 | 说明 |
|---|---|
| `GSM8KDataset` | 读 GSM8K（`load_data` 兼容 Hub 名 / 本地 parquet / `save_to_disk` 目录），产出 `{'prompt', 'answer'}` |
| `GRPOArguments` | `num_generations=4`、`max_prompt_length=256`、`lr=1e-6`、`epoch=3` 等 |
| `GRPOTrainer.generate_samples` | 左填充批量 `generate()`，收集 rollout 原始数据 |
| `GRPOTrainer.get_action_log_probs` | 前向取 logits，抽动作 token 的 log-prob |
| `GRPOTrainer.compute_loss` | 组内归一化优势 × ratio clip；token 级平均后按 response 平均 |
| `reward_func.extract_answer` | 从 `<answer>…</answer>` 里抠最终答案 |
| `reward_func.correctness_reward` | 答案完全正确 +2.0 |
| `reward_func.digit_reward` | 答案是个数字 +0.5（缓解稀疏奖励） |
| `reward_func.hard_format_reward` | 严格匹配 `<think>\n…\n</think>\n<answer>\n…\n</answer>` +0.5 |
| `reward_func.mark_reward` | 四个标记各 0.125，共 0.5（格式奖励的软替代） |

训练数据用 GSM8K：`data/train-00000-of-00001.parquet`、`data/test-00000-of-00001.parquet`。

## 依赖

```
torch
transformers
datasets
```

（`tokenizer` 由调用方传入，脚本本身不绑定具体模型；GRPO 脚本里 `CUDA_VISIBLE_DEVICES`
是写死的，换卡记得改）

## 训练时的两个坑（自己踩过）

1. **value 对齐**：`Critic` 输出 `[:, :-1][:, -num_actions:]`，少一个状态是故意的——
   最后一个 token 已经结束，未来奖励为 0。这一步写成 `[:, -num_actions:]` 会让整个
   GAE 偏移一位，loss 看着正常但优势全错。
2. **prompt mask**：policy / value / KL 三处都要传 `action_mask`，漏一处就会把 prompt
   段的 token 也算进梯度。

## 参考

- PPO: Schulman et al., *Proximal Policy Optimization Algorithms*, arXiv:1707.06347
- DPO: Rafailov et al., *Direct Preference Optimization*, arXiv:2305.18290
- GRPO: Shao et al., *DeepSeekMath*, arXiv:2402.03300
- Search-R1: Jin et al., *Search-R1: Training LLMs to Reason and Leverage Search Engines with Reinforcement Learning*, arXiv:2503.09516

> PDF 仅作个人学习存档，版权归原作者所有。
