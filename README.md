# rl-from-scratch

从零手搓强化学习对齐算法 —— 论文精读 + 最小可运行实现。

## 目录

```
rl-from-scratch/
├── PPO.pdf                      # Proximal Policy Optimization
├── DPO.pdf                      # Direct Preference Optimization
├── GRPO.pdf                     # Group Relative Policy Optimization (DeepSeekMath)
├── Re++.pdf                     # Re++ (强化学习相关)
└── RL_form_scratch/
    ├── ppo_from_scratch.py      # PPO 核心组件（107 行，纯手写，不调现成 RL 库）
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

设计取向：**教学实现**。每个函数独立、无隐藏状态、不依赖 TRL / verl / OpenRLHF，
方便逐行对照论文读。

## 依赖

```
torch
```
（`tokenizer` 由调用方传入，脚本本身不绑定具体模型）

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

> PDF 仅作个人学习存档，版权归原作者所有。
