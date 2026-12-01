# V11-HSM 设计文档：Hidden State Mixing 改造（训练端状态暴露修复）

- 状态：**代码完成 + .83 die8-15/TP=8 T2 烟测全绿（2026-12-01，§13.1+§13.2：T1 10/10、T2.1-T2.5 PASS，RNG 流审计闭环；§13.3 训练回路 PASS）；待 cp500 后补 T2.6/T2.7/T3.1 与 .92 TP=16/真实权重 parity；A/B 启动时序不变（cp500 → K̄ 评测 → 用户裁决）**
- 日期：2026-12-01
- 依据：DIAG7（V10_TRAIN.md §10.5.7）+ arXiv 2611.34092（NVIDIA，2026-11-25，v1 未评审）
- 铁律：在跑的 attempt4 一根手指不动；本文档仅为 V11a 备案

## 0. 一句话

在 attempt4 的链几何上，把每跳 mtp 的状态输入从"恒为自产链态"改为"逐位置在 {自产链态, 教师对齐态} 间伯努利采样"，链传播与 serving 全部不动——用训练端状态多样性买深跳接受率。

## 1. 证据链（为什么是它）

| 证据 | 数值 | 指向 |
|---|---|---|
| DIAG7 E3 状态漂移 | cos(d_k, teacher_h_k) = 0.444→0.067 单调 | 病灶 = 状态通路 |
| V0 vendor 断崖 | α = 0.432/0.169/0.044/0.030/0.017 | 论文 DS-V4-Pro "首 token 后跳水"现象的独立复现 |
| attempt4 训练 ~100 步 | α₁ 0.572（+39%）/ α₂ 0.375（+127%）/ α₃ 0.194（+355%），深跳仍 ~2× 缺口于 oracle ~0.41 | TV 有效，深跳余量在状态通路 |
| 论文 §6.4 | frozen-backbone MTP boosting 最高 **+52.2%**（DS-V4-Pro） | 我们的场景（冻主干+只训 MTP）已有文献数 |
| 论文 HSM/HSGD 分工 | HSGD 补前位、HSM 补后位 | 我们弱点在后位（α₃₋₅ 最弱）→ HSM 优先 |

指标口径前提（2026-12-01 会话已逐行核实）：
- tv 计算与金标准**零关系**（v10_diag.py:296，输入只有教师 softmax / draft softmax / 行 mask）→ α = 1−tv 与论文 acceptance **恒等**（Σ min(p,q)）
- cacc 是金标准裁判 → 任务口径代理，趋势可用、数值非接受率
- 残余盲区：token 暴露（真 token 条件）全体方法保留——K̄ 评测是终裁

## 2. 方法

原则：**混在输入口，链传自产态。**

```
hop k 输入: (mix_k, e(x_{t+k-1}))
  mix_k[t] = d_{k-1}[t]          概率 p_own(k)   ← 自产链态（serving 条件）
           = teacher_h[t+k-1]    概率 1−p_own(k) ← 教师对齐态（hqueue dec，天然 detach）
链传播: h_prev = d_k 一字不动（499/599）
跳 1 不混（其输入本来就是教师态 dec[t]，446 行）
```

语义：draft 每跳见过"新鲜态/漂移态"两种输入分布，学到对状态质量的鲁棒性；链本身保持 serving 真实递归，训练指标仍如实反映部署几何。

教师对齐态来源：`dec[t+k-1]`——TV 块 :601（`output_layer(dec[sel+(k-1)])`）用的**同一张表**（hqueue 全序列教师态，窗口加载时已在内存），零新数据源、零新捕获管线。

## 3. 改动位置（v3：新增 v10_hsm.py 模块 + v10_trainer.py 四个胶水点）

| # | 位置 | 改动 | 量 |
|---|---|---|---|
| 0 | scripts/v10/v10_hsm.py（**新文件**） | vendor `_mix_hidden_state_history`（§12a 溯源，偏差 ①②③④）+ `_sched_p_own(k, sched, p_own)`（Fraction 精确调度）+ `hsm_enabled()` 旋钮解析 + `mix_hop_input()` 跳环包装（含零点门 2 短路与观测探针）+ `hsm_stats_line()` 仪表盘读取 + `register_hsm_rng_tracker()`（mcore :82-104 专用流 'mtp-hsm-rng'）+ `_npu_tracker_fork`/`_hsm_rng_context`（**偏差④，2026-12-01 PM 平台发现**：npu_shim 下 mcore fork() 空操作——所有流内抽签实为环境流推进，探针 a==amb2b 逐位铁证；NPU 上直驱 torch.npu set/get_rng_state 实现 fork 原语义，探针③五项全真）；torch-only、mcore import 带守卫 → 工作站 pytest 免装 mcore 可跑（§13 T1 的前提） | ~349 行（其中 ~54 行为上游原文） |
| 1 | v10_trainer.py :411-412（`tv_w` 解析旁）+ :748-754（`model_parallel_cuda_manual_seed` 旁） | `from v10_hsm import hsm_enabled, hsm_stats_line, mix_hop_input`；`_hsm = hsm_enabled()`；注册专用 HSM RNG 流（dp_rank 取 `parallel_state.get_data_parallel_rank()`，失败回退 0；注册失败 rank-0 WARN 不静默） | +11 行 |
| 2 | v10_trainer.py :488-495（`ids_k` roll 后、mtp 调用前） | `h_in = mix_hop_input(h_prev, dec, k, _hsm) if (_hsm is not None and k >= 2) else h_prev`；mtp 调用改传 `hidden_states=h_in` | +6 行 |
| 3 | v10_trainer.py :472 / :586-589 / :636 / :644-645（TV 块内） | `step_ag` 初始化；重窗路径 nan 标记；a_greedy TP-gather 分块累加（镜像 chunked_masked_vocab_ce 模式）；`model._last_chain_agreedy = step_ag` | +~20 行 |
| 4 | v10_trainer.py :1484-1490（rank-0 日志拼装） | `extra` 增 `" ag=..."` 与 `" hsm=..."` | +7 行 |

（v3 原表的 `hsm_config`/`_hsm_p_own`/~407/482-483/584-598/1436-1439 为实现前版本函数名与行号，2026-12-01 按分支实码更新——见 §13.1。）

（部署惯例不变：scripts/v10 目录整体落 .92——trainer 本就 import 六个本地模块，v10_hsm.py 随目录走。）

**明确不动（负空间，与改动同等重要）：**
- 446（链初始化 `h_prev=dec.detach()`）、499 & 599（链传播）——链几何一字不动
- 216-239（diag 链，dacc/深度诊断路径）、1005、1493（eval 路径）——**诊断与 eval 必须保持纯递归**：它们测量的是 serving 几何，混了就测不出 HSM 要关的缺口
- v10_diag.py **全部**（损失原语 chunked_masked_vocab_ce / chunked_vocab_tv 与重算包装 _HeadCeTvRecomputeFn 都在 mtp 下游，自动兼容）
- serving 栈 / 数据管线 / hqueue / 评测 harness：零改动（HSM 是纯训练期方法——对静态锚路线的根本优势）

## 4. 代码 sketch（改刀点 2 的实体）

```python
# ---- V11 HSM（v3：v10_hsm.py `mix_hop_input` 包装，核心 = mcore vendor，§12a）----
# 只在训练链（_chain_ce_loss）生效；diag/eval 路径不进此分支
if _hsm is not None and k >= 2:
    h_in = mix_hop_input(h_prev, dec, k, _hsm)   # wrapper 内部：
    #   p = _sched_p_own(k, sched, p_own)              # Fraction 精确
    #   p >= 1.0 → 短路直返 h_prev（零点门 2，零张量操作）
    #   th = cat([dec[k-1:], zeros_like(dec[:k-1])])   # 教师对齐 + 零垫尾
    #   _mix_hidden_state_history(th.unsqueeze(0),      # older 栈：[1, S, B, H]
    #       h_prev,                                      # newest：自产链态
    #       p_newest=float(p))                           # 偏差①：调度偏置
    #   观测自产比例（采样等值探针）→ _LAST_OWN → hsm= 日志
else:
    h_in = h_prev
mtp_out = model.mtp(input_ids=ids_k, position_ids=pos_b,
                    hidden_states=h_in, ...)      # 原为 h_prev
...
h_prev = d_k                                      # 链传播原样
```

（`tp_group` 参数默认 None：本栈无 SP/CP 分片，无需 owner 切片；TP 一致性由流种子保证——T2.4 实证 `rankuniform=1`。RNG = **专用流 'mtp-hsm-rng'**（mcore :82-104：seed = initial_seed+2^40+dp_rank，每 distinct-data rank 一条、可 checkpoint、与环境流隔离；trainer/harness 于 manual_seed 旁注册，`mix_hop_input` 注册后优先传名，未注册回退 DP 流）。**NPU 落地 = 偏差④**：npu_shim 下 mcore fork() 空操作（探针实证），vendored 函数在 NPU 宿主直驱 torch.npu set/get_rng_state 实现 fork 原语义（切换→抽签→回写推进态→恢复环境态，探针③五项全真）；其余宿主走上游 fork() 原样。）

**v3 修订（2026-12-01 复用化——"不重复造轮子"）：**
1. **核心混合逻辑 = mcore `_mix_hidden_state_history` 原文 vendor**（溯源 §12a），已记录偏差 4 处：① `p_newest` 调度偏置参数（None → 上游逐位等价）；② `num_older==1` 快路径（跳过 stack+gather，省 1.0G 峰值）；③ mcore import 守卫（无 mcore 环境回退 nullcontext + 本地 group shim——仅测试环境生效，生产零行为差异）；④ NPU rng-context 直驱（npu_shim 下 fork() 空操作，仅 NPU 宿主改走 torch.npu 原语——§13.2 平台发现）。
2. **RNG = mcore 自有机制 + 偏差④直驱**：vendor 函数内建 tracker fork；本栈 (a) 训练器 :743-744 已调 `model_parallel_cuda_manual_seed(1234)` 初始化 tracker，:748-754 注册 mcore :82-104 原样专用流 'mtp-hsm-rng'；(b) **平台发现（2026-12-01 PM 探针）**：npu_shim 下 mcore `fork()`/`_set_cuda_rng_state` 不切换生成器（所有流内抽签 = 环境流推进；`add()` 存储的状态倒是真实的）——vendored 函数在 NPU 宿主改直驱 `torch.npu set/get_rng_state`（fork 原语义，探针③验证流装载/推进/隔离/环境恢复全真），其余宿主保持上游 fork()。TP 一致性 = 同种子同流（v2 的 CPU 生成器方案作废）。
3. **零垫行兜底 = 上游内建**（`invalid_locations` 检测 → 回退 newest）——v2 手搓守卫行删除。
4. **跳 1 不混**：上游同款（首深度无混合）✓。

## 4b. p_own(k) 调度（论文 §4.4 两模式，公式已从官方代码落地）

论文两模式 + 我们的二候选化简，三套调度数字：

| hop k | ① ESR 累积（= modelopt `sparse_replace` 原语义） | ② ESR 每跳独立（非官方语义，仅对照） | ③ uniform（= mcore 类边际） |
|---|---|---|---|
| 2 | 1/2 | 1/2 | 1/2 |
| 3 | 2/3 | 2/3 | 2/3 |
| 4 | 11/15 ≈ 0.733 | 4/5 = 0.8 | 3/4 = 0.75 |
| 5 | 103/135 ≈ 0.763 | 8/9 ≈ 0.889 | 4/5 = 0.8 |

- **①的公式（= modelopt `sparse_replace` 原语义，2026-12-01 源码核实）**：`hf_eagle.py:826-841`——输入流初值 = base 教师态（:501 `prepare_initial_hidden_states(base_outputs)`），每步把 **1/(2^j+1) 比例的位置改写为 draft 自产输出**（:838 `input[sel] = output[sel]`，未选中位置携带旧值）。深度 k 处：P(仍为教师态) = Π_{j=0}^{k−2} 2^j/(2^j+1)（随深度衰减 1/2→32/135≈0.24），P(自产某代际) = 1 − Π。**本实现 ① = 该公式原样**。
- **③的公式（= mcore `mtp_hsm` 类边际，源码核实）**：主循环 :2938-3017——池 = {教师 h_0（逐深度 roll 对齐，:2970 注释）、自产 d_1..d_{k-2}（own 历史）、自产 d_{k-1}（newest）}，第 k 深度池大小 k、逐位置均匀抽取：**教师 1/k、own 类聚合 (k−1)/k**（类内：current 1/k + 历史 (k−2)/k；原稿括注 "k/(k+1)" 为池大小差一误记，已删）。本实现取 p_own=(k−1)/k、教师 1/k——**教师/own 切分与 mcore 一致**；类内构成差异：mcore 含陈旧谱（hop5 时 own 历史 60%），本实现仅最新代际 d_{k-1}（§5 内存约束的已备案化简）。
- **②为非官方语义列**：modelopt 未选中位置携带旧值（粘滞），"每跳独立刷新"读法不是其语义；②仅作表内对照，SCHED 不可选。
- **两官方实现的教师注入率均随深度衰减**（mcore 1/k、modelopt Π 2^j/(2^j+1)）——与本设计 §2"链传自产态、教师为锚"一致。（2026-12-01 早前"定向存疑/翻转定向"备注基于误读——modelopt 替换方向读反 + 与 mcore newest 边际错比——已撤销。）
- **若 A/B 深跳（α₃₋₅）改善不足的第一顺位变体（修正版）**：向池内引入 own 历史候选（如 d_{k-2}，+1.0G@H=4096，预算 55.2+3.0≈58.2G 贴线需先评估）以近似 mcore 陈旧谱——**而非翻转定向**。
- **默认 SCHED=unif（③）**：贴合 mcore MTP 主线形状；**SCHED=esr（①）**备选；**const**：p_own(k) ≡ GLM53_V10_HSM_P_OWN——**P_OWN=1.0 时调用方短路直返 `h_prev`**，零点门 2 升级为结构化保证（图全同 + 内存零增量）。三套数字 hop 2-3 完全相同（1/2, 2/3），hop 4-5 差 ≤0.04——主判定区（α₂/α₃）对调度不敏感。
- 调度独立函数 `_sched_p_own(k, sched, p_own)`（Fraction 精确），`GLM53_V10_HSM_SCHED=unif|esr|const` 切换，扩展只动一处。

## 5. 内存工程账

峰值新增 **+2.0G/步**（两笔 [S,1,H] bf16，H=4096：131072×4096×2B = 1.0G each——**2026-12-01 依权威 config 修正**：.92 `/data/v104/vendor_bf16/config.json` 实测 hidden_size=4096（layers=45, vocab=154880）；原稿按 5120 记 1.34G/笔系未验证估值）：
- `th`（切片+垫尾，**非 roll**）：瞬态，混合后释放
- `h_in`（混合输出）：顶替 `h_prev` 进 mcore 重算栈——attempt4 里 `h_prev` 原样直传零新增，故 h_in 是净增一笔；上游 gather 输出被偏差②（num_older==1 快路径）省掉
- 峰值同刻 ≈ +2.0G（混合瞬间 th+h_in 并存）；持久净增 = `h_in` 1.0G/跳（th 混合后即释放）

预算：resv 55.2G + 2.0G ≈ **57.2G** / 红线 61.27G（原稿 57.9G 系 H=5120 估值，修正后余量更大）。风险点：重窗（27166/107932/142799 等 6,000+ 行）与 HSM 叠加——chunked 修复后重窗 resv 与常窗同平（55.2G），叠加后仍 ~57.2G。规则：
- V11a **首窗起**盯 resv；>58G **先报告**（不自动降级）
- 退化方案（若顶线）：窗级硬币（标量开关，零额外张量，语义粗一档仍有效）

**为何不做 mcore 全 history 版**：mcore `mtp_hsm` 保留并逐深度 re-roll 全部历史态（hop 5 需 4×[S,H] 历史 + roll 瞬态 ≈ 10G+），远超我们 ~6G 余量。二候选 {自产 d_{k-1}, 教师对齐 dec[t+k-1]} 是内存约束下的忠实化简：两者都是"对齐同一预测目标"的合法候选（mcore 语义确认），教师态表 TV 块 :601 已现成。

## 6. 旋钮与零点门禁

```
GLM53_V10_HSM=0/1          # 总开关，默认 0
GLM53_V10_HSM_SCHED=unif   # unif=③(k−1)/k（默认）| esr=①累积边际 | const=常数 P_OWN
GLM53_V10_HSM_P_OWN=1.0    # const 调度常数；1.0 = 恒用自产态（零点门 2）
# （v3：HSM_SEED 旋钮作废——RNG 走 mcore 专用流 'mtp-hsm-rng'（:82-104，
#   与 DP 流隔离），种子源头 :743-744 model_parallel_cuda_manual_seed(1234)
#   + :748-754 注册；NPU 落地 = 偏差④直驱 fork——见 §4 v3 修订 2 与 §13.2）
```

双零点回归（房规三级，对齐 chunked 修复的验证纪律）：
1. HSM=0 → 不进分支 → 与 attempt4 逐位一致（结构保证）
2. HSM=1 且 P_OWN=1.0 → where 恒选 h_prev → **必须逐位复现同窗口 attempt4 数值**（对拍级）
3. HSM=1 且 P_OWN<1.0 烟测窗 → loss 有限、无 NaN、resv 预算内、grad 模式正常

## 7. 仪表盘增补（同刀顺带）

a_greedy（贪心 serving 裁判口径）进日志：

```python
# TV 块内（重窗路径 :586-589 nan 标记；常窗 :636 分块累加）：
ag_k = (draft_argmax == teacher_argmax) masked 均值
step_ag.append(...); model._last_chain_agreedy = step_ag
# 日志行 :1484-1490 旁：extra += " ag=" + ...
```

从 V11a 起日志并排**三参照系**：cacc（金标准）/ tv→α（教师分布，采样接受率恒等）/ ag（教师 argmax，贪心口径——我们 K̄ 评测 temperature=0 的精确训练侧预测）。经验修正：DIAG7 vendor pos1 ag 0.540 vs α 0.432 ≈ 1.25×。

## 8. HSGD 对照臂（可选第二旋钮，一行）

```python
if _hsgd_on and torch.rand(1).item() < _hsgd_p:
    h_prev = h_prev.detach()   # 随机切状态通路梯度（论文：补前位）
```

我们 α₁ 已是最强项 → HSGD **不进 V11a 主臂**，只做可选对照。与 HSM 可组合（论文允许）。

参考实现锚点：mcore 的确定性变体 = `mtp_detach_heads`（TransformerConfig:121，"detach MTP head inputs from the main model graph"——状态通路 :2935 + 嵌入通路 :1947/:1972 双 detach）；modelopt LoRA 路径的随机 detach = `eagle_base_lora_logits_detach_prob`（默认 0.5，"dropout regularization on the eagle-loss-to-LoRA gradient path through logits"）。另：mcore :1931 有按条件位 detach 嵌入的先例（`where(valid, emb, emb.detach())`）。

## 9. A/B 实验协议（V11a）

- **前提时序**：cp500（12-02 ~23:00）→ K̄ 评测（用户独立裁决，绝不捆绑）→ V11a 立项
- **配方**：与 attempt4 全同（0.1CE + 0.9TV、β=0.6、LoRA rank-16、500 步、同窗口序列重 HIT hqueue——池是静态缓存，第二遍可行）
- **唯一变量**：`GLM53_V10_HSM=1`（默认 SCHED=unif；见 §4b）
- **裁决指标**：
  a. 10 步桶 α 曲线 vs attempt4 同步数逐桶（首要）
  b. 深跳 α₃₋₅ 改善幅度（HSM 的直接靶区；attempt4 现值 0.19/0.13/0.10）
  c. cp500 级 K̄ 评测 vs attempt4 K̄（终裁，V11a 到步后再评）
- **α₂ gate 继承**：attempt4 若 cp500 时 α₂ ≥ ~0.45 → HSM 增量预期收窄，V11a 降为低优先；若 α₂ 平台 < 0.40 → V11a 升为第一优先

## 10. 未决与风险

| 项 | 状态 | 处置 |
|---|---|---|
| ESR 公式 | **已落地**（2026-12-01 从 modelopt/mcore 源码提取，§4b；论文 §4.4 原文 HTML 被工具截断，以代码为准） | 无遗留 |
| LoRA rank-16 容量 | 未验证（论文 boosting 是全参 MTP 模块） | V11a 顺带观察；若 HSM 增量被 rank 封顶 → 全参 V11b 的立项证据 |
| 论文成色 | v1 六天、未评审；作者 = NVIDIA Megatron 班底（Shoeybi/Patwary/Rouhani） | **已核验**：mcore `mtp_hsm` + modelopt `eagle_mix_hidden_states(_mode)` 双双合并主线（源码在档 §12）；可信度上调；等复现结果 |
| token 暴露残余 | 论文不修，我们不修 | cacc/tv 上界性质维持；K̄ 评测终裁 |
| 时序 | attempt4 在跑（step ~18x/500） | 铁律不动在跑进程；代码分支本地备好，cp500 落地后再推 .92 |

## 11. 不做的事（负空间）

- 不改 serving 栈任何一行（对静态锚路线的根本优势）
- 不做流式教师修复（账上另记：它是 hqueue 池扩容的前置，不是 V11a 的前置）
- 不动 chenhao 的任何东西
- 不在 attempt4 结束前向 .92 推送任何训练器改动

## 12. 参考实现档案（2026-12-01 狩猎落地，本地 `analysis\hsm_ref\`）

回答"论文有没有可参考的实例代码"：**有——两处官方实现均已合并主线，源码已落地本地五份。**

| 本地文件 | 来源 | 关键锚点 |
|---|---|---|
| mcore_multi_token_prediction.py | github.com/NVIDIA/Megatron-LM `megatron/core/transformer/multi_token_prediction.py` | `_initialize_hidden_state_mixing_rng_tracker` :86（种子 initial_seed+2^40+dp_rank，TP peers 共流）；`_mix_hidden_state_history` :107（per-token 均匀抽 + 零行兜底 :152-154）；`_roll_hidden_state_history` :488（逐深度 re-roll 对齐，注释："Older HSM entries predict earlier targets than the newest entry. Roll them once per depth so all candidates correspond to the same target"）；混合主循环 :2938-3017（门 = `mtp_hsm and self.training`；首深度不混合） |
| mcore_transformer_config.py | 同仓库 TransformerConfig | `mtp_hsm` :126（"uniform per-token HSM… all aligned on the same target token… requires at least two MTP layers"）；`mtp_detach_heads` :121（HSGD 确定性变体） |
| modelopt_config.py | github.com/NVIDIA/Model-Optimizer `modelopt/torch/speculative/config.py` | EAGLE：`eagle_mix_hidden_states` :693 + mode ∈ {sparse_replace, uniform_layer_sample} :700；MTP：`mtp_mix_hidden_states` :528（仅 uniform）；`eagle_base_lora_logits_detach_prob` :777 |
| modelopt_hf_eagle.py | 同仓库 plugins/hf_eagle.py | ESR 实现 :826-841（**公式 :829 `num_to_replace = max(1, seq_len_s // (2**ttt_step + 1))`**）；**替换方向 :838 = draft 自产输出写入输入流**（初值 :501 `prepare_initial_hidden_states(base_outputs)` = base 教师态；未选中位置携带旧值 → 教师占比随深度累积衰减）；uniform_layer_sample :820-825（history stack + gather，per-token 整向量抽取） |
| modelopt_megatron_eagle.py | 同仓库 plugins/megatron_eagle.py | Megatron 版双模式 :1189-1239（TP broadcast 候选索引保 rank 一致；SP 分片处理） |

线上锚点：[Model-Optimizer PR #3214](https://github.com/NVIDIA/Model-Optimizer/pull/3214)（commit d38c287 "Add uniform layer sampling as HSM mode in eagle training"）；其 CHANGELOG 注明 "the default `sparse_replace` mode preserves the existing mixing behavior"——即 **sparse_replace/ESR 是论文首发实现，uniform_layer_sample 为后补模式**；mcore 侧 `mtp_hsm` 随 [core v0.17.0](https://github.com/NVIDIA/Megatron-LM/releases/tag/core_v0.17.0) 代际发布。论文 [arXiv:2611.34092](https://arxiv.org/abs/2611.34092) §4.4 TOC 三小节（Uniform layer sampling / Exponential sparse replacement (HSM-ESR) / Implementation）与代码两模式一一对应。

**对齐语义验证（本档最重要的结论之一）**：mcore :2970 注释证实我们 `dec[t+k-1]` 的选法 = 官方"逐深度 roll 对齐到同一预测目标"的等价实现——我们用 TV 块现成表切片，不引入 roll；零垫尾部行官方同样显式兜底（:152-154 检测零行 → 回退 newest）。

## 12a. Vendor 溯源与环境事实（2026-12-01 复用化核查）

**容器事实（.92 glm53-train-v104，只读核查，未触碰在跑训练）**：
- mcore = `/data/v104/mcore0182-src`（0.18.2 源码树，非 pip 安装）——**不含 `mtp_hsm`**（grep=0）→ 直接 import 无门，vendor 是唯一复用形态；升级容器 mcore 为禁区（在跑环境稳定性，attempt4 进行中）
- modelopt：容器未装
- RNG tracker 基建在 0.18.2 齐备：`CudaRNGStatesTracker.fork`（random.py:298）、`get_data_parallel_rng_tracker_name`（:210）
- 本栈 NPU 适配：`npu_shim`（launch_ce_gate.py:26-48）把 `torch.cuda.get/set_rng_state/manual_seed` 改道 npu——`tracker.add()` 因此存到**真实**分种子状态，但 `fork()` 的 `_set_cuda_rng_state` 在 shim 下**空操作**（§13.2 探针实证），vendor 函数的 fork 路径在 NPU 宿主改直驱 `torch.npu` 原语（偏差④）；训练器 :743-744 `model_parallel_cuda_manual_seed(1234)` 已初始化 tracker

**Vendor 源**：`_mix_hidden_state_history`（含 docstring与内建守卫）——NVIDIA/Megatron-LM main，`megatron/core/transformer/multi_token_prediction.py:107-160`，本地副本 `analysis\hsm_ref\mcore_multi_token_prediction.py`。许可证 Apache-2.0，provenance 头随 vendor 块入 v10_hsm.py。**已记录偏差 4 处**（§4 v3）：① `p_newest` 偏置参数、② `num_older==1` 快路径、③ mcore import 守卫（测试环境）、④ NPU rng-context 直驱（§13.2）。

**接入面（v10_trainer.py 实测行号，2026-12-01 对码核实）**：混块插在 :488-495（ids_k roll 后、mtp 调用前）；教师态 `dec[sel+(k-1)]`（:601）与 TV 块同源同表；链 446/499/599 不动；row_sel 生产路径 B=1、选中行 ~625——混合粒度（全 S 逐位置）与 mcore `(1, S, B, 1)` 索引形状一致。

**不整块复用的社区代码与理由（备案）**：
- mcore `MultiTokenPredictionBlock.forward` 循环整体：我们的链循环承担 teacher-forced `ids_k`、hqueue 窗口、chunked TV/CE、row_sel 选择——社区循环没有我们的损失/数据几何，换用=推翻 V10 方法本体
- modelopt EAGLE 插件：EAGLE TTT 包装器是另一种草稿范式（EAGLE ≠ GLM MTP 链），且容器未装
- 升级容器 mcore 至 main 以直接 import：禁区（在跑环境）

## 13. 测试用例（v3 补，2026-12-01；测试文件随分支同 commit 落地——红灯不入 main）

分三层 + 判据引用：**T1** 工作站 CPU 单元（pytest `tests/test_v10_hsm.py`；v10_hsm.py 的偏差③ import 守卫使其免装 mcore 即可跑，工作站或容器皆可——2026-12-01 于 .83 容器实测 10/10）；**T2** 集成零点门（**判据终态 = .92 生产烟测，cp500 后**；2026-12-01 已在 .83 die8-15/TP=8 以 4 层随机初始化迷你模型先行执行代码级等价验证——实录与判决见 §13.1）；**T3** 仪表盘随烟测；**T4** = §9 A/B 判据（实验协议，不在测试代码范围）。三级零点门（§6）对应 T2.1/T2.2/T2.3。

### T1 单元（test_v10_hsm.py，纯 CPU）

| # | 用例 | 操作 | 期望 |
|---|---|---|---|
| T1.1 | 上游等价 | `p_newest=None`，S=65536，`manual_seed` 固定 | 均匀语义：自产比例 0.5±0.01；掩码与直接 `randint` 重放逐位相同 |
| T1.2 | 偏置端点 | `p_newest=1.0` / `0.0` | =1.0 → 输出≡`h_prev` 逐位；=0.0 → 有效行≡`th`、零垫行≡`h_prev`（兜底仍生效） |
| T1.3 | 零垫兜底 | S=8, k=3，`th` 尾 2 行置零 | 尾 2 行输出==`h_prev` 对应行；全程无 NaN |
| T1.4 | 梯度双通 | mixed 输出对 `h_prev`/`th` 求 autograd.grad | grad(h_prev)=keep 掩码；grad(th)=¬keep∩有效行（对齐 modelopt 自测的 grad-preserved 模式） |
| T1.5 | 调度精确 | `_hsm_p_own(k)`，k=1..5，三调度 | unif=[—,1/2,2/3,3/4,4/5]；esr=[—,1/2,2/3,11/15,103/135]；const=P_OWN×5。**Fraction 精确断言；实现必须预排常数或整数运算，禁浮点连乘漂移** |
| T1.6 | 统计频率 | `p_newest=0.75`，S=65536×20 批 | 自产比例 0.75±0.01（二项 σ≈0.0017，>6σ 余量） |
| T1.7 | 可复现 | 同种子两次调用 | 掩码逐位相同（manual_seed 重置法） |
| T1.8 | 旋钮解析 | 三旋钮各合法/非法值 | 默认 (HSM=0, unif, 1.0)；非法 SCHED 与越界 P_OWN 直接抛 ValueError（不回退、不告警）；HSM=0 时不触其他旋钮 |
| T1.9 | 尾区免疫（T2.5 下沉单元级） | `mix_hop_input`，{unif, esr, const 0.0/0.3}×k∈{2,3,5}，S=128 随机张量 | th 零垫尾（**末** k−1 行，目标 t+k−1 越界者）经上游 invalid-row 守卫回退 own：`h_in[-(k-1):]` == `h_prev` 对应行；输出全程无零行泄漏（.83 容器实测 9/9 ALL-PASS） |
| T1.10 | RNG 流注册回退 | `register_hsm_rng_tracker`（无 tracker/未初始化环境） | 返回 False（幂等无操作）、`_HSM_RNG_READY` 保持 False、包装器仍走 vendored 默认流正常混合——CPU/pytest 零回归；注册成功路径由 .83 T2 harness 断言（.83 容器实测 10/10 ALL-PASS，2026-12-01 PM） |

### T2 集成零点门（判据终态 = .92 生产烟测；2026-12-01 已在 .83 die8-15/TP=8 先行执行代码级验证，实录 §13.1）

| # | 用例 | 操作 | 期望 | .83 执行（2026-12-01） |
|---|---|---|---|---|
| T2.1 | 零点门 1 | HSM=0，同窗跑 `_chain_ce_loss` | 与 tag `v106-attempt4-running` 逐位一致（结构保证 + 实测） | **PASS**：4 层随机初始化迷你模型上 tag↔v11a 逐位同（代码等价）；attempt4 真实轨迹对拍待 .92 |
| T2.2 | 零点门 2 | HSM=1, SCHED=const, P_OWN=1.0 | **短路直返 `h_prev`**（§4b）→ 图结构全同：loss/ce/acc/tv 逐位复现 attempt4，内存零增量 | **PASS**：与 HSM=0 逐位同（含 ag）+ `hsm=1.00×4` 短路自证；attempt4 数值复现待 .92 真实权重 |
| T2.3 | 零点门 3（真混烟测） | HSM=1, SCHED=unif, S=2048 小窗 | loss 有限、LoRA grad 有限非零、resv 预算内；各跳实测自产比例 ≈ (k−1)/k±0.03（记入日志） | **PASS**：loss 分化（**13.908** vs 基线 13.852——偏差④复跑值，掩码真出 mtp-hsm-rng 种子流；修复前 13.892 为环境流伪影，§13.2）、自产 0.50/0.65/0.75/0.80 守律；**LoRA grad 有限非零已验**（§13.3 迷你训练回路：每步全有限且非零、loss 13.908→2.98、optimizer 实动参数、hsm 逐步重抽）——.92 真实权重路径仍待 |
| T2.4 | TP 一致 | rank 间 loss 比对 | 逐位相同——专捕 npu_shim fork 路径失效模式；失败 → 报告 + 触发窗级硬币退化讨论，**不自动降级** | **PASS**：8-rank×4 跑 `rankuniform=1`（int64 位模式 allreduce）；16-rank 生产 parity 待 .92 |
| T2.5 | 尾行免疫 | 掩码目标贴窗尾的窗口 | 尾 k−1 行 d_k 无 NaN/Inf（零向量不进 mtp 的回归） | **单元级 PASS**（T1.9）；窗口级 d_k NaN/Inf 待 .92 |
| T2.6 | 重窗叠加 | 27166/107932/142799 路过 | resv ≤58G（§5 修正后预估 57.2G）；>58G 先报告 | 未执行——599G 真实 teacher 不入 .83，待 .92 |
| T2.7 | 负空间纯度 | HSM=1 下跑 v10_chain_diag / eval | 输出与 HSM=0 逐位一致（216-239/1005/1493 不进分支） | 未执行——待 .92（需 diag/eval 环境） |

### T3 仪表盘（随烟测）

| # | 用例 | 期望 |
|---|---|---|
| T3.1 | a_greedy 正确性 | chunked 路径 vs 暴力全 softmax argmax 对照逐位相同（复用 test_v10_diag 的 chunked==dense 对拍模式） |
| T3.2 | 日志行 | `ag=` 五值可解析；`hsm=` 状态字段（sched 实名）在场——可复现性回溯 |

### T4 A/B 判据
见 §9（10 步桶 α 逐桶对照 / 深跳 α₃₋₅ 改善 / K̄ 终裁）——实验协议，不属测试代码。

## 13.1 T2 执行实录（2026-12-01，.83 die 8-15）

**机器轨迹**：§13 原案 T2 落 .92（cp500 后）→ 会话中用户先授 .84（开发/测试，.92 保持纯净）→ .84 的
`--device` die 子集模式撞 `dcmi -8020 "device is used"`（device_count=0；dmtp-train-build 持全 16 die
句柄的共存语境）→ 用户改令 **.83 die 8-15**（勘察：NPU0-3=dmtp-serve-p0d 的 VLLMWorker×8 各 52.7G，
NPU4-7 全空=我们所得；`glm-5.3-train` 泊 2 周提供本地房规范本）。

**rig 规格**（已入库 `deploy/smoke83/`，branch `v11a-hsm` @502a3cf）：
- 容器 `glm53-train-v83-smoke`：**privileged 房规**（照抄 .83 上跑了 2 周的 glm-5.3-train：[] devices + 标准
  Ascend 挂载）——非 dmtp 的 --device 子集式（.84 翻车模式）；
- die 限制：`ASCEND_RT_VISIBLE_DEVICES=8..15` **按 exec 注入**（T1 等 CPU 活免掩码）；实测
  device_count()=8 ✓；
- 镜像 `.92 权威 e19d5002c713` 经 .84 socket 直拷（24.1G；.83 原 snap=e25591f5 保留为 snap-83old，
  运行中的 glm-5.3-train 按 ID 持镜像不受影响）；
- 双树 md5 对账：tag `ca850085…`（v10_trainer）= .92 attempt4 运行态；v11a `7e6adbe8…`/`075c8f17…`
  （v10_trainer/v10_hsm）= 工作站分支态；
- `V10_VENDOR_DIR=/data/v83work/vendor_mini`（.92 vendor_bf16/config.json 拉取，5938B）。

**判决**（S=2048、4 层截断随机初始化、K=5、TV_W=0.9、TP=8（torchrun 8 进程）、inline teacher）：

| 门 | 判决 | 数值锚点 |
|---|---|---|
| T2.1 GATE-1 | **PASS** | tag vs v11a-HSM0：loss=`13.851648330688477`、ce/tv 五跳逐位同 |
| T2.2 GATE-2 | **PASS** | HSM0 vs const1.0 全同（含 ag 逐位）+ `hsm=1.00×4` 短路自证 |
| T2.3 | **PASS** | unif：loss=`13.892289161682129`≠基线；实测自产 `0.50/0.67/0.75/0.82` vs (k−1)/k（**首轮值；偏差④修复后 13.9077 / 0.50/0.65/0.75/0.80，见 §13.2**） |
| T2.4 | **PASS** | 4/4 `rankuniform=1`（int64 位模式 allreduce；混合激活下 8 rank 逐位同） |
| T2.5 | **PASS** | T1.9 单元级（§13 表尾行免疫下沉为 T1 断言；9/9 ALL-PASS） |
| T2.6 | 延后 | .92 cp500 后（599G teacher 不入 .83；§5 resv 预算仍待真模型验证） |

**三轮 postmortem**（三个运行问题的根因均在 harness/驱动/测试初始化侧，分支核心逻辑零改；另有**独立提交 `d562ba4`** = 仪表盘观测探针步长自适应——固定 stride 16 在 S=2048 仅采 128 行（σ≈0.044）对 ±0.03 判据过紧，改为 ~4k 样本目标（S=2048 stride 1 / S=131072 stride 32）——非 postmortem 根因，属判据精度修正）：
1. r1 `V10_VENDOR_DIR` 默认路径 .83 不存在 → vendor_mini；
2. r2 **零 γ 初始化**：1-D 参数全清零使 teacher 输出≡0 → th 全零行触发上游 invalid-row 守卫 →
   全行强制 own → mix no-op（obs=1.00、loss≡基线、五跳 ce 逐位同的假象）。修正：norm scale 初始化为
   1。`probe_rng_83.py` 隔离复现证明 mix+fork 本体健康（fork 内 rand mean=0.50；k=2 obs 0.4766、
   k=3 obs 0.5977）——但"fork 切流"彼时未验证；**§13.2 后证 npu_shim 下 fork 实为空操作（抽签=环境流推进），偏差④已修复**；
3. r3 HCCL allreduce 无 fp64 → int64 位模式（正 double 位序=数值序，min==max==self 即逐位判）；
   并发打印混杂日志行 → rank-0-only、barrier 后单行 `T2RESULT`。

**遗留**：T2.7（负空间纯度）与 T3.1（a_greedy chunked vs dense 对拍）随 .92 落地补跑——前者需
v10_chain_diag/eval 环境，后者在 S=2048/n≈32 时分块平凡成立、真分辨率在 128k。

## 13.2 RNG 流审计与偏差④（2026-12-01 PM，社区对源复核触发）

用户指令"看看现在的实现里有没有与社区不匹配的地方"触发的逐偏差对源审计，发现并修复两层：

**第一层（调用侧）**：`mix_hop_input` 漏传 `rng_tracker_name`，抽签走 vendored 默认 DP 流；
mcore 主循环 :2988 显式传专用流（:86-104 注册，seed = initial_seed+2^40+dp_rank，每
distinct-data rank 一条、可 checkpoint、TP/CP 共享）。修复 = `register_hsm_rng_tracker()`
原样移植 + trainer :748-754 / harness manual_seed 旁注册（HSM=1 时 harness 硬 assert，
不静默回退）+ 包装器注册后优先传名。

**第二层（平台，第一层修复暴露）**：修复后 t23_unif loss **逐位不变**（13.892289161682129）
——专用流种子与 DP 种子必然不同，若 fork 真切流掩码必变。探针定位（`probe_rng_streams_83.py`，
.83 单卡六判据）：**npu_shim 下 mcore `fork()` 是空操作**——所有流内抽签实为环境流顺序推进
（fork 抽签 == 环境流续段，a==amb2b 逐位铁证；a≠dp_ref、b≠hsm_ref、环境态不恢复）。
`tracker.add()` 存储的倒是真实分种子状态（shim 补丁过的 `torch.cuda.get_rng_state/manual_seed`，
但 `add()` 的恢复步骤走同样空操作的 `_set_cuda_rng_state`，留副作用——被 harness :98 的
`torch.manual_seed(1235)` 重播种抹掉，故此前所有运行仍逐位确定）。原语探针
（`probe_rng_primitive_83.py`）：`torch.npu.set_rng_state` 精确恢复序列（s2==s3 逐位）。

**修复（偏差④，`3568199`）**：`_npu_tracker_fork` = fork() 原语义直驱 `torch.npu set/get_rng_state`
（切换→抽签→回写推进态→恢复环境态）；`_hsm_rng_context(name)` 统一解析（tracker 未初始化→
nullcontext 同上游；NPU→直驱；其余 mcore 宿主→上游 fork() 原样；未知流名 raise 同上游）。
出厂路径探针（`probe_rng_shipped_83.py`）五项全真：流装载（a==hsm1）/ 推进不重置（c==hsm2）/
DP 回退可用（b==dp1）/ 环境恢复（amb2==amb2b）/ 流隔离（a≠b）。

**修复后全门复跑（同 rig 同参数）**：T1 10/10（T1.10 新增：注册回退语义）；GATE-1/GATE-2
t2_rediff 正式判决 PASS（tag/v11a-HSM0/const1.0 三者 loss 逐位 13.851648330688477）；
**t23_unif loss 变为 13.907706260681152**（掩码真正来自 mtp-hsm-rng 种子流——与修复前
13.892289161682129 的差异即环境流伪影的实证），自产 0.50/0.65/0.75/0.80 守 (k−1)/k±0.03，
rankuniform 4/4。驱动器 `run_t2_gates.sh` 内置 strip 补剥 `tree=`（与 t2_rediff 对齐，
消除假 FAIL-DIFF 打印；正式判决以 t2_rediff 为准）。

**对 attempt4（在跑）的影响评估**：v10 树内 `fork()` 消费者仅 v10_hsm（grep 实证）；attempt4
tag 无 HSM 代码、模型 dropout=0——运行中的训练零影响。shim 级修复（让 mcore 原生 fork 在
NPU 全局生效）留待 cp500 后统一评估，不在本分支范围。

**代码复审补强（`f8cbd1d`，2026-12-01 用户复审触发）**：`_npu_tracker_fork` 原用无 device 参数的
`torch.npu.get/set_rng_state`（作用于 current_device），而抽签 `torch.rand(device=...)` 指定设备——
单卡/rank 下恰好一致（探针实证），但属隐式不变量，一旦违反即重演 fork 空操作。修复 = device
线程穿透（`_mix → _hsm_rng_context → _npu_tracker_fork`），get/set_rng_state 全 device 限定
（`probe_rng_device_83.py`：device 限定恢复逐位正确 a2==a3）。复跑 t23 loss 逐位不变
（13.907706260681152）、GATE-1/2 PASS、rankuniform 4/4——对本配置是严格 no-op，仅消除隐患。

## 13.3 迷你训练回路验证（2026-12-01 PM，.83，"是否可训练"触发，`b8d439e`）

`deploy/smoke83/test_v11_train_83.py`：生产训练面完整回路——`_chain_ce_loss` + backward +
AdamW + `GLM53_V10_MTP_LORA=1`（build_trainable → apply_lora(mtp, scope="mtp")：12 个 lora
张量 / 6 注入点 / 其余 1272 张量冻结）+ `model.train()` + HSM=1 unif + TV_W=0.9，TP=8
die8-15，S=2048 固定批（过拟合信号），15 步。

- **第 1 步 loss = `13.907706260681152`**——与 T2.3 门锚点逐位一致（同批同种子同环境；
  train() vs 门 harness 的 eval() 同值 ⇒ dropout=0，模式无关）；
- **TRAIN-VERDICT PASS**：每步 loss 有限、LoRA grad 全有限且非零（gradmass 0.58~1.2e3）、
  hsm 四值守 (k−1)/k±0.05 且**逐步变化**（`_LAST_OWN` 每步重置 + mtp-hsm-rng 流推进、无
  陈旧统计）、8 rank loss 逐位一致（int64 位型 allreduce）、resv 漂移 +1.0G、
  param_move=1.06e4（optimizer 实动 LoRA 权重）；
- 固定批 loss 13.908→2.98（step 5-9 谷值；step 10+ 在 lr=5e-3 下过拟合振荡回 ~4.3，有限
  稳定，属 32 行可训练集 + 高 lr 的正常行为——生产 `MTP_LORA_LR=1e-4`）；
- **能力边界结论**：.83 **可跑训练回路级验证**（本节 + T1/T2 全绿）；**不可跑真实 A/B**——
  cephfs 上权重/hqueue 虽可及（`/mnt/cephfs/weight/GLM-5.3-Flash-bf16`、`v104_hqueue` 1008
  文件），但 ~590G bf16 需 TP16（TP8 ≈ 74G/die > 64G/die），.83 仅 8 空闲 die（die0-7 为
  vLLM serve 占用）。真实 arm 留 .92（cp500 → K̄ → 用户裁决后启动）。
