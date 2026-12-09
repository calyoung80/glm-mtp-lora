# 版本谱系统一归档（V1 → V11a）

> 建立：2026-12-01。目的：把散落在 V5 手册 / RFC / V8 铁律 / V10 任务单 / git 65 提交 /
> 前史目录中的版本号线索**一次性考证归档**，回答"V1-V10 分别指代什么"。
> 事实全部来自本工作区可查证文档（来源见附录 A）；不可考证处显式标注。
> 维护规则：新版本立项时在本表追加一行，禁止编号重授不声明（先例见 V11）。

---

## 0. 一图流

```
GLM-5.3 (W4A8, 78层, MTP5)          GLM-5.3-Flash (45层, w8a8-spec, MTP)
────────────────────────────        ─────────────────────────────────
V1  h0递归+纯CE                      chenhao 10机原生MTP5线（对方团队）
V2  +MTP-LoRA(10x lr)                     │ 11-21/22 我方4机复刻验证
V3  +ACC对齐+freeze@50                    ▼
V4  LF-native双路径 → DROP          V10  体外栈(主干LoRA+MTP全参, 双CE)
V5  契约C链式+ACC margin            V10.1 首轮serving集成(serve_v101_cp100)
V5.2 +二值自喂(后证伪)              V10.2 入库种子(mtp_git导入, v8内联)
V5.3 contract_c+0.3CE+0.7KL         V10.3 冻结面+全词表KL臂 → B1 serving塌陷
V5.4a 配方定型(KL/agree/margin)     V10.4 h-dump教师管线+128k全长窗+TV旋钮
V6  LF-pipe尝试(V6.1/V6.2)          V10.5 MTP-LoRA-only + TV蒸馏(attempt4配方)
V7.0 判决训练(step100+亡)           V10.6 attempt4运行层(chunked重算/SHARD/CPU_OPT)
V8  mcore 0.18.2迁移+SlimW4A8       V11(重授) 多深度链式蒸馏(链几何, 已落attempt4)
V9  编号空缺(全库零提及)            V11a HSM 隐状态混合(本分支 v11a-hsm, A/B之B臂)
```

**回答"是不是从 GLM-5.3-Flash 来的"**：版本号是**本项目自己的迭代账本**，
不是 GLM-5.3-Flash 发布物自带的任何编号。且谱系前段（V1-V8）的目标模型是
**大 GLM-5.3（W4A8，78 层）**；GLM-5.3-Flash（45 层，w8a8-spec）是 2026-11-21/22
原生 MTP5 四机复刻之后才成为目标——**V10 起的全部版本都是 Flash 线**。

---

## 1. 第一代（GLM-5.3 W4A8 · mtp_git · .46/.52 机器 · ≤2026-11-16）

目标：提升 GLM-5.3 **W4A8** 的 MTP=5 投机解码接受率（draft 头 + base-LoRA 联合微调）。
权威指标 = vllm 引擎实测 tok/step（EAL = tok/step + 1）。基线锚点：vendor 同机
2.482（48p 训练域）/ 2.887（200p 通用域）。原仓：`/mnt/share_space/l00840580/mtp_git`
（.46，CodeHub 已推送；**当前从 devserver 不可达**，深挖需现场）。

| 版本 | 几何/改动 | 目标函数 | 关键结果 |
|---|---|---|---|
| V1 | h0-direct 递归 | 纯 CE | cp300 峰值 2.085；cp120 1.849 |
| V2 | 同 V1 + MTP-LoRA（10× lr） | 纯 CE | cp240 峰值 2.134；bf16o FLOAT 臂反而更差（1.880@cp120）→ int8 地板非瓶颈 |
| V3 | + ACC(d4/d5 加权) 对齐 + freeze@50 + int8/FLOAT 探针 | + ACC | 探针运行于 .52（CP30-150）；V3-A=ACC 旋钮、V3-F=冻结 |
| V4 | MTP-only LF-native / 自研双路径 | — | **DROP（2026-11-13）**：LF-native 双机 loss=203 未根因（OPEN-5 遗留） |
| **V5**（原编号 V4 重编） | **契约 C：serving_chain 链式为目标态**（interim 局部链） | CE + ACC margin(0.1/0.5/1,1,1,2,2) | cp120 2.044、cp150 2.033；斜率≈V1/V2 的 2×；d2/d3 全配方史高 |
| V5.2 | + 二值自喂 | 同上 | step~53/300；自喂冲击后恢复（5.0→4.4）；**后被证伪**（V7.0 判决 env 注记 falsified） |
| V5.3 | contract_c 精确几何 | 0.3CE+0.7KL 蒸馏 + scheduled-sampling ramp(20→100) | 启动包 launch_v53_46.sh |
| V5.4a | — | **KL/agree/margin + 深度展开（配方定型）** | 被 V7.0 判决与 V10.3 直接继承 |

第一代五大科学结论（决策事实基础）：①几何错配（interim 128-token 局部链 vs vllm
全 prompt KV）；②**曝光偏移是引擎缺口主体**（训练喂 gold、serving 喂自己——
teacher-forced 一致率 d2-d5 大胜 vendor 而引擎却输）；③vendor 头是单步预训练头
（d4/d5 结构性天花板）；④vendor 一致率锚点 d1 78.6%；⑤交付形态排除
（int8 requant 审计通过、bf16o FLOAT 证伪）。

M 系里程碑（RFC-20261113-001 计划门，非训练版本）：M2=V3 读数；M3=分组 MoE 接线；
M4=V5 探针 150 步双臂（几何默认切换门）；M5=几何默认切换+全量决策；
M6=serving 抽测解释（文档风格，后被 V10_OVERVIEW 沿用）。

## 2. 第二代（W4A8 · 判决与 mcore 迁移 · ≤11-2x）

| 版本 | 内容 | 结果 |
|---|---|---|
| V6.1/V6.2 | LF-pipe 尝试（modeling_glm53_w4a8_pipe_mtp.py + test_v61_contract_kl.py，工作树未提交）；V6.2 陷阱#8：LF fork 不识别 group_by_length | 留档于 V10_TASKLIST；教训进 V10_LF_GAP_ANALYSIS |
| V7.0 | **判决训练**（branch-1，launch_v70_38.sh）：CE + 2.33·KL + 0.5·agree + 0.3·margin | step 100+ 后死亡（CP50/CP100 已存）；教训：megatron-bridge 无 glm_moe_dsa（否决）、mindSpeed 版本错配、**SiLU≠GELU（parity 第一根因）**、venv PATH 前置、根因断言纪律 |
| V8 | **mcore 0.18.2 迁移线**：SlimW4A8Linear（v8_slim.py，packed int8 驻留+按用解包+LoRA，bf16-native 逐位一致）；v8_data/v8_ce_margin/v8_recipe/v8_mtp；dropout×TP 限制裁决（对照跑 dropout=0） | V8_IRON_RULES 固化（"永不进 V8 依赖"清单）；训练级 TP16 三代实证之一（V7/V8/V10）；v8 模块后被 V10.2 逐字节内联 |
| **V9** | **编号空缺**——本地全部文档（13+ V10 文档、V5/V8/RFC、git 65 提交）零提及 | 若 mtp_git 原仓存在 V9 提案，需 .46 现场考古 |

## 3. 转向点：GLM-5.3-Flash 进入（2026-11-21/22）

- **chenhao 团队 10 机线**：GLM-5.3-Flash 原生 MTP5 训练全链路（参考实现，
  存档于 `chenhao_train_code/`（core.py/entry_8n.py/glm5_native.py）与
  `chenhao_launch_scripts/`）。
- **我方 4 机复刻**（`glm-5.3-flash-mtp/`，65/85 教师 + 89/93 训练，world 32=CP8×DP4）：
  验证成功——step-1 对齐 10n 锚点（5 个 MTP accuracy 全部 ±0.01）、10 步 mtp5/ce
  −38%、checkpoint-1 86GB；19 分钟后因 node 65 被外部项目 docker kill 中断（非训练故障）。
  `extract_native.py` 从 **w8a8-spec** 提取原生 MTP 层（layers.45）——Flash 权重
  首次进入我方训练线。
- 集群侧原始资产：`/mnt/cephfs/hw/zhujieming/flash_mtp/`（staging + runs + checkpoint-1）。

## 4. 第三代（GLM-5.3-Flash w8a8-spec · 本仓库 glm-mtp-lora · .34/.40→.95/.96→.92/.83）

| 版本 | 日期 | 内容 | 结果 |
|---|---|---|---|
| V10 | 11-19/20 立 | **体外训练栈**：v10_trainer.py 单文件闭环——主干 LoRA + MTP 全参，main CE + draft CE 双项联合；cmb_eagle_30k；.40 16 卡 | CP50 评测 main CE 0.89→0.53、argmax-agree 0.755→0.896（+14 点）；1000 步长跑 agree 0.9141@600 |
| V10.1 | ~11-2x | 首轮 serving 集成（serve_v101_cp100；822284a 曾把 yaml 指向 /root/serve_v101_cp100） | serving 抽测链路打通 |
| V10.2 | 入库种子（791b043） | **本仓库起点**：13 个 V10 文档从 mtp_git 原样导入；v8_data/v8_ce_margin 逐字节内联为 v10_data/v10_ce_margin；自包含 + deps.json 基线 | README 版本脉络建立 |
| V10.3 | 11-24 | 冻结面臂（router+norms 冻、eh_proj 可训）+ 全词表 chunked KL 单变量（CE+KL0.8+agree0.2，弃 margin/draft-CE）；launch_v103；On-policy 转段 | **B1（on-policy 500 步）→ serving 塌陷 K̄1.56-1.65**（11-24/25 触发事件）：深度1-only 目标摧毁自链 + stale-policy 双根因 |
| V10.4 | 11-2x | **h-dump 教师管线**（vllm serve extract_hidden_states → cephfs hqueue）+ 128k 全长窗（用户指令）+ TV 旋钮 + launch_v104_train_95 + 七炸七修内存工程（HC/KDA/STREAM/IDX/ATTN/MOE 分块、层 seq-first、教师流式/卸载） | 131k 全长训练可行（~56G<61.27G/卡）；run-17/18 长跑 |
| V10.5 | 11-26（RFC-20261126-001） | **MTP-LoRA 适配器-only**（主干+MTP 底座全冻；B 零初始化 ⇒ step0=vendor 位精确；6 LoRA 目标）；TV 蒸馏 | arm A cp100 K̄ 3.866（劣化→停）；共享专家 LoRA 零梯度悬案（cp10/cp20 审计，B 精确 0） |
| V10.6 | 11-2x | **attempt4 的运行代码层**：chunked CE/TV 行重算（OOM 修复）、SHARD_OPT（ZeRO-1 式优化器分片，省 5.3G/卡）、CPU_OPT（host 驻留 master+动量）、grouped-mm（npu_grouped_matmul 自定义 bwd，5.4×）、DSA gather 57× | attempt4（TV_W=9.0 臂）在其上稳定运行 |
| V11（重授） | 11-25 立项 | **多深度链式蒸馏**：深度1 保 V10.3 配方，深度2-5 逐深度 detach 条件于自链 h_prev=d_{k-1}，GLM53_V11_DEPTH_W=1,0.75,0.5,0.35 | 链几何已落进 attempt4 的每深度 cce/tv 损失；**旧 V11（W8A8 QLoRA MTP 线，launch_v11_train_40.sh）作废**——编号重授有声明先例 |
| **V11a** | 12-01（本分支 v11a-hsm） | **HSM 隐状态混合**：MTP 每跳输入逐位置在 {自产链态, 教师对齐态 dec[t+k-1]} 伯努利采样，p_own unif=(k-1)/k，专用 RNG 流 'mtp-hsm-rng'，链传播/serving/诊断全部不动 | T1 10/10 + T2 全绿 + TRAIN-VERDICT PASS；= A/B 之 B 臂（attempt4 = A 臂），pilot 于 .83 十六卡运行中 |

## 5. 机器演进

| 机器 | 角色 | 时代 |
|---|---|---|
| .46 (A3-syn-36) | 16 卡训练 | V5 系列 |
| .52 | 探针 | V3 读数 |
| .34 / .40 | 16 卡训练 | V10.0-V10.3 |
| .95 / .96 | 训练+探针 | V10.4-V10.5（backups/m95+m96_20261127 留档） |
| .92 | v104 容器（attempt4 在跑） | V10.6/V11 链几何 |
| .83 | V11a T2 rig + 十六卡 pilot | V11a |

## 附录 A：来源清单

- `docs/V5_TRAINING_PLAYBOOK.md` §1 轨道账本（V1/V2/V5/V5.2/V5.3 + 五大结论 + mtp_git 位置）
- `docs/RFC-20261113-001.md`（V1-V5 对照表 §87-94、V4 DROP、ADR-1/ADR-11、M 系列、V3_HANDOFF/伴侣文档）
- `docs/V8_IRON_RULES.md`（V7 教训条款、SlimW4A8Linear、V8 定位）
- `docs/V8_RECIPE_LOSS_ANALYSIS.md`（V7.0 判决 env、self-feed 证伪注记）
- `docs/V10_TASKLIST.md`（V6.1 未提交改动、V7.0 判决训练状态）
- `docs/V10_LF_GAP_ANALYSIS.md`（V7/V8/V10 三代 TP16 实证、V6.2 陷阱#8）
- `docs/V10_OVERVIEW.md`（V10 原理与状态、V5.4a 待迁移、M6 风格）
- `docs/V10.4_PLAN.md / V10.4_OPTIMIZATION_SUMMARY.md`（七炸七修）
- `docs/RFC-20261126-001-MTP-LORA-FRAMEWORK-SURVEY.md`（V10.4/V10.5 旋钮语义）
- `docs/V11_PLAN.md`（V11 编号重授声明、B1 塌陷根因、多深度设计）
- `docs/V11_HSM_DESIGN.md`（V11a HSM 设计）
- `glm-5.3-flash-mtp/README.md`（4 机复刻全档案）+ `chenhao_train_code/` + `chenhao_launch_scripts/`
- 本仓库 git log（65 提交，791b043 起入库）
- `backups/README_20261127.md`（m95/m96 留档）

## 附录 B：不可考证项（显式留白）

1. **V9**：全库零提及。候选解释：编号空缺，或存在于 mtp_git 原仓（.46 不可达待现场）。
2. V10.1 的完整档案：仅 serve_v101_cp100 间接引用（weight2 路径已失效）。
3. chenhao 10 机线的内部版本史：属对方团队，我方仅存复刻对照（04_代码对比 136/138 一致）。
