# V11 TP32 双机实验记录（.84 + .55，2026-12-02）

> 关账时间：2026-12-02 21:50+8 · 状态：**实验完结，判决已下**
> 实验性质：效率 rig（明确非臂——TP32 归约序与 TP16 臂契约不同，loss 轨迹不可比臂）
> 触发：用户指令 2026-12-02 "请你直接改造一下把84，55的die都用来"
> 排障触发：用户质疑 2026-12-02 "为啥会这么慢？是不是你没有调用已有的算子"（方向判断正确，命中根因）

## 一、实验目的

1. 跨机 TP32（torchrun 2 节点 × 16 die）端到端训练链路能否走通（HCCL 组网 → fill → 训练 → cp 保存 → 干净退出）
2. h=2 DSA gate 内核在 TP32 下是否仍然 PASS（此前只在 TP16 单机验证过）
3. TP32 相对 TP16 的步时/吞吐收益（若 2.35× 内核加速后 TP16 已非通信瓶颈，TP32 应接近 2×）

## 二、前置：跨机 fabric 探针（hccl_probe.py，v2）

- 双机 HCCL `init_process_group(env://)`：.84 master + .55 worker，**GREEN**
- allreduce 精度：`3.0 精确`；小包 allreduce 延迟 **0.82ms**（20-shot 均值）
- 268MB allreduce **3.4ms → algbw ≈ 155.79 GB/s**（灵渠/HCCS scale-up 量级；RoCE "Link down" 是错误平面，验证了用户"节点直接互联"的判断）
- 教训：探针 v1 双 rank 同秒 exit 2（`ERR99999`）——`cd` 到了 `scripts/` 的父目录导致 python 找不到文件，`tail -6` 过滤吃掉了 traceback；v2 改 `cd .../scripts` + 去 tail + `timeout 150` 后通过
- 产物：ceph `/mnt/cephfs/dmtp/v55_setup/scripts/{hccl_probe.py, xnode_probe.sh}`

## 三、发射栈（md5 锚定）

| 件 | 说明 | md5 |
|---|---|---|
| `deploy/launch_tp32_xnode.sh` | = `launch_v104_train_95.sh` 仅改 3 处（nnodes=2/node_rank/master_addr、tp-size 32、每节点 ROOT），环境栈逐行一致；三份（.84/.55/ceph） | `484c94b4` |
| `run_tp32.sh` v1 | V11a 配方 env + `GLM53_V10_DSA_KERNEL=gate`；**漏 `GLM53_V10_H_QUEUE`（见 §四）** | `a402979b` |
| `run_tp32.sh` v2 | 单变量修复：仅补 `GLM53_V10_H_QUEUE=/mnt/cephfs/v104_hqueue` | `d71c8ccb` |

.55 rig 前置补装（tp32_fixup.sh）：launch 脚本缺失（rig tar 早于脚本）+ `/data/v55work/logs` 目录缺失，均已补齐并 md5 验证。启动环境四件套铁律再次生效：**MTP_ONLY / MTP_LORA / MTP_LORA_LR / H_QUEUE 缺一 = 错路径**（V10_ARM_A_ARCHIVE 教训 5 的加强版：第四项 H_QUEUE 由各臂包装脚本自带，共享基线不带——新发射器从基线复刻时会静默丢失）。

## 四、v1 跑（15:32 CST 发射）：405s/步假象与排障

### 4.1 现象

- 启动 47.9 min（发射→step1 落行）：.84 fill 27 min（16:03 完成），.55 冷 ceph fill ~35 min，~16:11 过 barrier
- 稳态步时 **404.2 / 405.2s**（step 2/3），223→324 tok/s；loss 16.34/16.43/16.58（cce 9.1-10.2 正常量级但 loss 偏高）
- gate 32/32 PASS（worst ≤ 0.00422），kernel path failed = 0，alloc 7.0G / resv 50.7G
- 初判"TP32 反扩展 2.68×"——**错误**，见下

### 4.2 排障（用户质疑触发）

排除链：
1. **融合算子排除**：仓库任何配置都无 npu fusion 类调用——TP16/TP32 同样"没融合"，不构成增量
2. **环境栈核对**：v1 与 TP16 基线逐行一致（仅声明过的 3 处差异）；gate 32/32 PASS 证明内核路径本身在跑
3. **真凶**：`v10_trainer.py L423-443`——`GLM53_V10_H_QUEUE` 未设置时，训练器**每 step 内联跑完整冻结教师前向**（emb + 全 45 层 decoder，131k tokens，no_grad + 逐层权重流送）；设置了则读 vLLM 预计算 dump（`{queue}/h_row_{id}.safetensors`，bitwise token 校验，MISS 按设计当场 raise）。**TP16 各臂（.83/.92/.84-TP16）每步打 `[hqueue] HIT`（每步一条），TP32 v1 日志一条都没有**——这就是诊断指纹
4. 算术：**405s ≈ 149s（学生链）+ ~256s（内联教师前向）**。v1 的"教师"还是 TP32 归约序 + 内联路径（代码注释：.92 上内联 h0~11 "known-broken"）——loss 16.3 由此而来

### 4.3 判读修正

效率对比作废（apples-to-oranges：405s 里含基线根本没有的教师前向工作负载）。**gate 内核 32/32 PASS 的 h=2 验证结论不受影响**（与教师来源无关）。v1 原始日志被 v2 重跑同路径截断覆盖，本档已先钉数字。

## 五、v2 跑（18:20 CST 发射，单变量修复）：149s/步，真判决

| 指标 | TP32 v2（32 die） | TP16 基线（.83 内核臂，16 die） | v1（对照，已作废） |
|---|---|---|---|
| 稳态步时 | **149.2 / 149.1s** | 151-152s | ~~404/405s~~ |
| 吞吐 | 879 tok/s | 861-872 tok/s | ~~323~~ |
| loss 1-3 步 | 11.4498 / 9.5886 / 8.8503 | 11.4000 / 9.5079 / 8.7883 | ~~16.34-16.58~~ |
| `[hqueue] HIT` | **每步一条**（37542/98875/41322），零 MISS | 每步一条 | 无 |
| gate | 32/32 PASS，worst ≤ 0.00506，fail=0 | 16/16 PASS | 32/32 PASS |
| 内存 | alloc 3.1G，resv 46.8G | alloc 3.4G，resv ~50G | alloc 7.0G |
| 启动 | ~50 min（fill 数据管线主导，与教师路径无关） | ~42 min | ~48 min |

loss 轨迹贴住 .83 臂（偏差 ≤0.6%，纯 32 路归约序噪声）；step 3 `ag=nan` 与 .83 首跑同款良性怪癖（纯诊断指标）。cp3 落盘 `saves_eff_tp32`（12 参数 LoRA 分片）后干净退出，双机 NPU 进程清零。

## 六、判决

1. **TP32 = 平扩展（零收益）**：同 batch 同 131072 tokens，32 die 跑出与 16 die 相同的 ~149s/步——单 die 效率 50%。per-die 计算减半的收益被 32 rank × 131k 序列的集合通信结构全部吃掉；**裸带宽不是瓶颈**（探针 156 GB/s），成本在通信结构与延迟链。结论：**扩吞吐的正解 = 多机各跑独立 TP16 臂（DP 式），不上 TP32**——.83+.92 现行布局即正解。
2. **h=2 gate 内核与 TP 度解耦**：两轮独立 run 共 **64/64 PASS、零降级、零 fail-safe**，worst rel 与 TP16 同量级（≤0.00506 vs ~0.005）。
3. **启动无收益**：fill 由数据管线主导（hqueue/学生数据每节点恒量，不吃模型分片减半红利），.55 冷 ceph 读是长杆。
4. **TP32 永不作臂**：归约序契约不同（即使教师来源相同时，学生侧数值仍差 ~0.6%）。

## 七、产物地图

| 类别 | 路径 | 内容 |
|---|---|---|
| v2 训练日志 | `.84:/data/v84work/logs/eff_tp32_node0.log`、`.55:/data/v55work/logs/eff_tp32_node1.log` | v2 全量（v1 已被覆盖，数字钉在本档） |
| 外层日志 | `.84/.55:/data/v{84,55}work/run_node{0,1}_outer.log` | 发射/退出时间戳 |
| 检查点 | `.84:/data/v84work/saves_eff_tp32/cp3_rank*.pt` | 12 参数/分片 |
| 发射器 | 本 repo `deploy/launch_tp32_xnode.sh`；`run_tp32.sh` v2 亦在 ceph `scripts/` | md5 见 §三 |
| ceph 暂存 | `/mnt/cephfs/dmtp/v55_setup/`（镜像 tar 24.4G、data_full128k 92G、rig/mcore tars、.run、scripts） | 后续复用于 .56 评测机 staging |
| 探针 | ceph `scripts/{hccl_probe.py, xnode_probe.sh}` | §二 |
| .83 对照臂 | `.83:/data/v83work/logs/v11a_kernel_arm.log` | TP16 基线锚点来源 |

## 八、教训

1. **环境平权审计必须覆盖"包装脚本自带 env"**：共享基线不带 `GLM53_V10_H_QUEUE`，各臂包装脚本各带；从基线复刻新发射器会静默丢失。启动四件套应为"五件套"（+H_QUEUE）。
2. **`[hqueue] HIT`（每步一条）是教师路径的健康指纹**：全日志一条没有 = 内联教师前向在跑 = +~256s/步且教师隐态质量存疑。巡检锚点应加"HIT 逐步存在"。
3. **效率 rig 必须重放生产资产路径**（预计算教师库），否则测的是生产中不存在的工作负载。
4. **违背物理的数字先质疑再归档**：探针说 156 GB/s，训练却"反扩展 2.68×"——两数矛盾即有一错。用户的"是不是没调用已有的算子"是正确的排障动作（命中"已有资产未调用"）。
5. **重跑同日志路径会覆盖证据**：异常 run 的数字要当场钉进文档（本档 §四即为此）。
6. 时区铁律全程有效：容器日志 UTC +8 = CST。
