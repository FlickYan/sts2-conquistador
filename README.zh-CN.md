<div align="center">

# sts2-conquistador

**《杀戮尖塔 2》严格 No-SL 爬塔 AI 训练体系 & 纯 C# 游戏内置辅助 Mod**

[![Language: English](https://img.shields.io/badge/Language-English-blue.svg)](./README.md)
[![语言: 简体中文](https://img.shields.io/badge/%E8%AF%AD%E8%A8%80-%E7%AE%80%E4%BD%93%E4%B8%AD%E6%96%87-red.svg)](./README.zh-CN.md)
[![STS2 版本](https://img.shields.io/badge/STS2-v0.114.0%2B-brightgreen.svg)](#)
[![Mod 版本](https://img.shields.io/badge/Mod-v0.5.0-orange.svg)](#游戏内置辅助-mod-功能介绍sts2assistantmod-v050)
[![最强权重](https://img.shields.io/badge/%E6%9C%80%E5%BC%BA%E6%9D%83%E9%87%8D-v8.00%20(16.67%25%20A0胜率%20%7C%2068.7%25进三幕)-gold.svg)](#模型各版本演进与实测战绩严格-no-sl)
[![模型架构](https://img.shields.io/badge/%E6%9E%B6%E6%9E%84-7.58M%20%E8%A7%A3%E8%80%A6%20Transformer%20(FP16)-purple.svg)](#brain-v7--v8-核心架构与极致性能工程)
[![.NET 9](https://img.shields.io/badge/.NET-9.0-512BD4.svg)](#快速开始)

</div>

---

## Steam 创意工坊

> **Steam 创意工坊 Mod 主页**：*即将发布（占位）* — `[Steam 创意工坊链接待发布后补充]`
>
> 正式上架后可直接前往 Steam 创意工坊一键订阅安装；开发测试阶段可使用 `python3 scripts/deploy_mod.py` 一键构建并部署到本地 Steam 目录（支持 macOS / Windows 即插即用）。

---

## 游戏内置辅助 Mod 功能介绍（`Sts2AssistantMod v0.5.0`）

基于 **Godot 4.5 / C# .NET 9** 原生开发的轻量可拖动/可折叠悬浮面板（宽度仅 `296px`，不挡遗物/Buff/目标框），基于对 `sts2.dll` 的全量源码审计（**101 位先古之民、62 个事件与 7 条跨事件链、316 件遗物、720 张卡牌、321 种能力**）打造，接入 **21+ 处反射校验通过的 Harmony UI 钩子**：

- **纯 C# 零依赖解耦 Entity Transformer 引擎（`EntityPolicyEngine` + `PolicyLiveEncoder`）**
  - 游戏内直接运行完整的 **758 万参数战斗-宏观解耦神经网络**（`S2V4 v2 FP16` 格式，`policy.sts2w` 约 `15.3 MB`），内置 `System.Numerics.Vector<float>` SIMD 加速——**无需安装 Python**，与 PyTorch 数值精度误差 FP16 约 `0.0007`（FP32 `1e-6`），推理延迟 `5–21 ms`，全程严格只读（绝不修改游戏内实时状态）。
  - 在 `PolicyLiveEncoder.cs` 中 1:1 复现 Brain v8 公开战斗因果特征（回合末净掉血、斩杀/免死标记、清场比例），并向下兼容旧版 v4–v6 权重与内置解析评估器平滑回退。
- **醒目校准胜率 + 原生 JOJO 六维战力雷达图**
  - 实时显示校准预期通关率、`ΔWR` 变化与可自定义社区黑话评级（`configs/rating_labels.json`），一键展开/收起 **JOJO 风格双环六边形六维雷达图**（**爆发 / 清杂 / 防御 / 运转 / 成长 / Boss 对策**）。
- **双档辅助一键切换（`No-SL` / `SL`）**
  - **No-SL 公平档（默认，醒目红字）**：严格信息公平，绝不透视抽牌堆顺序、RNG、三幕隐藏第二 Boss 或未揭晓水晶球格，仅展示无序抽牌堆牌型统计（攻/技/能剩余张数）。
  - **SL 透视档（可选，琥珀色）**：展示抽牌堆顶接下来 5 张牌的真实顺序，便于练习算牌与复盘；一键热切换并持久化到 `settings.json`。
- **全游戏全场景决策覆盖与实战打磨**
  1. **先古之民、62 个事件与 7 条跨事件链**：覆盖全部 101 位先古赐福与 23 个高影响特殊事件（`滑溜独木桥` 精确反射读取将删卡牌、`遗物商人`/`老人兰维德` 蜡质与山寨假货套利、`审判` 直接致死陷阱红标、`打造时间` 按 Boss 缺口配词条、`蘑菇饥渴`、`无尽传送带`、`深渊浴场`、`落难瓦皮` 等）与具名诅咒分级。
  2. **战利品界面 & 玩具盒蜡质遗物 FIFO 拿取顺序**：自动识别 **玩具盒（ToyBox）多件蜡质遗物**并按 FIFO 融化规则排定领取顺序（拾起即生效遗物第 1 个拿当 0 损失融化炮灰，最强持久战力最后拿），同时执行大师领取顺序（**先遗物 → 后金币/药水 → 最后选牌**）。
  3. **12 大 Boss 针对性对策 + 全幕 DAG 动态路线规划**：打开地图（`NMapScreen.Open`）或离开房间自动触发，逐条列出各路线 **精英 / 火堆 / 问号 `?` 数量**，精准标出 **`藏宝图(SpoilsMap)` 坐标格**，联动 `微型帐篷`/`铲子`/`哑铃`/`白星`/`生效中巨口储蓄罐`/`羽翼之靴`。
  4. **商店 & 商人？？？（`NFakeMerchant`）防坑提醒**：全面评估买牌、遗物、药水与递增删牌经济；提示巨口储蓄罐防破功、三蛋/菲涅尔透镜/火龙果+幸运异鱼联动、严禁购买假异蛇/假地毯，以及在商人？？？处投掷污浊药水触发隐藏战。
  5. **火堆决策（全部 11 种 STS2 火堆选项）**：直接读取实时 `RestSiteRoom.Options`，识别 `微型帐篷` 全通吃、`南瓜灯`、`切肉刀`、`异鸟蛋`、`异鸟宝宝`、`铲子`、`哑铃`、`瓦皮`、`克隆` 与睡觉联动，同时输出睡觉 vs 锻造与 Top-3 升级排序。
  6. **全选牌/选遗物弹窗、切界面持久化与实时出牌建议**：完整覆盖所有选牌/牌包/遗物/牌组/手牌界面；修复切出设置/地图/切换 No-SL 后推荐消失问题；提供实时战斗出牌建议与弹窗防覆盖保护。
  7. **通关建筑师庆典面板 & 自动复盘日志**：通关后面对建筑师不再显示无意义选项推荐，自动切换为本局标准数据 + 原生游戏徽章统计 + 趣味通关贺词（含与 AI 一致率 `<30%` 仍通关的专属彩蛋吐槽），并自动导出结构化 Markdown 复盘至 `reviews/`。

---

## 模型各版本演进与实测战绩（严格 No-SL）

以下所有成绩均在**官方真实 `sts2.dll` 无头引擎 + 严格 No-SL 隔离（`allow_debug=False`、抽牌堆无序、禁止读档）**下测得，测试角色为 **铁甲战士（Ironclad · 标准模式）**：

- **留出集评测（Held-Out）**：固定未见过种子（`150–200` 局 A0 + `100–200` 局 A10）。
- **本地深度 X-Ray**：固定 `100` 局 A0 + `30` 局 A10（附火堆/商店/空过率/死因全量遥测）。

| 版本 (最佳轮次) | 核心架构 / 强化学习升级 | 留出集 A0 胜率 (胜场) | 留出集 A0 二幕 / 三幕 / 均层 | 留出集综合分 | A10 表现（100局留出 / 30局X-Ray） |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **`v4.1`** | 首个端到端统一 Entity Transformer PPO（225 万参数，旧血量塑形） | `0.00%` (0/200) | `27.5%` / `3.5%` / `18.57` | — | `二幕 8.0%` / `三幕 1.0%` / `均层 13.80` |
| **`v4.2`** | 干净长程奖励重构（`γ=0.999`，剥离短视血量塑形） | `0.00%` (0/200) | `60.0%` / `12.0%` / `24.24` | `234.48` | `二幕 26.0%` / `三幕 2.0%` / `均层 17.54` |
| **`v4.3`** | 非战斗本幕 Boss 预告 + 宏观动作解锁（删牌 / 锻造） | `0.50%` (1/200) | `62.5%` / `18.0%` / `24.59` | `336.93` | `二幕 19.0%` / `三幕 2.0%` / `均层 15.62` |
| **`v4.4`** *(IT08)* | 根治无头引擎 4 大暗刺（`AnyEnemy`/实验体死锁/药水）→ 完赛率 `99.5%` | `2.00%` (4/200) | `78.0%` / `21.0%` / `30.41` | `545.82` | `二幕 29.0%` / `三幕 4.0%` / `均层 17.94` |
| **`v4.6`** *(IT20)* | 战斗目标熵二次牵引 + 宏观防塌缩正则化 | `3.33%` (5/150) | `86.0%` / `24.0%` / `32.15` | `738.78` | `二幕 43.3%` / `均层 20.77` *(X-Ray)* |
| **`v4.7`** *(IT24)* | Boss 破壁：ReZero 敌人能力槽 + 候选自注意力 + Critic 池化（胜局 `+12.0`） | `3.33%` (5/150) | `86.0%` / `38.0%` / `34.63` | `864.58` | `二幕 43.3%` / `均层 22.43` *(X-Ray)* |
| **`v4.8`** *(IT32)* | 纯胜局有界 SIL + KL 安全离线保护（空过率压至 `1.7%`） | `5.33%` (8/150) | `92.0%` / `49.0%` / `38.30` | `1182.62` | `二幕 43.3%` / `均层 23.43` *(X-Ray)* |
| **`v4.9`** *(IT44)* | 深层 Boss 定向 FDR（`≥30层`）+ 零泄漏进程池回收（100% 完赛） | `6.00%` (9/150) | `90.0%` / `45.0%` / `36.60` | `1221.16` | **首次零样本通关 A10 双 Boss：`3.33%` (1/30)** · `二幕 56.7%` · `均层 25.00` |
| **`v4.10`** *(IT28)* | 零休克 ReZero 先古遗物 ID + Boss 机制预告 + 空过根治 | `7.33%` (11/150) | `92.7%` / `52.0%` / `38.39` | `1364.79` | **再度零样本通关 A10：`3.33%` (1/30)** · 留出峰值 `三幕 13.0%` / `均层 23.21` |
| **`v5.02`** *(IT28)* | 宏观/火堆前瞻/缩放仪/商店通道 + 单边删牌铰链 + 仅宏观同种子 GRPO | `8.67%` (13/150) | `92.0%` / `56.7%` / `39.21` | `1520.90` | `二幕 50.0%` / `三幕 10.0%` / `均层 23.53` |
| **`v5.04`** *(IT12)* | 严格 No-SL 商店经济、高血锻造保底与学习率退火 | `10.00%` (15/150) | `91.3%` / `55.3%` / `38.65` | `1733.17` | 峰值 `二幕 44.0%` / `三幕 10.0%` / `均层 21.63` |
| **`v6.03`** *(IT28)* | 宏观/微观双流 GAE、步级 EMA、按动作类均匀探索与无冲突 `rem_tgt` 监督 | `11.33%` (17/150) | `91.3%` / `62.0%` / `40.48` | `1958.07` | 峰值 `二幕 57.0%` / `三幕 13.0%` / `均层 24.70` |
| **`v6.04`** *(IT44)* | 中高血锻造保底（`≥72%`）、`+14.0` 胜局强激励与 Colab L4 云端全流程 | `14.00%` (21/150) | `88.0%` / `58.0%` / `38.49` | `2190.88` | `二幕 55.0%` / `三幕 12.0%` / `均层 24.00` |
| **`v7.00`** *(IT28)* | **758 万参数战斗-宏观物理双解耦架构**（`v6→v7` KL 零休克蒸馏 + `W_combat → V_macro` 自举 + `#x200` 显存驻留 PPO + `S2V4 v2 FP16` 纯 C# Mod） | `15.33%` (23/150) | `91.3%` / `66.7%` *(IT32)* / `40.73` *(IT32)* | `2343.67` | 峰值 **`二幕 62.0%`** *(IT48)* / **`三幕 16.0%`** *(IT20)* / **`均层 25.09`** *(IT48)* |
| **`v8.00`** *(IT08 🏆，训练中)* | **无损引擎加速（单核 `511.5 步/秒`）+ `4×` 动态长度裁剪 + 公开战斗因果特征（`act_v5[5..11]`）+ 混合 `Muon+AdamW` + A10 首 Boss `+2.5` 过桥奖 + `48` 并发（`600局/轮`）** | **`16.67%` (25/150)** | **`68.67%` 进三幕 (103/150)** · **`均层 40.95`** | **`2561.76`** | 峰值 `二幕 59.0%` *(IT20)* / `三幕 13.0%` *(IT12)* / `均层 24.71` *(IT20)* / `最深 50 层` |
| **`v8.01`** *(已就绪)* | **纯 A10 战士专精（`a10_mix=1.0`，`200局` A10 评估）+ 双冠军保存（`best.pt` / `best_a10.pt`）+ 满容 A10 SIL/FDR + 自动 FP64 Model Soup** | *待启动* | *纯 A10 专精* | *待启动* | *`v8.00` 结束后自动无缝衔接启动* |

---

## Brain v7 / v8 核心架构与极致性能工程

- **真引擎无头沙盒（`v0.114.0+`）**：通过无损 Mono.Cecil IL 补丁（`Sts2Patcher`）与轻量化 Godot 4 Stub（`GodotStubs`）直接无头运行官方编译后的 `sts2.dll`，100% 忠实原版规则，EA 版本更新后重新提取 DLL 即可同步，彻底杜绝手工重写模拟器的规则漂移。
- **严格 No-SL 信息隔离层（Information Barrier）**：所有评测与基准强制 `nosl_enforced=true`，抽牌堆规范化为无序多重集，剥离 RNG/种子信息，硬性拦截读档/透视指令（`--allow-debug` 仅限训练阶段的失败驱动重启课程学习）。
- **758 万参数战斗-宏观解耦 Entity Transformer（`Sts2UnifiedEntityAgentV7`）**：
  - 6 层 `d_model=256, n_heads=8, ff_dim=1024` Pre-LN 实体骨干网络，后端物理拆分为独立的 **`combat_actor` + `combat_critic`（`W_combat`）** 与 **`macro_actor` + `macro_critic`（`V_macro`）**，根治多任务梯度串扰。
  - **解耦信用分配（`v7_gae.py`）**：`V_macro` 仅在 30–55 步干净宏观决策点上更新（`γ_macro = 1.0`）；`W_combat` 战后直接自举锚定 `V_macro(y_post_combat)`，自动将掉血与交药折算为精确胜率得失。
  - **引擎精确公开战斗因果特征（`act_v5[5..11]`）**：在严格 No-SL 前提下预计算每张可出牌的回合末掉血变化、救命防暴毙标记、击杀敌人比例与直接赢下本战标记，并支持旧权重零休克外科嫁接。
  - **混合 `Muon + AdamW` + 双冠军门控 + 自动 Model Soup**：对 2D 隐层矩阵使用牛顿-舒尔茨正交化 Muon 更新（`muon.py`）、其余参数使用融合 AdamW，配合非有限梯度熔断、步级 EMA（`0.996`）、双冠军独立存档（`best.pt` / `best_a10.pt`）与训练末自动 FP64 Top-3/Top-5 权重平均（Model Soup）。
- **全链路吞吐翻倍工程（单核 `511.5 steps/s` · Colab L4 整轮提速 `2.08×`）**：
  - **结果零偏差无头加速（`PerfPatches.cs` + `--compact`）**：战斗实体快照 `ConditionalWeakTable` 缓存、地图路径去重重构（`90ms → 2ms/幕`）、`StringHelper.Slugify` 线程缓存、仿真线程 `Task.Delay` 快通与 JSON 负载瘦身 `59.0%`（1,023 步实机逐位比对 `0` 差异）。
  - **GPU PPO 提速 `4.1×`**：实体与候选动作动态有效长度裁剪（`103/64 → active`）、训练与 SIL 缓冲全量驻留显存、FP32 掩码安全 `ref_logits` 预计算（彻底消除 NaN 风险），并在 Colab L4 上拉满 **`48` 并发 `.NET 9` 环境（`8×6`）** 与跨进程 GPU 批聚合（单轮 `600` 局仅 `~7.5` 分钟）。

---

## 版本号双轨命名规范

- **AI 策略模型（Brain）**：展示名 `v<架构大版>.<两位小版>`（代码与目录用下划线，如 `v8.00` / `v8_00`），快照后缀 `-it<轮次>`（如 `v8.00-it08`）。
- **游戏辅助插件（Mod）**：独立语义化版本 `Mod v<主>.<功能>.<修复>`（如 `Mod v0.5.0`），只随游戏适配/UI/事件遗物逻辑升级。
- **发布包命名**：`Sts2Assistant_Mod<X.Y.Z>_Brain-v<M.mm>-it<N>_<Platform>.zip`。

---

## 目录结构

```text
src/
  Sts2Patcher/         # 无损 Mono.Cecil IL 补丁工具
  Sts2Inspector/       # sts2.dll 反射与 IL 探针
  GodotStubs/          # 无头运行所需的轻量化 Godot 4 Stub
  Sts2Headless/        # 真引擎 JSON-Line 无头宿主机 + PerfPatches 无损加速 + --compact 协议
  Sts2AssistantMod/    # Godot 4.5 C# 辅助 Mod + 纯 C# S2V4 v2 FP16 推理引擎 + 全事件/遗物/Boss 顾问
python/sts2_ai/        # 无头环境、v7/v8 解耦观测与模型、Muon 优化器、无 GIL 多进程池、PPO/SIL/GAE、No-SL 搜索
scripts/               # train_v7.py, run_colab_v7.py, model_soup_v7.py, export_policy_for_mod.py, deploy_mod.py, hf_relay.py
notebooks/             # 云端 GPU 训练 Notebook (kaggle_runner.ipynb)
configs/               # 可自定义社区黑话评级、101 先古规则、12 Boss 对策表
data/                  # 已导出的 v0.114.0 元数据与 6 角色数据包（不含任何专有游戏二进制）
tests/                 # 严格 No-SL 屏障、compact 逐位一致验证、v7/v8 模块与全链路冒烟测试
ROADMAP.md             # 完整分阶段开发路线图
```

---

## 快速开始

1. **导入本地 Steam 游戏程序集**（*严禁提交到 Git，需正版《杀戮尖塔 2》*）：
   ```bash
   python3 scripts/import_game.py
   ```
2. **打补丁并编译无头引擎**（`.NET 9.0`）：
   ```bash
   dotnet run --project src/Sts2Patcher -- gamebin/raw/sts2.dll gamebin/patched/sts2.dll
   dotnet build src/Sts2Headless -c Release
   ```
3. **启动 Brain v8 训练（支持混合 A0+A10 或纯 A10 专精 + 自动 Model Soup）**：
   ```bash
   python3 scripts/train_v7.py --run-tag v8_01 --stage a10 --character Ironclad --init-v7-ckpt runs/ckpts_v8_00_a0/v8_00_best.pt --iters 48 --games-per-iter 600 --a10-mix 1.0 --eval-games 50 --eval-a10-games 200 --optimizer muon --workers 8 --envs-per-worker 6
   ```
4. **可选：对任意 Top 检查点运行独立 Model Soup 平均与评测**：
   ```bash
   python3 scripts/model_soup_v7.py --out soup.pt --eval-a0 50 --eval-a10 200 ckpt1.pt ckpt2.pt ckpt3.pt
   ```
5. **导出纯 C# `S2V4 v2 FP16` 权重并一键构建部署游戏内 Mod**（支持 macOS / Windows）：
   ```bash
   python3 scripts/export_policy_for_mod.py --ckpt checkpoints/universal_runs/ckpts_v8_00_a0/v8_00_best.pt --fp16
   python3 scripts/deploy_mod.py
   ```

---

## 路线图概览

- **当前攻坚**：完成 **`Brain v8.00`**（已创 `16.67%` 严格 No-SL A0 胜率 / `68.67%` 进三幕历史新高）→ 紧接着开启 **`Brain v8.01` 铁甲战士纯 A10 专精**（`a10_mix=1.0`、`200` 局 A10 门控、满容 A10 SIL/FDR、自动 Model Soup）与严格 No-SL 前瞻搜索蒸馏。
- **Brain v9.07（实验）**：本地 Qwen（vLLM）离线生成卡牌语义 + 零冲击接入模型 + Stage B 流派一致探索，用于打破选牌定式塌缩。详见 [`docs/LLM_SEMANTICS.md`](docs/LLM_SEMANTICS.md)。
- **下一阶段**：复用 v8 完整体系，依次单独攻克其余角色（**静默猎手、故障机器人、储君、亡灵契约师**）的 A0 与 A10 通关水准。
- **终极目标**：开启统一多角色 **随机角色连胜（Conquistador）** 终极考验，并扩展至 **极速（Blitz）/ 恐惧（Dread）** 模式与 **多人联机（Co-op）** 辅助。

## 版权与开源致谢

- 本仓库**不包含**任何《杀戮尖塔 2》专有二进制文件、`.dll` 或 `.pck` 游戏资源。
- 无头 Stub 与初始仿真骨架参考了 MIT 协议开源项目 [`wuhao21/sts2-cli`](https://github.com/wuhao21/sts2-cli) 的思路，并针对 `v0.114.0+`、严格 No-SL 隔离、A10 双 Boss、完整奖励/药水交互及无损引擎性能优化进行了深度重写。
- Brain v7/v8 架构与训练方法亦吸收了 [`StS-Apotheosis/ApotheosisCommunity`](https://github.com/StS-Apotheosis/ApotheosisCommunity)（战斗/宏观解耦信用分配）、[`hmty-CHEN/AlphaDefect-Public`](https://github.com/hmty-CHEN/AlphaDefect-Public)（无头快照缓存、Muon 优化器、A10 双 Boss 过桥奖励）与 [`Torch1230/CombatSolver`](https://github.com/Torch1230/CombatSolver)（引擎精确战斗因果特征）的研究启发。
