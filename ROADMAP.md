# Slay the Spire 2 (杀戮尖塔2) No-SL 爬塔 AI 与内置辅助 Mod 开发路线图

## 1. 项目愿景与核心原则

本项目旨在构建一套面向《杀戮尖塔2》（Godot 4.5 / C# .NET 9.0）的 **高胜率 No-SL 爬塔 AI 训练体系**，并以 **游戏内置辅助 Mod** 作为最终落地形态。

### 核心设计原则
1. **严格 No-SL 与信息公平（POMDP 隔离）**
   - 坚决摒弃透视底层 RNG、预读抽牌堆顺序、利用特定牌序“操纵随机数刷世界线”等伪连胜方案。
   - 引擎与 AI 之间强制设立 **Information Barrier（信息隔离层）**：仅向 AI 暴露人类玩家合法可见的信息（抽牌堆只给无序牌名+数量，隐藏未知事件结果与未来奖励池，仅在持有对应透视效果时开放）。
   - 所有胜率与连胜评测均基于固定未见种子池（Held-out Seeds）的严格 No-SL 跑分。
2. **动态评级驱动宏观发育 + 社区黑话表达**
   - 以“当前局面下该决策对预期通关率的影响 $\Delta WR$”为核心，构建动态卡组/遗物/血量/路线评估体系。
   - **界面展示**：默认清爽直观，展示 **量化胜率变化（如 `+4.8%`）+ S/A/B/C/D 分级 + 社区尖塔黑话标签**（如 `神中神`、`顶级`、`可拿`、`路边`、`基米` 等，支持 JSON 词库自定义）。
   - **深度解释**：多维构筑拆解（前期输出/AOE/防御续航/费用过牌运转/后期上限/精英与 Boss 对策）做成 **可选开关**，并支持 **对局结束后自动生成复盘日志**（整局胜率曲线 + 妙手/恶手复盘）。
3. **版本动态自适应（应对 EA 持续更新）**
   - 直接挂载官方 `sts2.dll` 运行真引擎无头环境，游戏更新后替换 DLL 即可 100% 同步最新规则与数值，彻底杜绝手工重写模拟器导致的规则漂移。
   - 自动通过 C# 反射抽取每版卡牌/遗物/怪物/事件的元数据快照与版本 Diff；模型特征层基于属性、关键字与语义特征建模（非纯静态 ID 硬编码），支持版本变动后的快速泛化与低成本增量微调。
4. **跨平台开发 + Modal 云端大规模训练**
   - **本地双端**：支持 macOS 与 Windows Steam 客户端提取游戏程序集及运行游戏内 Mod。
   - **云端算力**：利用 **Modal** 运行 Linux `.NET 9` 无头并行 Worker 集群高速采集对局轨迹，结合 Modal GPU 进行大参数量模型训练与自博弈迭代。

---

## 2. 开源无头模拟器调研与选型结论

为加速 Phase 1，已调研当前（2026）主流 STS2 开源无头与 RL 方案：

| 项目 | 核心方案 | 开源协议 | 优势 | 局限性 | 对本项目的定位 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`wuhao21/sts2-cli`** | 提取 Steam 官方 DLL + **IL Patch** 剥离图形渲染，原生运行真引擎 | **MIT** | 100% 原版逻辑保真、跨平台（支持 Linux/Modal）、协议最宽松、版本更新只需重跑 Patch | 默认面向终端 JSON stdio 交互，吞吐未针对大规模 RL 优化；缺少严格 No-SL 观测过滤器 | **首选改造底座**：基于其 IL-Patch 真引擎思路改造为高性能、带严格信息隔离层的无头服务 |
| **`HalfVulpes/sts2ai`** *(arXiv:2611.12088)* | 官方 DLL 无头 `.NET 9` Host + 6.6M Entity Transformer + PPO + **Failure-Driven Restarts** + 纯 C# 推理 Mod | `GPL-2.0-only` | 极佳的学术参考标杆：公开了严格 No-SL 基准（A0 80.2%，**Ironclad A10 15.6%**）；纯 C# 推理层可零依赖进 Mod | 协议传染性强（GPL-2.0）；锁死单版本哈希（`v0.107.1`）；纯零搜索在 A10 难以突破精细算血/构筑瓶颈 | **核心算法与工程参考**：借鉴 Failure-Driven Restarts 课程学习、纯 C# Mod 推理部署思路，并以 **15.6% A10 胜率**作为初期超越标杆 |
| **`Zamiell/slay-the-spire-2-emulator`** | .NET 9 NativeAOT 手工移植模拟器 + ctypes/Gym | 开源 | 吞吐极高 | 非官方真引擎，版本频繁更新时规则极易漂移、维护成本高 | 仅参考其 Gym/ctypes 高吞吐接口设计 |
| **`zhiyue/sts2-rl-agent`** & **`tfriedel/spire-mentor`** | 自研模拟器 + C# Mod 桥接 / MCTS 战斗搜索 | 开源 | C# 实时桥接与 MCTS 搜索实现成熟 | 同样存在模拟器版本同步问题；Spire Mentor 在 A10 平均胜率约 8.8% | 参考 C# 游戏内桥接与战斗期望搜索设计 |

### 突破 A10 天花板的架构策略
现有公开 SOTA 显示，严格 No-SL 下纯零搜索 RL 在 Ironclad A10 约为 **15.6%**，纯树搜索约为 **8.8%**。本项目借助 **Modal 云端大算力**，采用 **分层混合架构** 寻求突破：
- **底层**：改造自 `sts2-cli`（MIT）思路的 **真引擎无头 Host + 版本元数据自动导出器 + 严格 No-SL 观测屏障**。
- **宏观层**：**大参数量动态卡组/全局价值网络 $V(s)$**（结合 Failure-Driven Restarts 与 Modal 分布式自博弈），负责选牌、升级、删牌、商店、事件与整层地图 DP 路线规划，并直接输出 $\Delta WR$ 量化评级。
- **微观层**：**策略/价值网络引导的信息集期望搜索（Neural-Guided ISMCTS / Expectimax）**——在不窥探牌序的前提下，对未抽牌堆做多组随机洗牌采样，寻找期望掉血最低、容错率最高的战斗打法。

---

## 3. 一期攻坚目标（MVP Scope）

- **角色**：**Ironclad（铁甲战士）**
- **模式**：**普通模式（Standard）**
- **难度**：最高进阶 **A10**（以 A0 跑通闭环验证，核心指标全面对齐 **A10 严格 No-SL 胜率与连胜**）

---

## 4. 动态评级与复盘日志规范（草案）

### 4.1 玩家界面量化评级（默认简洁模式）
根据某选项相对于当前局面基准（如“跳过”或“当前最优替代项”）的预期通关率变化 $\Delta WR$ 与相对排序，映射为三级呈现（阈值与黑话词库外置为 `rating_labels.json` 可随时热改）：

| 等级 | 示例 $\Delta WR$ 区间 | 默认社区黑话（可配置） | 适用语境示例 |
| :--- | :--- | :--- | :--- |
| **S+** | $\ge +5.0\%$ 或质变核心 | **神中神** | 完美契合当前构筑、直接拉满通关上限的关键牌/遗物 |
| **S** | $+2.5\% \sim +5.0\%$ | **顶级 / 夯** | 强力补强当前短板，无脑拿 |
| **A** | $+0.8\% \sim +2.5\%$ | **不错 / 稳健** | 正收益过渡或优质组件 |
| **B** | $-0.5\% \sim +0.8\%$ | **能用 / 看情况** | 收益接近跳过，视后续路线而定 |
| **C** | $-2.5\% \sim -0.5\%$ | **路边** | 稀释卡组、负收益，建议跳过 |
| **D** | $\le -2.5\%$ | **基米 / 毒瘤** | 严重污染牌库或与核心体系冲突，拿了纯坑自己 |

### 4.2 可解释多维拆解（开关控制 + 战后复盘）
- **实时开关**：UI 中提供折叠/展开开关，开启后展示该选择在「前期爆发 / AOE / 防御减伤 / 费用与过牌运转 / 后期成长 / 当前 Boss 对策」6 个维度的变化条。
- **对局复盘日志（Post-Run Review）**：每局结束后自动导出结构化复盘文件（JSON + 可读报告）：
  - 全程各层预期胜率曲线 $WR(\text{floor})$；
  - 标出整局最大胜率波动节点（**妙手 / 恶手**，对比玩家选择 vs AI 推荐选择的 $\Delta WR$ 差值）；
  - 总结关键路线选择与卡组构筑偏差。

---

## 5. 分阶段开发路线（Roadmap）

### Phase 0：本地环境搭建与游戏程序集勘探（基本完成）
- [x] 配置本地 macOS `.NET 9 SDK`（`9.0.121`），并搭建工作区隔离 NuGet/CLI 缓存。
- [x] 编写跨平台导入脚本 `scripts/import_game.py`（自动识别 macOS/Windows/Linux Steam 路径，已实测提取 `STS2 v0.114.0` 的 10 个核心 DLL、`release_info.json` 及 92 份中英文本地化表至 `.gitignore` 的 `gamebin/`）。
- [x] 构建无损 IL Patcher (`src/Sts2Patcher`) 与元数据/API 探针 (`src/Sts2Inspector`)。
- [x] 基于 MIT 开源 `wuhao21/sts2-cli` 移植并升级 `src/GodotStubs` 与 `src/Sts2Headless`：
  - 修复 `v0.111.0 → v0.114.0` 的 4 处破坏性 API 变更（`CardSelectorStack.SetTestSelector`、`MerchantSynchronizer`、`ProceedFromTerminalRewardsScreenAsync`、`TreasureRoomRelicSynchronizer.RelicsAwarded` 签名）；
  - **补齐原版缺失的 A10 `SecondBossMapPoint`（Act 3 双重 Boss）判定**；
  - 支持单进程连续复跑（已实测 20/20 局 Ironclad A10 零报错跑通，单核 278 decisions/s、3.03 runs/s）。
- [ ] 搭建最小可用游戏内 C# Mod 骨架（确认可在本地 Steam 客户端加载）及配置 Python 3.11+ / Modal 云端训练环境。

### Phase 1：版本自适应无头沙盒与严格 No-SL 协议（已完成）
- [x] **优化无头宿主机**：基于 `sts2-cli` 改造并适配 `v0.114.0`，新增 `--quiet` 静默加速模式、单进程连续复用、`Cmd.CustomScaledWait` 与 `NDebugAudioManager` 无头安全补丁（修复 `DenseVegetation.Rest()` 等事件空引用），支持本地多进程及 **Modal Linux 容器**无头部署。
- [x] **信息隔离层（Information Barrier）**：默认强制启用 `nosl_enforced: true`（硬性拦截 `set_player`/`set_draw_order`/`enter_room`/`load_save`/`write_continue_save`），抽牌堆按 `(id, upgraded, cost)` 字典序规范化为无序多重集，剥离 RNG/种子；已通过 `tests/test_nosl_barrier.py` 自动化测试验证零泄漏。
- [x] **版本元数据导出器与 Diff 工具**：在 `Sts2Headless` 中内置 `--export-meta`（已导出 `v0.114.0` 全部 718 张卡、316 个遗物、69 瓶药水、321 种能力、107 种怪物、85 场遭遇、62 个事件至 `data/meta/v0.114.0.json`），并配套 `scripts/diff_metadata.py` 跨版本差异检测。
- [x] **Schema 未来兼容预留 & 最小游戏内 Mod 骨架**：状态协议内建 `schema_version: "1.0"`、`game_mode` 与 `players` 数组；已构建并编译通过零错误 `src/Sts2AssistantMod`（内置 `NoSL / SL` 两档开关配置、六维解释开关与 `configs/rating_labels.json` 社区黑话映射）。

### Phase 2：基准测试体系与基线 AI（已完成 ✓）
- [x] 建立版本自适应特征编码器（`python/sts2_ai/features.py`）、动态卡组评级器（`python/sts2_ai/rating.py`）与对局后复盘日志生成器（`python/sts2_ai/review_log.py`）。
- [x] 实现严格 No-SL 基线智能体（`python/sts2_ai/baseline_agent.py`：战术算血/易伤/药水战斗规划 + 动态 ΔWR 选牌/商店/火堆策略 + 整层 DP 地图路线规划）及多进程固定种子评测脚本 `scripts/benchmark_a10.py`。
- [x] 编写 Modal 云端分布式无头跑局与 GPU 价值网络训练脚手架（`modal_app/train_modal.py` 与 `modal_app/README.md`）。
- [x] **Modal 云端验证通过**：已完成 `x86_64` 补丁 DLL 上传至私有 Volume `sts2-gamebin`，20 个 Linux `.NET 9` 容器并行跑通 **200 局 Ironclad A10 严格 No-SL 基准**（42.07s 含冷编译与 1 次抢占重试，`AvgFloor=11.14`，全部零崩溃完成）。

### Phase 3：动态评级模型与高胜率 RL 训练（核心攻关）
- [ ] 离线预训练 + 在线强化学习（PPO / AlphaZero-style 迭代 + **Failure-Driven Restarts** 高难度层数课程学习）。
- [ ] 联合优化 **动态价值网络 $V(s)$（输出 $\Delta WR$ 与多维战力特征）** + **策略引导的 No-SL 战斗搜索**。
- [ ] 里程碑指标：Ironclad A10 严格 No-SL 胜率显著超越现有零搜索 SOTA（15.6%），持续向高胜率与高连胜迭代。
- [ ] 版本热更新验证：模拟/实测官方平衡补丁更新后，基于元数据 Diff + 增量微调快速恢复胜率。

### Phase 4：游戏内置辅助 Mod 与复盘系统（纯 C# 神经网络推理器与多场景推荐已就绪）
- [x] **辅助模式双档设置开关（No-SL / SL）**：已实现交互式 HUD 按钮实时切换并持久化至 `settings.json`（No-SL 仅展示无序抽牌堆统计，SL 档展示抽牌堆顶 5 张牌序）。
- [x] **纯 C# 零依赖神经网络推理引擎（`NeuralValueEngine.cs`）**：完整实现与 PyTorch `Sts2EntityValueNet` 对齐的 Float32 前向计算（`LayerNorm` / `GELU` / Pre-LN `TransformerEncoder` / `MultiheadAttention` 池化），通过 `.sts2w` 二进制权重热加载（`scripts/export_weights_for_mod.py`）。
- [x] **Godot 4.5 游戏内 UI 叠加层（已覆盖 5 大场景）**：
  - 选牌界面实时展示量化胜率变化 + SABC + 社区黑话（`神中神 / 夯 / 稳健 / 看情况 / 路边 / 基米`）；
  - **商店场景**：评估买牌、遗物、药水与删牌，内置 **STS2 高价删牌规律**（非诅咒删牌 $\ge 175\text{G}/200\text{G}$ 自动提示优先买遗物/强牌/药水，避免盲目仿照 1 代强追无限流）；
  - **火堆场景**：自动权衡睡觉回血 vs 锻造升级，按反事实 $\Delta WR$ 列出 Top-3 推荐升级牌；
  - **地图与战斗场景**：切回地图展示下一层分支推荐，战斗回合展示出牌建议与 No-SL/SL 抽牌堆信息；
  - 对局结束自动导出 Markdown 复盘报告至 `reviews/`，配套跨平台（macOS / Windows）一键部署脚本 `scripts/deploy_mod.py`。
- [ ] 待云端 v2/v3 权重收敛后导出 `entity_value.sts2w` 部署实测，并在 Steam 客户端内微调 UI 布局与字号。

---

## 6. 后续扩展计划（Backlog — 架构预留，一期暂不实现）

### Phase 5：全角色扩展（数据导入与无头验证已全部就绪，暂不启动训练）
- [x] 已完成其余角色（**静默猎手 Silent、故障机器人 Defect、储君 Regent、亡灵契约师 Necrobinder**，以及 `v0.114.0` 中的第 6 角色 **愚者 Fool**）的全量数据导入、机制标签拆解与固定 200 局 A10 / 100 局 A0 评测种子清单生成（`data/characters/`，并已同步至 Modal `sts2-gamebin:/characters`）。
- [x] 已在无头引擎中升级动态角色加载并全部通过严格 No-SL A10 冒烟验证（`tests/test_all_characters_nosl.py`，含 Defect 充能球、Regent 星辉、Necrobinder 傀儡 Osty 专属观测字段）。
- [x] 死亡归因与决策诊断脚本（`scripts/analyze_run_diagnostics.py`）支持按角色分层统计致死怪物/精英/Boss、卡组膨胀度、STS2 高价删牌经济与事件损益。
- [ ] 后续分角色独立训练与跨角色迁移：每个角色分别建立专属致死怪对策与最优卡组厚度策略。

### Phase 6：新模式扩展（极速 Blitz / 恐惧 Dread）
- [x] 协议已预留 `game_mode` 特征通道。
- [ ] 适配 Blitz（快节奏规则）与 Dread（高风险诅咒规则）的专属宏观节奏评估。

### Phase 7：多人联机（Co-op）辅助与教学
- [x] 协议已预留 `players[]` 阵营状态数组及事件诊断 `coop_shared_vote_candidate` 字段。
- [ ] 适配多人模式下怪物血量与特性差异；
- [ ] **联机遗物分配/抢夺博弈**：对比遗物对各队友卡组的 $\Delta WR$ 边际收益给出最优归属推荐；
- [ ] **多人共同决策事件（Shared-Vote Events）**：针对需要全队达成一致选择同一选项的事件，联合评估全队期望收益并给出团队最优共识选项。
- [ ] 待 Ironclad A10 训练体系成熟后，逐个启动其余角色的独立 No-SL 训练。

### Phase 6：新游戏模式适配
- **极速模式（Blitz Mode）**：适配开局自选 3 张牌的压缩节奏、奖励密度与构筑发育曲线差异。
- **恐惧模式（Dread Mode）**：适配“全 10 阶 + 每阶段结束加进阶之灾 + 敌人继承阶段 Boss 能力（支配机制）+ Boss 进一步强化”的高风险生存与连胜评估。
- *架构预留*：观测协议、元数据快照与模型条件输入均包含 `game_mode`（`standard` / `blitz` / `dread`）与修饰符向量，避免将标准模式假设写死。

### Phase 7：多人模式（Co-op）辅助教学系统
- **机制差异建模**：多人模式下怪物血量缩放、特殊协同特性及跨玩家状态联动。
- **遗物抢夺与分配博弈**：针对朋友间抢夺/分配遗物的特色交互，评估“某遗物对己方 vs 队友的边际胜率增益 $\Delta WR_i$”，在辅助教学中给出“该不该抢 / 让给谁团队总胜率最高 / 整活抢夺建议”等提示。
- *架构预留*：底层状态协议将 `players` 设计为数组（单人模式长度为 1），并在奖励与事件结构体中预留多玩家归属与竞夺字段。
