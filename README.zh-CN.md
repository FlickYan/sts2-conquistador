<div align="center">

# sts2-conquistador

**《杀戮尖塔 2》严格 No-SL 爬塔 AI 训练体系 & 游戏内置辅助 Mod**

[![Language: English](https://img.shields.io/badge/Language-English-blue.svg)](./README.md)
[![语言: 简体中文](https://img.shields.io/badge/%E8%AF%AD%E8%A8%80-%E7%AE%80%E4%BD%93%E4%B8%AD%E6%96%87-red.svg)](./README.zh-CN.md)
[![STS2 版本](https://img.shields.io/badge/STS2-v0.114.0%2B-brightgreen.svg)](#)
[![Steam 创意工坊](https://img.shields.io/badge/Steam%20%E5%88%9B%E6%84%8F%E5%B7%A5%E5%9D%8A-%E5%8D%B3%E5%B0%86%E5%8F%91%E5%B8%83-1b2838.svg?logo=steam)](#steam-创意工坊)
[![.NET 9](https://img.shields.io/badge/.NET-9.0-512BD4.svg)](#快速开始)

</div>

---

## Steam 创意工坊

> **Steam 创意工坊 Mod 主页**：*即将发布（占位）* — `[Steam 创意工坊链接待发布后补充]`
>
> 正式上架后可直接前往 Steam 创意工坊一键订阅安装；开发测试阶段可使用 `python3 scripts/deploy_mod.py` 一键构建并部署到本地 Steam 目录。

---

## 游戏内置辅助 Mod 功能介绍（`Sts2AssistantMod`）

基于 **Godot 4.5 / C# .NET 9** 原生开发的轻量可折叠游戏内悬浮面板，默认界面清爽直观，按需展开深度构筑拆解：

- **实时动态胜率评级（`ΔWR` + SABC 分级 + 社区黑话）**
  - 基于当前卡组、遗物、血量、层数与进阶实时计算每个选项的预期通关率变化 `ΔWR`，映射为 `S+ / S / A / B / C / D` 与可自定义社区黑话（默认：`神中神 / 夯 / 稳健 / 看情况 / 路边 / 基米`，支持热改 `configs/rating_labels.json`）。
- **辅助模式双档开关（`No-SL` / `SL`）**
  - **No-SL 公平档（默认）**：严格遵守信息公平，绝不透视牌序，仅展示人类合法可见的抽牌堆无序牌型统计（剩余攻击/技能/能力张数）。
  - **SL 透视档（可选）**：展示抽牌堆顶接下来 5 张牌的真实顺序，便于练习算牌与复盘验证。
  - 面板内一键实时切换并自动持久化保存至 `settings.json`。
- **覆盖 5 大核心游戏场景**
  1. **选牌奖励**：实时对所有可选卡牌与“跳过”进行反事实 `ΔWR` 对比排序，直观标出最佳拿牌与陷阱牌。
  2. **商店决策**：同时评估买牌、遗物、药水与删牌；内置 **《杀戮尖塔 2》高价删牌经济规律**（当非诅咒删牌费用达到 `175G / 200G+` 时自动降权提醒，优先购入强力遗物、核心牌或关键药水）。
  3. **火堆决策**：综合当前血量与层数权衡睡觉回血 vs 锻造升级，并按反事实 `ΔWR` 列出卡组 **Top-3 最值得升级的卡牌**。
  4. **地图路线**：回到地图自动根据血量、金币、药水与卡组战力推荐下一层可达分支（精英 / 火堆 / 商店 / 宝箱 / 战斗 / 未知事件）。
  5. **战斗回合**：实时给出本回合优先出牌建议与抽牌堆统计。
- **六维战力拆解（可开关折叠）**
  - 一键展开/收起 **爆发 / 清杂(AOE) / 防御 / 运转 / 成长 / Boss 对策** 六维评分及单卡增减变化。
- **对局结束自动导出复盘日志**
  - 胜负结算时自动生成结构化 Markdown 复盘报告至 `reviews/`，记录整局关键选牌、商店与火堆决策。
- **纯 C# 零依赖神经网络推理（`NeuralValueEngine`）**
  - 游戏内直接运行纯 C# Float32 版 `Sts2EntityValueNet`（加载轻量 `.sts2w` 二进制权重，无需安装 Python 环境）；未放置权重时自动平滑回退至内置解析式评估器。

---

## AI 训练架构与核心原则

- **真引擎无头沙盒（`v0.114.0+`）**：通过无损 Mono.Cecil IL 补丁（`Sts2Patcher`）与轻量化 Godot 4 Stub（`GodotStubs`）直接无头运行官方编译后的 `sts2.dll`，100% 忠实原版规则，EA 版本更新后重新提取 DLL 即可同步，杜绝手工重写模拟器的规则漂移。
- **严格 No-SL 信息隔离层（Information Barrier）**：所有评测与基准默认强制 `nosl_enforced=true`，抽牌堆规范化为无序多重集，剥离 RNG/种子信息，硬性拦截读档/透视指令（`--allow-debug` 仅限训练阶段的失败驱动重启课程学习）。
- **版本自适应元数据与特征编码**：通过 C# 反射实时抽取 `ModelDb`（718 张卡、316 个遗物、69 瓶药水、321 种能力、107 种怪物、62 个事件与 6 角色数据包），基于连续语义属性建模而非脆弱的硬编码 ID。
- **分层神经网络 + 搜索体系**：
  - **宏观价值网**：Entity-Attention 宏观价值网络（`Sts2EntityValueNet`），输出校准通关率与各幕通过率，驱动动态 `ΔWR` 评级。
  - **微观战斗策略 + 搜索**：76 动作合法掩码 MaskablePPO 战斗网络（`Sts2CombatActorCritic`，含 26 维玩家 Buff/Debuff 与 28 维遗物/计数器特征），结合 **神经网络引导的严格 No-SL 战斗期望搜索（ISMC）**（`combat_search.py`）。
  - **分角色诊断与云端训练**：分角色致死怪/卡组厚度/商店经济/事件损益分析器（`scripts/analyze_run_diagnostics.py`）+ Modal 云端并行无头采样与 A10G GPU 协同训练（含美元预算硬上限保护）。

---

## 目录结构

```text
src/
  Sts2Patcher/         # 无损 Mono.Cecil IL 补丁工具
  Sts2Inspector/       # sts2.dll 反射与 IL 探针
  GodotStubs/          # 无头运行所需的轻量化 Godot 4 Stub
  Sts2Headless/        # 真引擎 JSON-Line 无头宿主机 + 元数据导出器
  Sts2AssistantMod/    # 游戏内置 C# 辅助 Mod + 纯 C# NeuralValueEngine (.sts2w)
python/sts2_ai/        # 无头环境接口、元数据、特征、评级、价值网、MaskablePPO、ISMC 战斗搜索
modal_app/             # Modal A10G 分布式采样、BC/PPO + 宏观联合训练与预算守卫
scripts/               # 游戏导入、Mod 一键部署、权重导出、全角色数据包、死亡归因诊断
configs/               # 可自定义社区黑话与评级阈值 (rating_labels.json)
data/                  # 已导出的 v0.114.0 元数据与 6 角色数据包（不含任何专有游戏二进制）
tests/                 # 严格 No-SL 屏障、特征评级、药水奖励、战斗搜索与全角色测试
ROADMAP.md             # 完整分阶段开发路线图（Phase 0–7）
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
3. **运行本地自动化验证测试**：
   ```bash
   python3 tests/test_nosl_barrier.py
   python3 tests/test_features_and_rating.py
   python3 tests/test_reward_screen_and_potions.py
   python3 tests/test_combat_search_and_weights.py
   python3 tests/test_all_characters_nosl.py
   ```
4. **一键构建并部署游戏内 Mod**（支持 macOS / Windows）：
   ```bash
   python3 scripts/deploy_mod.py
   ```
5. **Modal 云端训练（A10G）**：详见 [modal_app/README.md](./modal_app/README.md) 与 [ROADMAP.md](./ROADMAP.md)。

---

## 路线图概览

- **当前一期攻坚**：**铁甲战士（Ironclad）· 普通模式 · 进阶 A10**（严格 No-SL 高胜率与连胜）。
- **已预留 / 后续扩展**：其余全角色（**静默猎手、故障机器人、储君、亡灵契约师、愚者**，数据包与无头验证已就绪）、**极速（Blitz）/ 恐惧（Dread）** 新模式、以及 **多人联机（Co-op）** 辅助（遗物分配博弈与多人共同投票事件推荐）。

## 版权与开源致谢

- 本仓库**不包含**任何《杀戮尖塔 2》专有二进制文件、`.dll` 或 `.pck` 游戏资源。
- 无头 Stub 与初始仿真骨架参考了 MIT 协议开源项目 `wuhao21/sts2-cli` 的思路，并针对 `v0.114.0`、严格 No-SL 隔离、A10 双 Boss、完整奖励/药水交互及全 6 角色进行了深度升级与重写。
