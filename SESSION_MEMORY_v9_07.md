# 会话记忆导出：sts2-conquistador · Brain v9.07（LLM 卡牌语义 + 流派一致探索）

导出日期：2026-12-12
分支：`claude/gracious-ptolemy-4jwzu5`（已推送）
提交：`9d63b89`（A + B 实现）、`1afec00`（Qwen4 一键 Colab 流程）
基线：`0ac712b`（Brain v9.06 Stage B）

---

## 1. 背景与问题

- 项目用 PPO 等强化学习方法训练杀戮尖塔 2 的 AI，目标是 Ironclad A10 严格 No-SL。
- **现象**：第一个角色陷入局部最优，选牌形成定式，胜率不够高。Colab 训练因"感觉出现了问题"已暂停，具体问题**尚未排查**，需要日志。
- **用户的问题**：能否用本地部署的开源 LLM（Qwen）当专家或老师来加速、改善训练。

## 2. 诊断结论（基于代码）

1. **模型看不到卡牌文字**。卡牌只通过 64 维 ID 向量（`entity_model_v7.py`）和 28 维数值特征（`features.py: encode_card`）进入模型；`data/meta/*.json` 里的 `desc_en/desc_zh` 从未进入模型。腐化、壁垒、黑暗之拥等卡的价值在文字和协同上，于是形成"越少选越学不会，越学不会越少选"的循环。v9.06 的说明里也写了这些卡选取率塌缩到 0%。
2. **探索是逐步独立的均匀随机**（`v9_macro_ladder.py: compute_stage_b_behaviour`，`card_eps=0.20`），凑不成一套流派；偶然拿到的孤立引擎卡往往让卡组变差，策略于是学到"拿能力卡就输"。
3. **Stage B 冻结了战斗头和共享主干**（`freeze_combat_and_trunk`），选牌和打牌没法一起适应，局部最优被锁死。建议之后尝试宏观和战斗交替解冻。
4. **信号太弱**。每局只有 30–55 个宏观决策；胜率约 15% 时，200 局评测的标准误约 ±2.5 个百分点。版本间的差距要带置信区间看。

## 3. LLM 用法的判断

- **适合**：离线生成卡牌语义（A）、流派一致探索的先验（B）、产出胜局数据后筛选、带衰减的 KL 先验。
- **不适合**：参与战斗决策（延迟高，算血不如现有搜索）、直接打分当奖励（容易被钻空子）。
- **注意**：Qwen 对 STS2 的了解有限，必须把卡牌文字和数值放进提示词，并人工审核结果。

## 4. 已实现内容（v9.07）

### A：LLM 卡牌语义
- `python/sts2_ai/card_semantics.py`
  - STS2 卡牌描述模板渲染器：718 张卡全部能正确转成文字。
  - 25 维角色打分 schema（`ROLE_DIMS`，只能在末尾追加新维度）；`MAX_ARCH_SLOTS=6`。
  - `CardSemantics.table_for_vocab()` 生成与词表对齐的语义表；`arch_matrix()` 生成流派契合度矩阵。
  - 还包括 `attach_semantics_to_model()`、`archetype_matrix_from_config()`（不需要 LLM 的备用先验）。
- `scripts/build_card_semantics.py`
  - 连接任何 OpenAI 兼容服务（vLLM/SGLang），用 json_schema 约束输出，每张卡采样 n 次取平均，jsonl 缓存支持续跑。
  - 可选文本向量加 PCA 降维；会生成 Markdown 审核报告。
  - 常用参数：`--dry-run`、`--discover-archetypes`。
  - 默认采样参数针对 Qwen4 非思考模式：`temperature 0.7`、`top_p 0.8`、`top_k 20`、`reasoning_effort=off`；不加 `presence_penalty`。
- `configs/card_archetypes.json`：Ironclad 的 6 个流派：`str_scale`、`exhaust_block`、`barricade_tank`、`exhaust_burst`、`self_damage`、`vulnerable`。前 4 个来自 v9.05 的合成流派，所有核心卡 ID 都已核对存在。
- 模型（`entity_model_v7.py`）
  - 新增 `card_sem_dim` 配置项、`card_sem_table`（固定语义表），以及两个零初始化的投影层：
    - `card_sem_state_proj`：作用于所有卡牌嵌入；
    - `card_sem_macro_proj`：只作用于非战斗时的卡牌候选动作，不影响战斗 logits。
  - 挂载后输出完全一致；`card_sem_dim` 写入检查点配置，加载时自动重建。
- `scripts/attach_card_semantics.py`：给任意 v7+ 检查点离线加上语义层，EMA 权重仍可加载。
- 导出：`export_policy_for_mod.py: bake_card_semantics()` 把语义层折叠进 `card_emb.weight`，宏观部分额外导出为 `card_emb_macro_delta.weight`；`EntityPolicyEngine.cs` 在非战斗时叠加这部分（**C# 改动尚未编译验证**）。
- `muon.py`：`card_sem_*` 参数不走 Muon，改用 AdamW。

### B：流派一致探索（Stage B）
- 每组 K 个双胞胎中，`round(frac·K)` 个分配一个**整局固定**的流派目标：
  - 同一个种子上分配不同流派，便于直接比较；
  - 如果这组开局注入了引擎卡，就统一分配这张卡最契合的流派。
- 选卡奖励时，均匀 `eps` 换成 `softmax(β·契合度)` 先验（"跳过"的分数为 `arch_skip_score`），行为策略的对数概率是精确计算的。
- `mp_pool.py`：任务元组新增第 5 个字段 `explore_arch`，随观测批次传到 GPU 端；每局汇总里记录目标流派。
- 日志每轮输出 `arch={...}`（各流派目标的胜场和平均层数），同时写入 `history.jsonl`。
- `card_sem_macro_proj` 和 `macro_actor` 一起参与 PPO 和 SIL 训练。

### 一键 Colab 流程：`scripts/run_colab_v9_07_llm_pipeline.py`
- 拉取分支 → 语义文件优先用本地已有的，其次从 HF 拉取，都没有才启动 vLLM 生成 → 停掉 vLLM 并确认显存释放 → 推送到 HF 的 `semantics/` 目录 → 启动训练。
- 每一步产物已存在就跳过，掉线后重跑可续上。
- 开关：`STS2_LLM_ONLY=1`（生成完语义就停）、`STS2_SKIP_LLM=1`（只开 B，L4 可跑）。

## 5. Qwen4-35B-A3B 部署事实（来自模型主页和 vLLM 官方部署说明，2026-12 查询）

- 多模态 MoE：总参数 35B、激活 3B，另有 20B N-gram 嵌入和 2B MTP 模块；原生上下文 1M。
- 需要 **vLLM ≥ 0.36.0 的 nightly 版本**：`uv pip install -U vllm --torch-backend=auto --extra-index-url https://wheels.vllm.ai/nightly`
- 显存和内存：FP8 版本权重 **39.7 GB 显存**，另需 **20.5 GB 内存**放 N-gram 表；BF16 版本 72.7 GB。
- 官方只列了 Hopper/Blackwell。**L4 和 A100-40GB 放不下**；A100-80GB 未测试。
- 纯文本 + 推理的启动参数：`--trust-remote-code --enable-prefix-caching --max-model-len ... --disable-flashinfer-autotune --kv-cache-dtype nvfp4 --attention-config.indexer_kv_dtype fp8 --language-model-only --reasoning-parser qwen4`，并设置环境变量 `VLLM_USE_RUST_FRONTEND=1`。
- 首次启动要编译 FlashInfer，可能超过 600s，需设 `VLLM_ENGINE_READY_TIMEOUT_S=3600`。
- 思考控制：`chat_template_kwargs.reasoning_effort` 取 `xhigh/high/low/off`；`enable_thinking=False` 等价于 `off`。

## 6. 如何运行

**第一步：H100 + High-RAM 运行时，只生成语义**

```python
import os
from google.colab import userdata
os.environ["HF_TOKEN"] = userdata.get("HF_TOKEN")
os.environ["STS2_HF_REPO"] = userdata.get("STS2_HF_REPO")
os.environ["STS2_LLM_ONLY"] = "1"
!curl -sSL https://raw.githubusercontent.com/FlickYan/sts2-conquistador/claude/gracious-ptolemy-4jwzu5/scripts/run_colab_v9_07_llm_pipeline.py -o /content/run_v907.py && python3 /content/run_v907.py
```

跑完后审核 `data/semantics/card_semantics_report.md`。

**第二步：切回 L4，删掉 `STS2_LLM_ONLY` 那一行，再运行同一个单元格。** 脚本会从 HF 拉回语义并开始训练，默认 `STS2_RUN_TAG=v9_07_sem_arch`、`STS2_ARCH_EXPLORE_FRAC=0.67`。

**重要**：必须使用新的 `STS2_RUN_TAG`，否则会从 HF 续跑旧的 v9.06 状态。

训练参数：`--semantics`、`--no-attach-semantics`、`--arch-explore-frac`（默认 0，即关闭）、`--arch-eps 0.35`、`--arch-beta 6.0`、`--arch-skip-score 0.45`、`--archetypes`。两个功能都关闭时，行为与 v9.06 完全一致。

## 7. 验证状态

- 新增 `tests/test_v9_07_semantics.py`，9 个测试全部通过：模板渲染、语义表、挂载后输出一致、宏观层不影响战斗输出、检查点往返与手术、导出折叠等价、行为策略概率、冻结范围、观测打包，以及构建脚本对模拟服务器的端到端运行。
- 全量测试：41 通过。另有 14 个失败或报错，均因缺少 dotnet 和游戏 DLL，改动前也同样失败。
- 用模拟环境池把 `run_v9_macro_ladder` 完整跑了 2 轮，语义模式和配置先验模式都跑过；选牌确实跟随目标流派。
- 一键流程的各条分支（已有语义、显卡不足时报错、只跑 B）用模拟环境验证过。
- **未验证**：真实的 vLLM + Qwen4 启动、真实引擎训练、C# 编译。

## 8. 待办 / 建议

1. **对照实验**：固定 200 局 A10 留出种子，比较基线、只开 B、A + B 三组；胜率相差不到 5 个百分点不下结论，并参考 `arch={...}` 和能力卡选取分布。
2. 尝试 Stage B 中宏观和战斗交替解冻，打破两者无法一起适应的局部最优。
3. 排查此前 Colab 训练暂停的原因：需要日志或 `sprint_*_history.jsonl`。
4. 第一次构建 Mod 时确认 C# 改动能编译通过。
5. 如果 vLLM 启动失败，查看 `/content/vllm.log` 的最后几十行。
