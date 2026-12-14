# Brain v9.07：LLM 卡牌语义（A）+ 流派一致探索（B）

目标：解决 Stage B 选牌塌缩到固定套路的问题。腐化、壁垒、黑暗之拥这类能力卡选取率接近 0%，原因有两个：

- **模型看不到卡牌文字**：网络只能看到 64 维卡牌 ID 向量和 28 维数值特征，`desc_en` 里的规则文本从未进入模型。
- **探索凑不成流派**：现有探索是每次选牌独立的均匀 `eps`，十几次选牌里很难连续押同一方向。

| 部分 | 做什么 | 是否需要 LLM | 对现有模型的影响 |
|---|---|---|---|
| **A1** `scripts/build_card_semantics.py` | 离线让 LLM 给每张卡打分：25 个角色维度 + 每个流派的契合度，0–10 分 | 需要，一次性，约 260 张卡（Ironclad 卡池 + 无色、诅咒、状态等） | 无 |
| **A2** 模型零冲击接入 | 新增固定语义表 `card_sem_table` 和两个**零初始化**的投影层，挂上后输出**逐位不变** | 不需要（读取 A1 的产物） | Stage B 只训练 `card_sem_macro_proj`；战斗 logits 逐位不变 |
| **B** 流派一致探索 | 每局开局为部分双胞胎分配一个固定流派目标；选卡奖励时，均匀 `eps` 换成 `softmax(β·契合度)` 先验 | 可选：有 A1 用 LLM 打出的契合度，没有就用 `configs/card_archetypes.json` 里的核心卡列表 | 只改变行为策略；重要性采样修正（`beh_logp`）是精确的 |

## 0. 一键流程：Qwen4-35B-A3B → 卡牌语义 → Stage B 训练（推荐）

`scripts/run_colab_v9_07_llm_pipeline.py` 会把第 1–3 节的步骤串成一条命令。每一步如果产物已经存在就跳过，所以 Colab 掉线后重跑即可续上。

- **运行时**：H100 80GB，并打开 High-RAM。
  - Qwen4-35B-A3B-FP8 的权重要占 39.7 GB 显存，另外 20.5 GB 的 N-gram 表放在内存里。
  - vLLM 官方 recipe 只列了 Hopper/Blackwell 架构的卡。L4 和 A100-40GB 放不下；A100-80GB 没有测试过。
- **vLLM**：需要 0.36+ 的 nightly 版本，脚本会装在独立的 venv 里，不影响训练用的 torch。
  - 启动参数按官方 recipe 的纯文本 + 推理配置：`--language-model-only --reasoning-parser qwen4 --kv-cache-dtype nvfp4`。
  - 首次启动会编译 FlashInfer 内核，可能要十几分钟。
- **采样**：用 Qwen4 官方推荐的非思考参数（`reasoning_effort=off`、`temperature=0.7`、`top_p=0.8`、`top_k=20`）。
  - 故意**没有**加官方推荐的 `presence_penalty=1.5`，因为它会压低 JSON 中重复出现的数字。
- **持久化**：语义文件、报告和 LLM 回答缓存都会推送到你的 HF 私有数据集 `semantics/` 目录下。
- **训练**：之后自动转交 `run_colab_v9_macro_ladder.py`，默认 `STS2_RUN_TAG=v9_07_sem_arch`、`STS2_ARCH_EXPLORE_FRAC=0.67`。

```python
import os
from google.colab import userdata
os.environ["HF_TOKEN"] = userdata.get("HF_TOKEN")
os.environ["STS2_HF_REPO"] = userdata.get("STS2_HF_REPO")
!curl -sSL https://raw.githubusercontent.com/FlickYan/sts2-conquistador/claude/gracious-ptolemy-4jwzu5/scripts/run_colab_v9_07_llm_pipeline.py -o /content/run_v907.py && python3 /content/run_v907.py
```

- 想先看报告再训练：设 `STS2_LLM_ONLY=1`。
- 没有 H100：设 `STS2_SKIP_LLM=1`，只开 B，在 L4 上就能跑。

## 1. 手动在 Colab 上启动 Qwen（训练暂停期间，GPU 空闲）

```bash
pip install -U vllm
```

把 `<MODEL>` 换成你要用的 Qwen 35B 的 HuggingFace 仓库名。
L4 只有 24GB 显存：35B 的稠密模型需要 4bit（AWQ/GPTQ）版本；如果是 MoE（例如总参数 35B、激活约 3B），速度会快很多。
A100 80GB 或 H100 可以直接跑 BF16 或 FP8。

```bash
nohup vllm serve <MODEL> --max-model-len 8192 --gpu-memory-utilization 0.90 --enable-prefix-caching --port 8000 > vllm.log 2>&1 &
```

```bash
until curl -s http://127.0.0.1:8000/v1/models > /dev/null; do sleep 5; done; curl -s http://127.0.0.1:8000/v1/models
```

## 2. 生成卡牌语义（A1）

先看一眼提示词（不需要服务器）：

```bash
python3 scripts/build_card_semantics.py --dry-run
```

正式生成（每张卡 3 次采样取平均；支持断点续跑，缓存在 `data/semantics/card_semantics.cache.jsonl`）：

```bash
python3 scripts/build_card_semantics.py --base-url http://127.0.0.1:8000/v1 --model <MODEL> --characters Ironclad --samples 3 --concurrency 32
```

- 对 Qwen3 这类混合思考模型，脚本默认关闭思考模式（`enable_thinking=false`），并用 `json_schema` 约束输出格式。
- `--thinking` 会打开思考模式：质量可能更好，但慢很多。
- 服务端不支持结构化输出时，加 `--no-guided`。
- `--lang zh` 会改用中文卡牌描述写提示词。

**一定要人工看一遍** `data/semantics/card_semantics_report.md`：里面有每个流派的 Top 15 卡、整体强度排名，以及多次采样最不一致的卡。如果 LLM 明显套用了 1 代的经验或者打分离谱，就调整 `configs/card_archetypes.json` 里的流派描述，或者换模型后重跑。

可选：额外加文本向量（需要单独起一个 embedding 模型，例如 Qwen3-Embedding-0.6B，端口 8001。vLLM 的 embedding 启动参数随版本不同，见 vLLM 文档）：

```bash
python3 scripts/build_card_semantics.py --model <MODEL> --embed-base-url http://127.0.0.1:8001/v1 --embed-model Qwen/Qwen3-Embedding-0.6B --embed-dim 16
```

做完后**停掉 vLLM，释放显存给训练**，并把 `data/semantics/card_semantics.json` 提交进仓库（或者上传到 HF），训练机才能读到：

```bash
pkill -f "vllm serve"
```

其他角色：去掉 `configs/card_archetypes.json` 里该角色的条目，加 `--characters Silent --discover-archetypes`，LLM 会先提出 5–6 个流派，写进输出文件供你审核。

## 3. 训练（Stage B v9.07）

**注意**：一定要换一个新的 `STS2_RUN_TAG`，否则会从 HF 上续跑旧的 v9.06 状态。

```bash
STS2_GIT_BRANCH=claude/gracious-ptolemy-4jwzu5 STS2_RUN_TAG=v9_07_sem_arch STS2_SEMANTICS=data/semantics/card_semantics.json STS2_ARCH_EXPLORE_FRAC=0.67 python3 scripts/run_colab_v9_macro_ladder.py
```

| 环境变量 / 参数 | 默认值 | 含义 |
|---|---|---|
| `STS2_SEMANTICS` / `--semantics` | 空 | A：挂载语义表（零冲击）；同时作为 B 的流派先验 |
| `STS2_ARCH_EXPLORE_FRAC` / `--arch-explore-frac` | 0（关闭） | B：每组双胞胎中分配流派目标的比例。`0.67` 即 6 个里 4 个，同一个种子上比较不同流派 |
| `--arch-eps` | 0.35 | 选卡奖励时流派先验的混合权重（训练过程中线性退火到一半） |
| `--arch-beta` | 6.0 | 先验的锐度 |
| `--arch-skip-score` | 0.45 | "跳过"选项的契合度。调高会让探索局更常跳过与流派无关的卡 |
| `--no-attach-semantics` | — | 只把语义当 B 的先验用，不改模型 |

日志里每轮会多一项 `arch={...}`，显示每个流派目标的胜场和平均层数。`sprint_*_history.jsonl` 里也记录了这些数据。这是判断"哪个流派在当前战斗水平下能赢"的直接证据。

其他训练器（v8 arena / ExIt / GRPO）也能用语义表：先做一次离线手术，再把产出的检查点当 init 传进去：

```bash
python3 scripts/attach_card_semantics.py --ckpt runs/x_best.pt --out runs/x_best_sem.pt --semantics data/semantics/card_semantics.json
```

## 4. 导出到游戏 Mod

`scripts/export_policy_for_mod.py` 会自动把语义投影**折叠进** `card_emb.weight`（结果精确一致）。如果宏观适配器已经训练过，会额外导出 `card_emb_macro_delta.weight`，C# 引擎在非战斗时把它加到卡牌候选上（`EntityPolicyEngine.cs` 已做对应修改）。导出文件里不再有矩阵形式的语义参数。

## 5. 建议的对照实验

固定 200 局 A10 留出种子，同样的 iters 数，分三组跑：

1. **基线**：v9.06 原配置；
2. **只开 B**：`STS2_ARCH_EXPLORE_FRAC=0.67`，不设 `STS2_SEMANTICS`，用核心卡列表作先验；
3. **A + B**：同时设置两者。

200 局在胜率约 15% 时标准误约 ±2.5 个百分点，相差不到 5 个百分点时不要下结论。可以看 `arch={...}` 和能力卡选取分布作为辅助证据。
