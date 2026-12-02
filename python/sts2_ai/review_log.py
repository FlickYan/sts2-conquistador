"""Post-run review log exporter (JSON + human-readable Markdown with slang & 6-dim breakdown)."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def export_review_report(
    seed: str,
    character: str,
    ascension: int,
    victory: bool,
    final_act: int,
    final_floor: int,
    events: list[dict[str, Any]],
    out_dir: Path,
    include_dimensions: bool = True,
) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / f"{seed}_review.json"
    md_path = out_dir / f"{seed}_review.md"

    payload = {
        "seed": seed,
        "character": character,
        "ascension": ascension,
        "victory": victory,
        "final_act": final_act,
        "final_floor": final_floor,
        "events": events,
    }
    json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    outcome = "VICTORY (通关)" if victory else f"DEFEAT (阵亡于 Act {final_act} Floor {final_floor})"
    lines = [
        f"# 杀戮尖塔2 No-SL 对局复盘报告 — `{seed}`",
        "",
        f"- **角色 / 进阶**：{character} · A{ascension}（严格 No-SL）",
        f"- **结果**：{outcome}",
        f"- **关键宏观决策数**：{len(events)}",
        "",
        "## 逐层宏观决策与动态评级复盘",
        "",
    ]

    for ev in events:
        etype = ev.get("type")
        act = ev.get("act")
        floor = ev.get("floor")
        base_wr = ev.get("base_wr", 0.0) * 100.0
        if etype == "card_reward":
            lines.append(f"### Act {act} Floor {floor} · 选牌奖励（当前基准预期胜率 `{base_wr:.1f}%`）")
            lines.append(f"- **实际选择**：`{ev.get('chosen')}`")
            for opt in ev.get("options", []):
                line = f"  - `{opt['label']}` → **{opt['badge']}**"
                if include_dimensions and opt.get("dim_deltas"):
                    top_dims = sorted(opt["dim_deltas"].items(), key=lambda kv: abs(kv[1]), reverse=True)[:3]
                    dim_str = ", ".join(f"{k}:{v*100:+.1f}" for k, v in top_dims)
                    line += f"  *(维度变化: {dim_str})*"
                lines.append(line)
            lines.append("")
        elif etype == "map_select":
            lines.append(f"### Act {act} Floor {floor} · 路线分支（基准预期胜率 `{base_wr:.1f}%`）")
            lines.append(f"- **实际选择**：`{ev.get('chosen')}`")
            opts_str = " | ".join(f"`{o['label']}` ({o['path_score']})" for o in ev.get("options", []))
            lines.append(f"  - 候选路径综合分：{opts_str}")
            lines.append("")

    md_path.write_text("\n".join(lines), encoding="utf-8")
    return md_path
