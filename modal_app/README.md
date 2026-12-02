# Modal 云端并行无头与训练验证指南

本目录用于在 **Modal** 上运行大规模 Linux `.NET 9` 无头并行跑局与 GPU 模型训练。

## 首次准备步骤（在本地终端执行）

1. 安装并登录 Modal CLI（需要 Python 3.11+ 或 `uv`/`pipx`）：
   ```bash
   pip install modal
   modal setup
   ```
2. 将本地提取并打好无头补丁的 **x86_64** 游戏依赖上传到你的**私有 Modal Volume**（不会公开，不进 Git 仓库）：
   > **Apple Silicon Mac 注意**：Modal 云端默认运行 Linux `amd64 (x86_64)` 容器，因此上传前请从 Steam 目录下的 `data_sts2_macos_x86_64` 提取并 Patch 到 `gamebin_x64/patched`（Windows 笔记本默认即为 x86_64，直接上传 `gamebin/patched` 即可）：
   ```bash
   # Apple Silicon Mac 先生成 x86_64 版本：
   python3 scripts/import_game.py \
     --game-dir "$HOME/Library/Application Support/Steam/steamapps/common/Slay the Spire 2/SlayTheSpire2.app/Contents/Resources/data_sts2_macos_x86_64" \
     --out-dir gamebin_x64
   dotnet run --project src/Sts2Patcher/Sts2Patcher.csproj -- gamebin_x64/raw gamebin_x64/patched

   modal volume create sts2-gamebin
   modal volume put -f sts2-gamebin gamebin_x64/patched /patched
   modal volume put -f sts2-gamebin gamebin/localization_eng /localization_eng
   modal volume put -f sts2-gamebin gamebin/localization_zhs /localization_zhs
   modal volume put -f sts2-gamebin data/meta /meta
   ```
3. 运行云端 200 局并行 A10 Ironclad 压测验证：
   ```bash
   modal run modal_app/train_modal.py --num-games 200 --workers 20 --ascension 10
   ```
