using System.Text;
using HarmonyLib;
using MegaCrit.Sts2.Core.Combat;
using MegaCrit.Sts2.Core.Entities.Cards;
using MegaCrit.Sts2.Core.Logging;
using MegaCrit.Sts2.Core.Modding;
using MegaCrit.Sts2.Core.Nodes;
using MegaCrit.Sts2.Core.Nodes.Screens.CardSelection;
using MegaCrit.Sts2.Core.Rooms;
using MegaCrit.Sts2.Core.Runs;

namespace Sts2AssistantMod;

/// <summary>
/// Entry point for the Slay the Spire 2 No-SL AI Assistant Mod.
/// Wires native [ModInitializer], pure C# NeuralValueEngine (.sts2w), Harmony UI hooks,
/// RoomEntered/RoomExited scene advice (Card Rewards, Shop, Rest Site, Map, Combat),
/// No-SL / SL mode toggle, dynamic slang ratings, and post-run Markdown review logging.
/// </summary>
[ModInitializer(nameof(Initialize))]
public static class AssistantModEntry
{
    public static ModSettings Settings { get; private set; } = new();
    public static RatingFormatter Formatter { get; private set; } = new(new List<RatingTierRule>());
    internal static AssistantOverlayHud? ActiveHud { get; set; }
    internal static RunState? CurrentRunState { get; private set; }

    private static string _modDir = ".";
    private static string _settingsPath = "settings.json";
    private static readonly List<string> _runReviewLines = new();
    private static bool _hooksRegistered;

    public static void Initialize()
    {
        _modDir = Path.GetDirectoryName(typeof(AssistantModEntry).Assembly.Location) ?? ".";
        _settingsPath = Path.Combine(_modDir, "settings.json");
        var labelsPath = Path.Combine(_modDir, "rating_labels.json");
        var weightsPath = Path.Combine(_modDir, "entity_value.sts2w");

        Settings = ModSettings.LoadOrDefault(_settingsPath);
        if (File.Exists(labelsPath))
        {
            Formatter = RatingFormatter.LoadFromJson(labelsPath);
        }

        try
        {
            InGameEvaluator.NeuralEngine = NeuralValueEngine.TryLoad(weightsPath);
            if (InGameEvaluator.NeuralEngine != null)
            {
                Log.Info(
                    $"[STS2-AI-Assistant] Loaded NeuralValueEngine from {weightsPath} " +
                    $"(global={InGameEvaluator.NeuralEngine.GlobalDim}, d={InGameEvaluator.NeuralEngine.DModel})");
            }
        }
        catch (Exception ex)
        {
            Log.Warn($"[STS2-AI-Assistant] Failed to load neural weights ({weightsPath}): {ex.Message}");
        }

        if (!_hooksRegistered)
        {
            RunManager.Instance.RunStarted += OnRunStarted;
            RunManager.Instance.RoomEntered += OnRoomEntered;
            RunManager.Instance.RoomExited += OnRoomExited;
            CombatManager.Instance.TurnStarted += _ => ActiveHud?.RefreshCombatSummary();
            _hooksRegistered = true;
        }

        var harmony = new Harmony("com.sts2mod.nosl_ai_assistant");
        harmony.PatchAll(typeof(AssistantModEntry).Assembly);

        Log.Info(
            $"[STS2-AI-Assistant] Initialized v0.2.0 | Engine={(InGameEvaluator.NeuralEngine != null ? "Neural" : "Analytical")} | " +
            $"AssistMode={Settings.AssistMode} | ShowDimensions={Settings.ShowDimensionBreakdown}");
    }

    public static void SaveSettings() => Settings.Save(_settingsPath);

    private static void OnRunStarted(RunState runState)
    {
        CurrentRunState = runState;
        _runReviewLines.Clear();
        _runReviewLines.Add($"# 杀戮尖塔2 对局复盘日志 ({DateTime.Now:yyyy-MM-dd HH:mm:ss})");
        _runReviewLines.Add(
            $"- 模式: {runState.GameMode} | 进阶: A{runState.AscensionLevel} | 玩家数: {runState.Players.Count} | " +
            $"辅助档位: {Settings.AssistMode} | 引擎: {(InGameEvaluator.NeuralEngine != null ? "Neural" : "Analytical")}");
        _runReviewLines.Add("");
    }

    private static void OnRoomEntered()
    {
        try
        {
            var runState = CurrentRunState;
            var player = runState?.Players?.FirstOrDefault();
            if (runState == null || player == null || ActiveHud == null) return;

            var room = runState.CurrentRoom;
            if (room is MerchantRoom)
            {
                var inv = RunManager.Instance.MerchantSynchronizer?.GetLocalInventory();
                if (inv != null)
                {
                    var (baseEval, items) = InGameEvaluator.RateShop(runState, player, inv, Formatter);
                    ActiveHud.ShowShopRecommendations(baseEval, player.Gold, items);
                    RecordShop(runState, player.Gold, items);
                }
            }
            else if (room is RestSiteRoom)
            {
                var (baseEval, rec) = InGameEvaluator.RateRestSite(runState, player, Formatter);
                ActiveHud.ShowRestSiteRecommendations(baseEval, rec);
                RecordRestSite(runState, rec);
            }
            else if (room is MapRoom)
            {
                var deck = player.Deck?.Cards?.Where(c => c != null).ToList() ?? new();
                var eval = InGameEvaluator.EvaluateDeck(runState, player, deck);
                var branches = InGameEvaluator.RateMapBranches(runState, player);
                if (branches.Count > 0) ActiveHud.ShowMapRecommendations(eval, branches);
            }
            else
            {
                ActiveHud.RefreshCombatSummary();
            }
        }
        catch (Exception ex)
        {
            Log.Warn($"[STS2-AI-Assistant] OnRoomEntered error: {ex.Message}");
        }
    }

    private static void OnRoomExited()
    {
        try
        {
            var runState = CurrentRunState;
            var player = runState?.Players?.FirstOrDefault();
            if (runState == null || player == null || ActiveHud == null) return;

            var deck = player.Deck?.Cards?.Where(c => c != null).ToList() ?? new();
            var eval = InGameEvaluator.EvaluateDeck(runState, player, deck);
            var branches = InGameEvaluator.RateMapBranches(runState, player);
            if (branches.Count > 0) ActiveHud.ShowMapRecommendations(eval, branches);
        }
        catch { }
    }

    internal static void RecordCardReward(RunState runState, DeckEvalResult baseEval, List<CardOptionRating> ratings)
    {
        if (!Settings.AutoExportReviewLog) return;
        _runReviewLines.Add($"## Act {runState.CurrentActIndex + 1} Floor {runState.ActFloor} · 选牌评级 (基准胜率 {baseEval.ExpectedWinRate * 100.0:F1}%)");
        foreach (var r in ratings.OrderByDescending(x => x.DeltaWinRate))
            _runReviewLines.Add($"- `{r.CardTitle}` (`{r.CardId}`) → **{r.Badge}**");
        _runReviewLines.Add("");
    }

    private static void RecordShop(RunState runState, int gold, List<ShopRecommendation> items)
    {
        if (!Settings.AutoExportReviewLog) return;
        _runReviewLines.Add($"## Act {runState.CurrentActIndex + 1} Floor {runState.ActFloor} · 商店 ({gold}G)");
        foreach (var it in items.Take(4))
            _runReviewLines.Add($"- {it.Label} ({it.Note}) → **{it.Badge}**");
        _runReviewLines.Add("");
    }

    private static void RecordRestSite(RunState runState, RestRecommendation rec)
    {
        if (!Settings.AutoExportReviewLog) return;
        _runReviewLines.Add($"## Act {runState.CurrentActIndex + 1} Floor {runState.ActFloor} · 火堆");
        _runReviewLines.Add($"- 建议: {rec.Reason}");
        foreach (var u in rec.TopUpgrades)
            _runReviewLines.Add($"  - 升级 `{u.CardTitle}` → **{u.Badge}**");
        _runReviewLines.Add("");
    }

    internal static void FlushReviewLog(bool victory)
    {
        if (!Settings.AutoExportReviewLog || _runReviewLines.Count == 0) return;
        try
        {
            var reviewDir = Path.Combine(_modDir, "reviews");
            Directory.CreateDirectory(reviewDir);
            var outcome = victory ? "VICTORY" : "DEFEAT";
            var outFile = Path.Combine(reviewDir, $"run_{DateTime.Now:yyyyMMdd_HHmmss}_{outcome}.md");
            _runReviewLines.Add($"---\n**最终结果**: {outcome}");
            File.WriteAllText(outFile, string.Join("\n", _runReviewLines), Encoding.UTF8);
            Log.Info($"[STS2-AI-Assistant] Exported post-run review log -> {outFile}");
        }
        catch (Exception ex)
        {
            Log.Warn($"[STS2-AI-Assistant] Failed to write review log: {ex.Message}");
        }
    }
}

[HarmonyPatch(typeof(NRun), nameof(NRun._Ready))]
internal static class PatchNRunReady
{
    private static void Postfix(NRun __instance)
    {
        try
        {
            var hud = new AssistantOverlayHud();
            __instance.AddChild(hud);
            AssistantModEntry.ActiveHud = hud;
            hud.RefreshCombatSummary();
            Log.Info("[STS2-AI-Assistant] Attached overlay HUD to NRun.");
        }
        catch (Exception ex)
        {
            Log.Warn($"[STS2-AI-Assistant] Failed to attach HUD: {ex.Message}");
        }
    }
}

[HarmonyPatch(typeof(NCardRewardSelectionScreen), nameof(NCardRewardSelectionScreen.ShowScreen))]
internal static class PatchCardRewardShowScreen
{
    private static void Postfix(IReadOnlyList<CardCreationResult> options)
    {
        try
        {
            var runState = AssistantModEntry.CurrentRunState;
            var player = runState?.Players?.FirstOrDefault();
            if (runState == null || player == null || options == null || options.Count == 0)
                return;

            var cards = options.Where(o => o?.Card != null).Select(o => o.Card).ToList();
            if (cards.Count == 0) return;

            var (baseEval, ratings) = InGameEvaluator.RateCardOptions(
                runState, player, cards, AssistantModEntry.Formatter);

            AssistantModEntry.ActiveHud?.ShowCardRewardRatings(baseEval, ratings);
            AssistantModEntry.RecordCardReward(runState, baseEval, ratings);
        }
        catch (Exception ex)
        {
            Log.Warn($"[STS2-AI-Assistant] Card reward rating error: {ex.Message}");
        }
    }
}

[HarmonyPatch(typeof(NRun), nameof(NRun.ShowGameOverScreen))]
internal static class PatchRunGameOver
{
    private static void Prefix()
    {
        try
        {
            var runState = AssistantModEntry.CurrentRunState;
            var player = runState?.Players?.FirstOrDefault();
            var victory = player?.Creature != null && !player.Creature.IsDead;
            AssistantModEntry.FlushReviewLog(victory);
        }
        catch { }
    }
}
