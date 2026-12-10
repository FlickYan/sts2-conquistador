using System.Runtime.CompilerServices;
using System.Text;
using HarmonyLib;
using MegaCrit.Sts2.Core.CardSelection;
using MegaCrit.Sts2.Core.Combat;
using MegaCrit.Sts2.Core.Entities.Cards;
using MegaCrit.Sts2.Core.Entities.Players;
using MegaCrit.Sts2.Core.Logging;
using MegaCrit.Sts2.Core.Map;
using MegaCrit.Sts2.Core.Modding;
using MegaCrit.Sts2.Core.Models;
using MegaCrit.Sts2.Core.Multiplayer.Game;
using MegaCrit.Sts2.Core.Nodes;
using MegaCrit.Sts2.Core.Nodes.Cards.Holders;
using MegaCrit.Sts2.Core.Nodes.Combat;
using MegaCrit.Sts2.Core.Nodes.Events.Custom;
using MegaCrit.Sts2.Core.Nodes.Rooms;
using MegaCrit.Sts2.Core.Nodes.Screens;
using MegaCrit.Sts2.Core.Nodes.Screens.Capstones;
using MegaCrit.Sts2.Core.Nodes.Screens.CardSelection;
using MegaCrit.Sts2.Core.Nodes.Screens.Map;
using MegaCrit.Sts2.Core.Nodes.Screens.Overlays;
using MegaCrit.Sts2.Core.Rewards;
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
    private static string _lastLoggedEventKey = "";
    // Tracks active overlay selection screens (card reward / deck select / relic / bundle / rewards)
    // so opening/closing Settings, Pause Menu, Deck View, Map, or toggling No-SL restores the advice!
    private static readonly ConditionalWeakTable<object, Action> _overlayAdviceMap = new();

    internal static void RegisterOverlayAdvice(object? screen, Action replay)
    {
        try
        {
            var key = screen ?? NOverlayStack.Instance?.Peek();
            if (key == null) return;
            _overlayAdviceMap.AddOrUpdate(key, replay);
        }
        catch { }
    }

    internal static bool TryReplayTopOverlayAdvice()
    {
        try
        {
            var top = NOverlayStack.Instance?.Peek();
            if (top != null && _overlayAdviceMap.TryGetValue(top, out var replay))
            {
                replay();
                return true;
            }
        }
        catch { }
        return false;
    }

    internal static RunState? GetLiveRunState()
    {
        if (CurrentRunState != null) return CurrentRunState;
        try
        {
            var live = RunManager.Instance?.DebugOnlyGetState();
            if (live != null) CurrentRunState = live;
            return live;
        }
        catch
        {
            return null;
        }
    }

    public static void Initialize()
    {
        _modDir = Path.GetDirectoryName(typeof(AssistantModEntry).Assembly.Location) ?? ".";
        _settingsPath = Path.Combine(_modDir, "settings.json");
        var labelsPath = Path.Combine(_modDir, "rating_labels.json");
        var ancientRulesPath = Path.Combine(_modDir, "ancient_rules.json");
        var bossRulesPath = Path.Combine(_modDir, "boss_counter_rules.json");
        var policyWeightsPath = Path.Combine(_modDir, "policy.sts2w");
        if (!File.Exists(policyWeightsPath))
            policyWeightsPath = Path.Combine(_modDir, "v4_policy.sts2w");
        var weightsPath = Path.Combine(_modDir, "entity_value.sts2w");

        Settings = ModSettings.LoadOrDefault(_settingsPath);
        if (File.Exists(labelsPath))
        {
            Formatter = RatingFormatter.LoadFromJson(labelsPath);
        }
        AncientBlessingEvaluator.LoadRules(ancientRulesPath);
        ActStrategyPlanner.LoadRules(bossRulesPath);
        Log.Info(
            $"[STS2-AI-Assistant] Loaded {AncientBlessingEvaluator.Rules.Relics.Count} Ancient rules & " +
            $"{ActStrategyPlanner.Rules.Bosses.Count} Boss counter rules");

        try
        {
            InGameEvaluator.PolicyEngine = EntityPolicyEngine.TryLoad(policyWeightsPath);
            if (InGameEvaluator.PolicyEngine != null)
            {
                Log.Info(
                    $"[STS2-AI-Assistant] Loaded EntityPolicyEngine [{InGameEvaluator.PolicyEngine.ModelTag}] from {policyWeightsPath} " +
                    $"(d={InGameEvaluator.PolicyEngine.DModel}, layers={InGameEvaluator.PolicyEngine.NLayers}, heads={InGameEvaluator.PolicyEngine.NHeads}, v5Gates={InGameEvaluator.PolicyEngine.HasV5Gates})");
            }
        }
        catch (Exception ex)
        {
            Log.Warn($"[STS2-AI-Assistant] Failed to load policy weights ({policyWeightsPath}): {ex.Message}");
        }

        try
        {
            InGameEvaluator.NeuralEngine = NeuralValueEngine.TryLoad(weightsPath);
            if (InGameEvaluator.NeuralEngine != null)
            {
                Log.Info(
                    $"[STS2-AI-Assistant] Loaded fallback NeuralValueEngine from {weightsPath} " +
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

        string activeBrain = InGameEvaluator.PolicyEngine != null
            ? InGameEvaluator.PolicyEngine.ModelTag
            : (InGameEvaluator.NeuralEngine != null ? "V2-Value" : "Analytical");
        Log.Info(
            $"[STS2-AI-Assistant] Initialized v0.5.0 | Brain={activeBrain} | " +
            $"AssistMode={Settings.AssistMode} | ShowDimensions={Settings.ShowDimensionBreakdown}");
    }

    public static void SaveSettings() => Settings.Save(_settingsPath);

    private static void OnRunStarted(RunState runState)
    {
        CurrentRunState = runState;
        _lastLoggedEventKey = "";
        ActStrategyPlanner.ResetRunTracking();
        RunDecisionTracker.Reset();
        MapRouteDrawer.ResetSignature();
        LastBestMapPath = null;
        _runReviewLines.Clear();
        _runReviewLines.Add($"# 杀戮尖塔2 对局复盘日志 ({DateTime.Now:yyyy-MM-dd HH:mm:ss})");
        string brainName = InGameEvaluator.PolicyEngine?.ModelTag
            ?? (InGameEvaluator.NeuralEngine != null ? "V2-Value" : "Analytical");
        _runReviewLines.Add(
            $"- 模式: {runState.GameMode} | 进阶: A{runState.AscensionLevel} | 玩家数: {runState.Players.Count} | " +
            $"辅助档位: {Settings.AssistMode} | 策略版本: {brainName}");
        _runReviewLines.Add("");
    }

    private static void OnRoomEntered() => RefreshCurrentRoom();

    internal static void RefreshCurrentRoom()
    {
        try
        {
            if (TryReplayTopOverlayAdvice()) return;

            var runState = GetLiveRunState();
            var player = runState?.Players?.FirstOrDefault();
            if (runState == null || player == null || ActiveHud == null) return;

            if (runState.IsGameOver || RunManager.Instance?.IsGameOver == true)
            {
                bool victory = player.Creature != null && !player.Creature.IsDead;
                ShowPostRunCelebration(runState, player, victory, isArchitectRoom: false);
                return;
            }

            var room = runState.CurrentRoom;
            if (room is MerchantRoom)
            {
                var inv = RunManager.Instance?.MerchantSynchronizer?.GetLocalInventory();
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
                RunDecisionTracker.SetPendingRestSite(rec.PreferRest);
                ActiveHud.ShowRestSiteRecommendations(baseEval, rec);
                RecordRestSite(runState, rec);
            }
            else if (room is EventRoom eventRoom)
            {
                var ev = RunManager.Instance?.EventSynchronizer?.GetLocalEvent() ?? eventRoom.LocalMutableEvent;
                if (ev != null)
                {
                    OnEventOptionsUpdated(ev);
                }
                else
                {
                    ActiveHud.RefreshCombatSummary();
                }
            }
            else if (room is MapRoom)
            {
                var deck = player.Deck?.Cards?.Where(c => c != null).ToList() ?? new();
                var eval = InGameEvaluator.EvaluateDeck(runState, player, deck);
                var bossRep = ActStrategyPlanner.AnalyzeBossStrategy(runState, player, eval);
                var (headerNote, planned) = ActStrategyPlanner.PlanActRoutes(runState, player, eval, bossRep);
                if (planned.Count > 0)
                {
                    RunDecisionTracker.SetPendingMapBranches(planned);
                    ActiveHud.ShowPlannedMapRecommendations(eval, bossRep, headerNote, planned);
                }
            }
            else
            {
                ActiveHud.RefreshCombatSummary();
            }
        }
        catch (Exception ex)
        {
            Log.Warn($"[STS2-AI-Assistant] RefreshCurrentRoom error: {ex.Message}");
        }
    }

    internal static void ShowPostRunCelebration(RunState runState, Player player, bool victory, bool isArchitectRoom)
    {
        try
        {
            if (ActiveHud == null) return;
            var summary = PostRunCelebrationBuilder.Build(runState, player, victory, isArchitectRoom);
            ActiveHud.ShowPostRunSummary(summary);
        }
        catch (Exception ex)
        {
            Log.Warn($"[STS2-AI-Assistant] Post-run celebration error: {ex.Message}");
        }
    }

    internal static void OnEventOptionsUpdated(EventModel? ev)
    {
        try
        {
            if (TryReplayTopOverlayAdvice()) return;

            var runState = GetLiveRunState();
            var player = runState?.Players?.FirstOrDefault();
            if (runState == null || player == null || ActiveHud == null) return;

            // Post-Act-3 Victory Architect room: celebrate with run stats, native badges & quips instead of option ratings!
            if (PostRunCelebrationBuilder.IsArchitectEvent(ev))
            {
                ShowPostRunCelebration(runState, player, victory: true, isArchitectRoom: true);
                return;
            }

            if (ev == null || ev.IsFinished)
            {
                ActiveHud.RefreshCombatSummary();
                return;
            }

            var (baseEval, evTitle, isAncient, mapSummary, options) = AncientBlessingEvaluator.RateEventOptions(runState, player, ev, Formatter);
            if (options.Count == 0)
            {
                ActiveHud.RefreshCombatSummary();
                return;
            }

            RunDecisionTracker.SetPendingEvent(ev.Id.Entry, options);
            ActiveHud.ShowEventRecommendations(baseEval, evTitle, isAncient, mapSummary, options);

            string dedupKey = $"{runState.CurrentActIndex}:{runState.ActFloor}:{ev.Id}:{Settings.AssistMode}:{options.Count}:{string.Join(",", options.Select(o => o.Title))}";
            if (_lastLoggedEventKey != dedupKey)
            {
                _lastLoggedEventKey = dedupKey;
                RecordEvent(runState, evTitle, isAncient, options);
            }
        }
        catch (Exception ex)
        {
            Log.Warn($"[STS2-AI-Assistant] Event rating error: {ex.Message}");
        }
    }

    internal static void ShowLiveMapPlan()
    {
        try
        {
            var runState = GetLiveRunState();
            var player = runState?.Players?.FirstOrDefault();
            if (runState == null || player == null || ActiveHud == null) return;

            var deck = player.Deck?.Cards?.Where(c => c != null).ToList() ?? new();
            var eval = InGameEvaluator.EvaluateDeck(runState, player, deck);
            var bossRep = ActStrategyPlanner.AnalyzeBossStrategy(runState, player, eval);
            var (headerNote, planned) = ActStrategyPlanner.PlanActRoutes(runState, player, eval, bossRep);
            if (planned.Count > 0)
            {
                RunDecisionTracker.SetPendingMapBranches(planned);
                LastBestMapPath = planned[0].BestPath;
                ActiveHud.ShowPlannedMapRecommendations(eval, bossRep, headerNote, planned);
                if (Settings.AutoDrawMapRoute && planned[0].BestPath.Count > 0)
                    MapRouteDrawer.DrawRouteDeferred(runState, planned[0].BestPath, forceRedraw: false);
            }
            else
            {
                LastBestMapPath = null;
                var fallback = InGameEvaluator.RateMapBranches(runState, player);
                if (fallback.Count > 0) ActiveHud.ShowMapRecommendations(eval, fallback);
            }
        }
        catch (Exception ex)
        {
            Log.Warn($"[STS2-AI-Assistant] ShowLiveMapPlan error: {ex.Message}");
        }
    }

    internal static List<MegaCrit.Sts2.Core.Map.MapCoord>? LastBestMapPath;

    internal static void DrawRecommendedRouteNow()
    {
        try
        {
            var runState = GetLiveRunState();
            var player = runState?.Players?.FirstOrDefault();
            if (runState == null || player == null) return;
            if (LastBestMapPath == null || LastBestMapPath.Count == 0)
            {
                var deck = player.Deck?.Cards?.Where(c => c != null).ToList() ?? new();
                var eval = InGameEvaluator.EvaluateDeck(runState, player, deck);
                var bossRep = ActStrategyPlanner.AnalyzeBossStrategy(runState, player, eval);
                var (_, planned) = ActStrategyPlanner.PlanActRoutes(runState, player, eval, bossRep);
                if (planned.Count > 0) LastBestMapPath = planned[0].BestPath;
            }
            if (LastBestMapPath != null && LastBestMapPath.Count > 0)
                MapRouteDrawer.DrawRouteDeferred(runState, LastBestMapPath, forceRedraw: true);
        }
        catch (Exception ex)
        {
            Log.Warn($"[STS2-AI-Assistant] DrawRecommendedRouteNow error: {ex.Message}");
        }
    }

    internal static void OnCardChoicesPresented(IReadOnlyList<CardModel> cards, bool canSkip = true, object? screen = null, bool recordLog = true)
    {
        try
        {
            var runState = GetLiveRunState();
            var player = runState?.Players?.FirstOrDefault();
            if (runState == null || player == null || cards == null || cards.Count == 0) return;

            var valid = cards.Where(c => c != null).ToList();
            if (valid.Count == 0) return;

            if (screen != null)
                RegisterOverlayAdvice(screen, () => OnCardChoicesPresented(valid, canSkip, screen: null, recordLog: false));

            var (baseEval, ratings) = InGameEvaluator.RateCardOptions(runState, player, valid, Formatter, canSkip);
            if (recordLog && screen is NCardRewardSelectionScreen)
                RunDecisionTracker.SetPendingCardReward(ratings, canSkip);
            ActiveHud?.ShowCardRewardRatings(baseEval, ratings);
            if (recordLog)
                RecordCardReward(runState, baseEval, ratings);
        }
        catch (Exception ex)
        {
            Log.Warn($"[STS2-AI-Assistant] Card choices rating error: {ex.Message}");
        }
    }

    internal static void OnDeckSelectionPresented(IReadOnlyList<CardModel> cards, string mode, string header, object? screen = null)
    {
        try
        {
            var runState = GetLiveRunState();
            var player = runState?.Players?.FirstOrDefault();
            if (runState == null || player == null || cards == null || cards.Count == 0) return;

            var valid = cards.Where(c => c != null).ToList();
            if (valid.Count == 0) return;

            if (screen != null)
                RegisterOverlayAdvice(screen, () => OnDeckSelectionPresented(valid, mode, header, screen: null));

            var (baseEval, items) = InGameEvaluator.RateDeckCardSelection(runState, player, valid, mode, Formatter);
            ActiveHud?.ShowSelectionAdvice(baseEval, header, items);
        }
        catch (Exception ex)
        {
            Log.Warn($"[STS2-AI-Assistant] Deck selection rating error ({mode}): {ex.Message}");
        }
    }

    internal static (string Mode, string Header) InferSelectionMode(CardSelectorPrefs prefs, bool isCombat = false)
    {
        string prompt = "";
        try { prompt = AncientBlessingEvaluator.SafeLoc(prefs.Prompt).ToLowerInvariant(); } catch { }
        if (isCombat)
        {
            if (prompt.Contains("消耗") || prompt.Contains("exhaust"))
                return ("combat_exhaust", "消耗选牌推荐");
            if (prompt.Contains("弃") || prompt.Contains("丢") || prompt.Contains("discard"))
                return ("combat_discard", "弃牌推荐排序");
            if (prompt.Contains("升级") || prompt.Contains("upgrade"))
                return ("upgrade", "战斗升级推荐");
            return ("combat_tutor", "战斗检索/选牌推荐");
        }
        if (prompt.Contains("吞") || prompt.Contains("吸") || prompt.Contains("absorb"))
            return ("paels_tooth", "佩尔之牙 · 吞牌升级推荐");
        if (prompt.Contains("移除") || prompt.Contains("删除") || prompt.Contains("remove"))
            return ("remove", "删牌推荐排序");
        if (prompt.Contains("变化") || prompt.Contains("transform"))
            return ("transform", "变化牌推荐排序");
        if (prompt.Contains("升级") || prompt.Contains("锻造") || prompt.Contains("upgrade") || prompt.Contains("smith"))
            return ("upgrade", "升级推荐排序");
        if (prompt.Contains("附魔") || prompt.Contains("enchant"))
            return ("enchant", "附魔推荐排序");
        if (prompt.Contains("复制") || prompt.Contains("duplicate") || prompt.Contains("copy"))
            return ("duplicate", "复制牌推荐排序");
        return ("choose", "选牌推荐");
    }

    internal static void OnRewardsScreenPresented(RewardsSet? set, object? screen = null)
    {
        try
        {
            var runState = GetLiveRunState();
            var player = runState?.Players?.FirstOrDefault();
            if (runState == null || player == null || set == null) return;

            if (screen != null)
                RegisterOverlayAdvice(screen, () => OnRewardsScreenPresented(set, screen: null));

            var (baseEval, header, items) = EventAndRelicAdvisor.RateRewardsScreen(runState, player, set);
            if (items.Count > 0)
                ActiveHud?.ShowSelectionAdvice(baseEval, header, items);
        }
        catch (Exception ex)
        {
            Log.Warn($"[STS2-AI-Assistant] Rewards screen rating error: {ex.Message}");
        }
    }

    internal static void OnRelicChoicesPresented(IReadOnlyList<RelicModel>? relics, object? screen = null)
    {
        try
        {
            var runState = GetLiveRunState();
            var player = runState?.Players?.FirstOrDefault();
            if (runState == null || player == null || relics == null || relics.Count == 0) return;

            var valid = relics.Where(r => r != null).ToList();
            if (valid.Count == 0) return;

            if (screen != null)
                RegisterOverlayAdvice(screen, () => OnRelicChoicesPresented(valid, screen: null));

            var (baseEval, items) = EventAndRelicAdvisor.RateRelicChoices(runState, player, valid, Formatter);
            if (items.Count > 0)
                ActiveHud?.ShowSelectionAdvice(baseEval, "遗物选择推荐", items);
        }
        catch (Exception ex)
        {
            Log.Warn($"[STS2-AI-Assistant] Relic choices rating error: {ex.Message}");
        }
    }

    internal static void OnFakeMerchantPresented(NFakeMerchant? fm)
    {
        try
        {
            var runState = GetLiveRunState();
            var player = runState?.Players?.FirstOrDefault();
            if (runState == null || player == null || fm == null) return;

            var (baseEval, header, items) = EventAndRelicAdvisor.BuildFakeMerchantAdvice(runState, player, fm.Inventory?.Inventory);
            if (items.Count > 0)
                ActiveHud?.ShowSelectionAdvice(baseEval, header, items);
        }
        catch (Exception ex)
        {
            Log.Warn($"[STS2-AI-Assistant] FakeMerchant advice error: {ex.Message}");
        }
    }

    internal static void OnBundleChoicesPresented(IReadOnlyList<IReadOnlyList<CardModel>> bundles, object? screen = null)
    {
        try
        {
            var runState = GetLiveRunState();
            var player = runState?.Players?.FirstOrDefault();
            if (runState == null || player == null || bundles == null || bundles.Count == 0) return;

            if (screen != null)
                RegisterOverlayAdvice(screen, () => OnBundleChoicesPresented(bundles, screen: null));

            var (baseEval, items) = InGameEvaluator.RateCardBundles(runState, player, bundles, Formatter);
            ActiveHud?.ShowSelectionAdvice(baseEval, "牌包选择推荐", items);
        }
        catch (Exception ex)
        {
            Log.Warn($"[STS2-AI-Assistant] Bundle rating error: {ex.Message}");
        }
    }

    private static void OnRoomExited()
    {
        ShowLiveMapPlan();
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

    private static void RecordEvent(RunState runState, string eventTitle, bool isAncient, List<EventOptionRecommendation> options)
    {
        if (!Settings.AutoExportReviewLog) return;
        string kind = isAncient ? "先古之民" : "事件";
        _runReviewLines.Add($"## Act {runState.CurrentActIndex + 1} Floor {runState.ActFloor} · {kind} ({eventTitle})");
        foreach (var opt in options)
            _runReviewLines.Add($"- `{opt.Title}` ({opt.SharePercent:F0}%) → **{opt.Badge}** ({opt.Note})");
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
            if (RunDecisionTracker.TotalDecisions > 0)
            {
                double pct = (double)RunDecisionTracker.FollowedDecisions * 100.0 / RunDecisionTracker.TotalDecisions;
                _runReviewLines.Add($"**AI 一致率**: {pct:F1}% ({RunDecisionTracker.FollowedDecisions}/{RunDecisionTracker.TotalDecisions})");
            }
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
            AssistantModEntry.RefreshCurrentRoom();
            Log.Info("[STS2-AI-Assistant] Attached overlay HUD to NRun.");
        }
        catch (Exception ex)
        {
            Log.Warn($"[STS2-AI-Assistant] Failed to attach HUD: {ex.Message}");
        }
    }
}

[HarmonyPatch(typeof(NEventRoom), "SetOptions")]
internal static class PatchNEventRoomSetOptions
{
    private static void Postfix(EventModel eventModel)
    {
        AssistantModEntry.OnEventOptionsUpdated(eventModel);
    }
}

[HarmonyPatch(typeof(NEventRoom), "RefreshEventState")]
internal static class PatchNEventRoomRefreshEventState
{
    private static void Postfix(EventModel eventModel)
    {
        AssistantModEntry.OnEventOptionsUpdated(eventModel);
    }
}

[HarmonyPatch(typeof(NMapScreen), nameof(NMapScreen.Open))]
internal static class PatchNMapScreenOpen
{
    private static void Postfix()
    {
        AssistantModEntry.ShowLiveMapPlan();
    }
}

[HarmonyPatch(typeof(NMapScreen), nameof(NMapScreen.Close))]
internal static class PatchNMapScreenClose
{
    private static void Postfix()
    {
        AssistantModEntry.RefreshCurrentRoom();
    }
}

[HarmonyPatch(typeof(NOverlayStack), nameof(NOverlayStack.ShowOverlays))]
internal static class PatchNOverlayStackShowOverlays
{
    private static void Postfix()
    {
        AssistantModEntry.TryReplayTopOverlayAdvice();
    }
}

[HarmonyPatch(typeof(NOverlayStack), nameof(NOverlayStack.Remove))]
internal static class PatchNOverlayStackRemove
{
    private static void Postfix()
    {
        if (!AssistantModEntry.TryReplayTopOverlayAdvice())
            AssistantModEntry.RefreshCurrentRoom();
    }
}

[HarmonyPatch(typeof(NCapstoneContainer), nameof(NCapstoneContainer.Close))]
internal static class PatchNCapstoneContainerClose
{
    private static void Postfix()
    {
        AssistantModEntry.TryReplayTopOverlayAdvice();
    }
}

[HarmonyPatch(typeof(NCardRewardSelectionScreen), nameof(NCardRewardSelectionScreen.ShowScreen))]
internal static class PatchCardRewardShowScreen
{
    private static void Postfix(NCardRewardSelectionScreen __result, IReadOnlyList<CardCreationResult> options)
    {
        if (options == null || options.Count == 0) return;
        var cards = options.Where(o => o?.Card != null).Select(o => o.Card).ToList();
        AssistantModEntry.OnCardChoicesPresented(cards, canSkip: true, screen: __result);
    }
}

[HarmonyPatch(typeof(NChooseACardSelectionScreen), nameof(NChooseACardSelectionScreen.ShowScreen))]
internal static class PatchChooseACardShowScreen
{
    private static void Postfix(NChooseACardSelectionScreen __result, IReadOnlyList<CardModel> cards, bool canSkip)
    {
        if (cards != null && cards.Count > 0)
            AssistantModEntry.OnCardChoicesPresented(cards, canSkip, screen: __result);
    }
}

[HarmonyPatch(typeof(NRewardsScreen), nameof(NRewardsScreen.ShowScreen))]
internal static class PatchNRewardsScreenShowScreen
{
    private static void Postfix(NRewardsScreen __result, RewardsSet set)
    {
        AssistantModEntry.OnRewardsScreenPresented(set, screen: __result);
    }
}

[HarmonyPatch(typeof(NChooseARelicSelection), nameof(NChooseARelicSelection.ShowScreen))]
internal static class PatchNChooseARelicShowScreen
{
    private static void Postfix(NChooseARelicSelection __result, IReadOnlyList<RelicModel> relics)
    {
        AssistantModEntry.OnRelicChoicesPresented(relics, screen: __result);
    }
}

[HarmonyPatch(typeof(NCombatPileCardSelectScreen), nameof(NCombatPileCardSelectScreen.Create))]
internal static class PatchCombatPileSelectCreate
{
    private static void Postfix(NCombatPileCardSelectScreen __result, CardPile pile, CardSelectorPrefs prefs, Func<CardModel, bool>? filter)
    {
        if (pile?.Cards == null || pile.Cards.Count == 0) return;
        var filtered = filter != null
            ? pile.Cards.Where(c => c != null && filter(c)).ToList()
            : pile.Cards.Where(c => c != null).ToList();
        if (filtered.Count == 0) return;
        var (mode, header) = AssistantModEntry.InferSelectionMode(prefs, isCombat: true);
        AssistantModEntry.OnDeckSelectionPresented(filtered, mode, header, screen: __result);
    }
}

[HarmonyPatch(typeof(NPlayerHand), nameof(NPlayerHand.SelectCards))]
internal static class PatchPlayerHandSelectCards
{
    private static void Postfix(CardSelectorPrefs prefs, Func<CardModel, bool>? filter)
    {
        try
        {
            var player = AssistantModEntry.GetLiveRunState()?.Players?.FirstOrDefault();
            var handCards = player?.PlayerCombatState?.Hand?.Cards;
            if (handCards == null || handCards.Count == 0) return;
            var filtered = filter != null
                ? handCards.Where(c => c != null && filter(c)).ToList()
                : handCards.Where(c => c != null).ToList();
            if (filtered.Count == 0) return;
            var (mode, header) = AssistantModEntry.InferSelectionMode(prefs, isCombat: true);
            AssistantModEntry.OnDeckSelectionPresented(filtered, mode, header);
        }
        catch { }
    }
}

[HarmonyPatch(typeof(NFakeMerchant), "OpenInventory")]
internal static class PatchFakeMerchantOpen
{
    private static void Postfix(NFakeMerchant __instance)
    {
        AssistantModEntry.OnFakeMerchantPresented(__instance);
    }
}

[HarmonyPatch(typeof(NFakeMerchant), "AfterRoomIsLoaded")]
internal static class PatchFakeMerchantLoaded
{
    private static void Postfix(NFakeMerchant __instance)
    {
        AssistantModEntry.OnFakeMerchantPresented(__instance);
    }
}

[HarmonyPatch(typeof(NChooseABundleSelectionScreen), nameof(NChooseABundleSelectionScreen.ShowScreen))]
internal static class PatchChooseABundleShowScreen
{
    private static void Postfix(NChooseABundleSelectionScreen __result, IReadOnlyList<IReadOnlyList<CardModel>> bundles)
    {
        if (bundles != null && bundles.Count > 0)
            AssistantModEntry.OnBundleChoicesPresented(bundles, screen: __result);
    }
}

[HarmonyPatch(typeof(NSimpleCardSelectScreen), nameof(NSimpleCardSelectScreen.Create),
    new[] { typeof(IReadOnlyList<CardModel>), typeof(CardSelectorPrefs) })]
internal static class PatchSimpleCardSelectModels
{
    private static void Postfix(NSimpleCardSelectScreen __result, IReadOnlyList<CardModel> cards, CardSelectorPrefs prefs)
    {
        if (cards == null || cards.Count == 0) return;
        var (mode, header) = AssistantModEntry.InferSelectionMode(prefs);
        if (mode == "choose")
            AssistantModEntry.OnCardChoicesPresented(cards, canSkip: true, screen: __result);
        else
            AssistantModEntry.OnDeckSelectionPresented(cards, mode, header, screen: __result);
    }
}

[HarmonyPatch(typeof(NSimpleCardSelectScreen), nameof(NSimpleCardSelectScreen.Create),
    new[] { typeof(IReadOnlyList<CardCreationResult>), typeof(CardSelectorPrefs) })]
internal static class PatchSimpleCardSelectResults
{
    private static void Postfix(NSimpleCardSelectScreen __result, IReadOnlyList<CardCreationResult> cards, CardSelectorPrefs prefs)
    {
        if (cards == null || cards.Count == 0) return;
        var list = cards.Where(o => o?.Card != null).Select(o => o.Card).ToList();
        if (list.Count == 0) return;
        var (mode, header) = AssistantModEntry.InferSelectionMode(prefs);
        if (mode == "choose")
            AssistantModEntry.OnCardChoicesPresented(list, canSkip: true, screen: __result);
        else
            AssistantModEntry.OnDeckSelectionPresented(list, mode, header, screen: __result);
    }
}

[HarmonyPatch(typeof(NDeckCardSelectScreen), nameof(NDeckCardSelectScreen.Create))]
internal static class PatchDeckCardSelectCreate
{
    private static void Postfix(NDeckCardSelectScreen __result, IReadOnlyList<CardModel> cards, CardSelectorPrefs prefs)
    {
        if (cards == null || cards.Count == 0) return;
        var (mode, header) = AssistantModEntry.InferSelectionMode(prefs);
        var player = AssistantModEntry.GetLiveRunState()?.Players?.FirstOrDefault();
        if (mode == "paels_tooth" || (player != null && prefs.MinSelect >= 4 && EventAndRelicAdvisor.HasRelic(player, "PAELS_TOOTH")))
        {
            AssistantModEntry.OnDeckSelectionPresented(cards, "paels_tooth", "佩尔之牙 · 吞牌升级推荐", screen: __result);
            return;
        }
        if (mode == "choose") mode = "remove";
        AssistantModEntry.OnDeckSelectionPresented(cards, mode, header, screen: __result);
    }
}

[HarmonyPatch(typeof(NDeckUpgradeSelectScreen), nameof(NDeckUpgradeSelectScreen.ShowScreen))]
internal static class PatchDeckUpgradeShowScreen
{
    private static void Postfix(NDeckUpgradeSelectScreen __result, IReadOnlyList<CardModel> cards)
    {
        if (cards != null && cards.Count > 0)
            AssistantModEntry.OnDeckSelectionPresented(cards, "upgrade", "升级推荐排序", screen: __result);
    }
}

[HarmonyPatch(typeof(NDeckTransformSelectScreen), nameof(NDeckTransformSelectScreen.ShowScreen))]
internal static class PatchDeckTransformShowScreen
{
    private static void Postfix(NDeckTransformSelectScreen __result, IReadOnlyList<CardModel> cards)
    {
        if (cards != null && cards.Count > 0)
            AssistantModEntry.OnDeckSelectionPresented(cards, "transform", "变化牌推荐排序", screen: __result);
    }
}

[HarmonyPatch(typeof(NDeckEnchantSelectScreen), nameof(NDeckEnchantSelectScreen.ShowScreen))]
internal static class PatchDeckEnchantShowScreen
{
    private static void Postfix(NDeckEnchantSelectScreen __result, IReadOnlyList<CardModel> cards, EnchantmentModel enchantment)
    {
        if (cards == null || cards.Count == 0) return;
        string eTitle = "";
        try { eTitle = AncientBlessingEvaluator.SafeLoc(enchantment?.Title); } catch { }
        string hdr = string.IsNullOrWhiteSpace(eTitle) ? "附魔推荐排序" : $"附魔[{eTitle}]推荐";
        AssistantModEntry.OnDeckSelectionPresented(cards, "enchant", hdr, screen: __result);
    }
}

[HarmonyPatch(typeof(NCardRewardSelectionScreen), "SelectCard")]
internal static class PatchCardRewardSelectCard
{
    private static void Prefix(NCardHolder cardHolder)
    {
        try
        {
            string? cardId = cardHolder?.CardModel?.Id?.Entry;
            RunDecisionTracker.RecordCardChoice(cardId, skipped: false);
        }
        catch { }
    }
}

[HarmonyPatch(typeof(NCardRewardSelectionScreen), "OnAlternateRewardSelected")]
internal static class PatchCardRewardSkipOrAlt
{
    private static void Prefix()
    {
        try
        {
            RunDecisionTracker.RecordCardChoice(null, skipped: true);
        }
        catch { }
    }
}

[HarmonyPatch(typeof(EventSynchronizer), nameof(EventSynchronizer.ChooseLocalOption))]
internal static class PatchEventChooseLocalOption
{
    private static void Prefix(EventSynchronizer __instance, int index)
    {
        try
        {
            var ev = __instance?.GetLocalEvent();
            if (ev == null || PostRunCelebrationBuilder.IsArchitectEvent(ev)) return;
            var opts = ev.CurrentOptions;
            if (opts == null || index < 0 || index >= opts.Count) return;
            var chosen = opts[index];
            if (chosen == null || chosen.IsProceed) return;
            string title = AncientBlessingEvaluator.SafeLoc(chosen.Title);
            RunDecisionTracker.RecordEventChoice(ev.Id.Entry, title);
        }
        catch { }
    }
}

[HarmonyPatch(typeof(RestSiteSynchronizer), nameof(RestSiteSynchronizer.ChooseLocalOption))]
internal static class PatchRestSiteChooseLocalOption
{
    private static void Prefix(RestSiteSynchronizer __instance, int index)
    {
        try
        {
            var opts = __instance?.GetLocalOptions();
            if (opts == null || index < 0 || index >= opts.Count) return;
            var chosen = opts[index];
            if (chosen == null) return;
            RunDecisionTracker.RecordRestSiteChoice(chosen.OptionId, chosen.GetType().Name);
        }
        catch { }
    }
}

[HarmonyPatch(typeof(MapSelectionSynchronizer), nameof(MapSelectionSynchronizer.OnLocalPlayerVotedFor))]
internal static class PatchMapLocalVote
{
    private static void Prefix(MapCoord coord)
    {
        try
        {
            RunDecisionTracker.RecordMapChoice(coord);
        }
        catch { }
    }
}

[HarmonyPatch(typeof(NRun), nameof(NRun.ShowGameOverScreen))]
internal static class PatchRunGameOver
{
    private static void Prefix()
    {
        try
        {
            var runState = AssistantModEntry.GetLiveRunState();
            var player = runState?.Players?.FirstOrDefault();
            var victory = player?.Creature != null && !player.Creature.IsDead;
            AssistantModEntry.FlushReviewLog(victory);
            if (runState != null && player != null)
            {
                AssistantModEntry.ShowPostRunCelebration(runState, player, victory, isArchitectRoom: false);
            }
        }
        catch { }
    }
}
