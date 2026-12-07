using System.Text.Json;
using System.Text.Json.Serialization;
using System.Text.RegularExpressions;
using MegaCrit.Sts2.Core.Entities.Cards;
using MegaCrit.Sts2.Core.Entities.Players;
using MegaCrit.Sts2.Core.Entities.Relics;
using MegaCrit.Sts2.Core.Events;
using MegaCrit.Sts2.Core.Localization;
using MegaCrit.Sts2.Core.Map;
using MegaCrit.Sts2.Core.Models;
using MegaCrit.Sts2.Core.Runs;

namespace Sts2AssistantMod;

/// <summary>
/// Per-relic externalized rule loaded from <c>configs/ancient_rules.json</c>.
/// Separated from compiled code so game balance patches (added/removed/reworked Ancient options)
/// can be updated cleanly without touching core evaluation architecture.
/// </summary>
public sealed class AncientRelicRule
{
    [JsonPropertyName("act")]
    public int Act { get; set; }

    [JsonPropertyName("ancient")]
    public string Ancient { get; set; } = "";

    [JsonPropertyName("base_score")]
    public double BaseScore { get; set; }

    [JsonPropertyName("sl_bonus")]
    public double SlBonus { get; set; }

    [JsonPropertyName("sl_peekable")]
    public bool SlPeekable { get; set; }

    [JsonPropertyName("cannot_sl_reroll")]
    public bool CannotSlReroll { get; set; }

    [JsonPropertyName("comment")]
    public string Comment { get; set; } = "";
}

public sealed class AncientRuleSet
{
    [JsonPropertyName("schema_version")]
    public string SchemaVersion { get; set; } = "1.0";

    [JsonPropertyName("relics")]
    public Dictionary<string, AncientRelicRule> Relics { get; set; } = new(StringComparer.OrdinalIgnoreCase);

    public static AncientRuleSet LoadOrEmpty(string path)
    {
        try
        {
            if (File.Exists(path))
            {
                var json = File.ReadAllText(path);
                var parsed = JsonSerializer.Deserialize<AncientRuleSet>(json);
                if (parsed?.Relics != null)
                {
                    var norm = new Dictionary<string, AncientRelicRule>(StringComparer.OrdinalIgnoreCase);
                    foreach (var kv in parsed.Relics) norm[kv.Key.ToUpperInvariant()] = kv.Value;
                    parsed.Relics = norm;
                    return parsed;
                }
            }
        }
        catch { }
        return new AncientRuleSet();
    }
}

/// <summary>
/// Lookahead summary of reachable remaining nodes in the current Act map.
/// Essential for path-coupled Ancient blessings (e.g. Signet Ring needs double-shop,
/// Cursed Pearl needs early shop, Meat Cleaver / Pael's Growth / Pumpkin Candle need campfires,
/// Booming Conch / Black Star / War Hammer depend on Elites, Dowsing Rod needs Unknown rooms).
/// </summary>
public sealed record ActMapLookahead(
    int Shops,
    int MaxShopsOnSinglePath,
    int EarlyShops,
    int Elites,
    int Campfires,
    int Unknowns,
    int Combats
);

/// <summary>
/// Dedicated, patch-resilient evaluator for STS2 Ancient (先古之民: Neow, Orobas, Pael, Tezcatara,
/// Darv, Nonupeipe, Tanx, Vakuu) and normal Event choices.
///
/// Design Principles:
/// 1. Isolated module + externalized <c>ancient_rules.json</c>: easily adapts as STS2 patches add,
///    retire, or tune Ancient blessings. Missing IDs never crash; unseen future IDs automatically
///    fall back to live DynamicVars + bilingual text + NeuralValueEngine counterfactual scoring.
/// 2. Live numeric extraction: HP loss, Gold, MaxHP, Cards, etc. are read from live game state
///    rather than hardcoded numbers, so balance patches update scores automatically.
/// 3. Four-factor contextual evaluation:
///      [External Base] + [Deck / Character / Ascension Synergy] + [Map Lookahead] + [No-SL / SL Mode]
///      + capped counterfactual NeuralValueEngine relic delta.
/// 4. Pairwise relative recommendation ratio (softmax share % across the actual presented choices)
///    so players see both absolute tier and relative preference among the 3 choices on screen.
/// </summary>
public static class AncientBlessingEvaluator
{
    private static readonly Regex BbCodeRegex = new(@"\[/?[a-zA-Z0-9_=#/.,\-\s]+\]", RegexOptions.Compiled);
    private static readonly Regex MultiSpaceRegex = new(@"\s+", RegexOptions.Compiled);

    public static AncientRuleSet Rules { get; private set; } = new();

    public static void LoadRules(string path)
    {
        Rules = AncientRuleSet.LoadOrEmpty(path);
    }

    internal static string SafeLoc(LocString? loc)
    {
        if (loc == null) return "";
        try
        {
            var raw = loc.GetFormattedText();
            if (string.IsNullOrWhiteSpace(raw)) raw = loc.GetRawText();
            return StripBbCode(raw);
        }
        catch
        {
            return "";
        }
    }

    internal static string StripBbCode(string? text)
    {
        if (string.IsNullOrWhiteSpace(text)) return "";
        var clean = BbCodeRegex.Replace(text, "");
        return MultiSpaceRegex.Replace(clean, " ").Trim();
    }

    private static int ExtractNumberNear(string text, params string[] patterns)
    {
        foreach (var pat in patterns)
        {
            var m = Regex.Match(text, pat, RegexOptions.IgnoreCase);
            if (m.Success && int.TryParse(m.Groups[1].Value, out int val))
                return val;
        }
        return 0;
    }

    private static double GetCardVar(CardModel c, params string[] names)
    {
        try
        {
            foreach (var dv in c.DynamicVars.Values)
            {
                var low = dv.Name.ToLowerInvariant();
                foreach (var n in names)
                    if (low == n) return (double)dv.BaseValue;
            }
        }
        catch { }
        return 0.0;
    }

    /// <summary>
    /// Scan the current Act map graph from the player's current position (or Act start rows)
    /// to count reachable Shops, max Shops along a single route (critical for Signet Ring 888G),
    /// Early Shops (row &lt;= 6, critical for Cursed Pearl / Golden Pearl), Elites, Campfires, and Unknowns.
    /// </summary>
    public static ActMapLookahead ScanActMap(RunState runState)
    {
        try
        {
            var map = runState.Map;
            if (map == null) return new ActMapLookahead(0, 0, 0, 0, 0, 0, 0);

            var startPoints = new List<MapPoint>();
            if (runState.CurrentMapCoord.HasValue)
            {
                var cur = map.GetPoint(runState.CurrentMapCoord.Value);
                if (cur?.Children != null) startPoints.AddRange(cur.Children.Where(p => p != null));
            }
            else
            {
                var row0 = map.GetPointsInRow(0);
                if (row0 != null) startPoints.AddRange(row0.Where(p => p != null));
            }

            if (startPoints.Count == 0) return new ActMapLookahead(0, 0, 0, 0, 0, 0, 0);

            var visited = new HashSet<(int col, int row)>();
            var queue = new Queue<MapPoint>();
            var allReachable = new List<MapPoint>();
            foreach (var sp in startPoints)
            {
                if (visited.Add((sp.coord.col, sp.coord.row)))
                    queue.Enqueue(sp);
            }

            while (queue.Count > 0)
            {
                var pt = queue.Dequeue();
                allReachable.Add(pt);
                if (pt.Children == null) continue;
                foreach (var ch in pt.Children)
                {
                    if (ch != null && visited.Add((ch.coord.col, ch.coord.row)))
                        queue.Enqueue(ch);
                }
            }

            int shops = 0, earlyShops = 0, elites = 0, camps = 0, unknowns = 0, combats = 0;
            foreach (var pt in allReachable)
            {
                switch (pt.PointType)
                {
                    case MapPointType.Shop:
                        shops++;
                        if (pt.coord.row <= 6) earlyShops++;
                        break;
                    case MapPointType.Elite: elites++; break;
                    case MapPointType.RestSite: camps++; break;
                    case MapPointType.Unknown: unknowns++; break;
                    case MapPointType.Monster: combats++; break;
                }
            }

            // DP over DAG (ordered by row desc) to compute max shops reachable on ANY single route
            var maxShopsMemo = new Dictionary<(int col, int row), int>();
            int maxSinglePathShops = 0;
            foreach (var pt in allReachable.OrderByDescending(p => p.coord.row))
            {
                int bestChild = 0;
                if (pt.Children != null)
                {
                    foreach (var ch in pt.Children)
                    {
                        if (ch != null && maxShopsMemo.TryGetValue((ch.coord.col, ch.coord.row), out int v))
                            bestChild = Math.Max(bestChild, v);
                    }
                }
                int self = pt.PointType == MapPointType.Shop ? 1 : 0;
                int total = self + bestChild;
                maxShopsMemo[(pt.coord.col, pt.coord.row)] = total;
                if (startPoints.Any(s => s.coord.col == pt.coord.col && s.coord.row == pt.coord.row))
                    maxSinglePathShops = Math.Max(maxSinglePathShops, total);
            }

            return new ActMapLookahead(shops, maxSinglePathShops, earlyShops, elites, camps, unknowns, combats);
        }
        catch
        {
            return new ActMapLookahead(0, 0, 0, 0, 0, 0, 0);
        }
    }

    private sealed record DeckContext(
        int Act,
        int Floor,
        int Ascension,
        bool IsSlMode,
        bool IsMultiplayer,
        string CharacterId,
        int Hp,
        int MaxHp,
        double HpRatio,
        int Gold,
        int DeckCount,
        int Basics,
        int Strikes,
        int Defends,
        int Curses,
        int Powers,
        int HighCostRarePowers,
        int HighCostCards,
        int ZeroCostCards,
        int DrawCards,
        int UnupgradedCount,
        int UnupgradedRares,
        double AvgEnergyCost,
        bool HasHardEnergyDeficit,
        int MaxPotionSlots,
        int OpenPotionSlots,
        bool HasExtraPotionSlots,
        int DangerousAutoPlayCards,
        int StrongSkillForImbue,
        int StrongAttackForDouble,
        int StrongCloneCandidate,
        double DeckDefenseDim,
        double DeckFrontloadDim,
        ActMapLookahead Map
    );

    private static DeckContext BuildDeckContext(RunState runState, Player player, IReadOnlyList<CardModel> deck, DeckEvalResult baseEval)
    {
        int act = runState.CurrentActIndex + 1;
        int floor = runState.ActFloor;
        int asc = runState.AscensionLevel;
        bool isSl = AssistantModEntry.Settings.AssistMode == AssistMode.SL;
        bool isMp = (runState.Players?.Count ?? 1) > 1;
        string charId = "";
        try { charId = player.Character?.Id.Entry?.ToUpperInvariant() ?? ""; } catch { }

        int hp = player.Creature?.CurrentHp ?? 60;
        int maxHp = Math.Max(1, player.Creature?.MaxHp ?? 80);
        double hpRatio = (double)hp / maxHp;
        int gold = player.Gold;
        int n = Math.Max(1, deck.Count);

        int basics = 0, strikes = 0, defends = 0, curses = 0, powers = 0, highCostRarePowers = 0;
        int highCost = 0, zeroCost = 0, drawCards = 0, unup = 0, unupRares = 0;
        int dangerousAuto = 0, strongImbueSkill = 0, strongDoubleAtk = 0, strongClone = 0;
        double costSum = 0.0;
        int playableCards = 0;

        foreach (var c in deck)
        {
            if (c.Type is CardType.Curse or CardType.Status)
            {
                curses++;
                continue;
            }
            playableCards++;
            int cost = Math.Max(0, c.EnergyCost?.GetResolved() ?? 1);
            bool isX = c.EnergyCost?.CostsX ?? false;
            costSum += isX ? 2.0 : cost;

            if (c.Rarity == CardRarity.Basic)
            {
                basics++;
                if (c.Type == CardType.Attack) strikes++;
                else if (c.Type == CardType.Skill) defends++;
            }
            if (c.Type == CardType.Power)
            {
                powers++;
                if (c.Rarity == CardRarity.Rare && (cost >= 2 || isX))
                    highCostRarePowers++;
            }
            if (cost >= 2 || isX) highCost++;
            if (cost == 0 && !isX) zeroCost++;

            double draw = GetCardVar(c, "cards", "carddraw", "draw");
            if (draw > 0) drawCards++;

            if (c.IsUpgradable)
            {
                unup++;
                if (c.Rarity == CardRarity.Rare) unupRares++;
            }

            string cid = c.Id.Entry.ToUpperInvariant();
            // Cards dangerous when Whispering Earring lets Vakuu auto-play Turn 1
            // (self-exhaust / end-turn / take-damage-die-next-turn / heavy self-harm)
            if (cid.Contains("BLASPHEMY") || cid.Contains("FIEND_FIRE") || cid.Contains("MEDITATE")
                || cid.Contains("CONCLUDE") || cid.Contains("VAULT") || cid.Contains("OFFERING")
                || cid.Contains("BLOODLETTING") || cid.Contains("HEMORRHAGE") || cid.Contains("BURNING_PACT")
                || cid.Contains("SECOND_WIND") || cid.Contains("CORRUPTION"))
            {
                dangerousAuto++;
            }

            // High-value skills for Electric Shrymp (Imbued: auto-play at combat start)
            if (c.Type == CardType.Skill && (cost >= 2 || isX || c.Rarity == CardRarity.Rare))
                strongImbueSkill++;

            // High-damage attacks for Tri-Boomerang (Instinct: double attack damage)
            double dmg = GetCardVar(c, "damage", "calculateddamage") * Math.Max(1.0, GetCardVar(c, "repeat", "hits"));
            if (c.Type == CardType.Attack && (dmg >= 14 || c.Rarity == CardRarity.Rare))
                strongDoubleAtk++;

            // Scaling duplicate targets for Pael's Growth (Clone at campfires: Perfected Strike / Crescent / Rares)
            if (cid.Contains("PERFECTED_STRIKE") || cid.Contains("CRESCENT") || cid.Contains("SEARING_BLOW")
                || cid.Contains("CLAW") || (c.Rarity == CardRarity.Rare && cost <= 1))
            {
                strongClone++;
            }
        }

        double avgCost = playableCards > 0 ? costSum / playableCards : 1.0;
        // Count existing energy relics so we only mark "hard energy deficit" when truly starved
        int energyRelics = 0;
        bool hasExtraPotRelic = false;
        if (player.Relics != null)
        {
            foreach (var r in player.Relics)
            {
                if (r == null) continue;
                var rid = r.Id.Entry.ToUpperInvariant();
                if (rid is "ECTOPLASM" or "SOZU" or "PHILOSOPHERS_STONE" or "VELVET_CHOKER"
                    or "BLOOD_SOAKED_ROSE" or "SPIKED_GAUNTLETS" or "BLESSED_ANTLER"
                    or "SEAL_OF_GOLD" or "PUMPKIN_CANDLE" or "WHISPERING_EARRING" or "PRISMATIC_GEM")
                    energyRelics++;
                if (rid is "ALCHEMICAL_COFFER" or "PHIAL_HOLSTER" or "POTION_BELT")
                    hasExtraPotRelic = true;
            }
        }

        bool hardEnergyDeficit = energyRelics == 0 && (avgCost >= 1.32 || highCost >= 5 || (drawCards >= 3 && highCost >= 3));
        int maxPots = Math.Max(2, player.MaxPotionCount);
        int curPots = player.Potions?.Count(p => p != null) ?? 0;
        bool extraPotSlots = hasExtraPotRelic || maxPots >= 4;

        double defDim = baseEval.Dimensions.GetValueOrDefault("defense", 0.5);
        double frontDim = baseEval.Dimensions.GetValueOrDefault("frontload", 0.5);

        return new DeckContext(
            act, floor, asc, isSl, isMp, charId,
            hp, maxHp, hpRatio, gold, deck.Count,
            basics, strikes, defends, curses, powers, highCostRarePowers,
            highCost, zeroCost, drawCards, unup, unupRares,
            avgCost, hardEnergyDeficit,
            maxPots, Math.Max(0, maxPots - curPots), extraPotSlots,
            dangerousAuto, strongImbueSkill, strongDoubleAtk, strongClone,
            defDim, frontDim, ScanActMap(runState));
    }

    public static (DeckEvalResult BaseEval, string EventTitle, bool IsAncient, string MapSummary, List<EventOptionRecommendation> Options) RateEventOptions(
        RunState runState,
        Player player,
        EventModel ev,
        RatingFormatter formatter)
    {
        var baseDeck = player.Deck?.Cards?.Where(c => c != null).ToList() ?? new List<CardModel>();
        var baseEval = InGameEvaluator.EvaluateDeck(runState, player, baseDeck);
        bool isAncient = ev is AncientEventModel;
        string evTitle = SafeLoc(ev.Title);
        if (string.IsNullOrWhiteSpace(evTitle)) evTitle = ev.Id.Entry;

        var rawOptions = ev.CurrentOptions;
        var results = new List<EventOptionRecommendation>();
        if (rawOptions == null || rawOptions.Count == 0 || ev.IsFinished)
            return (baseEval, evTitle, isAncient, "", results);

        var actionable = rawOptions.Where(o => o != null && !o.IsProceed).ToList();
        if (actionable.Count == 0)
            return (baseEval, evTitle, isAncient, "", results);

        var ctx = BuildDeckContext(runState, player, baseDeck, baseEval);
        var bossReport = ActStrategyPlanner.AnalyzeBossStrategy(runState, player, baseEval);
        var summaryParts = new List<string>();
        if (isAncient && !string.IsNullOrWhiteSpace(bossReport.BossTitle))
        {
            string dbl = bossReport.HasSecondBoss ? " [A10双连战]" : "";
            string bossLine = $"本幕Boss: {bossReport.BossTitle}{dbl}";
            if (!string.IsNullOrWhiteSpace(bossReport.ShortAdvice))
                bossLine += $" · {bossReport.ShortAdvice}";
            summaryParts.Add(bossLine);
        }
        if (isAncient && (ctx.Map.Shops > 0 || ctx.Map.Elites > 0 || ctx.Map.Campfires > 0))
        {
            summaryParts.Add($"前瞻: 商{ctx.Map.Shops}(单线{ctx.Map.MaxShopsOnSinglePath}) · 精{ctx.Map.Elites} · 火{ctx.Map.Campfires} · ?{ctx.Map.Unknowns}");
        }
        string mapSummary = string.Join("\n", summaryParts);

        var tempList = new List<(string Title, double Delta, string Note, bool IsLocked, string SlTag)>();

        // Run real V4 event_choice policy once across unlocked options (routes Ancient relics via v4.10 event_relic_gate!)
        var v4EventProbs = new Dictionary<int, (double RelDelta, double ProbPct)>();
        if (InGameEvaluator.PolicyEngine != null)
        {
            try
            {
                var unlockedMeta = new List<(EventOption Option, int Index, string Title, string Desc, string RelicEntry)>();
                for (int oi = 0; oi < actionable.Count; oi++)
                {
                    var opt = actionable[oi];
                    if (opt.IsLocked) continue;
                    var optRelic = ResolveOptionRelic(opt, out string rId);
                    string t = SafeLoc(opt.Title);
                    if (string.IsNullOrWhiteSpace(t) && optRelic != null) t = SafeLoc(optRelic.Title);
                    string d = BuildOptionDescription(opt, optRelic);
                    unlockedMeta.Add((opt, oi, t, d, rId));
                }
                if (unlockedMeta.Count > 0)
                {
                    var evObs = PolicyLiveEncoder.BuildEventChoiceObs(InGameEvaluator.PolicyEngine, runState, player, ev, unlockedMeta);
                    var evRes = InGameEvaluator.PolicyEngine.Forward(evObs);
                    double avgLogit = evRes.Logits.Length > 0 ? evRes.Logits.Average() : 0.0;
                    for (int k = 0; k < evObs.Actions.Count && k < evRes.Logits.Length; k++)
                    {
                        if (evObs.Actions[k].Payload is int rawIdx)
                        {
                            double rel = Math.Clamp((evRes.Logits[k] - avgLogit) * 0.015, -0.025, 0.030);
                            v4EventProbs[rawIdx] = (rel, evRes.Probs[k] * 100.0);
                        }
                    }
                }
            }
            catch { v4EventProbs.Clear(); }
        }

        for (int optIdx = 0; optIdx < actionable.Count; optIdx++)
        {
            var opt = actionable[optIdx];
            RelicModel? optRelic = ResolveOptionRelic(opt, out string relicId);

            string title = SafeLoc(opt.Title);
            if (string.IsNullOrWhiteSpace(title) && optRelic != null)
                title = SafeLoc(optRelic.Title);
            if (string.IsNullOrWhiteSpace(title))
                title = !string.IsNullOrWhiteSpace(opt.TextKey) ? opt.TextKey.Split('.').Last() : "选项";

            if (opt.IsLocked)
            {
                tempList.Add((title, -999.0, "条件未满足", true, ""));
                continue;
            }

            bool willKill = false;
            try { willKill = opt.WillKillPlayer?.Invoke(player) ?? false; }
            catch { }

            if (willKill)
            {
                tempList.Add((title, -0.18, "致死危险! 切勿选择", false, ""));
                continue;
            }

            string desc = BuildOptionDescription(opt, optRelic);
            string slTag = "";
            double delta;
            string note;
            bool skipV4Blend = false;

            if (EventAndRelicAdvisor.TryScoreSpecialEvent(ev, opt, optIdx, title, desc, runState, player, baseDeck, baseEval, bossReport, out double spDelta, out string spNote))
            {
                delta = spDelta;
                note = spNote;
                skipV4Blend = true;
            }
            else if (!string.IsNullOrEmpty(relicId) && TryScoreAncientRelic(relicId, desc, ctx, out double rDelta, out string rNote, out string rSlTag))
            {
                delta = rDelta;
                note = rNote;
                slTag = rSlTag;
                var (bossAdj, bossNote) = ActStrategyPlanner.EvaluateAncientBossSynergy(relicId, bossReport);
                if (Math.Abs(bossAdj) > 1e-6)
                {
                    delta += bossAdj;
                    if (!string.IsNullOrWhiteSpace(bossNote))
                        note = string.IsNullOrWhiteSpace(note) ? bossNote : $"{bossNote} | {note}";
                }
            }
            else
            {
                (delta, note) = EvaluateGenericEventOption(title, desc, optRelic, isAncient, player, ctx);
            }

            // Blend V4 event_choice policy (stronger on generic events; gentle hint + AI% tag on calibrated Ancients)
            if (!skipV4Blend && v4EventProbs.TryGetValue(optIdx, out var v4e))
            {
                delta += isAncient ? Math.Clamp(v4e.RelDelta * 0.25, -0.008, 0.008) : Math.Clamp(v4e.RelDelta * 0.60, -0.018, 0.022);
                string aiTag = $"AI:{v4e.ProbPct:F0}%";
                note = string.IsNullOrWhiteSpace(note) ? aiTag : $"{aiTag} | {note}";
            }

            // Counterfactual relic boost (capped so unseen STS2 relics stay stable)
            if (optRelic != null && (InGameEvaluator.PolicyEngine != null || InGameEvaluator.NeuralEngine != null))
            {
                try
                {
                    var candEval = InGameEvaluator.EvaluateDeck(runState, player, baseDeck, extraRelic: optRelic);
                    double nDelta = candEval.ExpectedWinRate - baseEval.ExpectedWinRate;
                    if (Math.Abs(nDelta) < 0.002) nDelta = candEval.CompositeScore - baseEval.CompositeScore;
                    delta += Math.Clamp(nDelta * 0.25, -0.010, 0.012);
                }
                catch { }
            }

            tempList.Add((title, delta, note, false, slTag));
        }

        // Compute pairwise relative recommendation share (%) via softmax across unlocked choices
        var unlocked = tempList.Where(x => !x.IsLocked).ToList();
        var shares = new Dictionary<int, double>();
        if (unlocked.Count > 1)
        {
            const double temp = 0.018; // Calibrated temperature: +0.025 delta gap => ~80% vs 20% share
            double maxScore = unlocked.Max(x => x.Delta);
            double sumExp = 0.0;
            var exps = new double[tempList.Count];
            for (int i = 0; i < tempList.Count; i++)
            {
                if (tempList[i].IsLocked) continue;
                exps[i] = Math.Exp(Math.Clamp((tempList[i].Delta - maxScore) / temp, -12.0, 0.0));
                sumExp += exps[i];
            }
            for (int i = 0; i < tempList.Count; i++)
            {
                if (!tempList[i].IsLocked && sumExp > 0)
                    shares[i] = (exps[i] / sumExp) * 100.0;
            }
        }
        else if (unlocked.Count == 1)
        {
            for (int i = 0; i < tempList.Count; i++)
                if (!tempList[i].IsLocked) shares[i] = 100.0;
        }

        for (int i = 0; i < tempList.Count; i++)
        {
            var item = tempList[i];
            if (item.IsLocked)
            {
                results.Add(new EventOptionRecommendation(item.Title, -999.0, "已锁定", "#78909C", item.Note, true, 0.0, ""));
                continue;
            }
            var tier = formatter.Classify(item.Delta);
            results.Add(new EventOptionRecommendation(
                item.Title,
                item.Delta,
                formatter.FormatBadge(item.Delta),
                tier.ColorHex,
                item.Note,
                false,
                shares.GetValueOrDefault(i, 0.0),
                item.SlTag));
        }

        var ordered = results
            .OrderBy(r => r.IsLocked ? 1 : 0)
            .ThenByDescending(r => r.DeltaScore)
            .ToList();

        return (baseEval, evTitle, isAncient, mapSummary, ordered);
    }

    private static RelicModel? ResolveOptionRelic(EventOption opt, out string relicId)
    {
        relicId = "";
        if (opt.Relic != null)
        {
            relicId = opt.Relic.Id.Entry.ToUpperInvariant();
            return opt.Relic;
        }
        if (!string.IsNullOrWhiteSpace(opt.TextKey))
        {
            var segs = opt.TextKey.Split('.');
            var last = segs.Length > 0 ? segs[^1].ToUpperInvariant() : "";
            if (!string.IsNullOrEmpty(last))
            {
                try
                {
                    var candidate = ModelDb.GetById<RelicModel>(new ModelId("RELIC", last));
                    if (candidate != null)
                    {
                        relicId = last;
                        return candidate;
                    }
                }
                catch { }
            }
        }
        return null;
    }

    private static string BuildOptionDescription(EventOption opt, RelicModel? optRelic)
    {
        string desc = SafeLoc(opt.Description);
        if (optRelic != null)
        {
            string rDesc = SafeLoc(optRelic.DynamicEventDescription);
            if (string.IsNullOrWhiteSpace(rDesc)) rDesc = SafeLoc(optRelic.DynamicDescription);
            if (!string.IsNullOrWhiteSpace(rDesc) && !desc.Contains(rDesc, StringComparison.Ordinal))
                desc = string.IsNullOrWhiteSpace(desc) ? rDesc : $"{desc} {rDesc}";
        }
        return desc;
    }

    /// <summary>
    /// Contextual evaluation for known STS2 Ancient relics.
    /// Reads base score & SL metadata from external <c>ancient_rules.json</c> when present,
    /// then applies dynamic state/map/Ascension/mode modifiers.
    /// </summary>
    private static bool TryScoreAncientRelic(
        string rid,
        string desc,
        DeckContext ctx,
        out double delta,
        out string note,
        out string slTag)
    {
        Rules.Relics.TryGetValue(rid, out var rule);
        double baseScore = rule?.BaseScore ?? 0.0;
        double slBonus = ctx.IsSlMode ? (rule?.SlBonus ?? 0.0) : 0.0;
        slTag = "";
        if (rule != null)
        {
            if (rule.CannotSlReroll) slTag = "不可SL";
            else if (ctx.IsSlMode && rule.SlPeekable) slTag = "SL可看";
        }

        delta = baseScore + slBonus;
        note = "";

        switch (rid)
        {
            // ===================== ACT 1: NEOW =====================
            case "SILKEN_TRESS":
                // God-tier Replay mechanic, but No-SL risks 3 bad cards + zero gold for early shop!
                if (ctx.IsSlMode)
                {
                    delta = baseScore + slBonus + (ctx.Gold <= 100 ? 0.004 : -0.010);
                    note = "华彩重放是神(SL可看首张选牌防空包)";
                }
                else if (ctx.Gold <= 110)
                {
                    delta = baseScore - (ctx.Map.EarlyShops > 0 ? 0.004 : 0.0);
                    note = "华彩机制是神,但No-SL若首包3废牌会零提升且断早商店";
                }
                else
                {
                    delta = baseScore - 0.024;
                    note = $"清空{ctx.Gold}G代价过大,慎选";
                }
                return true;

            case "WINGED_BOOTS":
                delta = baseScore + slBonus;
                note = "长线动态选路神中神!但零即时战力,切忌只敲牌不补强暴毙";
                return true;

            case "PRECISE_SCISSORS":
                delta = baseScore + 0.002 * Math.Min(ctx.Basics + ctx.Curses * 2, 5);
                note = "零代价纯删1张,稳健高优";
                return true;

            case "PRECARIOUS_SHEARS":
            {
                int dmg = ExtractNumberNear(desc, @"失去\s*(\d+)\s*点生命", @"lose\s*(\d+)\s*hp");
                if (dmg <= 0) dmg = 16;
                bool ironclad = ctx.CharacterId.Contains("IRONCLAD");
                double hpPen = (ctx.Hp - dmg <= 14) ? 0.042 : (ironclad ? 0.004 : 0.014);
                delta = baseScore + 0.002 * Math.Min(ctx.Basics, 5) - hpPen;
                note = ironclad
                    ? $"删2极强,扣{dmg}血战士可回血但仍注意开局路线"
                    : $"删2虽强,扣{dmg}血需结合职业血线慎重";
                return true;
            }

            case "BOOMING_CONCH":
                // Controversial in STS2: Act 1 elites are far deadlier at high Ascension!
                if (ctx.Ascension >= 5)
                {
                    delta = baseScore - 0.016;
                    note = $"A{ctx.Ascension}一层精英极凶常避战,争议极大慎选";
                }
                else if (ctx.Map.Elites <= 1)
                {
                    delta = baseScore - 0.012;
                    note = "本幕精英偏少,收益受限";
                }
                else
                {
                    delta = baseScore + 0.004;
                    note = $"低进阶可拼精英(本幕{ctx.Map.Elites}精),注意一层精英高伤";
                }
                return true;

            case "CURSED_PEARL":
                // CRITICAL: Greed is Eternal (UNREMOVABLE)! Must hit an early shop to cash out 333G.
                if (ctx.Map.EarlyShops > 0)
                {
                    delta = baseScore + slBonus + 0.010;
                    note = $"贪婪永恒不可删!有早商店({ctx.Map.EarlyShops}个)可换战力但方差大";
                }
                else
                {
                    delta = baseScore - 0.014;
                    note = "贪婪永恒不可删且缺前置商店,慎选!";
                }
                return true;

            case "SILVER_CRUCIBLE":
                delta = baseScore + slBonus;
                note = "前3次选牌(含?房)均升级,注意跳过也耗次数且首箱为空";
                return true;

            case "LEAD_PAPERWEIGHT":
                delta = baseScore + slBonus;
                note = ctx.IsSlMode ? "二代无色池很强(SL可偷看)" : "二代无色牌池厚且强,中上稳健";
                return true;

            case "HEFTY_TABLET":
                delta = baseScore + slBonus + (ctx.CharacterId.Contains("IRONCLAD") ? 0.004 : 0.0);
                note = "3选1金+受伤,中上(极看本职业金卡池与诅咒承受度)";
                return true;

            case "LEAFY_POULTICE":
                delta = baseScore + slBonus - (ctx.MaxHp < 68 ? 0.006 : 0.0);
                note = "变1打1防扣上限,中上但看变化随机结果";
                return true;

            case "NEOWS_BONES":
                delta = baseScore + slBonus;
                note = ctx.IsSlMode ? "2涅奥遗物+诅咒(SL可看避开凡庸级诅咒)" : "2涅奥遗物+随机诅咒,中等但方差极大";
                return true;

            case "LARGE_CAPSULE":
                delta = baseScore + slBonus;
                note = ctx.IsSlMode ? "2遗物+塞1打1防(SL可看遗物质量)" : "太吃遗物质量,出垃圾+塞俩基础牌极伤";
                return true;

            case "SCROLL_BOXES":
                delta = baseScore + slBonus;
                note = ctx.IsSlMode ? "3张必须全拿(SL可看包内有无核心)" : "平凡之举,3张全塞易撑厚牌库";
                return true;

            case "ARCANE_SCROLL":
                delta = baseScore + slBonus;
                note = ctx.IsSlMode ? "随机1金卡(SL可看)" : "随机1张稀有牌,中等";
                return true;

            case "GOLDEN_PEARL":
            {
                int g = ExtractNumberNear(desc, @"获得\s*(\d+)\s*金币", @"gain\s*(\d+)\s*gold");
                if (g <= 0) g = 150;
                delta = baseScore + (ctx.Map.EarlyShops > 0 ? 0.006 : (ctx.Map.Shops == 0 ? -0.014 : 0.0));
                note = ctx.Map.EarlyShops > 0 ? $"+{g}G配前置商店节奏顺滑" : $"+{g}G灵活经济(本幕{ctx.Map.Shops}商)";
                return true;
            }

            case "PHIAL_HOLSTER":
                delta = baseScore + slBonus;
                note = "扩药水栏+2药水,二代药水强且可联动三层娇嫩蕨草";
                return true;

            case "POMANDER":
                delta = baseScore;
                note = "免费自选升1核心牌,稳定提速";
                return true;

            case "SMALL_CAPSULE":
                delta = baseScore + slBonus;
                note = "零代价白嫖随机遗物,稳健";
                return true;

            case "LOST_COFFER":
                delta = baseScore + slBonus + (ctx.OpenPotionSlots > 0 ? 0.004 : -0.004);
                note = "1选牌+1药水,开局过渡稳健";
                return true;

            case "LAVA_ROCK":
                delta = baseScore - (ctx.Ascension >= 5 ? 0.006 : 0.0);
                note = "Act1 Boss多掉2遗物,前期零战力过一幕血赚";
                return true;

            case "NEOWS_TALISMAN":
                delta = baseScore + slBonus;
                note = "No-SL稳定保底提升,但上限偏低";
                return true;

            case "DOWSING_ROD":
                delta = baseScore + (ctx.Map.Unknowns >= 4 ? 0.004 : -0.008);
                note = $"需进4个?房变富足(本幕{ctx.Map.Unknowns}个?房)";
                return true;

            case "NEOWS_SACRIFICE":
                delta = baseScore;
                note = "龙涎香(回50%血+额外回合)+愧疚(5战后自消)";
                return true;

            case "NEOWS_TORMENT":
                delta = baseScore;
                note = "给涅奥之怒,配合面偏少";
                return true;

            case "NEW_LEAF":
                delta = baseScore + slBonus;
                note = "变化1张牌,中等偏随机";
                return true;

            case "NUTRITIOUS_OYSTER":
                delta = baseScore;
                note = "纯加血上限偏保守,缺即时战力";
                return true;

            case "FISHING_ROD":
                delta = baseScore;
                note = "每3普通战随机升1,太慢太吃运气几乎不拿";
                return true;

            case "KALEIDOSCOPE":
                delta = baseScore + slBonus;
                note = ctx.IsSlMode ? "跨职业选牌(SL娱乐可看)" : "纯拼运气稀释本职业,仅娱乐局考虑";
                return true;

            case "STONE_HUMIDIFIER":
                delta = baseScore;
                note = "火堆睡觉加血上限,娱乐玩法";
                return true;

            // ===================== ACT 2: OROBAS =====================
            case "ELECTRIC_SHRYMP":
                if (ctx.StrongSkillForImbue > 0)
                {
                    delta = baseScore + 0.018;
                    note = "有高费/核心技能可注能神中神!注意自动打出可能影响牌序";
                }
                else
                {
                    delta = baseScore - 0.010;
                    note = "缺少高费/特殊费核心技能,且自动打出不便于等配合";
                }
                return true;

            case "RADIANT_PEARL":
                delta = baseScore + (ctx.HasHardEnergyDeficit ? 0.008 : 0.0);
                note = "冷光(0费保留+2费),极契合X费/排序与遗物,中上";
                return true;

            case "TOUCH_OF_OROBAS":
                if (ctx.CharacterId.Contains("IRONCLAD"))
                {
                    delta = baseScore + 0.008;
                    note = "战士回12血中上(二代战士缺攻击吸血手段)";
                }
                else
                {
                    delta = baseScore;
                    note = "升级初始遗物为先古版,视职业具体效果";
                }
                return true;

            case "ARCHAIC_TOOTH":
                delta = baseScore;
                note = "初始牌变先古版,视职业强度";
                return true;

            case "ALCHEMICAL_COFFER":
                delta = baseScore + slBonus;
                note = "扩4药水栏塞满药水,中等偏运气且联动三层娇嫩蕨草";
                return true;

            case "GLASS_EYE":
                delta = baseScore + slBonus;
                note = ctx.IsSlMode ? "SL神!无论另两项多好都值得先偷看一眼" : "5组选牌可跳过,补组件中等";
                return true;

            case "DRIFTWOOD":
                delta = baseScore + slBonus;
                note = ctx.IsSlMode ? "SL中上(注意:重掷后不能退回原牌!)" : "重掷后不可回退原牌,No-SL慎选";
                return true;

            case "SEA_GLASS":
                delta = baseScore + slBonus;
                note = ctx.IsSlMode ? "外职业15选任意(SL可看适配度与牌质)" : "极看主副职业适配度与出牌质量";
                return true;

            case "SAND_CASTLE":
            {
                bool needsUp = ctx.UnupgradedRares >= 2 || (ctx.UnupgradedCount >= 10);
                delta = baseScore + slBonus + (needsUp ? 0.016 : 0.0);
                note = needsUp
                    ? $"未敲核心/稀有较多({ctx.UnupgradedRares}稀),随机升6可考虑"
                    : "核心牌多半已火堆敲过,No-SL中下";
                return true;
            }

            case "PRISMATIC_GEM":
                if (ctx.IsMultiplayer)
                {
                    delta = 0.010;
                    note = "多人局打debuff拐缺费可考虑,单人勿拿";
                }
                else
                {
                    delta = baseScore;
                    note = "单人极坑!混全职业池且不含无色牌,严重稀释构筑";
                }
                return true;

            // ===================== ACT 2: PAEL =====================
            case "PAELS_BLOOD":
                delta = baseScore;
                note = "无负面每回合多抽1,稳健中上";
                return true;

            case "PAELS_WING":
                delta = baseScore + (ctx.DeckCount >= 20 ? 0.012 : 0.0);
                note = ctx.DeckCount >= 20 ? "牌组渐成型,献祭跳过的普通选牌稳定换遗物极香" : "成型/只听稀有牌后献祭换遗物很强";
                return true;

            case "PAELS_LEGION":
                delta = baseScore + slBonus;
                note = ctx.IsSlMode ? "SL神!可调整牌序回合避开高伤撞休眠" : "单卡格挡翻倍(休眠2回合),No-SL需控节奏,中上";
                return true;

            case "PAELS_GROWTH":
                if (ctx.StrongCloneCandidate > 0 && ctx.Map.Campfires >= 3)
                {
                    delta = baseScore + 0.024;
                    note = $"有核心克隆目标+多火堆({ctx.Map.Campfires}火)糊穿地心!防前3次偏弱暴毙";
                }
                else
                {
                    delta = baseScore - 0.004;
                    note = $"需强力成长单卡+多火堆(本幕{ctx.Map.Campfires}火),启动慢防拦截";
                }
                return true;

            case "PAELS_TOOTH":
                delta = baseScore + slBonus;
                note = "绝对中下!一口气吞走5张核心牌,前5战(尤其第1战)极易暴毙";
                return true;

            case "PAELS_CLAW":
                delta = baseScore + (ctx.Defends >= 4 ? 0.004 : -0.008);
                note = "二代狠削小牌组且防御消耗降低起防浓度,偏弱";
                return true;

            case "PAELS_FLESH":
                delta = baseScore + (ctx.HasHardEnergyDeficit ? 0.008 : 0.0);
                note = "第3回合起+1费,偏长战/Boss,前2回合无增益";
                return true;

            case "PAELS_TEARS":
                delta = baseScore + slBonus;
                note = "留费下回合+2费,吃节奏规划";
                return true;

            case "PAELS_HORN":
                delta = baseScore;
                note = "加2张放松,稳健防御蓄力";
                return true;

            case "PAELS_EYE":
                delta = baseScore + slBonus;
                note = "空过消耗全手牌获额外回合,门槛极高慎选";
                return true;

            // ===================== ACT 2: TEZCATARA =====================
            case "VERY_HOT_COCOA":
                delta = baseScore;
                note = "首回合+4费极速展开启动";
                return true;

            case "YUMMY_COOKIE":
                delta = baseScore + (ctx.UnupgradedCount >= 6 ? 0.006 : -0.006);
                note = "自选升级4张牌,稳定硬实力";
                return true;

            case "SEAL_OF_GOLD":
                delta = baseScore + (ctx.Gold >= 150 ? 0.008 : (ctx.Gold < 50 ? -0.012 : 0.0));
                note = ctx.Gold >= 100 ? $"每回合3G换+1费(当前{ctx.Gold}G充裕)" : $"当前仅{ctx.Gold}G,注意断金";
                return true;

            case "PUMPKIN_CANDLE":
                delta = baseScore + (ctx.Map.Campfires >= 3 ? 0.006 : -0.006);
                note = $"+1费5战可火堆添火(本幕{ctx.Map.Campfires}火)";
                return true;

            case "TOY_BOX":
                delta = baseScore + slBonus;
                note = "5件蜡制遗物每3战融1件,中期强节奏";
                return true;

            case "NUTRITIOUS_SOUP":
                delta = baseScore + (ctx.Strikes >= 3 ? 0.012 : -0.012);
                note = $"全打击附魔0费增伤余烬(当前{ctx.Strikes}张打击)";
                return true;

            case "STORYBOOK":
                delta = baseScore - (ctx.MaxHp < 65 ? 0.008 : 0.0);
                note = "至亮之焰每次扣2血上限易放干血线容错,整体中等";
                return true;

            case "TOASTY_MITTENS":
                delta = baseScore + (ctx.DeckCount >= 22 ? 0.008 : -0.010);
                note = ctx.DeckCount >= 22 ? "厚牌/消耗流加力不错" : "薄牌库回合初自动烧牌易烧核心";
                return true;

            case "BIIIG_HUG":
                delta = baseScore + (ctx.DeckCount >= 20 ? 0.008 : -0.014);
                note = ctx.DeckCount >= 20 ? "删4牌很猛但注意洗牌塞煤灰" : "薄牌洗牌频繁,煤灰污染严重";
                return true;

            case "GOLDEN_COMPASS":
                delta = baseScore;
                note = "Act2变单线且仅1精英堵路,仅原图极烂且另两项差时保底";
                return true;

            // ===================== SHARED (ACT 2/3): DARV =====================
            case "RUNIC_PYRAMID":
                delta = baseScore + (ctx.HighCostCards >= 7 ? -0.014 : 0.008);
                note = ctx.HighCostCards >= 7 ? "高费多极易卡手牌上限,慎选" : "留牌很强,但需结合角色流派防卡手牌上限";
                return true;

            case "SNECKO_EYE":
                if (ctx.AvgEnergyCost >= 1.45 || ctx.HighCostCards >= 5)
                {
                    delta = baseScore + 0.026;
                    note = $"均费较高({ctx.AvgEnergyCost:F2}),蛇眼收益高但仍拼随机";
                }
                else if (ctx.ZeroCostCards >= 4 || ctx.AvgEnergyCost <= 1.05)
                {
                    delta = baseScore - 0.028;
                    note = $"低费牌过多(均费{ctx.AvgEnergyCost:F2}),蛇眼极易内鬼";
                }
                else
                {
                    delta = baseScore;
                    note = "仅适合高均费牌组,拼随机";
                }
                return true;

            case "ASTROLABE":
                delta = baseScore + slBonus + (ctx.Basics >= 4 ? 0.004 : 0.0);
                note = "变3升3,中等稳健";
                return true;

            case "EMPTY_CAGE":
                delta = baseScore + (ctx.Curses > 0 ? 0.008 : 0.0);
                note = ctx.Curses > 0 ? $"删2可清诅咒({ctx.Curses}张),稳健" : "删2张牌,中等";
                return true;

            case "DUSTY_TOME":
                delta = baseScore;
                note = "先古牌+,看角色与当前流派契合度";
                return true;

            case "CALLING_BELL":
                delta = baseScore + slBonus;
                note = ctx.IsSlMode ? "3遗物+1诅咒(SL可看3遗物是否搭)" : "No-SL看给的稀有遗物是否适配";
                return true;

            case "BLACK_STAR":
                delta = baseScore + (ctx.Act <= 2 && ctx.Map.Elites >= 3 && ctx.HpRatio >= 0.75 ? 0.008 : -0.010);
                note = "拿了无脑走多精英路线,但零即时战力极易被冲死";
                return true;

            case "PANDORAS_BOX":
                delta = baseScore + slBonus;
                slTag = "不可SL";
                note = "塔2偏弱且已修复机制,选定后不可SL反悔!";
                return true;

            case "ECTOPLASM":
                // Best of the 4 energy relics in STS2 when truly energy-starved!
                if (ctx.HasHardEnergyDeficit)
                {
                    delta = baseScore + 0.022 + (ctx.Act >= 3 ? 0.006 : 0.0);
                    note = "缺费刚需!4加费中相对最稳(可主动避开商店路线)";
                }
                else
                {
                    delta = baseScore - 0.008;
                    note = "当前非缺费刚需;虽可避开商店但4加费二代整体偏下位";
                }
                return true;

            case "PHILOSOPHERS_STONE":
                if (ctx.HasHardEnergyDeficit)
                {
                    delta = baseScore + 0.016 + (ctx.DeckDefenseDim >= 0.65 ? 0.006 : -0.008);
                    note = "缺费刚需可考虑,但二代多段怪多且敌+2力极痛!";
                }
                else
                {
                    delta = baseScore - 0.012;
                    note = "非缺费刚需勿拿!二代多段攻击怪多,敌+2力风险极大";
                }
                return true;

            case "SOZU":
                if (ctx.HasHardEnergyDeficit)
                {
                    delta = baseScore + 0.014 - (ctx.HasExtraPotionSlots ? 0.018 : 0.0);
                    note = "缺费刚需才考虑,二代药水极强禁药水很亏";
                }
                else
                {
                    delta = baseScore - 0.012;
                    note = "二代药水强度提升大,非缺费刚需不建议禁药水";
                }
                return true;

            case "VELVET_CHOKER":
                if (ctx.HasHardEnergyDeficit && ctx.ZeroCostCards <= 2 && ctx.DrawCards <= 2)
                {
                    delta = baseScore + 0.014;
                    note = "厚重缺费牌组可考虑,仍注意每回合6牌上限卡手";
                }
                else
                {
                    delta = baseScore - 0.016;
                    note = "每回合限6牌太卡手,平均下位慎选";
                }
                return true;

            // ===================== ACT 3: NONUPEIPE =====================
            case "DELICATE_FROND":
                if (ctx.HasExtraPotionSlots)
                {
                    delta = 0.056;
                    note = $"已有{ctx.MaxPotionSlots}药水栏!联动每战补满药水必选神中神!";
                }
                else
                {
                    delta = baseScore + slBonus;
                    note = $"每战自动补满{ctx.MaxPotionSlots}药水栏,单独拿也有中等强度";
                }
                return true;

            case "JEWELRY_BOX":
            {
                double unupRatio = (double)ctx.UnupgradedCount / Math.Max(1, ctx.DeckCount);
                if (unupRatio >= 0.45 || ctx.UnupgradedRares >= 2)
                {
                    delta = baseScore + 0.014;
                    note = $"牌组缺敲(未升{ctx.UnupgradedCount}张),神化中上强力补强";
                }
                else
                {
                    delta = baseScore - 0.012;
                    note = "核心牌多已敲完,神化收益打折";
                }
                return true;
            }

            case "DIAMOND_DIADEM":
                delta = baseScore;
                note = "开局20格挡留到第2回合,防首回合鬼抽/启动裸挨打,中等";
                return true;

            case "FUR_COAT":
                delta = baseScore + slBonus;
                note = "看运气能否标到精英,降战损但对终局硬强度提升有限";
                return true;

            case "BEAUTIFUL_BRACELET":
                delta = baseScore + slBonus + (ctx.DrawCards <= 2 ? 0.008 : -0.004);
                note = ctx.DrawCards <= 2 ? "当前缺过牌可考虑(已削为随机4张附魔迅速2)" : "随机4张附魔迅速2,中等";
                return true;

            case "GLITTER":
                delta = baseScore;
                note = "中等看运气(注意:仅战斗卡牌奖励会附魔华彩)";
                return true;

            case "SIGNET_RING":
                if (ctx.Map.MaxShopsOnSinglePath >= 2)
                {
                    delta = baseScore + 0.026;
                    note = $"前方有双商店路线(单线{ctx.Map.MaxShopsOnSinglePath}商),888G直接扫空起飞!";
                }
                else if (ctx.Map.Shops >= 1)
                {
                    delta = baseScore;
                    note = "单商店888G根本花不完,性价比一般";
                }
                else
                {
                    delta = -0.026;
                    note = "前方无商店!888G纯白板切勿选";
                }
                return true;

            case "BLESSED_ANTLER":
                if (ctx.DrawCards <= 2)
                {
                    delta = baseScore - 0.016;
                    note = "当前缺过牌!开局塞3晕眩极其致命慎选";
                }
                else
                {
                    delta = baseScore + (ctx.HasHardEnergyDeficit ? 0.016 : 0.004);
                    note = "有过牌兜底+1费可考虑,仍注意首轮3晕眩";
                }
                return true;

            case "BRILLIANT_SCARF":
                if (ctx.ZeroCostCards >= 4 || (ctx.DrawCards >= 4 && ctx.AvgEnergyCost <= 1.05))
                {
                    delta = 0.022;
                    note = "高频出牌流能稳定触发第6张免费,强运转";
                }
                else
                {
                    delta = baseScore - 0.014;
                    note = "牌组很难一回合打6张,基本等于纯白板勿拿!";
                }
                return true;

            case "LOOMING_FRUIT":
                delta = baseScore;
                note = "+31上限血牛偏基米,仅卖血猛攻把血条当格挡流考虑";
                return true;

            // ===================== ACT 3: TANX =====================
            case "TANXS_WHISTLE":
                delta = baseScore;
                note = "吹哨必击晕且无视人工制品,强行打断Boss/精英关键回合!";
                return true;

            case "MEAT_CLEAVER":
                if (ctx.Map.Campfires >= 2)
                {
                    delta = baseScore + 0.010;
                    note = $"火堆烹饪=删2牌+5上限(本幕{ctx.Map.Campfires}火),优质删牌走多火路线";
                }
                else
                {
                    delta = baseScore - 0.010;
                    note = $"本幕火堆偏少({ctx.Map.Campfires}火),烹饪次数受限";
                }
                return true;

            case "THROWING_AXE":
                delta = baseScore;
                note = "每战第一张牌多打一次,高泛用强启动";
                return true;

            case "TRI_BOOMERANG":
                delta = baseScore + (ctx.StrongAttackForDouble >= 2 ? 0.012 : -0.008);
                note = ctx.StrongAttackForDouble >= 2 ? "3张主力攻击伤害翻倍,直伤质变!" : "3张攻击附魔本能翻倍,看主力攻击质量";
                return true;

            case "SPIKED_GAUNTLETS":
                if (ctx.Powers <= 2)
                {
                    delta = baseScore + (ctx.HasHardEnergyDeficit ? 0.018 : 0.006);
                    note = $"能力牌仅{ctx.Powers}张,近乎无负面+1费";
                }
                else
                {
                    delta = baseScore - 0.014;
                    note = $"能力牌较多({ctx.Powers}张),全能力+1费太伤";
                }
                return true;

            case "IRON_CLUB":
                delta = baseScore + (ctx.AvgEnergyCost <= 1.25 ? 0.006 : -0.004);
                note = "每打4张抽1张,中低费运转流畅";
                return true;

            case "SAI":
                delta = baseScore + (ctx.DeckDefenseDim < 0.50 ? 0.008 : 0.0);
                note = "每回合初自动+7格挡,稳定防御底盘";
                return true;

            case "WAR_HAMMER":
                delta = baseScore + (ctx.Map.Elites >= 2 ? 0.008 : -0.012);
                note = ctx.Map.Elites >= 2 ? $"已成型牌组冲精英({ctx.Map.Elites}精)拉上限" : "本幕精英偏少,战锤收益低";
                return true;

            case "CROSSBOW":
                delta = baseScore + (ctx.DeckDefenseDim >= 0.60 && ctx.DeckFrontloadDim < 0.50 ? 0.014 : 0.0);
                note = ctx.DeckFrontloadDim < 0.50 ? "高防乌龟但缺输出时极好用" : "每回合免费随机攻击,补直伤中等";
                return true;

            case "CLAWS":
                delta = baseScore;
                note = "变撕咬成长偏低适配少,平均下位/娱乐";
                return true;

            // ===================== ACT 3: VAKUU =====================
            case "SERE_TALON":
                if (ctx.DrawCards <= 3 || ctx.DeckCount >= 22)
                {
                    delta = baseScore + 0.020;
                    note = "少过牌/大牌组/快启动神中神!3张许愿敲后保留上限拉满";
                }
                else
                {
                    delta = baseScore + 0.004;
                    note = "3张定向检索许愿(敲后获保留),稳定提启动";
                }
                return true;

            case "CHOICES_PARADOX":
                delta = baseScore;
                note = "中上!5选1自带保留,Boss鬼抽回合能保底救命或补核心";
                return true;

            case "JEWELED_MASK":
                // Exact 1 high-cost rare powerhouse Power = 100% deterministic T1 free tutor + free draw!
                if (ctx.Powers == 1 && ctx.HighCostRarePowers == 1)
                {
                    delta = 0.056;
                    note = "全牌库仅1张高费金能力!随机变100%首回合免费打且不占抽牌,无脑必拿!";
                }
                else if (ctx.Powers >= 1 && ctx.HighCostRarePowers >= 1)
                {
                    delta = baseScore + 0.018;
                    note = $"有{ctx.HighCostRarePowers}张高费金能力(共{ctx.Powers}能力),首回合免费启动很强";
                }
                else if (ctx.Powers >= 1)
                {
                    delta = baseScore;
                    note = $"有{ctx.Powers}张能力牌但偏低费/普通,收益中等";
                }
                else
                {
                    delta = -0.028;
                    note = "当前牌组无能力牌,完全白板勿拿!";
                }
                return true;

            case "PRESERVED_FOG":
                delta = baseScore + (ctx.Basics + ctx.Curses >= 4 ? 0.008 : 0.0);
                note = "删3牌本身不错,注意愚行(固有永恒虚无)会卡首回合启动";
                return true;

            case "MUSIC_BOX":
                delta = baseScore + (ctx.AvgEnergyCost <= 1.25 ? 0.008 : -0.006);
                note = ctx.AvgEnergyCost <= 1.25 ? "低费攻击复制易打出(或配虚无流奇效)" : "复制品带虚无,高费攻击可能打不出";
                return true;

            case "WHISPERING_EARRING":
                if (ctx.DangerousAutoPlayCards > 0)
                {
                    delta = -0.045;
                    note = $"绝对禁拿!牌组含{ctx.DangerousAutoPlayCards}张危险牌,瓦库接管T1极易自杀!";
                }
                else
                {
                    delta = baseScore + slBonus + (ctx.HasHardEnergyDeficit ? 0.010 : 0.0);
                    note = "瓦库托管T1风险大,仅因瓦库池整体偏坑且无自爆牌时勉强权衡";
                }
                return true;

            case "FIDDLE":
                if (ctx.DrawCards == 0)
                {
                    delta = 0.036;
                    note = "牌组无回合内过牌!每回合白嫖+2抽神中神";
                }
                else
                {
                    delta = baseScore - 0.020;
                    note = $"牌组已有{ctx.DrawCards}张过牌,拿小提琴直接自废武功!";
                }
                return true;

            case "BLOOD_SOAKED_ROSE":
                delta = baseScore + (ctx.HasHardEnergyDeficit ? 0.006 : -0.006);
                note = "执迷永恒不可删且必须先花2费打出,平均下位慎选";
                return true;

            case "DISTINGUISHED_CAPE":
                delta = baseScore + slBonus;
                note = ctx.IsSlMode ? "3灵体+2随机诅咒(SL先看诅咒种类再决定)" : "No-SL极高危!2随机诅咒出凡庸级直接崩盘";
                return true;

            case "LORDS_PARASOL":
                delta = baseScore;
                note = "娱乐陷阱!进商店强制塞全店7张随机牌入牌库再删1,严重污染成型牌组";
                return true;

            default:
                // Unknown or newly patched Ancient relic: if present in external JSON, use JSON base + comment!
                if (rule != null)
                {
                    note = string.IsNullOrWhiteSpace(rule.Comment) ? "外置规则配置项" : rule.Comment;
                    return true;
                }
                return false;
        }
    }

    /// <summary>
    /// Patch-safe bilingual fallback evaluator for regular Events AND any newly added/reworked
    /// Ancient options not yet listed in <c>ancient_rules.json</c>.
    /// </summary>
    private static (double Delta, string Note) EvaluateGenericEventOption(
        string title,
        string desc,
        RelicModel? optRelic,
        bool isAncient,
        Player player,
        DeckContext ctx)
    {
        string text = $"{title} {desc}";
        string low = text.ToLowerInvariant();
        bool hasSozu = EventAndRelicAdvisor.HasRelic(player, "SOZU");
        bool hasEcto = EventAndRelicAdvisor.HasRelic(player, "ECTOPLASM");

        if ((low.Contains("离开") || low.Contains("无事发生") || low.Contains("leave") || low.Contains("ignore") || low.Contains("nothing"))
            && optRelic == null && desc.Length < 28 && !low.Contains("降级") && !low.Contains("downgrade"))
        {
            return (0.0, "稳健离开,不冒风险");
        }

        double score = 0.0;
        var reasons = new List<string>();

        if (optRelic != null || low.Contains("遗物") || low.Contains("relic"))
        {
            bool losingRelic = low.Contains("失去一件遗物") || low.Contains("交出") || low.Contains("lose a relic");
            if (!losingRelic)
            {
                bool rareOrAnc = optRelic?.Rarity is RelicRarity.Ancient or RelicRarity.Rare
                    || low.Contains("稀有遗物") || low.Contains("先古") || low.Contains("rare relic");
                score += rareOrAnc ? 0.026 : 0.020;
                reasons.Add(rareOrAnc ? "先古/稀有遗物" : "获得遗物");
            }
        }

        if (low.Contains("获得1点能量") || (low.Contains("energy") && (low.Contains("回合开始") || low.Contains("start of"))))
        {
            score += ctx.HasHardEnergyDeficit ? 0.032 : 0.016;
            reasons.Add(ctx.HasHardEnergyDeficit ? "+1能量补刚需" : "+1能量");
        }

        if (low.Contains("移除") || low.Contains("remove"))
        {
            // NEVER reward forced/random removal of an uncontrolled card as voluntary deck thinning!
            bool forcedRandom = low.Contains("将被移除") || low.Contains("随机移除") || low.Contains("被移除")
                || low.Contains("removed from your") || low.Contains("remove a random");
            if (forcedRandom)
            {
                score -= 0.014;
                reasons.Add("被迫移除牌(有风险)");
            }
            else
            {
                int cnt = Math.Max(1, ExtractNumberNear(text, @"移除[^\d]{0,4}(\d+)", @"remove[^\d]{0,6}(\d+)"));
                score += Math.Min(3, cnt) * (ctx.Curses > 0 ? 0.016 : 0.012) + Math.Min(ctx.Basics, 4) * 0.002;
                reasons.Add(ctx.Curses > 0 ? "可删诅咒" : "删牌提纯");
            }
        }

        if (low.Contains("变化") || low.Contains("transform"))
        {
            int cnt = Math.Max(1, ExtractNumberNear(text, @"变化[^\d]{0,4}(\d+)", @"transform[^\d]{0,6}(\d+)"));
            score += Math.Min(3, cnt) * 0.011 + Math.Min(ctx.Basics, 4) * 0.0015;
            reasons.Add("变化优化");
        }

        if (low.Contains("升级") || low.Contains("upgrade"))
        {
            int cnt = Math.Max(1, ExtractNumberNear(text, @"升级[^\d]{0,4}(\d+)", @"upgrade[^\d]{0,6}(\d+)"));
            bool all = low.Contains("所有") || low.Contains("all ");
            score += all ? 0.036 : Math.Min(4, cnt) * (ctx.UnupgradedCount > 0 ? 0.012 : 0.003);
            reasons.Add(all ? "全体升级" : "升级强化");
        }

        if (low.Contains("附魔") || low.Contains("enchant"))
        {
            score += 0.022;
            reasons.Add("附魔增益");
        }

        if (low.Contains("稀有牌") || low.Contains("rare card"))
        {
            score += 0.020;
            reasons.Add("稀有牌");
        }
        else if (low.Contains("无色牌") || low.Contains("colorless"))
        {
            score += 0.018;
            reasons.Add("无色牌");
        }

        if (low.Contains("药水") || low.Contains("potion"))
        {
            bool losingPot = low.Contains("失去") && (low.Contains("药水") || low.Contains("potion"))
                || low.Contains("放入") || low.Contains("交出") || low.Contains("lose ") && low.Contains("potion");
            if (losingPot)
            {
                score -= 0.014;
                reasons.Add("交出药水");
            }
            else if (hasSozu)
            {
                reasons.Add("添水无法得药水");
            }
            else
            {
                score += ctx.OpenPotionSlots > 0 ? 0.016 : 0.005;
                reasons.Add(ctx.OpenPotionSlots > 0 ? "补强力药水" : "药水栏已满");
            }
        }

        int goldGain = ExtractNumberNear(text, @"获得\s*(\d+)\s*金币", @"gain\s*(\d+)\s*gold");
        if (goldGain > 0)
        {
            if (hasEcto)
            {
                reasons.Add("灵体外质0G");
            }
            else
            {
                double mult = ctx.Map.Shops > 0 ? (ctx.Act <= 2 ? 0.00012 : 0.00008) : 0.00003;
                score += Math.Min(0.036, goldGain * mult);
                reasons.Add($"+{goldGain}G");
            }
        }
        int goldLoss = ExtractNumberNear(text, @"失去\s*(\d+)\s*金币", @"花费\s*(\d+)\s*金币", @"支付\s*(\d+)\s*金币", @"lose\s*(\d+)\s*gold", @"pay\s*(\d+)\s*gold");
        if (low.Contains("失去所有金币") || low.Contains("lose all gold")) goldLoss = ctx.Gold;
        if (goldLoss > 0)
        {
            score -= Math.Min(0.042, goldLoss * (ctx.Act <= 2 ? 0.00011 : 0.00007));
            reasons.Add($"-{goldLoss}G");
        }

        int hpHeal = ExtractNumberNear(text, @"恢复\s*(\d+)\s*点生命", @"回复\s*(\d+)\s*点生命", @"heal\s*(\d+)");
        if (low.Contains("恢复所有生命") || low.Contains("回复全部生命") || low.Contains("回满") || low.Contains("heal to full"))
            hpHeal = Math.Max(0, ctx.MaxHp - ctx.Hp);
        if (hpHeal > 0)
        {
            int eff = Math.Min(hpHeal, Math.Max(0, ctx.MaxHp - ctx.Hp));
            double mult = ctx.HpRatio < 0.45 ? 0.0013 : (ctx.HpRatio < 0.70 ? 0.0008 : 0.0002);
            score += Math.Min(0.042, eff * mult);
            reasons.Add(eff >= 12 ? $"回{eff}血" : "小幅回血");
        }

        int hpLoss = ExtractNumberNear(text, @"失去\s*(\d+)\s*点生命", @"受到\s*(\d+)\s*点伤害", @"lose\s*(\d+)\s*hp", @"take\s*(\d+)\s*damage");
        if (hpLoss > 0)
        {
            double ratioLoss = (double)hpLoss / ctx.MaxHp;
            double pen = ratioLoss * (ctx.HpRatio < 0.45 ? 0.14 : (ctx.HpRatio < 0.65 ? 0.085 : 0.045));
            if (ctx.Hp - hpLoss <= 12) pen += 0.045;
            score -= pen;
            reasons.Add(ctx.Hp - hpLoss <= 15 ? $"扣{hpLoss}血高危!" : $"扣{hpLoss}血");
        }

        int maxHpGain = ExtractNumberNear(text, @"最大生命值?提升\s*(\d+)", @"获得\s*(\d+)\s*点最大生命", @"gain\s*(\d+)\s*max hp");
        if (maxHpGain > 0)
        {
            score += Math.Min(0.020, maxHpGain * 0.0008);
            reasons.Add($"+{maxHpGain}上限");
        }
        int maxHpLoss = ExtractNumberNear(text, @"失去\s*(\d+)\s*点最大生命", @"最大生命值?降低\s*(\d+)", @"lose\s*(\d+)\s*max hp");
        if (maxHpLoss > 0)
        {
            score -= Math.Min(0.032, maxHpLoss * 0.0016);
            reasons.Add($"-{maxHpLoss}上限");
        }

        // Exact STS2 named curse penalty (fixes 12+ events whose text omits the word "诅咒"!)
        var (cursePen, curseTag) = EventAndRelicAdvisor.ScoreNamedCursesInText(text);
        if (cursePen > 0.0)
        {
            score -= cursePen;
            reasons.Add(curseTag);
        }

        if ((low.Contains("战斗") && (low.Contains("进入") || low.Contains("挑战") || low.Contains("对抗"))) || low.Contains("fight"))
        {
            if (ctx.HpRatio < 0.48) { score -= 0.028; reasons.Add("残血打架高危"); }
            else { score += 0.010; reasons.Add("血健可战抢收益"); }
        }

        if (reasons.Count == 0)
            reasons.Add(isAncient ? "新版本先古项(通用动态评估)" : "常规事件选项");

        return (score, string.Join(" · ", reasons.Take(3)));
    }
}
