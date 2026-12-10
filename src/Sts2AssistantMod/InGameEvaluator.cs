using MegaCrit.Sts2.Core.Combat;
using MegaCrit.Sts2.Core.Entities.Cards;
using MegaCrit.Sts2.Core.Entities.Merchant;
using MegaCrit.Sts2.Core.Entities.Players;
using MegaCrit.Sts2.Core.Entities.RestSite;
using MegaCrit.Sts2.Core.Map;
using MegaCrit.Sts2.Core.Models;
using MegaCrit.Sts2.Core.Rooms;
using MegaCrit.Sts2.Core.Runs;

namespace Sts2AssistantMod;

public sealed record DeckEvalResult(
    double ExpectedWinRate,
    double CompositeScore,
    bool IsNeural,
    Dictionary<string, double> Dimensions
);

public sealed record CardOptionRating(
    string CardId,
    string CardTitle,
    double DeltaWinRate,
    string Grade,
    string Slang,
    string Badge,
    string ColorHex,
    Dictionary<string, double> DimDeltas,
    string ContextTag = ""
);

public sealed record ShopRecommendation(
    string Label,
    int GoldCost,
    double DeltaScore,
    string Badge,
    string ColorHex,
    string Note
);

public sealed record RestRecommendation(
    bool PreferRest,
    string Reason,
    List<CardOptionRating> TopUpgrades
);

public sealed record MapBranchRecommendation(
    string CoordText,
    string PointType,
    double Score,
    string Note
);

public sealed record EventOptionRecommendation(
    string Title,
    double DeltaScore,
    string Badge,
    string ColorHex,
    string Note,
    bool IsLocked,
    double SharePercent = 0.0,
    string SlTag = ""
);

/// <summary>
/// Pure C# version-adaptive Dynamic Deck & Scene Evaluator running directly on live STS2 models.
/// Uses NeuralValueEngine (.sts2w) automatically when weights are present, while always computing
/// the 6-dimension explainability breakdown and covering Card Rewards, Shop, Rest Site, Map, and Combat.
/// </summary>
public static class InGameEvaluator
{
    public static EntityPolicyEngine? PolicyEngine { get; set; }
    public static NeuralValueEngine? NeuralEngine { get; set; }

    private static double Sigmoid(double x) => x >= 0 ? 1.0 / (1.0 + Math.Exp(-x)) : Math.Exp(x) / (1.0 + Math.Exp(x));

    private static string SafeTitle(CardModel c)
    {
        try { return string.IsNullOrWhiteSpace(c.Title) ? c.Id.Entry : c.Title; }
        catch { return c.Id.Entry; }
    }

    private static double GetVar(CardModel c, params string[] names)
    {
        try
        {
            foreach (var dv in c.DynamicVars.Values)
            {
                var low = dv.Name.ToLowerInvariant();
                foreach (var n in names)
                {
                    if (low == n) return (double)dv.BaseValue;
                }
            }
        }
        catch { }
        return 0.0;
    }

    private static Dictionary<string, double> CardContrib(CardModel c)
    {
        if (c.Type is CardType.Curse or CardType.Status)
        {
            return new Dictionary<string, double>
            {
                ["frontload"] = -0.25,
                ["aoe"] = -0.10,
                ["defense"] = -0.25,
                ["cycle"] = -0.45,
                ["scaling"] = -0.15,
                ["boss_tech"] = -0.20,
            };
        }

        var cost = c.EnergyCost?.GetResolved() ?? 1;
        var isX = c.EnergyCost?.CostsX ?? false;
        var effCost = Math.Max(0.75, cost + (isX ? 1.0 : 0.0));
        var hits = Math.Max(1.0, GetVar(c, "repeat", "hits"));
        var dmg = GetVar(c, "damage", "calculateddamage") * hits;
        var blk = GetVar(c, "block", "calculatedblock");
        var draw = GetVar(c, "cards", "carddraw", "draw");
        var energy = GetVar(c, "energy");
        var heal = GetVar(c, "heal");
        var vuln = GetVar(c, "vulnerablepower", "vulnerable") > 0;
        var weak = GetVar(c, "weakpower", "weak") > 0;
        var str = GetVar(c, "strengthpower", "strength") > 0;
        var isAoe = c.TargetType is TargetType.AllEnemies or TargetType.RandomEnemy;
        var exhausts = c.Keywords?.Contains(CardKeyword.Exhaust) ?? false;

        var rarityBonus = c.Rarity switch
        {
            CardRarity.Rare => 0.32,
            CardRarity.Uncommon => 0.16,
            CardRarity.Common => 0.05,
            CardRarity.Basic => -0.10,
            _ => 0.0,
        };
        var upBonus = c.IsUpgraded ? 0.12 : 0.0;

        var frontload = (dmg / effCost) / 11.0 + (vuln ? 0.25 : 0.0);
        if (c.Type == CardType.Attack && dmg == 0) frontload += 0.45;
        var aoe = isAoe ? (dmg / effCost) / 9.0 + 0.45 : 0.0;
        var defense = (blk / effCost) / 9.0 + (weak ? 0.28 : 0.0) + heal / 10.0;
        var cycle = (draw * 0.42 + energy * 0.65) / Math.Max(1.0, cost + 0.5) + (cost == 0 && !isX ? 0.20 : 0.0);
        var scaling = (str ? 0.85 : 0.0) + (c.Type == CardType.Power ? 0.85 : 0.0) + (exhausts && (blk > 0 || dmg > 0 || draw > 0) ? 0.25 : 0.0);
        var bossTech = 0.45 * scaling + 0.35 * defense + (weak ? 0.20 : 0.0) + (vuln ? 0.20 : 0.0);

        var scale = 1.0 + rarityBonus + upBonus;
        return new Dictionary<string, double>
        {
            ["frontload"] = frontload * scale,
            ["aoe"] = aoe * scale,
            ["defense"] = defense * scale,
            ["cycle"] = cycle * scale,
            ["scaling"] = scaling * scale,
            ["boss_tech"] = bossTech * scale,
        };
    }

    public static DeckEvalResult EvaluateDeck(
        RunState runState,
        Player player,
        IReadOnlyList<CardModel> deck,
        int goldDelta = 0,
        int hpDelta = 0,
        int maxHpDelta = 0,
        RelicModel? extraRelic = null)
    {
        var act = runState.CurrentActIndex + 1;
        var floor = runState.ActFloor;
        var asc = runState.AscensionLevel;
        var n = Math.Max(1, deck.Count);

        var sums = new Dictionary<string, double>
        {
            ["frontload"] = 0, ["aoe"] = 0, ["defense"] = 0,
            ["cycle"] = 0, ["scaling"] = 0, ["boss_tech"] = 0,
        };
        int curses = 0, basics = 0, highCost = 0;

        foreach (var c in deck)
        {
            if (c.Type is CardType.Curse or CardType.Status) curses++;
            if (c.Rarity == CardRarity.Basic) basics++;
            if ((c.EnergyCost?.GetResolved() ?? 0) >= 2) highCost++;
            var contrib = CardContrib(c);
            foreach (var kv in contrib) sums[kv.Key] += kv.Value;
        }

        // STS2 decks naturally run slightly thicker than STS1 infinite decks
        var ideal = 19.0 + 4.0 * Math.Max(0, act - 1);
        var bloat = Math.Max(0.0, (n - ideal) / 20.0);
        var norm = Math.Sqrt(n / 13.0);

        var dims = new Dictionary<string, double>
        {
            ["frontload"] = Sigmoid((sums["frontload"] / norm) * 0.55 - 1.15 - 0.45 * bloat),
            ["aoe"] = Sigmoid((sums["aoe"] / Math.Max(1.0, norm * 0.8)) * 0.9 - 0.85),
            ["defense"] = Sigmoid((sums["defense"] / norm) * 0.60 - 1.15 - 0.45 * bloat),
            ["cycle"] = Sigmoid((sums["cycle"] / norm) * 0.85 - 0.55 - 0.55 * bloat - 0.08 * Math.Max(0, highCost - 4)),
            ["scaling"] = Sigmoid((sums["scaling"] / Math.Max(1.0, norm * 0.85)) * 0.70 - 1.05),
            ["boss_tech"] = Sigmoid((sums["boss_tech"] / Math.Max(1.0, norm * 0.85)) * 0.60 - 1.10),
        };

        var deckScore = act <= 1
            ? dims["frontload"] * 0.34 + dims["aoe"] * 0.14 + dims["defense"] * 0.24 + dims["cycle"] * 0.12 + dims["scaling"] * 0.10 + dims["boss_tech"] * 0.06
            : act == 2
                ? dims["frontload"] * 0.18 + dims["aoe"] * 0.22 + dims["defense"] * 0.24 + dims["cycle"] * 0.16 + dims["scaling"] * 0.12 + dims["boss_tech"] * 0.08
                : dims["frontload"] * 0.10 + dims["aoe"] * 0.12 + dims["defense"] * 0.22 + dims["cycle"] * 0.16 + dims["scaling"] * 0.22 + dims["boss_tech"] * 0.18;

        var maxHp = Math.Max(1, (player.Creature?.MaxHp ?? 80) + maxHpDelta);
        var hp = Math.Clamp((player.Creature?.CurrentHp ?? 64) + hpDelta, 0, maxHp);
        var hpRatio = (double)hp / maxHp;
        var relicScore = Math.Min(0.30, ((player.Relics?.Count ?? 0) + (extraRelic != null ? 1 : 0)) * 0.028);
        var potScore = Math.Min(0.10, (player.Potions?.Count(p => p != null) ?? 0) * 0.04);
        var goldScore = Math.Min(0.08, Math.Max(0, player.Gold + goldDelta) / 2500.0);
        var progress = (act - 1) * 0.22 + (floor / 50.0) * 0.15;

        var logit =
            (deckScore - 0.45) * 4.4
            + (hpRatio - 0.55) * 2.2
            + relicScore * 3.0
            + potScore * 2.5
            + goldScore * 2.0
            + progress
            - curses * 0.135
            - Math.Max(0, basics - 5) * 0.03
            - 0.14 * asc;

        var baseWr = Sigmoid(logit);

        if (PolicyEngine != null)
        {
            try
            {
                var obs = PolicyLiveEncoder.BuildMacroEvalObs(PolicyEngine, runState, player, deck, goldDelta, hpDelta, maxHpDelta, extraRelic);
                var res = PolicyEngine.Forward(obs);
                // Calibrate V4 RL Critic Value + Aux Progress onto realistic human win-rate scale
                // (raw aux[0] was trained on stochastic exploration rollouts ~0.3% WR, so never display raw aux[0]!)
                double expectedVal = 0.70 + (act - 1) * 0.45 + (floor / 17.0) * 0.35;
                double expectedProg = Math.Clamp(((act - 1) * 17.0 + floor) / 51.0, 0.0, 1.0);
                double v4Adj = Math.Clamp(
                    (res.Value - expectedVal) * 0.085
                    + (res.AuxScore.Progress - expectedProg) * 0.15
                    + res.AuxScore.WinProb * 0.25,
                    -0.22,
                    0.26);
                double calWr = Math.Clamp(baseWr + v4Adj, 0.03, 0.96);
                double comp = calWr + 0.06 * res.Value;
                return new DeckEvalResult(calWr, comp, true, dims);
            }
            catch
            {
                // Safe fallback to V2 or analytical model if any live field is unexpected
            }
        }

        if (NeuralEngine != null)
        {
            try
            {
                var ns = NeuralEngine.EvaluateLiveState(runState, player, deck, goldDelta, hpDelta, maxHpDelta, extraRelic);
                double calWr = ns.WinProb >= 0.02 ? ns.WinProb : Math.Clamp(0.65 * baseWr + 0.35 * ns.Composite, 0.03, 0.96);
                return new DeckEvalResult(calWr, ns.Composite, true, dims);
            }
            catch
            {
                // Safe fallback to analytical model if any live field is unexpected
            }
        }

        return new DeckEvalResult(baseWr, baseWr, false, dims);
    }

    private static double EffectiveDelta(DeckEvalResult cand, DeckEvalResult baseline)
    {
        double dwr = cand.ExpectedWinRate - baseline.ExpectedWinRate;
        if (!cand.IsNeural || Math.Abs(dwr) >= 0.002) return dwr;
        return cand.CompositeScore - baseline.CompositeScore;
    }

    public static (DeckEvalResult BaseEval, List<CardOptionRating> Ratings) RateCardOptions(
        RunState runState,
        Player player,
        IEnumerable<CardModel> options,
        RatingFormatter formatter,
        bool canSkip = true)
    {
        var optList = options.Where(c => c != null).ToList();
        var baseDeck = player.Deck?.Cards?.Where(c => c != null).ToList() ?? new List<CardModel>();
        var baseEval = EvaluateDeck(runState, player, baseDeck);
        var bossReport = ActStrategyPlanner.AnalyzeBossStrategy(runState, player, baseEval);
        var list = new List<CardOptionRating>();
        bool hasPaelsWing = EventAndRelicAdvisor.HasRelic(player, "PAELS_WING");

        // Run real v4 policy actor over [card_0..N, (optional skip)] in one ~1.5ms pass
        PolicyInferenceResult? v4Res = null;
        int skipIdx = -1;
        if (PolicyEngine != null && optList.Count > 0)
        {
            try
            {
                var obs = PolicyLiveEncoder.BuildCardRewardObs(PolicyEngine, runState, player, optList, canSkip: canSkip);
                v4Res = PolicyEngine.Forward(obs);
                skipIdx = canSkip ? obs.Actions.Count - 1 : -1;
            }
            catch { v4Res = null; }
        }

        double avgCardLogit = 0.0;
        if (v4Res != null && !canSkip && v4Res.Logits.Length > 0)
        {
            int cnt = Math.Min(optList.Count, v4Res.Logits.Length);
            double sum = 0.0;
            for (int i = 0; i < cnt; i++) sum += v4Res.Logits[i];
            avgCardLogit = cnt > 0 ? sum / cnt : 0.0;
        }

        for (int idx = 0; idx < optList.Count; idx++)
        {
            var card = optList[idx];
            var candDeck = new List<CardModel>(baseDeck.Count + 1);
            candDeck.AddRange(baseDeck);
            candDeck.Add(card);
            var ev = EvaluateDeck(runState, player, candDeck);
            var (ctxAdj, ctxTag) = ActStrategyPlanner.EvaluateCardContextAdjustment(runState, player, card, bossReport);
            double delta = EffectiveDelta(ev, baseEval) + ctxAdj;
            string mergedTag = ctxTag;

            if (v4Res != null && idx < v4Res.Logits.Length)
            {
                double probPct = v4Res.Probs[idx] * 100.0;
                if (canSkip && skipIdx >= 0 && skipIdx < v4Res.Logits.Length)
                {
                    // Blend v4 policy preference (logit relative to Skip) with counterfactual value & Boss tech
                    double relLogit = v4Res.Logits[idx] - v4Res.Logits[skipIdx];
                    double policyDelta = Math.Clamp(relLogit * 0.016, -0.045, 0.075);
                    delta = 0.65 * policyDelta + 0.35 * EffectiveDelta(ev, baseEval) + ctxAdj;
                    double skipPct = v4Res.Probs[skipIdx] * 100.0;
                    string aiPart = skipPct >= 50.0
                        ? (hasPaelsWing ? $"AI:{probPct:F0}%·偏献祭佩尔之翼" : $"AI:{probPct:F0}%·偏跳过{skipPct:F0}%")
                        : $"AI:{probPct:F0}%";
                    mergedTag = string.IsNullOrEmpty(ctxTag) ? aiPart : $"{aiPart}·{ctxTag}";
                }
                else
                {
                    // Mandatory pick (canSkip == false): never say "偏跳过"
                    double relLogit = v4Res.Logits[idx] - avgCardLogit;
                    double policyDelta = Math.Clamp(relLogit * 0.018 + 0.015, -0.025, 0.075);
                    delta = 0.65 * policyDelta + 0.35 * EffectiveDelta(ev, baseEval) + ctxAdj;
                    string aiPart = $"AI:{probPct:F0}%·必选";
                    mergedTag = string.IsNullOrEmpty(ctxTag) ? aiPart : $"{aiPart}·{ctxTag}";
                }
            }

            var tier = formatter.Classify(delta);
            var badge = formatter.FormatBadge(delta);
            var deltas = new Dictionary<string, double>();
            foreach (var kv in baseEval.Dimensions)
                deltas[kv.Key] = ev.Dimensions[kv.Key] - kv.Value;

            list.Add(new CardOptionRating(
                card.Id.ToString(),
                SafeTitle(card),
                delta,
                tier.Grade,
                tier.Slang,
                badge,
                tier.ColorHex,
                deltas,
                mergedTag));
        }
        return (baseEval, list);
    }

    /// <summary>Evaluate stocked shop cards, card removal (accounting for STS2 steep removal cost >= 175G), relics, and potions.</summary>
    public static (DeckEvalResult BaseEval, List<ShopRecommendation> Items) RateShop(
        RunState runState,
        Player player,
        MerchantInventory inv,
        RatingFormatter formatter)
    {
        var baseDeck = player.Deck?.Cards?.Where(c => c != null).ToList() ?? new List<CardModel>();
        var baseEval = EvaluateDeck(runState, player, baseDeck);
        var bossReport = ActStrategyPlanner.AnalyzeBossStrategy(runState, player, baseEval);
        var recs = new List<ShopRecommendation>();
        int gold = player.Gold;
        bool hasMawBank = EventAndRelicAdvisor.HasActiveRelic(player, "MAW_BANK");
        bool hasSozu = EventAndRelicAdvisor.HasRelic(player, "SOZU");
        bool hasBeltBuckle = EventAndRelicAdvisor.HasRelic(player, "BELT_BUCKLE");
        bool hasMoltenEgg = EventAndRelicAdvisor.HasRelic(player, "MOLTEN_EGG");
        bool hasToxicEgg = EventAndRelicAdvisor.HasRelic(player, "TOXIC_EGG");
        bool hasFrozenEgg = EventAndRelicAdvisor.HasRelic(player, "FROZEN_EGG");
        bool hasFresnel = EventAndRelicAdvisor.HasRelic(player, "FRESNEL_LENS");

        if (hasMawBank)
        {
            recs.Add(new ShopRecommendation(
                "⚠️ 巨口储蓄罐生效中",
                0,
                0.088,
                "花钱将永久失效",
                "#FFA726",
                "买任意物品/删牌均停止每层+12G, 非核心大件建议存钱离开"));
        }

        // Run real v4 shop policy once (~1.5ms) over Leave / Remove / Buy Card / Buy Relic / Buy Potion
        var v4ShopMap = new Dictionary<object, (double RelDelta, double ProbPct)>();
        double v4LeavePct = 0.0;
        if (PolicyEngine != null)
        {
            try
            {
                var shopObs = PolicyLiveEncoder.BuildShopObs(PolicyEngine, runState, player, inv);
                var shopRes = PolicyEngine.Forward(shopObs);
                float leaveLogit = shopRes.Logits.Length > 0 ? shopRes.Logits[0] : 0f;
                v4LeavePct = shopRes.Probs.Length > 0 ? shopRes.Probs[0] * 100.0 : 0.0;
                for (int ai = 1; ai < shopObs.Actions.Count && ai < shopRes.Logits.Length; ai++)
                {
                    var payload = shopObs.Actions[ai].Payload;
                    if (payload == null) continue;
                    double relDelta = Math.Clamp((shopRes.Logits[ai] - leaveLogit) * 0.015, -0.04, 0.075);
                    v4ShopMap[payload] = (relDelta, shopRes.Probs[ai] * 100.0);
                }
            }
            catch { v4ShopMap.Clear(); }
        }

        // 1. Stocked cards affordable right now
        foreach (var entry in inv.CharacterCardEntries.Concat(inv.ColorlessCardEntries))
        {
            var card = entry.CreationResult?.Card;
            if (!entry.IsStocked || card == null || entry.Cost > gold) continue;

            CardModel evalCard = card;
            try
            {
                var fresh = ModelDb.GetById<CardModel>(card.Id).ToMutable();
                for (int u = 0; u < card.CurrentUpgradeLevel; u++)
                {
                    fresh.UpgradeInternal();
                    fresh.FinalizeUpgradeInternal();
                }
                evalCard = fresh;
            }
            catch { }

            var (ctxAdj, ctxTag) = ActStrategyPlanner.EvaluateCardContextAdjustment(runState, player, evalCard, bossReport);
            double delta;
            string aiNote = "";
            if (v4ShopMap.TryGetValue(entry, out var v4p))
            {
                delta = v4p.RelDelta + ctxAdj;
                aiNote = $"AI:{v4p.ProbPct:F0}% ";
            }
            else
            {
                var candDeck = new List<CardModel>(baseDeck.Count + 1);
                candDeck.AddRange(baseDeck);
                candDeck.Add(evalCard);
                var ev = EvaluateDeck(runState, player, candDeck, goldDelta: -entry.Cost);
                delta = EffectiveDelta(ev, baseEval) + ctxAdj;
            }
            var tier = formatter.Classify(delta);
            string saleTag = entry.IsOnSale ? "打折 " : "";
            string eggTag = "";
            if (!card.IsUpgraded && ((hasMoltenEgg && card.Type == CardType.Attack) || (hasToxicEgg && card.Type == CardType.Skill) || (hasFrozenEgg && card.Type == CardType.Power)))
                eggTag = "·蛋白升+ ";
            else if (hasFresnel && GetVar(evalCard, "block", "calculatedblock") > 0)
                eggTag = "·透镜+格挡 ";
            string note = string.IsNullOrEmpty(ctxTag)
                ? $"{aiNote}{saleTag}{eggTag}{entry.Cost}G"
                : $"{aiNote}{saleTag}{eggTag}{entry.Cost}G · {ctxTag}";
            recs.Add(new ShopRecommendation(
                $"[买牌] {SafeTitle(card)}",
                entry.Cost,
                delta,
                formatter.FormatBadge(delta),
                tier.ColorHex,
                note));
        }

        // 2. Card Removal — incorporates STS2 escalating removal cost economics!
        var removal = inv.CardRemovalEntry;
        if (removal != null && removal.IsStocked && removal.Cost <= gold && baseDeck.Count > 5)
        {
            // Fast worst-card identification: Curse -> Status -> unupgraded Basic Strike/Defend
            CardModel? worstCard = baseDeck
                .OrderByDescending(c =>
                    c.Type == CardType.Curse && c.Id.Entry != "ASCENDERS_BANE" ? 100
                    : c.Type == CardType.Status ? 80
                    : c.Rarity == CardRarity.Basic && !c.IsUpgraded ? (c.Type == CardType.Attack ? 55 : 50)
                    : c.Rarity == CardRarity.Basic ? 35
                    : 0)
                .FirstOrDefault();

            if (worstCard != null)
            {
                bool isCurse = worstCard.Type is CardType.Curse or CardType.Status;
                double baseRemDelta;
                string aiNote = "";
                if (v4ShopMap.TryGetValue(removal, out var v4r))
                {
                    baseRemDelta = v4r.RelDelta;
                    aiNote = $"AI:{v4r.ProbPct:F0}% ";
                }
                else
                {
                    var cand = baseDeck.Where(c => !ReferenceEquals(c, worstCard)).ToList();
                    var ev = EvaluateDeck(runState, player, cand, goldDelta: -removal.Cost);
                    baseRemDelta = EffectiveDelta(ev, baseEval);
                }

                double costPenalty = 0.0;
                string econNote = $"{aiNote}{removal.Cost}G";
                if (!isCurse && removal.Cost >= 200)
                {
                    costPenalty = 0.025;
                    econNote = $"{aiNote}{removal.Cost}G · 删牌过贵,优先遗物/强牌/药水";
                }
                else if (!isCurse && removal.Cost >= 175)
                {
                    costPenalty = 0.015;
                    econNote = $"{aiNote}{removal.Cost}G · 偏贵,权衡遗物与药水";
                }
                double adjDelta = baseRemDelta - costPenalty;
                var tier = formatter.Classify(adjDelta);
                recs.Add(new ShopRecommendation(
                    $"[删牌] {SafeTitle(worstCard)}",
                    removal.Cost,
                    adjDelta,
                    formatter.FormatBadge(adjDelta),
                    tier.ColorHex,
                    econNote));
            }
        }

        // 3. Stocked Relics
        foreach (var r in inv.RelicEntries)
        {
            if (!r.IsStocked || r.Model == null || r.Cost > gold) continue;
            string rKey = r.Model.Id.Entry.ToUpperInvariant();
            string rName = AncientBlessingEvaluator.SafeLoc(r.Model.Title);
            if (string.IsNullOrWhiteSpace(rName)) rName = r.Model.Id.Entry;

            if (rKey is "FAKE_SNECKO_EYE" or "FAKE_MERCHANTS_RUG")
            {
                recs.Add(new ShopRecommendation(
                    $"[遗物] {rName}",
                    r.Cost,
                    -0.08,
                    "🚫假货陷阱严禁购买!",
                    "#FF4D4F",
                    rKey == "FAKE_SNECKO_EYE" ? "只混乱不加抽牌, 纯毒药!" : "0效果纯骗钱地毯!"));
                continue;
            }

            double estDelta = 0.022 - (r.Cost / 12000.0);
            string rNote = $"{r.Cost}G";
            if (v4ShopMap.TryGetValue(r, out var v4rel))
            {
                estDelta = 0.65 * v4rel.RelDelta + 0.35 * estDelta;
                rNote = $"AI:{v4rel.ProbPct:F0}% {r.Cost}G";
            }
            if (rKey == "MINIATURE_TENT") { estDelta += 0.024; rNote += " · 火堆全选项通吃神物!"; }
            else if (rKey == "MEMBERSHIP_CARD") { estDelta += 0.022; rNote += " · 商店永久半价!"; }
            else if (rKey == "DRAGON_FRUIT" && EventAndRelicAdvisor.HasRelic(player, "LUCKY_FYSH"))
            {
                estDelta += 0.018;
                rNote += " · 联动幸运异鱼无限+MaxHP!";
            }
            else if (rKey == "POTION_BELT" && hasSozu)
            {
                estDelta -= 0.030;
                rNote += " · 添水禁药买腰带无用";
            }
            var tier = formatter.Classify(estDelta);
            recs.Add(new ShopRecommendation(
                $"[遗物] {rName}",
                r.Cost,
                estDelta,
                formatter.FormatBadge(estDelta),
                tier.ColorHex,
                rNote));
        }

        // 4. Stocked Potions if open slot (skip if Sozu; respect BeltBuckle!)
        int curPots = player.Potions?.Count(p => p != null) ?? 0;
        int maxPots = Math.Max(2, player.MaxPotionCount);
        if (!hasSozu && curPots < maxPots)
        {
            foreach (var p in inv.PotionEntries)
            {
                if (!p.IsStocked || p.Model == null || p.Cost > gold) continue;
                var (estDelta, potNote) = ActStrategyPlanner.EvaluateShopPotion(p.Model, p.Cost, bossReport);
                if (hasBeltBuckle && curPots == 0 && !ActStrategyPlanner.Rules.BossKillerPotions.ContainsKey(p.Model.Id.Entry.ToUpperInvariant()))
                {
                    estDelta -= 0.025;
                    potNote += " · 腰带扣空栏敏捷慎买";
                }
                if (v4ShopMap.TryGetValue(p, out var v4pot))
                {
                    estDelta = 0.55 * v4pot.RelDelta + 0.45 * estDelta;
                    potNote = $"AI:{v4pot.ProbPct:F0}% {potNote}";
                }
                var tier = formatter.Classify(estDelta);
                string pName = AncientBlessingEvaluator.SafeLoc(p.Model.Title);
                if (string.IsNullOrWhiteSpace(pName)) pName = p.Model.Id.Entry;
                recs.Add(new ShopRecommendation(
                    $"[药水] {pName}",
                    p.Cost,
                    estDelta,
                    formatter.FormatBadge(estDelta),
                    tier.ColorHex,
                    potNote));
            }
        }

        if (v4LeavePct >= 55.0)
        {
            recs.Add(new ShopRecommendation(
                "[存钱] 离开商店",
                0,
                0.018,
                $"AI:{v4LeavePct:F0}% 建议存钱",
                "#90CAF9",
                "留金币等后续商店/强力遗物"));
        }

        return (baseEval, recs.OrderByDescending(x => x.DeltaScore).Take(6).ToList());
    }

    /// <summary>Evaluate Rest Site: Rest HP recovery vs Top-3 Smith upgrades by V4 Policy + counterfactual ΔWR.</summary>
    public static (DeckEvalResult BaseEval, RestRecommendation Rec) RateRestSite(
        RunState runState,
        Player player,
        RatingFormatter formatter)
    {
        var baseDeck = player.Deck?.Cards?.Where(c => c != null).ToList() ?? new List<CardModel>();
        var baseEval = EvaluateDeck(runState, player, baseDeck);
        var hp = player.Creature?.CurrentHp ?? 50;
        var maxHp = Math.Max(1, player.Creature?.MaxHp ?? 80);
        double hpRatio = (double)hp / maxHp;
        int floor = runState.ActFloor;

        bool preferRest = hpRatio < 0.45 || (floor >= 13 && hpRatio < 0.62);
        string reason = preferRest
            ? $"血量偏低 ({hp}/{maxHp}, {hpRatio * 100:F0}%) → 推荐先睡觉回血"
            : $"血量健康 ({hp}/{maxHp}, {hpRatio * 100:F0}%) → 推荐锻造升级";

        if (PolicyEngine != null)
        {
            try
            {
                var restObs = PolicyLiveEncoder.BuildRestSiteObs(PolicyEngine, runState, player);
                var restRes = PolicyEngine.Forward(restObs);
                if (restRes.Probs.Length >= 2)
                {
                    double healPct = restRes.Probs[0] * 100.0;
                    double smithPct = restRes.Probs[1] * 100.0;
                    preferRest = healPct > smithPct;
                    reason = preferRest
                        ? $"AI:{healPct:F0}% 睡觉 vs {smithPct:F0}% 锻造 ({hp}/{maxHp}) → 推荐先回血"
                        : $"AI:{smithPct:F0}% 锻造 vs {healPct:F0}% 睡觉 ({hp}/{maxHp}) → 推荐升级";
                }
            }
            catch { }
        }

        // Inspect all live STS2 RestSiteOptions (11 subclasses) & campfire-modifying Relics!
        var restOptions = runState.CurrentRoom is RestSiteRoom rsr ? rsr.Options : null;
        bool HasEnabledOption(string key) =>
            restOptions != null && restOptions.Any(o =>
                o != null && o.IsEnabled &&
                ((o.OptionId?.Contains(key, StringComparison.OrdinalIgnoreCase) ?? false)
                 || o.GetType().Name.Contains(key, StringComparison.OrdinalIgnoreCase)));

        var specials = new List<string>();
        int actNum = runState.CurrentActIndex + 1;
        bool isPreBoss = floor >= 14;
        bool isAct3PreBoss = actNum >= 3 && isPreBoss;
        bool hasRegalPillow = EventAndRelicAdvisor.HasRelic(player, "REGAL_PILLOW");
        bool hasPantograph = EventAndRelicAdvisor.HasRelic(player, "PANTOGRAPH");
        bool hasMeat = EventAndRelicAdvisor.HasRelic(player, "MEAT_ON_THE_BONE");
        bool hasRedSkull = EventAndRelicAdvisor.HasRelic(player, "RED_SKULL");
        bool hasBloodVial = EventAndRelicAdvisor.HasRelic(player, "BLOOD_VIAL");
        bool hasRedMask = EventAndRelicAdvisor.HasRelic(player, "RED_MASK");
        bool hasBurnOrBlack = EventAndRelicAdvisor.HasRelic(player, "BURNING_BLOOD") || EventAndRelicAdvisor.HasRelic(player, "BLACK_BLOOD");

        int rawHeal = (int)Math.Round(maxHp * 0.30) + (hasRegalPillow ? 15 : 0);
        int overflowHp = Math.Max(0, (hp + rawHeal) - maxHp);
        int pantoHp = (isPreBoss && hasPantograph) ? Math.Min(maxHp, hp + 25) : hp;
        double pantoRatio = (double)pantoHp / maxHp;

        if (!isAct3PreBoss)
        {
            if (isPreBoss && hasPantograph && pantoRatio >= 0.80)
            {
                preferRest = false;
                specials.Add($"📏 缩放仪进Boss自动+25血(等效{pantoHp}/{maxHp}) → 无需睡觉,优先锻造/其他!");
            }
            else if (overflowHp > 0)
            {
                preferRest = false;
                specials.Add($"💧 睡觉将溢出{overflowHp}血(浪费治疗) → 非三层Boss前优先锻造/其他!");
            }

            if (hasMeat && hasRedSkull && hpRatio >= 0.35 && hpRatio <= 0.62)
            {
                preferRest = false;
                specials.Add("🍖💀 带骨肉+红头骨联动(半血+3力量且战后+12血) → 切忌睡觉破联动!");
            }
            else if (hasMeat && (hasBloodVial || hasRedMask || hasBurnOrBlack) && hpRatio >= 0.44 && hpRatio <= 0.62)
            {
                preferRest = false;
                specials.Add("🍖🩸 带骨肉+续命/红面具控血体系 → 尽量别睡觉,优先锻造/其他!");
            }
            else if (hasBloodVial && hasRedMask && hpRatio >= 0.55)
            {
                specials.Add("🩸🎭 小血瓶+红面具首回合虚弱兜底 → 血线安全可大胆敲牌!");
            }
        }

        bool hasTent = EventAndRelicAdvisor.HasRelic(player, "MINIATURE_TENT");
        if (hasTent)
            specials.Add("⛺ 微型帐篷生效：本火堆全部选项可依次点完!");

        var candle = player.Relics?.FirstOrDefault(r => r != null && r.Id.Entry.Equals("PUMPKIN_CANDLE", StringComparison.OrdinalIgnoreCase));
        if (candle != null || HasEnabledOption("KINDLE"))
        {
            int rem = candle?.DisplayAmount ?? 0;
            specials.Add(rem <= 1
                ? "★最高优先：添火续充能(+1能量)!"
                : $"可添火续充能(当前余{rem}战)");
        }
        if (EventAndRelicAdvisor.HasRelic(player, "MEAT_CLEAVER") || HasEnabledOption("COOK"))
            specials.Add("★强烈推荐：烹饪(删2牌+5MaxHP)!");
        if (EventAndRelicAdvisor.HasActiveRelic(player, "BYRDONIS_EGG") || HasEnabledOption("HATCH"))
            specials.Add("★推荐：孵化异鸟蛋得永久战宠!");
        if (HasEnabledOption("EVOLVE"))
            specials.Add("★推荐：进化异鸟宝宝!");
        if (HasEnabledOption("CLONE"))
            specials.Add("★可克隆所有[克隆]附魔牌!");
        if (HasEnabledOption("RESTORE"))
            specials.Add("可回复战宠瓦皮生命");
        if (EventAndRelicAdvisor.HasRelic(player, "SHOVEL") || HasEnabledOption("DIG"))
            specials.Add(hpRatio >= 0.55 ? "★可[挖掘]白嫖遗物!" : "可[挖掘]遗物(先看血线)");
        var girya = player.Relics?.FirstOrDefault(r => r != null && r.Id.Entry.Equals("GIRYA", StringComparison.OrdinalIgnoreCase));
        if ((girya != null && girya.DisplayAmount < 3) || HasEnabledOption("LIFT"))
            specials.Add($"可[举重]永久+1力量({girya?.DisplayAmount ?? 0}/3)");

        // Sleep 4-piece combo (Regal Pillow / Stone Humidifier / Dream Catcher / Tiny Mailbox without Sozu)
        var sleepCombos = new List<string>();
        if (EventAndRelicAdvisor.HasRelic(player, "REGAL_PILLOW")) sleepCombos.Add("枕头+15血");
        if (EventAndRelicAdvisor.HasRelic(player, "STONE_HUMIDIFIER")) sleepCombos.Add("加湿器+MaxHP");
        if (EventAndRelicAdvisor.HasRelic(player, "DREAM_CATCHER")) sleepCombos.Add("捕梦网选牌");
        if (EventAndRelicAdvisor.HasRelic(player, "TINY_MAILBOX") && !EventAndRelicAdvisor.HasRelic(player, "SOZU"))
            sleepCombos.Add("小邮箱送药水");
        if (sleepCombos.Count > 0)
        {
            specials.Add($"睡觉联动: {string.Join("+", sleepCombos)}");
            if (sleepCombos.Count >= 2 && hpRatio < 0.85) preferRest = true;
        }

        if (specials.Count > 0)
            reason = string.Join("\n", specials.Take(3)) + "\n" + reason;

        var seenIds = new HashSet<string>();
        var uniqueUpgradable = new List<(int DeckIdx, CardModel Card)>();
        for (int i = 0; i < baseDeck.Count; i++)
        {
            var c = baseDeck[i];
            if (!c.IsUpgradable) continue;
            string dedupKey = $"{c.Id}:{c.CurrentUpgradeLevel}";
            if (seenIds.Add(dedupKey)) uniqueUpgradable.Add((i, c));
        }

        // Run real v4 upgrade policy once over all unique upgradable cards (~1.5ms)
        var v4UpProbs = new Dictionary<CardModel, (double RelDelta, double ProbPct)>();
        if (PolicyEngine != null && uniqueUpgradable.Count > 0)
        {
            try
            {
                var upObs = PolicyLiveEncoder.BuildUpgradeSelectObs(PolicyEngine, runState, player, uniqueUpgradable.Select(x => x.Card).ToList());
                var upRes = PolicyEngine.Forward(upObs);
                double avgLogit = upRes.Logits.Length > 0 ? upRes.Logits.Average() : 0.0;
                for (int k = 0; k < upObs.Actions.Count && k < upRes.Logits.Length; k++)
                {
                    if (upObs.Actions[k].Payload is CardModel cm)
                    {
                        double rel = Math.Clamp((upRes.Logits[k] - avgLogit) * 0.018 + 0.025, 0.002, 0.075);
                        v4UpProbs[cm] = (rel, upRes.Probs[k] * 100.0);
                    }
                }
            }
            catch { v4UpProbs.Clear(); }
        }

        var upgrades = new List<CardOptionRating>();
        foreach (var (deckIdx, c) in uniqueUpgradable)
        {
            try
            {
                double delta;
                string badge;
                var dimDeltas = new Dictionary<string, double>();
                if (v4UpProbs.TryGetValue(c, out var vp))
                {
                    delta = vp.RelDelta;
                    var tierV4 = formatter.Classify(delta);
                    badge = $"AI:{vp.ProbPct:F0}% · {formatter.FormatBadge(delta)}";
                    upgrades.Add(new CardOptionRating(
                        c.Id.ToString(),
                        SafeTitle(c) + "+",
                        delta,
                        tierV4.Grade,
                        tierV4.Slang,
                        badge,
                        tierV4.ColorHex,
                        dimDeltas));
                    continue;
                }

                var up = ModelDb.GetById<CardModel>(c.Id).ToMutable();
                for (int u = 0; u <= c.CurrentUpgradeLevel; u++)
                {
                    up.UpgradeInternal();
                    up.FinalizeUpgradeInternal();
                }
                var cand = new List<CardModel>(baseDeck);
                cand[deckIdx] = up;
                var ev = EvaluateDeck(runState, player, cand);
                delta = EffectiveDelta(ev, baseEval);
                var tier = formatter.Classify(delta);
                foreach (var kv in baseEval.Dimensions)
                    dimDeltas[kv.Key] = ev.Dimensions[kv.Key] - kv.Value;

                upgrades.Add(new CardOptionRating(
                    c.Id.ToString(),
                    SafeTitle(c) + "+",
                    delta,
                    tier.Grade,
                    tier.Slang,
                    formatter.FormatBadge(delta),
                    tier.ColorHex,
                    dimDeltas));
            }
            catch { }
        }

        var topUpgrades = upgrades.OrderByDescending(u => u.DeltaWinRate).Take(3).ToList();
        return (baseEval, new RestRecommendation(preferRest, reason, topUpgrades));
    }

    /// <summary>Score next reachable Map branches based on current HP, potions, gold, and deck strength.</summary>
    public static List<MapBranchRecommendation> RateMapBranches(RunState runState, Player player)
    {
        var results = new List<MapBranchRecommendation>();
        try
        {
            var map = runState.Map;
            if (map == null) return results;

            IEnumerable<MapPoint> nextPoints;
            if (runState.CurrentMapCoord.HasValue)
            {
                var cur = map.GetPoint(runState.CurrentMapCoord.Value);
                nextPoints = cur?.Children ?? Enumerable.Empty<MapPoint>();
            }
            else
            {
                nextPoints = map.GetPointsInRow(0);
            }

            var hp = player.Creature?.CurrentHp ?? 50;
            var maxHp = Math.Max(1, player.Creature?.MaxHp ?? 80);
            double hpRatio = (double)hp / maxHp;
            int gold = player.Gold;
            int pots = player.Potions?.Count(p => p != null) ?? 0;

            foreach (var pt in nextPoints)
            {
                if (pt == null) continue;
                var ptype = pt.PointType.ToString();
                double score = 0.0;
                string note = "";

                switch (pt.PointType)
                {
                    case MapPointType.Elite:
                        score = hpRatio >= 0.68 ? 1.8 + 0.3 * pots : (hpRatio >= 0.52 ? 0.6 : -1.5);
                        note = hpRatio >= 0.68 ? "状态健康,打精英滚雪球" : "血量偏低,打精英风险大";
                        break;
                    case MapPointType.RestSite:
                        score = hpRatio < 0.55 ? 2.1 : 1.15;
                        note = hpRatio < 0.55 ? "急需回血保命" : "可锻造升级核心牌";
                        break;
                    case MapPointType.Shop:
                        score = gold >= 240 ? 1.45 : (gold >= 150 ? 0.75 : -0.4);
                        note = gold >= 240 ? $"金币充足({gold}G)" : $"金币偏少({gold}G)";
                        break;
                    case MapPointType.Treasure:
                        score = 1.6;
                        note = "免费遗物";
                        break;
                    case MapPointType.Unknown:
                        score = 0.85;
                        note = "事件/未知格";
                        break;
                    case MapPointType.Monster:
                        score = 0.95;
                        note = "常规战斗拿牌与金币";
                        break;
                    case MapPointType.Boss:
                        score = 1.0;
                        note = "关底 Boss 战";
                        break;
                    default:
                        score = 0.5;
                        note = ptype;
                        break;
                }

                results.Add(new MapBranchRecommendation(
                    $"({pt.coord.col},{pt.coord.row})",
                    ptype,
                    score,
                    note));
            }
        }
        catch { }
        return results.OrderByDescending(r => r.Score).Take(4).ToList();
    }

    /// <summary>Generate concise real-time combat play advice using V4 Policy (with analytical fallback).</summary>
    public static string RecommendCombatTurn(Player player) =>
        RecommendCombatTurn(AssistantModEntry.GetLiveRunState(), player);

    public static string RecommendCombatTurn(RunState? runState, Player player)
    {
        try
        {
            var pcs = player.PlayerCombatState;
            if (pcs == null) return "";

            int energy = pcs.Energy;
            if (PolicyEngine != null && runState != null)
            {
                try
                {
                    var obs = PolicyLiveEncoder.BuildCombatObs(PolicyEngine, runState, player);
                    if (obs.Actions.Count > 0)
                    {
                        var res = PolicyEngine.Forward(obs);
                        var ranked = Enumerable.Range(0, obs.Actions.Count)
                            .OrderByDescending(i => res.Probs[i])
                            .Take(2)
                            .ToList();

                        var topIdx = ranked[0];
                        var topAct = obs.Actions[topIdx];
                        double topPct = res.Probs[topIdx] * 100.0;
                        string sub = !string.IsNullOrEmpty(topAct.SubTag) && topAct.SubTag != "end_turn" && topAct.SubTag != "potion"
                            ? $" ({topAct.SubTag})" : "";

                        var line1 = $"★ 推荐: [b]{topAct.Label}[/b]{sub} [color=#FFD54F][b]{topPct:F0}%[/b][/color] | 余能 {energy}";
                        if (ranked.Count >= 2 && res.Probs[ranked[1]] >= 0.08)
                        {
                            var altIdx = ranked[1];
                            var altAct = obs.Actions[altIdx];
                            double altPct = res.Probs[altIdx] * 100.0;
                            return $"{line1}\n   [color=#B0BEC5]备选: {altAct.Label} ({altPct:F0}%)[/color]";
                        }
                        return line1;
                    }
                }
                catch { /* safe fallback below */ }
            }

            int myBlock = player.Creature?.Block ?? 0;
            var hand = pcs.Hand?.Cards?.Where(c => c != null).ToList() ?? new List<CardModel>();
            var playable = hand.Where(c => (c.EnergyCost?.GetResolved() ?? 99) <= energy && c.Type is not (CardType.Curse or CardType.Status)).ToList();
            if (playable.Count == 0) return "当前无可用手牌 → 建议结束回合";

            // Rank playable cards by immediate utility (Power/Scaling -> Vuln/Weak -> Block/Damage efficiency)
            CardModel? best = null;
            double bestVal = -1e9;
            foreach (var c in playable)
            {
                int cost = Math.Max(0, c.EnergyCost?.GetResolved() ?? 1);
                double dmg = GetVar(c, "damage", "calculateddamage") * Math.Max(1.0, GetVar(c, "repeat", "hits"));
                double blk = GetVar(c, "block", "calculatedblock");
                double draw = GetVar(c, "cards", "carddraw", "draw");
                double vuln = GetVar(c, "vulnerablepower", "vulnerable");
                double weak = GetVar(c, "weakpower", "weak");
                double str = GetVar(c, "strengthpower", "strength");

                double val = 0.0;
                if (c.Type == CardType.Power) val += 14.0;
                val += str * 6.0 + vuln * 5.0 + weak * 4.5 + draw * 4.0;
                val += dmg * 1.1 + blk * (myBlock < 12 ? 1.25 : 0.85);
                val /= Math.Max(0.6, cost + 0.35);

                if (val > bestVal)
                {
                    bestVal = val;
                    best = c;
                }
            }

            if (best == null) return "";
            int bestCost = best.EnergyCost?.GetResolved() ?? 0;
            return $"建议优先打出: [b]{SafeTitle(best)}[/b] ({bestCost}费) | 剩余能量 {energy}";
        }
        catch
        {
            return "";
        }
    }

    /// <summary>
    /// Rate card-grid selection screens (Ancient / Event / Shop / Campfire: Upgrade, Remove, Transform, Enchant, Duplicate).
    /// </summary>
    public static (DeckEvalResult BaseEval, List<(string Title, string Badge, string ColorHex, string Note)> Items) RateDeckCardSelection(
        RunState runState,
        Player player,
        IReadOnlyList<CardModel> cards,
        string mode, // "upgrade" | "remove" | "transform" | "enchant" | "duplicate"
        RatingFormatter formatter)
    {
        var baseDeck = player.Deck?.Cards?.Where(c => c != null).ToList() ?? new List<CardModel>();
        var baseEval = EvaluateDeck(runState, player, baseDeck);
        var validCards = cards.Where(c => c != null).ToList();
        var items = new List<(string Title, double Score, string Badge, string ColorHex, string Note)>();
        if (validCards.Count == 0) return (baseEval, new());

        // Deduplicate by (Id, IsUpgraded, Enchantment) so e.g. 5 Strikes don't clutter Top-4
        var uniqueCards = new List<CardModel>();
        var seen = new HashSet<string>(StringComparer.Ordinal);
        foreach (var c in validCards)
        {
            string key = $"{c.Id}:{c.CurrentUpgradeLevel}:{c.Enchantment?.Id.Entry ?? ""}";
            if (seen.Add(key)) uniqueCards.Add(c);
        }

        if (mode == "upgrade")
        {
            var v4Probs = new Dictionary<CardModel, (double Rel, double Pct)>();
            if (PolicyEngine != null)
            {
                try
                {
                    var obs = PolicyLiveEncoder.BuildUpgradeSelectObs(PolicyEngine, runState, player, uniqueCards);
                    var res = PolicyEngine.Forward(obs);
                    double avg = res.Logits.Length > 0 ? res.Logits.Average() : 0.0;
                    for (int i = 0; i < obs.Actions.Count && i < res.Logits.Length; i++)
                    {
                        if (obs.Actions[i].Payload is CardModel cm)
                            v4Probs[cm] = (Math.Clamp((res.Logits[i] - avg) * 0.018 + 0.025, 0.002, 0.075), res.Probs[i] * 100.0);
                    }
                }
                catch { }
            }
            foreach (var c in uniqueCards)
            {
                double delta;
                string note;
                if (v4Probs.TryGetValue(c, out var vp))
                {
                    delta = vp.Rel;
                    note = $"AI:{vp.Pct:F0}% 优先升级";
                }
                else
                {
                    delta = (c.Rarity == CardRarity.Rare ? 0.035 : c.Rarity == CardRarity.Uncommon ? 0.024 : 0.014)
                        + (c.Type == CardType.Power ? 0.012 : 0.0);
                    note = "强化核心";
                }
                var tier = formatter.Classify(delta);
                items.Add((SafeTitle(c) + "+", delta, formatter.FormatBadge(delta), tier.ColorHex, note));
            }
        }
        else if (mode is "remove" or "transform")
        {
            string verb = mode == "remove" ? "移除" : "变化";
            foreach (var c in uniqueCards)
            {
                double prio;
                string note;
                if (c.Type == CardType.Curse)
                {
                    prio = 0.068;
                    note = $"诅咒废牌, 强烈建议{verb}";
                }
                else if (c.Type == CardType.Status)
                {
                    prio = 0.055;
                    note = $"状态废牌, 优先{verb}";
                }
                else if (c.Rarity == CardRarity.Basic && !c.IsUpgraded)
                {
                    bool isStrike = c.Type == CardType.Attack;
                    prio = isStrike ? 0.036 : 0.031;
                    note = isStrike ? $"基础打击, {verb}提纯首选" : $"基础防御, {verb}提纯";
                }
                else if (c.Rarity == CardRarity.Basic)
                {
                    prio = 0.018;
                    note = $"已升级基础牌, 次选{verb}";
                }
                else
                {
                    // Non-basic real card: compute counterfactual loss if removed
                    var cand = baseDeck.Where(x => !ReferenceEquals(x, c)).ToList();
                    var ev = EvaluateDeck(runState, player, cand);
                    prio = EffectiveDelta(ev, baseEval) - (c.Rarity == CardRarity.Rare ? 0.025 : 0.012);
                    note = prio > 0 ? $"牌组冗余可{verb}" : $"核心牌, 尽量别{verb}";
                }
                var tier = formatter.Classify(prio);
                items.Add((SafeTitle(c), prio, formatter.FormatBadge(prio), tier.ColorHex, note));
            }
        }
        else if (mode == "paels_tooth")
        {
            // Pael's Tooth: absorbs 5 cards and returns them UPGRADED after combats!
            // Best targets: high-value unupgraded Skills/Powers/secondary cards; NEVER feed Curses/Basics or all frontload!
            foreach (var c in uniqueCards)
            {
                double score;
                string note;
                if (c.Type is CardType.Curse or CardType.Status)
                {
                    score = -0.050;
                    note = "🚫诅咒/状态无法升级, 别喂给佩尔之牙!";
                }
                else if (c.Rarity == CardRarity.Basic)
                {
                    score = -0.020;
                    note = "基础牌升级收益低, 别浪费吞牌槽";
                }
                else if (c.IsUpgraded)
                {
                    score = -0.015;
                    note = "已升级过, 优先喂未升级的强牌";
                }
                else
                {
                    score = (c.Rarity == CardRarity.Rare ? 0.048 : c.Rarity == CardRarity.Uncommon ? 0.034 : 0.020)
                        + (c.Type == CardType.Power ? 0.016 : (c.Type == CardType.Skill ? 0.008 : 0.0));
                    note = c.Type == CardType.Attack
                        ? "高价值攻击(注意留足当前战力, 别把主力输出全喂光!)"
                        : "★极佳喂牙目标! 吐出直接升级";
                }
                var tier = formatter.Classify(score);
                items.Add((SafeTitle(c), score, formatter.FormatBadge(score), tier.ColorHex, note));
            }
        }
        else if (mode is "combat_exhaust" or "combat_discard")
        {
            string verb = mode == "combat_exhaust" ? "消耗" : "丢弃";
            foreach (var c in uniqueCards)
            {
                string eid = c.Id.Entry.ToUpperInvariant();
                double prio;
                string note;
                if (eid is "BECKON" or "BAD_LUCK" or "REGRET")
                {
                    prio = 0.085;
                    note = $"⚠️穿甲直扣血诅咒! 务必优先{verb}";
                }
                else if (c.Type == CardType.Curse)
                {
                    prio = 0.070;
                    note = $"诅咒废牌, 优先{verb}";
                }
                else if (eid is "BURN" or "DECAY" or "WITHER" or "INFECTION" or "TOXIC")
                {
                    prio = 0.075;
                    note = $"回合末掉血状态, 强烈优先{verb}";
                }
                else if (c.Type == CardType.Status)
                {
                    prio = 0.062;
                    note = $"状态废牌, 优先{verb}";
                }
                else if (c.Rarity == CardRarity.Basic && !c.IsUpgraded)
                {
                    prio = 0.036;
                    note = $"基础牌, 安全{verb}目标";
                }
                else
                {
                    int cost = Math.Max(0, c.EnergyCost?.GetResolved() ?? 1);
                    prio = 0.010 - (c.Rarity == CardRarity.Rare ? 0.025 : 0.0) - (c.Type == CardType.Power ? 0.020 : 0.0) + (cost >= 3 ? 0.006 : 0.0);
                    note = prio < 0 ? $"核心牌尽量别{verb}" : $"视当前回合费用决定是否{verb}";
                }
                var tier = formatter.Classify(prio);
                items.Add((SafeTitle(c), prio, formatter.FormatBadge(prio), tier.ColorHex, note));
            }
        }
        else if (mode == "combat_tutor")
        {
            foreach (var c in uniqueCards)
            {
                double score;
                string note;
                if (c.Type is CardType.Curse or CardType.Status)
                {
                    score = -0.050;
                    note = "废牌别检索";
                }
                else
                {
                    int cost = Math.Max(0, c.EnergyCost?.GetResolved() ?? 1);
                    double dmg = GetVar(c, "damage", "calculateddamage") * Math.Max(1.0, GetVar(c, "repeat", "hits"));
                    double blk = GetVar(c, "block", "calculatedblock");
                    double draw = GetVar(c, "cards", "carddraw", "draw");
                    score = (c.Type == CardType.Power ? 0.044 : 0.018)
                        + (c.Rarity == CardRarity.Rare ? 0.022 : c.Rarity == CardRarity.Uncommon ? 0.012 : 0.0)
                        + (c.IsUpgraded ? 0.008 : 0.0)
                        + (cost == 0 ? 0.012 : 0.0)
                        + Math.Min(0.020, (dmg + blk) / 900.0 + draw * 0.006)
                        - (c.Rarity == CardRarity.Basic ? 0.024 : 0.0);
                    note = c.Type == CardType.Power ? "★优先检索核心能力启动!"
                        : (draw > 0 ? "过牌加速运转" : (blk >= 10 ? "救急高防御" : "高价值检索目标"));
                }
                var tier = formatter.Classify(score);
                items.Add((SafeTitle(c), score, formatter.FormatBadge(score), tier.ColorHex, note));
            }
        }
        else // "enchant" or "duplicate"
        {
            string verb = mode == "enchant" ? "附魔" : "复制";
            var bossRep = ActStrategyPlanner.AnalyzeBossStrategy(runState, player, baseEval);
            foreach (var c in uniqueCards)
            {
                if (c.Type is CardType.Curse or CardType.Status) continue;
                var candDeck = new List<CardModel>(baseDeck.Count + 1);
                candDeck.AddRange(baseDeck);
                candDeck.Add(c);
                var ev = EvaluateDeck(runState, player, candDeck);
                var (ctxAdj, ctxTag) = ActStrategyPlanner.EvaluateCardContextAdjustment(runState, player, c, bossRep);
                double score = EffectiveDelta(ev, baseEval) + ctxAdj
                    + (c.Rarity == CardRarity.Rare ? 0.022 : c.Rarity == CardRarity.Uncommon ? 0.012 : 0.0)
                    + (c.IsUpgraded ? 0.010 : 0.0)
                    + (c.Type == CardType.Power ? 0.010 : 0.0)
                    - (c.Rarity == CardRarity.Basic ? 0.025 : 0.0);
                var tier = formatter.Classify(score);
                string note = string.IsNullOrEmpty(ctxTag) ? $"高价值{verb}目标" : $"{verb} · {ctxTag}";
                items.Add((SafeTitle(c), score, formatter.FormatBadge(score), tier.ColorHex, note));
            }
        }

        var top = items
            .OrderByDescending(x => x.Score)
            .Take(5)
            .Select(x => (x.Title, x.Badge, x.ColorHex, x.Note))
            .ToList();
        return (baseEval, top);
    }

    /// <summary>Rate multi-card bundle selection screens (e.g. Scroll Boxes).</summary>
    public static (DeckEvalResult BaseEval, List<(string Title, string Badge, string ColorHex, string Note)> Items) RateCardBundles(
        RunState runState,
        Player player,
        IReadOnlyList<IReadOnlyList<CardModel>> bundles,
        RatingFormatter formatter)
    {
        var baseDeck = player.Deck?.Cards?.Where(c => c != null).ToList() ?? new List<CardModel>();
        var baseEval = EvaluateDeck(runState, player, baseDeck);
        var bossRep = ActStrategyPlanner.AnalyzeBossStrategy(runState, player, baseEval);
        var scored = new List<(string Title, double Score, string Badge, string ColorHex, string Note)>();

        for (int i = 0; i < bundles.Count; i++)
        {
            var b = bundles[i]?.Where(c => c != null).ToList() ?? new List<CardModel>();
            if (b.Count == 0) continue;
            var cand = new List<CardModel>(baseDeck.Count + b.Count);
            cand.AddRange(baseDeck);
            cand.AddRange(b);
            var ev = EvaluateDeck(runState, player, cand);
            double ctxSum = 0.0;
            foreach (var c in b)
                ctxSum += ActStrategyPlanner.EvaluateCardContextAdjustment(runState, player, c, bossRep).DeltaAdj;
            double delta = EffectiveDelta(ev, baseEval) + ctxSum * 0.6;
            var tier = formatter.Classify(delta);
            string names = string.Join("+", b.Select(SafeTitle));
            scored.Add(($"牌包{i + 1}: {names}", delta, formatter.FormatBadge(delta), tier.ColorHex, $"{b.Count}张牌"));
        }

        var top = scored
            .OrderByDescending(x => x.Score)
            .Select(x => (x.Title, x.Badge, x.ColorHex, x.Note))
            .ToList();
        return (baseEval, top);
    }

}
