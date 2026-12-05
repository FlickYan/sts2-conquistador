using MegaCrit.Sts2.Core.Combat;
using MegaCrit.Sts2.Core.Entities.Cards;
using MegaCrit.Sts2.Core.Entities.Merchant;
using MegaCrit.Sts2.Core.Entities.Players;
using MegaCrit.Sts2.Core.Map;
using MegaCrit.Sts2.Core.Models;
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

        if (NeuralEngine != null)
        {
            try
            {
                var ns = NeuralEngine.EvaluateLiveState(runState, player, deck, goldDelta, hpDelta, maxHpDelta, extraRelic);
                return new DeckEvalResult(ns.WinProb, ns.Composite, true, dims);
            }
            catch
            {
                // Safe fallback to analytical model if any live field is unexpected
            }
        }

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

        var wr = Sigmoid(logit);
        return new DeckEvalResult(wr, wr, false, dims);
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
        RatingFormatter formatter)
    {
        var baseDeck = player.Deck?.Cards?.Where(c => c != null).ToList() ?? new List<CardModel>();
        var baseEval = EvaluateDeck(runState, player, baseDeck);
        var bossReport = ActStrategyPlanner.AnalyzeBossStrategy(runState, player, baseEval);
        var list = new List<CardOptionRating>();

        foreach (var card in options)
        {
            var candDeck = new List<CardModel>(baseDeck.Count + 1);
            candDeck.AddRange(baseDeck);
            candDeck.Add(card);
            var ev = EvaluateDeck(runState, player, candDeck);
            var (ctxAdj, ctxTag) = ActStrategyPlanner.EvaluateCardContextAdjustment(runState, player, card, bossReport);
            var delta = EffectiveDelta(ev, baseEval) + ctxAdj;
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
                ctxTag));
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

            var candDeck = new List<CardModel>(baseDeck.Count + 1);
            candDeck.AddRange(baseDeck);
            candDeck.Add(evalCard);
            var ev = EvaluateDeck(runState, player, candDeck, goldDelta: -entry.Cost);
            var (ctxAdj, ctxTag) = ActStrategyPlanner.EvaluateCardContextAdjustment(runState, player, evalCard, bossReport);
            var delta = EffectiveDelta(ev, baseEval) + ctxAdj;
            var tier = formatter.Classify(delta);
            string saleTag = entry.IsOnSale ? "打折 " : "";
            string note = string.IsNullOrEmpty(ctxTag) ? $"{saleTag}{entry.Cost}G" : $"{saleTag}{entry.Cost}G · {ctxTag}";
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
            CardModel? worstCard = null;
            double bestRemDelta = -1e9;
            for (int i = 0; i < baseDeck.Count; i++)
            {
                var cand = new List<CardModel>(baseDeck.Count - 1);
                for (int j = 0; j < baseDeck.Count; j++) if (j != i) cand.Add(baseDeck[j]);
                var ev = EvaluateDeck(runState, player, cand, goldDelta: -removal.Cost);
                double d = EffectiveDelta(ev, baseEval);
                if (d > bestRemDelta)
                {
                    bestRemDelta = d;
                    worstCard = baseDeck[i];
                }
            }

            if (worstCard != null)
            {
                bool isCurse = worstCard.Type is CardType.Curse or CardType.Status;
                // STS2 domain rule: when removal >= 175G (especially >= 200G), penalize non-curse removal
                // because relics/strong cards/potions give higher value per gold than thinning in STS2.
                double costPenalty = 0.0;
                string econNote = $"{removal.Cost}G";
                if (!isCurse && removal.Cost >= 200)
                {
                    costPenalty = 0.025;
                    econNote = $"{removal.Cost}G · 删牌过贵,优先买遗物/强牌/药水";
                }
                else if (!isCurse && removal.Cost >= 175)
                {
                    costPenalty = 0.015;
                    econNote = $"{removal.Cost}G · 偏贵,权衡遗物与药水";
                }
                double adjDelta = bestRemDelta - costPenalty;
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
            // Relics carry high long-term compounding value in STS2
            double estDelta = 0.022 - (r.Cost / 12000.0);
            var tier = formatter.Classify(estDelta);
            string rName = AncientBlessingEvaluator.SafeLoc(r.Model.Title);
            if (string.IsNullOrWhiteSpace(rName)) rName = r.Model.Id.Entry;
            recs.Add(new ShopRecommendation(
                $"[遗物] {rName}",
                r.Cost,
                estDelta,
                formatter.FormatBadge(estDelta),
                tier.ColorHex,
                $"{r.Cost}G"));
        }

        // 4. Stocked Potions if open slot (Boss-killer potions & Insatiable draw potions prioritized!)
        int curPots = player.Potions?.Count(p => p != null) ?? 0;
        int maxPots = Math.Max(2, player.MaxPotionCount);
        if (curPots < maxPots)
        {
            foreach (var p in inv.PotionEntries)
            {
                if (!p.IsStocked || p.Model == null || p.Cost > gold) continue;
                var (estDelta, potNote) = ActStrategyPlanner.EvaluateShopPotion(p.Model, p.Cost, bossReport);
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

        return (baseEval, recs.OrderByDescending(x => x.DeltaScore).Take(6).ToList());
    }

    /// <summary>Evaluate Rest Site: Rest HP recovery vs Top-3 Smith upgrades by counterfactual ΔWR.</summary>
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

        var seenIds = new HashSet<string>();
        var upgrades = new List<CardOptionRating>();
        for (int i = 0; i < baseDeck.Count; i++)
        {
            var c = baseDeck[i];
            if (!c.IsUpgradable) continue;
            string dedupKey = $"{c.Id}:{c.CurrentUpgradeLevel}";
            if (!seenIds.Add(dedupKey)) continue;

            try
            {
                var up = ModelDb.GetById<CardModel>(c.Id).ToMutable();
                for (int u = 0; u <= c.CurrentUpgradeLevel; u++)
                {
                    up.UpgradeInternal();
                    up.FinalizeUpgradeInternal();
                }
                var cand = new List<CardModel>(baseDeck);
                cand[i] = up;
                var ev = EvaluateDeck(runState, player, cand);
                double delta = EffectiveDelta(ev, baseEval);
                var tier = formatter.Classify(delta);
                var dimDeltas = new Dictionary<string, double>();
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

    /// <summary>Generate concise real-time combat play advice for current hand and energy.</summary>
    public static string RecommendCombatTurn(Player player)
    {
        try
        {
            var pcs = player.PlayerCombatState;
            if (pcs == null) return "";

            int energy = pcs.Energy;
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

}
