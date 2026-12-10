using System.Text.Json;
using System.Text.Json.Serialization;
using MegaCrit.Sts2.Core.Entities.Cards;
using MegaCrit.Sts2.Core.Entities.Players;
using MegaCrit.Sts2.Core.Map;
using MegaCrit.Sts2.Core.Models;
using MegaCrit.Sts2.Core.Runs;

namespace Sts2AssistantMod;

public sealed class BossKillerPotionRule
{
    [JsonPropertyName("title_zh")]
    public string TitleZh { get; set; } = "";

    [JsonPropertyName("priority")]
    public double Priority { get; set; }

    [JsonPropertyName("note")]
    public string Note { get; set; } = "";
}

public sealed class BossCounterRule
{
    [JsonPropertyName("act")]
    public int Act { get; set; }

    [JsonPropertyName("region")]
    public string Region { get; set; } = "";

    [JsonPropertyName("title_zh")]
    public string TitleZh { get; set; } = "";

    [JsonPropertyName("signature_powers")]
    public List<string> SignaturePowers { get; set; } = new();

    [JsonPropertyName("need_multihit")]
    public bool NeedMultihit { get; set; }

    [JsonPropertyName("penalize_single_nuke")]
    public bool PenalizeSingleNuke { get; set; }

    [JsonPropertyName("need_aoe")]
    public bool NeedAoe { get; set; }

    [JsonPropertyName("need_defense")]
    public bool NeedDefense { get; set; }

    [JsonPropertyName("need_frontload")]
    public bool NeedFrontload { get; set; }

    [JsonPropertyName("need_scaling")]
    public bool NeedScaling { get; set; }

    [JsonPropertyName("need_draw_or_exhaust")]
    public bool NeedDrawOrExhaust { get; set; }

    [JsonPropertyName("penalize_thin_deck")]
    public bool PenalizeThinDeck { get; set; }

    [JsonPropertyName("penalize_exhaust_only_wincon")]
    public bool PenalizeExhaustOnlyWincon { get; set; }

    [JsonPropertyName("penalize_skill_spam")]
    public bool PenalizeSkillSpam { get; set; }

    [JsonPropertyName("penalize_high_freq_spam")]
    public bool PenalizeHighFreqSpam { get; set; }

    [JsonPropertyName("has_artifact")]
    public bool HasArtifact { get; set; }

    [JsonPropertyName("need_high_single_card")]
    public bool NeedHighSingleCard { get; set; }

    [JsonPropertyName("priority_potions")]
    public List<string> PriorityPotions { get; set; } = new();

    [JsonPropertyName("short_advice")]
    public string ShortAdvice { get; set; } = "";
}

public sealed class BossCounterRuleSet
{
    [JsonPropertyName("schema_version")]
    public string SchemaVersion { get; set; } = "1.0";

    [JsonPropertyName("boss_killer_potions")]
    public Dictionary<string, BossKillerPotionRule> BossKillerPotions { get; set; } = new(StringComparer.OrdinalIgnoreCase);

    [JsonPropertyName("bosses")]
    public Dictionary<string, BossCounterRule> Bosses { get; set; } = new(StringComparer.OrdinalIgnoreCase);

    public static BossCounterRuleSet LoadOrEmpty(string path)
    {
        try
        {
            if (File.Exists(path))
            {
                var parsed = JsonSerializer.Deserialize<BossCounterRuleSet>(File.ReadAllText(path));
                if (parsed != null)
                {
                    var normB = new Dictionary<string, BossCounterRule>(StringComparer.OrdinalIgnoreCase);
                    foreach (var kv in parsed.Bosses) normB[kv.Key.ToUpperInvariant()] = kv.Value;
                    parsed.Bosses = normB;

                    var normP = new Dictionary<string, BossKillerPotionRule>(StringComparer.OrdinalIgnoreCase);
                    foreach (var kv in parsed.BossKillerPotions) normP[kv.Key.ToUpperInvariant()] = kv.Value;
                    parsed.BossKillerPotions = normP;
                    return parsed;
                }
            }
        }
        catch { }
        return new BossCounterRuleSet();
    }
}

public sealed record BossStrategyReport(
    string BossId,
    string BossTitle,
    bool HasSecondBoss,
    BossCounterRule? Rule,
    double ReadinessScore,
    string ShortAdvice,
    List<string> CounterGaps,
    List<string> HeldBossPotions
);

public sealed record PlannedRouteBranch(
    string CoordText,
    string PointType,
    double TotalScore,
    string StanceTag,
    string RoutePreview,
    string Reason,
    List<MapCoord> BestPath
);

/// <summary>
/// Boss-First Act Strategy & Dynamic Full-Act DAG Route Planner.
///
/// Implements the complete top-level STS2 macro decision loop:
///   1. Identify upcoming Act Boss (including A10 Double-Boss awareness without leaking hidden Boss 2,
///      plus reserved Act 4 Architect extensibility via external `configs/boss_counter_rules.json`).
///   2. Measure current Deck + Held Potions against Boss counter requirements to produce exact
///      counter gaps (e.g. Vantom Slippery -> needs multi-hit; Insatiable -> needs burst + draw potion;
///      Test Subject -> needs sustained scaling + tight block; Aeonglass -> needs cleanse + hard scaling).
///   3. Inject Boss-aware & Owned-Relic reverse synergy (Fiddle, Snecko Eye, Velvet Choker, Jeweled Mask)
///      into Ancient choices, Card Rewards, Shops, and Rest Site upgrades.
///   4. Run Full-Act DAG Dynamic Programming on `runState.Map` to recommend optimal routes AND
///      dynamically advise `[保持原线]` vs `[⚠ 建议改道避险]` after every floor!
/// </summary>
public static class ActStrategyPlanner
{
    public static BossCounterRuleSet Rules { get; private set; } = new();

    // Track per-Act route stance so we can clearly report "保持发育线" vs "建议改道避险"
    private static int _lastPlannedAct = -1;
    private static string _lastStance = "";

    public static void LoadRules(string path)
    {
        Rules = BossCounterRuleSet.LoadOrEmpty(path);
    }

    public static void ResetRunTracking()
    {
        _lastPlannedAct = -1;
        _lastStance = "";
    }

    private static double GetVar(CardModel c, params string[] names)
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

    public static BossStrategyReport AnalyzeBossStrategy(RunState runState, Player player, DeckEvalResult baseEval)
    {
        string bossId = "";
        try { bossId = runState.Act?.BossEncounter?.Id?.Entry?.ToUpperInvariant() ?? ""; } catch { }
        bool hasSecondBoss = false;
        try { hasSecondBoss = runState.Act?.HasSecondBoss ?? false; } catch { }

        BossCounterRule? rule = null;
        if (!string.IsNullOrEmpty(bossId))
            Rules.Bosses.TryGetValue(bossId, out rule);

        string bossTitle = rule?.TitleZh ?? (string.IsNullOrEmpty(bossId) ? "未知Boss" : bossId.Replace("_BOSS", ""));
        string advice = rule?.ShortAdvice ?? "";

        var deck = player.Deck?.Cards?.Where(c => c != null).ToList() ?? new List<CardModel>();
        int multiHit = 0, singleNukes = 0, aoeCnt = 0, drawOrCleanse = 0, powers = 0;
        foreach (var c in deck)
        {
            if (c.Type is CardType.Curse or CardType.Status) continue;
            double hits = Math.Max(1.0, GetVar(c, "repeat", "hits"));
            double dmg = GetVar(c, "damage", "calculateddamage");
            if (c.Type == CardType.Attack && hits >= 2.0) multiHit++;
            if (c.Type == CardType.Attack && hits <= 1.0 && dmg >= 14.0) singleNukes++;
            if (c.TargetType is TargetType.AllEnemies or TargetType.RandomEnemy) aoeCnt++;
            if (GetVar(c, "cards", "carddraw", "draw") > 0 || (c.Keywords?.Contains(CardKeyword.Exhaust) ?? false))
                drawOrCleanse++;
            if (c.Type == CardType.Power) powers++;
        }

        double front = baseEval.Dimensions.GetValueOrDefault("frontload", 0.5);
        double aoeDim = baseEval.Dimensions.GetValueOrDefault("aoe", 0.5);
        double def = baseEval.Dimensions.GetValueOrDefault("defense", 0.5);
        double cyc = baseEval.Dimensions.GetValueOrDefault("cycle", 0.5);
        double scal = baseEval.Dimensions.GetValueOrDefault("scaling", 0.5);

        // Identify held Boss-killer potions
        var heldBossPots = new List<string>();
        bool hasDrawPot = false;
        if (player.Potions != null)
        {
            foreach (var p in player.Potions)
            {
                if (p == null) continue;
                string pid = p.Id.Entry.ToUpperInvariant();
                if (pid is "SWIFT_POTION" or "CLARITY" or "GAMBLERS_BREW") hasDrawPot = true;
                if (Rules.BossKillerPotions.TryGetValue(pid, out var pRule)
                    || (rule?.PriorityPotions?.Contains(pid, StringComparer.OrdinalIgnoreCase) ?? false))
                {
                    string name = !string.IsNullOrWhiteSpace(pRule?.TitleZh) ? pRule.TitleZh : pid;
                    heldBossPots.Add(name);
                }
            }
        }

        var gaps = new List<string>();
        double readiness = 0.65;
        if (rule != null)
        {
            if (rule.NeedMultihit && multiHit < 2)
            {
                gaps.Add($"缺多段攻击(现{multiHit}张)");
                readiness -= 0.18;
            }
            if (rule.NeedAoe && aoeCnt < 2 && aoeDim < 0.52)
            {
                gaps.Add("缺AOE清杂");
                readiness -= 0.16;
            }
            if (rule.NeedDefense && def < 0.54)
            {
                gaps.Add("缺防御密度");
                readiness -= 0.18;
            }
            if (rule.NeedFrontload && front < 0.52)
            {
                gaps.Add("缺爆发压血");
                readiness -= 0.14;
            }
            if (rule.NeedScaling && scal < 0.52)
            {
                gaps.Add("缺持续成长");
                readiness -= 0.16;
            }
            if (rule.NeedDrawOrExhaust && drawOrCleanse < 2 && cyc < 0.52)
            {
                gaps.Add("缺过牌/烧牌");
                readiness -= 0.14;
            }
            if (bossId == "THE_INSATIABLE_BOSS" && !hasDrawPot)
            {
                gaps.Add("缺抽牌药(抗沙虫!)");
                readiness -= 0.12;
            }
            if (bossId == "VANTOM_BOSS" && singleNukes >= 3 && multiHit == 0)
            {
                gaps.Add("单段大牌过多撞滑溜!");
                readiness -= 0.10;
            }
        }

        if (heldBossPots.Count > 0) readiness += Math.Min(0.15, heldBossPots.Count * 0.06);
        readiness = Math.Clamp(readiness, 0.10, 1.0);

        return new BossStrategyReport(
            bossId, bossTitle, hasSecondBoss, rule, readiness, advice, gaps, heldBossPots);
    }

    /// <summary>
    /// Compute Boss-counter AND Owned-Relic reverse synergy delta for a candidate card
    /// (used across Card Rewards, Shop Cards, and Rest Site Upgrades).
    /// </summary>
    public static (double DeltaAdj, string Tag) EvaluateCardContextAdjustment(
        RunState runState,
        Player player,
        CardModel card,
        BossStrategyReport bossReport)
    {
        double adj = 0.0;
        var tags = new List<string>();

        int cost = Math.Max(0, card.EnergyCost?.GetResolved() ?? 1);
        bool isX = card.EnergyCost?.CostsX ?? false;
        double hits = Math.Max(1.0, GetVar(card, "repeat", "hits"));
        double dmg = GetVar(card, "damage", "calculateddamage");
        double blk = GetVar(card, "block", "calculatedblock");
        double draw = GetVar(card, "cards", "carddraw", "draw");
        bool isAoe = card.TargetType is TargetType.AllEnemies or TargetType.RandomEnemy;
        bool exhausts = card.Keywords?.Contains(CardKeyword.Exhaust) ?? false;
        bool vulnOrWeak = GetVar(card, "vulnerablepower", "vulnerable", "weakpower", "weak") > 0;
        bool str = GetVar(card, "strengthpower", "strength") > 0;

        // 1. Boss-Counter Adjustments
        var br = bossReport.Rule;
        if (br != null)
        {
            if (br.NeedMultihit && card.Type == CardType.Attack && hits >= 2.0)
            {
                adj += 0.014;
                tags.Add($"克{bossReport.BossTitle}(多段)");
            }
            if (br.PenalizeSingleNuke && card.Type == CardType.Attack && hits <= 1.0 && dmg >= 15.0)
            {
                adj -= 0.014;
                tags.Add($"撞{bossReport.BossTitle}滑溜慎拿");
            }
            if (br.NeedAoe && isAoe)
            {
                adj += 0.012;
                tags.Add($"克{bossReport.BossTitle}(AOE)");
            }
            if (br.NeedDefense && blk >= 9.0)
            {
                adj += 0.010;
                if (tags.Count == 0) tags.Add($"抗{bossReport.BossTitle}(高防)");
            }
            if (br.NeedDrawOrExhaust && (draw >= 2.0 || (exhausts && (draw > 0 || blk > 0))))
            {
                adj += 0.010;
                if (tags.Count == 0) tags.Add("解状态/提运转");
            }
            if (br.NeedScaling && (card.Type == CardType.Power || str))
            {
                adj += 0.010;
            }
            if (br.PenalizeExhaustOnlyWincon && exhausts && card.Type == CardType.Attack && dmg >= 16.0)
            {
                adj -= 0.010;
                tags.Add("实验体3阶段慎一次性核心");
            }
            if (br.PenalizeHighFreqSpam && cost == 0 && !isX && dmg < 8.0 && blk < 8.0)
            {
                adj -= 0.008;
                tags.Add("防沙漏/恶魔高频惩罚");
            }
            if (br.HasArtifact && vulnOrWeak && dmg < 10.0 && blk < 8.0)
            {
                adj -= 0.008;
                tags.Add("沙漏人工制品挡debuff");
            }
            if (bossReport.BossId == "THE_INSATIABLE_BOSS")
            {
                if (draw >= 2.0 || (card.Type == CardType.Attack && (dmg * hits) >= 14.0))
                {
                    adj += 0.012;
                    if (tags.Count == 0) tags.Add("克沙虫速杀/过牌");
                }
                else if ((player.Deck?.Cards?.Count ?? 0) >= 24 && blk > 0 && dmg == 0 && draw == 0)
                {
                    adj -= 0.008;
                    tags.Add("控牌库防抽不到逃离");
                }
            }
        }

        // 2. Owned Game-Warping Relic Reverse Synergy (prevents anti-synergy advice!)
        var ownedRelics = new HashSet<string>(
            (player.Relics ?? Enumerable.Empty<RelicModel>())
            .Where(r => r != null)
            .Select(r => r.Id.Entry.ToUpperInvariant()));

        if (ownedRelics.Contains("FIDDLE") && draw > 0 && dmg == 0 && blk == 0)
        {
            adj -= 0.028;
            tags.Insert(0, "⚠️小提琴禁回合内抽牌!");
        }
        if (ownedRelics.Contains("SNECKO_EYE"))
        {
            if (cost >= 2 && !isX)
            {
                adj += 0.016;
                tags.Insert(0, "蛇眼高费超赚");
            }
            else if (cost == 0 && !isX)
            {
                adj -= 0.014;
                tags.Insert(0, "蛇眼0费血亏");
            }
        }
        if (ownedRelics.Contains("VELVET_CHOKER"))
        {
            if (cost == 0 && !isX)
            {
                adj -= 0.014;
                tags.Insert(0, "颈圈限6牌慎拿0费");
            }
            else if (cost >= 2)
            {
                adj += 0.008;
            }
        }
        if (ownedRelics.Contains("JEWELED_MASK") && card.Type == CardType.Power)
        {
            var deck = player.Deck?.Cards?.Where(c => c != null).ToList() ?? new List<CardModel>();
            int curPowers = deck.Count(c => c.Type == CardType.Power);
            int curHighRare = deck.Count(c => c.Type == CardType.Power && c.Rarity == CardRarity.Rare && (c.EnergyCost?.GetResolved() ?? 0) >= 2);
            if (curPowers == 1 && curHighRare == 1 && (card.Rarity != CardRarity.Rare || cost < 2))
            {
                adj -= 0.020;
                tags.Insert(0, "⚠️勿稀释宝石面具必抽金能力!");
            }
        }

        return (adj, string.Join(" · ", tags.Take(2)));
    }

    /// <summary>
    /// Evaluate a Shop Potion accounting for Boss-killer retention rules (Duplicator, Gigantification,
    /// Stable Serum, Fortifier, Entropic Brew, Swift Potion vs Insatiable, Glowwater vs Aeonglass/SoulFysh).
    /// </summary>
    public static (double DeltaScore, string Note) EvaluateShopPotion(
        PotionModel potion,
        int cost,
        BossStrategyReport bossReport)
    {
        string pid = potion.Id.Entry.ToUpperInvariant();
        double baseVal = 0.012 - (cost / 10000.0);
        string tag = $"{cost}G (有空槽)";

        bool isBossPriority = bossReport.Rule?.PriorityPotions?.Contains(pid, StringComparer.OrdinalIgnoreCase) ?? false;
        Rules.BossKillerPotions.TryGetValue(pid, out var potRule);

        if (bossReport.BossId == "THE_INSATIABLE_BOSS" && pid is "SWIFT_POTION" or "CLARITY" or "GAMBLERS_BREW")
        {
            return (0.044 - (cost / 15000.0), $"{cost}G · ⚠️克制沙虫必买抽牌药!");
        }
        if (isBossPriority)
        {
            double boost = 0.028 + (potRule?.Priority ?? 0.8) * 0.012 - (cost / 14000.0);
            return (boost, $"{cost}G · 克{bossReport.BossTitle}关键药!");
        }
        if (potRule != null)
        {
            double boost = 0.020 + potRule.Priority * 0.010 - (cost / 13000.0);
            return (boost, $"{cost}G · {potRule.Note}");
        }
        return (baseVal, tag);
    }

    /// <summary>
    /// Boss-specific bonus/penalty for Ancient options (called inside AncientBlessingEvaluator).
    /// </summary>
    public static (double DeltaAdj, string ExtraNote) EvaluateAncientBossSynergy(
        string relicId,
        BossStrategyReport bossReport)
    {
        var br = bossReport.Rule;
        if (br == null || string.IsNullOrEmpty(relicId)) return (0.0, "");

        // 1. Vantom (Slippery): single-hit boost bad; draw/multi-card/replay/flexible card picking good
        if (bossReport.BossId == "VANTOM_BOSS")
        {
            if (relicId is "SILKEN_TRESS" or "LOST_COFFER" or "SILVER_CRUCIBLE" or "PRECARIOUS_SHEARS")
                return (0.006, "利好抓多段打墨灵");
            if (relicId is "NUTRITIOUS_OYSTER" or "STONE_HUMIDIFIER")
                return (-0.008, "墨灵塞伤口纯加血无用");
        }
        // 2. The Insatiable (Sandpit 6 Frantic Escape): draw/thin/burst/potions massive; thick/slow terrible!
        if (bossReport.BossId == "THE_INSATIABLE_BOSS")
        {
            if (relicId is "PAELS_BLOOD" or "VERY_HOT_COCOA" or "ALCHEMICAL_COFFER" or "EMPTY_CAGE" or "BIIIG_HUG" or "RADIANT_PEARL")
                return (0.012, "⚠️克制沙虫(提速/过牌/药水)!");
            if (relicId is "PAELS_TOOTH" or "LORDS_PARASOL" or "LARGE_CAPSULE" or "GLASS_EYE")
                return (-0.012, "⚠️沙虫忌厚牌/吞牌!");
        }
        // 3. Knowledge Demon: needs high defense, penalizes 3-card-cap / draw-loss
        if (bossReport.BossId == "KNOWLEDGE_DEMON_BOSS")
        {
            if (relicId is "PAELS_LEGION" or "PAELS_BLOOD")
                return (0.008, "克制知识恶魔防御/过牌");
            if (relicId is "VELVET_CHOKER" or "FIDDLE")
                return (-0.008, "知识恶魔易锁牌/少抽");
        }
        // 4. Kaiser Crab (Surrounded multi-hit): PhilosophersStone (+2 Str to BOTH!) is suicide
        if (bossReport.BossId == "KAISER_CRAB_BOSS")
        {
            if (relicId == "PHILOSOPHERS_STONE")
                return (-0.018, "⚠️帝皇蟹双体高伤+2力极致命!");
            if (relicId is "PAELS_LEGION" or "YUMMY_COOKIE" or "VERY_HOT_COCOA")
                return (0.008, "利好抗帝皇蟹双面夹击");
        }
        // 5. Test Subject (3-phase + Enrage + Painful Stabs)
        if (bossReport.BossId == "TEST_SUBJECT_BOSS")
        {
            if (relicId is "DIAMOND_DIADEM" or "SAI" or "SERE_TALON" or "DELICATE_FROND" or "TANXS_WHISTLE")
                return (0.008, "克制实验体3阶段长战");
            if (relicId == "PHILOSOPHERS_STONE")
                return (-0.016, "⚠️实验体P2多段+2力极痛!");
        }
        // 6. Aeonglass (Artifact + Withering flood)
        if (bossReport.BossId == "AEONGLASS_BOSS")
        {
            if (relicId == "TANXS_WHISTLE")
                return (0.014, "吹哨无视沙漏人工制品!");
            if (relicId is "SERE_TALON" or "MEAT_CLEAVER" or "CHOICES_PARADOX")
                return (0.008, "抗沙漏凋萎污染");
            if (relicId == "BRILLIANT_SCARF")
                return (-0.010, "沙漏专治高频刷牌");
        }
        // 7. Queen (ChainsOfBinding: single high-value cards!)
        if (bossReport.BossId == "QUEEN_BOSS")
        {
            if (relicId is "TRI_BOOMERANG" or "THROWING_AXE" or "JEWELED_MASK" or "JEWELRY_BOX")
                return (0.008, "高单卡质量克制女王锁牌");
        }

        return (0.0, "");
    }

    /// <summary>
    /// Full-Act DAG Dynamic Programming route planner.
    /// Computes the optimal full-Act value from every reachable next map node all the way to the Boss,
    /// combining HP, Gold, Ascension Elite risk, Boss Readiness gaps, and Owned Path-Coupled Relics.
    /// Also tracks previous stance to explicitly advise `[保持原线]` vs `[⚠ 建议改道避险]`.
    /// </summary>
    public static (string HeaderNote, List<PlannedRouteBranch> Branches) PlanActRoutes(
        RunState runState,
        Player player,
        DeckEvalResult baseEval,
        BossStrategyReport bossReport)
    {
        var branches = new List<PlannedRouteBranch>();
        try
        {
            var map = runState.Map;
            if (map == null) return ("", branches);

            List<MapPoint> nextPoints;
            if (runState.CurrentMapCoord.HasValue)
            {
                var cur = map.GetPoint(runState.CurrentMapCoord.Value);
                nextPoints = cur?.Children?.Where(p => p != null).ToList() ?? new List<MapPoint>();
            }
            else
            {
                nextPoints = map.GetPointsInRow(0)?.Where(p => p != null).ToList() ?? new List<MapPoint>();
            }
            if (nextPoints.Count == 0) return ("", branches);

            int act = runState.CurrentActIndex + 1;
            int asc = runState.AscensionLevel;
            int hp = player.Creature?.CurrentHp ?? 60;
            int maxHp = Math.Max(1, player.Creature?.MaxHp ?? 80);
            double hpRatio = (double)hp / maxHp;
            int gold = player.Gold;
            int pots = player.Potions?.Count(p => p != null) ?? 0;
            double front = baseEval.Dimensions.GetValueOrDefault("frontload", 0.5);

            var owned = new HashSet<string>(
                (player.Relics ?? Enumerable.Empty<RelicModel>())
                .Where(r => r != null)
                .Select(r => r.Id.Entry.ToUpperInvariant()));
            var spoilsCoord = EventAndRelicAdvisor.GetSpoilsMapCoordForCurrentAct(runState, player);
            bool hasActiveMawBank = EventAndRelicAdvisor.HasActiveRelic(player, "MAW_BANK");
            bool hasWingedBoots = EventAndRelicAdvisor.HasActiveRelic(player, "WINGED_BOOTS");

            // Determine current desired macro stance
            bool lowHp = hpRatio < 0.50 || (act == 1 && asc >= 5 && hpRatio < 0.62);
            bool eliteReady = !lowHp && (hpRatio >= 0.70 || (hpRatio >= 0.58 && pots >= 2))
                && !(act == 1 && asc >= 5 && front < 0.55 && pots < 2);
            bool needTech = bossReport.CounterGaps.Count > 0;
            string curStance = lowHp ? "safe" : (eliteReady && !owned.Contains("GOLDEN_COMPASS") ? "greedy" : "balanced");

            string transitionBanner = "";
            if (_lastPlannedAct == act && !string.IsNullOrEmpty(_lastStance))
            {
                if (_lastStance != "safe" && curStance == "safe")
                    transitionBanner = "⚠️ 血线吃紧 → 建议临时改道走火堆/安全格!";
                else if (_lastStance == "safe" && curStance == "greedy")
                    transitionBanner = "✓ 状态回暖 → 可切回发育线抢精英/商店";
                else
                    transitionBanner = curStance == "safe" ? "维持避险保血路线" : (needTech ? "保持发育线 · 重点补Boss对策" : "保持原定强势路线");
            }
            else
            {
                transitionBanner = curStance == "safe"
                    ? "初始路线定调: 稳健保血进Boss"
                    : (needTech ? "初始路线定调: 优先补齐Boss对策" : "初始路线定调: 状态健康可贪发育");
            }
            if (hasWingedBoots) transitionBanner += " | 🥾羽翼之靴可跨线飞";
            if (spoilsCoord.HasValue && !owned.Contains("ECTOPLASM"))
                transitionBanner += $" | 🗺藏宝图({spoilsCoord.Value.col},{spoilsCoord.Value.row})";
            _lastPlannedAct = act;
            _lastStance = curStance;

            // Node value function tailored to current live run state & owned relics!
            double NodeVal(MapPoint pt)
            {
                double bonus = 0.0;
                if (spoilsCoord.HasValue && !owned.Contains("ECTOPLASM")
                    && pt.coord.col == spoilsCoord.Value.col && pt.coord.row == spoilsCoord.Value.row)
                {
                    bonus += 2.8;
                }
                switch (pt.PointType)
                {
                    case MapPointType.Elite:
                    {
                        double v = eliteReady ? 2.1 : (lowHp ? -2.2 : -0.4);
                        if (act == 1 && asc >= 5 && pt.coord.row <= 6 && front < 0.58) v -= 1.4; // A10 Act1 early elite warning
                        if (owned.Contains("BLACK_STAR") || owned.Contains("WAR_HAMMER") || owned.Contains("WHITE_STAR"))
                            v += eliteReady ? 1.1 : 0.2;
                        if (owned.Contains("BOOMING_CONCH") && eliteReady) v += 0.6;
                        return v + bonus;
                    }
                    case MapPointType.RestSite:
                    {
                        double v = lowHp ? 2.3 : 1.15;
                        if (owned.Contains("MINIATURE_TENT")) v += 1.8;
                        if (owned.Contains("MEAT_CLEAVER") || owned.Contains("PAELS_GROWTH") || owned.Contains("PUMPKIN_CANDLE"))
                            v += 1.05;
                        if (owned.Contains("SHOVEL") || owned.Contains("GIRYA") || owned.Contains("STONE_HUMIDIFIER") || owned.Contains("DREAM_CATCHER"))
                            v += 0.80;
                        if (owned.Contains("TINY_MAILBOX") && !owned.Contains("SOZU"))
                            v += 0.70;
                        return v + bonus;
                    }
                    case MapPointType.Shop:
                    {
                        if (owned.Contains("LORDS_PARASOL")) return -3.0 + bonus; // Avoid 7-card shop junk flood!
                        if (owned.Contains("ECTOPLASM") && gold < 120) return -0.6 + bonus;
                        double v = gold >= 240 ? 1.85 : (gold >= 140 ? 1.05 : 0.25);
                        if (hasActiveMawBank && gold < 240) v -= 1.25; // Keep Maw Bank ticking until rich!
                        if (owned.Contains("MEMBERSHIP_CARD") || owned.Contains("THE_COURIER"))
                            v += 1.0;
                        if (owned.Contains("SIGNET_RING") || owned.Contains("CURSED_PEARL") || owned.Contains("GOLDEN_PEARL"))
                            v += 1.15;
                        if (bossReport.BossId == "THE_INSATIABLE_BOSS" && gold >= 80 && !owned.Contains("SOZU"))
                            v += 0.85; // Shop to hunt Swift/Draw potions!
                        return v + bonus;
                    }
                    case MapPointType.Treasure:
                        return 1.65 + bonus;
                    case MapPointType.Unknown:
                    {
                        double v = lowHp ? 1.15 : (asc >= 5 && pt.coord.row >= 4 ? 1.05 : 0.75);
                        if (owned.Contains("DOWSING_ROD")) v += 0.95;
                        return v + bonus;
                    }
                    case MapPointType.Monster:
                    {
                        // A10 Back-Half Hard-Pool Monster awareness (row >= 4 switches from easy to hard pool!)
                        bool isHardPool = asc >= 5 && pt.coord.row >= 4;
                        double v = isHardPool
                            ? (lowHp ? -0.95 : (needTech ? 0.35 : -0.35))
                            : (lowHp ? 0.25 : (needTech ? 1.15 : 0.75));
                        return v + bonus;
                    }
                    default:
                        return bonus;
                }
            }

            // Collect reachable DAG and solve full-path DP (row descending)
            var visited = new HashSet<(int col, int row)>();
            var q = new Queue<MapPoint>();
            var allNodes = new List<MapPoint>();
            foreach (var sp in nextPoints)
            {
                if (visited.Add((sp.coord.col, sp.coord.row))) q.Enqueue(sp);
            }
            while (q.Count > 0)
            {
                var p = q.Dequeue();
                allNodes.Add(p);
                if (p.Children == null) continue;
                foreach (var ch in p.Children)
                    if (ch != null && visited.Add((ch.coord.col, ch.coord.row))) q.Enqueue(ch);
            }

            // DP stores (bestTotalScore, elites, camps, shops, unknowns, hitsSpoils, bestChildCoord)
            var dp = new Dictionary<(int col, int row), (double Score, int El, int Ca, int Sh, int Un, bool Spoils, MapCoord? BestChild)>();
            foreach (var pt in allNodes.OrderByDescending(x => x.coord.row))
            {
                double selfVal = NodeVal(pt);
                int sEl = pt.PointType == MapPointType.Elite ? 1 : 0;
                int sCa = pt.PointType == MapPointType.RestSite ? 1 : 0;
                int sSh = pt.PointType == MapPointType.Shop ? 1 : 0;
                int sUn = pt.PointType == MapPointType.Unknown ? 1 : 0;
                bool sSp = spoilsCoord.HasValue && pt.coord.col == spoilsCoord.Value.col && pt.coord.row == spoilsCoord.Value.row;

                bool hasChild = false;
                (double Score, int El, int Ca, int Sh, int Un, bool Spoils, MapCoord? BestChild) best = (-1e9, 0, 0, 0, 0, false, null);
                MapCoord? bestChCoord = null;
                if (pt.Children != null)
                {
                    foreach (var ch in pt.Children)
                    {
                        if (ch != null && dp.TryGetValue((ch.coord.col, ch.coord.row), out var cv))
                        {
                            if (!hasChild || cv.Score > best.Score)
                            {
                                best = cv;
                                bestChCoord = ch.coord;
                                hasChild = true;
                            }
                        }
                    }
                }
                // Slight discount (0.94) so immediate needs slightly outweigh distant row 14 nodes
                if (hasChild)
                    dp[(pt.coord.col, pt.coord.row)] = (selfVal + 0.94 * best.Score, sEl + best.El, sCa + best.Ca, sSh + best.Sh, sUn + best.Un, sSp || best.Spoils, bestChCoord);
                else
                    dp[(pt.coord.col, pt.coord.row)] = (selfVal, sEl, sCa, sSh, sUn, sSp, null);
            }

            List<MapCoord> ReconstructPath(MapCoord startCoord)
            {
                var path = new List<MapCoord> { startCoord };
                var seen = new HashSet<(int col, int row)> { (startCoord.col, startCoord.row) };
                var cur = startCoord;
                while (dp.TryGetValue((cur.col, cur.row), out var step) && step.BestChild.HasValue)
                {
                    var nxt = step.BestChild.Value;
                    if (!seen.Add((nxt.col, nxt.row))) break;
                    path.Add(nxt);
                    cur = nxt;
                }
                return path;
            }

            // Blend V4 map_select policy probabilities when PolicyEngine is active
            var v4MapProbs = new Dictionary<(int col, int row), double>();
            if (InGameEvaluator.PolicyEngine != null && nextPoints.Count > 0)
            {
                try
                {
                    var mapObs = PolicyLiveEncoder.BuildMapSelectObs(InGameEvaluator.PolicyEngine, runState, player, nextPoints);
                    var mapRes = InGameEvaluator.PolicyEngine.Forward(mapObs);
                    for (int k = 0; k < mapObs.Actions.Count && k < mapRes.Probs.Length; k++)
                    {
                        if (mapObs.Actions[k].Payload is MapPoint mp)
                            v4MapProbs[(mp.coord.col, mp.coord.row)] = mapRes.Probs[k];
                    }
                }
                catch { v4MapProbs.Clear(); }
            }

            foreach (var pt in nextPoints)
            {
                if (!dp.TryGetValue((pt.coord.col, pt.coord.row), out var info))
                    info = (NodeVal(pt), 0, 0, 0, 0, false, null);
                double totalScore = info.Score;
                string aiPart = "";
                if (v4MapProbs.TryGetValue((pt.coord.col, pt.coord.row), out double mProb))
                {
                    totalScore += mProb * 2.2;
                    aiPart = $"AI:{mProb * 100.0:F0}% · ";
                }
                string ptypeZh = pt.PointType switch
                {
                    MapPointType.Elite => "精英",
                    MapPointType.RestSite => "火堆",
                    MapPointType.Shop => "商店",
                    MapPointType.Treasure => "宝箱",
                    MapPointType.Unknown => "未知?",
                    MapPointType.Monster => "战斗",
                    MapPointType.Boss => "Boss",
                    _ => pt.PointType.ToString(),
                };
                string spoilsTag = info.Spoils && !owned.Contains("ECTOPLASM") ? "·★含藏宝图" : "";
                string preview = $"{aiPart}全线 {info.El}精·{info.Ca}火·{info.Sh}商·{info.Un}问号{spoilsTag}";
                string stance = info.El >= 2 && eliteReady ? "贪发育" : (info.Ca >= 2 && lowHp ? "保血线" : "稳过渡");
                string reason = pt.PointType switch
                {
                    MapPointType.Elite when !eliteReady => act == 1 && asc >= 5 ? "A10前置精英极凶,慎入" : "血量/爆发不足风险大",
                    MapPointType.Elite => "状态达标,打精英滚雪球",
                    MapPointType.RestSite when owned.Contains("MINIATURE_TENT") => "⛺微型帐篷全火堆选项通吃!",
                    MapPointType.RestSite when lowHp => "急需火堆回血保命",
                    MapPointType.RestSite => owned.Contains("MEAT_CLEAVER") ? "火堆烹饪删2牌+5上限!" : "锻造升级核心",
                    MapPointType.Shop when owned.Contains("LORDS_PARASOL") => "⚠️阳伞进店强塞7牌,绕行!",
                    MapPointType.Shop when hasActiveMawBank && gold < 240 => $"储蓄罐生效中({gold}G), 建议晚点进店",
                    MapPointType.Shop when bossReport.BossId == "THE_INSATIABLE_BOSS" => $"进店找抽牌药/爆发({gold}G)",
                    MapPointType.Shop => gold >= 160 ? $"金币充足({gold}G)补强" : $"金币偏少({gold}G)",
                    MapPointType.Unknown when owned.Contains("DOWSING_ROD") => "踩?房推进寻龙尺",
                    MapPointType.Monster when asc >= 5 && pt.coord.row >= 4 => "A10后半强化小怪池,注意保血",
                    _ => info.Spoils && !owned.Contains("ECTOPLASM") ? "★路线直达600G藏宝图格!" : preview,
                };

                branches.Add(new PlannedRouteBranch(
                    $"({pt.coord.col},{pt.coord.row})",
                    ptypeZh,
                    totalScore,
                    stance,
                    preview,
                    reason,
                    ReconstructPath(pt.coord)));
            }

            return (transitionBanner, branches.OrderByDescending(b => b.TotalScore).Take(4).ToList());
        }
        catch
        {
            return ("", branches);
        }
    }
}
