using System.Reflection;
using System.Text.RegularExpressions;
using MegaCrit.Sts2.Core.Entities.Cards;
using MegaCrit.Sts2.Core.Entities.Merchant;
using MegaCrit.Sts2.Core.Entities.Players;
using MegaCrit.Sts2.Core.Entities.Relics;
using MegaCrit.Sts2.Core.Events;
using MegaCrit.Sts2.Core.Map;
using MegaCrit.Sts2.Core.Models;
using MegaCrit.Sts2.Core.Models.Cards;
using MegaCrit.Sts2.Core.Rewards;
using MegaCrit.Sts2.Core.Runs;

namespace Sts2AssistantMod;

/// <summary>
/// Comprehensive sts2.dll source-verified advisor for:
///  1. Named STS2 Curses (including 6 Eternal curses & Guilty auto-remove)
///  2. All 19 high-impact regular Events & 7 cross-event / future-run modifier chains
///  3. ToyBox Wax Relic FIFO pickup ordering & Grandmaster RewardsScreen claim order
///  4. Relic 3-pick-1 selection (NChooseARelicSelection) & FakeMerchant secret fight / trap warnings
///  5. Global rule-changing Relic helpers (Sozu, Ectoplasm, MawBank, MiniatureTent, WingedBoots, PaelsWing, BeltBuckle, SpoilsMap)
/// </summary>
public static class EventAndRelicAdvisor
{
    private const BindingFlags AnyInst = BindingFlags.Instance | BindingFlags.Public | BindingFlags.NonPublic;

    // ─── Global Relic / Quest Helpers ───

    public static bool HasRelic(Player player, string entryKey)
    {
        if (player.Relics == null) return false;
        foreach (var r in player.Relics)
            if (r != null && r.Id.Entry.Equals(entryKey, StringComparison.OrdinalIgnoreCase))
                return true;
        return false;
    }

    public static bool HasActiveRelic(Player player, string entryKey)
    {
        if (player.Relics == null) return false;
        foreach (var r in player.Relics)
        {
            if (r != null && r.Id.Entry.Equals(entryKey, StringComparison.OrdinalIgnoreCase))
            {
                try
                {
                    if (r.IsUsedUp || r.IsMelted) continue;
                }
                catch { }
                return true;
            }
        }
        return false;
    }

    public static bool HasPotion(Player player, string entryKey)
    {
        if (player.Potions == null) return false;
        foreach (var p in player.Potions)
            if (p != null && p.Id.Entry.Equals(entryKey, StringComparison.OrdinalIgnoreCase))
                return true;
        return false;
    }

    public static bool HasDeckCard(Player player, string entryKey)
    {
        var cards = player.Deck?.Cards;
        if (cards == null) return false;
        foreach (var c in cards)
            if (c != null && c.Id.Entry.Equals(entryKey, StringComparison.OrdinalIgnoreCase))
                return true;
        return false;
    }

    public static MapCoord? GetSpoilsMapCoordForCurrentAct(RunState runState, Player player)
    {
        var cards = player.Deck?.Cards;
        if (cards == null) return null;
        foreach (var c in cards)
        {
            if (c is SpoilsMap sm && sm.SpoilsActIndex == runState.CurrentActIndex && sm.SpoilsCoord.HasValue)
                return sm.SpoilsCoord.Value;
        }
        return null;
    }

    public static bool IsUponPickupRelic(RelicModel r)
    {
        try
        {
            var prop = typeof(RelicModel).GetProperty("HasUponPickupEffect", AnyInst);
            if (prop?.GetValue(r) is bool b && b) return true;
        }
        catch { }

        string e = r.Id.Entry.ToUpperInvariant();
        return e is "POTION_BELT" or "STRAWBERRY" or "PEAR" or "MANGO" or "LEES_WAFFLE" or "OLD_COIN"
            or "ORRERY" or "WAR_PAINT" or "WHETSTONE" or "CAULDRON" or "DOLLYS_MIRROR" or "EMPTY_CAGE"
            or "ASTROLABE" or "PANDORAS_BOX" or "CALLING_BELL" or "LOOMING_FRUIT" or "NUTRITIOUS_OYSTER"
            or "GOLDEN_PEARL" or "SIGNET_RING" or "PHIAL_HOLSTER" or "ALCHEMICAL_COFFER";
    }

    public static bool IsWaxActive(RelicModel r)
    {
        try { return r.IsWax && !r.IsMelted; }
        catch { return false; }
    }

    public static bool IsFakeRelic(RelicModel r) =>
        r.Id.Entry.StartsWith("FAKE_", StringComparison.OrdinalIgnoreCase);

    public static double EstimateRelicLossCost(
        RunState runState,
        Player player,
        List<CardModel> baseDeck,
        DeckEvalResult baseEval,
        RelicModel relic)
    {
        if (IsWaxActive(relic)) return 0.004; // Wax relic will melt soon anyway — trading it is massive profit!
        if (IsFakeRelic(relic))
        {
            string e = relic.Id.Entry.ToUpperInvariant();
            if (e is "FAKE_SNECKO_EYE" or "FAKE_MERCHANTS_RUG") return -0.040; // Trading away a trap = pure gain!
            return 0.008;
        }
        try
        {
            if (relic.IsUsedUp || relic.IsMelted) return 0.0;
        }
        catch { }

        string id = relic.Id.Entry.ToUpperInvariant();
        if (id is "RUNIC_PYRAMID" or "SNECKO_EYE" or "ICE_CREAM" or "MINIATURE_TENT" or "MEMBERSHIP_CARD"
            or "THE_COURIER" or "BLACK_STAR" or "WHITE_BEAST_STATUE" or "BURNING_BLOOD" or "BLACK_BLOOD"
            or "FROZEN_EGG" or "MOLTEN_EGG" or "TOXIC_EGG" or "FRESNEL_LENS" or "MUMMIFIED_HAND" or "TUNGSTEN_ROD")
            return 0.055;

        double baseCost = relic.Rarity switch
        {
            RelicRarity.Ancient => 0.048,
            RelicRarity.Rare => 0.036,
            RelicRarity.Uncommon => 0.026,
            RelicRarity.Shop => 0.028,
            _ => 0.018,
        };
        return baseCost;
    }

    // ─── Named STS2 Curse Grading (Fixes 12+ Events whose text omits the word "诅咒") ───

    public static (double Penalty, string Tag) ScoreNamedCursesInText(string text)
    {
        if (string.IsNullOrWhiteSpace(text)) return (0.0, "");
        string low = text.ToLowerInvariant();

        // Eternal unremovable curses (highest danger!)
        if (text.Contains("贪婪") || low.Contains("greed"))
            return (0.055, "塞永恒诅咒[贪婪]不可删!");
        if (text.Contains("霉运") || low.Contains("bad luck"))
            return (0.058, "塞永恒真伤诅咒[霉运]!");
        if (text.Contains("执迷") || low.Contains("enthralled"))
            return (0.052, "塞永恒2费强出[执迷]!");

        // Heavy persistent curses
        if (text.Contains("悔恨") || low.Contains("regret"))
            return (0.040, "塞穿透扣血[悔恨]");
        if (text.Contains("睡眠不佳") || low.Contains("poor sleep"))
            return (0.038, "塞保留占格[睡眠不佳]");
        if (text.Contains("羞耻") || low.Contains("shame"))
            return (0.034, "塞脆弱诅咒[羞耻]");
        if (text.Contains("债务") || low.Contains("debt"))
            return (0.034, "塞扣钱诅咒[债务]");
        if (text.Contains("腐朽") || low.Contains("decay"))
            return (0.034, "塞伤害诅咒[腐朽]");
        if (text.Contains("孢子心灵") || low.Contains("spore mind"))
            return (0.026, "塞1费消耗[孢子心灵]");

        // Medium removable curses
        if (text.Contains("疑虑") || low.Contains("doubt"))
            return (0.026, "塞虚弱诅咒[疑虑]");
        if (text.Contains("苦恼") || low.Contains("writhe"))
            return (0.028, "塞固有卡手[苦恼]");
        if (text.Contains("受伤") || low.Contains("injury"))
            return (0.022, "塞废牌[受伤]");
        if (text.Contains("凡庸") || low.Contains("normality"))
            return (0.050, "塞限3牌剧毒[凡庸]!");
        if (text.Contains("笨拙") || low.Contains("clumsy"))
            return (0.014, "塞虚无轻诅咒[笨拙]");

        // Auto-removing light curse (5 combats)
        if (text.Contains("愧疚") || low.Contains("guilty"))
            return (0.008, "轻诅咒[愧疚](5战自毁)");

        if (low.Contains("诅咒") || low.Contains("curse"))
            return (0.028, "塞随机诅咒");

        return (0.0, "");
    }

    // ─── Special Event & 7 Cross-Event Chain Evaluator ───

    public static bool TryScoreSpecialEvent(
        EventModel ev,
        EventOption opt,
        int optIndex,
        string title,
        string desc,
        RunState runState,
        Player player,
        List<CardModel> baseDeck,
        DeckEvalResult baseEval,
        BossStrategyReport bossRep,
        out double delta,
        out string note)
    {
        delta = 0.0;
        note = "";
        string evId = ev.Id.Entry.ToUpperInvariant();
        string tk = (opt.TextKey ?? "").ToUpperInvariant();
        int hp = player.Creature?.CurrentHp ?? 50;
        int maxHp = Math.Max(1, player.Creature?.MaxHp ?? 80);
        double hpRatio = (double)hp / maxHp;
        int act = runState.CurrentActIndex + 1;
        int gold = player.Gold;
        bool hasSozu = HasRelic(player, "SOZU");
        bool hasEcto = HasRelic(player, "ECTOPLASM");

        // 1. SLIPPERY_BRIDGE (滑脚木桥) — exact visible RandomCardToLose + CurrentHpLoss
        if (evId == "SLIPPERY_BRIDGE")
            return ScoreSlipperyBridge(ev, opt, title, desc, runState, player, baseDeck, baseEval, hp, maxHp, hpRatio, out delta, out note);

        // 2. RELIC_TRADER (遗物交换商) — exact OwnedRelic vs NewRelic counterfactual delta!
        if (evId == "RELIC_TRADER")
            return ScoreRelicTrader(ev, optIndex, runState, player, baseDeck, baseEval, out delta, out note);

        // 3. RANWID_THE_ELDER (长者兰伟德) — Gold vs Potion vs Relic -> 1 or 2 random relics
        if (evId == "RANWID_THE_ELDER")
            return ScoreRanwid(ev, opt, tk, title, desc, runState, player, baseDeck, baseEval, bossRep, gold, out delta, out note);

        // 4. STONE_OF_ALL_TIME (永恒之石) — Lose potion for MaxHP vs Lose HP for Vigorous enchant
        if (evId == "STONE_OF_ALL_TIME")
        {
            if (tk.Contains("LIFT") || title.Contains("喝药"))
            {
                bool hasBossPot = bossRep.HeldBossPotions.Count > 0 && (player.Potions?.Count(p => p != null) ?? 0) <= bossRep.HeldBossPotions.Count;
                delta = hasBossPot ? -0.022 : 0.018;
                note = hasBossPot ? "⚠️可能交出Boss关键药水, 慎换上限!" : "交普通药水换永久MaxHP很赚";
                return true;
            }
            if (tk.Contains("PUSH") || title.Contains("推"))
            {
                int loss = ExtractInt(desc, @"失去\s*(\d+)\s*点生命", @"lose\s*(\d+)\s*hp");
                bool risky = hp - loss <= 14;
                delta = risky ? -0.018 : 0.032;
                note = risky ? $"扣{loss}血风险高" : $"扣{loss}血给攻击牌附魔活力(高爆发收益!)";
                return true;
            }
        }

        // 5. THE_FUTURE_OF_POTIONS (药水的未来？) — Lose specific potion -> Upgraded card
        if (evId == "THE_FUTURE_OF_POTIONS")
        {
            bool isBossKiller = bossRep.HeldBossPotions.Any(bn => !string.IsNullOrEmpty(bn) && desc.Contains(bn, StringComparison.OrdinalIgnoreCase));
            bool isRare = desc.Contains("稀有") || desc.Contains("Rare");
            delta = isBossKiller ? -0.024 : (isRare ? 0.028 : 0.014);
            note = isBossKiller ? "⚠️将交出Boss留存药水, 慎换!" : (isRare ? "换升级稀有牌收益很高" : "用普通药水换升级牌可考虑");
            return true;
        }

        // 6. REFLECTIONS (镜中倒影) — Shatter (duplicate whole deck + Eternal BadLuck!) vs Touch (downgrade 2, upgrade 4)
        if (evId == "REFLECTIONS")
        {
            if (tk.Contains("SHATTER") || title.Contains("打碎"))
            {
                delta = -0.068 - Math.Min(0.03, baseDeck.Count * 0.0015);
                note = "🚫牌组翻倍膨胀+永恒真伤诅咒[霉运], 极大陷阱!";
                return true;
            }
            if (tk.Contains("TOUCH") || title.Contains("触碰"))
            {
                int upCnt = baseDeck.Count(c => c.IsUpgraded);
                int unupCnt = baseDeck.Count(c => c.IsUpgradable);
                delta = upCnt <= 1 ? 0.048 : (unupCnt >= 4 ? 0.026 : 0.008);
                note = upCnt == 0 ? "0张已升级牌=纯白嫖随机升4张!" : $"降2升4 (已升{upCnt}/未升{unupCnt}), 远好于打碎";
                return true;
            }
        }

        // 7. SUNKEN_TREASURY (淹水金库) — Small chest clean gold vs Large chest + Eternal Greed!
        if (evId == "SUNKEN_TREASURY")
        {
            if (tk.Contains("FIRST") || title.Contains("第一"))
            {
                delta = hasEcto ? 0.0 : 0.022;
                note = hasEcto ? "灵体外质无法得金币, 选此项避免诅咒" : "稳拿干净金币, 远离永恒诅咒";
                return true;
            }
            if (tk.Contains("SECOND") || title.Contains("第二"))
            {
                delta = hasEcto ? -0.065 : -0.024;
                note = hasEcto ? "🚫灵体外质0金币白吃永恒[贪婪]!" : "⚠️塞永恒不可删[贪婪]! 除非急缺巨款买关键遗物否则不选";
                return true;
            }
        }

        // 8. WELCOME_TO_WONGOS (欢迎来到旺购百货) — LEAVE downgrades a card! Featured relic visible!
        if (evId == "WELCOME_TO_WONGOS")
        {
            if (tk.Contains("LEAVE") || title.Contains("离开"))
            {
                int upCnt = baseDeck.Count(c => c.IsUpgraded);
                delta = upCnt == 0 ? 0.0 : -0.026;
                note = upCnt == 0 ? "牌组无升级牌, 离开无降级损失" : "⚠️离开会随机降级1张牌! 钱够优先消费";
                return true;
            }
            if (tk.Contains("FEATURED") || title.Contains("特选"))
            {
                RelicModel? feat = GetPropOrField<RelicModel>(ev, "FeaturedItem", "_featuredItem");
                int cost = ExtractInt(desc, @"支付\s*(\d+)\s*金币", @"pay\s*(\d+)\s*gold");
                double rVal = feat != null ? EstimateRelicLossCost(runState, player, baseDeck, baseEval, feat) : 0.032;
                delta = rVal - cost * 0.00009;
                string rName = feat != null ? AncientBlessingEvaluator.SafeLoc(feat.Title) : "特选遗物";
                note = $"直购可见遗物[{rName}](-{cost}G) + 旺购积分";
                return true;
            }
            if (tk.Contains("MYSTERY") || title.Contains("盲盒"))
            {
                int cost = ExtractInt(desc, @"支付\s*(\d+)\s*金币", @"pay\s*(\d+)\s*gold");
                bool enoughCombats = act <= 2 || runState.ActFloor <= 10;
                delta = (enoughCombats ? 0.044 : 0.008) - cost * 0.00009;
                note = enoughCombats ? $"延迟爆多件遗物(-{cost}G), 剩余战次充足血赚!" : "后期层数偏少, 留意能否打满战次触发";
                return true;
            }
            if (tk.Contains("BARGAIN") || title.Contains("打折"))
            {
                int cost = ExtractInt(desc, @"支付\s*(\d+)\s*金币", @"pay\s*(\d+)\s*gold");
                delta = 0.026 - cost * 0.00009;
                note = $"低价拿普通遗物(-{cost}G) + 避免离开降级";
                return true;
            }
        }

        // 9. THE_LANTERN_KEY (灯火钥匙) — Fight unlocks WarHistorianRepy (2 Relics + 2 Potions or HistoryCourse!)
        if (evId == "THE_LANTERN_KEY")
        {
            if (tk.Contains("KEEP") || title.Contains("留下"))
            {
                double front = baseEval.Dimensions.GetValueOrDefault("frontload", 0.5);
                bool ready = hpRatio >= 0.52 && front >= 0.42;
                delta = ready ? 0.044 : 0.006;
                note = ready ? "★联动链: 赢下解锁[付袭](换2遗物2药水或历史课)!" : "⚠️需战斗, 血量/爆发偏紧量力而行";
                return true;
            }
            if (tk.Contains("RETURN") || title.Contains("交还"))
            {
                delta = hasEcto ? -0.005 : 0.015;
                note = hasEcto ? "灵体外质拿不到金币, 状态够尽量拿钥匙!" : "稳拿金币保血, 但会错过下幕[付袭]大奖";
                return true;
            }
        }

        // 10. WAR_HISTORIAN_REPY (战史学家 付袭) — Cage (HistoryCourse + Queen easter egg) vs Chest (2 Relics + 2 Potions)
        if (evId == "WAR_HISTORIAN_REPY")
        {
            if (tk.Contains("CHEST") || title.Contains("宝箱"))
            {
                int openPots = Math.Max(0, Math.Max(2, player.MaxPotionCount) - (player.Potions?.Count(p => p != null) ?? 0));
                delta = hasSozu ? 0.042 : (0.052 + openPots * 0.006);
                note = hasSozu ? "2件随机遗物(添水无法得药水)" : "★2件遗物+2瓶药水, 爆发补强拉满!";
                return true;
            }
            if (tk.Contains("CAGE") || title.Contains("笼子"))
            {
                delta = 0.044;
                note = "专属遗物[历史课](每回合复读上回合牌) + 解放付袭彩蛋";
                return true;
            }
        }

        // 11. POTION_COURIER (药水快递员) — FoulPotions (unlocks FakeMerchant secret fight!) vs 1 Uncommon Potion
        if (evId == "POTION_COURIER")
        {
            if (hasSozu)
            {
                delta = 0.0;
                note = "添水限制无法获得药水, 任选";
                return true;
            }
            if (tk.Contains("GRAB") || title.Contains("这批"))
            {
                delta = 0.022;
                note = "污浊药水: 遇[商人？？？]砸他可开隐藏战爆真遗物!";
                return true;
            }
            if (tk.Contains("RANSACK") || title.Contains("洗劫"))
            {
                delta = 0.024;
                note = "稳拿1瓶罕见战斗药水(即战力更稳)";
                return true;
            }
        }

        // 12. BYRDONIS_NEST (多尼斯异鸟巢) — Take Egg (hatch permanent pet at campfire!) vs Eat (+MaxHP)
        if (evId == "BYRDONIS_NEST")
        {
            var lookahead = AncientBlessingEvaluator.ScanActMap(runState);
            if (tk.Contains("TAKE") || title.Contains("带走"))
            {
                bool goodLongTerm = act <= 2 && lookahead.Campfires >= 1;
                delta = goodLongTerm ? 0.032 : 0.005;
                note = goodLongTerm ? "★联动: 火堆孵化得永久战宠[异鸟宝宝](需留1火堆)" : "当前火堆/层数紧张, 蛋会暂时卡牌库";
                return true;
            }
            if (tk.Contains("EAT") || title.Contains("吃"))
            {
                delta = act >= 3 || hpRatio < 0.55 ? 0.026 : 0.018;
                note = "即刻永久+MaxHP无卡手负担, 稳健";
                return true;
            }
        }

        // 13. THE_LEGENDS_WERE_TRUE (传说是真的) — SpoilsMap (next Act treasure coord!) vs HP loss -> Potion
        if (evId == "THE_LEGENDS_WERE_TRUE")
        {
            if (tk.Contains("MAP") || title.Contains("地图"))
            {
                delta = hasEcto ? -0.018 : (act <= 2 ? 0.030 : 0.004);
                note = hasEcto ? "🚫灵体外质无法得金币, 藏宝图白占卡位!" : "★下幕地图标记藏宝格领巨额金币(注意走藏宝线!)";
                return true;
            }
            if (tk.Contains("EXIT") || title.Contains("出口"))
            {
                int loss = ExtractInt(desc, @"失去\s*(\d+)\s*点生命", @"lose\s*(\d+)\s*hp");
                delta = hasSozu ? -0.025 : (hp - loss <= 15 ? -0.020 : 0.012);
                note = hasSozu ? "添水白扣血拿不到药水!" : $"扣{loss}血换1瓶随机药水";
                return true;
            }
        }

        // 14. COLOSSAL_FLOWER (巨大花卉) — Multi-step dig (5+6+7=18 HP) -> Pollinous Core relic!
        if (evId == "COLOSSAL_FLOWER")
        {
            if (tk.Contains("POLLINOUS") || title.Contains("核心"))
            {
                bool safe = hp > 16;
                delta = safe ? 0.048 : -0.015;
                note = safe ? "★最后7血直取强力遗物[花粉核心]!" : "⚠️血线过低, 拿金币保命更稳";
                return true;
            }
            if (tk.Contains("REACH_DEEPER") || title.Contains("深入"))
            {
                int remHpNeed = tk.Contains("DEEPER_1") ? 18 : 13;
                bool safe = hp - remHpNeed >= 18;
                delta = safe ? 0.038 : -0.008;
                note = safe ? $"★血量够(共需约{remHpNeed}血)继续深入拿终极遗物[花粉核心]!" : $"深入需再吃约{remHpNeed}血风险偏大, 可见好就收";
                return true;
            }
            if (tk.Contains("EXTRACT") || title.Contains("花蜜"))
            {
                int g = ExtractInt(desc, @"获得\s*(\d+)\s*金币", @"gain\s*(\d+)\s*gold");
                delta = hasEcto ? 0.0 : Math.Min(0.028, g * 0.00018);
                note = hasEcto ? "灵体外质0金币" : $"见好就收稳拿{g}G";
                return true;
            }
        }

        // 15. TABLET_OF_TRUTH (真理石板) — 5th Decipher upgrades ENTIRE DECK!
        if (evId == "TABLET_OF_TRUTH")
        {
            int unup = baseDeck.Count(c => c.IsUpgradable);
            if (tk.Contains("DECIPHER") || title.Contains("解读") || title.Contains("抛下一切"))
            {
                bool isFinalAllUp = desc.Contains("所有卡牌") || desc.Contains("all");
                if (isFinalAllUp)
                {
                    delta = maxHp >= 45 ? 0.068 : 0.025;
                    note = $"★终极奖励: 升级全部{unup}张未升级牌!";
                }
                else
                {
                    bool canPush = maxHp >= 62 && unup >= 7;
                    delta = canPush ? 0.032 : 0.008;
                    note = canPush ? $"冲第5次全牌组升级(当前未升{unup}张, 上限充裕)" : "扣MaxHP随机升1牌, 上限偏低可适时放弃";
                }
                return true;
            }
            if (tk.Contains("SMASH") || title.Contains("砸碎"))
            {
                delta = hpRatio < 0.50 ? 0.032 : 0.010;
                note = hpRatio < 0.50 ? "低血量回血保命很稳" : "血量健康时优先考虑解读升牌";
                return true;
            }
            if (tk.Contains("GIVE_UP") || title.Contains("放弃"))
            {
                delta = maxHp < 50 ? 0.022 : 0.004;
                note = "保留剩余最大生命离开";
                return true;
            }
        }

        // 16. TRIAL (审判) — REJECT / DOUBLE_DOWN is LETHAL TRAP!
        if (evId == "TRIAL")
        {
            if (tk.Contains("DOUBLE_DOWN") || title.Contains("坚持到底"))
            {
                delta = -0.30;
                note = "☠️直接致死陷阱! 绝对不要点!";
                return true;
            }
            if (tk.Contains("REJECT") || title.Contains("拒绝"))
            {
                delta = -0.08;
                note = "🚫拒绝无效且下一步会致死, 直接接受审判";
                return true;
            }
            if (tk.Contains("ACCEPT") || title.Contains("接受"))
            {
                delta = 0.015;
                note = "进入判决挑选最优奖励";
                return true;
            }
            // Defendant verdict options: accurately grade named curse + reward
            var (cPen, cTag) = ScoreNamedCursesInText(desc);
            double rew = 0.0;
            string rewTag = "";
            if (desc.Contains("2件随机遗物")) { rew = 0.062; rewTag = "2件随机遗物"; }
            else if (desc.Contains("升级2张牌")) { rew = 0.032; rewTag = "自选升2牌"; }
            else if (desc.Contains("300金币")) { rew = hasEcto ? 0.0 : 0.040; rewTag = hasEcto ? "灵体外质0G" : "300金币"; }
            else if (desc.Contains("回复10点生命")) { rew = hpRatio < 0.65 ? 0.022 : 0.008; rewTag = "无诅咒稳回10血"; }
            else if (desc.Contains("2次卡牌奖励")) { rew = 0.030; rewTag = "2次选牌奖励"; }
            else if (desc.Contains("变化2张牌")) { rew = 0.032; rewTag = "自选变化2牌"; }
            delta = rew - cPen;
            note = string.IsNullOrEmpty(cTag) ? rewTag : $"{rewTag} | {cTag}";
            return true;
        }

        // 17. TINKER_TIME (打造时间) — Match DIY card type & rider to deck gaps + Act Boss!
        if (evId == "TINKER_TIME")
            return ScoreTinkerTime(tk, title, baseEval, bossRep, out delta, out note);

        // 18. HUNGRY_FOR_MUSHROOMS (蘑菇饥渴) — Empty descriptions; inspect BigMushroom vs FragrantMushroom directly!
        if (evId == "HUNGRY_FOR_MUSHROOMS")
        {
            if (tk.Contains("BIG_MUSHROOM") || title.Contains("大蘑菇"))
            {
                delta = hpRatio < 0.60 ? 0.012 : -0.016;
                note = "大蘑菇(+20上限但每回合少抽2张! 极卡手慎拿)";
                return true;
            }
            if (tk.Contains("FRAGRANT") || title.Contains("芳香"))
            {
                delta = 0.034;
                note = "★芳香蘑菇(扣少量血但随机升级3张牌, 无抽牌毒药)";
                return true;
            }
        }

        // 19. BATTLEWORN_DUMMY (战痕累累的训练假人) — 3-turn DPS check!
        if (evId == "BATTLEWORN_DUMMY")
        {
            double front = baseEval.Dimensions.GetValueOrDefault("frontload", 0.5);
            if (tk.Contains("SETTING_3") || title.Contains("第3档"))
            {
                bool canBurst = front >= 0.58 || act >= 2;
                delta = canBurst ? 0.044 : 0.006;
                note = canBurst ? "★爆发够3回合打爆拿随机遗物!" : "⚠️3回合高血量检定, 爆发不足可能白打";
                return true;
            }
            if (tk.Contains("SETTING_2") || title.Contains("第2档"))
            {
                delta = 0.028;
                note = "中等血量3回合检定 → 随机升级2牌, 稳赚";
                return true;
            }
            if (tk.Contains("SETTING_1") || title.Contains("第1档"))
            {
                delta = hasSozu ? 0.0 : 0.014;
                note = hasSozu ? "添水拿不到药水" : "低血量稳赢拿1瓶药水";
                return true;
            }
        }

        // 20. AMALGAMATOR (熔合者) — Merge 2 Strikes vs 2 Defends
        if (evId == "AMALGAMATOR")
        {
            double front = baseEval.Dimensions.GetValueOrDefault("frontload", 0.5);
            double def = baseEval.Dimensions.GetValueOrDefault("defense", 0.5);
            if (tk.Contains("STRIKES") || title.Contains("打击"))
            {
                delta = front <= def ? 0.034 : 0.024;
                note = "2张打击合1张高伤牌(压缩牌库+补输出)";
                return true;
            }
            if (tk.Contains("DEFENDS") || title.Contains("防御"))
            {
                delta = def < front ? 0.034 : 0.024;
                note = "2张防御合1张高格挡牌(压缩牌库+补防)";
                return true;
            }
        }

        // 21. ENDLESS_CONVEYOR (无尽传送带) — Spot GoldenFysh free jackpot & stop-loss gold!
        if (evId == "ENDLESS_CONVEYOR")
        {
            if (tk.Contains("GOLDEN_FYSH") || title.Contains("金色异鱼"))
            {
                delta = hasEcto ? 0.0 : 0.055;
                note = "★头奖! 免费白拿金币必点!";
                return true;
            }
            if (tk.Contains("OBSERVE") || title.Contains("主厨"))
            {
                delta = 0.024;
                note = "0花费白嫖随机升级1牌, 极稳";
                return true;
            }
            if (tk.Contains("LEAVE") || title.Contains("离开"))
            {
                delta = gold < 120 ? 0.020 : 0.006;
                note = gold < 120 ? "金币不多建议留钱离场" : "可离开保金币去商店";
                return true;
            }
        }

        // 22. ABYSSAL_BATHS (深渊浴场) — Stop-loss on escalating damage!
        if (evId == "ABYSSAL_BATHS")
        {
            if (tk.Contains("ABSTAIN") || title.Contains("敬而远之"))
            {
                delta = hpRatio < 0.60 ? 0.030 : 0.010;
                note = hpRatio < 0.60 ? "血量偏低直接回血最稳" : "稳健回血";
                return true;
            }
            if (tk.Contains("IMMERSE") || tk.Contains("LINGER") || title.Contains("投身") || title.Contains("沉溺"))
            {
                int dmg = ExtractInt(desc, @"受到\s*(\d+)\s*点伤害", @"take\s*(\d+)\s*damage");
                bool safe = hp - dmg >= maxHp * 0.42 && dmg <= 12;
                delta = safe ? 0.026 : -0.028;
                note = safe ? $"扣{dmg}血换永久MaxHP可接" : $"⚠️伤害已涨到{dmg}点, 建议见好就收离开!";
                return true;
            }
            if (tk.Contains("EXIT") || title.Contains("离开"))
            {
                delta = 0.012;
                note = "保血线离开浴场";
                return true;
            }
        }

        // 23. WUPPY_IN_TROUBLE (落难瓦皮) — Pet companion vs Injury curse vs Potion
        if (evId == "WUPPY_IN_TROUBLE")
        {
            if (tk.Contains("CAUTIOUS") || title.Contains("谨慎"))
            {
                int loss = ExtractInt(desc, @"失去\s*(\d+)\s*点生命", @"lose\s*(\d+)\s*hp");
                bool safe = hp - loss >= 18;
                delta = safe ? 0.036 : 0.004;
                note = safe ? $"★扣{loss}血无诅咒收战宠[瓦皮](战斗全额帮你吃攻击伤害!)" : $"扣{loss}血血线偏紧";
                return true;
            }
            if (tk.Contains("IMMEDIATELY") || title.Contains("立即"))
            {
                delta = 0.022;
                note = "满血瓦皮但塞1张[受伤]诅咒(血量低时优于扣血)";
                return true;
            }
            if (tk.Contains("IGNORE") || title.Contains("无视"))
            {
                delta = hasSozu ? 0.0 : 0.012;
                note = hasSozu ? "添水拿不到药水" : "稳拿1瓶随机药水";
                return true;
            }
        }

        return false;
    }

    private static bool ScoreSlipperyBridge(
        EventModel ev, EventOption opt, string title, string desc,
        RunState runState, Player player, List<CardModel> baseDeck, DeckEvalResult baseEval,
        int hp, int maxHp, double hpRatio, out double delta, out string note)
    {
        delta = 0.0;
        note = "";
        CardModel? targetCard = GetPropOrField<CardModel>(ev, "RandomCardToLose", "_randomCardToLose");
        int hpLoss = 0;
        try
        {
            if (ev.GetType().GetProperty("CurrentHpLoss", AnyInst)?.GetValue(ev) is int hl) hpLoss = hl;
        }
        catch { }
        if (hpLoss <= 0) hpLoss = Math.Max(1, ExtractInt(desc, @"失去\s*(\d+)\s*点生命", @"lose\s*(\d+)\s*hp"));
        if (targetCard == null && !string.IsNullOrWhiteSpace(desc))
        {
            targetCard = baseDeck.FirstOrDefault(c =>
            {
                var ct = PolicyLiveEncoder.SafeCardTitle(c);
                return !string.IsNullOrWhiteSpace(ct) && desc.Contains(ct, StringComparison.OrdinalIgnoreCase);
            });
        }

        string cardTitle = targetCard != null ? PolicyLiveEncoder.SafeCardTitle(targetCard) : "随机牌";
        string tk = (opt.TextKey ?? "").ToUpperInvariant();
        bool isOvercome = tk.Contains("OVERCOME") || title.Contains("跨越") || desc.Contains("将被移除");
        bool isHoldOn = tk.Contains("HOLD_ON") || title.Contains("撑") || desc.Contains("重新随机");
        if (!isOvercome && !isHoldOn) return false;

        double keepCardValue = 0.032;
        string cardKind = "实用牌";
        if (targetCard != null)
        {
            if (targetCard.Type == CardType.Curse) { keepCardValue = -0.055; cardKind = "诅咒废牌"; }
            else if (targetCard.Type == CardType.Status) { keepCardValue = -0.045; cardKind = "状态废牌"; }
            else if (targetCard.Rarity == CardRarity.Basic && !targetCard.IsUpgraded) { keepCardValue = -0.030; cardKind = "基础废牌"; }
            else if (targetCard.Rarity == CardRarity.Basic) { keepCardValue = 0.008; cardKind = "已升级基础牌"; }
            else
            {
                keepCardValue = targetCard.Rarity switch
                {
                    CardRarity.Rare => 0.055,
                    CardRarity.Uncommon => 0.038,
                    _ => 0.024,
                };
                if (targetCard.IsUpgraded) keepCardValue += 0.014;
                if (targetCard.Type == CardType.Power) keepCardValue += 0.012;
                if (targetCard.Enchantment != null) keepCardValue += 0.015;
                try
                {
                    var without = baseDeck.Where(c => !ReferenceEquals(c, targetCard)).ToList();
                    if (without.Count < baseDeck.Count)
                    {
                        var evW = InGameEvaluator.EvaluateDeck(runState, player, without);
                        keepCardValue += Math.Clamp((baseEval.ExpectedWinRate - evW.ExpectedWinRate) * 0.5, -0.010, 0.025);
                    }
                }
                catch { }
                cardKind = targetCard.Rarity == CardRarity.Rare ? "核心金卡"
                    : (targetCard.IsUpgraded || targetCard.Type == CardType.Power ? "主力强化牌" : "有效套牌");
            }
        }

        double hpAfter = hp - hpLoss;
        double hpCost = ((double)hpLoss / maxHp) * (hpRatio < 0.35 ? 0.16 : (hpRatio < 0.55 ? 0.09 : 0.045));
        if (hpAfter <= 10) hpCost += 0.065;
        else if (hpAfter <= 16) hpCost += 0.025;

        if (isOvercome)
        {
            delta = -keepCardValue;
            note = keepCardValue < -0.015 ? $"★正中下怀! 免费白删{cardKind}[{cardTitle}]"
                : (keepCardValue <= 0.010 ? $"删[{cardTitle}]损失可控" : $"痛失{cardKind}[{cardTitle}]! 血量够建议重随");
            return true;
        }
        if (keepCardValue < -0.015)
        {
            delta = -0.042 - hpCost;
            note = $"上方是{cardKind}[{cardTitle}], 别掉血直接删!";
        }
        else
        {
            delta = keepCardValue * 0.72 - hpCost;
            note = hpAfter <= 12 ? $"扣{hpLoss}血太危险(余{hpAfter:F0}血), 慎点" : $"★保[{cardTitle}], 花{hpLoss}血重随赌基础牌";
        }
        return true;
    }

    private static bool ScoreRelicTrader(
        EventModel ev, int optIndex, RunState runState, Player player, List<CardModel> baseDeck, DeckEvalResult baseEval,
        out double delta, out string note)
    {
        delta = 0.0;
        note = "";
        try
        {
            var ownedList = GetPropOrField<System.Collections.IList>(ev, "OwnedRelics", "_ownedRelics");
            var newList = GetPropOrField<System.Collections.IList>(ev, "NewRelics", "_newRelics");
            if (ownedList == null || newList == null || optIndex >= ownedList.Count || optIndex >= newList.Count)
                return false;

            if (ownedList[optIndex] is not RelicModel ownedR || newList[optIndex] is not RelicModel newR)
                return false;

            double loseVal = EstimateRelicLossCost(runState, player, baseDeck, baseEval, ownedR);
            double gainVal = EstimateRelicLossCost(runState, player, baseDeck, baseEval, newR);
            try
            {
                var evNew = InGameEvaluator.EvaluateDeck(runState, player, baseDeck, extraRelic: newR);
                gainVal += Math.Clamp((evNew.ExpectedWinRate - baseEval.ExpectedWinRate) * 0.4, -0.01, 0.02);
            }
            catch { }

            delta = gainVal - loseVal;
            string oName = AncientBlessingEvaluator.SafeLoc(ownedR.Title);
            string nName = AncientBlessingEvaluator.SafeLoc(newR.Title);
            if (IsWaxActive(ownedR))
                note = $"★血赚! 用快融化蜡质[{oName}]换永久[{nName}]!";
            else if (IsFakeRelic(ownedR))
                note = $"★血赚! 用山寨假货[{oName}]换真品[{nName}]!";
            else
                note = delta >= 0.008 ? $"净赚: 交[{oName}]换更强[{nName}]"
                    : (delta <= -0.012 ? $"⚠️血亏! 别交出核心[{oName}]" : $"平换 [{oName}]→[{nName}]");
            return true;
        }
        catch { return false; }
    }

    private static bool ScoreRanwid(
        EventModel ev, EventOption opt, string tk, string title, string desc,
        RunState runState, Player player, List<CardModel> baseDeck, DeckEvalResult baseEval, BossStrategyReport bossRep, int gold,
        out double delta, out string note)
    {
        delta = 0.0;
        note = "";
        if (tk.Contains("GOLD") || title.Contains("金币"))
        {
            int g = ExtractInt(desc, @"(\d+)\s*金币", @"(\d+)\s*gold");
            delta = 0.032 - g * 0.00010;
            note = $"花{g}G买1件随机遗物(划算)";
            return true;
        }
        if (tk.Contains("POTION") || title.Contains("药水"))
        {
            bool isBossPot = bossRep.HeldBossPotions.Any(bn => !string.IsNullOrEmpty(bn) && (title.Contains(bn, StringComparison.OrdinalIgnoreCase) || desc.Contains(bn, StringComparison.OrdinalIgnoreCase)));
            delta = isBossPot ? -0.008 : 0.036;
            note = isBossPot ? "⚠️将交出Boss关键留存药水, 优先交金币!" : "★用普通药水白换1件永久遗物血赚!";
            return true;
        }
        if (tk.Contains("RELIC") || title.Contains("遗物"))
        {
            RelicModel? offered = player.Relics?.FirstOrDefault(r =>
            {
                if (r == null) return false;
                string rt = AncientBlessingEvaluator.SafeLoc(r.Title);
                return !string.IsNullOrWhiteSpace(rt) && (title.Contains(rt, StringComparison.OrdinalIgnoreCase) || desc.Contains(rt, StringComparison.OrdinalIgnoreCase));
            });
            double loseCost = offered != null ? EstimateRelicLossCost(runState, player, baseDeck, baseEval, offered) : 0.030;
            delta = 0.058 - loseCost; // 2 random relics!
            if (offered != null && IsWaxActive(offered))
                note = $"★史诗血赚! 蜡质遗物换2件永久遗物!";
            else if (offered != null && IsFakeRelic(offered))
                note = $"★史诗血赚! 山寨假货换2件真遗物!";
            else
                note = loseCost >= 0.048 ? "⚠️交出的是核心遗物, 慎换2随机!" : "1换2件遗物期望大赚";
            return true;
        }
        return false;
    }

    private static bool ScoreTinkerTime(string tk, string title, DeckEvalResult baseEval, BossStrategyReport bossRep, out double delta, out string note)
    {
        delta = 0.0;
        note = "";
        double front = baseEval.Dimensions.GetValueOrDefault("frontload", 0.5);
        double def = baseEval.Dimensions.GetValueOrDefault("defense", 0.5);
        double scale = baseEval.Dimensions.GetValueOrDefault("scaling", 0.5);

        if (tk.Contains("ATTACK") || title == "武器") { delta = front < 0.55 ? 0.032 : 0.022; note = "缺输出优先造攻击(可配暴力多段)"; return true; }
        if (tk.Contains("SKILL") || title == "护具") { delta = def < 0.55 ? 0.032 : 0.024; note = "缺防优先造技能(可配充能/智慧)"; return true; }
        if (tk.Contains("POWER") || title == "装置") { delta = scale < 0.55 ? 0.034 : 0.024; note = "缺成长优先造能力(可配专长/好奇)"; return true; }

        if (tk.Contains("VIOLENCE") || title.Contains("暴力"))
        {
            bool vsSlippery = bossRep.BossId == "VANTOM_BOSS";
            delta = vsSlippery ? 0.055 : 0.034;
            note = vsSlippery ? "★额外命中2次=天克墨灵滑溜!" : "多段攻击极吃力量加成";
            return true;
        }
        if (tk.Contains("WISDOM") || title.Contains("智慧")) { delta = 0.038; note = "★过牌万能强词条"; return true; }
        if (tk.Contains("ENERGIZED") || title.Contains("充能")) { delta = 0.036; note = "★产费加速启动"; return true; }
        if (tk.Contains("EXPERTISE") || title.Contains("专长")) { delta = 0.040; note = "★攻防双成长(+力+敏)"; return true; }
        if (tk.Contains("SAPPING") || title.Contains("削弱")) { delta = 0.032; note = "同时给虚弱+易伤, 攻防一体"; return true; }
        if (tk.Contains("CHOKING") || title.Contains("扼杀")) { delta = 0.028; note = "高频出牌补伤强(怕沙漏/丝绒)"; return true; }
        if (tk.Contains("IMPROVEMENT") || title.Contains("精进")) { delta = 0.034; note = "每战结束免费升1牌, 前期滚雪球神技"; return true; }
        if (tk.Contains("CURIOUS") || title.Contains("好奇")) { delta = scale >= 0.45 ? 0.030 : 0.016; note = "能力牌减费(能力多时强)"; return true; }
        if (tk.Contains("CHAOS") || title.Contains("混沌")) { delta = 0.020; note = "随机0费牌, 稳定性略逊于抽牌/专长"; return true; }
        return false;
    }

    // ─── NRewardsScreen: ToyBox Wax FIFO Order + Grandmaster Claim Order + Potion Swap ───

    public static (DeckEvalResult BaseEval, string Header, List<(string Title, string Badge, string ColorHex, string Note)> Items) RateRewardsScreen(
        RunState runState,
        Player player,
        RewardsSet set)
    {
        var baseDeck = player.Deck?.Cards?.Where(c => c != null).ToList() ?? new List<CardModel>();
        var baseEval = InGameEvaluator.EvaluateDeck(runState, player, baseDeck);
        var bossRep = ActStrategyPlanner.AnalyzeBossStrategy(runState, player, baseEval);
        var items = new List<(string Title, string Badge, string ColorHex, string Note)>();

        var rewards = set.Rewards?.Where(r => r != null && !r.SuccessfullySelected).ToList() ?? new List<Reward>();
        if (rewards.Count == 0) return (baseEval, "战利品领取", items);

        // 1. Detect ToyBox Wax Relic multi-relic screen!
        var waxRelics = rewards
            .OfType<RelicReward>()
            .Where(rr => rr.Relic != null && IsWaxActive(rr.Relic))
            .ToList();

        if (waxRelics.Count >= 2)
        {
            // Sort FIFO: PickupOnly/UponPickup FIRST (0 loss when melted!), strongest persistent combat relic LAST (lives 12 combats!)
            var ordered = waxRelics
                .Select(rr =>
                {
                    var r = rr.Relic!;
                    bool pickupOnly = IsUponPickupRelic(r);
                    double keepVal = pickupOnly ? -1.0 : EstimateRelicLossCost(runState, player, baseDeck, baseEval, r);
                    return (Reward: rr, Relic: r, PickupOnly: pickupOnly, KeepVal: keepVal);
                })
                .OrderBy(x => x.KeepVal) // Lowest ongoing value FIRST (melts first!), highest LAST (melts last!)
                .ToList();

            for (int i = 0; i < ordered.Count; i++)
            {
                var x = ordered[i];
                string rName = AncientBlessingEvaluator.SafeLoc(x.Relic.Title);
                if (string.IsNullOrWhiteSpace(rName)) rName = x.Relic.Id.Entry;
                string badge = $"第{i + 1}个拿";
                string col = i == 0 ? "#FFD54F" : (i == ordered.Count - 1 ? "#36D7F7" : "#E2E8F0");
                string note = x.PickupOnly
                    ? "拾起即永久生效! 最先拿当融化炮灰(0损失)"
                    : (i == ordered.Count - 1 ? "★最强持久战力放最后拿(活最久带进Boss!)" : "按顺序领取, 先融弱后融强");
                items.Add(($"[蜡质] {rName}", badge, col, note));
            }
            return (baseEval, "玩具盒蜡质遗物 · 拿取顺序(最左先融!)", items);
        }

        // 2. Standard / Custom RewardsScreen: Grandmaster Claim Order!
        bool hasRelic = rewards.OfType<RelicReward>().Any();
        bool hasGold = rewards.OfType<GoldReward>().Any();
        bool hasCard = rewards.OfType<CardReward>().Any();
        var potRewards = rewards.OfType<PotionReward>().Where(pr => pr.Potion != null).ToList();

        if (hasRelic && (hasGold || hasCard || potRewards.Count > 0))
        {
            items.Add(("① 务必先拿遗物", "最高优先", "#FFD54F", "先触发礼帽/火龙果/三蛋/透镜/腰带等加成!"));
        }
        if (hasGold && !HasRelic(player, "ECTOPLASM"))
        {
            int totG = rewards.OfType<GoldReward>().Sum(g => g.Amount);
            items.Add(($"② 领取 {totG} 金币", "必拿", "#A5D6A7", HasRelic(player, "DRAGON_FRUIT") ? "触发火龙果+MaxHP!" : "在领完遗物后领取"));
        }

        // Potion swap / BeltBuckle / Sozu advice
        bool hasSozu = HasRelic(player, "SOZU");
        bool hasBeltBuckle = HasRelic(player, "BELT_BUCKLE");
        var heldPots = player.Potions?.Where(p => p != null).ToList() ?? new List<PotionModel>();
        int maxPots = Math.Max(2, player.MaxPotionCount);
        foreach (var pr in potRewards)
        {
            var pot = pr.Potion!;
            string pName = PolicyLiveEncoder.SafePotionTitle(pot);
            bool isBossKiller = ActStrategyPlanner.Rules.BossKillerPotions.ContainsKey(pot.Id.Entry.ToUpperInvariant());
            if (hasSozu)
            {
                items.Add(($"[药水] {pName}", "无法领取", "#78909C", "添水限制无法获得药水"));
            }
            else if (hasBeltBuckle && heldPots.Count == 0 && !isBossKiller)
            {
                items.Add(($"[药水] {pName}", "建议跳过", "#FFA726", "腰带扣空药水栏常驻敏捷, 非Boss神药别捡!"));
            }
            else if (heldPots.Count < maxPots)
            {
                items.Add(($"[药水] {pName}", isBossKiller ? "★Boss神药必拿" : "直接领取", isBossKiller ? "#FFD54F" : "#36D7F7",
                    isBossKiller ? "留到本幕Boss战翻盘!" : "有空药水栏位"));
            }
            else
            {
                // Belt full: compare against weakest held potion
                var weakest = heldPots.OrderBy(p => ActStrategyPlanner.Rules.BossKillerPotions.TryGetValue(p.Id.Entry.ToUpperInvariant(), out var r) ? r.Priority : 0.0).FirstOrDefault();
                string wName = weakest != null ? PolicyLiveEncoder.SafePotionTitle(weakest) : "旧药水";
                bool swapWorth = isBossKiller && (weakest == null || !ActStrategyPlanner.Rules.BossKillerPotions.ContainsKey(weakest.Id.Entry.ToUpperInvariant()));
                items.Add(($"[药水] {pName}", swapWorth ? "建议换药!" : "栏位已满", swapWorth ? "#FFD54F" : "#B0BEC5",
                    swapWorth ? $"丢掉[{wName}]换这瓶Boss关键药!" : $"栏满({heldPots.Count}/{maxPots}), 非必需可不换"));
            }
        }

        if (hasCard)
        {
            items.Add(("③ 最后点开选牌奖励", "进选牌评定", "#90CAF9",
                HasRelic(player, "PAELS_WING") ? "三张全差时记得献祭给佩尔之翼!" : "点开后自动弹出 v4.10 抓牌评分"));
        }

        return (baseEval, "战利品大师领取顺序", items);
    }

    // ─── NChooseARelicSelection (3-Pick-1 Relic Screen) ───

    public static (DeckEvalResult BaseEval, List<(string Title, string Badge, string ColorHex, string Note)> Items) RateRelicChoices(
        RunState runState,
        Player player,
        IReadOnlyList<RelicModel> relics,
        RatingFormatter formatter)
    {
        var baseDeck = player.Deck?.Cards?.Where(c => c != null).ToList() ?? new List<CardModel>();
        var baseEval = InGameEvaluator.EvaluateDeck(runState, player, baseDeck);
        var bossRep = ActStrategyPlanner.AnalyzeBossStrategy(runState, player, baseEval);
        var scored = new List<(string Title, double Score, string Badge, string ColorHex, string Note)>();

        foreach (var r in relics.Where(x => x != null))
        {
            string rName = AncientBlessingEvaluator.SafeLoc(r.Title);
            if (string.IsNullOrWhiteSpace(rName)) rName = r.Id.Entry;
            double score = EstimateRelicLossCost(runState, player, baseDeck, baseEval, r);
            string note = r.Rarity.ToString();

            try
            {
                var evR = InGameEvaluator.EvaluateDeck(runState, player, baseDeck, extraRelic: r);
                score += Math.Clamp((evR.ExpectedWinRate - baseEval.ExpectedWinRate) * 0.6, -0.015, 0.030);
            }
            catch { }

            if (AncientBlessingEvaluator.Rules.Relics.TryGetValue(r.Id.Entry.ToUpperInvariant(), out var aRule))
            {
                score = 0.55 * aRule.BaseScore + 0.45 * score;
                if (!string.IsNullOrWhiteSpace(aRule.Comment)) note = aRule.Comment;
            }
            var (bAdj, bNote) = ActStrategyPlanner.EvaluateAncientBossSynergy(r.Id.Entry.ToUpperInvariant(), bossRep);
            score += bAdj;
            if (!string.IsNullOrWhiteSpace(bNote)) note = bNote;

            var tier = formatter.Classify(score);
            scored.Add((rName, score, formatter.FormatBadge(score), tier.ColorHex, note));
        }

        var top = scored.OrderByDescending(x => x.Score).Select(x => (x.Title, x.Badge, x.ColorHex, x.Note)).ToList();
        return (baseEval, top);
    }

    // ─── NFakeMerchant (商人？？？) Custom Screen Advice ───

    public static (DeckEvalResult BaseEval, string Header, List<(string Title, string Badge, string ColorHex, string Note)> Items) BuildFakeMerchantAdvice(
        RunState runState,
        Player player,
        MerchantInventory? inv)
    {
        var baseDeck = player.Deck?.Cards?.Where(c => c != null).ToList() ?? new List<CardModel>();
        var baseEval = InGameEvaluator.EvaluateDeck(runState, player, baseDeck);
        var items = new List<(string Title, string Badge, string ColorHex, string Note)>();

        if (HasPotion(player, "FOUL_POTION"))
        {
            items.Add(("★ 投掷[污浊药水]砸假商人!", "隐藏战!", "#FFD54F", "触发隐藏战斗, 击杀必爆强力真遗物!"));
        }
        items.Add(("🚫 严禁买[异蛇之眼？？？/地毯？？？]", "纯陷阱!", "#FF4D4F", "假异蛇只给混乱没有+2抽! 假地毯0效果!"));
        if (inv != null)
        {
            foreach (var r in inv.RelicEntries)
            {
                if (!r.IsStocked || r.Model == null || r.Cost > player.Gold) continue;
                string e = r.Model.Id.Entry.ToUpperInvariant();
                if (e is "FAKE_SNECKO_EYE" or "FAKE_MERCHANTS_RUG") continue;
                string rn = AncientBlessingEvaluator.SafeLoc(r.Model.Title);
                items.Add(($"[山寨] {rn} ({r.Cost}G)", "低价缩水版", "#90CAF9", "缺血/缺格挡且便宜时可酌情补强"));
            }
        }
        return (baseEval, "商人？？？ · 防坑与隐藏战提示", items);
    }

    // ─── Internal Helpers ───

    private static T? GetPropOrField<T>(object obj, string propName, string fieldName) where T : class
    {
        try
        {
            var t = obj.GetType();
            if (t.GetProperty(propName, AnyInst)?.GetValue(obj) is T pv) return pv;
            if (t.GetField(fieldName, AnyInst)?.GetValue(obj) is T fv) return fv;
        }
        catch { }
        return null;
    }

    private static int ExtractInt(string text, params string[] patterns)
    {
        foreach (var pat in patterns)
        {
            var m = Regex.Match(text, pat, RegexOptions.IgnoreCase);
            if (m.Success && int.TryParse(m.Groups[1].Value, out int v)) return v;
        }
        return 0;
    }
}
