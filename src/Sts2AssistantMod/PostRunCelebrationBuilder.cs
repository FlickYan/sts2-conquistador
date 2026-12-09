using MegaCrit.Sts2.Core.Entities.Cards;
using MegaCrit.Sts2.Core.Entities.Players;
using MegaCrit.Sts2.Core.Localization;
using MegaCrit.Sts2.Core.Map;
using MegaCrit.Sts2.Core.Models;
using MegaCrit.Sts2.Core.Models.Badges;
using MegaCrit.Sts2.Core.Models.Events;
using MegaCrit.Sts2.Core.Rooms;
using MegaCrit.Sts2.Core.Runs;

namespace Sts2AssistantMod;

public sealed record EarnedBadgeSummary(
    string Id,
    string Title,
    BadgeRarity Rarity,
    string Quip);

public sealed record PostRunSummary(
    bool Victory,
    bool IsArchitectRoom,
    int Ascension,
    GameMode GameMode,
    string CharacterName,
    int Score,
    int FloorsClimbed,
    int ElitesKilled,
    int BossesSlain,
    int UnknownsVisited,
    int TotalTurns,
    int DamageTaken,
    int HpHealed,
    int GoldGained,
    int GoldSpent,
    int FinalGold,
    int FinalHp,
    int FinalMaxHp,
    int DeckSize,
    int UpgradedCount,
    int CurseCount,
    int RelicCount,
    int CardsRemoved,
    int PotionsUsed,
    int RunTimeSeconds,
    int AiTotalDecisions,
    int AiFollowedDecisions,
    int AiCardTotal,
    int AiCardFollowed,
    int AiEventTotal,
    int AiEventFollowed,
    int AiRestTotal,
    int AiRestFollowed,
    int AiMapTotal,
    int AiMapFollowed,
    List<EarnedBadgeSummary> Badges,
    List<string> CelebrationLines);

/// <summary>
/// Tracks per-run alignment between AI top recommendations and the player's actual choices
/// across card rewards, events, rest sites, and map route selection.
/// </summary>
public static class RunDecisionTracker
{
    public static int TotalDecisions { get; private set; }
    public static int FollowedDecisions { get; private set; }

    public static int CardTotal { get; private set; }
    public static int CardFollowed { get; private set; }
    public static int EventTotal { get; private set; }
    public static int EventFollowed { get; private set; }
    public static int RestTotal { get; private set; }
    public static int RestFollowed { get; private set; }
    public static int MapTotal { get; private set; }
    public static int MapFollowed { get; private set; }

    private static bool _hasPendingCard;
    private static bool _pendingCardPreferSkip;
    private static HashSet<string> _pendingCardTopIds = new(StringComparer.OrdinalIgnoreCase);

    private static bool _hasPendingEvent;
    private static string _pendingEventId = "";
    private static HashSet<string> _pendingEventTopTitles = new(StringComparer.OrdinalIgnoreCase);

    private static bool _hasPendingRest;
    private static bool _pendingRestPreferHeal;

    private static bool _hasPendingMap;
    private static HashSet<string> _pendingMapTopCoords = new(StringComparer.OrdinalIgnoreCase);

    public static void Reset()
    {
        TotalDecisions = 0;
        FollowedDecisions = 0;
        CardTotal = 0;
        CardFollowed = 0;
        EventTotal = 0;
        EventFollowed = 0;
        RestTotal = 0;
        RestFollowed = 0;
        MapTotal = 0;
        MapFollowed = 0;

        _hasPendingCard = false;
        _pendingCardPreferSkip = false;
        _pendingCardTopIds.Clear();

        _hasPendingEvent = false;
        _pendingEventId = "";
        _pendingEventTopTitles.Clear();

        _hasPendingRest = false;
        _pendingRestPreferHeal = false;

        _hasPendingMap = false;
        _pendingMapTopCoords.Clear();
    }

    public static void SetPendingCardReward(List<CardOptionRating> ratings, bool canSkip)
    {
        if (ratings == null || ratings.Count == 0)
        {
            _hasPendingCard = false;
            return;
        }
        var ordered = ratings.OrderByDescending(r => r.DeltaWinRate).ToList();
        double bestDelta = ordered[0].DeltaWinRate;
        _pendingCardTopIds = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
        // If best card delta <= 0 and skipping is allowed, AI prefers Skip (or near-tie card within 0.4%)
        _pendingCardPreferSkip = canSkip && bestDelta <= 0.0005;
        if (!_pendingCardPreferSkip)
        {
            foreach (var r in ordered)
            {
                if (bestDelta - r.DeltaWinRate <= 0.005)
                    _pendingCardTopIds.Add(r.CardId);
            }
        }
        else
        {
            foreach (var r in ordered)
            {
                if (r.DeltaWinRate >= -0.004)
                    _pendingCardTopIds.Add(r.CardId);
            }
        }
        _hasPendingCard = true;
    }

    public static void RecordCardChoice(string? pickedCardId, bool skipped)
    {
        if (!_hasPendingCard) return;
        _hasPendingCard = false;

        bool followed = skipped
            ? _pendingCardPreferSkip
            : (!string.IsNullOrEmpty(pickedCardId) && _pendingCardTopIds.Contains(pickedCardId));

        CardTotal++;
        TotalDecisions++;
        if (followed)
        {
            CardFollowed++;
            FollowedDecisions++;
        }
    }

    public static void SetPendingEvent(string eventId, List<EventOptionRecommendation> options)
    {
        var unlocked = options?.Where(o => !o.IsLocked).ToList();
        if (string.IsNullOrEmpty(eventId) || unlocked == null || unlocked.Count < 2)
        {
            _hasPendingEvent = false;
            return;
        }
        double bestShare = unlocked[0].SharePercent;
        _pendingEventId = eventId;
        _pendingEventTopTitles = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
        foreach (var o in unlocked)
        {
            if (bestShare - o.SharePercent <= 6.0 || _pendingEventTopTitles.Count == 0)
                _pendingEventTopTitles.Add(o.Title.Trim());
        }
        _hasPendingEvent = true;
    }

    public static void RecordEventChoice(string eventId, string chosenTitle)
    {
        if (!_hasPendingEvent) return;
        if (!string.Equals(_pendingEventId, eventId, StringComparison.OrdinalIgnoreCase))
        {
            _hasPendingEvent = false;
            return;
        }
        _hasPendingEvent = false;

        bool followed = !string.IsNullOrWhiteSpace(chosenTitle) && _pendingEventTopTitles.Contains(chosenTitle.Trim());
        EventTotal++;
        TotalDecisions++;
        if (followed)
        {
            EventFollowed++;
            FollowedDecisions++;
        }
    }

    public static void SetPendingRestSite(bool preferRest)
    {
        _pendingRestPreferHeal = preferRest;
        _hasPendingRest = true;
    }

    public static void RecordRestSiteChoice(string? optionId, string? optionTypeName)
    {
        if (!_hasPendingRest) return;
        _hasPendingRest = false;

        string idUpper = (optionId ?? "").ToUpperInvariant();
        string typeUpper = (optionTypeName ?? "").ToUpperInvariant();
        bool choseHeal = idUpper.Contains("HEAL") || idUpper.Contains("REST") || typeUpper.Contains("HEAL");
        bool choseSmith = idUpper.Contains("SMITH") || idUpper.Contains("UPGRADE") || typeUpper.Contains("SMITH");
        // Only count standard Heal vs Smith decisions (don't penalize relic-granted Dig/Cook/Lift/Recall)
        if (!choseHeal && !choseSmith) return;

        bool followed = _pendingRestPreferHeal ? choseHeal : choseSmith;
        RestTotal++;
        TotalDecisions++;
        if (followed)
        {
            RestFollowed++;
            FollowedDecisions++;
        }
    }

    public static void SetPendingMapBranches(List<PlannedRouteBranch> branches)
    {
        if (branches == null || branches.Count < 2)
        {
            _hasPendingMap = false;
            return;
        }
        double bestScore = branches[0].TotalScore;
        _pendingMapTopCoords = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
        foreach (var b in branches)
        {
            if (bestScore - b.TotalScore <= 0.35 || _pendingMapTopCoords.Count == 0)
                _pendingMapTopCoords.Add(b.CoordText);
        }
        _hasPendingMap = true;
    }

    public static void RecordMapChoice(MapCoord coord)
    {
        if (!_hasPendingMap) return;
        _hasPendingMap = false;

        string coordText = $"({coord.col},{coord.row})";
        bool followed = _pendingMapTopCoords.Contains(coordText);
        MapTotal++;
        TotalDecisions++;
        if (followed)
        {
            MapFollowed++;
            FollowedDecisions++;
        }
    }
}

/// <summary>
/// Builds rich post-run statistics, reads native STS2 Badges via ScoreUtility.GetBadges,
/// and selects celebratory & badge-reactive witty commentary for TheArchitect victory room
/// and the GameOver screen.
/// </summary>
public static class PostRunCelebrationBuilder
{
    public static bool IsArchitectEvent(EventModel? ev)
    {
        if (ev == null) return false;
        if (ev is TheArchitect) return true;
        try
        {
            return string.Equals(ev.Id?.Entry, "THE_ARCHITECT", StringComparison.OrdinalIgnoreCase);
        }
        catch
        {
            return false;
        }
    }

    public static PostRunSummary Build(RunState runState, Player player, bool victory, bool isArchitectRoom)
    {
        int score = 0;
        try { score = ScoreUtility.CalculateScore(runState, victory); } catch { }

        int elitesKilled = 0;
        int bossesSlain = 0;
        int floorsClimbed = 0;
        int unknownsVisited = 0;
        int totalTurns = 0;
        int damageTaken = 0;
        int hpHealed = 0;
        int goldGained = 0;
        int goldSpent = 0;
        int cardsRemoved = 0;
        int potionsUsed = 0;

        try
        {
            var history = runState.MapPointHistory;
            if (history != null)
            {
                try { elitesKilled = ScoreUtility.GetElitesKilledCount(history); } catch { }
                try { bossesSlain = ScoreUtility.GetBossesSlainCount(history, victory); } catch { }

                foreach (var actList in history)
                {
                    if (actList == null) continue;
                    foreach (var entry in actList)
                    {
                        if (entry == null) continue;
                        floorsClimbed++;
                        if (entry.MapPointType == MapPointType.Unknown)
                            unknownsVisited++;

                        if (entry.Rooms != null)
                        {
                            foreach (var r in entry.Rooms)
                            {
                                if (r != null && r.TurnsTaken > 0)
                                    totalTurns += r.TurnsTaken;
                            }
                        }

                        var ps = entry.GetEntry(player.NetId);
                        if (ps != null)
                        {
                            damageTaken += Math.Max(0, ps.DamageTaken);
                            hpHealed += Math.Max(0, ps.HpHealed);
                            goldGained += Math.Max(0, ps.GoldGained);
                            goldSpent += Math.Max(0, ps.GoldSpent);
                            cardsRemoved += ps.CardsRemoved?.Count ?? 0;
                            potionsUsed += ps.PotionUsed?.Count ?? 0;
                        }
                    }
                }
            }
        }
        catch { }

        if (floorsClimbed <= 0)
            floorsClimbed = Math.Max(1, runState.TotalFloor);

        var deckCards = player.Deck?.Cards?.Where(c => c != null).ToList() ?? new();
        int deckSize = deckCards.Count;
        int upgradedCount = deckCards.Count(c => c.IsUpgraded);
        int curseCount = deckCards.Count(c => c.Type == CardType.Curse);
        int relicCount = player.Relics?.Count(r => r != null) ?? 0;
        int finalHp = player.Creature?.CurrentHp ?? 0;
        int finalMaxHp = player.Creature?.MaxHp ?? 0;
        int finalGold = player.Gold;

        string charName = "挑战者";
        try
        {
            string t = AncientBlessingEvaluator.SafeLoc(player.Character?.Title);
            if (!string.IsNullOrWhiteSpace(t)) charName = t;
        }
        catch { }

        int runTimeSec = 0;
        try
        {
            long rt = RunManager.Instance?.RunTime ?? 0;
            // Guard in case RunTime is ms vs seconds
            runTimeSec = rt > 86400 ? (int)(rt / 1000) : (int)Math.Max(0, rt);
        }
        catch { }

        var badges = CollectNativeBadges(runState, player, victory);

        int aiTotal = RunDecisionTracker.TotalDecisions;
        int aiFollowed = RunDecisionTracker.FollowedDecisions;

        var lines = BuildCelebrationLines(
            victory: victory,
            isArchitectRoom: isArchitectRoom,
            ascension: runState.AscensionLevel,
            gameMode: runState.GameMode,
            aiTotal: aiTotal,
            aiFollowed: aiFollowed,
            badges: badges,
            finalHp: finalHp,
            finalMaxHp: finalMaxHp,
            damageTaken: damageTaken,
            deckSize: deckSize,
            curseCount: curseCount);

        return new PostRunSummary(
            Victory: victory,
            IsArchitectRoom: isArchitectRoom,
            Ascension: runState.AscensionLevel,
            GameMode: runState.GameMode,
            CharacterName: charName,
            Score: score,
            FloorsClimbed: floorsClimbed,
            ElitesKilled: elitesKilled,
            BossesSlain: bossesSlain,
            UnknownsVisited: unknownsVisited,
            TotalTurns: totalTurns,
            DamageTaken: damageTaken,
            HpHealed: hpHealed,
            GoldGained: goldGained,
            GoldSpent: goldSpent,
            FinalGold: finalGold,
            FinalHp: finalHp,
            FinalMaxHp: finalMaxHp,
            DeckSize: deckSize,
            UpgradedCount: upgradedCount,
            CurseCount: curseCount,
            RelicCount: relicCount,
            CardsRemoved: cardsRemoved,
            PotionsUsed: potionsUsed,
            RunTimeSeconds: runTimeSec,
            AiTotalDecisions: aiTotal,
            AiFollowedDecisions: aiFollowed,
            AiCardTotal: RunDecisionTracker.CardTotal,
            AiCardFollowed: RunDecisionTracker.CardFollowed,
            AiEventTotal: RunDecisionTracker.EventTotal,
            AiEventFollowed: RunDecisionTracker.EventFollowed,
            AiRestTotal: RunDecisionTracker.RestTotal,
            AiRestFollowed: RunDecisionTracker.RestFollowed,
            AiMapTotal: RunDecisionTracker.MapTotal,
            AiMapFollowed: RunDecisionTracker.MapFollowed,
            Badges: badges,
            CelebrationLines: lines);
    }

    private static List<EarnedBadgeSummary> CollectNativeBadges(RunState runState, Player player, bool victory)
    {
        var list = new List<EarnedBadgeSummary>();
        try
        {
            var save = RunManager.Instance?.ToSave(null);
            if (save != null)
            {
                var nativeBadges = ScoreUtility.GetBadges(save, player.NetId, victory);
                if (nativeBadges != null)
                {
                    foreach (var b in nativeBadges)
                    {
                        if (b == null || string.IsNullOrWhiteSpace(b.Id)) continue;
                        string id = b.Id.ToUpperInvariant();
                        string title = ResolveBadgeTitle(id, b.Rarity);
                        string quip = GetBadgeQuip(id, b.Rarity);
                        list.Add(new EarnedBadgeSummary(id, title, b.Rarity, quip));
                    }
                }
            }
        }
        catch { }

        // Sort rarest / most prestigious badges first: Gold > Single-tier special > Silver > Bronze
        return list
            .OrderByDescending(b => b.Rarity switch
            {
                BadgeRarity.Gold => 4,
                BadgeRarity.None => 3,
                BadgeRarity.Silver => 2,
                BadgeRarity.Bronze => 1,
                _ => 0,
            })
            .ToList();
    }

    private static string ResolveBadgeTitle(string id, BadgeRarity rarity)
    {
        try
        {
            string key = rarity switch
            {
                BadgeRarity.Bronze => $"{id}.bronzeTitle",
                BadgeRarity.Silver => $"{id}.silverTitle",
                BadgeRarity.Gold => $"{id}.goldTitle",
                _ => $"{id}.title",
            };
            if (LocString.Exists("badges", key))
            {
                string loc = new LocString("badges", key).GetFormattedText();
                if (!string.IsNullOrWhiteSpace(loc)) return loc.Trim();
            }
        }
        catch { }

        return (id, rarity) switch
        {
            ("BIG_DECK", BadgeRarity.Gold) => "怪物牌组",
            ("BIG_DECK", BadgeRarity.Silver) => "巨大牌组",
            ("BIG_DECK", _) => "大牌组",
            ("TINY_DECK", BadgeRarity.Gold) => "微型牌组",
            ("TINY_DECK", BadgeRarity.Silver) => "袖珍牌组",
            ("TINY_DECK", _) => "小牌组",
            ("ELITE", BadgeRarity.Gold) => "精英屠夫",
            ("ELITE", BadgeRarity.Silver) => "精英杀手",
            ("ELITE", _) => "精英猎手",
            ("PERFECT", BadgeRarity.Gold) => "全面完胜",
            ("PERFECT", BadgeRarity.Silver) => "更加完胜",
            ("PERFECT", _) => "完胜",
            ("SPEEDY", BadgeRarity.Gold) => "光速",
            ("SPEEDY", BadgeRarity.Silver) => "疾速",
            ("SPEEDY", _) => "高速",
            ("GLUTTON", BadgeRarity.Gold) => "饕餮",
            ("GLUTTON", BadgeRarity.Silver) => "吃撑",
            ("GLUTTON", _) => "吃饱",
            ("MONEY_MONEY", BadgeRarity.Gold) => "真的好喜欢钱啊",
            ("MONEY_MONEY", BadgeRarity.Silver) => "下钱雨啦",
            ("MONEY_MONEY", _) => "好多好多钱",
            ("HEALER", BadgeRarity.Gold) => "医生",
            ("HEALER", BadgeRarity.Silver) => "治疗师",
            ("HEALER", _) => "治愈者",
            ("CCCCOMBO", _) => "连连连连段攻击",
            ("CURSES", _) => "诅咒局！",
            ("DAMAGE_LEADER", _) => "伤害第一",
            ("DEBUFFER", _) => "弱化专家",
            ("DOUBLE_SNECKO", _) => "二蛇之眼",
            ("FAMISHED", _) => "饥肠辘辘",
            ("FAVORITE_CARD", _) => "最爱好牌",
            ("HIGHLANDER", _) => "宇宙",
            ("HONED", _) => "熟能生巧",
            ("ILIKESHINY", _) => "我爱亮闪闪",
            ("KACHING", _) => "感谢惠顾！",
            ("MYSTERY_MACHINE", _) => "寻谜问道",
            ("RESTFUL", _) => "休养生息",
            ("RESTLESS", _) => "战斗不息",
            ("TABLET", _) => "真理石板",
            ("TEAM_PLAYER", _) => "团队型选手",
            ("WHOMPER", _) => "势大力沉",
            _ => id,
        };
    }

    private static string GetBadgeQuip(string id, BadgeRarity rarity) => (id, rarity) switch
    {
        ("BIG_DECK", BadgeRarity.Gold) => "100张牌也能通关？你这不是牌组，这是新华字典！",
        ("BIG_DECK", _) => "牌库越厚，发牌员越拿你没办法，厚牌大胜利！",
        ("TINY_DECK", BadgeRarity.Gold) => "5张牌极简美学！每回合都在演精密瑞士钟表！",
        ("TINY_DECK", _) => "极简精炼党大胜利，多一张废牌都算污染牌库！",
        ("ELITE", BadgeRarity.Gold) => "一路屠了9个以上精英，尖塔精英见你都想绕道走！",
        ("ELITE", BadgeRarity.Silver) => "见精英就冲，遗物雪球滚得停不下来！",
        ("ELITE", _) => "手刃多名精英，稳步拉开战力差距！",
        ("PERFECT", BadgeRarity.Gold) => "三个Boss一滴血没掉？！建议直接把尖塔房产证过户给你！",
        ("PERFECT", BadgeRarity.Silver) => "双Boss无伤拿捏，对面的攻击全被你当空气！",
        ("PERFECT", _) => "无伤拿捏Boss，这局Boss连你衣角都没摸到！",
        ("RESTLESS", _) => "一次火堆都没睡过，铁人三项都没你能打！",
        ("RESTFUL", _) => "逢火必睡养生大师！只要血条够健康，熬也能熬死Boss！",
        ("SPEEDY", BadgeRarity.Gold) => "30分钟内光速通关！出牌速度差点把AI算力甩飞！",
        ("SPEEDY", _) => "行云流水速通局，这出牌节奏打得太丝滑了！",
        ("CURSES", _) => "揣着5张以上诅咒照样赢，高塔诅咒师直呼内行！",
        ("HIGHLANDER", _) => "宇宙牌组通关！每一张牌都是独一无二的限定款！",
        ("HONED", _) => "同款真爱卡凑齐5张以上，一招鲜吃遍整座尖塔！",
        ("ILIKESHINY", _) => "25件以上遗物挂满一整排，光靠反光就能闪瞎Boss！",
        ("KACHING", _) => "商店怒花1000+金币，商人连夜把你评为尖塔黑卡VIP！",
        ("MONEY_MONEY", BadgeRarity.Gold) => "通关手里还攥着600+金币，你是来爬塔还是来查账的？",
        ("MONEY_MONEY", _) => "荷包鼓鼓通关，尖塔财神爷非你莫属！",
        ("MYSTERY_MACHINE", _) => "踩了15个以上问号房还活着赢了，高塔头号赌神！",
        ("WHOMPER", _) => "单次攻击破百伤害！一刀下去Boss血条直接蒸发！",
        ("CCCCOMBO", _) => "单回合狂甩20张牌！对面看你演连段都看困了！",
        ("FAVORITE_CARD", _) => "同一张真爱卡打了100多次，牌面都被盘出包浆了！",
        ("GLUTTON", BadgeRarity.Gold) => "血上限狂涨50+，站着让Boss刮痧都刮不死你！",
        ("GLUTTON", _) => "大胃王稳健发育，血厚就是硬道理！",
        ("FAMISHED", _) => "不到一半初始血上限都能通关，刀尖跳舞的极致艺术！",
        ("TABLET", _) => "1点最大生命值通关？！请受AI一拜，真正的钢丝战神！",
        ("DOUBLE_SNECKO", _) => "真假异蛇之眼齐聚一身！混沌之神保佑你每手全0费！",
        ("DAMAGE_LEADER", _) => "联机全场伤害第一，队友躺好我来C！",
        ("DEBUFFER", _) => "负面状态拉满，Boss头上状态栏都快塞不下了！",
        ("HEALER", _) => "队伍御用神医，有你在队友安全感拉满！",
        ("TEAM_PLAYER", _) => "团队默契拉满，尖塔最佳开黑搭子！",
        _ => "解锁稀有限定徽章，这把打得漂亮！",
    };

    private static List<string> BuildCelebrationLines(
        bool victory,
        bool isArchitectRoom,
        int ascension,
        GameMode gameMode,
        int aiTotal,
        int aiFollowed,
        List<EarnedBadgeSummary> badges,
        int finalHp,
        int finalMaxHp,
        int damageTaken,
        int deckSize,
        int curseCount)
    {
        var lines = new List<string>();
        double followRate = aiTotal > 0 ? (double)aiFollowed / aiTotal : 1.0;

        if (victory)
        {
            if (isArchitectRoom)
            {
                lines.Add("第四层怎么还不开，建筑师小弟我的鞋底痒了可以帮我擦一下吗？");
            }

            if (aiTotal >= 4 && followRate < 0.30)
            {
                lines.Add("这牌这么打还是赢了，千万要永远玩基米局！");
            }

            if (gameMode == GameMode.Dread)
            {
                lines.Add("连恐惧模式都被你踩在脚下了，尖塔天花板非你莫属！");
            }
            else if (ascension >= 10 || !isArchitectRoom)
            {
                lines.Add("这把又拿下了，你已经是尖塔大师了，可以去恐惧模式磨练一下了！");
            }
            else if (lines.Count < 2)
            {
                lines.Add("这把又拿下了，你已经是尖塔大师了，可以去恐惧模式磨练一下了！");
            }

            // Add 1 extra spicy run-condition quip if not already crowded
            if (lines.Count < 3)
            {
                if (finalHp > 0 && finalHp <= 5)
                    lines.Add($"仅剩 {finalHp} 滴血丝血反杀！心脏骤停但赢了就是帅！");
                else if (aiTotal >= 6 && followRate >= 0.85)
                    lines.Add($"与AI默契度高达 {followRate * 100.0:F0}%，人机合一教科书级通关！");
                else if (damageTaken == 0)
                    lines.Add("全局零承伤通关？！建议直接申请吉尼斯尖塔纪录！");
                else if (badges.Count == 0)
                    lines.Add("朴实无华就是最强的招式，稳扎稳打拿下全场！");
            }
        }
        else
        {
            if (aiTotal >= 5 && followRate < 0.30)
                lines.Add($"这把跟AI分歧有点大（一致率 {followRate * 100.0:F0}%），下把咱俩再磨合磨合！");
            else if (ascension >= 10)
                lines.Add("A10本就凶险万分，这一把的经验已经记下了，下把杀回来！");
            else
                lines.Add("高塔从不轻易低头，复盘一下关键节点，下把必穿！");
        }

        return lines;
    }
}
