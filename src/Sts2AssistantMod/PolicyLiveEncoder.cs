using MegaCrit.Sts2.Core.Combat;
using MegaCrit.Sts2.Core.Entities.Cards;
using MegaCrit.Sts2.Core.Entities.Creatures;
using MegaCrit.Sts2.Core.Entities.Merchant;
using MegaCrit.Sts2.Core.Entities.Players;
using MegaCrit.Sts2.Core.Entities.Potions;
using MegaCrit.Sts2.Core.Entities.Relics;
using MegaCrit.Sts2.Core.Events;
using MegaCrit.Sts2.Core.Map;
using MegaCrit.Sts2.Core.Models;
using MegaCrit.Sts2.Core.MonsterMoves.Intents;
using MegaCrit.Sts2.Core.Runs;

namespace Sts2AssistantMod;

/// <summary>
/// Read-only, zero-mutation live STS2 state -> V4ObsInput encoder aligned 1:1 with
/// python/sts2_ai/entity_obs.py & python/sts2_ai/ancient_features.py (including v5 g_v5 & act_v5).
/// Never mutates live CardModel previews, never peeks RNG or draw-pile order (strict No-SL).
/// </summary>
public static class PolicyLiveEncoder
{
    private const int MaxCards = 56;
    private const int MaxEnemies = 5;
    private const int MaxPlayerPowers = 12;
    private const int MaxRelics = 24;
    private const int MaxPotions = 5;

    private static readonly HashSet<string> UnblockableCurses = new(StringComparer.OrdinalIgnoreCase)
    {
        "CARD.BECKON", "CARD.BAD_LUCK", "CARD.REGRET", "BECKON", "BAD_LUCK", "REGRET"
    };

    private static readonly HashSet<string> EternalCurses = new(StringComparer.OrdinalIgnoreCase)
    {
        "CARD.ASCENDERS_BANE", "CARD.CURSE_OF_THE_BELL", "CARD.BAD_LUCK",
        "CARD.CLUMSY", "CARD.ENTHRALLING", "CARD.GREED",
        "ASCENDERS_BANE", "CURSE_OF_THE_BELL", "BAD_LUCK"
    };

    private static readonly HashSet<string> EotDmgStatuses = new(StringComparer.OrdinalIgnoreCase)
    {
        "CARD.BURN", "CARD.DECAY", "CARD.WITHER", "CARD.INFECTION", "CARD.TOXIC",
        "BURN", "DECAY", "WITHER", "INFECTION", "TOXIC"
    };

    private sealed class V5MacroInfo
    {
        public float Act;
        public int DeckLen;
        public float Hp;
        public float MaxHp;
        public float HpRatio;
        public float Gold;
        public int NBasic;
        public float BasicRatio;
        public int NCurseStatus;
        public float DeckBloat;
        public int NUnupPowerRare;
        public int NUnupNonbasic;
        public int NUnupDraw;
        public int NPowers;
        public int NDraw;
        public float IsPreBoss;
        public float RemElites;
        public float RemRests;
        public float HasPantograph;
        public float HasMiniTent;
        public float HasActiveMawBank;
        public float HasPaelsWing;
        public float HasRegalPillow;
        public float HasShopDiscount;
        public float SleepSyn;
        public float CandleLowCharge;
    }

    private static readonly string[] DecisionTypes =
    {
        "combat_play", "card_reward", "map_select", "rest_site", "shop",
        "event_choice", "card_select", "reward_screen", "other"
    };

    private static readonly string[] RoomTypes =
    {
        "Monster", "Elite", "Boss", "Shop", "RestSite", "Event"
    };

    private static readonly string[] MapNodeTypes =
    {
        "Monster", "Elite", "RestSite", "Shop", "Treasure", "Unknown", "Boss"
    };

    private static readonly Dictionary<string, string[]> MultiUnitBosses = new(StringComparer.OrdinalIgnoreCase)
    {
        ["THE_KIN_BOSS"] = new[] { "MONSTER.KIN_PRIEST", "MONSTER.KIN_FOLLOWER" },
        ["KAISER_CRAB_BOSS"] = new[] { "MONSTER.CRUSHER", "MONSTER.ROCKET" },
    };

    // ─── Public Scene Builders ───

    public static V4ObsInput BuildMacroEvalObs(
        EntityPolicyEngine engine,
        RunState runState,
        Player player,
        IReadOnlyList<CardModel> deck,
        int goldDelta = 0,
        int hpDelta = 0,
        int maxHpDelta = 0,
        RelicModel? extraRelic = null)
    {
        var obs = BuildBaseState(
            engine, runState, player, decision: "map_select", inCombat: false,
            out _, deckOverride: deck, goldDelta: goldDelta, hpDelta: hpDelta, maxHpDelta: maxHpDelta,
            extraRelic: extraRelic, removalCost: 0);
        return obs;
    }

    public static V4ObsInput BuildCombatObs(EntityPolicyEngine engine, RunState runState, Player player)
    {
        var obs = BuildBaseState(engine, runState, player, decision: "combat_play", inCombat: true, out _);
        var pcs = player.PlayerCombatState;
        var combatState = CombatManager.Instance.DebugOnlyGetState();
        if (pcs == null || combatState == null) return obs;

        int energy = pcs.Energy;
        int hp = player.Creature?.CurrentHp ?? 50;
        float pBlk = player.Creature?.Block ?? 0;
        var hand = pcs.Hand?.Cards?.Where(c => c != null).ToList() ?? new List<CardModel>();
        var enemies = GetHittableEnemies(combatState);
        var playerCreatures = combatState.PlayerCreatures?.ToList();

        // Player Strength / Weak for read-only damage_by_target estimate (zero card mutation!)
        float pStr = GetPowerAmt(player.Creature?.Powers, "STRENGTH");
        bool pWeak = GetPowerAmt(player.Creature?.Powers, "WEAK") > 0;
        bool hasPaperPhrog = (player.Relics ?? Enumerable.Empty<RelicModel>())
            .Any(r => r != null && r.Id.ToString().Contains("PAPER_PHROG", StringComparison.OrdinalIgnoreCase));

        // v8 Engine-Computed Public Combat Consequences (1:1 parity with python/sts2_ai/entity_obs.py act_v5[5..11])
        int maxHp = Math.Max(1, player.Creature?.MaxHp ?? 80);
        bool hasIntang = GetPowerAmt(player.Creature?.Powers, "INTANGIBLE") > 0;
        int bufCnt = (int)GetPowerAmt(player.Creature?.Powers, "BUFFER");
        float eotBlkBase = GetPowerAmt(player.Creature?.Powers, "METALLICIZE") + GetPowerAmt(player.Creature?.Powers, "PLATING");
        bool hasOrich = (player.Relics ?? Enumerable.Empty<RelicModel>())
            .Any(r => r != null && r.Id.ToString().Contains("ORICHALCUM", StringComparison.OrdinalIgnoreCase));

        var aliveEnemies = enemies.Where(e => e.CurrentHp > 0).ToList();
        int nAlive = aliveEnemies.Count;
        var enemyIncHits = new Dictionary<Creature, List<float>>(nAlive);
        float totInc = 0f;
        foreach (var e in aliveEnemies)
        {
            var iv = GetEnemyIntentVals(e, playerCreatures);
            if (enemies.IndexOf(e) < MaxEnemies) totInc += iv.Damage;
            var hList = new List<float>();
            if (iv.Damage > 0f)
            {
                int hc = 1;
                try
                {
                    var atkI = e.Monster?.NextMove?.Intents?.OfType<AttackIntent>().FirstOrDefault();
                    if (atkI != null) hc = Math.Max(1, atkI.Repeats);
                }
                catch { }
                float perHit = iv.Damage / hc;
                for (int hi = 0; hi < hc; hi++) hList.Add(hasIntang ? 1f : perHit);
            }
            enemyIncHits[e] = hList;
        }
        float unblkInc = Math.Max(0f, totInc - pBlk);

        float handEotBlkable = 0f, handEotUnblk = 0f;
        foreach (var hc in hand)
        {
            string hcid = hc.Id.ToString().ToUpperInvariant();
            if (hcid.Contains("BURN")) handEotBlkable += hasIntang ? 1f : (hc.IsUpgraded ? 4f : 2f);
            else if (hcid.Contains("DECAY")) handEotBlkable += hasIntang ? 1f : 2f;
            else if (hcid.Contains("REGRET")) handEotUnblk += hand.Count;
        }

        float SimEotLoss(float extraBlk, HashSet<Creature>? killed, string remCid = "")
        {
            float curB = pBlk + extraBlk;
            float eotB = eotBlkBase + (hasOrich && curB <= 0f ? 6f : 0f);
            float remB = curB + eotB;
            int remBuf = bufCnt;
            float loss = 0f;
            float hb = handEotBlkable, hu = handEotUnblk;
            if (!string.IsNullOrEmpty(remCid))
            {
                if (remCid.Contains("BURN")) hb = Math.Max(0f, hb - (hasIntang ? 1f : 2f));
                else if (remCid.Contains("DECAY")) hb = Math.Max(0f, hb - (hasIntang ? 1f : 2f));
                else if (remCid.Contains("REGRET")) hu = Math.Max(0f, hu - hand.Count);
            }
            if (hb > 0f)
            {
                float used = Math.Min(remB, hb);
                remB -= used;
                float unb = hb - used;
                if (unb > 0f) { if (remBuf > 0) remBuf--; else loss += unb; }
            }
            if (hu > 0f)
            {
                if (remBuf > 0) remBuf--; else loss += hu;
            }
            foreach (var kv in enemyIncHits)
            {
                if (killed != null && killed.Contains(kv.Key)) continue;
                foreach (var hd in kv.Value)
                {
                    float used = Math.Min(remB, hd);
                    remB -= used;
                    float unb = hd - used;
                    if (unb > 0f) { if (remBuf > 0) remBuf--; else loss += unb; }
                }
            }
            return loss;
        }

        float eotLossNow = SimEotLoss(0f, null);

        void FillCombatConseq(float[] v5, float extraBlk, HashSet<Creature>? killed, float hpAfter, string remCid = "")
        {
            float eotAfter = SimEotLoss(extraBlk, killed, remCid);
            float hpSaved = Math.Clamp((eotLossNow - eotAfter) / 30f, -1f, 1f);
            int kCnt = killed?.Count ?? 0;
            v5[5] = Math.Min(eotLossNow, 40f) / 40f;
            v5[6] = Math.Min(eotAfter, 40f) / 40f;
            v5[7] = hpSaved;
            v5[8] = hpAfter > eotAfter ? 1f : 0f;
            v5[9] = (hp <= eotLossNow && hpAfter > eotAfter) ? 1f : 0f;
            v5[10] = nAlive > 0 ? kCnt / (float)nAlive : 0f;
            v5[11] = (nAlive > 0 && kCnt >= nAlive) ? 1f : 0f;
        }

        bool hasPlayable = false;
        foreach (var c in hand)
        {
            if (IsCardPlayableNow(c, pcs, energy)) { hasPlayable = true; break; }
        }

        // Action 0: end_turn
        var etActV5 = new float[12];
        FillCombatConseq(etActV5, 0f, null, hp);
        obs.Actions.Add(new V4ActionToken
        {
            ActType = V4VocabConst.ActEndTurn,
            EntKind = V4VocabConst.KindNone,
            EntId = 0,
            TgtId = 0,
            Feats = Pad16(
                Math.Min(energy, 6) / 6f,
                hasPlayable ? 1f : 0f,
                Math.Min(unblkInc, 60f) / 60f,
                unblkInc >= hp ? 1f : 0f),
            ActV5 = etActV5,
            Label = "结束回合",
            SubTag = "end_turn",
        });

        // Playable hand cards x legal targets
        foreach (var c in hand)
        {
            if (obs.Actions.Count >= 64) break;
            if (!IsCardPlayableNow(c, pcs, energy)) continue;

            int cost = Math.Max(0, c.EnergyCost?.GetResolved() ?? 0);
            bool isX = c.EnergyCost?.CostsX ?? false;
            int cidIdx = engine.Vocab.CardId(c.Id.ToString());
            float hits = Math.Max(1f, GetCardVar(c, "repeat", "hits"));
            if (isX && hits <= 1f) hits = Math.Max(1f, energy);
            float baseSingleDmg = GetCardVar(c, "calculateddamage", "damage");
            float liveBlk = GetCardVar(c, "calculatedblock", "block");
            float draw = GetCardVar(c, "cards", "carddraw", "draw");
            float eGain = GetCardVar(c, "energy");
            bool isPwr = c.Type == CardType.Power;
            bool isAoe = c.TargetType is TargetType.AllEnemies or TargetType.RandomEnemy;
            bool vuln = GetCardVar(c, "vulnerablepower", "vulnerable") > 0;
            bool weak = GetCardVar(c, "weakpower", "weak") > 0;
            bool exh = c.Keywords?.Contains(CardKeyword.Exhaust) ?? false;
            string cTitle = SafeCardTitle(c);
            var cardActV5 = BuildCardCombatSelectActV5(c, isPwr, draw > 0);

            if (c.TargetType == TargetType.AnyEnemy)
            {
                foreach (var e in enemies.Take(MaxEnemies))
                {
                    if (obs.Actions.Count >= 64) break;
                    float ehp = e.CurrentHp;
                    float emax = Math.Max(1f, e.MaxHp);
                    float eblk = e.Block;
                    bool eVuln = GetPowerAmt(e.Powers, "VULNERABLE") > 0;
                    float effHits = hits;
                    if (c.Id.Entry == "DISMANTLE" && eVuln && effHits <= 1f) effHits = 2f;

                    float perHit = baseSingleDmg > 0f ? Math.Max(0f, baseSingleDmg + pStr) : 0f;
                    if (pWeak) perHit *= 0.75f;
                    if (eVuln) perHit *= (hasPaperPhrog ? 1.75f : 1.5f);
                    float edmg = MathF.Floor(perHit) * effHits;

                    float incD = GetEnemyIntentVals(e, playerCreatures).Damage;
                    float kill = edmg >= (ehp + eblk) && edmg > 0f ? 1f : 0f;

                    var tgtActV5 = (float[])cardActV5.Clone();
                    HashSet<Creature>? tgtKilled = kill > 0.5f ? new HashSet<Creature> { e } : null;
                    FillCombatConseq(tgtActV5, liveBlk, tgtKilled, hp, c.Id.ToString().ToUpperInvariant());

                    string eName = SafeMonsterTitle(e);
                    string targetPart = enemies.Count > 1 ? $" → {eName}" : "";
                    obs.Actions.Add(new V4ActionToken
                    {
                        ActType = V4VocabConst.ActPlayCard,
                        EntKind = V4VocabConst.KindCard,
                        EntId = cidIdx,
                        TgtId = engine.Vocab.MonsterId(e.Monster?.Id.ToString()),
                        Feats = Pad16(
                            Math.Min(cost, 5) / 5f,
                            Math.Min(edmg, 40f) / 40f,
                            kill,
                            Math.Min(liveBlk, 40f) / 40f,
                            draw / 5f,
                            eGain / 3f,
                            isPwr ? 1f : 0f,
                            isAoe ? 1f : 0f,
                            vuln ? 1f : 0f,
                            weak ? 1f : 0f,
                            exh ? 1f : 0f,
                            c.IsUpgraded ? 1f : 0f,
                            ehp / emax,
                            Math.Min(ehp + eblk, 200f) / 200f,
                            Math.Min(incD, 60f) / 60f,
                            eVuln ? 1f : 0f),
                        ActV5 = tgtActV5,
                        Label = $"{cTitle}{targetPart}",
                        SubTag = kill > 0.5f ? $"{cost}费·斩杀" : $"{cost}费",
                        Payload = c,
                    });
                }
            }
            else
            {
                float liveDmg = baseSingleDmg > 0f ? Math.Max(0f, baseSingleDmg + pStr) * hits : 0f;
                if (pWeak) liveDmg *= 0.75f;
                var selfActV5 = (float[])cardActV5.Clone();
                HashSet<Creature>? aoeKilled = null;
                if (c.TargetType == TargetType.AllEnemies && liveDmg > 0f)
                {
                    foreach (var ae in aliveEnemies)
                    {
                        bool aeVuln = GetPowerAmt(ae.Powers, "VULNERABLE") > 0;
                        float admg = liveDmg * (aeVuln ? (hasPaperPhrog ? 1.75f : 1.5f) : 1f);
                        if (admg >= ae.CurrentHp + ae.Block) (aoeKilled ??= new HashSet<Creature>()).Add(ae);
                    }
                }
                FillCombatConseq(selfActV5, liveBlk, aoeKilled, hp, c.Id.ToString().ToUpperInvariant());
                obs.Actions.Add(new V4ActionToken
                {
                    ActType = V4VocabConst.ActPlayCard,
                    EntKind = V4VocabConst.KindCard,
                    EntId = cidIdx,
                    TgtId = 0,
                    Feats = Pad16(
                        Math.Min(cost, 5) / 5f,
                        Math.Min(liveDmg, 40f) / 40f,
                        0f,
                        Math.Min(liveBlk, 40f) / 40f,
                        draw / 5f,
                        eGain / 3f,
                        isPwr ? 1f : 0f,
                        isAoe ? 1f : 0f,
                        vuln ? 1f : 0f,
                        weak ? 1f : 0f,
                        exh ? 1f : 0f,
                        c.IsUpgraded ? 1f : 0f),
                    ActV5 = selfActV5,
                    Label = cTitle,
                    SubTag = $"{cost}费",
                    Payload = c,
                });
            }
        }

        // Usable combat potions
        var pots = player.Potions?.Where(pt => pt != null).Take(MaxPotions).ToList() ?? new List<PotionModel>();
        foreach (var pot in pots)
        {
            if (obs.Actions.Count >= 64) break;
            var pidStr = pot.Id.ToString();
            var prof = GetPotionProfile(engine, pot);
            if ((prof.Usage != "CombatOnly" && prof.Usage != "AnyTime") || prof.IsRevive) continue;

            int pidIdx = engine.Vocab.PotionId(pidStr);
            string pName = SafePotionTitle(pot);
            float potHpAfter = hp;
            if (prof.HealPctOrFlat > 0f)
            {
                float hAmt = prof.HealPctOrFlat <= 1f ? prof.HealPctOrFlat * maxHp : prof.HealPctOrFlat;
                potHpAfter = Math.Min(maxHp, hp + hAmt);
            }
            if (prof.TargetType == "AnyEnemy")
            {
                foreach (var e in enemies.Take(MaxEnemies))
                {
                    if (obs.Actions.Count >= 64) break;
                    float ehp = e.CurrentHp;
                    float emax = Math.Max(1f, e.MaxHp);
                    float eblk = e.Block;
                    float kill = prof.Damage >= (ehp + eblk) && prof.Damage > 0 ? 1f : 0f;
                    var potActV5 = new float[12];
                    HashSet<Creature>? pKilled = kill > 0.5f ? new HashSet<Creature> { e } : null;
                    FillCombatConseq(potActV5, prof.Block, pKilled, potHpAfter);
                    string tgt = enemies.Count > 1 ? $" → {SafeMonsterTitle(e)}" : "";
                    obs.Actions.Add(new V4ActionToken
                    {
                        ActType = V4VocabConst.ActUsePotion,
                        EntKind = V4VocabConst.KindPotion,
                        EntId = pidIdx,
                        TgtId = engine.Vocab.MonsterId(e.Monster?.Id.ToString()),
                        Feats = Pad16(
                            Math.Min(prof.TierValue, 12f) / 12f,
                            Math.Min(prof.Damage, 40f) / 40f,
                            prof.IsAoeDamage ? 1f : 0f,
                            Math.Min(prof.Block, 30f) / 30f,
                            Math.Min(prof.Strength, 5f) / 5f,
                            Math.Min(prof.Energy, 3f) / 3f,
                            Math.Min(prof.Draw, 5f) / 5f,
                            Math.Min(prof.UtilityCombatValue, 85f) / 85f,
                            kill,
                            ehp / emax),
                        ActV5 = potActV5,
                        Label = $"[药水] {pName}{tgt}",
                        SubTag = "potion",
                        Payload = pot,
                    });
                }
            }
            else
            {
                var potActV5 = new float[12];
                HashSet<Creature>? pAoeKilled = null;
                if (prof.IsAoeDamage && prof.Damage > 0)
                {
                    foreach (var ae in aliveEnemies)
                        if (prof.Damage >= ae.CurrentHp + ae.Block) (pAoeKilled ??= new HashSet<Creature>()).Add(ae);
                }
                FillCombatConseq(potActV5, prof.Block, pAoeKilled, potHpAfter);
                obs.Actions.Add(new V4ActionToken
                {
                    ActType = V4VocabConst.ActUsePotion,
                    EntKind = V4VocabConst.KindPotion,
                    EntId = pidIdx,
                    TgtId = 0,
                    Feats = Pad16(
                        Math.Min(prof.TierValue, 12f) / 12f,
                        Math.Min(prof.Damage, 40f) / 40f,
                        prof.IsAoeDamage ? 1f : 0f,
                        Math.Min(prof.Block, 30f) / 30f,
                        Math.Min(prof.Strength, 5f) / 5f,
                        Math.Min(prof.Energy, 3f) / 3f,
                        Math.Min(prof.Draw, 5f) / 5f,
                        Math.Min(prof.UtilityCombatValue, 85f) / 85f),
                    ActV5 = potActV5,
                    Label = $"[药水] {pName}",
                    SubTag = "potion",
                    Payload = pot,
                });
            }
        }

        return obs;
    }

    public static V4ObsInput BuildCardRewardObs(
        EntityPolicyEngine engine,
        RunState runState,
        Player player,
        IReadOnlyList<CardModel> options,
        bool canSkip = true)
    {
        var obs = BuildBaseState(engine, runState, player, decision: "card_reward", inCombat: false, out var v5);
        int deckCount = player.Deck?.Cards?.Count(c => c != null) ?? 0;

        float maxRar = 0f;
        float anyPd = 0f;
        float allPlainCommon = options.Count > 0 ? 1f : 0f;
        foreach (var c in options)
        {
            float rv = c.Rarity == CardRarity.Rare ? 1.0f : (c.Rarity == CardRarity.Uncommon ? 0.5f : 0.2f);
            if (rv > maxRar) maxRar = rv;
            bool hasDraw = GetCardVar(c, "cards", "carddraw", "draw") > 0f;
            if (c.Type == CardType.Power || hasDraw) anyPd = 1f;
            if (c.Rarity != CardRarity.Common || c.Type == CardType.Power || hasDraw) allPlainCommon = 0f;
        }

        foreach (var c in options)
        {
            var cv = EncodeCardBase28(c);
            var f16 = new float[16];
            Array.Copy(cv, 0, f16, 0, 16);
            bool hasDraw = GetCardVar(c, "cards", "carddraw", "draw") > 0f;
            float hits = Math.Max(1f, GetCardVar(c, "repeat", "hits"));
            bool isAoe = c.TargetType is TargetType.AllEnemies or TargetType.RandomEnemy;
            float isPlainCom = (c.Rarity == CardRarity.Common && c.Type != CardType.Power && !hasDraw) ? 1f : 0f;
            obs.Actions.Add(new V4ActionToken
            {
                ActType = V4VocabConst.ActSelectCardReward,
                EntKind = V4VocabConst.KindCard,
                EntId = engine.Vocab.CardId(c.Id.ToString()),
                TgtId = 0,
                Feats = f16,
                ActV5 = Pad12(
                    c.Type == CardType.Power ? 1f : 0f,
                    hasDraw ? 1f : 0f,
                    hits >= 2f ? 1f : 0f,
                    isAoe ? 1f : 0f,
                    v5.DeckBloat,
                    v5.BasicRatio,
                    isPlainCom,
                    v5.Act / 3f,
                    c.IsUpgraded ? 1f : 0f),
                Label = SafeCardTitle(c),
                Payload = c,
            });
        }
        if (canSkip || obs.Actions.Count == 0)
        {
            obs.Actions.Add(new V4ActionToken
            {
                ActType = V4VocabConst.ActSkipCardReward,
                EntKind = V4VocabConst.KindNone,
                EntId = 0,
                TgtId = 0,
                Feats = Pad16(deckCount / 40f),
                ActV5 = Pad12(
                    v5.DeckBloat,
                    v5.BasicRatio,
                    maxRar,
                    anyPd,
                    v5.HasPaelsWing,
                    v5.Act / 3f,
                    (v5.Act >= 2f && allPlainCommon > 0.5f) ? 1f : 0f,
                    (v5.Act >= 3f && v5.DeckLen >= 22) ? 1f : 0f),
                Label = "跳过选牌",
                SubTag = "skip",
            });
        }
        return obs;
    }

    public static V4ObsInput BuildShopObs(
        EntityPolicyEngine engine,
        RunState runState,
        Player player,
        MerchantInventory inv)
    {
        int remCost = (inv.CardRemovalEntry != null && inv.CardRemovalEntry.IsStocked)
            ? inv.CardRemovalEntry.Cost : 0;
        var obs = BuildBaseState(engine, runState, player, decision: "shop", inCombat: false, out var v5, removalCost: remCost);
        int gold = player.Gold;
        var deck = player.Deck?.Cards?.Where(c => c != null).ToList() ?? new List<CardModel>();
        float hasMaw = v5.HasActiveMawBank;
        float hasDisc = v5.HasShopDiscount;
        int curPotsAll = player.Potions?.Count(p => p != null) ?? 0;
        int maxPotsAll = Math.Max(2, player.MaxPotionCount);
        float emptyPotRatio = Math.Max(0f, maxPotsAll - curPotsAll) / (float)maxPotsAll;
        float hasRemElites = v5.RemElites > 0f ? 1f : 0f;
        float deckLacksPd = (v5.NPowers < 2 || v5.NDraw < 2) ? 1f : 0f;

        // 0: leave_room
        obs.Actions.Add(new V4ActionToken
        {
            ActType = V4VocabConst.ActLeaveRoom,
            EntKind = V4VocabConst.KindNone,
            EntId = 0,
            TgtId = 0,
            Feats = Pad16(Math.Min(gold, 600) / 600f),
            ActV5 = Pad12(0f, 0f, 0f, 0f, 0f, 0f, hasMaw, 0f, 0f, 0f, hasMaw > 0.5f ? 1f : 0f, 0f),
            Label = "保留金币离开",
            SubTag = "leave",
        });

        // 1: remove_card
        if (remCost > 0 && gold >= remCost && deck.Count > 5)
        {
            int nCurses = deck.Count(c => c.Type == CardType.Curse && c.Id.Entry != "ASCENDERS_BANE");
            obs.Actions.Add(new V4ActionToken
            {
                ActType = V4VocabConst.ActRemoveCard,
                EntKind = V4VocabConst.KindNone,
                EntId = 0,
                TgtId = 0,
                Feats = Pad16(
                    Math.Min(remCost, 300) / 300f,
                    remCost / Math.Max(1f, gold),
                    remCost <= 100 ? 1f : 0f,
                    remCost >= 175 ? 1f : 0f,
                    remCost >= 200 ? 1f : 0f,
                    Math.Min(nCurses, 4) / 4f,
                    deck.Count / 40f),
                ActV5 = Pad12(
                    Math.Min(v5.NBasic, 10) / 10f,
                    v5.BasicRatio,
                    remCost <= 75 ? 1f : 0f,
                    (remCost > 75 && remCost <= 100) ? 1f : 0f,
                    v5.DeckBloat,
                    Math.Min(Math.Max(0f, gold - remCost), 300f) / 300f,
                    hasMaw,
                    v5.NCurseStatus > 0 ? 1f : 0f,
                    (remCost <= 50 || hasDisc > 0.5f) ? 1f : 0f,
                    (remCost > 100 && remCost <= 150) ? 1f : 0f),
                Label = "[删牌]",
                SubTag = "remove_card",
                Payload = inv.CardRemovalEntry,
            });
        }

        // 2: buy_card
        foreach (var entry in inv.CharacterCardEntries.Concat(inv.ColorlessCardEntries))
        {
            var card = entry.CreationResult?.Card;
            if (!entry.IsStocked || card == null || entry.Cost > gold) continue;
            var cv = EncodeCardBase28(card);
            var f = new float[16];
            f[0] = Math.Min(entry.Cost, 300) / 300f;
            f[1] = entry.Cost / Math.Max(1f, gold);
            f[2] = entry.IsOnSale ? 1f : 0f;
            Array.Copy(cv, 0, f, 3, 13);
            float cRar = card.Rarity == CardRarity.Rare ? 1.0f : (card.Rarity == CardRarity.Uncommon ? 0.5f : 0.0f);
            bool isPOrD = card.Type == CardType.Power || GetCardVar(card, "cards", "carddraw", "draw") > 0f;
            bool isAoeMh = (card.TargetType is TargetType.AllEnemies or TargetType.RandomEnemy) || GetCardVar(card, "repeat", "hits") >= 2f;
            bool isBlk = GetCardVar(card, "block", "calculatedblock") >= 8f;
            obs.Actions.Add(new V4ActionToken
            {
                ActType = V4VocabConst.ActBuyCard,
                EntKind = V4VocabConst.KindCard,
                EntId = engine.Vocab.CardId(card.Id.ToString()),
                TgtId = 0,
                Feats = f,
                ActV5 = Pad12(
                    cRar,
                    entry.IsOnSale ? 1f : 0f,
                    entry.Cost <= 75 ? 1f : 0f,
                    Math.Min(Math.Max(0f, gold - entry.Cost), 300f) / 300f,
                    v5.DeckBloat,
                    card.IsUpgraded ? 1f : 0f,
                    hasMaw,
                    isAoeMh ? 1f : 0f,
                    isBlk ? 1f : 0f,
                    isPOrD ? 1f : 0f),
                Label = $"[买牌] {SafeCardTitle(card)}",
                SubTag = "buy_card",
                Payload = entry,
            });
        }

        // 3: buy_relic
        foreach (var r in inv.RelicEntries)
        {
            if (!r.IsStocked || r.Model == null || r.Cost > gold) continue;
            string rName = AncientBlessingEvaluator.SafeLoc(r.Model.Title);
            if (string.IsNullOrWhiteSpace(rName)) rName = r.Model.Id.Entry;
            string ridFull = r.Model.Id.ToString();
            string ridUpper = ridFull.ToUpperInvariant();
            string rrar = r.Model.Rarity.ToString();
            if (engine.Meta.RelicRarities.TryGetValue(ridFull, out var metaRar) && !string.IsNullOrEmpty(metaRar))
                rrar = metaRar;
            float rarV = (rrar is "Rare" or "Shop" or "Boss" or "Ancient") ? 1.0f : (rrar == "Uncommon" ? 0.55f : 0.25f);
            float isFakeTrap = (ridUpper.Contains("FAKE_SNECKO_EYE") || ridUpper.Contains("FAKE_MERCHANTS_RUG")) ? 1f : 0f;
            float isPremiumRelic = (rarV >= 0.9f && isFakeTrap < 0.5f) ? 1f : 0f;
            obs.Actions.Add(new V4ActionToken
            {
                ActType = V4VocabConst.ActBuyRelic,
                EntKind = V4VocabConst.KindRelic,
                EntId = engine.Vocab.RelicId(ridFull),
                TgtId = 0,
                Feats = Pad16(Math.Min(r.Cost, 400) / 400f, r.Cost / Math.Max(1f, gold)),
                ActV5 = Pad12(
                    rarV,
                    Math.Min(Math.Max(0f, gold - r.Cost), 300f) / 300f,
                    v5.Act <= 2f ? 1f : 0.5f,
                    r.Cost <= 180 ? 1f : 0f,
                    isFakeTrap > 0.5f ? 0f : 1f,
                    isPremiumRelic,
                    hasMaw,
                    hasDisc,
                    isFakeTrap),
                Label = $"[遗物] {rName}",
                SubTag = "buy_relic",
                Payload = r,
            });
        }

        // 4: buy_potion
        if (curPotsAll < maxPotsAll)
        {
            foreach (var p in inv.PotionEntries)
            {
                if (!p.IsStocked || p.Model == null || p.Cost > gold) continue;
                var prof = GetPotionProfile(engine, p.Model);
                string pName = SafePotionTitle(p.Model);
                float isCounterPot = (prof.TierValue >= 6.5f || prof.IsRevive || prof.Strength >= 2 || prof.Energy >= 2 || prof.Draw >= 3) ? 1f : 0f;
                float fillsBurst = (prof.Damage >= 15 || prof.Strength >= 2 || prof.IsAoeDamage) ? 1f : 0f;
                float fillsDef = (prof.Block >= 12 || prof.HealPctOrFlat > 0f || prof.IsRevive) ? 1f : 0f;
                float fillsDe = (prof.Draw >= 2 || prof.Energy >= 2) ? 1f : 0f;
                obs.Actions.Add(new V4ActionToken
                {
                    ActType = V4VocabConst.ActBuyPotion,
                    EntKind = V4VocabConst.KindPotion,
                    EntId = engine.Vocab.PotionId(p.Model.Id.ToString()),
                    TgtId = 0,
                    Feats = Pad16(
                        Math.Min(p.Cost, 150) / 150f,
                        p.Cost / Math.Max(1f, gold),
                        Math.Min(prof.TierValue, 12f) / 12f),
                    ActV5 = Pad12(
                        isCounterPot,
                        fillsBurst,
                        fillsDef,
                        fillsDe,
                        v5.IsPreBoss,
                        hasRemElites,
                        hasMaw,
                        emptyPotRatio,
                        p.Cost <= 60 ? 1f : 0f,
                        deckLacksPd),
                    Label = $"[药水] {pName}",
                    SubTag = "buy_potion",
                    Payload = p,
                });
            }
        }

        return obs;
    }

    public static V4ObsInput BuildRestSiteObs(EntityPolicyEngine engine, RunState runState, Player player)
    {
        var obs = BuildBaseState(engine, runState, player, decision: "rest_site", inCombat: false, out var v5);
        float hp = v5.Hp;
        float maxHp = v5.MaxHp;
        float hpRatio = v5.HpRatio;

        float rawHeal = maxHp * 0.30f + (v5.HasRegalPillow > 0.5f ? 15f : 0f);
        float effHeal = Math.Min(rawHeal, Math.Max(0f, maxHp - hp));
        float overflow = Math.Max(0f, rawHeal - effHeal);
        float pantoHp = (v5.IsPreBoss > 0.5f && v5.HasPantograph > 0.5f) ? Math.Min(maxHp, hp + 25f) : hp;
        float pantoHpRatio = pantoHp / maxHp;
        float pantoOverflow = (v5.IsPreBoss > 0.5f && v5.HasPantograph > 0.5f)
            ? Math.Max(0f, (hp + 25f + rawHeal) - maxHp) / maxHp
            : (overflow / maxHp);

        var (restElitePress, restConsecFights) = ComputeRestSiteMapContext(runState);

        var ownedRelics = new HashSet<string>(
            (player.Relics ?? Enumerable.Empty<RelicModel>())
            .Where(r => r != null)
            .Select(r => r.Id.Entry.ToUpperInvariant()));
        bool hasMeat = ownedRelics.Any(r => r.Contains("MEAT_ON_THE_BONE"));
        bool hasRedSkull = ownedRelics.Any(r => r.Contains("RED_SKULL"));
        bool hasBloodVial = ownedRelics.Any(r => r.Contains("BLOOD_VIAL") && !r.Contains("FAKE"));
        bool hasRedMask = ownedRelics.Any(r => r.Contains("RED_MASK"));
        bool hasBurnOrBlack = ownedRelics.Any(r => r.Contains("BURNING_BLOOD") || r.Contains("BLACK_BLOOD"));
        bool isAct3PreBoss = (runState.CurrentActIndex + 1 >= 3) && (v5.IsPreBoss > 0.5f);
        bool healOverflowWaste = !isAct3PreBoss && (overflow > 1f || (v5.IsPreBoss > 0.5f && v5.HasPantograph > 0.5f && pantoHpRatio >= 0.80f));
        bool halfHpCombo = !isAct3PreBoss && (
            (hasMeat && hasRedSkull && hpRatio >= 0.35f && hpRatio <= 0.62f)
            || (hasMeat && (hasBloodVial || hasRedMask || hasBurnOrBlack) && hpRatio >= 0.44f && hpRatio <= 0.62f)
            || (hasBloodVial && hasRedMask && hpRatio >= 0.55f));
        float smithHealWasteSig = (healOverflowWaste || halfHpCombo)
            ? 1f
            : ((v5.IsPreBoss < 0.5f && v5.RemRests > 0f) ? 0.5f : 0f);

        // Option 0: HEAL, Option 1: SMITH
        obs.Actions.Add(new V4ActionToken
        {
            ActType = V4VocabConst.ActRestOption,
            EntKind = V4VocabConst.KindRestOpt,
            EntId = 0,
            TgtId = 0,
            Feats = Pad16(1f, 0f, 0f, hpRatio, (maxHp - hp) / maxHp),
            ActV5 = Pad12(
                effHeal / maxHp,
                overflow / maxHp,
                v5.IsPreBoss,
                pantoHpRatio,
                Math.Min(pantoOverflow, 1f),
                v5.RemRests,
                v5.HasMiniTent,
                v5.SleepSyn / 4f,
                v5.HasPantograph,
                (healOverflowWaste || halfHpCombo || pantoHpRatio >= 0.85f) ? 1f : 0f,
                restElitePress,
                restConsecFights),
            Label = "睡觉回血",
            SubTag = "HEAL",
        });
        obs.Actions.Add(new V4ActionToken
        {
            ActType = V4VocabConst.ActRestOption,
            EntKind = V4VocabConst.KindRestOpt,
            EntId = 1,
            TgtId = 0,
            Feats = Pad16(0f, 1f, 0f, hpRatio, (maxHp - hp) / maxHp),
            ActV5 = Pad12(
                Math.Min(v5.NUnupPowerRare, 6) / 6f,
                Math.Min(v5.NUnupNonbasic, 12) / 12f,
                v5.IsPreBoss,
                pantoHpRatio,
                v5.NUnupPowerRare > 0 ? 1f : 0f,
                v5.RemRests,
                v5.HasMiniTent,
                Math.Min(v5.NUnupDraw, 4) / 4f,
                v5.HasPantograph,
                smithHealWasteSig,
                restElitePress,
                restConsecFights),
            Label = "锻造升级",
            SubTag = "SMITH",
        });
        return obs;
    }

    public static V4ObsInput BuildUpgradeSelectObs(
        EntityPolicyEngine engine,
        RunState runState,
        Player player,
        IReadOnlyList<CardModel> upgradableCards)
    {
        var obs = BuildBaseState(engine, runState, player, decision: "card_select", inCombat: false, out _);
        foreach (var c in upgradableCards.Take(63))
        {
            var cv = EncodeCardBase28(c);
            // Estimate upgrade gain cleanly (read-only)
            float upGain = 0.25f;
            try
            {
                var up = ModelDb.GetById<CardModel>(c.Id).ToMutable();
                for (int u = 0; u <= c.CurrentUpgradeLevel; u++)
                {
                    up.UpgradeInternal();
                    up.FinalizeUpgradeInternal();
                }
                float hits = Math.Max(1f, GetCardVar(c, "repeat", "hits"));
                float d0 = GetCardVar(c, "damage", "calculateddamage");
                float d1 = GetCardVar(up, "damage", "calculateddamage");
                float b0 = GetCardVar(c, "block", "calculatedblock");
                float b1 = GetCardVar(up, "block", "calculatedblock");
                float c0 = c.EnergyCost?.GetResolved() ?? 1;
                float c1 = up.EnergyCost?.GetResolved() ?? c0;
                upGain = (d1 - d0) * hits * 0.05f + (b1 - b0) * 0.05f + Math.Max(0f, c0 - c1) * 0.4f;
            }
            catch { }

            var f = new float[16];
            f[0] = 1f; // is_up
            f[1] = 0f; // is_rem
            f[2] = 0f; // is_exh
            f[3] = 0f; // is_dis
            f[4] = Math.Min(Math.Max(upGain, 0f), 1.5f);
            Array.Copy(cv, 0, f, 5, 11);

            bool hasDraw = GetCardVar(c, "cards", "carddraw", "draw") > 0f;
            obs.Actions.Add(new V4ActionToken
            {
                ActType = V4VocabConst.ActSelectCard,
                EntKind = V4VocabConst.KindCard,
                EntId = engine.Vocab.CardId(c.Id.ToString()),
                TgtId = 0,
                Feats = f,
                ActV5 = BuildCardCombatSelectActV5(c, c.Type == CardType.Power, hasDraw),
                Label = SafeCardTitle(c) + "+",
                Payload = c,
            });
        }
        return obs;
    }

    public static V4ObsInput BuildMapSelectObs(
        EntityPolicyEngine engine,
        RunState runState,
        Player player,
        IReadOnlyList<MapPoint> choices)
    {
        var obs = BuildBaseState(engine, runState, player, decision: "map_select", inCombat: false, out _);
        float hp = player.Creature?.CurrentHp ?? 50;
        float maxHp = Math.Max(1f, player.Creature?.MaxHp ?? 80);
        float hpRatio = hp / maxHp;
        int gold = player.Gold;
        int curPots = player.Potions?.Count(p => p != null) ?? 0;
        int maxPots = Math.Max(1, player.MaxPotionCount);
        float potReady = Math.Min((float)curPots / maxPots, 1f);
        float isA10 = runState.AscensionLevel >= 10 ? 1f : 0f;
        float actNorm = (runState.CurrentActIndex + 1) / 3f;

        foreach (var pt in choices)
        {
            string ntype = pt.PointType.ToString();
            int nIdx = Array.IndexOf(MapNodeTypes, ntype);
            if (nIdx < 0) nIdx = 0;

            var (elC, rsC, shC, trC) = CountMapBranch(pt);
            var (minEl, minHm, maxRs, maxUk, distRs, distEl) = ComputeMapPathDp(pt);
            var f = new float[16];
            for (int i = 0; i < MapNodeTypes.Length; i++) f[i] = ntype == MapNodeTypes[i] ? 1f : 0f;
            f[7] = pt.coord.row / 17f;
            f[8] = pt.coord.col / 7f;
            f[9] = elC;
            f[10] = rsC;
            f[11] = shC;
            f[12] = trC;
            f[13] = hpRatio;
            f[14] = Math.Min(gold, 500) / 500f;

            int rowI = pt.coord.row;
            float isHardMob = (ntype == "Monster" && rowI >= 4) ? 1f : 0f;
            float isEarlyEl = (ntype == "Elite" && rowI <= 7) ? 1f : 0f;
            float isSafeLate = (rowI >= 4 && (ntype == "Unknown" || ntype == "Event" || ntype == "RestSite" || ntype == "Shop" || ntype == "Treasure")) ? 1f : 0f;
            float restBeforeEl = distRs < distEl ? 1f : 0f;
            float hpDanger = ((ntype == "Elite" || isHardMob > 0.5f) && hpRatio < 0.55f) ? 1f : 0f;

            obs.Actions.Add(new V4ActionToken
            {
                ActType = V4VocabConst.ActSelectMapNode,
                EntKind = V4VocabConst.KindMapNode,
                EntId = nIdx,
                TgtId = 0,
                Feats = f,
                ActV5 = Pad12(
                    isHardMob,
                    isEarlyEl,
                    isSafeLate,
                    Math.Min(minEl, 4) / 4f,
                    Math.Min(minHm, 6) / 6f,
                    Math.Min(maxRs, 5) / 5f,
                    Math.Min(maxUk, 6) / 6f,
                    restBeforeEl,
                    hpDanger,
                    potReady,
                    isA10,
                    actNorm),
                Label = $"({pt.coord.col},{pt.coord.row})",
                Payload = pt,
            });
        }
        return obs;
    }

    public static V4ObsInput BuildEventChoiceObs(
        EntityPolicyEngine engine,
        RunState runState,
        Player player,
        EventModel ev,
        IReadOnlyList<(EventOption Option, int Index, string Title, string Desc, string RelicEntry)> unlockedOptions)
    {
        var obs = BuildBaseState(engine, runState, player, decision: "event_choice", inCombat: false, out var v5);
        int evId = engine.Vocab.EventId(ev.Id.ToString());
        if (evId == V4EntityVocab.UnkId)
        {
            string evTitle = AncientBlessingEvaluator.SafeLoc(ev.Title);
            if (!string.IsNullOrWhiteSpace(evTitle)) evId = engine.Vocab.EventId(evTitle);
        }

        float hp = v5.Hp;
        float maxHp = v5.MaxHp;
        float hpRatio = v5.HpRatio;
        int gold = player.Gold;

        foreach (var item in unlockedOptions)
        {
            string desc = (item.Title + " " + item.Desc).ToLowerInvariant();
            int tgtRelicId = engine.Vocab.TryRelicExactOrZero(item.RelicEntry);

            var f = new float[16];
            f[0] = item.Index / 5f;
            f[1] = (desc.Contains("curse") || desc.Contains("诅咒")) ? 1f : 0f;
            f[2] = (desc.Contains("relic") || desc.Contains("遗物")) ? 1f : 0f;
            f[3] = (desc.Contains("upgrade") || desc.Contains("升级")) ? 1f : 0f;
            f[4] = (desc.Contains("remove") || desc.Contains("移除")) ? 1f : 0f;
            f[5] = (desc.Contains("heal") || desc.Contains("回复")) ? 1f : 0f;
            f[6] = (desc.Contains("gold") || desc.Contains("金币")) ? 1f : 0f;
            f[7] = (desc.Contains("lose") || desc.Contains("damage") || desc.Contains("失去")) ? 1f : 0f;
            f[8] = (desc.Contains("card") || desc.Contains("牌")) ? 1f : 0f;
            f[9] = (desc.Contains("potion") || desc.Contains("药水")) ? 1f : 0f;
            f[10] = hpRatio;
            f[11] = Math.Min(gold, 500) / 500f;
            f[12] = (desc.Contains("max hp") || desc.Contains("最大生命")) ? 1f : 0f;
            f[13] = (desc.Contains("transform") || desc.Contains("变化")) ? 1f : 0f;
            f[14] = (desc.Contains("enchant") || desc.Contains("附魔")) ? 1f : 0f;
            f[15] = (desc.Contains("duplicate") || desc.Contains("copy") || desc.Contains("复制")) ? 1f : 0f;

            bool hasKnownRelic = tgtRelicId > 0 || !string.IsNullOrWhiteSpace(item.RelicEntry);
            bool mentionsRelic = f[2] > 0.5f;
            bool hasCost = f[1] > 0.5f || f[7] > 0.5f || desc.Contains("hp") || desc.Contains("生命") || desc.Contains("gold") || desc.Contains("金币");
            float isRandomRelicGamble = (mentionsRelic && !hasKnownRelic && hasCost) ? 1f : 0f;
            float isHpCost = (f[7] > 0.5f && (desc.Contains("hp") || desc.Contains("生命") || desc.Contains("damage") || desc.Contains("伤害"))) ? 1f : 0f;
            float isSafeLeave = (!hasCost && (desc.Contains("leave") || desc.Contains("continue") || desc.Contains("proceed") || desc.Contains("ignore") || desc.Contains("离开") || desc.Contains("继续") || desc.Contains("无视"))) ? 1f : 0f;

            obs.Actions.Add(new V4ActionToken
            {
                ActType = V4VocabConst.ActEventOption,
                EntKind = V4VocabConst.KindEvent,
                EntId = evId,
                TgtId = tgtRelicId,
                Feats = f,
                ActV5 = Pad12(
                    isRandomRelicGamble,
                    hasKnownRelic ? 1f : 0f,
                    f[1],
                    isHpCost,
                    isSafeLeave,
                    hpRatio,
                    v5.IsPreBoss,
                    (isRandomRelicGamble > 0.5f && hpRatio < 0.70f) ? 1f : 0f),
                Label = item.Title,
                Payload = item.Index,
            });
        }
        return obs;
    }

    // ─── Base Entity State Encoder (1:1 with python/sts2_ai/entity_obs.py) ───

    private static V4ObsInput BuildBaseState(
        EntityPolicyEngine engine,
        RunState runState,
        Player player,
        string decision,
        bool inCombat,
        out V5MacroInfo v5Info,
        IReadOnlyList<CardModel>? deckOverride = null,
        int goldDelta = 0,
        int hpDelta = 0,
        int maxHpDelta = 0,
        RelicModel? extraRelic = null,
        int removalCost = 0)
    {
        var obs = new V4ObsInput();
        var pcs = inCombat ? player.PlayerCombatState : null;
        var combatState = inCombat ? CombatManager.Instance.DebugOnlyGetState() : null;

        float maxHp = Math.Max(1f, (player.Creature?.MaxHp ?? 80) + maxHpDelta);
        float hp = Math.Clamp((player.Creature?.CurrentHp ?? 50) + hpDelta, 0f, maxHp);
        float block = player.Creature?.Block ?? 0;
        float gold = Math.Max(0f, player.Gold + goldDelta);
        float act = runState.CurrentActIndex + 1;
        float floor = runState.ActFloor;
        float asc = runState.AscensionLevel;
        int energy = pcs?.Energy ?? 0;
        float maxEnergy = pcs?.MaxEnergy ?? 3;
        float rnd = combatState?.RoundNumber ?? 0;
        string roomType = runState.CurrentRoom?.RoomType.ToString() ?? "Monster";
        obs.CharId = V4VocabConst.CharToIdx(player.Character?.Id?.Entry);

        var deck = deckOverride ?? (IReadOnlyList<CardModel>)(player.Deck?.Cards?.Where(c => c != null).ToList() ?? new List<CardModel>());
        var hand = inCombat ? (pcs?.Hand?.Cards?.Where(c => c != null).ToList() ?? new List<CardModel>()) : new List<CardModel>();
        var drawPile = inCombat ? (pcs?.DrawPile?.Cards?.Where(c => c != null).ToList() ?? new List<CardModel>()) : new List<CardModel>();
        var discardPile = inCombat ? (pcs?.DiscardPile?.Cards?.Where(c => c != null).ToList() ?? new List<CardModel>()) : new List<CardModel>();
        var exhaustPile = inCombat ? (pcs?.ExhaustPile?.Cards?.Where(c => c != null).ToList() ?? new List<CardModel>()) : new List<CardModel>();

        var enemies = inCombat ? GetHittableEnemies(combatState) : new List<Creature>();
        var playerCreatures = combatState?.PlayerCreatures?.ToList();

        float totalInc = 0f, totalEhp = 0f;
        foreach (var e in enemies)
        {
            totalEhp += e.CurrentHp + e.Block;
            totalInc += GetEnemyIntentVals(e, playerCreatures).Damage;
        }

        var relics = (player.Relics ?? Enumerable.Empty<RelicModel>()).Where(r => r != null).ToList();
        if (extraRelic != null) relics.Add(extraRelic);
        var potions = (player.Potions ?? Enumerable.Empty<PotionModel>()).Where(p => p != null).ToList();

        // Global 44-dim vector
        var g = obs.GNum;
        g[0] = hp / maxHp;
        g[1] = Math.Min(maxHp, 150f) / 150f;
        g[2] = Math.Min(block, 60f) / 60f;
        g[3] = Math.Min(gold, 600f) / 600f;
        g[4] = act / 3f;
        g[5] = floor / 17f;
        g[6] = asc / 10f;
        g[7] = Math.Min(energy, 6f) / 6f;
        g[8] = Math.Min(maxEnergy, 6f) / 6f;
        g[9] = Math.Min(rnd, 15f) / 15f;
        g[10] = Math.Min(deck.Count, 45f) / 45f;
        g[11] = Math.Min(relics.Count, 25f) / 25f;
        g[12] = Math.Min(potions.Count, 5f) / 5f;
        g[13] = Math.Min(Math.Max(2, player.MaxPotionCount), 5f) / 5f;
        g[14] = Math.Min(drawPile.Count, 35f) / 35f;
        g[15] = Math.Min(discardPile.Count, 35f) / 35f;
        g[16] = Math.Min(exhaustPile.Count, 25f) / 25f;
        g[17] = Math.Min(totalInc, 80f) / 80f;
        g[18] = Math.Min(totalEhp, 400f) / 400f;
        g[19] = totalInc > block ? 1f : 0f;
        g[20] = Math.Min(Math.Max(0f, totalInc - block), 60f) / 60f;
        g[21] = Math.Min(enemies.Count, 5f) / 5f;
        g[22] = inCombat ? 1f : 0f;
        g[23] = Math.Min(removalCost, 300f) / 300f;
        g[24] = removalCost >= 175 ? 1f : 0f;
        g[25] = removalCost >= 200 ? 1f : 0f;
        g[26] = Math.Max(1, runState.Players?.Count ?? 1) / 4f;
        g[27] = string.Equals(runState.GameMode.ToString(), "Standard", StringComparison.OrdinalIgnoreCase) ? 1f : 0f;
        g[28] = Math.Min(hand.Count, 10f) / 10f;
        for (int i = 0; i < DecisionTypes.Length; i++) g[29 + i] = decision == DecisionTypes[i] ? 1f : 0f;
        for (int i = 0; i < RoomTypes.Length; i++) g[38 + i] = roomType == RoomTypes[i] ? 1f : 0f;

        // v5 16-dim zero-shock global macro context (deck purity, visible map lookahead, key relics)
        v5Info = ComputeV5Context(runState, deck, relics, hp, maxHp, gold, act, floor, obs.GV5);

        // Cards (strict No-SL: draw pile sorted canonically so draw order is NEVER leaked!)
        int slot = 0;
        if (inCombat)
        {
            foreach (var c in hand.Take(10))
            {
                if (slot++ >= MaxCards) break;
                obs.Cards.Add(new V4CardToken
                {
                    CardId = engine.Vocab.CardId(c.Id.ToString()),
                    Zone = 1,
                    Feats = EncodeCardSlot34(c, energy, inHand: true, pcs: pcs),
                });
            }
            var sortedDraw = drawPile
                .OrderBy(c => c.Id.ToString(), StringComparer.Ordinal)
                .ThenBy(c => c.IsUpgraded ? 1 : 0)
                .ThenBy(c => c.EnergyCost?.GetResolved() ?? 0);
            foreach (var c in sortedDraw.Take(24))
            {
                if (slot++ >= MaxCards) break;
                obs.Cards.Add(new V4CardToken
                {
                    CardId = engine.Vocab.CardId(c.Id.ToString()),
                    Zone = 2,
                    Feats = EncodeCardSlot34(c, energy, inHand: false, pcs: null),
                });
            }
            foreach (var c in discardPile.Take(14))
            {
                if (slot++ >= MaxCards) break;
                obs.Cards.Add(new V4CardToken
                {
                    CardId = engine.Vocab.CardId(c.Id.ToString()),
                    Zone = 3,
                    Feats = EncodeCardSlot34(c, energy, inHand: false, pcs: null),
                });
            }
            foreach (var c in exhaustPile.Take(8))
            {
                if (slot++ >= MaxCards) break;
                obs.Cards.Add(new V4CardToken
                {
                    CardId = engine.Vocab.CardId(c.Id.ToString()),
                    Zone = 4,
                    Feats = EncodeCardSlot34(c, energy, inHand: false, pcs: null),
                });
            }
        }
        else
        {
            foreach (var c in deck.Take(MaxCards))
            {
                obs.Cards.Add(new V4CardToken
                {
                    CardId = engine.Vocab.CardId(c.Id.ToString()),
                    Zone = 4,
                    Feats = EncodeCardSlot34(c, 3, inHand: false, pcs: null),
                });
            }
        }

        // Enemies (in combat) OR Act Boss Preview + v4.10 signature powers (outside combat)
        if (inCombat)
        {
            foreach (var e in enemies.Take(MaxEnemies))
            {
                var (dmg, hits, nonAtk) = GetEnemyIntentVals(e, playerCreatures);
                float ehp = e.CurrentHp;
                float emax = Math.Max(1f, e.MaxHp);
                var tok = new V4EnemyToken
                {
                    MonsterId = engine.Vocab.MonsterId(e.Monster?.Id.ToString()),
                    Feats = new[]
                    {
                        1f,
                        Math.Min(ehp, 300f) / 300f,
                        ehp / emax,
                        Math.Min(e.Block, 60f) / 60f,
                        Math.Min(dmg, 60f) / 60f,
                        Math.Min(hits, 6f) / 6f,
                        (e.Monster?.IntendsToAttack ?? false) ? 1f : 0f,
                        nonAtk,
                        Math.Min(GetPowerAmt(e.Powers, "VULNERABLE"), 5f) / 5f,
                        Math.Min(GetPowerAmt(e.Powers, "WEAK"), 5f) / 5f,
                        Math.Clamp(GetPowerAmt(e.Powers, "STRENGTH") / 15f, -1f, 1f),
                        enemies.Count == 1 ? 1f : 0f,
                    }
                };
                if (e.Powers != null)
                {
                    int pi = 0;
                    foreach (var pw in e.Powers)
                    {
                        if (pw == null || pi >= 4) break;
                        tok.PowerIds[pi] = engine.Vocab.PowerId(pw.Id.ToString());
                        tok.PowerAmts[pi] = Math.Clamp(pw.Amount / 15f, -2f, 2f);
                        pi++;
                    }
                }
                obs.Enemies.Add(tok);
            }
        }
        else
        {
            string bossEntry = "";
            try { bossEntry = runState.Act?.BossEncounter?.Id?.Entry?.ToUpperInvariant() ?? ""; } catch { }
            if (!string.IsNullOrEmpty(bossEntry))
            {
                string[] bossMids;
                if (MultiUnitBosses.TryGetValue(bossEntry, out var multi))
                {
                    bossMids = multi;
                }
                else
                {
                    string mkey = bossEntry.EndsWith("_BOSS", StringComparison.OrdinalIgnoreCase)
                        ? bossEntry[..^5] : bossEntry;
                    bossMids = new[] { "MONSTER." + mkey };
                }

                List<string>? sigPws = null;
                if (ActStrategyPlanner.Rules.Bosses.TryGetValue(bossEntry, out var bossRule))
                    sigPws = bossRule.SignaturePowers;

                foreach (var midStr in bossMids.Take(MaxEnemies))
                {
                    var tok = new V4EnemyToken
                    {
                        MonsterId = engine.Vocab.MonsterId(midStr),
                        Feats = new[] { 1f, 1f, 1f, 0f, 0f, 0f, 0f, 1f, 0f, 0f, 0f, bossMids.Length == 1 ? 1f : 0f },
                    };
                    if (sigPws != null)
                    {
                        for (int pi = 0; pi < Math.Min(4, sigPws.Count); pi++)
                        {
                            tok.PowerIds[pi] = engine.Vocab.PowerId(sigPws[pi]);
                            tok.PowerAmts[pi] = 1f;
                        }
                    }
                    obs.Enemies.Add(tok);
                }
            }
        }

        // Player powers (in combat)
        if (inCombat && player.Creature?.Powers != null)
        {
            foreach (var pw in player.Creature.Powers.Where(x => x != null).Take(MaxPlayerPowers))
            {
                obs.PlayerPowers.Add(new V4PowerToken
                {
                    PowerId = engine.Vocab.PowerId(pw.Id.ToString()),
                    Amount = Math.Clamp(pw.Amount / 15f, -2f, 2f),
                });
            }
        }

        // Relics
        foreach (var r in relics.Take(MaxRelics))
        {
            string rid = r.Id.ToString();
            int cnt = r.DisplayAmount;
            float cntF = cnt >= 0 ? cnt : 0f;
            bool isReady =
                (rid.Contains("PEN_NIB", StringComparison.OrdinalIgnoreCase) && cnt == 9)
                || (rid.Contains("NUNCHAKU", StringComparison.OrdinalIgnoreCase) && cnt >= 8)
                || (rid.Contains("HAPPY_FLOWER", StringComparison.OrdinalIgnoreCase) && cnt == 2)
                || ((rid.Contains("KUNAI", StringComparison.OrdinalIgnoreCase)
                     || rid.Contains("SHURIKEN", StringComparison.OrdinalIgnoreCase)
                     || rid.Contains("ORNAMENTAL_FAN", StringComparison.OrdinalIgnoreCase)) && cnt == 2);

            bool isHighRarity = r.Rarity is RelicRarity.Ancient or RelicRarity.Rare;
            if (!isHighRarity && engine.Meta.RelicRarities.TryGetValue(rid, out var rStr))
                isHighRarity = rStr is "Boss" or "Rare" or "Ancient";

            obs.Relics.Add(new V4RelicToken
            {
                RelicId = engine.Vocab.RelicId(rid),
                Feats = new[] { 1f, Math.Min(cntF, 15f) / 15f, isReady ? 1f : 0f, isHighRarity ? 1f : 0f },
            });
        }

        // Potions
        foreach (var pot in potions.Take(MaxPotions))
        {
            string pid = pot.Id.ToString();
            var prof = GetPotionProfile(engine, pot);
            float usable = ((prof.Usage == "CombatOnly" || prof.Usage == "AnyTime") && !prof.IsRevive) ? 1f : 0f;
            obs.Potions.Add(new V4PotionToken
            {
                PotionId = engine.Vocab.PotionId(pid),
                Feats = new[]
                {
                    1f,
                    usable,
                    Math.Min(prof.TierValue, 12f) / 12f,
                    Math.Min(prof.Damage, 40f) / 40f,
                    Math.Min(prof.Block, 30f) / 30f,
                    Math.Min(prof.Strength, 5f) / 5f,
                    Math.Min(prof.Energy, 3f) / 3f,
                    Math.Min(prof.UtilityCombatValue, 85f) / 85f,
                }
            });
        }

        return obs;
    }

    // ─── Read-Only Helpers ───

    private static bool IsCardPlayableNow(CardModel c, PlayerCombatState pcs, int energy)
    {
        try
        {
            if (!c.CanPlay(out _, out _)) return false;
            if (c.CurrentStarCost > 0 && pcs.Stars < c.CurrentStarCost) return false;
            bool isX = c.EnergyCost?.CostsX ?? false;
            int cost = c.EnergyCost?.GetResolved() ?? 0;
            return isX || cost <= energy;
        }
        catch { return false; }
    }

    private static List<Creature> GetHittableEnemies(CombatState? combatState)
    {
        var list = new List<Creature>();
        if (combatState?.Enemies == null) return list;
        foreach (var e in combatState.Enemies)
        {
            if (e != null && e.IsAlive && e.IsHittable && e.CurrentHp > 0)
                list.Add(e);
        }
        return list;
    }

    private static (float Damage, float Hits, float NonAtk) GetEnemyIntentVals(Creature e, IReadOnlyList<Creature>? playerCreatures)
    {
        float dmg = 0f, hits = 0f, nonAtk = 0f;
        try
        {
            var intents = e.Monster?.NextMove?.Intents;
            if (intents == null) return (0f, 0f, 0f);
            foreach (var intent in intents)
            {
                if (intent is AttackIntent atk && playerCreatures != null)
                {
                    dmg += atk.GetTotalDamage(playerCreatures, e);
                    hits += Math.Max(1, atk.Repeats);
                }
                else
                {
                    nonAtk = 1f;
                }
            }
        }
        catch { }
        return (dmg, hits, nonAtk);
    }

    private static float GetPowerAmt(IEnumerable<PowerModel>? powers, string exactKey)
    {
        if (powers == null) return 0f;
        string e1 = $"POWER.{exactKey}_POWER";
        string e2 = $"POWER.{exactKey}";
        string suf = $".{exactKey}_POWER";
        foreach (var pw in powers)
        {
            if (pw == null) continue;
            var pid = pw.Id.ToString().ToUpperInvariant();
            if (pid == e1 || pid == e2 || pid.EndsWith(suf, StringComparison.Ordinal))
                return pw.Amount;
        }
        return 0f;
    }

    private static float GetCardVar(CardModel c, params string[] names)
    {
        try
        {
            foreach (var n in names)
            {
                foreach (var dv in c.DynamicVars.Values)
                {
                    if (string.Equals(dv.Name, n, StringComparison.OrdinalIgnoreCase))
                        return (float)dv.BaseValue;
                }
            }
        }
        catch { }
        return 0f;
    }

    private static float[] EncodeCardBase28(CardModel c)
    {
        float cost = c.EnergyCost?.GetResolved() ?? 1;
        bool isX = c.EnergyCost?.CostsX ?? false;
        bool upgraded = c.IsUpgraded;
        float hits = Math.Max(1f, GetCardVar(c, "repeat", "hits"));
        float dmg = GetCardVar(c, "damage", "calculateddamage") * hits;
        float blk = GetCardVar(c, "block", "calculatedblock");
        float draw = GetCardVar(c, "cards", "carddraw", "draw");
        float energy = GetCardVar(c, "energy");
        float heal = GetCardVar(c, "heal");
        bool isAoe = c.TargetType is TargetType.AllEnemies or TargetType.RandomEnemy;
        bool vuln = GetCardVar(c, "vulnerablepower", "vulnerable") > 0;
        bool weak = GetCardVar(c, "weakpower", "weak") > 0;
        bool str = GetCardVar(c, "strengthpower", "strength") > 0;
        bool exhausts = c.Keywords?.Contains(CardKeyword.Exhaust) ?? false;
        bool isScaling = str || c.Type == CardType.Power;
        bool isCurseOrStatus = c.Type is CardType.Curse or CardType.Status;

        var v = new float[28];
        v[0] = Math.Min(Math.Max(cost, 0f), 5f) / 5f;
        v[1] = isX ? 1f : 0f;
        v[2] = upgraded ? 1f : 0f;
        v[3] = Math.Min(dmg, 40f) / 40f;
        v[4] = Math.Min(blk, 40f) / 40f;
        v[5] = Math.Min(draw, 5f) / 5f;
        v[6] = Math.Min(energy, 3f) / 3f;
        v[7] = Math.Min(heal, 15f) / 15f;
        v[8] = Math.Min(hits, 5f) / 5f;
        v[9] = isAoe ? 1f : 0f;
        v[10] = vuln ? 1f : 0f;
        v[11] = weak ? 1f : 0f;
        v[12] = str ? 1f : 0f;
        v[13] = exhausts ? 1f : 0f;
        v[14] = isScaling ? 1f : 0f;
        v[15] = isCurseOrStatus ? 1f : 0f;

        v[16] = c.Type == CardType.Attack ? 1f : 0f;
        v[17] = c.Type == CardType.Skill ? 1f : 0f;
        v[18] = c.Type == CardType.Power ? 1f : 0f;
        v[19] = c.Type == CardType.Status ? 1f : 0f;
        v[20] = c.Type == CardType.Curse ? 1f : 0f;

        v[21] = c.Rarity == CardRarity.Basic ? 1f : 0f;
        v[22] = c.Rarity == CardRarity.Common ? 1f : 0f;
        v[23] = c.Rarity == CardRarity.Uncommon ? 1f : 0f;
        v[24] = c.Rarity == CardRarity.Rare ? 1f : 0f;
        v[25] = c.Rarity is CardRarity.Event or CardRarity.Quest or CardRarity.Token ? 1f : 0f;
        v[26] = c.Rarity == CardRarity.Curse ? 1f : 0f;
        v[27] = c.Rarity == CardRarity.Status ? 1f : 0f;
        return v;
    }

    private static float[] EncodeCardSlot34(CardModel c, int energy, bool inHand, PlayerCombatState? pcs)
    {
        var base28 = EncodeCardBase28(c);
        var f = new float[34];
        Array.Copy(base28, 0, f, 0, 28);

        float liveCost = c.EnergyCost?.GetResolved() ?? 1;
        float liveDmg = GetCardVar(c, "calculateddamage", "damage");
        float liveBlk = GetCardVar(c, "calculatedblock", "block");
        bool canPlay = inHand && pcs != null && IsCardPlayableNow(c, pcs, energy);
        bool hasEnch = c.Enchantment != null;
        float enchAmt = 0f;
        if (hasEnch)
        {
            try { enchAmt = Math.Min(Math.Max(c.Enchantment!.Amount, 0), 10f) / 10f; } catch { }
        }

        f[28] = canPlay ? 1f : 0f;
        f[29] = Math.Min(Math.Max(liveCost, 0f), 5f) / 5f;
        f[30] = Math.Min(liveDmg, 40f) / 40f;
        f[31] = Math.Min(liveBlk, 40f) / 40f;
        f[32] = hasEnch ? 1f : 0f;
        f[33] = enchAmt;
        return f;
    }

    private static V4PotionProfile GetPotionProfile(EntityPolicyEngine engine, PotionModel pot)
    {
        var pid = pot.Id.ToString();
        if (engine.Meta.Potions.TryGetValue(pid, out var prof))
            return prof;

        // Patch-safe fallback for any newly added potion
        return new V4PotionProfile
        {
            Usage = pot.Usage.ToString(),
            TargetType = pot.TargetType.ToString(),
            TierValue = pot.Rarity == PotionRarity.Rare ? 7.5f : (pot.Rarity == PotionRarity.Uncommon ? 5.5f : 3.5f),
            UtilityCombatValue = 22f,
        };
    }

    private static (float Elites, float Rests, float Shops, float Treasures) CountMapBranch(MapPoint start)
    {
        var visited = new HashSet<MapCoord>();
        var stack = new Stack<MapPoint>();
        stack.Push(start);
        int elites = 0, rests = 0, shops = 0, treas = 0;
        while (stack.Count > 0)
        {
            var cur = stack.Pop();
            if (cur == null || !visited.Add(cur.coord)) continue;
            switch (cur.PointType)
            {
                case MapPointType.Elite: elites++; break;
                case MapPointType.RestSite: rests++; break;
                case MapPointType.Shop: shops++; break;
                case MapPointType.Treasure: treas++; break;
            }
            if (cur.Children != null)
            {
                foreach (var ch in cur.Children)
                    if (ch != null && !visited.Contains(ch.coord)) stack.Push(ch);
            }
        }
        return (Math.Min(elites, 6) / 6f, Math.Min(rests, 6) / 6f, Math.Min(shops, 4) / 4f, Math.Min(treas, 2) / 2f);
    }

    private static (int MinElites, int MinHardMobs, int MaxRests, int MaxUnknowns, int DistRest, int DistElite) ComputeMapPathDp(MapPoint start)
    {
        var memo = new Dictionary<MapCoord, (int, int, int, int, int, int)>();
        var visiting = new HashSet<MapCoord>();

        (int, int, int, int, int, int) Dfs(MapPoint cur)
        {
            if (memo.TryGetValue(cur.coord, out var cached)) return cached;
            if (!visiting.Add(cur.coord)) return (0, 0, 0, 0, 99, 99);

            int isEl = cur.PointType == MapPointType.Elite ? 1 : 0;
            int isHm = (cur.PointType == MapPointType.Monster && cur.coord.row >= 4) ? 1 : 0;
            int isRs = cur.PointType == MapPointType.RestSite ? 1 : 0;
            int isUk = cur.PointType == MapPointType.Unknown ? 1 : 0;

            (int, int, int, int, int, int) res;
            var children = cur.Children;
            if (children == null || children.Count == 0)
            {
                res = (isEl, isHm, isRs, isUk, isRs > 0 ? 0 : 99, isEl > 0 ? 0 : 99);
            }
            else
            {
                int minEl = int.MaxValue, minHm = int.MaxValue, maxRs = 0, maxUk = 0, bestDRs = 99, bestDEl = 99;
                bool any = false;
                foreach (var ch in children)
                {
                    if (ch == null) continue;
                    any = true;
                    var cr = Dfs(ch);
                    if (cr.Item1 < minEl) minEl = cr.Item1;
                    if (cr.Item2 < minHm) minHm = cr.Item2;
                    if (cr.Item3 > maxRs) maxRs = cr.Item3;
                    if (cr.Item4 > maxUk) maxUk = cr.Item4;
                    if (cr.Item5 < bestDRs) bestDRs = cr.Item5;
                    if (cr.Item6 < bestDEl) bestDEl = cr.Item6;
                }
                if (!any)
                {
                    res = (isEl, isHm, isRs, isUk, isRs > 0 ? 0 : 99, isEl > 0 ? 0 : 99);
                }
                else
                {
                    int dRs = isRs > 0 ? 0 : Math.Min(99, 1 + bestDRs);
                    int dEl = isEl > 0 ? 0 : Math.Min(99, 1 + bestDEl);
                    res = (isEl + minEl, isHm + minHm, isRs + maxRs, isUk + maxUk, dRs, dEl);
                }
            }
            visiting.Remove(cur.coord);
            memo[cur.coord] = res;
            return res;
        }

        return Dfs(start);
    }

    private static (float ElitePressure, float ConsecFightsNorm) ComputeRestSiteMapContext(RunState runState)
    {
        var map = runState.Map;
        if (map == null || !runState.CurrentMapCoord.HasValue) return (0f, 0f);
        var cur = map.GetPoint(runState.CurrentMapCoord.Value);
        if (cur?.Children == null) return (0f, 0f);
        var children = cur.Children.Where(ch => ch != null).ToList();
        if (children.Count == 0) return (0f, 0f);

        var memoFe = new Dictionary<MapCoord, bool>();
        var visFe = new HashSet<MapCoord>();
        bool MustEliteBeforeRest(MapPoint pt)
        {
            if (memoFe.TryGetValue(pt.coord, out var c)) return c;
            if (!visFe.Add(pt.coord)) return false;
            bool res;
            if (pt.PointType == MapPointType.RestSite) res = false;
            else if (pt.PointType == MapPointType.Elite) res = true;
            else
            {
                var chs = pt.Children?.Where(x => x != null).ToList();
                res = chs != null && chs.Count > 0 && chs.All(MustEliteBeforeRest);
            }
            visFe.Remove(pt.coord);
            memoFe[pt.coord] = res;
            return res;
        }

        bool isLastBeforeForcedElite = children.All(MustEliteBeforeRest);
        bool anyNextElite = children.Any(ch => ch.PointType == MapPointType.Elite);
        float elitePress = isLastBeforeForcedElite ? 1f : (anyNextElite ? 0.6f : 0f);

        var memoCf = new Dictionary<MapCoord, int>();
        var visCf = new HashSet<MapCoord>();
        int MinConsecFights(MapPoint pt)
        {
            if (memoCf.TryGetValue(pt.coord, out var c)) return c;
            if (!visCf.Add(pt.coord)) return 0;
            int res = 0;
            if (pt.PointType == MapPointType.Monster || pt.PointType == MapPointType.Elite)
            {
                var chs = pt.Children?.Where(x => x != null).ToList();
                int sub = (chs != null && chs.Count > 0) ? chs.Min(MinConsecFights) : 0;
                res = 1 + sub;
            }
            visCf.Remove(pt.coord);
            memoCf[pt.coord] = res;
            return res;
        }

        int minCf = children.Min(MinConsecFights);
        return (elitePress, Math.Min(minCf, 4) / 4f);
    }

    private static float[] Pad16(params float[] vals)
    {
        var f = new float[16];
        Array.Copy(vals, 0, f, 0, Math.Min(vals.Length, 16));
        return f;
    }

    private static float[] Pad12(params float[] vals)
    {
        var f = new float[12];
        Array.Copy(vals, 0, f, 0, Math.Min(vals.Length, 12));
        return f;
    }

    private static float[] BuildCardCombatSelectActV5(CardModel c, bool isPower, bool hasDraw)
    {
        string cid = c.Id.ToString();
        string entry = c.Id.Entry ?? "";
        return Pad12(
            (UnblockableCurses.Contains(cid) || UnblockableCurses.Contains(entry)) ? 1f : 0f,
            (EternalCurses.Contains(cid) || EternalCurses.Contains(entry)) ? 1f : 0f,
            (EotDmgStatuses.Contains(cid) || EotDmgStatuses.Contains(entry)) ? 1f : 0f,
            isPower ? 1f : 0f,
            hasDraw ? 1f : 0f);
    }

    private static (float IsPreBoss, float FlToBoss, float RemEl, float RemRs, float RemSh) ComputeMapLookahead(
        RunState runState, float floor)
    {
        float flToBossFallback = Math.Max(0f, 16f - floor) / 16f;
        try
        {
            var map = runState.Map;
            if (map == null)
                return (floor >= 15f ? 1f : 0f, flToBossFallback, 0f, 0f, 0f);

            int maxRow = 15;
            for (int r = 17; r >= 0; r--)
            {
                var rowPts = map.GetPointsInRow(r);
                if (rowPts != null && rowPts.Any())
                {
                    maxRow = r;
                    break;
                }
            }

            if (runState.CurrentMapCoord.HasValue)
            {
                var cur = map.GetPoint(runState.CurrentMapCoord.Value);
                if (cur != null)
                {
                    var children = cur.Children?.Where(ch => ch != null).ToList() ?? new List<MapPoint>();
                    bool isPre = children.Count == 0
                        || children.Any(ch => ch.PointType == MapPointType.Boss)
                        || cur.coord.row >= Math.Max(13, maxRow - 1);

                    var visited = new HashSet<MapCoord>();
                    var stack = new Stack<MapPoint>(children);
                    int elites = 0, rests = 0, shops = 0;
                    while (stack.Count > 0)
                    {
                        var nd = stack.Pop();
                        if (nd == null || !visited.Add(nd.coord)) continue;
                        switch (nd.PointType)
                        {
                            case MapPointType.Elite: elites++; break;
                            case MapPointType.RestSite: rests++; break;
                            case MapPointType.Shop: shops++; break;
                        }
                        if (nd.Children != null)
                        {
                            foreach (var ch in nd.Children)
                                if (ch != null && !visited.Contains(ch.coord)) stack.Push(ch);
                        }
                    }

                    float remRows = Math.Max(0f, maxRow - cur.coord.row) / Math.Max(1f, maxRow);
                    return (
                        isPre ? 1f : 0f,
                        remRows,
                        Math.Min(elites, 5) / 5f,
                        Math.Min(rests, 4) / 4f,
                        Math.Min(shops, 3) / 3f);
                }
            }

            // Fallback: count remaining nodes strictly above current floor row
            int curRowEst = Math.Max(0, (int)floor - 1);
            bool isPreFb = curRowEst >= Math.Max(13, maxRow - 1);
            int fbElites = 0, fbRests = 0, fbShops = 0;
            for (int r = curRowEst + 1; r <= maxRow; r++)
            {
                var rowPts = map.GetPointsInRow(r);
                if (rowPts == null) continue;
                foreach (var nd in rowPts)
                {
                    if (nd == null) continue;
                    switch (nd.PointType)
                    {
                        case MapPointType.Elite: fbElites++; break;
                        case MapPointType.RestSite: fbRests++; break;
                        case MapPointType.Shop: fbShops++; break;
                    }
                }
            }
            return (
                isPreFb ? 1f : 0f,
                flToBossFallback,
                Math.Min(fbElites, 8) / 8f,
                Math.Min(fbRests, 6) / 6f,
                Math.Min(fbShops, 4) / 4f);
        }
        catch
        {
            return (floor >= 15f ? 1f : 0f, flToBossFallback, 0f, 0f, 0f);
        }
    }

    private static V5MacroInfo ComputeV5Context(
        RunState runState,
        IReadOnlyList<CardModel> deck,
        IReadOnlyList<RelicModel> relics,
        float hp,
        float maxHp,
        float gold,
        float act,
        float floor,
        float[] gv5Out)
    {
        int nDeck = Math.Max(1, deck.Count);
        int nBasic = 0, nCurseStatus = 0, nUpgraded = 0, nPowers = 0, nDraw = 0;
        int nUnupPowerRare = 0, nUnupNonbasic = 0, nUnupDraw = 0;

        foreach (var c in deck)
        {
            bool up = c.IsUpgraded;
            bool isBasic = c.Rarity == CardRarity.Basic;
            if (isBasic && !up) nBasic++;
            if (c.Type is CardType.Curse or CardType.Status) nCurseStatus++;
            if (up) nUpgraded++;
            if (c.Type == CardType.Power) nPowers++;
            bool hasDraw = GetCardVar(c, "cards", "carddraw", "draw") > 0f;
            if (hasDraw) nDraw++;
            if (!up && c.Type is not (CardType.Curse or CardType.Status))
            {
                if (!isBasic)
                {
                    nUnupNonbasic++;
                    if (c.Type == CardType.Power || c.Rarity == CardRarity.Rare) nUnupPowerRare++;
                    if (hasDraw) nUnupDraw++;
                }
            }
        }

        float hasActiveMawBank = 0f, candleLowCharge = 0f;
        float hasPantograph = 0f, hasMiniTent = 0f, hasSozu = 0f, hasEcto = 0f;
        float hasPaelsWing = 0f, hasRegalPillow = 0f, hasShopDiscount = 0f;
        bool hasStoneHumidifier = false, hasDreamCatcher = false, hasTinyMailbox = false;

        foreach (var r in relics)
        {
            string rid = r.Id.ToString().ToUpperInvariant();
            bool isUsed = r.IsUsedUp || r.IsMelted;
            if (rid.Contains("MAW_BANK") && !isUsed) hasActiveMawBank = 1f;
            if (rid.Contains("PUMPKIN_CANDLE") && r.DisplayAmount >= 0 && r.DisplayAmount <= 1) candleLowCharge = 1f;
            if (rid.Contains("PANTOGRAPH")) hasPantograph = 1f;
            if (rid.Contains("MINIATURE_TENT")) hasMiniTent = 1f;
            if (rid.Contains("SOZU")) hasSozu = 1f;
            if (rid.Contains("ECTOPLASM")) hasEcto = 1f;
            if (rid.Contains("PAELS_WING")) hasPaelsWing = 1f;
            if (rid.Contains("REGAL_PILLOW")) hasRegalPillow = 1f;
            if (rid.Contains("MEMBERSHIP_CARD") || rid.Contains("THE_COURIER")) hasShopDiscount = 1f;
            if (rid.Contains("STONE_HUMIDIFIER")) hasStoneHumidifier = true;
            if (rid.Contains("DREAM_CATCHER")) hasDreamCatcher = true;
            if (rid.Contains("TINY_MAILBOX")) hasTinyMailbox = true;
        }

        float sleepSyn = hasRegalPillow
            + (hasStoneHumidifier ? 1f : 0f)
            + (hasDreamCatcher ? 1f : 0f)
            + ((hasTinyMailbox && hasSozu < 0.5f) ? 1f : 0f);

        var (isPreBoss, flToBoss, remEl, remRs, remSh) = ComputeMapLookahead(runState, floor);

        float basicRatio = nBasic / (float)nDeck;
        float curseRatio = nCurseStatus / (float)nDeck;
        float upRatio = nUpgraded / (float)nDeck;
        float deckBloat = Math.Min(Math.Max(0f, deck.Count - 18f) / 20f, 1f);

        gv5Out[0] = Math.Min(nBasic, 12) / 12f;
        gv5Out[1] = basicRatio;
        gv5Out[2] = curseRatio;
        gv5Out[3] = upRatio;
        gv5Out[4] = Math.Min(nPowers, 8) / 8f;
        gv5Out[5] = Math.Min(nDraw, 8) / 8f;
        gv5Out[6] = deckBloat;
        gv5Out[7] = isPreBoss;
        gv5Out[8] = flToBoss;
        gv5Out[9] = remEl;
        gv5Out[10] = remRs;
        gv5Out[11] = remSh;
        gv5Out[12] = hasPantograph;
        gv5Out[13] = hasMiniTent;
        gv5Out[14] = hasActiveMawBank;
        gv5Out[15] = (hasSozu > 0.5f || hasEcto > 0.5f) ? 1f : 0f;

        return new V5MacroInfo
        {
            Act = act,
            DeckLen = deck.Count,
            Hp = hp,
            MaxHp = maxHp,
            HpRatio = hp / maxHp,
            Gold = gold,
            NBasic = nBasic,
            BasicRatio = basicRatio,
            NCurseStatus = nCurseStatus,
            DeckBloat = deckBloat,
            NUnupPowerRare = nUnupPowerRare,
            NUnupNonbasic = nUnupNonbasic,
            NUnupDraw = nUnupDraw,
            NPowers = nPowers,
            NDraw = nDraw,
            IsPreBoss = isPreBoss,
            RemElites = remEl,
            RemRests = remRs,
            HasPantograph = hasPantograph,
            HasMiniTent = hasMiniTent,
            HasActiveMawBank = hasActiveMawBank,
            HasPaelsWing = hasPaelsWing,
            HasRegalPillow = hasRegalPillow,
            HasShopDiscount = hasShopDiscount,
            SleepSyn = sleepSyn,
            CandleLowCharge = candleLowCharge,
        };
    }

    internal static string SafeCardTitle(CardModel c)
    {
        try { return string.IsNullOrWhiteSpace(c.Title) ? c.Id.Entry : c.Title; }
        catch { return c.Id.Entry; }
    }

    internal static string SafeMonsterTitle(Creature e)
    {
        try
        {
            var t = AncientBlessingEvaluator.SafeLoc(e.Monster?.Title);
            if (!string.IsNullOrWhiteSpace(t)) return t;
            return e.Monster?.Id.Entry ?? "敌人";
        }
        catch { return e.Monster?.Id.Entry ?? "敌人"; }
    }

    internal static string SafePotionTitle(PotionModel p)
    {
        try
        {
            var t = AncientBlessingEvaluator.SafeLoc(p.Title);
            if (!string.IsNullOrWhiteSpace(t)) return t;
            return p.Id.Entry;
        }
        catch { return p.Id.Entry; }
    }
}
