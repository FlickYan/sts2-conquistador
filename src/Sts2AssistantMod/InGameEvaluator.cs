using MegaCrit.Sts2.Core.Entities.Cards;
using MegaCrit.Sts2.Core.Entities.Players;
using MegaCrit.Sts2.Core.Models;
using MegaCrit.Sts2.Core.Runs;

namespace Sts2AssistantMod;

public sealed record DeckEvalResult(
    double ExpectedWinRate,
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
    Dictionary<string, double> DimDeltas
);

/// <summary>
/// Pure C# version-adaptive Dynamic Deck Evaluator running directly on live STS2 models.
/// Reads live DynamicVars, Keywords, Rarity, TargetType, and EnergyCost with zero hardcoded card tables.
/// Ready to load exported Neural Value weights once Phase 3 checkpoints are exported.
/// </summary>
public static class InGameEvaluator
{
    private static double Sigmoid(double x) => x >= 0 ? 1.0 / (1.0 + Math.Exp(-x)) : Math.Exp(x) / (1.0 + Math.Exp(x));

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

    public static DeckEvalResult EvaluateDeck(RunState runState, Player player, IReadOnlyList<CardModel> deck)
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

        var ideal = 16.0 + 4.0 * Math.Max(0, act - 1);
        var bloat = Math.Max(0.0, (n - ideal) / 18.0);
        var norm = Math.Sqrt(n / 12.0);

        var dims = new Dictionary<string, double>
        {
            ["frontload"] = Sigmoid((sums["frontload"] / norm) * 0.55 - 1.15 - 0.5 * bloat),
            ["aoe"] = Sigmoid((sums["aoe"] / Math.Max(1.0, norm * 0.8)) * 0.9 - 0.85),
            ["defense"] = Sigmoid((sums["defense"] / norm) * 0.60 - 1.15 - 0.5 * bloat),
            ["cycle"] = Sigmoid((sums["cycle"] / norm) * 0.85 - 0.55 - 0.6 * bloat - 0.08 * Math.Max(0, highCost - 4)),
            ["scaling"] = Sigmoid((sums["scaling"] / Math.Max(1.0, norm * 0.85)) * 0.70 - 1.05),
            ["boss_tech"] = Sigmoid((sums["boss_tech"] / Math.Max(1.0, norm * 0.85)) * 0.60 - 1.10),
        };

        var deckScore = act <= 1
            ? dims["frontload"] * 0.34 + dims["aoe"] * 0.14 + dims["defense"] * 0.24 + dims["cycle"] * 0.12 + dims["scaling"] * 0.10 + dims["boss_tech"] * 0.06
            : act == 2
                ? dims["frontload"] * 0.18 + dims["aoe"] * 0.22 + dims["defense"] * 0.24 + dims["cycle"] * 0.16 + dims["scaling"] * 0.12 + dims["boss_tech"] * 0.08
                : dims["frontload"] * 0.10 + dims["aoe"] * 0.12 + dims["defense"] * 0.22 + dims["cycle"] * 0.16 + dims["scaling"] * 0.22 + dims["boss_tech"] * 0.18;

        var hp = player.Creature?.CurrentHp ?? 64;
        var maxHp = Math.Max(1, player.Creature?.MaxHp ?? 80);
        var hpRatio = (double)hp / maxHp;
        var relicScore = Math.Min(0.28, (player.Relics?.Count ?? 0) * 0.028);
        var potScore = Math.Min(0.10, (player.Potions?.Count(p => p != null) ?? 0) * 0.04);
        var goldScore = Math.Min(0.08, player.Gold / 2500.0);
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

        return new DeckEvalResult(Sigmoid(logit), dims);
    }

    public static (DeckEvalResult BaseEval, List<CardOptionRating> Ratings) RateCardOptions(
        RunState runState,
        Player player,
        IEnumerable<CardModel> options,
        RatingFormatter formatter)
    {
        var baseDeck = player.Deck?.Cards?.Where(c => c != null).ToList() ?? new List<CardModel>();
        var baseEval = EvaluateDeck(runState, player, baseDeck);
        var list = new List<CardOptionRating>();

        foreach (var card in options)
        {
            var candDeck = new List<CardModel>(baseDeck.Count + 1);
            candDeck.AddRange(baseDeck);
            candDeck.Add(card);
            var ev = EvaluateDeck(runState, player, candDeck);
            var dwr = ev.ExpectedWinRate - baseEval.ExpectedWinRate;
            var tier = formatter.Classify(dwr);
            var badge = formatter.FormatBadge(dwr);
            var deltas = new Dictionary<string, double>();
            foreach (var kv in baseEval.Dimensions)
                deltas[kv.Key] = ev.Dimensions[kv.Key] - kv.Value;

            string title;
            try { title = string.IsNullOrWhiteSpace(card.Title) ? card.Id.Entry : card.Title; }
            catch { title = card.Id.Entry; }

            list.Add(new CardOptionRating(
                card.Id.ToString(),
                title,
                dwr,
                tier.Grade,
                tier.Slang,
                badge,
                tier.ColorHex,
                deltas));
        }
        return (baseEval, list);
    }
}
