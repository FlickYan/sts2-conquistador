using System.Text.Json;
using System.Text.RegularExpressions;
using MegaCrit.Sts2.Core.Entities.Cards;
using MegaCrit.Sts2.Core.Models;

namespace Sts2Headless;

/// <summary>
/// Exports a complete versioned metadata snapshot from live STS2 ModelDb + localization tables.
/// Designed to survive game updates: re-run after each Steam patch and diff against previous versions
/// to detect numerical/effect/pool/mode changes automatically.
/// </summary>
internal static class MetadataExporter
{
    private static readonly Regex BbCodeRegex = new(@"\[/?[a-zA-Z_][a-zA-Z0-9_=]*\]", RegexOptions.Compiled);

    public static int Export(string outputPath)
    {
        var sim = new RunSimulator();
        // Trigger ModelDb + LocManager initialization via public helper
        sim.InitializeForMetadataExport();

        var repoRoot = ResolveRepoRoot();
        var eng = LoadLocDir(Path.Combine(repoRoot, "gamebin", "localization_eng"));
        var zhs = LoadLocDir(Path.Combine(repoRoot, "gamebin", "localization_zhs"));

        Dictionary<string, object?>? releaseInfo = null;
        var releasePath = Path.Combine(repoRoot, "gamebin", "release_info.json");
        if (File.Exists(releasePath))
        {
            releaseInfo = JsonSerializer.Deserialize<Dictionary<string, object?>>(File.ReadAllText(releasePath));
        }

        string? Loc(Dictionary<string, Dictionary<string, string>> dict, string table, string key)
        {
            if (dict.TryGetValue(table, out var t) && t.TryGetValue(key, out var val))
                return BbCodeRegex.Replace(val, "");
            return null;
        }

        // 1. Cards (base + upgraded stats/cost/keywords)
        var cards = new List<Dictionary<string, object?>>();
        foreach (var card in ModelDb.AllCards.OrderBy(c => c.Id.Entry, StringComparer.Ordinal))
        {
            try
            {
                var entry = card.Id.Entry;
                var baseVars = ExtractDynamicVars(card.DynamicVars);
                var baseKws = card.Keywords?.Where(k => k != CardKeyword.None).Select(k => k.ToString()).OrderBy(x => x).ToList() ?? new();

                int? upgradedCost = null;
                Dictionary<string, double>? upgradedVars = null;
                List<string>? upgradedKws = null;
                try
                {
                    var clone = (CardModel)card.ToMutable();
                    clone.UpgradeInternal();
                    clone.FinalizeUpgradeInternal();
                    upgradedCost = clone.EnergyCost?.GetResolved();
                    upgradedVars = ExtractDynamicVars(clone.DynamicVars);
                    upgradedKws = clone.Keywords?.Where(k => k != CardKeyword.None).Select(k => k.ToString()).OrderBy(x => x).ToList() ?? new();
                }
                catch { }

                cards.Add(new Dictionary<string, object?>
                {
                    ["id"] = card.Id.ToString(),
                    ["entry"] = entry,
                    ["pool"] = card.Pool?.Id.Entry ?? "NONE",
                    ["type"] = card.Type.ToString(),
                    ["rarity"] = card.Rarity.ToString(),
                    ["target_type"] = card.TargetType.ToString(),
                    ["cost"] = card.EnergyCost?.GetResolved() ?? 0,
                    ["is_x_cost"] = card.EnergyCost?.CostsX ?? false,
                    ["star_cost"] = card.CanonicalStarCost,
                    ["keywords"] = baseKws,
                    ["vars"] = baseVars,
                    ["upgraded_cost"] = upgradedCost,
                    ["upgraded_keywords"] = upgradedKws,
                    ["upgraded_vars"] = upgradedVars,
                    ["is_allowed_in_blitz"] = card.IsAllowedInBlitz,
                    ["multiplayer_constraint"] = card.MultiplayerConstraint.ToString(),
                    ["title_en"] = Loc(eng, "cards", entry + ".title") ?? entry,
                    ["title_zh"] = Loc(zhs, "cards", entry + ".title"),
                    ["desc_en"] = Loc(eng, "cards", entry + ".description"),
                    ["desc_zh"] = Loc(zhs, "cards", entry + ".description"),
                });
            }
            catch { }
        }

        // 2. Relics
        var relics = new List<Dictionary<string, object?>>();
        foreach (var relic in ModelDb.AllRelics.OrderBy(r => r.Id.Entry, StringComparer.Ordinal))
        {
            try
            {
                var entry = relic.Id.Entry;
                relics.Add(new Dictionary<string, object?>
                {
                    ["id"] = relic.Id.ToString(),
                    ["entry"] = entry,
                    ["pool"] = relic.Pool?.Id.Entry ?? "SHARED",
                    ["rarity"] = relic.Rarity.ToString(),
                    ["merchant_cost"] = relic.MerchantCost,
                    ["is_tradable"] = relic.IsTradable,
                    ["is_allowed_in_shops"] = relic.IsAllowedInShops,
                    ["has_upon_pickup"] = relic.HasUponPickupEffect,
                    ["vars"] = ExtractDynamicVars(relic.DynamicVars),
                    ["title_en"] = Loc(eng, "relics", entry + ".title") ?? entry,
                    ["title_zh"] = Loc(zhs, "relics", entry + ".title"),
                    ["desc_en"] = Loc(eng, "relics", entry + ".description"),
                    ["desc_zh"] = Loc(zhs, "relics", entry + ".description"),
                });
            }
            catch { }
        }

        // 3. Potions
        var potions = new List<Dictionary<string, object?>>();
        foreach (var potion in ModelDb.AllPotions.OrderBy(p => p.Id.Entry, StringComparer.Ordinal))
        {
            try
            {
                var entry = potion.Id.Entry;
                potions.Add(new Dictionary<string, object?>
                {
                    ["id"] = potion.Id.ToString(),
                    ["entry"] = entry,
                    ["pool"] = potion.Pool?.Id.Entry ?? "SHARED",
                    ["rarity"] = potion.Rarity.ToString(),
                    ["usage"] = potion.Usage.ToString(),
                    ["target_type"] = potion.TargetType.ToString(),
                    ["vars"] = ExtractDynamicVars(potion.DynamicVars),
                    ["title_en"] = Loc(eng, "potions", entry + ".title") ?? entry,
                    ["title_zh"] = Loc(zhs, "potions", entry + ".title"),
                    ["desc_en"] = Loc(eng, "potions", entry + ".description"),
                    ["desc_zh"] = Loc(zhs, "potions", entry + ".description"),
                });
            }
            catch { }
        }

        // 4. Powers
        var powers = new List<Dictionary<string, object?>>();
        foreach (var power in ModelDb.AllPowers.OrderBy(p => p.Id.Entry, StringComparer.Ordinal))
        {
            try
            {
                var entry = power.Id.Entry;
                powers.Add(new Dictionary<string, object?>
                {
                    ["id"] = power.Id.ToString(),
                    ["entry"] = entry,
                    ["type"] = power.Type.ToString(),
                    ["stack_type"] = power.StackType.ToString(),
                    ["allow_negative"] = power.AllowNegative,
                    ["scales_in_multiplayer"] = power.ShouldScaleInMultiplayer,
                    ["title_en"] = Loc(eng, "powers", entry + ".title") ?? entry,
                    ["title_zh"] = Loc(zhs, "powers", entry + ".title"),
                    ["desc_en"] = Loc(eng, "powers", entry + ".description"),
                    ["desc_zh"] = Loc(zhs, "powers", entry + ".description"),
                });
            }
            catch { }
        }

        // 5. Monsters & Encounters
        var monsters = new List<Dictionary<string, object?>>();
        foreach (var m in ModelDb.Monsters.OrderBy(x => x.Id.Entry, StringComparer.Ordinal))
        {
            var entry = m.Id.Entry;
            monsters.Add(new Dictionary<string, object?>
            {
                ["id"] = m.Id.ToString(),
                ["entry"] = entry,
                ["min_hp"] = m.MinInitialHp,
                ["max_hp"] = m.MaxInitialHp,
                ["name_en"] = Loc(eng, "monsters", entry + ".name") ?? entry,
                ["name_zh"] = Loc(zhs, "monsters", entry + ".name"),
            });
        }

        var encounters = new List<Dictionary<string, object?>>();
        foreach (var enc in ModelDb.AllEncounters.OrderBy(x => x.Id.Entry, StringComparer.Ordinal))
        {
            var entry = enc.Id.Entry;
            encounters.Add(new Dictionary<string, object?>
            {
                ["id"] = enc.Id.ToString(),
                ["entry"] = entry,
                ["room_type"] = enc.RoomType.ToString(),
                ["is_weak"] = enc.IsWeak,
                ["name_en"] = Loc(eng, "encounters", entry + ".title") ?? entry,
                ["name_zh"] = Loc(zhs, "encounters", entry + ".title"),
            });
        }

        // 6. Events & Characters & Acts
        var events = new List<Dictionary<string, object?>>();
        foreach (var ev in ModelDb.AllEvents.OrderBy(x => x.Id.Entry, StringComparer.Ordinal))
        {
            var entry = ev.Id.Entry;
            events.Add(new Dictionary<string, object?>
            {
                ["id"] = ev.Id.ToString(),
                ["entry"] = entry,
                ["title_en"] = Loc(eng, "events", entry + ".title") ?? entry,
                ["title_zh"] = Loc(zhs, "events", entry + ".title"),
            });
        }

        var characters = new List<Dictionary<string, object?>>();
        foreach (var ch in ModelDb.AllCharacters.OrderBy(x => x.Id.Entry, StringComparer.Ordinal))
        {
            var entry = ch.Id.Entry;
            List<string> startingDeck = new();
            try { startingDeck = ch.StartingDeck?.Select(c => c.Id.ToString()).ToList() ?? new(); } catch { }
            List<string> startingRelics = new();
            try { startingRelics = ch.StartingRelics?.Select(r => r.Id.ToString()).ToList() ?? new(); } catch { }
            characters.Add(new Dictionary<string, object?>
            {
                ["id"] = ch.Id.ToString(),
                ["entry"] = entry,
                ["starting_hp"] = ch.StartingHp,
                ["starting_gold"] = ch.StartingGold,
                ["max_energy"] = ch.MaxEnergy,
                ["base_orb_slots"] = ch.BaseOrbSlotCount,
                ["starting_deck"] = startingDeck,
                ["starting_relics"] = startingRelics,
                ["card_pool"] = ch.CardPool?.Id.Entry,
                ["relic_pool"] = ch.RelicPool?.Id.Entry,
                ["potion_pool"] = ch.PotionPool?.Id.Entry,
                ["title_en"] = Loc(eng, "characters", entry + ".title") ?? entry,
                ["title_zh"] = Loc(zhs, "characters", entry + ".title"),
            });
        }

        var snapshot = new Dictionary<string, object?>
        {
            ["schema_version"] = "1.0",
            ["exported_at_utc"] = DateTime.UtcNow.ToString("O"),
            ["release_info"] = releaseInfo,
            ["counts"] = new Dictionary<string, int>
            {
                ["cards"] = cards.Count,
                ["relics"] = relics.Count,
                ["potions"] = potions.Count,
                ["powers"] = powers.Count,
                ["monsters"] = monsters.Count,
                ["encounters"] = encounters.Count,
                ["events"] = events.Count,
                ["characters"] = characters.Count,
            },
            ["characters"] = characters,
            ["cards"] = cards,
            ["relics"] = relics,
            ["potions"] = potions,
            ["powers"] = powers,
            ["monsters"] = monsters,
            ["encounters"] = encounters,
            ["events"] = events,
        };

        var fullOut = Path.GetFullPath(outputPath);
        Directory.CreateDirectory(Path.GetDirectoryName(fullOut)!);
        var json = JsonSerializer.Serialize(snapshot, new JsonSerializerOptions
        {
            WriteIndented = true,
            Encoder = System.Text.Encodings.Web.JavaScriptEncoder.UnsafeRelaxedJsonEscaping,
        });
        File.WriteAllText(fullOut, json);

        Console.Error.WriteLine(
            $"[META] Exported {cards.Count} cards, {relics.Count} relics, {potions.Count} potions, " +
            $"{powers.Count} powers, {monsters.Count} monsters, {encounters.Count} encounters, {events.Count} events -> {fullOut}");
        return 0;
    }

    private static Dictionary<string, double> ExtractDynamicVars(dynamic? varSet)
    {
        var result = new Dictionary<string, double>();
        if (varSet == null) return result;
        try
        {
            foreach (var dv in varSet.Values)
            {
                string name = dv.Name;
                decimal baseVal = dv.BaseValue;
                result[name.ToLowerInvariant()] = (double)baseVal;
            }
        }
        catch { }
        return result;
    }

    private static string ResolveRepoRoot()
    {
        var dir = AppContext.BaseDirectory;
        for (int i = 0; i < 12 && !string.IsNullOrEmpty(dir); i++)
        {
            if (Directory.Exists(Path.Combine(dir, "gamebin")))
                return dir;
            dir = Directory.GetParent(dir)?.FullName ?? "";
        }
        return Directory.GetCurrentDirectory();
    }

    private static Dictionary<string, Dictionary<string, string>> LoadLocDir(string dir)
    {
        var target = new Dictionary<string, Dictionary<string, string>>();
        if (!Directory.Exists(dir)) return target;
        foreach (var file in Directory.GetFiles(dir, "*.json"))
        {
            try
            {
                var name = Path.GetFileNameWithoutExtension(file);
                var data = JsonSerializer.Deserialize<Dictionary<string, string>>(File.ReadAllText(file));
                if (data != null) target[name] = data;
            }
            catch { }
        }
        return target;
    }
}
