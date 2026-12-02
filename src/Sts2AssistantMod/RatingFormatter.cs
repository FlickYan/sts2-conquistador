using System.Text.Json;
using System.Text.Json.Serialization;

namespace Sts2AssistantMod;

public sealed class RatingTierRule
{
    [JsonPropertyName("grade")]
    public string Grade { get; set; } = "B";

    [JsonPropertyName("min_delta_wr")]
    public double MinDeltaWr { get; set; }

    [JsonPropertyName("slang")]
    public string Slang { get; set; } = "看情况";

    [JsonPropertyName("color_hex")]
    public string ColorHex { get; set; } = "#42A5F5";

    [JsonPropertyName("desc")]
    public string Description { get; set; } = "";
}

public sealed class RatingConfigFile
{
    [JsonPropertyName("tiers")]
    public List<RatingTierRule> Tiers { get; set; } = new();
}

public sealed class RatingFormatter
{
    private readonly List<RatingTierRule> _tiers;

    public RatingFormatter(List<RatingTierRule> tiers)
    {
        _tiers = tiers.OrderByDescending(t => t.MinDeltaWr).ToList();
    }

    public static RatingFormatter LoadFromJson(string path)
    {
        var cfg = JsonSerializer.Deserialize<RatingConfigFile>(File.ReadAllText(path))
                  ?? new RatingConfigFile();
        return new RatingFormatter(cfg.Tiers);
    }

    public RatingTierRule Classify(double deltaWinRate)
    {
        foreach (var tier in _tiers)
        {
            if (deltaWinRate >= tier.MinDeltaWr)
                return tier;
        }
        return _tiers.LastOrDefault() ?? new RatingTierRule { Grade = "D", Slang = "基米" };
    }

    public string FormatBadge(double deltaWinRate)
    {
        var tier = Classify(deltaWinRate);
        var sign = deltaWinRate >= 0 ? "+" : "";
        return $"{sign}{deltaWinRate * 100.0:F1}% | {tier.Grade} | {tier.Slang}";
    }
}
