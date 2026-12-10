using System.Text.Json;
using System.Text.Json.Serialization;

namespace Sts2AssistantMod;

/// <summary>
/// Player-facing assistant information policy switch:
/// - NoSL (default): Strict human-visible observation barrier (fair practice / streak climbing).
/// - SL (optional): Allows peeking draw order / deterministic save-scum tactical solutions.
/// </summary>
[JsonConverter(typeof(JsonStringEnumConverter))]
public enum AssistMode
{
    NoSL,
    SL,
}

public sealed class ModSettings
{
    [JsonPropertyName("assist_mode")]
    public AssistMode AssistMode { get; set; } = AssistMode.NoSL;

    [JsonPropertyName("show_dimension_breakdown")]
    public bool ShowDimensionBreakdown { get; set; } = false;

    [JsonPropertyName("auto_export_review_log")]
    public bool AutoExportReviewLog { get; set; } = true;

    [JsonPropertyName("auto_draw_map_route")]
    public bool AutoDrawMapRoute { get; set; } = true;

    [JsonPropertyName("enable_autoplay")]
    public bool EnableAutoplay { get; set; } = false;

    // Default Y=188 sits cleanly below the STS2 top bar + relic row so relics are never blocked.
    [JsonPropertyName("hud_pos_x")]
    public float HudPosX { get; set; } = 16f;

    [JsonPropertyName("hud_pos_y")]
    public float HudPosY { get; set; } = 188f;

    public static ModSettings LoadOrDefault(string path)
    {
        try
        {
            if (File.Exists(path))
            {
                var parsed = JsonSerializer.Deserialize<ModSettings>(File.ReadAllText(path));
                if (parsed != null) return parsed;
            }
        }
        catch { }
        return new ModSettings();
    }

    public void Save(string path)
    {
        Directory.CreateDirectory(Path.GetDirectoryName(path)!);
        var json = JsonSerializer.Serialize(this, new JsonSerializerOptions { WriteIndented = true });
        File.WriteAllText(path, json);
    }
}
