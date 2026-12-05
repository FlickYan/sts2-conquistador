using Godot;
using MegaCrit.Sts2.Core.Models;

namespace Sts2AssistantMod;

/// <summary>
/// Authentic JoJo Stand-Parameter double-ring hexagonal radar chart (matching figure.png).
/// - Inner hexagon fill dynamically adopts the active character's signature theme color
///   (Ironclad / Silent / Defect / Regent / Necrobinder + live CharacterModel.NameColor for any future character).
/// - Each axis rank & numeric readout is dynamically colored against the current Act's weighted expectation:
///     Below baseline  -> Red Alert (#FF4D4F)     [D / E]
///     Basic band      -> Neutral White (#E2E8F0) [C]
///     Above baseline  -> Uncommon Cyan (#36D7F7) [B / A]
///     Top tier        -> Rare Gold (#FFD54F)     [S]
/// </summary>
public sealed class JojoHexRadarControl : Control
{
    public static readonly Color ColAlert = new("#FF4D4F");
    public static readonly Color ColBasic = new("#E2E8F0");
    public static readonly Color ColUncommon = new("#36D7F7");
    public static readonly Color ColRare = new("#FFD54F");

    private static readonly (string Key, string Name)[] Axes =
    {
        ("frontload", "爆发"),
        ("aoe", "清杂"),
        ("defense", "防御"),
        ("boss_tech", "Boss"),
        ("scaling", "成长"),
        ("cycle", "运转"),
    };

    private static readonly string[] ScaleLetters = { "E", "D", "C", "B", "A" };

    private readonly double[] _values = { 0.5, 0.3, 0.5, 0.4, 0.3, 0.4 };
    private readonly double[] _baseCenters = { 0.55, 0.43, 0.48, 0.39, 0.41, 0.42 };
    private readonly Color[] _tierColors = { ColBasic, ColAlert, ColBasic, ColBasic, ColAlert, ColBasic };
    private readonly string[] _ranks = { "C", "D", "C", "C", "D", "C" };
    private readonly RichTextLabel[] _axisLabels = new RichTextLabel[6];
    private readonly Label[] _scaleLabels = new Label[5];

    private int _act = 1;
    private Color _charFillColor = new("#C62828");

    private const float CanvasW = 368f;
    private const float CanvasH = 318f;
    private static readonly Vector2 Center = new(CanvasW * 0.5f, CanvasH * 0.5f);
    private const float OuterR = 152f;
    private const float InnerR = 88f;
    private const float LabelR = 120f;

    public JojoHexRadarControl()
    {
        CustomMinimumSize = new Vector2(CanvasW, CanvasH);
        Size = new Vector2(CanvasW, CanvasH);
        MouseFilter = MouseFilterEnum.Ignore;

        // 1. Scale markers (E -> A) right next to the upper vertical spoke, matching classic JoJo wheel
        for (int s = 0; s < 5; s++)
        {
            float frac = (s + 1) / 6.0f;
            float y = Center.Y - InnerR * frac;
            var sl = new Label
            {
                Text = ScaleLetters[s],
                Position = new Vector2(Center.X + 4f, y - 8f),
                Size = new Vector2(18f, 16f),
                MouseFilter = MouseFilterEnum.Ignore,
            };
            sl.AddThemeFontSizeOverride("font_size", 11);
            sl.AddThemeColorOverride("font_color", new Color(0.84f, 0.86f, 0.90f, 0.80f));
            sl.AddThemeConstantOverride("outline_size", 2);
            sl.AddThemeColorOverride("font_outline_color", new Color(0.03f, 0.04f, 0.07f, 0.95f));
            AddChild(sl);
            _scaleLabels[s] = sl;
        }

        // 2. Six annular callouts placed cleanly between InnerR (88) and OuterR (152)
        for (int i = 0; i < 6; i++)
        {
            float angle = -MathF.PI * 0.5f + i * (MathF.PI / 3.0f);
            var anchor = Center + new Vector2(MathF.Cos(angle), MathF.Sin(angle)) * LabelR;
            // Subtle radial tweak so top/bottom sit dead-centered in the 64px band and sides stay inside OuterR
            float w = (i == 0 || i == 3) ? 116f : 86f;
            float h = 50f;
            var rtl = new RichTextLabel
            {
                BbcodeEnabled = true,
                ScrollActive = false,
                FitContent = false,
                Position = anchor - new Vector2(w * 0.5f, h * 0.5f),
                Size = new Vector2(w, h),
                MouseFilter = MouseFilterEnum.Ignore,
            };
            rtl.AddThemeFontSizeOverride("normal_font_size", 13);
            rtl.AddThemeFontSizeOverride("bold_font_size", 13);
            rtl.AddThemeConstantOverride("outline_size", 3);
            rtl.AddThemeColorOverride("font_outline_color", new Color(0.03f, 0.04f, 0.07f, 0.95f));
            AddChild(rtl);
            _axisLabels[i] = rtl;
        }

        UpdateAxisLabels();
    }

    /// <summary>
    /// Resolve vibrant character signature color: supports all 5 STS2 characters AND dynamically reads
    /// CharacterModel.NameColor / MapDrawingColor for any future or modded characters automatically.
    /// </summary>
    public static Color ResolveCharacterColor(CharacterModel? character)
    {
        if (character != null)
        {
            string entry = "";
            try { entry = (character.Id?.Entry ?? "").ToUpperInvariant(); } catch { }

            if (entry.Contains("IRONCLAD")) return new Color("#D32F2F");    // 铁甲战士 · 猩红
            if (entry.Contains("SILENT")) return new Color("#2E9E47");      // 静默猎手 · 幽绿
            if (entry.Contains("DEFECT")) return new Color("#1E6FD9");      // 故障机器人 · 电蓝
            if (entry.Contains("REGENT")) return new Color("#E0A020");      // 摄政王 · 皇金
            if (entry.Contains("NECRO")) return new Color("#A335DC");       // 死灵契约师 · 冥紫

            // Dynamic color extraction for any future/modded STS2 character
            try
            {
                var c = character.NameColor;
                if (c.S >= 0.22f && c.V >= 0.22f) return c;
            }
            catch { }
            try
            {
                var c = character.MapDrawingColor;
                if (c.S >= 0.22f && c.V >= 0.22f) return c;
            }
            catch { }
        }
        return new Color("#D32F2F");
    }

    public static double GetActWeight(string key, int act)
    {
        if (act <= 1)
        {
            return key switch
            {
                "frontload" => 0.34,
                "aoe" => 0.14,
                "defense" => 0.24,
                "cycle" => 0.12,
                "scaling" => 0.10,
                "boss_tech" => 0.06,
                _ => 0.16,
            };
        }
        if (act == 2)
        {
            return key switch
            {
                "frontload" => 0.18,
                "aoe" => 0.22,
                "defense" => 0.24,
                "cycle" => 0.16,
                "scaling" => 0.12,
                "boss_tech" => 0.08,
                _ => 0.16,
            };
        }
        return key switch
        {
            "frontload" => 0.10,
            "aoe" => 0.12,
            "defense" => 0.22,
            "cycle" => 0.16,
            "scaling" => 0.22,
            "boss_tech" => 0.18,
            _ => 0.16,
        };
    }

    public static (Color Color, string Hex, string Rank, double BaseCenter) ClassifyDimension(string key, double value, int act)
    {
        double w = GetActWeight(key, act);
        double center = Math.Clamp(0.36 + 0.08 * Math.Max(0, act - 1) + 0.50 * w, 0.36, 0.68);
        double baseLow = Math.Clamp(center - 0.09, 0.27, 0.59);
        double baseHigh = Math.Clamp(center + 0.09, 0.46, 0.75);
        double goldMin = Math.Clamp(baseHigh + 0.14, 0.64, 0.84);

        if (value < baseLow)
        {
            string r = value < baseLow - 0.12 ? "E" : "D";
            return (ColAlert, "#FF4D4F", r, center);
        }
        if (value <= baseHigh)
        {
            return (ColBasic, "#E2E8F0", "C", center);
        }
        if (value < goldMin)
        {
            string r = value >= (baseHigh + goldMin) * 0.5 ? "A" : "B";
            return (ColUncommon, "#36D7F7", r, center);
        }
        return (ColRare, "#FFD54F", "S", center);
    }

    public void UpdateStats(IReadOnlyDictionary<string, double> dims, int act, CharacterModel? character = null)
    {
        _act = Math.Max(1, act);
        _charFillColor = ResolveCharacterColor(character);
        for (int i = 0; i < 6; i++)
        {
            var (key, _) = Axes[i];
            double v = dims.TryGetValue(key, out var raw) ? Math.Clamp(raw, 0.0, 1.0) : 0.0;
            var (col, _, rank, baseCenter) = ClassifyDimension(key, v, _act);
            _values[i] = v;
            _baseCenters[i] = baseCenter;
            _tierColors[i] = col;
            _ranks[i] = rank;
        }
        UpdateAxisLabels();
        QueueRedraw();
    }

    private void UpdateAxisLabels()
    {
        for (int i = 0; i < 6; i++)
        {
            int score = (int)Math.Round(_values[i] * 100.0);
            string name = Axes[i].Name;
            string rank = _ranks[i];
            string hex = _tierColors[i].ToHtml(false);
            // Match figure.png layout: Bottom puts bold Rank on top & label underneath; others put label on top & big Rank underneath
            _axisLabels[i].Text = i == 3
                ? $"[center][color=#{hex}][font_size=21][b]{rank}[/b][/font_size]\n[font_size=13]{name} {score}[/font_size][/color][/center]"
                : $"[center][color=#{hex}][font_size=13]{name} {score}[/font_size]\n[font_size=21][b]{rank}[/b][/font_size][/color][/center]";
        }
    }

    private static Vector2 AxisPoint(int idx, float fraction)
    {
        float angle = -MathF.PI * 0.5f + idx * (MathF.PI / 3.0f);
        return Center + new Vector2(MathF.Cos(angle), MathF.Sin(angle)) * (InnerR * fraction);
    }

    public override void _Draw()
    {
        // 1. Clean circular backdrop + classic JoJo double rings (bold outer ring + crisp inner ring)
        DrawCircle(Center, OuterR, new Color(0.06f, 0.08f, 0.12f, 0.72f));
        DrawCircle(Center, InnerR, new Color(0.03f, 0.04f, 0.07f, 0.55f));
        DrawArc(Center, OuterR, 0f, Mathf.Tau, 72, new Color(0.90f, 0.82f, 0.62f, 0.88f), 2.8f, true);
        DrawArc(Center, InnerR, 0f, Mathf.Tau, 64, new Color(0.84f, 0.77f, 0.60f, 0.75f), 1.8f, true);

        // 2. Subtle outer hexagon & current-Act baseline hexagon inside InnerR
        var outerHex = new Vector2[7];
        var baseHex = new Vector2[7];
        for (int i = 0; i < 6; i++)
        {
            outerHex[i] = AxisPoint(i, 1.0f);
            baseHex[i] = AxisPoint(i, (float)Math.Clamp(0.14 + 0.86 * _baseCenters[i], 0.16, 0.96));
        }
        outerHex[6] = outerHex[0];
        baseHex[6] = baseHex[0];
        DrawPolyline(outerHex, new Color(0.75f, 0.72f, 0.62f, 0.24f), 1.1f, true);
        DrawPolyline(baseHex, new Color(0.88f, 0.90f, 0.94f, 0.28f), 1.2f, true);

        // 3. Filled Character-Signature-Color Hexagon Polygon (authentic solid JoJo Stand polygon!)
        var statPts = new Vector2[6];
        for (int i = 0; i < 6; i++)
        {
            float f = (float)Math.Clamp(0.14 + 0.86 * _values[i], 0.14, 1.0);
            statPts[i] = AxisPoint(i, f);
        }
        var fillCol = new Color(_charFillColor.R, _charFillColor.G, _charFillColor.B, 0.76f);
        var centerFill = new Color(_charFillColor.R * 0.72f, _charFillColor.G * 0.72f, _charFillColor.B * 0.72f, 0.86f);
        for (int i = 0; i < 6; i++)
        {
            int next = (i + 1) % 6;
            DrawPolygon(new[] { Center, statPts[i], statPts[next] }, new[] { centerFill, fillCol, fillCol });
        }

        // Bright character-tinted hexagon border
        var rimCol = _charFillColor.Lightened(0.32f);
        rimCol.A = 0.96f;
        var statClosed = new Vector2[7];
        for (int i = 0; i < 6; i++) statClosed[i] = statPts[i];
        statClosed[6] = statPts[0];
        DrawPolyline(statClosed, rimCol, 2.4f, true);

        // 4. Six crisp radial spokes + 5 evenly spaced JoJo tick dots along EVERY spoke (drawn OVER fill just like figure.png!)
        var spokeCol = new Color(0.92f, 0.89f, 0.82f, 0.78f);
        for (int i = 0; i < 6; i++)
        {
            DrawLine(Center, AxisPoint(i, 1.0f), spokeCol, 1.4f, true);
            for (int t = 1; t <= 5; t++)
            {
                DrawCircle(AxisPoint(i, t / 6.0f), 2.1f, spokeCol);
            }
        }

        // 5. Six rarity-colored vertex jewels (+ golden S-rank halo!) + center node
        for (int i = 0; i < 6; i++)
        {
            var c = _tierColors[i];
            if (_ranks[i] == "S")
            {
                DrawArc(statPts[i], 7.5f, 0f, Mathf.Tau, 24, new Color(ColRare.R, ColRare.G, ColRare.B, 0.85f), 1.8f, true);
            }
            DrawCircle(statPts[i], 4.6f, new Color(0.04f, 0.05f, 0.08f, 0.96f));
            DrawCircle(statPts[i], 3.3f, c);
        }
        DrawCircle(Center, 3.0f, spokeCol);
    }
}
