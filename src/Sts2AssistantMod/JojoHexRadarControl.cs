using Godot;
using MegaCrit.Sts2.Core.Models;

namespace Sts2AssistantMod;

/// <summary>
/// Authentic compact JoJo Stand-Parameter double-ring hexagonal radar chart (matching figure.png).
/// Built 100% from native Godot C++ Polygon2D / Line2D / Control child nodes so it renders
/// reliably in modded Godot 4.5 without requiring Godot.NET.Sdk source generators for _Draw().
/// - Center filled hexagon adopts the active character's signature theme color (5 STS2 chars + dynamic NameColor).
/// - Each axis rank & numeric readout is colored by current-Act weighted STS2 rarity tier:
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

    private const float CanvasW = 248f;
    private const float CanvasH = 212f;
    private static readonly Vector2 Center = new(CanvasW * 0.5f, CanvasH * 0.5f);
    private const float OuterR = 99f;
    private const float InnerR = 54f;
    private const float LabelR = 76.5f;

    private readonly double[] _values = { 0.5, 0.3, 0.5, 0.4, 0.3, 0.4 };
    private readonly double[] _baseCenters = { 0.55, 0.43, 0.48, 0.39, 0.41, 0.42 };
    private readonly Color[] _tierColors = { ColBasic, ColAlert, ColBasic, ColBasic, ColAlert, ColBasic };
    private readonly string[] _ranks = { "C", "D", "C", "C", "D", "C" };

    private readonly Line2D _baseHexLine;
    private readonly Polygon2D _statFillPoly;
    private readonly Line2D _statRimLine;
    private readonly Polygon2D[] _vertexOuters = new Polygon2D[6];
    private readonly Polygon2D[] _vertexInners = new Polygon2D[6];
    private readonly Line2D[] _sRankHalos = new Line2D[6];
    private readonly RichTextLabel[] _axisLabels = new RichTextLabel[6];

    private int _act = 1;
    private Color _charFillColor = new("#D32F2F");

    public JojoHexRadarControl()
    {
        CustomMinimumSize = new Vector2(CanvasW, CanvasH);
        Size = new Vector2(CanvasW, CanvasH);
        MouseFilter = MouseFilterEnum.Ignore;

        // 1. Dark circular backdrops + classic JoJo double rings (OuterR + InnerR)
        AddChild(MakeFilledCircle(Center, OuterR, 56, new Color(0.05f, 0.07f, 0.11f, 0.78f)));
        AddChild(MakeFilledCircle(Center, InnerR, 48, new Color(0.03f, 0.04f, 0.07f, 0.58f)));
        AddChild(MakeRingLine(Center, OuterR, 64, 2.2f, new Color(0.90f, 0.82f, 0.62f, 0.88f)));
        AddChild(MakeRingLine(Center, InnerR, 56, 1.5f, new Color(0.84f, 0.77f, 0.60f, 0.75f)));

        // 2. Subtle outer hexagon & current-Act baseline shadow hexagon inside InnerR
        var outerHexPts = new Vector2[7];
        for (int i = 0; i < 6; i++) outerHexPts[i] = AxisPoint(i, 1.0f);
        outerHexPts[6] = outerHexPts[0];
        AddChild(MakePolyLine(outerHexPts, 1.0f, new Color(0.75f, 0.72f, 0.62f, 0.24f)));

        _baseHexLine = MakePolyLine(outerHexPts, 1.1f, new Color(0.88f, 0.90f, 0.94f, 0.32f));
        AddChild(_baseHexLine);

        // 3. Vibrant Character-Signature-Color Filled Hexagon Polygon + bright perimeter rim
        _statFillPoly = new Polygon2D
        {
            Antialiased = true,
            Color = new Color(_charFillColor.R, _charFillColor.G, _charFillColor.B, 0.78f),
        };
        AddChild(_statFillPoly);

        _statRimLine = MakePolyLine(outerHexPts, 2.0f, _charFillColor.Lightened(0.32f));
        AddChild(_statRimLine);

        // 4. Six crisp radial spokes + 5 evenly spaced JoJo tick dots along EVERY spoke (over fill, matching figure.png!)
        var spokeCol = new Color(0.92f, 0.89f, 0.82f, 0.82f);
        for (int i = 0; i < 6; i++)
        {
            AddChild(MakePolyLine(new[] { Center, AxisPoint(i, 1.0f) }, 1.2f, spokeCol));
            for (int t = 1; t <= 5; t++)
            {
                AddChild(MakeFilledCircle(AxisPoint(i, t / 6.0f), 1.6f, 8, spokeCol));
            }
        }
        AddChild(MakeFilledCircle(Center, 2.2f, 10, spokeCol));

        // 5. Six rarity-colored vertex jewels + S-rank golden halo rings
        for (int i = 0; i < 6; i++)
        {
            _sRankHalos[i] = MakeRingLine(Vector2.Zero, 5.8f, 18, 1.4f, new Color(ColRare.R, ColRare.G, ColRare.B, 0.88f));
            _sRankHalos[i].Visible = false;
            AddChild(_sRankHalos[i]);

            _vertexOuters[i] = MakeFilledCircle(Vector2.Zero, 3.6f, 12, new Color(0.04f, 0.05f, 0.08f, 0.96f));
            AddChild(_vertexOuters[i]);

            _vertexInners[i] = MakeFilledCircle(Vector2.Zero, 2.5f, 12, ColBasic);
            AddChild(_vertexInners[i]);
        }

        // 6. Scale markers (E -> A) along the upper vertical spoke
        for (int s = 0; s < 5; s++)
        {
            float frac = (s + 1) / 6.0f;
            float y = Center.Y - InnerR * frac;
            var sl = new Label
            {
                Text = ScaleLetters[s],
                Position = new Vector2(Center.X + 3f, y - 6f),
                Size = new Vector2(14f, 12f),
                MouseFilter = MouseFilterEnum.Ignore,
            };
            sl.AddThemeFontSizeOverride("font_size", 9);
            sl.AddThemeColorOverride("font_color", new Color(0.86f, 0.88f, 0.92f, 0.85f));
            sl.AddThemeConstantOverride("outline_size", 2);
            sl.AddThemeColorOverride("font_outline_color", new Color(0.03f, 0.04f, 0.07f, 0.95f));
            AddChild(sl);
        }

        // 7. Six annular callouts cleanly placed between InnerR (54) and OuterR (99)
        for (int i = 0; i < 6; i++)
        {
            float angle = -MathF.PI * 0.5f + i * (MathF.PI / 3.0f);
            var anchor = Center + new Vector2(MathF.Cos(angle), MathF.Sin(angle)) * LabelR;
            float w = (i == 0 || i == 3) ? 86f : 64f;
            float h = 36f;
            var rtl = new RichTextLabel
            {
                BbcodeEnabled = true,
                ScrollActive = false,
                FitContent = false,
                Position = anchor - new Vector2(w * 0.5f, h * 0.5f),
                Size = new Vector2(w, h),
                MouseFilter = MouseFilterEnum.Ignore,
            };
            rtl.AddThemeFontSizeOverride("normal_font_size", 11);
            rtl.AddThemeFontSizeOverride("bold_font_size", 11);
            rtl.AddThemeConstantOverride("outline_size", 2);
            rtl.AddThemeColorOverride("font_outline_color", new Color(0.03f, 0.04f, 0.07f, 0.95f));
            AddChild(rtl);
            _axisLabels[i] = rtl;
        }

        RefreshGeometry();
    }

    private static Vector2[] CirclePoints(Vector2 center, float r, int segments, bool closed)
    {
        var pts = new Vector2[closed ? segments + 1 : segments];
        for (int i = 0; i < segments; i++)
        {
            float a = i * (MathF.Tau / segments);
            pts[i] = center + new Vector2(MathF.Cos(a), MathF.Sin(a)) * r;
        }
        if (closed) pts[segments] = pts[0];
        return pts;
    }

    private static Polygon2D MakeFilledCircle(Vector2 center, float r, int segments, Color col) => new()
    {
        Polygon = CirclePoints(center, r, segments, closed: false),
        Color = col,
        Antialiased = true,
    };

    private static Line2D MakeRingLine(Vector2 center, float r, int segments, float width, Color col) =>
        MakePolyLine(CirclePoints(center, r, segments, closed: true), width, col);

    private static Line2D MakePolyLine(Vector2[] pts, float width, Color col) => new()
    {
        Points = pts,
        Width = width,
        DefaultColor = col,
        Antialiased = true,
        JointMode = Line2D.LineJointMode.Round,
        BeginCapMode = Line2D.LineCapMode.Round,
        EndCapMode = Line2D.LineCapMode.Round,
    };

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
        RefreshGeometry();
    }

    private static Vector2 AxisPoint(int idx, float fraction)
    {
        float angle = -MathF.PI * 0.5f + idx * (MathF.PI / 3.0f);
        return Center + new Vector2(MathF.Cos(angle), MathF.Sin(angle)) * (InnerR * fraction);
    }

    private void RefreshGeometry()
    {
        var basePts = new Vector2[7];
        var statPts = new Vector2[6];
        var statClosed = new Vector2[7];

        for (int i = 0; i < 6; i++)
        {
            basePts[i] = AxisPoint(i, (float)Math.Clamp(0.14 + 0.86 * _baseCenters[i], 0.16, 0.96));
            float f = (float)Math.Clamp(0.14 + 0.86 * _values[i], 0.14, 1.0);
            statPts[i] = AxisPoint(i, f);
            statClosed[i] = statPts[i];

            _vertexOuters[i].Position = statPts[i];
            _vertexInners[i].Position = statPts[i];
            _vertexInners[i].Color = _tierColors[i];

            _sRankHalos[i].Position = statPts[i];
            _sRankHalos[i].Visible = _ranks[i] == "S";

            int score = (int)Math.Round(_values[i] * 100.0);
            string name = Axes[i].Name;
            string rank = _ranks[i];
            string hex = _tierColors[i].ToHtml(false);
            _axisLabels[i].Text = i == 3
                ? $"[center][color=#{hex}][font_size=15][b]{rank}[/b][/font_size]\n[font_size=10]{name}{score}[/font_size][/color][/center]"
                : $"[center][color=#{hex}][font_size=10]{name}{score}[/font_size]\n[font_size=15][b]{rank}[/b][/font_size][/color][/center]";
        }
        basePts[6] = basePts[0];
        statClosed[6] = statPts[0];

        _baseHexLine.Points = basePts;
        _statFillPoly.Polygon = statPts;
        _statFillPoly.Color = new Color(_charFillColor.R, _charFillColor.G, _charFillColor.B, 0.78f);

        var rim = _charFillColor.Lightened(0.32f);
        rim.A = 0.96f;
        _statRimLine.Points = statClosed;
        _statRimLine.DefaultColor = rim;
    }
}
