using Godot;

namespace Sts2AssistantMod;

/// <summary>
/// JoJo Stand-Parameter style hexagonal radar chart for the 6 STS2 deck dimensions.
/// Colors each axis dynamically against the current Act's weighted expectation:
///   - Below baseline band  -> Red Alert (#FF4D4F)        [Rank D/E]
///   - Basic/Common band    -> Neutral White (#DCE4EC)    [Rank C]
///   - Above baseline band  -> Uncommon Cyan (#36D7F7)    [Rank B/A]
///   - Top tier             -> Rare Gold (#FFD54F)        [Rank S]
/// </summary>
public sealed class JojoHexRadarControl : Control
{
    public static readonly Color ColAlert = new("#FF4D4F");
    public static readonly Color ColBasic = new("#DCE4EC");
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

    private readonly double[] _values = { 0.5, 0.3, 0.5, 0.4, 0.3, 0.4 };
    private readonly double[] _baseCenters = { 0.55, 0.43, 0.48, 0.39, 0.41, 0.42 };
    private readonly Color[] _tierColors = { ColBasic, ColAlert, ColBasic, ColBasic, ColAlert, ColBasic };
    private readonly string[] _ranks = { "C", "D", "C", "C", "D", "C" };
    private readonly Label[] _axisLabels = new Label[6];
    private readonly Label _legendLabel;
    private int _act = 1;

    private const float CanvasW = 312f;
    private const float CanvasH = 210f;
    private static readonly Vector2 Center = new(CanvasW * 0.5f, 98f);
    private const float Radius = 60f;

    public JojoHexRadarControl()
    {
        CustomMinimumSize = new Vector2(CanvasW, CanvasH);
        Size = new Vector2(CanvasW, CanvasH);
        MouseFilter = MouseFilterEnum.Ignore;

        // Six vertex callout labels positioned cleanly around the JoJo Stand hexagon
        // Clockwise from Top: 0=Top, 1=TopRight, 2=BottomRight, 3=Bottom, 4=BottomLeft, 5=TopLeft
        var labelSpecs = new (Vector2 Pos, Vector2 Size, HorizontalAlignment Align)[]
        {
            (new Vector2(CanvasW * 0.5f - 54f, 4f),   new Vector2(108f, 32f), HorizontalAlignment.Center), // 0: Top (爆发)
            (new Vector2(Center.X + 58f, 44f),        new Vector2(96f, 34f),  HorizontalAlignment.Left),   // 1: TopRight (清杂)
            (new Vector2(Center.X + 58f, 114f),       new Vector2(96f, 34f),  HorizontalAlignment.Left),   // 2: BottomRight (防御)
            (new Vector2(CanvasW * 0.5f - 54f, 162f), new Vector2(108f, 28f), HorizontalAlignment.Center), // 3: Bottom (Boss)
            (new Vector2(2f, 114f),                   new Vector2(96f, 34f),  HorizontalAlignment.Right),  // 4: BottomLeft (成长)
            (new Vector2(2f, 44f),                    new Vector2(96f, 34f),  HorizontalAlignment.Right),  // 5: TopLeft (运转)
        };

        for (int i = 0; i < 6; i++)
        {
            var (pos, sz, align) = labelSpecs[i];
            var lbl = new Label
            {
                Position = pos,
                Size = sz,
                HorizontalAlignment = align,
                VerticalAlignment = VerticalAlignment.Center,
                MouseFilter = MouseFilterEnum.Ignore,
            };
            lbl.AddThemeFontSizeOverride("font_size", 12);
            lbl.AddThemeConstantOverride("outline_size", 3);
            lbl.AddThemeColorOverride("font_outline_color", new Color(0.03f, 0.04f, 0.07f, 0.95f));
            AddChild(lbl);
            _axisLabels[i] = lbl;
        }

        _legendLabel = new Label
        {
            Position = new Vector2(0f, CanvasH - 18f),
            Size = new Vector2(CanvasW, 18f),
            HorizontalAlignment = HorizontalAlignment.Center,
            MouseFilter = MouseFilterEnum.Ignore,
            Text = "红:警示  白:基础  青:罕见  金:稀有(S)",
        };
        _legendLabel.AddThemeFontSizeOverride("font_size", 10);
        _legendLabel.AddThemeColorOverride("font_color", new Color(0.66f, 0.72f, 0.80f, 0.88f));
        AddChild(_legendLabel);

        UpdateAxisLabels();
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

    /// <summary>
    /// Classify a dimension value [0..1] into STS2 rarity colors based on current-Act weighted target.
    /// </summary>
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
            return (ColBasic, "#DCE4EC", "C", center);
        }
        if (value < goldMin)
        {
            string r = value >= (baseHigh + goldMin) * 0.5 ? "A" : "B";
            return (ColUncommon, "#36D7F7", r, center);
        }
        return (ColRare, "#FFD54F", "S", center);
    }

    public void UpdateStats(IReadOnlyDictionary<string, double> dims, int act)
    {
        _act = Math.Max(1, act);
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
            // Top & Bottom are single-line compact; left/right vertices are crisp 2-line callouts
            _axisLabels[i].Text = (i == 0 || i == 3)
                ? $"[{rank}] {name} {score}"
                : $"[{rank}] {name}\n{score}";
            _axisLabels[i].AddThemeColorOverride("font_color", _tierColors[i]);
        }
    }

    private static Vector2 AxisPoint(int idx, float fraction)
    {
        float angle = -MathF.PI * 0.5f + idx * (MathF.PI / 3.0f);
        return Center + new Vector2(MathF.Cos(angle), MathF.Sin(angle)) * (Radius * fraction);
    }

    public override void _Draw()
    {
        // 1. JoJo Stand circular dial backdrop + double ornate gold ring + 24 compass ticks
        DrawCircle(Center, Radius + 10f, new Color(0.05f, 0.07f, 0.11f, 0.65f));
        DrawArc(Center, Radius + 10f, 0f, Mathf.Tau, 48, new Color(0.84f, 0.68f, 0.30f, 0.45f), 1.4f, true);
        DrawArc(Center, Radius + 6.5f, 0f, Mathf.Tau, 48, new Color(0.84f, 0.68f, 0.30f, 0.22f), 1.0f, true);

        for (int t = 0; t < 24; t++)
        {
            float a = t * (Mathf.Tau / 24f);
            float rIn = (t % 4 == 0) ? Radius + 4f : Radius + 6.5f;
            var dir = new Vector2(MathF.Cos(a), MathF.Sin(a));
            DrawLine(Center + dir * rIn, Center + dir * (Radius + 10f), new Color(0.88f, 0.74f, 0.38f, 0.38f), 1.0f, true);
        }

        // 2. Three concentric hexagon grid rings (33%, 66%, 100%)
        float[] ringFracs = { 0.33f, 0.66f, 1.0f };
        for (int r = 0; r < ringFracs.Length; r++)
        {
            var ringPts = new Vector2[7];
            for (int i = 0; i < 6; i++) ringPts[i] = AxisPoint(i, ringFracs[r]);
            ringPts[6] = ringPts[0];
            var col = r == 2
                ? new Color(0.75f, 0.68f, 0.48f, 0.42f)
                : new Color(0.55f, 0.62f, 0.72f, 0.22f);
            DrawPolyline(ringPts, col, r == 2 ? 1.3f : 1.0f, true);
        }

        // 3. Six radial spoke axes
        for (int i = 0; i < 6; i++)
        {
            DrawLine(Center, AxisPoint(i, 1.0f), new Color(0.62f, 0.68f, 0.78f, 0.26f), 1.0f, true);
        }

        // 4. Current-Act weighted baseline shadow hexagon (lets player see deficit vs surplus at a glance)
        var basePts = new Vector2[7];
        for (int i = 0; i < 6; i++)
        {
            basePts[i] = AxisPoint(i, (float)Math.Clamp(_baseCenters[i], 0.15, 0.95));
        }
        basePts[6] = basePts[0];
        DrawPolyline(basePts, new Color(0.86f, 0.89f, 0.94f, 0.30f), 1.1f, true);

        // 5. Glowing JoJo Stat Polygon (6 per-vertex rarity-colored gradient wedges)
        var statPts = new Vector2[6];
        for (int i = 0; i < 6; i++)
        {
            // Keep minimum visual radius 0.14 so even low stats show crisp geometry
            float f = (float)Math.Clamp(0.12 + 0.88 * _values[i], 0.14, 1.0);
            statPts[i] = AxisPoint(i, f);
        }

        // Center tint blends toward the deck's average tier
        var avgColor = new Color(0f, 0f, 0f, 0f);
        for (int i = 0; i < 6; i++) avgColor += _tierColors[i];
        avgColor = new Color(avgColor.R / 6f, avgColor.G / 6f, avgColor.B / 6f, 0.22f);

        for (int i = 0; i < 6; i++)
        {
            int next = (i + 1) % 6;
            var triPts = new[] { Center, statPts[i], statPts[next] };
            var c1 = new Color(_tierColors[i].R, _tierColors[i].G, _tierColors[i].B, 0.44f);
            var c2 = new Color(_tierColors[next].R, _tierColors[next].G, _tierColors[next].B, 0.44f);
            DrawPolygon(triPts, new[] { avgColor, c1, c2 });
        }

        // 6. Bright rarity-colored perimeter edges
        for (int i = 0; i < 6; i++)
        {
            int next = (i + 1) % 6;
            var edgeCol = _tierColors[i].Lerp(_tierColors[next], 0.5f);
            edgeCol.A = 0.95f;
            DrawLine(statPts[i], statPts[next], edgeCol, 2.2f, true);
        }

        // 7. Vertex jewel nodes (+ golden S-rank halo!) + center core dot
        for (int i = 0; i < 6; i++)
        {
            var c = _tierColors[i];
            if (_ranks[i] == "S")
            {
                DrawArc(statPts[i], 6.8f, 0f, Mathf.Tau, 20, new Color(ColRare.R, ColRare.G, ColRare.B, 0.72f), 1.5f, true);
            }
            DrawCircle(statPts[i], 4.2f, new Color(0.05f, 0.06f, 0.10f, 0.95f));
            DrawCircle(statPts[i], 3.1f, c);
        }
        DrawCircle(Center, 2.5f, new Color(0.95f, 0.85f, 0.55f, 0.85f));
    }
}
