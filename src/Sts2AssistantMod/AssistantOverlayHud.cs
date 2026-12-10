using System.Text;
using Godot;
using MegaCrit.Sts2.Core.Combat;
using MegaCrit.Sts2.Core.Entities.Players;
using MegaCrit.Sts2.Core.Models;
using MegaCrit.Sts2.Core.Nodes.Combat;
using MegaCrit.Sts2.Core.Nodes.Screens.Map;
using MegaCrit.Sts2.Core.Nodes.Screens.Overlays;
using MegaCrit.Sts2.Core.Runs;

namespace Sts2AssistantMod;

/// <summary>
/// Compact, draggable, translucent, collapsible Godot 4.5 Overlay HUD for the STS2 AI Assistant.
/// Sized tightly (~296px wide) so it never covers relics, character status buffs, menus, or card targeting.
/// Features bold golden win-rate callouts, red No-SL indicator, and an authentic JoJo double-ring hex radar.
/// </summary>
public sealed class AssistantOverlayHud : CanvasLayer
{
    private static readonly Color ColNoSlRed = new("#FF4D4F");
    private static readonly Color ColSlAmber = new("#FFA726");
    private static readonly Color ColTextLight = new("#EEF3F8");
    private static readonly Color ColTitleGold = new("#F5E2B8");

    private readonly PanelContainer _panel;
    private readonly VBoxContainer _body;
    private readonly Control _dragHandle;
    private readonly Button _collapseBtn;
    private readonly Button _modeBtn;
    private readonly Label _modeValLabel;
    private readonly Button _dimsBtn;
    private readonly Button _logBtn;
    private readonly HBoxContainer _mapDrawRow;
    private readonly Button _drawRouteBtn;
    private readonly Button _autoDrawBtn;
    private readonly Button _clearRouteBtn;
    private readonly Label _headerLabel;
    private readonly RichTextLabel _contentLabel;
    private readonly CenterContainer _radarWrap;
    private readonly JojoHexRadarControl _radarChart;

    private bool _collapsed;
    private bool _dragging;
    private Vector2 _dragOffset;
    private double _combatPollAccum;
    private string _lastCombatSig = "";
    private string _lastSectionText = "等待进入先古之民、事件、选牌、商店、火堆或战斗...";
    private DeckEvalResult? _lastEval;

    public override void _Process(double delta)
    {
        if (_collapsed || !CombatManager.Instance.IsInProgress)
        {
            _combatPollAccum = 0.0;
            return;
        }
        _combatPollAccum += delta;
        if (_combatPollAccum < 0.25) return;
        _combatPollAccum = 0.0;

        try
        {
            // Never overwrite an active combat overlay selection (e.g. ChoicesParadox, NCombatPileCardSelectScreen, NPlayerHand.SelectCards)
            if ((NOverlayStack.Instance?.ScreenCount ?? 0) > 0 || NPlayerHand.Instance?.IsInCardSelection == true)
                return;

            var runState = AssistantModEntry.GetLiveRunState();
            var player = runState?.Players?.FirstOrDefault();
            var pcs = player?.PlayerCombatState;
            if (runState == null || player == null || pcs == null || pcs.Phase != PlayerTurnPhase.Play)
                return;

            var cs = CombatManager.Instance.DebugOnlyGetState();
            int round = cs?.RoundNumber ?? 0;
            int eHp = 0, eBlk = 0;
            if (cs?.Enemies != null)
            {
                foreach (var e in cs.Enemies)
                {
                    if (e != null && e.IsAlive) { eHp += e.CurrentHp; eBlk += e.Block; }
                }
            }
            var handCards = pcs.Hand?.Cards;
            int handCnt = handCards?.Count ?? 0;
            int handHash = 17;
            if (handCards != null)
            {
                foreach (var c in handCards)
                {
                    if (c == null) continue;
                    handHash = unchecked(handHash * 31 + c.Id.GetHashCode() + (c.EnergyCost?.GetResolved() ?? 0));
                }
            }
            int pots = player.Potions?.Count(p => p != null) ?? 0;
            string sig = $"{round}|{pcs.Energy}|{player.Creature?.CurrentHp ?? 0}|{player.Creature?.Block ?? 0}|{handCnt}|{handHash}|{eHp}|{eBlk}|{pots}";
            if (sig != _lastCombatSig)
            {
                _lastCombatSig = sig;
                RefreshCombatSummary();
            }
        }
        catch { }
    }

    public AssistantOverlayHud()
    {
        Layer = 100;

        float initX = Math.Clamp(AssistantModEntry.Settings.HudPosX, 4f, 1560f);
        float initY = Math.Clamp(AssistantModEntry.Settings.HudPosY, 4f, 920f);

        _panel = new PanelContainer
        {
            Position = new Vector2(initX, initY),
            CustomMinimumSize = new Vector2(296, 36),
            MouseFilter = Control.MouseFilterEnum.Pass,
        };
        _panel.AddThemeStyleboxOverride("panel", BuildPanelStyle());

        var rootBox = new VBoxContainer();
        rootBox.AddThemeConstantOverride("separation", 5);
        rootBox.MouseFilter = Control.MouseFilterEnum.Pass;

        // --- Row 1: Draggable Title ("STS2 AI 爬塔顾问") + Tactile Collapse/Expand Button ---
        var topBar = new HBoxContainer();
        topBar.AddThemeConstantOverride("separation", 6);
        topBar.MouseFilter = Control.MouseFilterEnum.Pass;

        _dragHandle = new HBoxContainer
        {
            SizeFlagsHorizontal = Control.SizeFlags.ExpandFill,
            MouseFilter = Control.MouseFilterEnum.Stop,
            MouseDefaultCursorShape = Control.CursorShape.Move,
            TooltipText = "按住左键可拖动面板位置",
        };
        _dragHandle.GuiInput += OnHeaderGuiInput;

        _headerLabel = new Label
        {
            Text = "⋮⋮ STS2 AI 爬塔顾问",
            VerticalAlignment = VerticalAlignment.Center,
            MouseFilter = Control.MouseFilterEnum.Ignore,
        };
        _headerLabel.AddThemeFontSizeOverride("font_size", 14);
        _headerLabel.AddThemeColorOverride("font_color", ColTitleGold);
        _headerLabel.AddThemeConstantOverride("outline_size", 2);
        _headerLabel.AddThemeColorOverride("font_outline_color", new Color(0.03f, 0.04f, 0.07f, 0.95f));
        _dragHandle.AddChild(_headerLabel);

        _collapseBtn = new Button
        {
            Text = "▾ 收起",
            CustomMinimumSize = new Vector2(72, 26),
            MouseDefaultCursorShape = Control.CursorShape.PointingHand,
            FocusMode = Control.FocusModeEnum.None,
            TooltipText = "点击收起/展开顾问面板",
        };
        StyleActionButton(_collapseBtn, isPrimary: true);
        _collapseBtn.Pressed += ToggleCollapse;

        topBar.AddChild(_dragHandle);
        topBar.AddChild(_collapseBtn);
        rootBox.AddChild(topBar);

        // --- Collapsible Body ---
        _body = new VBoxContainer();
        _body.AddThemeConstantOverride("separation", 5);
        _body.MouseFilter = Control.MouseFilterEnum.Pass;

        // --- Row 2: Mode (red No-SL) | Six-Dim Radar Toggle | Review Log Toggle ---
        var btnRow = new HBoxContainer();
        btnRow.AddThemeConstantOverride("separation", 5);
        btnRow.MouseFilter = Control.MouseFilterEnum.Pass;

        _modeBtn = new Button
        {
            Text = "",
            CustomMinimumSize = new Vector2(102, 26),
            SizeFlagsHorizontal = Control.SizeFlags.ExpandFill,
            MouseDefaultCursorShape = Control.CursorShape.PointingHand,
            FocusMode = Control.FocusModeEnum.None,
            TooltipText = "点击切换 No-SL（公平）/ SL（透视）档位",
        };
        StyleActionButton(_modeBtn, isPrimary: false);
        _modeBtn.Pressed += ToggleAssistMode;

        // Two labels inside _modeBtn so "档位:" stays white while "No-SL" renders bright RED!
        var modeBox = new HBoxContainer
        {
            AnchorLeft = 0f,
            AnchorTop = 0f,
            AnchorRight = 1f,
            AnchorBottom = 1f,
            Alignment = BoxContainer.AlignmentMode.Center,
            MouseFilter = Control.MouseFilterEnum.Ignore,
        };
        modeBox.AddThemeConstantOverride("separation", 2);

        var modePrefix = new Label
        {
            Text = "档位:",
            VerticalAlignment = VerticalAlignment.Center,
            MouseFilter = Control.MouseFilterEnum.Ignore,
        };
        modePrefix.AddThemeFontSizeOverride("font_size", 11);
        modePrefix.AddThemeColorOverride("font_color", ColTextLight);

        _modeValLabel = new Label
        {
            Text = "No-SL",
            VerticalAlignment = VerticalAlignment.Center,
            MouseFilter = Control.MouseFilterEnum.Ignore,
        };
        _modeValLabel.AddThemeFontSizeOverride("font_size", 12);
        _modeValLabel.AddThemeConstantOverride("outline_size", 2);
        _modeValLabel.AddThemeColorOverride("font_outline_color", new Color(0.05f, 0.02f, 0.03f, 0.92f));

        modeBox.AddChild(modePrefix);
        modeBox.AddChild(_modeValLabel);
        _modeBtn.AddChild(modeBox);

        _dimsBtn = new Button
        {
            CustomMinimumSize = new Vector2(76, 26),
            SizeFlagsHorizontal = Control.SizeFlags.ExpandFill,
            MouseDefaultCursorShape = Control.CursorShape.PointingHand,
            FocusMode = Control.FocusModeEnum.None,
            TooltipText = "开关 JOJO 六维战力雷达图",
        };
        StyleActionButton(_dimsBtn, isPrimary: false);
        _dimsBtn.Pressed += ToggleDimensions;

        _logBtn = new Button
        {
            CustomMinimumSize = new Vector2(76, 26),
            SizeFlagsHorizontal = Control.SizeFlags.ExpandFill,
            MouseDefaultCursorShape = Control.CursorShape.PointingHand,
            FocusMode = Control.FocusModeEnum.None,
            TooltipText = "开关自动导出复盘日志",
        };
        StyleActionButton(_logBtn, isPrimary: false);
        _logBtn.Pressed += ToggleReviewLog;

        btnRow.AddChild(_modeBtn);
        btnRow.AddChild(_dimsBtn);
        btnRow.AddChild(_logBtn);
        _body.AddChild(btnRow);

        // --- Contextual Map Route Drawing Bar (shown ONLY while NMapScreen is open!) ---
        _mapDrawRow = new HBoxContainer
        {
            Visible = false,
            MouseFilter = Control.MouseFilterEnum.Pass,
        };
        _mapDrawRow.AddThemeConstantOverride("separation", 5);

        _drawRouteBtn = new Button
        {
            Text = "✏ 画推荐线",
            CustomMinimumSize = new Vector2(96, 25),
            SizeFlagsHorizontal = Control.SizeFlags.ExpandFill,
            MouseDefaultCursorShape = Control.CursorShape.PointingHand,
            FocusMode = Control.FocusModeEnum.None,
            TooltipText = "调用游戏自带画线功能，按当前状态重新规划并画出直达Boss的最优路线",
        };
        StyleActionButton(_drawRouteBtn, isPrimary: true);
        _drawRouteBtn.Pressed += () => AssistantModEntry.DrawRecommendedRouteNow();

        _autoDrawBtn = new Button
        {
            CustomMinimumSize = new Vector2(92, 25),
            SizeFlagsHorizontal = Control.SizeFlags.ExpandFill,
            MouseDefaultCursorShape = Control.CursorShape.PointingHand,
            FocusMode = Control.FocusModeEnum.None,
            TooltipText = "开关打开地图时自动按最新血量/牌组重画推荐路线",
        };
        StyleActionButton(_autoDrawBtn, isPrimary: false);
        _autoDrawBtn.Pressed += ToggleAutoDrawMap;

        _clearRouteBtn = new Button
        {
            Text = "清线",
            CustomMinimumSize = new Vector2(54, 25),
            MouseDefaultCursorShape = Control.CursorShape.PointingHand,
            FocusMode = Control.FocusModeEnum.None,
            TooltipText = "清除当前地图上已画的路线",
        };
        StyleActionButton(_clearRouteBtn, isPrimary: false);
        _clearRouteBtn.Pressed += () => MapRouteDrawer.ClearNativeDrawings();

        _mapDrawRow.AddChild(_drawRouteBtn);
        _mapDrawRow.AddChild(_autoDrawBtn);
        _mapDrawRow.AddChild(_clearRouteBtn);
        _body.AddChild(_mapDrawRow);

        // --- Advice Content ---
        _contentLabel = new RichTextLabel
        {
            BbcodeEnabled = true,
            FitContent = true,
            CustomMinimumSize = new Vector2(278, 54),
            ScrollActive = false,
            MouseFilter = Control.MouseFilterEnum.Ignore,
        };
        _contentLabel.AddThemeFontSizeOverride("normal_font_size", 12);
        _contentLabel.AddThemeFontSizeOverride("bold_font_size", 13);
        _contentLabel.AddThemeConstantOverride("outline_size", 2);
        _contentLabel.AddThemeColorOverride("font_outline_color", new Color(0.02f, 0.03f, 0.06f, 0.9f));
        _body.AddChild(_contentLabel);

        // --- Compact JoJo Stand-Parameter Hexagonal 6-Dimension Radar Chart ---
        _radarChart = new JojoHexRadarControl();
        _radarWrap = new CenterContainer
        {
            Visible = AssistantModEntry.Settings.ShowDimensionBreakdown,
            MouseFilter = Control.MouseFilterEnum.Ignore,
        };
        _radarWrap.AddChild(_radarChart);
        _body.AddChild(_radarWrap);

        rootBox.AddChild(_body);
        _panel.AddChild(rootBox);
        AddChild(_panel);

        RefreshButtons();
        RefreshDisplay();
    }

    private static string FormatWinRateBold(double wr) =>
        $"[font_size=15][b][color=#FFD54F]{wr * 100.0:F1}%[/color][/b][/font_size]";

    private static StyleBoxFlat BuildPanelStyle() => new()
    {
        BgColor = new Color(0.06f, 0.08f, 0.12f, 0.80f),
        BorderColor = new Color(0.80f, 0.65f, 0.34f, 0.65f),
        BorderWidthLeft = 1,
        BorderWidthRight = 1,
        BorderWidthTop = 1,
        BorderWidthBottom = 1,
        CornerRadiusTopLeft = 8,
        CornerRadiusTopRight = 8,
        CornerRadiusBottomLeft = 8,
        CornerRadiusBottomRight = 8,
        ContentMarginLeft = 8,
        ContentMarginRight = 8,
        ContentMarginTop = 6,
        ContentMarginBottom = 6,
    };

    private static StyleBoxFlat MakeBtnBox(Color bg, Color border, int borderW = 1) => new()
    {
        BgColor = bg,
        BorderColor = border,
        BorderWidthLeft = borderW,
        BorderWidthRight = borderW,
        BorderWidthTop = borderW,
        BorderWidthBottom = borderW,
        CornerRadiusTopLeft = 5,
        CornerRadiusTopRight = 5,
        CornerRadiusBottomLeft = 5,
        CornerRadiusBottomRight = 5,
        ContentMarginLeft = 7,
        ContentMarginRight = 7,
        ContentMarginTop = 2,
        ContentMarginBottom = 2,
    };

    private static void StyleActionButton(Button btn, bool isPrimary)
    {
        var normalBg = isPrimary ? new Color(0.18f, 0.25f, 0.38f, 0.96f) : new Color(0.12f, 0.16f, 0.24f, 0.92f);
        var hoverBg = isPrimary ? new Color(0.26f, 0.36f, 0.54f, 0.98f) : new Color(0.19f, 0.25f, 0.36f, 0.96f);
        var pressBg = new Color(0.09f, 0.12f, 0.18f, 0.98f);
        var normalBorder = isPrimary ? new Color(0.95f, 0.78f, 0.36f, 0.90f) : new Color(0.48f, 0.58f, 0.74f, 0.72f);
        var hoverBorder = new Color(1.00f, 0.86f, 0.45f, 1.00f);

        btn.AddThemeStyleboxOverride("normal", MakeBtnBox(normalBg, normalBorder, isPrimary ? 2 : 1));
        btn.AddThemeStyleboxOverride("hover", MakeBtnBox(hoverBg, hoverBorder, isPrimary ? 2 : 1));
        btn.AddThemeStyleboxOverride("pressed", MakeBtnBox(pressBg, hoverBorder, isPrimary ? 2 : 1));
        btn.AddThemeStyleboxOverride("focus", MakeBtnBox(normalBg, normalBorder, isPrimary ? 2 : 1));
        btn.AddThemeFontSizeOverride("font_size", isPrimary ? 12 : 11);
        btn.AddThemeColorOverride("font_color", isPrimary ? new Color("#FFE6A0") : ColTextLight);
        btn.AddThemeColorOverride("font_hover_color", new Color("#FFFFFF"));
        btn.AddThemeColorOverride("font_pressed_color", new Color("#FFD54F"));
    }

    private void OnHeaderGuiInput(InputEvent @event)
    {
        if (@event is InputEventMouseButton mb && mb.ButtonIndex == MouseButton.Left)
        {
            if (mb.Pressed)
            {
                _dragging = true;
                _dragOffset = _panel.Position - mb.GlobalPosition;
            }
            else if (_dragging)
            {
                _dragging = false;
                AssistantModEntry.Settings.HudPosX = _panel.Position.X;
                AssistantModEntry.Settings.HudPosY = _panel.Position.Y;
                AssistantModEntry.SaveSettings();
            }
        }
        else if (@event is InputEventMouseMotion mm && _dragging)
        {
            var vp = GetViewport()?.GetVisibleRect().Size ?? new Vector2(1920, 1080);
            float maxX = Math.Max(16f, vp.X - _panel.Size.X - 8f);
            float maxY = Math.Max(16f, vp.Y - _panel.Size.Y - 8f);
            var next = mm.GlobalPosition + _dragOffset;
            _panel.Position = new Vector2(
                Math.Clamp(next.X, 4f, maxX),
                Math.Clamp(next.Y, 4f, maxY)
            );
        }
    }

    private static int CurrentAct() => (AssistantModEntry.GetLiveRunState()?.CurrentActIndex ?? 0) + 1;

    private static CharacterModel? CurrentCharacter() =>
        AssistantModEntry.GetLiveRunState()?.Players?.FirstOrDefault()?.Character;

    private void ToggleCollapse()
    {
        _collapsed = !_collapsed;
        _body.Visible = !_collapsed;
        _collapseBtn.Text = _collapsed ? "▸ 展开" : "▾ 收起";
        _panel.CustomMinimumSize = _collapsed ? new Vector2(214, 34) : new Vector2(296, 36);
        _panel.Size = Vector2.Zero;
    }

    private void ToggleAssistMode()
    {
        AssistantModEntry.Settings.AssistMode =
            AssistantModEntry.Settings.AssistMode == AssistMode.NoSL ? AssistMode.SL : AssistMode.NoSL;
        AssistantModEntry.SaveSettings();
        RefreshButtons();
        AssistantModEntry.RefreshCurrentRoom();
    }

    private void ToggleDimensions()
    {
        AssistantModEntry.Settings.ShowDimensionBreakdown = !AssistantModEntry.Settings.ShowDimensionBreakdown;
        AssistantModEntry.SaveSettings();
        RefreshButtons();
        RefreshDisplay();
    }

    private void ToggleReviewLog()
    {
        AssistantModEntry.Settings.AutoExportReviewLog = !AssistantModEntry.Settings.AutoExportReviewLog;
        AssistantModEntry.SaveSettings();
        RefreshButtons();
    }

    private void ToggleAutoDrawMap()
    {
        AssistantModEntry.Settings.AutoDrawMapRoute = !AssistantModEntry.Settings.AutoDrawMapRoute;
        AssistantModEntry.SaveSettings();
        RefreshButtons();
        if (AssistantModEntry.Settings.AutoDrawMapRoute)
            AssistantModEntry.DrawRecommendedRouteNow();
    }

    private void RefreshButtons()
    {
        var isNoSl = AssistantModEntry.Settings.AssistMode == AssistMode.NoSL;
        _modeValLabel.Text = isNoSl ? "No-SL" : "SL";
        _modeValLabel.AddThemeColorOverride("font_color", isNoSl ? ColNoSlRed : ColSlAmber);

        bool showDims = AssistantModEntry.Settings.ShowDimensionBreakdown;
        _dimsBtn.Text = showDims ? "六维: 开" : "六维: 关";
        _dimsBtn.AddThemeColorOverride("font_color", showDims ? JojoHexRadarControl.ColUncommon : ColTextLight);

        bool logOn = AssistantModEntry.Settings.AutoExportReviewLog;
        _logBtn.Text = logOn ? "复盘: 开" : "复盘: 关";
        _logBtn.AddThemeColorOverride("font_color", logOn ? new Color("#A5D6A7") : ColTextLight);

        bool autoDraw = AssistantModEntry.Settings.AutoDrawMapRoute;
        _autoDrawBtn.Text = autoDraw ? "自动画线:开" : "自动画线:关";
        _autoDrawBtn.AddThemeColorOverride("font_color", autoDraw ? new Color("#36D7F7") : ColTextLight);
    }

    public void ShowSelectionAdvice(
        DeckEvalResult baseEval,
        string header,
        List<(string Title, string Badge, string ColorHex, string Note)> items)
    {
        _lastEval = baseEval;
        var sb = new StringBuilder();
        sb.AppendLine($"[color=#FFD54F][b]{EscapeBb(header)}[/b][/color] | 胜率 {FormatWinRateBold(baseEval.ExpectedWinRate)}");
        if (items.Count == 0)
        {
            sb.AppendLine("[color=#B0BEC5]当前无可推荐目标。[/color]");
        }
        else
        {
            bool first = true;
            foreach (var it in items)
            {
                string pfx = first ? "[color=#FFD54F][b]★[/b][/color] " : "• ";
                first = false;
                sb.AppendLine($"{pfx}[b]{EscapeBb(it.Title)}[/b] → [color={it.ColorHex}][b]{it.Badge}[/b][/color]");
                if (!string.IsNullOrWhiteSpace(it.Note))
                    sb.AppendLine($"   [color=#B0BEC5]{EscapeBb(it.Note)}[/color]");
            }
        }
        _lastSectionText = sb.ToString();
        RefreshDisplay();
    }

    public void ShowCardRewardRatings(DeckEvalResult baseEval, List<CardOptionRating> ratings)
    {
        _lastEval = baseEval;
        var sb = new StringBuilder();
        sb.AppendLine($"[b]当前预期胜率:[/b] {FormatWinRateBold(baseEval.ExpectedWinRate)} (跳过基准)");
        var rs = AssistantModEntry.GetLiveRunState();
        var pl = rs?.Players?.FirstOrDefault();
        if (rs != null && pl != null)
        {
            var br = ActStrategyPlanner.AnalyzeBossStrategy(rs, pl, baseEval);
            if (!string.IsNullOrWhiteSpace(br.BossTitle))
            {
                string gapStr = br.CounterGaps.Count > 0 ? $" · {string.Join("/", br.CounterGaps.Take(2))}" : " · 对策达标";
                sb.AppendLine($"[color=#90CAF9]Boss: {EscapeBb(br.BossTitle)}{EscapeBb(gapStr)}[/color]");
            }
        }
        sb.AppendLine("[b]动态选牌评级:[/b]");

        var ordered = ratings.OrderByDescending(x => x.DeltaWinRate).ToList();
        var shown = ordered.Count > 5 ? ordered.Take(5).ToList() : ordered;
        foreach (var r in shown)
        {
            string tagPart = !string.IsNullOrWhiteSpace(r.ContextTag)
                ? $" [color=#FFD54F]({EscapeBb(r.ContextTag)})[/color]"
                : "";
            sb.AppendLine($"• [b]{EscapeBb(r.CardTitle)}[/b] → [color={r.ColorHex}][b]{r.Badge}[/b][/color]{tagPart}");
            if (AssistantModEntry.Settings.ShowDimensionBreakdown)
            {
                var top = r.DimDeltas.OrderByDescending(kv => Math.Abs(kv.Value)).Take(3);
                var parts = top.Select(kv =>
                {
                    string c = kv.Value > 0.005 ? "#36D7F7" : (kv.Value < -0.005 ? "#FF4D4F" : "#E2E8F0");
                    return $"[color={c}]{DimLabel(kv.Key)}:{(kv.Value >= 0 ? "+" : "")}{kv.Value * 100.0:F1}[/color]";
                });
                sb.AppendLine($"   ({string.Join(" | ", parts)})");
            }
        }
        if (ordered.Count > 5)
        {
            sb.AppendLine($"[color=#B0BEC5]共{ordered.Count}张, 仅显示前5张优选, 其余建议跳过[/color]");
        }

        _lastSectionText = sb.ToString();
        RefreshDisplay();
    }

    public void ShowShopRecommendations(DeckEvalResult baseEval, int gold, List<ShopRecommendation> items)
    {
        _lastEval = baseEval;
        var sb = new StringBuilder();
        sb.AppendLine($"[b]商店推荐[/b] | [color=#FFD54F][b]{gold}G[/b][/color] | 胜率 {FormatWinRateBold(baseEval.ExpectedWinRate)}");
        if (items.Count == 0)
        {
            sb.AppendLine("[color=#B0BEC5]当前无推荐可购项，建议保留金币。[/color]");
        }
        else
        {
            foreach (var it in items)
            {
                sb.AppendLine($"• [b]{it.Label}[/b] → [color={it.ColorHex}][b]{it.Badge}[/b][/color] [color=#B0BEC5]({it.Note})[/color]");
            }
        }

        _lastSectionText = sb.ToString();
        RefreshDisplay();
    }

    public void ShowRestSiteRecommendations(DeckEvalResult baseEval, RestRecommendation rec)
    {
        _lastEval = baseEval;
        var sb = new StringBuilder();
        sb.AppendLine($"[b]火堆推荐[/b] | 胜率 {FormatWinRateBold(baseEval.ExpectedWinRate)}");
        string col = rec.PreferRest ? "#FF9800" : "#36D7F7";
        sb.AppendLine($"[color={col}][b]{rec.Reason}[/b][/color]");
        if (rec.TopUpgrades.Count > 0)
        {
            sb.AppendLine("[b]推荐升级排序:[/b]");
            foreach (var u in rec.TopUpgrades)
            {
                sb.AppendLine($"• [b]{u.CardTitle}[/b] → [color={u.ColorHex}][b]{u.Badge}[/b][/color]");
            }
        }

        _lastSectionText = sb.ToString();
        RefreshDisplay();
    }

    public void ShowEventRecommendations(
        DeckEvalResult baseEval,
        string eventTitle,
        bool isAncient,
        string mapSummary,
        List<EventOptionRecommendation> options)
    {
        _lastEval = baseEval;
        var sb = new StringBuilder();
        string titleTag = isAncient
            ? $"[color=#FFD54F][b]先古之民 · {EscapeBb(eventTitle)}[/b][/color]"
            : $"[b]事件 · {EscapeBb(eventTitle)}[/b]";
        sb.AppendLine($"{titleTag} | 胜率 {FormatWinRateBold(baseEval.ExpectedWinRate)}");
        if (!string.IsNullOrWhiteSpace(mapSummary))
        {
            sb.AppendLine($"[color=#90CAF9]{EscapeBb(mapSummary)}[/color]");
        }

        if (options.Count == 0)
        {
            sb.AppendLine("[color=#B0BEC5]当前无可评估选项。[/color]");
        }
        else
        {
            bool markedTop = false;
            foreach (var opt in options)
            {
                if (opt.IsLocked)
                {
                    sb.AppendLine($"• [color=#78909C]{EscapeBb(opt.Title)} (已锁定)[/color]");
                    continue;
                }

                string prefix = !markedTop ? "[color=#FFD54F][b]★[/b][/color] " : "• ";
                markedTop = true;
                string sharePart = opt.SharePercent >= 1.0
                    ? $" [color=#FFD54F][b]{opt.SharePercent:F0}%[/b][/color]"
                    : "";
                string slPart = !string.IsNullOrEmpty(opt.SlTag)
                    ? (opt.SlTag == "不可SL"
                        ? $" [color=#FF4D4F][b][{opt.SlTag}][/b][/color]"
                        : $" [color=#FFA726][{opt.SlTag}][/color]")
                    : "";
                sb.AppendLine($"{prefix}[b]{EscapeBb(opt.Title)}[/b]{sharePart}{slPart} → [color={opt.ColorHex}][b]{opt.Badge}[/b][/color]");
                if (!string.IsNullOrWhiteSpace(opt.Note))
                {
                    sb.AppendLine($"   [color=#B0BEC5]{EscapeBb(opt.Note)}[/color]");
                }
            }
        }

        _lastSectionText = sb.ToString();
        RefreshDisplay();
    }

    private static string EscapeBb(string s) =>
        string.IsNullOrEmpty(s) ? "" : s.Replace("[", "(").Replace("]", ")");

    public void ShowPlannedMapRecommendations(
        DeckEvalResult eval,
        BossStrategyReport boss,
        string headerNote,
        List<PlannedRouteBranch> branches)
    {
        _lastEval = eval;
        var sb = new StringBuilder();
        string dbl = boss.HasSecondBoss ? " [A10双Boss]" : "";
        sb.AppendLine($"[b]动态路线规划[/b] | 胜率 {FormatWinRateBold(eval.ExpectedWinRate)}");
        if (!string.IsNullOrWhiteSpace(boss.BossTitle))
        {
            string gaps = boss.CounterGaps.Count > 0 ? $" · 缺:{string.Join("/", boss.CounterGaps.Take(2))}" : " · 对策齐备";
            sb.AppendLine($"[color=#FFD54F]Boss:{EscapeBb(boss.BossTitle)}{dbl}[/color][color=#B0BEC5]{EscapeBb(gaps)}[/color]");
        }
        if (!string.IsNullOrWhiteSpace(headerNote))
        {
            string col = headerNote.Contains("改道") ? "#FF4D4F" : "#36D7F7";
            sb.AppendLine($"[color={col}][b]{EscapeBb(headerNote)}[/b][/color]");
        }
        if (boss.HeldBossPotions.Count > 0)
        {
            sb.AppendLine($"[color=#A5D6A7]留药打Boss: {EscapeBb(string.Join("/", boss.HeldBossPotions.Distinct().Take(3)))}[/color]");
        }
        bool top = true;
        foreach (var b in branches)
        {
            string pfx = top ? "[color=#FFD54F][b]★[/b][/color] " : "• ";
            top = false;
            sb.AppendLine($"{pfx}[b]{EscapeBb(b.PointType)}[/b] {b.CoordText} [color=#90CAF9]({EscapeBb(b.RoutePreview)})[/color]");
            if (!string.IsNullOrWhiteSpace(b.Reason) && b.Reason != b.RoutePreview)
                sb.AppendLine($"   [color=#B0BEC5]{EscapeBb(b.Reason)}[/color]");
        }
        _lastSectionText = sb.ToString();
        RefreshDisplay();
    }

    public void ShowPostRunSummary(PostRunSummary s)
    {
        // Hide hex radar during post-run celebration so stats, badges, and quips stay crisp and spacious.
        _lastEval = null;
        var sb = new StringBuilder();

        string modeTag = s.GameMode switch
        {
            GameMode.Dread => "恐惧",
            GameMode.Daily => "每日",
            GameMode.Blitz => "极速",
            _ => "标准",
        };
        if (s.Victory)
        {
            string title = s.IsArchitectRoom ? "🏆 通关庆典 · 建筑师殿堂" : "🏆 征服尖塔 · 通关结算";
            sb.AppendLine($"[font_size=14][color=#FFD54F][b]{title}[/b][/color][/font_size]");
        }
        else
        {
            sb.AppendLine("[font_size=14][color=#FF8A80][b]💀 本局结算 · 复盘摘要[/b][/color][/font_size]");
        }

        string scorePart = s.Score > 0 ? $" · 分数 [color=#FFD54F][b]{s.Score}[/b][/color]" : "";
        string timePart = s.RunTimeSeconds > 0
            ? $" · {s.RunTimeSeconds / 60}分{s.RunTimeSeconds % 60:D2}秒"
            : "";
        sb.AppendLine($"[color=#90CAF9]{EscapeBb(s.CharacterName)} · {modeTag} A{s.Ascension}{scorePart}{timePart}[/color]");

        // Celebratory / witty lines right at the top!
        if (s.CelebrationLines.Count > 0)
        {
            sb.AppendLine();
            foreach (var line in s.CelebrationLines)
            {
                string lcol = s.Victory ? "#FFE082" : "#FFCCBC";
                sb.AppendLine($"[color={lcol}][b]「{EscapeBb(line)}」[/b][/color]");
            }
        }

        // Core & fun run statistics
        sb.AppendLine();
        sb.AppendLine("[b]📊 本局战绩[/b]");
        sb.AppendLine($"• 攀爬 [b]{s.FloorsClimbed}[/b]层 | 精英 [b]{s.ElitesKilled}[/b] | Boss [b]{s.BossesSlain}[/b] | 问号 [b]{s.UnknownsVisited}[/b]");
        string curseTag = s.CurseCount > 0 ? $" (含{s.CurseCount}诅咒)" : "";
        sb.AppendLine($"• 牌组 [b]{s.DeckSize}[/b]张 ({s.UpgradedCount}+){curseTag} | 遗物 [b]{s.RelicCount}[/b] | 删牌 [b]{s.CardsRemoved}[/b]");
        sb.AppendLine($"• 终局HP [b]{s.FinalHp}/{s.FinalMaxHp}[/b] | 承伤 [b]{s.DamageTaken}[/b] | 回复 [b]{s.HpHealed}[/b]");
        string turnPart = s.TotalTurns > 0 ? $" | 总回合 [b]{s.TotalTurns}[/b]" : "";
        sb.AppendLine($"• 金币 赚[b]{s.GoldGained}[/b]/花[b]{s.GoldSpent}[/b]/余[b]{s.FinalGold}[/b] | 喝药 [b]{s.PotionsUsed}[/b]{turnPart}");

        // AI Agreement / "基米局" meter
        if (s.AiTotalDecisions > 0)
        {
            double pct = (double)s.AiFollowedDecisions * 100.0 / s.AiTotalDecisions;
            string alignLabel;
            string alignCol;
            if (s.Victory && s.AiTotalDecisions >= 4 && pct < 30.0)
            {
                alignLabel = "叛逆基米局";
                alignCol = "#FF80AB";
            }
            else if (pct >= 80.0)
            {
                alignLabel = "AI最佳拍档";
                alignCol = "#A5D6A7";
            }
            else if (pct >= 50.0)
            {
                alignLabel = "灵性微调流";
                alignCol = "#80DEEA";
            }
            else
            {
                alignLabel = "自有主张流";
                alignCol = "#FFCC80";
            }
            sb.AppendLine($"• AI一致率 [color={alignCol}][b]{pct:F0}% ({s.AiFollowedDecisions}/{s.AiTotalDecisions} · {alignLabel})[/b][/color]");
            var subParts = new List<string>();
            if (s.AiCardTotal > 0) subParts.Add($"选牌{s.AiCardFollowed}/{s.AiCardTotal}");
            if (s.AiEventTotal > 0) subParts.Add($"事件{s.AiEventFollowed}/{s.AiEventTotal}");
            if (s.AiRestTotal > 0) subParts.Add($"火堆{s.AiRestFollowed}/{s.AiRestTotal}");
            if (s.AiMapTotal > 0) subParts.Add($"路线{s.AiMapFollowed}/{s.AiMapTotal}");
            if (subParts.Count > 0)
                sb.AppendLine($"   [color=#B0BEC5]({string.Join(" · ", subParts)})[/color]");
        }

        // Official STS2 Badges + witty badge commentary
        if (s.Badges.Count > 0)
        {
            sb.AppendLine();
            sb.AppendLine($"[b]🏅 本局徽章 ({s.Badges.Count})[/b]");
            var badgeTokens = s.Badges.Take(8).Select(b =>
            {
                string col = b.Rarity switch
                {
                    MegaCrit.Sts2.Core.Models.Badges.BadgeRarity.Gold => "#FFD54F",
                    MegaCrit.Sts2.Core.Models.Badges.BadgeRarity.Silver => "#CFD8DC",
                    MegaCrit.Sts2.Core.Models.Badges.BadgeRarity.Bronze => "#FFAB91",
                    _ => "#80DEEA",
                };
                string ico = b.Rarity switch
                {
                    MegaCrit.Sts2.Core.Models.Badges.BadgeRarity.Gold => "★",
                    MegaCrit.Sts2.Core.Models.Badges.BadgeRarity.Silver => "◆",
                    MegaCrit.Sts2.Core.Models.Badges.BadgeRarity.Bronze => "●",
                    _ => "✦",
                };
                return $"[color={col}][b]{ico}{EscapeBb(b.Title)}[/b][/color]";
            });
            sb.AppendLine(string.Join("  ", badgeTokens));
            foreach (var b in s.Badges.Take(2))
            {
                if (!string.IsNullOrWhiteSpace(b.Quip))
                    sb.AppendLine($"[color=#B0BEC5]↳ [{EscapeBb(b.Title)}] {EscapeBb(b.Quip)}[/color]");
            }
        }

        _lastSectionText = sb.ToString().TrimEnd();
        RefreshDisplay();
    }

    public void ShowMapRecommendations(DeckEvalResult eval, List<MapBranchRecommendation> branches)
    {
        _lastEval = eval;
        var sb = new StringBuilder();
        sb.AppendLine($"[b]地图推荐[/b] | 胜率 {FormatWinRateBold(eval.ExpectedWinRate)}");
        foreach (var b in branches)
        {
            sb.AppendLine($"• [b]{b.PointType}[/b] {b.CoordText} [color=#90CAF9]({b.Note})[/color]");
        }
        _lastSectionText = sb.ToString();
        RefreshDisplay();
    }

    public void RefreshCombatSummary()
    {
        var runState = AssistantModEntry.GetLiveRunState();
        var player = runState?.Players?.FirstOrDefault();
        if (runState == null || player == null) return;

        var deck = player.Deck?.Cards?.Where(c => c != null).ToList() ?? new();
        var eval = InGameEvaluator.EvaluateDeck(runState, player, deck);
        _lastEval = eval;

        var sb = new StringBuilder();
        var modeTag = AssistantModEntry.Settings.AssistMode == AssistMode.NoSL
            ? "[color=#FF4D4F][b][No-SL 公平模式][/b][/color]"
            : "[color=#FFA726][b][SL 透视模式][/b][/color]";

        sb.AppendLine($"{modeTag} A{runState.AscensionLevel} · Act {runState.CurrentActIndex + 1} F{runState.ActFloor}");
        sb.AppendLine($"[b]当前局势预期胜率:[/b] {FormatWinRateBold(eval.ExpectedWinRate)}");
        var bossRep = ActStrategyPlanner.AnalyzeBossStrategy(runState, player, eval);
        if (!string.IsNullOrWhiteSpace(bossRep.BossTitle))
        {
            string potHint = bossRep.HeldBossPotions.Count > 0 && runState.CurrentRoom?.RoomType != MegaCrit.Sts2.Core.Rooms.RoomType.Boss
                ? $" | 留药:{string.Join("/", bossRep.HeldBossPotions.Distinct().Take(2))}"
                : "";
            sb.AppendLine($"[color=#90CAF9]Boss: {EscapeBb(bossRep.BossTitle)}{EscapeBb(potHint)}[/color]");
        }

        var pcs = player.PlayerCombatState;
        if (CombatManager.Instance.IsInProgress && pcs?.DrawPile?.Cards != null)
        {
            string playAdvice = InGameEvaluator.RecommendCombatTurn(runState, player);
            if (!string.IsNullOrEmpty(playAdvice))
            {
                sb.AppendLine($"[color=#A5D6A7]{playAdvice}[/color]");
            }

            var drawCards = pcs.DrawPile.Cards.Where(c => c != null).ToList();
            if (AssistantModEntry.Settings.AssistMode == AssistMode.SL)
            {
                var nextFive = drawCards.Take(5).Select(c =>
                {
                    try { return string.IsNullOrWhiteSpace(c.Title) ? c.Id.Entry : c.Title; }
                    catch { return c.Id.Entry; }
                });
                sb.AppendLine($"[color=#FFCC80]抽牌堆顶(SL):[/color] {string.Join(" → ", nextFive)}");
            }
            else
            {
                int atk = drawCards.Count(c => c.Type == MegaCrit.Sts2.Core.Entities.Cards.CardType.Attack);
                int skl = drawCards.Count(c => c.Type == MegaCrit.Sts2.Core.Entities.Cards.CardType.Skill);
                int pwr = drawCards.Count(c => c.Type == MegaCrit.Sts2.Core.Entities.Cards.CardType.Power);
                int totalDraw = drawCards.Count;
                sb.AppendLine($"[color=#90CAF9]抽牌堆统计(No-SL无序):[/color] 余{totalDraw}张 (攻{atk}/技{skl}/能{pwr})");
            }
        }

        _lastSectionText = sb.ToString();
        RefreshDisplay();
    }

    private static string DimLabel(string key) => key switch
    {
        "frontload" => "爆发",
        "aoe" => "清杂",
        "defense" => "防御",
        "cycle" => "运转",
        "scaling" => "成长",
        "boss_tech" => "Boss",
        _ => key,
    };

    private void RefreshDisplay()
    {
        _contentLabel.Text = _lastSectionText;
        bool mapOpen = false;
        try { mapOpen = NMapScreen.Instance?.IsOpen == true; } catch { }
        _mapDrawRow.Visible = mapOpen;
        bool showRadar = AssistantModEntry.Settings.ShowDimensionBreakdown && _lastEval != null;
        _radarWrap.Visible = showRadar;
        if (showRadar && _lastEval != null)
        {
            _radarChart.UpdateStats(_lastEval.Dimensions, CurrentAct(), CurrentCharacter());
        }
        if (!_collapsed)
        {
            _panel.Size = Vector2.Zero;
        }
    }
}
