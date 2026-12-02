using System.Text;
using Godot;
using MegaCrit.Sts2.Core.Combat;
using MegaCrit.Sts2.Core.Entities.Players;
using MegaCrit.Sts2.Core.Runs;

namespace Sts2AssistantMod;

/// <summary>
/// Floating collapsible Godot 4.5 Overlay HUD for the STS2 AI Assistant.
/// Supports Card Rewards, Shop (with STS2 steep removal-cost warning), Rest Site (Rest vs Top-3 Smith),
/// Map Branch Recommendations, Combat Play Advice, No-SL / SL mode switch, and 6-dimension breakdown.
/// </summary>
public sealed class AssistantOverlayHud : CanvasLayer
{
    private readonly PanelContainer _panel;
    private readonly VBoxContainer _body;
    private readonly Button _collapseBtn;
    private readonly Button _modeBtn;
    private readonly Button _dimsBtn;
    private readonly Button _logBtn;
    private readonly Label _headerLabel;
    private readonly RichTextLabel _contentLabel;
    private bool _collapsed;
    private string _lastSectionText = "等待进入选牌、商店、火堆或战斗...";

    public AssistantOverlayHud()
    {
        Layer = 100;

        _panel = new PanelContainer
        {
            Position = new Vector2(18, 86),
            CustomMinimumSize = new Vector2(380, 48),
            MouseFilter = Control.MouseFilterEnum.Pass,
        };

        var rootBox = new VBoxContainer();
        rootBox.AddThemeConstantOverride("separation", 6);

        var topBar = new HBoxContainer();
        string engineTag = InGameEvaluator.NeuralEngine != null ? "Neural" : "解析式";
        _headerLabel = new Label { Text = $"STS2 AI 爬塔助手 [{engineTag}]" };
        _collapseBtn = new Button { Text = "收起" };
        _collapseBtn.Pressed += ToggleCollapse;
        topBar.AddChild(_headerLabel);
        topBar.AddChild(_collapseBtn);
        rootBox.AddChild(topBar);

        _body = new VBoxContainer();
        _body.AddThemeConstantOverride("separation", 6);

        var btnRow = new HBoxContainer();
        _modeBtn = new Button();
        _modeBtn.Pressed += ToggleAssistMode;
        _dimsBtn = new Button();
        _dimsBtn.Pressed += ToggleDimensions;
        _logBtn = new Button();
        _logBtn.Pressed += ToggleReviewLog;
        btnRow.AddChild(_modeBtn);
        btnRow.AddChild(_dimsBtn);
        btnRow.AddChild(_logBtn);
        _body.AddChild(btnRow);

        _contentLabel = new RichTextLabel
        {
            BbcodeEnabled = true,
            FitContent = true,
            CustomMinimumSize = new Vector2(364, 130),
            ScrollActive = false,
            MouseFilter = Control.MouseFilterEnum.Ignore,
        };
        _body.AddChild(_contentLabel);

        rootBox.AddChild(_body);
        _panel.AddChild(rootBox);
        AddChild(_panel);

        RefreshButtons();
        RefreshDisplay();
    }

    private void ToggleCollapse()
    {
        _collapsed = !_collapsed;
        _body.Visible = !_collapsed;
        _collapseBtn.Text = _collapsed ? "展开" : "收起";
    }

    private void ToggleAssistMode()
    {
        AssistantModEntry.Settings.AssistMode =
            AssistantModEntry.Settings.AssistMode == AssistMode.NoSL ? AssistMode.SL : AssistMode.NoSL;
        AssistantModEntry.SaveSettings();
        RefreshButtons();
        RefreshCombatSummary();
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

    private void RefreshButtons()
    {
        var isNoSl = AssistantModEntry.Settings.AssistMode == AssistMode.NoSL;
        _modeBtn.Text = isNoSl ? "档位: No-SL" : "档位: SL";
        _dimsBtn.Text = AssistantModEntry.Settings.ShowDimensionBreakdown ? "六维: 开" : "六维: 关";
        _logBtn.Text = AssistantModEntry.Settings.AutoExportReviewLog ? "复盘: 开" : "复盘: 关";
    }

    public void ShowCardRewardRatings(DeckEvalResult baseEval, List<CardOptionRating> ratings)
    {
        var sb = new StringBuilder();
        string src = baseEval.IsNeural ? "神经网络" : "解析式";
        sb.AppendLine($"[b]当前预期胜率 ({src}):[/b] [color=#FFD700]{baseEval.ExpectedWinRate * 100.0:F1}%[/color]  (跳过基准)");
        sb.AppendLine("[b]动态选牌评级:[/b]");

        foreach (var r in ratings.OrderByDescending(x => x.DeltaWinRate))
        {
            sb.AppendLine($"• [b]{r.CardTitle}[/b] → [color={r.ColorHex}][b]{r.Badge}[/b][/color]");
            if (AssistantModEntry.Settings.ShowDimensionBreakdown)
            {
                var top = r.DimDeltas.OrderByDescending(kv => Math.Abs(kv.Value)).Take(3);
                var parts = top.Select(kv => $"{DimLabel(kv.Key)}:{(kv.Value >= 0 ? "+" : "")}{kv.Value * 100.0:F1}");
                sb.AppendLine($"   [color=#B0BEC5]({string.Join(" | ", parts)})[/color]");
            }
        }

        if (AssistantModEntry.Settings.ShowDimensionBreakdown)
        {
            sb.AppendLine();
            sb.AppendLine(FormatCurrentDimensions(baseEval));
        }

        _lastSectionText = sb.ToString();
        RefreshDisplay();
    }

    public void ShowShopRecommendations(DeckEvalResult baseEval, int gold, List<ShopRecommendation> items)
    {
        var sb = new StringBuilder();
        sb.AppendLine($"[b]商店决策推荐[/b]  |  金币 [color=#FFD700]{gold}G[/color]  |  基准胜率 {baseEval.ExpectedWinRate * 100.0:F1}%");
        if (items.Count == 0)
        {
            sb.AppendLine("[color=#B0BEC5]当前无推荐可购项，建议保留金币。[/color]");
        }
        else
        {
            foreach (var it in items)
            {
                sb.AppendLine($"• [b]{it.Label}[/b] → [color={it.ColorHex}][b]{it.Badge}[/b][/color]  [color=#B0BEC5]({it.Note})[/color]");
            }
        }

        if (AssistantModEntry.Settings.ShowDimensionBreakdown)
        {
            sb.AppendLine();
            sb.AppendLine(FormatCurrentDimensions(baseEval));
        }

        _lastSectionText = sb.ToString();
        RefreshDisplay();
    }

    public void ShowRestSiteRecommendations(DeckEvalResult baseEval, RestRecommendation rec)
    {
        var sb = new StringBuilder();
        sb.AppendLine($"[b]火堆决策推荐[/b]  |  基准胜率 [color=#FFD700]{baseEval.ExpectedWinRate * 100.0:F1}%[/color]");
        string col = rec.PreferRest ? "#FF9800" : "#4CAF50";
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

    public void ShowMapRecommendations(DeckEvalResult eval, List<MapBranchRecommendation> branches)
    {
        var sb = new StringBuilder();
        sb.AppendLine($"[b]地图路线推荐[/b]  |  当前预期胜率 [color=#FFD700]{eval.ExpectedWinRate * 100.0:F1}%[/color]");
        foreach (var b in branches)
        {
            sb.AppendLine($"• [b]{b.PointType}[/b] {b.CoordText}  [color=#90CAF9]({b.Note})[/color]");
        }
        if (AssistantModEntry.Settings.ShowDimensionBreakdown)
        {
            sb.AppendLine();
            sb.AppendLine(FormatCurrentDimensions(eval));
        }
        _lastSectionText = sb.ToString();
        RefreshDisplay();
    }

    public void RefreshCombatSummary()
    {
        var runState = AssistantModEntry.CurrentRunState;
        var player = runState?.Players?.FirstOrDefault();
        if (runState == null || player == null) return;

        var deck = player.Deck?.Cards?.Where(c => c != null).ToList() ?? new();
        var eval = InGameEvaluator.EvaluateDeck(runState, player, deck);

        var sb = new StringBuilder();
        var modeTag = AssistantModEntry.Settings.AssistMode == AssistMode.NoSL
            ? "[color=#4CAF50][No-SL 公平模式][/color]"
            : "[color=#FF9800][SL 透视模式][/color]";

        sb.AppendLine($"{modeTag}  A{runState.AscensionLevel} · Act {runState.CurrentActIndex + 1} F{runState.ActFloor}");
        sb.AppendLine($"[b]当前局势预期胜率:[/b] [color=#FFD700]{eval.ExpectedWinRate * 100.0:F1}%[/color]");

        var pcs = player.PlayerCombatState;
        if (CombatManager.Instance.IsInProgress && pcs?.DrawPile?.Cards != null)
        {
            string playAdvice = InGameEvaluator.RecommendCombatTurn(player);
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

        if (AssistantModEntry.Settings.ShowDimensionBreakdown)
        {
            sb.AppendLine();
            sb.AppendLine(FormatCurrentDimensions(eval));
        }

        _lastSectionText = sb.ToString();
        RefreshDisplay();
    }

    private static string FormatCurrentDimensions(DeckEvalResult eval)
    {
        var items = eval.Dimensions.Select(kv => $"{DimLabel(kv.Key)} {kv.Value * 100.0:F0}");
        return $"[color=#B0BEC5]六维战力: {string.Join(" · ", items)}[/color]";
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
    }
}
