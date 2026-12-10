using System.Reflection;
using Godot;
using MegaCrit.Sts2.Core.Logging;
using MegaCrit.Sts2.Core.Map;
using MegaCrit.Sts2.Core.Nodes.Screens.Map;
using MegaCrit.Sts2.Core.Runs;

namespace Sts2AssistantMod;

/// <summary>
/// Renders the AI-recommended full-Act route directly onto STS2's native map canvas using the
/// game's own `NMapDrawings` quill-ink API (`BeginLineLocal` / `UpdateCurrentLinePositionLocal` / `StopLineLocal`).
///
/// Benefits:
/// - 100% native character ink color (`character.MapDrawingColor`), save-file persistence, native eraser support,
///   and automatic Co-op teammate sync.
/// - Scroll-invariant canvas transform (`drawings.GetGlobalTransform().Inverse() * node.GetGlobalRect().GetCenter()`).
/// - Dynamically re-evaluates and redraws the remaining path whenever player HP/deck/relics change!
/// </summary>
public static class MapRouteDrawer
{
    private static readonly FieldInfo? FMapPointDict = typeof(NMapScreen).GetField(
        "_mapPointDictionary", BindingFlags.Instance | BindingFlags.NonPublic | BindingFlags.Public);

    private static readonly FieldInfo? FBossPointNode = typeof(NMapScreen).GetField(
        "_bossPointNode", BindingFlags.Instance | BindingFlags.NonPublic | BindingFlags.Public);

    private static readonly FieldInfo? FStartingPointNode = typeof(NMapScreen).GetField(
        "_startingPointNode", BindingFlags.Instance | BindingFlags.NonPublic | BindingFlags.Public);

    private static string _lastAutoDrawnSig = "";

    public static void ResetSignature() => _lastAutoDrawnSig = "";

    public static bool ClearNativeDrawings()
    {
        try
        {
            var screen = NMapScreen.Instance;
            var drawings = screen?.Drawings;
            if (drawings == null) return false;
            drawings.ClearDrawnLinesLocal();
            _lastAutoDrawnSig = "";
            return true;
        }
        catch (Exception ex)
        {
            Log.Warn($"[STS2-AI-Assistant] ClearNativeDrawings error: {ex.Message}");
            return false;
        }
    }

    /// <summary>
    /// Schedule native route drawing on the next Godot idle frame so `NMapScreen` node layout is settled.
    /// </summary>
    public static void DrawRouteDeferred(RunState runState, IReadOnlyList<MapCoord> bestPath, bool forceRedraw)
    {
        if (bestPath == null || bestPath.Count == 0) return;
        int act = runState.CurrentActIndex;
        var curCoord = runState.CurrentMapCoord;
        string sig = $"{act}|{(curCoord.HasValue ? $"{curCoord.Value.col},{curCoord.Value.row}" : "start")}|" +
                     string.Join(">", bestPath.Select(c => $"{c.col},{c.row}"));
        if (!forceRedraw && sig == _lastAutoDrawnSig)
            return;

        var pathCopy = bestPath.ToList();
        Callable.From(() =>
        {
            if (DrawRouteImmediate(runState, pathCopy))
                _lastAutoDrawnSig = sig;
        }).CallDeferred();
    }

    public static bool DrawRouteImmediate(RunState runState, IReadOnlyList<MapCoord> bestPath)
    {
        try
        {
            var screen = NMapScreen.Instance;
            if (screen == null || !screen.IsOpen) return false;
            var drawings = screen.Drawings;
            if (drawings == null || !GodotObject.IsInstanceValid(drawings)) return false;
            if (bestPath == null || bestPath.Count == 0) return false;

            var dict = FMapPointDict?.GetValue(screen) as System.Collections.IDictionary;
            if (dict == null || dict.Count == 0) return false;

            Transform2D inv = drawings.GetGlobalTransform().Inverse();
            var waypoints = new List<Vector2>();

            void AddNodeCenter(Control? ctrl)
            {
                if (ctrl == null || !GodotObject.IsInstanceValid(ctrl)) return;
                Rect2 rect = ctrl.GetGlobalRect();
                Vector2 gCenter = rect.Size.LengthSquared() > 1f ? rect.GetCenter() : ctrl.GlobalPosition;
                Vector2 localPos = inv * gCenter;
                if (waypoints.Count == 0 || waypoints[^1].DistanceTo(localPos) > 6f)
                    waypoints.Add(localPos);
            }

            // 1. Anchor from current location (if already inside the Act) or starting point
            if (runState.CurrentMapCoord.HasValue && dict.Contains(runState.CurrentMapCoord.Value))
            {
                AddNodeCenter(dict[runState.CurrentMapCoord.Value] as Control);
            }
            else if (FStartingPointNode?.GetValue(screen) is Control startCtrl)
            {
                AddNodeCenter(startCtrl);
            }

            // 2. Connect every waypoint along the dynamically re-evaluated optimal path
            foreach (var coord in bestPath)
            {
                if (dict.Contains(coord))
                    AddNodeCenter(dict[coord] as Control);
            }

            // 3. Finish right at the Act Boss node at the top of the map
            if (FBossPointNode?.GetValue(screen) is Control bossCtrl)
                AddNodeCenter(bossCtrl);

            if (waypoints.Count < 2) return false;

            // Interpolate smooth intermediate points (~26px spacing) so strokes pass `_minimumPointDistance` cleanly
            var strokePts = new List<Vector2>(waypoints.Count * 4) { waypoints[0] };
            for (int i = 0; i < waypoints.Count - 1; i++)
            {
                Vector2 a = waypoints[i];
                Vector2 b = waypoints[i + 1];
                float dist = a.DistanceTo(b);
                int segs = Math.Clamp((int)MathF.Ceiling(dist / 26f), 1, 16);
                for (int s = 1; s <= segs; s++)
                {
                    float t = (float)s / segs;
                    strokePts.Add(a.Lerp(b, t));
                }
            }

            // Use STS2's native local drawing pipeline (auto-selects character ink color & eraser compatibility)
            drawings.ClearDrawnLinesLocal();
            drawings.BeginLineLocal(strokePts[0], DrawingMode.Drawing);
            for (int i = 1; i < strokePts.Count; i++)
                drawings.UpdateCurrentLinePositionLocal(strokePts[i]);
            drawings.StopLineLocal();
            return true;
        }
        catch (Exception ex)
        {
            Log.Warn($"[STS2-AI-Assistant] DrawRouteImmediate error: {ex.Message}");
            return false;
        }
    }
}
