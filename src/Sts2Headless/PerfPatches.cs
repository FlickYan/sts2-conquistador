using System.Reflection;
using System.Runtime.CompilerServices;
using System.Text;
using HarmonyLib;
using MegaCrit.Sts2.Core.Combat;
using MegaCrit.Sts2.Core.Entities.Creatures;
using MegaCrit.Sts2.Core.Entities.Players;
using MegaCrit.Sts2.Core.Helpers;
using MegaCrit.Sts2.Core.Map;

namespace Sts2Headless;

/// <summary>
/// 100% result-neutral headless performance patches (verified bit-exact against STS2 rules):
///   1. CombatState.Creatures / PlayerCreatures / Players snapshot cache (eliminates thousands of
///      LINQ `.Concat().ToList()` allocations per combat during hook iteration).
///   2. MapPathPruning.FindMatchingSegments reference-dedup fast path (~90ms -> ~2ms per Act,
///      exact DFS traversal order & identical RNG consumption).
///   3. StringHelper.Slugify thread-static cache (eliminates 3x regex allocations per ModelDb lookup).
///   4. Task.Delay headless fast-complete on the simulator thread (eliminates real 300ms event delays).
/// Set `STS2_NO_PERF_PATCHES=1` to disable for A/B bit-exact parity verification.
/// </summary>
public static class PerfPatches
{
    public static int OwnerThreadId { get; set; } = -1;
    public static bool Installed { get; private set; }

    sealed class CombatListsCache
    {
        public Creature[] Allies = Array.Empty<Creature>();
        public Creature[] Enemies = Array.Empty<Creature>();
        public IReadOnlyList<Creature>? Creatures;
        public IReadOnlyList<Creature>? PlayerCreatures;
        public IReadOnlyList<Player>? Players;
    }

    static readonly ConditionalWeakTable<CombatState, CombatListsCache> _combatCaches = new();
    static readonly AccessTools.FieldRef<CombatState, List<Creature>>? _alliesRef = TryFieldRef("_allies");
    static readonly AccessTools.FieldRef<CombatState, List<Creature>>? _enemiesRef = TryFieldRef("_enemies");

    [ThreadStatic] static Dictionary<string, string>? _slugCache;
    [ThreadStatic] static int _delayStreak;
    [ThreadStatic] static long _delayWindowTick;

    static AccessTools.FieldRef<CombatState, List<Creature>>? TryFieldRef(string fieldName)
    {
        try { return AccessTools.FieldRefAccess<CombatState, List<Creature>>(fieldName); }
        catch { return null; }
    }

    public static void Install()
    {
        if (Installed) return;
        if (!string.IsNullOrEmpty(Environment.GetEnvironmentVariable("STS2_NO_PERF_PATCHES")))
        {
            Console.Error.WriteLine("[INFO] PerfPatches disabled via STS2_NO_PERF_PATCHES=1");
            return;
        }

        OwnerThreadId = Environment.CurrentManagedThreadId;
        var h = new Harmony("sts2headless.perfpatches");
        int patched = 0;

        // 1. CombatState.Creatures / PlayerCreatures / Players snapshot cache
        if (_alliesRef != null && _enemiesRef != null)
        {
            patched += TryPatchGetter(h, typeof(CombatState), nameof(CombatState.Creatures), nameof(CreaturesPrefix));
            patched += TryPatchGetter(h, typeof(CombatState), nameof(CombatState.PlayerCreatures), nameof(PlayerCreaturesPrefix));
            patched += TryPatchGetter(h, typeof(CombatState), nameof(CombatState.Players), nameof(PlayersPrefix));
        }

        // 2. MapPathPruning.FindMatchingSegments fast reference-dedup
        try
        {
            var mMap = typeof(MapPathPruning).GetMethod(nameof(MapPathPruning.FindMatchingSegments),
                BindingFlags.Public | BindingFlags.NonPublic | BindingFlags.Static);
            if (mMap != null)
            {
                h.Patch(mMap, prefix: new HarmonyMethod(typeof(PerfPatches), nameof(FindMatchingSegmentsPrefix)));
                patched++;
            }
        }
        catch (Exception ex)
        {
            Console.Error.WriteLine($"[WARN] PerfPatches MapGen skip: {ex.Message}");
        }

        // 3. StringHelper.Slugify thread-static cache
        try
        {
            var mSlug = typeof(StringHelper).GetMethod(nameof(StringHelper.Slugify),
                BindingFlags.Public | BindingFlags.Static, null, new[] { typeof(string) }, null);
            if (mSlug != null)
            {
                h.Patch(mSlug,
                    prefix: new HarmonyMethod(typeof(PerfPatches), nameof(SlugifyPrefix)),
                    postfix: new HarmonyMethod(typeof(PerfPatches), nameof(SlugifyPostfix)));
                patched++;
            }
        }
        catch (Exception ex)
        {
            Console.Error.WriteLine($"[WARN] PerfPatches Slugify skip: {ex.Message}");
        }

        // 4. Task.Delay headless fast-complete on simulator thread
        try
        {
            var delayPrefix = new HarmonyMethod(typeof(PerfPatches), nameof(TaskDelayPrefix));
            foreach (var m in typeof(Task).GetMethods(BindingFlags.Public | BindingFlags.Static))
            {
                if (m.Name != nameof(Task.Delay)) continue;
                var ps = m.GetParameters();
                // Patch simple ms/TimeSpan overloads without CancellationToken or with CancellationToken
                if (ps.Length >= 1 && (ps[0].ParameterType == typeof(int) || ps[0].ParameterType == typeof(TimeSpan)))
                {
                    h.Patch(m, prefix: delayPrefix);
                    patched++;
                }
            }
        }
        catch (Exception ex)
        {
            Console.Error.WriteLine($"[WARN] PerfPatches Task.Delay skip: {ex.Message}");
        }

        Installed = true;
        Console.Error.WriteLine($"[INFO] PerfPatches installed ({patched} hooks: CombatState cache, MapGen fast-pruning, Slugify cache, Task.Delay)");
    }

    static int TryPatchGetter(Harmony h, Type t, string propName, string prefixName)
    {
        try
        {
            var getter = t.GetProperty(propName, BindingFlags.Public | BindingFlags.Instance)?.GetGetMethod(true);
            if (getter == null) return 0;
            h.Patch(getter, prefix: new HarmonyMethod(typeof(PerfPatches), prefixName));
            return 1;
        }
        catch (Exception ex)
        {
            Console.Error.WriteLine($"[WARN] PerfPatches {t.Name}.{propName} skip: {ex.Message}");
            return 0;
        }
    }

    static CombatListsCache GetValidCache(CombatState cs)
    {
        var c = _combatCaches.GetOrCreateValue(cs);
        var allies = _alliesRef!(cs);
        var enemies = _enemiesRef!(cs);
        if (c.Creatures == null || !SameRefs(c.Allies, allies) || !SameRefs(c.Enemies, enemies))
        {
            c.Allies = allies.ToArray();
            c.Enemies = enemies.ToArray();
            var all = new List<Creature>(c.Allies.Length + c.Enemies.Length);
            all.AddRange(c.Allies);
            all.AddRange(c.Enemies);
            var pcs = new List<Creature>(c.Allies.Length);
            var pls = new List<Player>(c.Allies.Length);
            for (int i = 0; i < all.Count; i++)
            {
                var cr = all[i];
                if (cr.IsPlayer)
                {
                    pcs.Add(cr);
                    if (cr.Player != null) pls.Add(cr.Player);
                }
            }
            c.Creatures = all;
            c.PlayerCreatures = pcs;
            c.Players = pls;
        }
        return c;
    }

    static bool SameRefs(Creature[] snap, List<Creature> cur)
    {
        if (snap.Length != cur.Count) return false;
        for (int i = 0; i < snap.Length; i++)
            if (!ReferenceEquals(snap[i], cur[i])) return false;
        return true;
    }

    static bool CreaturesPrefix(CombatState __instance, ref IReadOnlyList<Creature> __result)
    {
        __result = GetValidCache(__instance).Creatures!;
        return false;
    }

    static bool PlayerCreaturesPrefix(CombatState __instance, ref IReadOnlyList<Creature> __result)
    {
        __result = GetValidCache(__instance).PlayerCreatures!;
        return false;
    }

    static bool PlayersPrefix(CombatState __instance, ref IReadOnlyList<Player> __result)
    {
        __result = GetValidCache(__instance).Players!;
        return false;
    }

    // ─── Fast Result-Neutral MapPathPruning.FindMatchingSegments ───

    readonly struct MapSeg(MapPoint[] arr, int start, int len) : IEquatable<MapSeg>
    {
        public readonly MapPoint[] Arr = arr;
        public readonly int Start = start;
        public readonly int Len = len;

        public bool Equals(MapSeg o)
        {
            if (Len != o.Len) return false;
            for (int k = 0; k < Len; k++)
                if (!ReferenceEquals(Arr[Start + k], o.Arr[o.Start + k])) return false;
            return true;
        }

        public override bool Equals(object? obj) => obj is MapSeg s && Equals(s);

        public override int GetHashCode()
        {
            var hc = new HashCode();
            for (int k = 0; k < Len; k++) hc.Add(RuntimeHelpers.GetHashCode(Arr[Start + k]));
            return hc.ToHashCode();
        }
    }

    static bool FindMatchingSegmentsPrefix(MapPoint startingMapPoint, ref List<List<MapPoint[]>> __result)
    {
        var segments = new SortedDictionary<string, List<MapPoint[]>>(StringComparer.Ordinal);
        var seen = new HashSet<MapSeg>();
        var path = new MapPoint[64];
        int depth = 0;

        void Visit(MapPoint p)
        {
            if (depth == path.Length) Array.Resize(ref path, path.Length * 2);
            path[depth++] = p;
            if (p.PointType == MapPointType.Boss) AddSegments(path, depth, segments, seen);
            else foreach (var child in p.Children) Visit(child);
            depth--;
        }

        Visit(startingMapPoint);
        var res = new List<List<MapPoint[]>>();
        foreach (var l in segments.Values)
            if (l.Count > 1) res.Add(l);
        __result = res;
        return false;
    }

    static void AddSegments(MapPoint[] path, int count, SortedDictionary<string, List<MapPoint[]>> segments, HashSet<MapSeg> seen)
    {
        for (int i = 0; i < count - 1; i++)
        {
            var start = path[i];
            if (!(start.Children.Count > 1 || start.coord.row == 0)) continue;
            for (int j = 2; j < count - i; j++)
            {
                if (path[i + j].parents.Count < 2) continue;
                var view = new MapSeg(path, i, j + 1);
                if (seen.Contains(view)) continue;
                var array = new MapPoint[j + 1];
                Array.Copy(path, i, array, 0, j + 1);
                seen.Add(new MapSeg(array, 0, array.Length));
                string key = SegKey(array);
                if (!segments.TryGetValue(key, out var list))
                {
                    segments[key] = new List<MapPoint[]> { array };
                }
                else if (!AnyOverlapping(list, array))
                {
                    list.Add(array);
                }
            }
        }
    }

    static string SegKey(MapPoint[] seg)
    {
        var sb = new StringBuilder(32);
        MapPoint a = seg[0], b = seg[^1];
        if (a.coord.row == 0)
            sb.Append(a.coord.row).Append('-').Append(b.coord.col).Append(',').Append(b.coord.row).Append('-');
        else
            sb.Append(a.coord.col).Append(',').Append(a.coord.row).Append('-').Append(b.coord.col).Append(',').Append(b.coord.row).Append('-');
        for (int k = 0; k < seg.Length; k++)
        {
            if (k > 0) sb.Append(',');
            sb.Append((int)seg[k].PointType);
        }
        return sb.ToString();
    }

    static bool AnyOverlapping(List<MapPoint[]> list, MapPoint[] b)
    {
        for (int idx = 0; idx < list.Count; idx++)
        {
            var a = list[idx];
            if (a.Length < 3 || b.Length < 3) continue;
            for (int i = 1; i <= a.Length - 2; i++)
                if (Equals(a[i], b[i])) return true;
        }
        return false;
    }

    // ─── Thread-Static StringHelper.Slugify Cache ───

    static bool SlugifyPrefix(string txt, ref string __result, out bool __state)
    {
        __state = false;
        if (txt == null) return true;
        if ((_slugCache ??= new Dictionary<string, string>(512)).TryGetValue(txt, out var r))
        {
            __result = r;
            __state = true;
            return false;
        }
        return true;
    }

    static void SlugifyPostfix(string txt, string __result, bool __state)
    {
        if (__state || txt == null || __result == null) return;
        var c = _slugCache ??= new Dictionary<string, string>(512);
        if (c.Count < 4096) c[txt] = __result;
    }

    // ─── Simulator-Thread Task.Delay Fast-Complete ───

    static bool TaskDelayPrefix(ref Task __result)
    {
        if (Environment.CurrentManagedThreadId != OwnerThreadId) return true;
        long now = Environment.TickCount64;
        if (now != _delayWindowTick)
        {
            _delayWindowTick = now;
            _delayStreak = 0;
        }
        if (++_delayStreak > 50_000) return true; // Safety valve against tight while(paused) loops
        __result = Task.CompletedTask;
        return false;
    }
}
