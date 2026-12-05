using System.Text;
using MegaCrit.Sts2.Core.Entities.Cards;
using MegaCrit.Sts2.Core.Entities.Players;
using MegaCrit.Sts2.Core.Entities.Relics;
using MegaCrit.Sts2.Core.Models;
using MegaCrit.Sts2.Core.Runs;

namespace Sts2AssistantMod;

public sealed record NeuralScore(
    double WinProb,
    double Act1Clear,
    double Act2Clear,
    double Act3Clear,
    double Progress,
    double Composite
);

/// <summary>
/// Zero-dependency pure C# float32 inference engine for Sts2EntityValueNet (.sts2w format).
/// Bit-compatible with python/sts2_ai/neural_net.py (Linear, LayerNorm, GELU, Pre-LN TransformerEncoder,
/// global-conditioned MultiheadAttention pooling, masked mean pooling, and 5-head output MLP).
/// </summary>
public sealed class NeuralValueEngine
{
    public const string Magic = "S2VN";
    public int CardDim { get; }
    public int GlobalDim { get; }
    public int DModel { get; }
    public int NHeads { get; }
    public int NLayers { get; }
    public string SourcePath { get; }

    private readonly Dictionary<string, float[]> _tensors;

    private NeuralValueEngine(
        int cardDim,
        int globalDim,
        int dModel,
        int nHeads,
        int nLayers,
        string sourcePath,
        Dictionary<string, float[]> tensors)
    {
        CardDim = cardDim;
        GlobalDim = globalDim;
        DModel = dModel;
        NHeads = nHeads;
        NLayers = nLayers;
        SourcePath = sourcePath;
        _tensors = tensors;
    }

    public static NeuralValueEngine? TryLoad(string path)
    {
        if (!File.Exists(path)) return null;
        using var fs = File.OpenRead(path);
        using var br = new BinaryReader(fs, Encoding.UTF8);

        var magicBytes = br.ReadBytes(4);
        if (Encoding.ASCII.GetString(magicBytes) != Magic)
            throw new InvalidDataException($"Invalid .sts2w magic in {path}");

        int version = br.ReadInt32();
        if (version != 1)
            throw new InvalidDataException($"Unsupported .sts2w version {version}");

        int cardDim = br.ReadInt32();
        int globalDim = br.ReadInt32();
        int dModel = br.ReadInt32();
        int nHeads = br.ReadInt32();
        int nLayers = br.ReadInt32();
        int numTensors = br.ReadInt32();

        var tensors = new Dictionary<string, float[]>(numTensors, StringComparer.Ordinal);
        for (int t = 0; t < numTensors; t++)
        {
            int nameLen = br.ReadInt32();
            string name = Encoding.UTF8.GetString(br.ReadBytes(nameLen));
            int ndim = br.ReadInt32();
            int total = 1;
            for (int d = 0; d < ndim; d++)
            {
                total *= br.ReadInt32();
            }
            var data = new float[total];
            var raw = br.ReadBytes(total * 4);
            Buffer.BlockCopy(raw, 0, data, 0, raw.Length);
            tensors[name] = data;
        }

        return new NeuralValueEngine(cardDim, globalDim, dModel, nHeads, nLayers, path, tensors);
    }

    public NeuralScore Score(float[] globalVec, float[][] cardVecs)
    {
        int d = DModel;
        int l = Math.Max(1, Math.Min(cardVecs.Length, 48));

        // 1. global_proj: Linear(GlobalDim -> D) -> LayerNorm(D) -> GELU
        var gEmb = new float[d];
        var gIn = FitVector(globalVec, GlobalDim);
        Linear(gIn, _tensors["global_proj.0.weight"], _tensors["global_proj.0.bias"], gEmb, GlobalDim, d);
        LayerNormInPlace(gEmb, _tensors["global_proj.1.weight"], _tensors["global_proj.1.bias"]);
        GeluInPlace(gEmb);

        // 2. card_proj: [L, CardDim] -> [L, D]
        var seq = new float[l][];
        var cpW = _tensors["card_proj.0.weight"];
        var cpB = _tensors["card_proj.0.bias"];
        var cpLnW = _tensors["card_proj.1.weight"];
        var cpLnB = _tensors["card_proj.1.bias"];
        for (int i = 0; i < l; i++)
        {
            var tok = new float[d];
            var cIn = i < cardVecs.Length ? FitVector(cardVecs[i], CardDim) : new float[CardDim];
            Linear(cIn, cpW, cpB, tok, CardDim, d);
            LayerNormInPlace(tok, cpLnW, cpLnB);
            GeluInPlace(tok);
            seq[i] = tok;
        }

        // 3. deck_encoder: Pre-LN TransformerEncoderLayer x NLayers (dim_feedforward = 2 * D)
        int ffDim = d * 2;
        for (int layer = 0; layer < NLayers; layer++)
        {
            string pfx = $"deck_encoder.layers.{layer}.";

            // Pre-LN Self-Attention
            var norm1Out = new float[l][];
            var ln1W = _tensors[pfx + "norm1.weight"];
            var ln1B = _tensors[pfx + "norm1.bias"];
            for (int i = 0; i < l; i++)
            {
                var tmp = (float[])seq[i].Clone();
                LayerNormInPlace(tmp, ln1W, ln1B);
                norm1Out[i] = tmp;
            }

            var attnOut = MultiHeadAttention(
                norm1Out, norm1Out,
                _tensors[pfx + "self_attn.in_proj_weight"],
                _tensors[pfx + "self_attn.in_proj_bias"],
                _tensors[pfx + "self_attn.out_proj.weight"],
                _tensors[pfx + "self_attn.out_proj.bias"],
                d, NHeads);

            for (int i = 0; i < l; i++)
                for (int j = 0; j < d; j++)
                    seq[i][j] += attnOut[i][j];

            // Pre-LN Feed-Forward (D -> 2D -> GELU -> D)
            var ln2W = _tensors[pfx + "norm2.weight"];
            var ln2B = _tensors[pfx + "norm2.bias"];
            var lin1W = _tensors[pfx + "linear1.weight"];
            var lin1B = _tensors[pfx + "linear1.bias"];
            var lin2W = _tensors[pfx + "linear2.weight"];
            var lin2B = _tensors[pfx + "linear2.bias"];
            var hid = new float[ffDim];
            var ffOut = new float[d];

            for (int i = 0; i < l; i++)
            {
                var tmp = (float[])seq[i].Clone();
                LayerNormInPlace(tmp, ln2W, ln2B);
                Linear(tmp, lin1W, lin1B, hid, d, ffDim);
                GeluInPlace(hid);
                Linear(hid, lin2W, lin2B, ffOut, ffDim, d);
                for (int j = 0; j < d; j++)
                    seq[i][j] += ffOut[j];
            }
        }

        // 4. Global-conditioned MultiheadAttention pooling: Q = [gEmb], K=V=seq
        var attnPoolArr = MultiHeadAttention(
            new[] { gEmb }, seq,
            _tensors["pool_attn.in_proj_weight"],
            _tensors["pool_attn.in_proj_bias"],
            _tensors["pool_attn.out_proj.weight"],
            _tensors["pool_attn.out_proj.bias"],
            d, NHeads);
        var attnPool = attnPoolArr[0];

        // 5. Mean pooling over deck tokens
        var meanPool = new float[d];
        float invL = 1.0f / l;
        for (int i = 0; i < l; i++)
            for (int j = 0; j < d; j++)
                meanPool[j] += seq[i][j] * invL;

        // 6. Concat [gEmb, attnPool, meanPool] -> 3D
        var fused = new float[d * 3];
        Array.Copy(gEmb, 0, fused, 0, d);
        Array.Copy(attnPool, 0, fused, d, d);
        Array.Copy(meanPool, 0, fused, d * 2, d);

        // 7. Head MLP: Linear(3D->2D) -> LN -> GELU -> Linear(2D->D) -> LN -> GELU -> Linear(D->5)
        var h1 = new float[d * 2];
        Linear(fused, _tensors["head.0.weight"], _tensors["head.0.bias"], h1, d * 3, d * 2);
        LayerNormInPlace(h1, _tensors["head.1.weight"], _tensors["head.1.bias"]);
        GeluInPlace(h1);

        var h2 = new float[d];
        Linear(h1, _tensors["head.4.weight"], _tensors["head.4.bias"], h2, d * 2, d);
        LayerNormInPlace(h2, _tensors["head.5.weight"], _tensors["head.5.bias"]);
        GeluInPlace(h2);

        var logits = new float[5];
        Linear(h2, _tensors["head.7.weight"], _tensors["head.7.bias"], logits, d, 5);

        double winP = Sigmoid(logits[0]);
        double a1 = Sigmoid(logits[1]);
        double a2 = Sigmoid(logits[2]);
        double a3 = Sigmoid(logits[3]);
        double prog = Sigmoid(logits[4]);
        double comp = 0.45 * winP + 0.25 * a3 + 0.15 * a2 + 0.10 * a1 + 0.05 * prog;
        return new NeuralScore(winP, a1, a2, a3, prog, comp);
    }

    public NeuralScore EvaluateLiveState(
        RunState runState,
        Player player,
        IReadOnlyList<CardModel> deck,
        int goldDelta = 0,
        int hpDelta = 0,
        int maxHpDelta = 0,
        RelicModel? extraRelic = null)
    {
        var gBase = EncodeGlobalState(runState, player, deck, goldDelta, hpDelta, maxHpDelta, extraRelic != null ? 1 : 0);
        float[] gVec;
        if (GlobalDim > 22)
        {
            var rVec = EncodeMacroRelicFeatures(player, extraRelic);
            gVec = new float[gBase.Length + rVec.Length];
            Array.Copy(gBase, 0, gVec, 0, gBase.Length);
            Array.Copy(rVec, 0, gVec, gBase.Length, rVec.Length);
        }
        else
        {
            gVec = gBase;
        }

        int n = Math.Min(deck.Count, 48);
        var cardVecs = new float[Math.Max(1, n)][];
        if (n == 0)
        {
            cardVecs[0] = new float[28];
        }
        else
        {
            for (int i = 0; i < n; i++)
                cardVecs[i] = EncodeCard(deck[i]);
        }
        return Score(gVec, cardVecs);
    }

    // ─── Feature encoders aligned 1:1 with python/sts2_ai/features.py ───

    private static float GetVar(CardModel c, params string[] names)
    {
        try
        {
            foreach (var dv in c.DynamicVars.Values)
            {
                var low = dv.Name.ToLowerInvariant();
                foreach (var n in names)
                    if (low == n) return (float)dv.BaseValue;
            }
        }
        catch { }
        return 0f;
    }

    private static float[] EncodeCard(CardModel c)
    {
        float cost = c.EnergyCost?.GetResolved() ?? 1;
        bool isX = c.EnergyCost?.CostsX ?? false;
        bool upgraded = c.IsUpgraded;
        float hits = Math.Max(1f, GetVar(c, "repeat", "hits"));
        float dmg = GetVar(c, "damage", "calculateddamage") * hits;
        float blk = GetVar(c, "block", "calculatedblock");
        float draw = GetVar(c, "cards", "carddraw", "draw");
        float energy = GetVar(c, "energy");
        float heal = GetVar(c, "heal");
        bool isAoe = c.TargetType is TargetType.AllEnemies or TargetType.RandomEnemy;
        bool vuln = GetVar(c, "vulnerablepower", "vulnerable") > 0;
        bool weak = GetVar(c, "weakpower", "weak") > 0;
        bool str = GetVar(c, "strengthpower", "strength") > 0;
        bool exhausts = c.Keywords?.Contains(CardKeyword.Exhaust) ?? false;
        bool isScaling = str || c.Type == CardType.Power;
        bool isCurseOrStatus = c.Type is CardType.Curse or CardType.Status;

        var v = new float[28];
        v[0] = Math.Min(Math.Max(cost, 0f), 5f) / 5f;
        v[1] = isX ? 1f : 0f;
        v[2] = upgraded ? 1f : 0f;
        v[3] = Math.Min(dmg, 40f) / 40f;
        v[4] = Math.Min(blk, 40f) / 40f;
        v[5] = Math.Min(draw, 5f) / 5f;
        v[6] = Math.Min(energy, 3f) / 3f;
        v[7] = Math.Min(heal, 15f) / 15f;
        v[8] = Math.Min(hits, 5f) / 5f;
        v[9] = isAoe ? 1f : 0f;
        v[10] = vuln ? 1f : 0f;
        v[11] = weak ? 1f : 0f;
        v[12] = str ? 1f : 0f;
        v[13] = exhausts ? 1f : 0f;
        v[14] = isScaling ? 1f : 0f;
        v[15] = isCurseOrStatus ? 1f : 0f;

        // CARD_TYPES = ("Attack", "Skill", "Power", "Status", "Curse")
        v[16] = c.Type == CardType.Attack ? 1f : 0f;
        v[17] = c.Type == CardType.Skill ? 1f : 0f;
        v[18] = c.Type == CardType.Power ? 1f : 0f;
        v[19] = c.Type == CardType.Status ? 1f : 0f;
        v[20] = c.Type == CardType.Curse ? 1f : 0f;

        // CARD_RARITIES = ("Basic", "Common", "Uncommon", "Rare", "Special", "Curse", "Status")
        v[21] = c.Rarity == CardRarity.Basic ? 1f : 0f;
        v[22] = c.Rarity == CardRarity.Common ? 1f : 0f;
        v[23] = c.Rarity == CardRarity.Uncommon ? 1f : 0f;
        v[24] = c.Rarity == CardRarity.Rare ? 1f : 0f;
        v[25] = c.Rarity == CardRarity.Event || c.Rarity == CardRarity.Quest || c.Rarity == CardRarity.Token ? 1f : 0f;
        v[26] = c.Rarity == CardRarity.Curse ? 1f : 0f;
        v[27] = c.Rarity == CardRarity.Status ? 1f : 0f;
        return v;
    }

    private static float[] EncodeGlobalState(
        RunState runState,
        Player player,
        IReadOnlyList<CardModel> deck,
        int goldDelta,
        int hpDelta = 0,
        int maxHpDelta = 0,
        int relicCountDelta = 0)
    {
        float maxHp = Math.Max(1f, (player.Creature?.MaxHp ?? 80) + maxHpDelta);
        float hp = Math.Clamp((player.Creature?.CurrentHp ?? 64) + hpDelta, 0f, maxHp);
        float block = player.Creature?.Block ?? 0;
        float gold = Math.Max(0f, player.Gold + goldDelta);
        float act = runState.CurrentActIndex + 1;
        float floor = runState.ActFloor;
        float asc = runState.AscensionLevel;
        float playersCnt = Math.Max(1, runState.Players?.Count ?? 1);
        int potCount = player.Potions?.Count(p => p != null) ?? 0;
        int maxPots = Math.Max(2, player.MaxPotionCount);
        string mode = runState.GameMode.ToString().ToLowerInvariant();

        var v = new float[22];
        v[0] = hp / maxHp;
        v[1] = Math.Min(maxHp, 150f) / 150f;
        v[2] = Math.Min(block, 60f) / 60f;
        v[3] = Math.Min(gold, 600f) / 600f;
        v[4] = act / 3f;
        v[5] = floor / 17f;
        v[6] = asc / 10f;
        v[7] = Math.Min(playersCnt, 4f) / 4f;
        v[8] = 0f;  // energy (macro)
        v[9] = 3f / 6f;
        v[10] = 0f; // round
        v[11] = Math.Min((float)deck.Count, 45f) / 45f;
        v[12] = Math.Min((float)((player.Relics?.Count ?? 0) + relicCountDelta), 25f) / 25f;
        v[13] = Math.Min((float)potCount, 5f) / 5f;
        v[14] = Math.Min((float)maxPots, 5f) / 5f;
        v[15] = 0f;
        v[16] = 0f;
        v[17] = 0f;
        v[18] = 0f;
        v[19] = mode == "standard" ? 1f : 0f;
        v[20] = mode == "blitz" ? 1f : 0f;
        v[21] = mode == "dread" ? 1f : 0f;
        return v;
    }

    private static float[] EncodeMacroRelicFeatures(Player player, RelicModel? extraRelic = null)
    {
        IEnumerable<RelicModel> allRelics = player.Relics ?? Enumerable.Empty<RelicModel>();
        if (extraRelic != null) allRelics = allRelics.Append(extraRelic);

        float nRel = 0;
        float nBoss = 0, nRare = 0, hasBb = 0, hasEnergy = 0, hasDraw = 0, hasStr = 0, hasBlk = 0;
        float hasExh = 0, hasHeal = 0, hasVuln = 0;
        float hasPyr = 0, hasSnecko = 0, hasIce = 0, hasMum = 0, hasOri = 0, hasChoker = 0, hasChain = 0, hasPhrog = 0;
        float cntSum = 0;

        foreach (var r in allRelics)
        {
            if (r == null) continue;
            nRel += 1f;
            var rid = r.Id.ToString().ToUpperInvariant();
            var rarity = r.Rarity;
            if (rarity == RelicRarity.Ancient) nBoss += 1f;
            else if (rarity == RelicRarity.Rare) nRare += 1f;

            if (rid.Contains("BURNING_BLOOD") || rid.Contains("BLACK_BLOOD")) { hasBb = 1f; hasHeal = 1f; }
            if (rid.Contains("RUNIC_PYRAMID")) hasPyr = 1f;
            if (rid.Contains("SNECKO_EYE")) { hasSnecko = 1f; hasDraw = 1f; }
            if (rid.Contains("ICE_CREAM")) hasIce = 1f;
            if (rid.Contains("MUMMIFIED_HAND")) hasMum = 1f;
            if (rid.Contains("ORICHALCUM")) { hasOri = 1f; hasBlk = 1f; }
            if (rid.Contains("VELVET_CHOKER")) { hasChoker = 1f; hasEnergy = 1f; }
            if (rid.Contains("KUNAI") || rid.Contains("SHURIKEN") || rid.Contains("ORNAMENTAL_FAN")) hasChain = 1f;
            if (rid.Contains("PAPER_PHROG") || rid.Contains("BRIMSTONE")) { hasPhrog = 1f; hasStr = 1f; }
            if (rid.Contains("CHARONS_ASHES")) hasExh = 1f;
            if (rid.Contains("PHILOSOPHERS_STONE") || rid.Contains("SOZU") || rid.Contains("ECTOPLASM") || rid.Contains("COFFEE") || rid.Contains("FUSION") || rid.Contains("BLOOD_SOAKED_ROSE")) hasEnergy = 1f;
            if (rid.Contains("VAJRA") || rid.Contains("GIRYA") || rid.Contains("RED_SKULL") || rid.Contains("SHURIKEN")) hasStr = 1f;
            if (rid.Contains("ANCHOR") || rid.Contains("HORN_CLEAT") || rid.Contains("CAPTAINS_WHEEL") || rid.Contains("SELF_FORMING_CLAY")) hasBlk = 1f;
            if (rid.Contains("BAG_OF_PREP") || rid.Contains("CENTENNIAL") || rid.Contains("POCKETWATCH")) hasDraw = 1f;
            if (rid.Contains("BAG_OF_MARBLES") || rid.Contains("RED_MASK")) hasVuln = 1f;
            if (rid.Contains("MEAT_ON_THE_BONE") || rid.Contains("REGAL_PILLOW") || rid.Contains("BLOOD_VIAL")) hasHeal = 1f;

            if (r.DisplayAmount > 0) cntSum += r.DisplayAmount;
        }

        return new[]
        {
            Math.Min(nRel, 20f) / 20f,
            Math.Min(nBoss, 4f) / 4f,
            Math.Min(nRare, 6f) / 6f,
            hasBb, hasEnergy, hasDraw, hasStr, hasBlk, hasExh, hasHeal, hasVuln,
            hasPyr, hasSnecko, hasIce, hasMum, hasOri, hasChoker, hasChain, hasPhrog,
            Math.Min(cntSum, 30f) / 30f,
        };
    }

    // ─── Pure C# Math Kernels (Float32, PyTorch-exact) ───

    private static float[] FitVector(float[] src, int targetLen)
    {
        if (src.Length == targetLen) return src;
        var dst = new float[targetLen];
        Array.Copy(src, 0, dst, 0, Math.Min(src.Length, targetLen));
        return dst;
    }

    private static void Linear(float[] x, float[] w, float[] b, float[] y, int inDim, int outDim)
    {
        for (int o = 0; o < outDim; o++)
        {
            int row = o * inDim;
            float sum = b[o];
            for (int i = 0; i < inDim; i++)
                sum += x[i] * w[row + i];
            y[o] = sum;
        }
    }

    private static void LayerNormInPlace(float[] x, float[] gamma, float[] beta, float eps = 1e-5f)
    {
        int n = x.Length;
        float mean = 0f;
        for (int i = 0; i < n; i++) mean += x[i];
        mean /= n;

        float varSum = 0f;
        for (int i = 0; i < n; i++)
        {
            float diff = x[i] - mean;
            varSum += diff * diff;
        }
        float invStd = 1.0f / MathF.Sqrt(varSum / n + eps);
        for (int i = 0; i < n; i++)
            x[i] = (x[i] - mean) * invStd * gamma[i] + beta[i];
    }

    private static void GeluInPlace(float[] x)
    {
        // Exact PyTorch GELU: 0.5 * x * (1 + erf(x / sqrt(2)))
        const double invSqrt2 = 0.7071067811865475;
        for (int i = 0; i < x.Length; i++)
        {
            double v = x[i];
            x[i] = (float)(0.5 * v * (1.0 + Erf(v * invSqrt2)));
        }
    }

    private static double Erf(double x)
    {
        // Abramowitz & Stegun 7.1.26 (max error < 1.5e-7)
        double sign = x < 0 ? -1.0 : 1.0;
        x = Math.Abs(x);
        double t = 1.0 / (1.0 + 0.3275911 * x);
        double y = 1.0 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * Math.Exp(-x * x);
        return sign * y;
    }

    private static double Sigmoid(double x) => x >= 0 ? 1.0 / (1.0 + Math.Exp(-x)) : Math.Exp(x) / (1.0 + Math.Exp(x));

    private static float[][] MultiHeadAttention(
        float[][] queries,
        float[][] keysValues,
        float[] inProjW,   // [3*D, D]
        float[] inProjB,   // [3*D]
        float[] outProjW,  // [D, D]
        float[] outProjB,  // [D]
        int dModel,
        int nHeads)
    {
        int qLen = queries.Length;
        int kvLen = keysValues.Length;
        int headDim = dModel / nHeads;
        float scale = 1.0f / MathF.Sqrt(headDim);

        // Project Q: rows [0 .. D)
        var qProj = new float[qLen][];
        for (int i = 0; i < qLen; i++)
        {
            var q = new float[dModel];
            for (int o = 0; o < dModel; o++)
            {
                int row = o * dModel;
                float s = inProjB[o];
                for (int k = 0; k < dModel; k++) s += queries[i][k] * inProjW[row + k];
                q[o] = s;
            }
            qProj[i] = q;
        }

        // Project K: rows [D .. 2D), V: rows [2D .. 3D)
        var kProj = new float[kvLen][];
        var vProj = new float[kvLen][];
        for (int i = 0; i < kvLen; i++)
        {
            var kp = new float[dModel];
            var vp = new float[dModel];
            for (int o = 0; o < dModel; o++)
            {
                int kRow = (dModel + o) * dModel;
                int vRow = (2 * dModel + o) * dModel;
                float ks = inProjB[dModel + o];
                float vs = inProjB[2 * dModel + o];
                for (int c = 0; c < dModel; c++)
                {
                    float xv = keysValues[i][c];
                    ks += xv * inProjW[kRow + c];
                    vs += xv * inProjW[vRow + c];
                }
                kp[o] = ks;
                vp[o] = vs;
            }
            kProj[i] = kp;
            vProj[i] = vp;
        }

        var scores = new float[kvLen];
        var outputs = new float[qLen][];
        var concat = new float[dModel];

        for (int qi = 0; qi < qLen; qi++)
        {
            Array.Clear(concat, 0, dModel);
            for (int h = 0; h < nHeads; h++)
            {
                int off = h * headDim;
                float maxScore = float.NegativeInfinity;
                for (int ki = 0; ki < kvLen; ki++)
                {
                    float dot = 0f;
                    for (int c = 0; c < headDim; c++)
                        dot += qProj[qi][off + c] * kProj[ki][off + c];
                    dot *= scale;
                    scores[ki] = dot;
                    if (dot > maxScore) maxScore = dot;
                }

                float sumExp = 0f;
                for (int ki = 0; ki < kvLen; ki++)
                {
                    scores[ki] = MathF.Exp(scores[ki] - maxScore);
                    sumExp += scores[ki];
                }
                float invSum = 1.0f / Math.Max(sumExp, 1e-12f);

                for (int ki = 0; ki < kvLen; ki++)
                {
                    float w = scores[ki] * invSum;
                    for (int c = 0; c < headDim; c++)
                        concat[off + c] += w * vProj[ki][off + c];
                }
            }

            var finalOut = new float[dModel];
            Linear(concat, outProjW, outProjB, finalOut, dModel, dModel);
            outputs[qi] = finalOut;
        }
        return outputs;
    }
}
