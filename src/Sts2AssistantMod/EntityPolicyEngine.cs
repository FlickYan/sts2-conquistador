using System.Numerics;
using System.Text;
using System.Text.Json;
using System.Text.Json.Serialization;

namespace Sts2AssistantMod;

public sealed class V4PotionProfile
{
    [JsonPropertyName("usage")] public string Usage { get; set; } = "CombatOnly";
    [JsonPropertyName("target_type")] public string TargetType { get; set; } = "Self";
    [JsonPropertyName("tier_value")] public float TierValue { get; set; } = 4.0f;
    [JsonPropertyName("damage")] public int Damage { get; set; }
    [JsonPropertyName("is_aoe_damage")] public bool IsAoeDamage { get; set; }
    [JsonPropertyName("block")] public int Block { get; set; }
    [JsonPropertyName("strength")] public int Strength { get; set; }
    [JsonPropertyName("energy")] public int Energy { get; set; }
    [JsonPropertyName("draw")] public int Draw { get; set; }
    [JsonPropertyName("heal_pct_or_flat")] public float HealPctOrFlat { get; set; }
    [JsonPropertyName("is_max_hp")] public bool IsMaxHp { get; set; }
    [JsonPropertyName("is_revive")] public bool IsRevive { get; set; }
    [JsonPropertyName("utility_combat_value")] public float UtilityCombatValue { get; set; } = 22.0f;
}

public sealed class V4EmbeddedMeta
{
    [JsonPropertyName("potions")]
    public Dictionary<string, V4PotionProfile> Potions { get; set; } = new(StringComparer.OrdinalIgnoreCase);

    [JsonPropertyName("relic_rarities")]
    public Dictionary<string, string> RelicRarities { get; set; } = new(StringComparer.OrdinalIgnoreCase);
}

public sealed class V4EntityVocab
{
    public const int PadId = 0;
    public const int UnkId = 1;

    [JsonPropertyName("cards")] public Dictionary<string, int> Cards { get; set; } = new(StringComparer.Ordinal);
    [JsonPropertyName("monsters")] public Dictionary<string, int> Monsters { get; set; } = new(StringComparer.Ordinal);
    [JsonPropertyName("relics")] public Dictionary<string, int> Relics { get; set; } = new(StringComparer.Ordinal);
    [JsonPropertyName("powers")] public Dictionary<string, int> Powers { get; set; } = new(StringComparer.Ordinal);
    [JsonPropertyName("potions")] public Dictionary<string, int> Potions { get; set; } = new(StringComparer.Ordinal);
    [JsonPropertyName("events")] public Dictionary<string, int> Events { get; set; } = new(StringComparer.Ordinal);

    public int CardId(string? id) => Lookup(Cards, id);
    public int MonsterId(string? id) => Lookup(Monsters, id);
    public int RelicId(string? id) => Lookup(Relics, id);
    public int PowerId(string? id) => Lookup(Powers, id);
    public int PotionId(string? id) => Lookup(Potions, id);
    public int EventId(string? id) => Lookup(Events, id);

    public int TryRelicExactOrZero(string? rawEntryOrFull)
    {
        if (string.IsNullOrWhiteSpace(rawEntryOrFull)) return 0;
        var clean = rawEntryOrFull.Trim().ToUpperInvariant().Replace("RELIC.", "");
        if (Relics.TryGetValue("RELIC." + clean, out int id1)) return id1;
        if (Relics.TryGetValue(clean, out int id2)) return id2;
        return 0;
    }

    private static int Lookup(Dictionary<string, int> map, string? key)
    {
        if (string.IsNullOrEmpty(key)) return UnkId;
        return map.TryGetValue(key, out int idx) ? idx : UnkId;
    }
}

public static class V4VocabConst
{
    public const int ActPad = 0;
    public const int ActEndTurn = 1;
    public const int ActPlayCard = 2;
    public const int ActUsePotion = 3;
    public const int ActSelectCardReward = 4;
    public const int ActSkipCardReward = 5;
    public const int ActSelectMapNode = 6;
    public const int ActRestOption = 7;
    public const int ActBuyCard = 8;
    public const int ActBuyRelic = 9;
    public const int ActBuyPotion = 10;
    public const int ActRemoveCard = 11;
    public const int ActLeaveRoom = 12;
    public const int ActEventOption = 13;
    public const int ActSelectCard = 14;
    public const int ActSkipSelect = 15;
    public const int ActClaimReward = 16;
    public const int ActSkipRewards = 17;
    public const int ActProceed = 18;

    public const int KindNone = 0;
    public const int KindCard = 1;
    public const int KindPotion = 2;
    public const int KindRelic = 3;
    public const int KindMonster = 4;
    public const int KindEvent = 5;
    public const int KindMapNode = 6;
    public const int KindRestOpt = 7;
    public const int KindReward = 8;

    public static int CharToIdx(string? rawName)
    {
        if (string.IsNullOrWhiteSpace(rawName)) return 1;
        var key = rawName.Trim().ToUpperInvariant().Replace("CHARACTER.", "");
        return key switch
        {
            "IRONCLAD" => 1,
            "SILENT" => 2,
            "DEFECT" => 3,
            "REGENT" => 4,
            "NECROBINDER" => 5,
            "FOOL" => 6,
            _ => 1,
        };
    }
}

public sealed class V4CardToken
{
    public int CardId;
    public int Zone; // 1=hand, 2=draw, 3=discard, 4=exhaust/deck
    public float[] Feats = new float[34];
}

public sealed class V4EnemyToken
{
    public int MonsterId;
    public float[] Feats = new float[12];
    public int[] PowerIds = new int[4];
    public float[] PowerAmts = new float[4];
}

public sealed class V4PowerToken
{
    public int PowerId;
    public float Amount;
}

public sealed class V4RelicToken
{
    public int RelicId;
    public float[] Feats = new float[4];
}

public sealed class V4PotionToken
{
    public int PotionId;
    public float[] Feats = new float[8];
}

public sealed class V4ActionToken
{
    public int ActType;
    public int EntKind;
    public int EntId;
    public int TgtId;
    public float[] Feats = new float[16];
    public float[] ActV5 = new float[12];
    public string Label = "";
    public string SubTag = "";
    public object? Payload;
}

public sealed class V4ObsInput
{
    public float[] GNum = new float[44];
    public float[] GV5 = new float[16];
    public int CharId = 1;
    public List<V4CardToken> Cards = new();
    public List<V4EnemyToken> Enemies = new();
    public List<V4PowerToken> PlayerPowers = new();
    public List<V4RelicToken> Relics = new();
    public List<V4PotionToken> Potions = new();
    public List<V4ActionToken> Actions = new();
}

public sealed record PolicyInferenceResult(
    float[] Logits,
    double[] Probs,
    float Value,
    NeuralScore AuxScore
);

/// <summary>
/// Zero-dependency pure C# float32 inference engine for Sts2UnifiedEntityAgent (S2V4 binary format).
/// Mathematically identical to python/sts2_ai/entity_model.py (including all 7 ReZero gates:
/// act_self_gate, enemy_pw_gate, critic_pool_gate, boss_pw_preview_gate, event_relic_gate,
/// g_v5_gate, act_v5_gate), with exact active-token pruning for ~1-2 ms latency per decision.
/// </summary>
public sealed class EntityPolicyEngine
{
    public const string Magic = "S2V4";

    public string ModelTag { get; }
    public string SourcePath { get; }
    public int DModel { get; }
    public int NHeads { get; }
    public int NLayers { get; }
    public int FfDim { get; }
    public int GlobalNumDim { get; }
    public int CardNumDim { get; }
    public int EnemyNumDim { get; }
    public int RelicNumDim { get; }
    public int PotionNumDim { get; }
    public int ActionNumDim { get; }

    public V4EntityVocab Vocab { get; }
    public V4EmbeddedMeta Meta { get; }

    private readonly Dictionary<string, float[]> _t;
    private readonly Dictionary<string, int[]> _shapes;

    private readonly int _cardVocabRows;
    private readonly int _monsterVocabRows;
    private readonly int _relicVocabRows;
    private readonly int _powerVocabRows;
    private readonly int _potionVocabRows;
    private readonly int _eventVocabRows;
    private readonly int _charVocabRows;
    private readonly int _actTypeRows;
    private readonly int _entKindRows;

    private readonly float _enemyPwGate;
    private readonly float _bossPwPreviewGate;
    private readonly float _eventRelicGate;
    private readonly float _actSelfGate;
    private readonly float _criticPoolGate;
    private readonly float _gV5Gate;
    private readonly float _actV5Gate;
    private readonly int _gV5Dim;
    private readonly int _actV5Dim;
    private readonly bool _isV7Decoupled;

    public bool HasV5Gates => _gV5Dim > 0 && _actV5Dim > 0;
    public bool IsV7Decoupled => _isV7Decoupled;

    private EntityPolicyEngine(
        string modelTag,
        string sourcePath,
        int dModel,
        int nHeads,
        int nLayers,
        int ffDim,
        int globalNumDim,
        int cardNumDim,
        int enemyNumDim,
        int relicNumDim,
        int potionNumDim,
        int actionNumDim,
        V4EntityVocab vocab,
        V4EmbeddedMeta meta,
        Dictionary<string, float[]> tensors,
        Dictionary<string, int[]> shapes)
    {
        ModelTag = modelTag;
        SourcePath = sourcePath;
        DModel = dModel;
        NHeads = nHeads;
        NLayers = nLayers;
        FfDim = ffDim;
        GlobalNumDim = globalNumDim;
        CardNumDim = cardNumDim;
        EnemyNumDim = enemyNumDim;
        RelicNumDim = relicNumDim;
        PotionNumDim = potionNumDim;
        ActionNumDim = actionNumDim;
        Vocab = vocab;
        Meta = meta;
        _t = tensors;
        _shapes = shapes;

        _cardVocabRows = shapes["card_emb.weight"][0];
        _monsterVocabRows = shapes["monster_emb.weight"][0];
        _relicVocabRows = shapes["relic_emb.weight"][0];
        _powerVocabRows = shapes["power_emb.weight"][0];
        _potionVocabRows = shapes["potion_emb.weight"][0];
        _eventVocabRows = shapes["event_emb.weight"][0];
        _charVocabRows = shapes["char_emb.weight"][0];
        _actTypeRows = shapes["act_type_emb.weight"][0];
        _entKindRows = shapes["ent_kind_emb.weight"][0];

        _enemyPwGate = GetScalar("enemy_pw_gate");
        _bossPwPreviewGate = GetScalar("boss_pw_preview_gate");
        _eventRelicGate = GetScalar("event_relic_gate");
        _actSelfGate = GetScalar("act_self_gate");
        _criticPoolGate = GetScalar("critic_pool_gate");
        _gV5Gate = GetScalar("g_v5_gate");
        _actV5Gate = GetScalar("act_v5_gate");
        _isV7Decoupled = tensors.ContainsKey("combat_actor.act_proj.0.weight");
        _gV5Dim = shapes.TryGetValue("g_v5_proj.0.weight", out var gv5Shape) && gv5Shape.Length == 2 ? gv5Shape[1] : 0;
        var actV5Key = _isV7Decoupled ? "combat_actor.act_v5_proj.0.weight" : "act_v5_proj.0.weight";
        _actV5Dim = shapes.TryGetValue(actV5Key, out var av5Shape) && av5Shape.Length == 2 ? av5Shape[1] : 0;
    }

    private float GetScalar(string key) =>
        _t.TryGetValue(key, out var arr) && arr.Length > 0 ? arr[0] : 0f;

    public static EntityPolicyEngine? TryLoad(string path)
    {
        if (!File.Exists(path)) return null;
        using var fs = File.OpenRead(path);
        using var br = new BinaryReader(fs, Encoding.UTF8);

        var magicBytes = br.ReadBytes(4);
        if (Encoding.ASCII.GetString(magicBytes) != Magic)
            throw new InvalidDataException($"Invalid S2V4 magic in {path}");

        int version = br.ReadInt32();
        if (version != 1 && version != 2)
            throw new InvalidDataException($"Unsupported S2V4 version {version}");

        int dModel = br.ReadInt32();
        int nHeads = br.ReadInt32();
        int nLayers = br.ReadInt32();
        int ffDim = br.ReadInt32();
        int globalNumDim = br.ReadInt32();
        int cardNumDim = br.ReadInt32();
        int enemyNumDim = br.ReadInt32();
        int relicNumDim = br.ReadInt32();
        int potionNumDim = br.ReadInt32();
        int actionNumDim = br.ReadInt32();

        string modelTag = ReadStr(br);
        string vocabJson = ReadStr(br);
        string metaJson = ReadStr(br);

        var vocab = JsonSerializer.Deserialize<V4EntityVocab>(vocabJson) ?? new V4EntityVocab();
        var meta = JsonSerializer.Deserialize<V4EmbeddedMeta>(metaJson) ?? new V4EmbeddedMeta();

        int numTensors = br.ReadInt32();
        var tensors = new Dictionary<string, float[]>(numTensors, StringComparer.Ordinal);
        var shapes = new Dictionary<string, int[]>(numTensors, StringComparer.Ordinal);

        for (int i = 0; i < numTensors; i++)
        {
            string name = ReadStr(br);
            int ndim = br.ReadInt32();
            var dims = new int[ndim];
            int total = 1;
            for (int d = 0; d < ndim; d++)
            {
                dims[d] = br.ReadInt32();
                total *= dims[d];
            }
            byte dtypeCode = version >= 2 ? br.ReadByte() : (byte)0;
            var data = new float[total];
            if (dtypeCode == 1)
            {
                // Compact IEEE-754 float16 tensor -> exact float32 expansion on load
                var raw = br.ReadBytes(total * 2);
                for (int k = 0; k < total; k++)
                {
                    ushort bits = (ushort)(raw[k * 2] | (raw[k * 2 + 1] << 8));
                    data[k] = (float)BitConverter.UInt16BitsToHalf(bits);
                }
            }
            else
            {
                var raw = br.ReadBytes(total * 4);
                Buffer.BlockCopy(raw, 0, data, 0, raw.Length);
            }
            tensors[name] = data;
            shapes[name] = dims;
        }

        return new EntityPolicyEngine(
            modelTag, path, dModel, nHeads, nLayers, ffDim,
            globalNumDim, cardNumDim, enemyNumDim, relicNumDim, potionNumDim, actionNumDim,
            vocab, meta, tensors, shapes);
    }

    private static string ReadStr(BinaryReader br)
    {
        int len = br.ReadInt32();
        return len <= 0 ? "" : Encoding.UTF8.GetString(br.ReadBytes(len));
    }

    public PolicyInferenceResult Forward(V4ObsInput obs)
    {
        int d = DModel;
        var segEmb = _t["seg_emb.weight"];

        // Build ONLY non-padded state tokens (exact equivalence to masked 103-token PyTorch batch!)
        var seqList = new List<float[]>(64);

        // 1. Global token (seg 0) + optional v5 zero-shock macro context residual
        {
            var gIn = new float[GlobalNumDim + 16];
            CopyFit(obs.GNum, gIn, 0, GlobalNumDim);
            CopyEmb(_t["char_emb.weight"], Clamp(obs.CharId, _charVocabRows), 16, gIn, GlobalNumDim);
            var tok = ProjectLnGelu(gIn, "global_proj", GlobalNumDim + 16, d);
            if (_gV5Gate != 0f && _gV5Dim > 0 && obs.GV5 != null)
            {
                var gv5Buf = new float[_gV5Dim];
                CopyFit(obs.GV5, gv5Buf, 0, _gV5Dim);
                var gv5Tok = ProjectLnGelu(gv5Buf, "g_v5_proj", _gV5Dim, d);
                for (int j = 0; j < d; j++) tok[j] += _gV5Gate * gv5Tok[j];
            }
            AddSeg(tok, segEmb, 0, d);
            seqList.Add(tok);
        }

        // 2. Active Card tokens (seg 1)
        var cardEmb = _t["card_emb.weight"];
        var zoneEmb = _t["zone_emb.weight"];
        int cardInDim = 64 + 16 + CardNumDim;
        var cardBuf = new float[cardInDim];
        foreach (var c in obs.Cards)
        {
            if (c.Zone <= 0) continue;
            Array.Clear(cardBuf, 0, cardInDim);
            CopyEmb(cardEmb, Clamp(c.CardId, _cardVocabRows), 64, cardBuf, 0);
            CopyEmb(zoneEmb, Clamp(c.Zone, 5), 16, cardBuf, 64);
            CopyFit(c.Feats, cardBuf, 80, CardNumDim);
            var tok = ProjectLnGelu(cardBuf, "card_proj", cardInDim, d);
            AddSeg(tok, segEmb, 1, d);
            seqList.Add(tok);
        }

        // 3. Active Enemy / Boss-Preview tokens (seg 2)
        var monsterEmb = _t["monster_emb.weight"];
        var powerEmb = _t["power_emb.weight"];
        bool inCombat = obs.GNum.Length > 22 && obs.GNum[22] > 0.5f;
        int enemyInDim = 48 + EnemyNumDim + 33;
        var enemyBuf = new float[enemyInDim];
        var epwSlotCombat = new float[4 * 33];
        var epwSlotPreview = new float[4 * 33];
        foreach (var e in obs.Enemies)
        {
            if (e.Feats.Length == 0 || e.Feats[0] < 0.5f) continue;
            Array.Clear(enemyBuf, 0, enemyInDim);
            Array.Clear(epwSlotCombat, 0, epwSlotCombat.Length);
            Array.Clear(epwSlotPreview, 0, epwSlotPreview.Length);

            CopyEmb(monsterEmb, Clamp(e.MonsterId, _monsterVocabRows), 48, enemyBuf, 0);
            CopyFit(e.Feats, enemyBuf, 48, EnemyNumDim);

            // Pooled combat enemy powers + exact per-slot combat / preview vectors
            float combatCnt = 0f;
            int poolOff = 48 + EnemyNumDim;
            for (int p = 0; p < 4; p++)
            {
                int pid = p < e.PowerIds.Length ? e.PowerIds[p] : 0;
                float amt = p < e.PowerAmts.Length ? e.PowerAmts[p] : 0f;
                if (pid <= 0) continue;
                int clampedPid = Clamp(pid, _powerVocabRows);
                int pRow = clampedPid * 32;
                int slotOff = p * 33;
                if (inCombat)
                {
                    combatCnt += 1f;
                    for (int k = 0; k < 32; k++)
                    {
                        float v = powerEmb[pRow + k];
                        enemyBuf[poolOff + k] += v;
                        epwSlotCombat[slotOff + k] = v;
                    }
                    enemyBuf[poolOff + 32] += amt;
                    epwSlotCombat[slotOff + 32] = amt;
                }
                else
                {
                    for (int k = 0; k < 32; k++)
                        epwSlotPreview[slotOff + k] = powerEmb[pRow + k];
                    epwSlotPreview[slotOff + 32] = amt;
                }
            }
            if (combatCnt > 1f)
            {
                float invC = 1f / combatCnt;
                for (int k = 0; k < 33; k++) enemyBuf[poolOff + k] *= invC;
            }

            var tok = ProjectLnGelu(enemyBuf, "enemy_proj", enemyInDim, d);
            if (_enemyPwGate != 0f)
            {
                var sc = ProjectLnGelu(epwSlotCombat, "enemy_pw_slot_proj", 4 * 33, d);
                for (int j = 0; j < d; j++) tok[j] += _enemyPwGate * sc[j];
            }
            if (_bossPwPreviewGate != 0f)
            {
                var sp = ProjectLnGelu(epwSlotPreview, "enemy_pw_slot_proj", 4 * 33, d);
                for (int j = 0; j < d; j++) tok[j] += _bossPwPreviewGate * sp[j];
            }
            AddSeg(tok, segEmb, 2, d);
            seqList.Add(tok);
        }

        // 4. Active Player Power tokens (seg 3)
        var ppwBuf = new float[33];
        foreach (var pw in obs.PlayerPowers)
        {
            if (pw.PowerId <= 0) continue;
            CopyEmb(powerEmb, Clamp(pw.PowerId, _powerVocabRows), 32, ppwBuf, 0);
            ppwBuf[32] = pw.Amount;
            var tok = ProjectLnGelu(ppwBuf, "player_pw_proj", 33, d);
            AddSeg(tok, segEmb, 3, d);
            seqList.Add(tok);
        }

        // 5. Active Relic tokens (seg 4)
        var relicEmb = _t["relic_emb.weight"];
        int relicInDim = 48 + RelicNumDim;
        var relicBuf = new float[relicInDim];
        foreach (var r in obs.Relics)
        {
            if (r.Feats.Length == 0 || r.Feats[0] < 0.5f) continue;
            Array.Clear(relicBuf, 0, relicInDim);
            CopyEmb(relicEmb, Clamp(r.RelicId, _relicVocabRows), 48, relicBuf, 0);
            CopyFit(r.Feats, relicBuf, 48, RelicNumDim);
            var tok = ProjectLnGelu(relicBuf, "relic_proj", relicInDim, d);
            AddSeg(tok, segEmb, 4, d);
            seqList.Add(tok);
        }

        // 6. Active Potion tokens (seg 5)
        var potionEmb = _t["potion_emb.weight"];
        int potionInDim = 32 + PotionNumDim;
        var potBuf = new float[potionInDim];
        foreach (var p in obs.Potions)
        {
            if (p.Feats.Length == 0 || p.Feats[0] < 0.5f) continue;
            Array.Clear(potBuf, 0, potionInDim);
            CopyEmb(potionEmb, Clamp(p.PotionId, _potionVocabRows), 32, potBuf, 0);
            CopyFit(p.Feats, potBuf, 32, PotionNumDim);
            var tok = ProjectLnGelu(potBuf, "potion_proj", potionInDim, d);
            AddSeg(tok, segEmb, 5, d);
            seqList.Add(tok);
        }

        // 7. 4-layer Pre-LN Entity Transformer Encoder over active state tokens
        var enc = seqList.ToArray();
        int nState = enc.Length;
        for (int layer = 0; layer < NLayers; layer++)
        {
            string pfx = $"state_encoder.layers.{layer}.";
            var norm1 = new float[nState][];
            var ln1W = _t[pfx + "norm1.weight"];
            var ln1B = _t[pfx + "norm1.bias"];
            for (int i = 0; i < nState; i++)
            {
                var tmp = (float[])enc[i].Clone();
                LayerNormInPlace(tmp, ln1W, ln1B);
                norm1[i] = tmp;
            }
            var attn = MultiHeadAttention(
                norm1, norm1,
                _t[pfx + "self_attn.in_proj_weight"],
                _t[pfx + "self_attn.in_proj_bias"],
                _t[pfx + "self_attn.out_proj.weight"],
                _t[pfx + "self_attn.out_proj.bias"],
                d, NHeads);
            for (int i = 0; i < nState; i++)
                for (int j = 0; j < d; j++)
                    enc[i][j] += attn[i][j];

            var ln2W = _t[pfx + "norm2.weight"];
            var ln2B = _t[pfx + "norm2.bias"];
            var l1W = _t[pfx + "linear1.weight"];
            var l1B = _t[pfx + "linear1.bias"];
            var l2W = _t[pfx + "linear2.weight"];
            var l2B = _t[pfx + "linear2.bias"];
            var hid = new float[FfDim];
            var ffOut = new float[d];
            for (int i = 0; i < nState; i++)
            {
                var tmp = (float[])enc[i].Clone();
                LayerNormInPlace(tmp, ln2W, ln2B);
                Linear(tmp, l1W, l1B, hid, d, FfDim);
                GeluInPlace(hid);
                Linear(hid, l2W, l2B, ffOut, FfDim, d);
                for (int j = 0; j < d; j++) enc[i][j] += ffOut[j];
            }
        }

        // 8. Critic + Calibrated Aux Head (v4-v6 unified OR v7 physically decoupled V_macro / W_combat)
        var gOut = enc[0];
        var meanOut = new float[d];
        float invN = 1f / nState;
        for (int i = 0; i < nState; i++)
            for (int j = 0; j < d; j++)
                meanOut[j] += enc[i][j] * invN;

        var valArr = new float[1];
        var auxLogits = new float[5];
        if (!_isV7Decoupled)
        {
            var cQuery = _t["critic_pool_query"]; // [1,1,D] flattened -> D
            var cPoolArr = MultiHeadAttention(
                new[] { cQuery }, enc,
                _t["critic_pool_attn.in_proj_weight"],
                _t["critic_pool_attn.in_proj_bias"],
                _t["critic_pool_attn.out_proj.weight"],
                _t["critic_pool_attn.out_proj.bias"],
                d, NHeads);
            var cPool = cPoolArr[0];

            var cCat = new float[d * 2];
            Array.Copy(gOut, 0, cCat, 0, d);
            for (int j = 0; j < d; j++)
                cCat[d + j] = meanOut[j] + _criticPoolGate * cPool[j];

            var cHid = ProjectLnGelu(cCat, "critic_trunk", d * 2, d);
            Linear(cHid, _t["value_head.weight"], _t["value_head.bias"], valArr, d, 1);
            Linear(cHid, _t["aux_head.weight"], _t["aux_head.bias"], auxLogits, d, 5);
        }
        else
        {
            // Always evaluate macro_critic for calibrated Win%/Act3% HUD display
            var (vMacro, mHid) = RunV7Critic("macro_critic.", enc, gOut, meanOut, d);
            Linear(mHid, _t["aux_head.weight"], _t["aux_head.bias"], auxLogits, d, 5);
            if (inCombat)
            {
                var (wCombat, _) = RunV7Critic("combat_critic.", enc, gOut, meanOut, d);
                valArr[0] = wCombat;
            }
            else
            {
                valArr[0] = vMacro;
            }
        }

        double winP = Sigmoid(auxLogits[0]);
        double a1 = Sigmoid(auxLogits[1]);
        double a2 = Sigmoid(auxLogits[2]);
        double a3 = Sigmoid(auxLogits[3]);
        double prog = Sigmoid(auxLogits[4]);
        double comp = 0.45 * winP + 0.25 * a3 + 0.15 * a2 + 0.10 * a1 + 0.05 * prog;
        var auxScore = new NeuralScore(winP, a1, a2, a3, prog, comp);

        // 9. Candidate Action Cross-Attention + Self-Attention Actor (unified or v7 combat_actor/macro_actor)
        int nAct = obs.Actions.Count;
        if (nAct == 0)
        {
            return new PolicyInferenceResult(Array.Empty<float>(), Array.Empty<double>(), valArr[0], auxScore);
        }

        string aPfx = _isV7Decoupled ? (inCombat ? "combat_actor." : "macro_actor.") : "";
        string kActProj = _isV7Decoupled ? aPfx + "act_proj" : "act_proj";
        string kActV5Proj = _isV7Decoupled ? aPfx + "act_v5_proj" : "act_v5_proj";
        float actV5Gate = _isV7Decoupled ? GetScalar(aPfx + "act_v5_gate") : _actV5Gate;
        float actSelfGate = _isV7Decoupled ? GetScalar(aPfx + "self_gate") : _actSelfGate;
        string kNorm1 = _isV7Decoupled ? aPfx + "norm1" : "act_norm1";
        string kCrossAttn = _isV7Decoupled ? aPfx + "cross_attn" : "act_cross_attn";
        string kSelfNorm = _isV7Decoupled ? aPfx + "self_norm" : "act_self_norm";
        string kSelfAttn = _isV7Decoupled ? aPfx + "self_attn" : "act_self_attn";
        string kNorm2 = _isV7Decoupled ? aPfx + "norm2" : "act_norm2";
        string kFfn = _isV7Decoupled ? aPfx + "ffn" : "act_ffn";
        string kOutProj = _isV7Decoupled ? aPfx + "out_proj" : "act_head";

        var actTypeEmb = _t["act_type_emb.weight"];
        var entKindEmb = _t["ent_kind_emb.weight"];
        var eventEmb = _t["event_emb.weight"];
        var potUpW = _t["act_potion_up.weight"];
        var potUpB = _t["act_potion_up.bias"];
        var relUpW = _t["act_relic_up.weight"];
        var relUpB = _t["act_relic_up.bias"];
        var evUpW = _t["act_event_up.weight"];
        var evUpB = _t["act_event_up.bias"];
        _t.TryGetValue("card_emb_macro_delta.weight", out var cardMacroDelta);

        int actInDim = 32 + 16 + 64 + 48 + ActionNumDim;
        var actBuf = new float[actInDim];
        var primBuf = new float[64];
        var tmpEmb32 = new float[32];
        var tmpEmb48 = new float[48];
        var evRelUp = new float[64];

        var aTok = new float[nAct][];
        for (int ai = 0; ai < nAct; ai++)
        {
            var a = obs.Actions[ai];
            Array.Clear(actBuf, 0, actInDim);
            Array.Clear(primBuf, 0, 64);

            CopyEmb(actTypeEmb, Clamp(a.ActType, _actTypeRows), 32, actBuf, 0);
            CopyEmb(entKindEmb, Clamp(a.EntKind, _entKindRows), 16, actBuf, 32);

            // Primary entity embedding routed to 64-dim
            if (a.EntKind == V4VocabConst.KindCard)
            {
                int cardRow = Clamp(a.EntId, _cardVocabRows);
                CopyEmb(cardEmb, cardRow, 64, primBuf, 0);
                // v9.07 LLM semantic cards: macro-only residual baked by export_policy_for_mod.py
                if (!inCombat && cardMacroDelta != null)
                {
                    int off = cardRow * 64;
                    for (int k = 0; k < 64; k++) primBuf[k] += cardMacroDelta[off + k];
                }
            }
            else if (a.EntKind == V4VocabConst.KindPotion)
            {
                CopyEmb(potionEmb, Clamp(a.EntId, _potionVocabRows), 32, tmpEmb32, 0);
                Linear(tmpEmb32, potUpW, potUpB, primBuf, 32, 64);
            }
            else if (a.EntKind == V4VocabConst.KindRelic)
            {
                CopyEmb(relicEmb, Clamp(a.EntId, _relicVocabRows), 48, tmpEmb48, 0);
                Linear(tmpEmb48, relUpW, relUpB, primBuf, 48, 64);
            }
            else if (a.EntKind == V4VocabConst.KindEvent)
            {
                CopyEmb(eventEmb, Clamp(a.EntId, _eventVocabRows), 32, tmpEmb32, 0);
                Linear(tmpEmb32, evUpW, evUpB, primBuf, 32, 64);
            }

            // v4.10 Zero-Shock Ancient Relic Identity gate on event_option
            bool isEvOpt = a.ActType == V4VocabConst.ActEventOption;
            int monsterTid = isEvOpt ? 0 : a.TgtId;
            if (isEvOpt && a.TgtId > 0 && _eventRelicGate != 0f)
            {
                CopyEmb(relicEmb, Clamp(a.TgtId, _relicVocabRows), 48, tmpEmb48, 0);
                Linear(tmpEmb48, relUpW, relUpB, evRelUp, 48, 64);
                for (int k = 0; k < 64; k++) primBuf[k] += _eventRelicGate * evRelUp[k];
            }

            Array.Copy(primBuf, 0, actBuf, 48, 64);
            CopyEmb(monsterEmb, Clamp(monsterTid, _monsterVocabRows), 48, actBuf, 112);
            CopyFit(a.Feats, actBuf, 160, ActionNumDim);
            var tok = ProjectLnGelu(actBuf, kActProj, actInDim, d);
            if (actV5Gate != 0f && _actV5Dim > 0 && a.ActV5 != null)
            {
                var av5Buf = new float[_actV5Dim];
                CopyFit(a.ActV5, av5Buf, 0, _actV5Dim);
                var av5Tok = ProjectLnGelu(av5Buf, kActV5Proj, _actV5Dim, d);
                for (int j = 0; j < d; j++) tok[j] += actV5Gate * av5Tok[j];
            }
            aTok[ai] = tok;
        }

        // Cross-attention over encoded state
        var aQ = new float[nAct][];
        var actLn1W = _t[kNorm1 + ".weight"];
        var actLn1B = _t[kNorm1 + ".bias"];
        for (int i = 0; i < nAct; i++)
        {
            var tmp = (float[])aTok[i].Clone();
            LayerNormInPlace(tmp, actLn1W, actLn1B);
            aQ[i] = tmp;
        }
        var aCross = MultiHeadAttention(
            aQ, enc,
            _t[kCrossAttn + ".in_proj_weight"],
            _t[kCrossAttn + ".in_proj_bias"],
            _t[kCrossAttn + ".out_proj.weight"],
            _t[kCrossAttn + ".out_proj.bias"],
            d, NHeads);
        for (int i = 0; i < nAct; i++)
            for (int j = 0; j < d; j++)
                aTok[i][j] += aCross[i][j];

        // Candidate-vs-Candidate Self-Attention (ReZero-gated)
        if (actSelfGate != 0f)
        {
            var aSq = new float[nAct][];
            var asLnW = _t[kSelfNorm + ".weight"];
            var asLnB = _t[kSelfNorm + ".bias"];
            for (int i = 0; i < nAct; i++)
            {
                var tmp = (float[])aTok[i].Clone();
                LayerNormInPlace(tmp, asLnW, asLnB);
                aSq[i] = tmp;
            }
            var aSelf = MultiHeadAttention(
                aSq, aSq,
                _t[kSelfAttn + ".in_proj_weight"],
                _t[kSelfAttn + ".in_proj_bias"],
                _t[kSelfAttn + ".out_proj.weight"],
                _t[kSelfAttn + ".out_proj.bias"],
                d, NHeads);
            for (int i = 0; i < nAct; i++)
                for (int j = 0; j < d; j++)
                    aTok[i][j] += actSelfGate * aSelf[i][j];
        }

        // Action FFN + Scalar Logit Head
        int actFfDim = FfDim / 2;
        var aLn2W = _t[kNorm2 + ".weight"];
        var aLn2B = _t[kNorm2 + ".bias"];
        var af0W = _t[kFfn + ".0.weight"];
        var af0B = _t[kFfn + ".0.bias"];
        var af2W = _t[kFfn + ".2.weight"];
        var af2B = _t[kFfn + ".2.bias"];
        var ahW = _t[kOutProj + ".weight"];
        var ahB = _t[kOutProj + ".bias"];

        var aHid = new float[actFfDim];
        var aFfOut = new float[d];
        var logits = new float[nAct];
        var logitOne = new float[1];

        for (int i = 0; i < nAct; i++)
        {
            var tmp = (float[])aTok[i].Clone();
            LayerNormInPlace(tmp, aLn2W, aLn2B);
            Linear(tmp, af0W, af0B, aHid, d, actFfDim);
            GeluInPlace(aHid);
            Linear(aHid, af2W, af2B, aFfOut, actFfDim, d);
            for (int j = 0; j < d; j++) aTok[i][j] += aFfOut[j];
            Linear(aTok[i], ahW, ahB, logitOne, d, 1);
            logits[i] = logitOne[0];
        }

        var probs = Softmax(logits);
        return new PolicyInferenceResult(logits, probs, valArr[0], auxScore);
    }

    private (float Value, float[] Hid) RunV7Critic(string prefix, float[][] enc, float[] gOut, float[] meanOut, int d)
    {
        var cQuery = _t[prefix + "pool_query"];
        var cPoolArr = MultiHeadAttention(
            new[] { cQuery }, enc,
            _t[prefix + "pool_attn.in_proj_weight"],
            _t[prefix + "pool_attn.in_proj_bias"],
            _t[prefix + "pool_attn.out_proj.weight"],
            _t[prefix + "pool_attn.out_proj.bias"],
            d, NHeads);
        var cPool = cPoolArr[0];
        float poolGate = GetScalar(prefix + "pool_gate");

        var cCat = new float[d * 2];
        Array.Copy(gOut, 0, cCat, 0, d);
        for (int j = 0; j < d; j++)
            cCat[d + j] = meanOut[j] + poolGate * cPool[j];

        // 2-layer trunk: (Linear(2d->d) + LN + GELU) -> (Linear(d->d) + LN + GELU)
        var h1 = ProjectLnGelu(cCat, prefix + "trunk", d * 2, d);
        var h2 = new float[d];
        Linear(h1, _t[prefix + "trunk.3.weight"], _t[prefix + "trunk.3.bias"], h2, d, d);
        LayerNormInPlace(h2, _t[prefix + "trunk.4.weight"], _t[prefix + "trunk.4.bias"]);
        GeluInPlace(h2);

        var vOut = new float[1];
        Linear(h2, _t[prefix + "value_head.weight"], _t[prefix + "value_head.bias"], vOut, d, 1);
        return (vOut[0], h2);
    }

    // ─── Pure C# Math Kernels (PyTorch Float32 Exact) ───

    private float[] ProjectLnGelu(float[] x, string prefix, int inDim, int outDim)
    {
        var y = new float[outDim];
        Linear(x, _t[prefix + ".0.weight"], _t[prefix + ".0.bias"], y, inDim, outDim);
        LayerNormInPlace(y, _t[prefix + ".1.weight"], _t[prefix + ".1.bias"]);
        GeluInPlace(y);
        return y;
    }

    private static int Clamp(int id, int rows) =>
        id < 0 ? 0 : (id >= rows ? rows - 1 : id);

    private static void CopyFit(float[] src, float[] dst, int dstOffset, int len)
    {
        int n = Math.Min(src.Length, len);
        Array.Copy(src, 0, dst, dstOffset, n);
    }

    private static void CopyEmb(float[] table, int idx, int dim, float[] dst, int dstOffset)
    {
        Array.Copy(table, idx * dim, dst, dstOffset, dim);
    }

    private static void AddSeg(float[] tok, float[] segEmb, int segIdx, int d)
    {
        int off = segIdx * d;
        for (int j = 0; j < d; j++) tok[j] += segEmb[off + j];
    }

    private static float Dot(float[] a, int aOff, float[] b, int bOff, int len)
    {
        int i = 0;
        int simdWidth = Vector<float>.Count;
        var vSum = Vector<float>.Zero;
        for (; i <= len - simdWidth; i += simdWidth)
        {
            vSum += new Vector<float>(a, aOff + i) * new Vector<float>(b, bOff + i);
        }
        float sum = Vector.Sum(vSum);
        for (; i < len; i++) sum += a[aOff + i] * b[bOff + i];
        return sum;
    }

    private static void Linear(float[] x, float[] w, float[] b, float[] y, int inDim, int outDim)
    {
        for (int o = 0; o < outDim; o++)
        {
            y[o] = b[o] + Dot(x, 0, w, o * inDim, inDim);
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
        const double invSqrt2 = 0.7071067811865475;
        for (int i = 0; i < x.Length; i++)
        {
            double v = x[i];
            x[i] = (float)(0.5 * v * (1.0 + Erf(v * invSqrt2)));
        }
    }

    private static double Erf(double x)
    {
        double sign = x < 0 ? -1.0 : 1.0;
        x = Math.Abs(x);
        double t = 1.0 / (1.0 + 0.3275911 * x);
        double y = 1.0 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * Math.Exp(-x * x);
        return sign * y;
    }

    private static double Sigmoid(double x) =>
        x >= 0 ? 1.0 / (1.0 + Math.Exp(-x)) : Math.Exp(x) / (1.0 + Math.Exp(x));

    public static double[] Softmax(float[] logits)
    {
        int n = logits.Length;
        var probs = new double[n];
        if (n == 0) return probs;
        double maxL = double.NegativeInfinity;
        for (int i = 0; i < n; i++) if (logits[i] > maxL) maxL = logits[i];
        double sum = 0.0;
        for (int i = 0; i < n; i++)
        {
            probs[i] = Math.Exp(logits[i] - maxL);
            sum += probs[i];
        }
        double inv = 1.0 / Math.Max(sum, 1e-12);
        for (int i = 0; i < n; i++) probs[i] *= inv;
        return probs;
    }

    private static float[][] MultiHeadAttention(
        float[][] queries,
        float[][] keysValues,
        float[] inProjW,
        float[] inProjB,
        float[] outProjW,
        float[] outProjB,
        int dModel,
        int nHeads)
    {
        int qLen = queries.Length;
        int kvLen = keysValues.Length;
        int headDim = dModel / nHeads;
        float scale = 1.0f / MathF.Sqrt(headDim);

        var qProj = new float[qLen][];
        for (int i = 0; i < qLen; i++)
        {
            var q = new float[dModel];
            for (int o = 0; o < dModel; o++)
                q[o] = inProjB[o] + Dot(queries[i], 0, inProjW, o * dModel, dModel);
            qProj[i] = q;
        }

        var kProj = new float[kvLen][];
        var vProj = new float[kvLen][];
        for (int i = 0; i < kvLen; i++)
        {
            var kp = new float[dModel];
            var vp = new float[dModel];
            var kv = keysValues[i];
            for (int o = 0; o < dModel; o++)
            {
                kp[o] = inProjB[dModel + o] + Dot(kv, 0, inProjW, (dModel + o) * dModel, dModel);
                vp[o] = inProjB[2 * dModel + o] + Dot(kv, 0, inProjW, (2 * dModel + o) * dModel, dModel);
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
