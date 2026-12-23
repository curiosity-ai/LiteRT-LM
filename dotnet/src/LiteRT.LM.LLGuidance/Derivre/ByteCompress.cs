// Port of derivre-0.3.13/src/bytecompress.rs (ByteCompressor: maps equivalent bytes to one alphabet symbol).

namespace LiteRT.LM.LLGuidance.Derivre;

public sealed class ByteCompressor
{
    private const byte INVALID_MAPPING = 0xff;

    public byte[] Mapping = [];
    public int AlphabetSize;
    private readonly List<uint[]> _bytesets = [];

    private void AddSingleByte(byte b)
    {
        if (Mapping[b] == INVALID_MAPPING)
        {
            Mapping[b] = (byte)AlphabetSize;
            AlphabetSize++;
        }
    }

    public (ExprSet ExprSet, ExprRef[] RxList) Compress(ExprSet exprset, ReadOnlySpan<ExprRef> rxList)
    {
        Mapping = new byte[exprset.AlphabetSize];
        Array.Fill(Mapping, INVALID_MAPPING);

        var todo = new List<ExprRef>(rxList.ToArray());
        var visited = new bool[exprset.Len];
        while (todo.Count > 0)
        {
            var e = todo[^1];
            todo.RemoveAt(todo.Count - 1);
            if (visited[e.AsUsize]) continue;
            visited[e.AsUsize] = true;
            foreach (var a in exprset.GetArgs(e)) todo.Add(a);
            var x = exprset.Get(e);
            switch (x.Tag)
            {
                case ExprTag.Byte:
                    AddSingleByte(x.Byte);
                    break;
                case ExprTag.ByteConcat:
                    foreach (var b in x.Bytes) AddSingleByte(b);
                    break;
                case ExprTag.ByteSet:
                    _bytesets.Add(x.ByteSet.ToArray());
                    break;
                case ExprTag.RemainderIs:
                    foreach (var b in exprset.Digits) AddSingleByte(b);
                    // if scale==0 then it will only match integers and we don't need to distinguish the dot
                    if (x.Scale > 0) AddSingleByte(exprset.DigitDot);
                    break;
            }
        }

        // Port note: Rust uses a u64 key for <= 64 bytesets and a Vec<u32> otherwise; both are just set
        // signatures, so the C# port always uses a string signature of the membership bitmap.
        var byteMapping = new Dictionary<string, byte>();
        var words = (_bytesets.Count + 31) / 32;
        var v = new uint[words];
        for (var b = 0; b < Mapping.Length; b++)
        {
            if (Mapping[b] != INVALID_MAPPING) continue;
            Array.Clear(v);
            for (var idx = 0; idx < _bytesets.Count; idx++)
                if (ExprSet.BytesetContains(_bytesets[idx], b)) v[idx / 32] |= 1u << (idx % 32);
            var key = string.Join(",", v);
            if (byteMapping.TryGetValue(key, out var m))
            {
                Mapping[b] = m;
            }
            else
            {
                Mapping[b] = (byte)AlphabetSize;
                AlphabetSize++;
                byteMapping[key] = Mapping[b];
            }
        }

        var trg = exprset;
        // this disables Or->Trie conversion; the input should be already optimized this way
        trg.DisableOptimizations();
        return (trg, rxList.ToArray());
    }
}
