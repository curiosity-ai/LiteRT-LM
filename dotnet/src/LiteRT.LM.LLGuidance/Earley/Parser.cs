// Port of llguidance-1.9.1/src/earley/parser.rs (the Earley parser: Item, Row, Scratch, ParserState, Parser,
// ParserRecognizer, BiasComputer, ParserStats, ParserError).
//
// In this file, "Kallmeyer 2018" refers to the slides for "Parsing: Earley parsing", Winter 2017/2018, Laura
// Kallmeyer, Heinrich Heine Universitaet, Dusseldorf, https://user.phil-fak.uni-duesseldorf.de/~kallmeyer/Parsing/earley.pdf
//
// Port note: the Rust debug!/trace!/item_trace! logging (compiled out unless the "logging" feature is on) is not
// ported. The lexer shared between clones (Rust Arc<Mutex<Box<SharedState>>>, moved into the state for the duration
// of each operation) is a SharedState object locked for the duration of each operation.

using System.Diagnostics;
using System.Runtime.CompilerServices;
using System.Text;
using LiteRT.LM.LLGuidance.Derivre;
using LiteRT.LM.LLGuidance.TokTrie;

namespace LiteRT.LM.LLGuidance.Earley;

internal readonly struct Item : IEquatable<Item>
{
    public readonly ulong Data;

    public Item(ulong data) => Data = data;

    public Item(RhsPtr rule, int start) => Data = rule.V | ((ulong)(uint)start << 32);

    // this is dot position
    public RhsPtr RhsPtr
    {
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        get => RhsPtr.FromIndex((uint)Data);
    }

    public int StartPos
    {
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        get => (int)(Data >> 32);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public Item AdvanceDot() => new(Data + 1);

    public Item RewindDot() => new(Data - 1);

    public bool Equals(Item other) => Data == other.Data;
    public override bool Equals(object? obj) => obj is Item i && i.Data == Data;
    public override int GetHashCode() => Data.GetHashCode();
    public static bool operator ==(Item a, Item b) => a.Data == b.Data;
    public static bool operator !=(Item a, Item b) => a.Data != b.Data;
    public override string ToString() => $"Item(rhs={RhsPtr.AsIndex} @{StartPos})";
}

public sealed class ParserStats
{
    public long ComputeTimeUs;
    public long Rows;
    public long CachedRows;
    public long AllItems;
    public ulong LexerCost;
    public long SlicesApplied;
    public long TrieNodesWalked;
    public long DefinitiveBytes;
    public long LexerOps;
    public long NumLexErrors;
    public long NumLexemes;

    public ParserStats Clone() => (ParserStats)MemberwiseClone();

    private static long Sat(long a, long b) => Math.Max(0, a - b);

    public ParserStats Delta(ParserStats previous) => new()
    {
        Rows = Sat(Rows, previous.Rows),
        CachedRows = Sat(CachedRows, previous.CachedRows),
        DefinitiveBytes = Sat(DefinitiveBytes, previous.DefinitiveBytes),
        LexerOps = Sat(LexerOps, previous.LexerOps),
        NumLexemes = Sat(NumLexemes, previous.NumLexemes),
        NumLexErrors = Sat(NumLexErrors, previous.NumLexErrors),
        AllItems = Sat(AllItems, previous.AllItems),
        LexerCost = LexerCost > previous.LexerCost ? LexerCost - previous.LexerCost : 0,
        ComputeTimeUs = Sat(ComputeTimeUs, previous.ComputeTimeUs),
        SlicesApplied = Sat(SlicesApplied, previous.SlicesApplied),
        TrieNodesWalked = Sat(TrieNodesWalked, previous.TrieNodesWalked),
    };

    public ParserStats Max(ParserStats other) => new()
    {
        Rows = Math.Max(Rows, other.Rows),
        CachedRows = Math.Max(CachedRows, other.CachedRows),
        DefinitiveBytes = Math.Max(DefinitiveBytes, other.DefinitiveBytes),
        LexerOps = Math.Max(LexerOps, other.LexerOps),
        NumLexemes = Math.Max(NumLexemes, other.NumLexemes),
        NumLexErrors = Math.Max(NumLexErrors, other.NumLexErrors),
        AllItems = Math.Max(AllItems, other.AllItems),
        LexerCost = Math.Max(LexerCost, other.LexerCost),
        ComputeTimeUs = Math.Max(ComputeTimeUs, other.ComputeTimeUs),
        SlicesApplied = Math.Max(SlicesApplied, other.SlicesApplied),
        TrieNodesWalked = Math.Max(TrieNodesWalked, other.TrieNodesWalked),
    };

    /// <summary>serde_json::to_string_pretty(self).</summary>
    public override string ToString() =>
        "{\n" +
        $"  \"compute_time_us\": {ComputeTimeUs},\n  \"rows\": {Rows},\n  \"cached_rows\": {CachedRows},\n" +
        $"  \"all_items\": {AllItems},\n  \"lexer_cost\": {LexerCost},\n  \"slices_applied\": {SlicesApplied},\n" +
        $"  \"trie_nodes_walked\": {TrieNodesWalked},\n  \"definitive_bytes\": {DefinitiveBytes},\n" +
        $"  \"lexer_ops\": {LexerOps},\n  \"num_lex_errors\": {NumLexErrors},\n  \"num_lexemes\": {NumLexemes}\n}}";
}

public sealed class ParserMetrics
{
    public string Message = "";
    public long SlicerLeftoverUs;

    public ParserMetrics Clone() => (ParserMetrics)MemberwiseClone();
}

internal readonly record struct GrammarStackPtr(uint V)
{
    public int AsUsize => (int)V;
    public static GrammarStackPtr New(int idx) => new((uint)idx);
}

internal struct GrammarStackNode
{
    public GrammarStackPtr BackPtr;
    public uint TokenHorizon;
    public LexemeClass GrammarId;
    public Item StartItem;
    public int StartItemIdx;
}

// In this code a "Row" is what is usually called an Earley set in the literature (the term comes from Kallmeyer 2018,
// which uses a chart parsing algorithm in which the rows are Earley sets).
internal struct Row
{
    public uint FirstItem;
    public uint LastItem;
    public GrammarStackPtr GrammarStackPtr;
    // The lexer state below only allows certain lexemes: those which the recognizer will accept in the next row
    // (all and only those lexemes which can lead to a successful parse).
    public StateID LexerStartState;
    public MatchingLexemesIdx LexemeIdx;

    public readonly int Start => (int)FirstItem;
    public readonly int End => (int)LastItem;
    public readonly int Len => (int)(LastItem - FirstItem);
}

// This structure implements the Earley table, and in particular working data used when processing a row.
internal sealed class Scratch
{
    public CGrammar Grammar;
    // The current "working row"
    public int RowStart;
    public int RowEnd;
    // these are not really "scratch" - they are just here for convenience; grammar_stack only grows, until the trie
    // is finished
    public RVec<Item> Items = new(16);
    public RVec<ParamValue> ItemArgs = new(0);
    public RVec<GrammarStackNode> GrammarStack = new(4);

    public SimpleVob PushAllowedGrammarIds;
    public LexemeSet PushAllowedLexemes;
    public GrammarStackPtr PushGrmTop;
    public MatchingLexemesIdx PushLexemeIdx;

    // Is this Earley table in "definitive" mode? The opposite is "speculative" mode, which is used for computing the
    // token mask on the pre-lexemes.
    public bool Definitive;
    public bool LogOverride;
    // whether to use item_args
    public bool Parametric;

    public Scratch(CGrammar grammar)
    {
        PushAllowedLexemes = grammar.LexerSpec.AllocLexemeSet();
        PushAllowedGrammarIds = grammar.LexerSpec.AllocGrammarSet();
        PushGrmTop = GrammarStackPtr.New(0);
        PushLexemeIdx = MatchingLexemesIdx.Single(LexemeIdx.New(0));
        Parametric = grammar.Parametric;
        Grammar = grammar;
        Definitive = true;
    }

    public Scratch Clone()
    {
        var c = (Scratch)MemberwiseClone();
        c.Items = Items.Clone();
        c.ItemArgs = ItemArgs.Clone();
        c.GrammarStack = GrammarStack.Clone();
        c.PushAllowedGrammarIds = PushAllowedGrammarIds.Clone();
        c.PushAllowedLexemes = PushAllowedLexemes.Clone();
        return c;
    }

    public bool LogEnabled() => Definitive || LogOverride;

    // Set current working Earley to empty set; the set backing data is at `pos`
    public void NewRow(int pos)
    {
        RowStart = pos;
        RowEnd = pos;
    }

    // Number of items in the current working Earley set
    public int RowLen => RowEnd - RowStart;

    // Add a new row to the Earley table. It will be the current, working, row.
    public Row WorkRow(StateID lexerStartState) => new()
    {
        FirstItem = (uint)RowStart,
        LastItem = (uint)RowEnd,
        GrammarStackPtr = PushGrmTop,
        LexerStartState = lexerStartState,
        LexemeIdx = PushLexemeIdx,
    };

    // Make sure there is enough space in the Earley table, usually in preparation for adding Earley items.
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public void EnsureItems(int n)
    {
        var k = Math.Max(0, n - Items.Count);
        Items.Reserve(k);
        if (Parametric) ItemArgs.Reserve(k);
    }

    public void PushGrammarStack(GrammarStackNode node)
    {
        var ptr = GrammarStackPtr.New(GrammarStack.Count);
        GrammarStack.Push(node);
        PushGrmTop = ptr;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public void JustAddIdx(Item item, int srcItemIdx)
    {
        var arg = Parametric ? ItemArgs[srcItemIdx] : default;
        JustAdd(item, arg);
    }

    // Add a new Earley item with default values to the Earley table, without checks (except for space).
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public void JustAdd(Item item, ParamValue param)
    {
        if (Items.Count == RowEnd) Items.Push(item);
        else Items[RowEnd] = item;
        if (Parametric)
        {
            if (ItemArgs.Count == RowEnd) ItemArgs.Push(param);
            else ItemArgs[RowEnd] = param;
        }
        RowEnd++;
    }

    // Find 'item' in the current, working, row.
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public int FindItem(Item item)
    {
        var span = Items.AsSpan(RowStart, RowEnd - RowStart);
        var p = MemoryExtensionsHelper.IndexOf(span, item);
        return p < 0 ? -1 : p + RowStart;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public void AddUnique(Item item, int originItemIdx)
    {
        if (Parametric) AddUniqueArg(item, ItemArgs[originItemIdx]);
        else AddUniqueArg(item, default);
    }

    // Ensure that the current row contains 'item', adding it if it is not there already.
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public void AddUniqueArg(Item item, ParamValue param)
    {
        if (Parametric)
        {
            for (var idx = RowStart; idx < RowEnd; idx++)
            {
                if (Items[idx] == item && ItemArgs[idx] == param) return;
            }
            JustAdd(item, param);
        }
        else if (FindItem(item) < 0)
        {
            JustAdd(item, param);
        }
    }

    public string ItemToString(int idx) =>
        ParserState.ItemToString(Grammar, Items[idx], idx < ItemArgs.Count ? ItemArgs[idx] : default);
}

internal static class MemoryExtensionsHelper
{
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static int IndexOf(Span<Item> span, Item item) =>
        System.Runtime.InteropServices.MemoryMarshal.Cast<Item, ulong>(span).IndexOf(item.Data);
}

internal struct RowInfo
{
    public int StartByteIdx;
    public Lexeme Lexeme;
    public int TokenIdxStart;
    public int TokenIdxStop;

    public void ApplyTokenIdx(int idx)
    {
        TokenIdxStart = Math.Min(TokenIdxStart, idx);
        TokenIdxStop = Math.Max(TokenIdxStop, idx);
    }

    public void SetTokenIdx(int idx)
    {
        TokenIdxStart = idx;
        TokenIdxStop = idx;
    }

    public readonly string Dbg(Lexer lexer) =>
        $"token_idx: {TokenIdxStart}-{TokenIdxStop}; b:{StartByteIdx}; {lexer.DbgLexeme(Lexeme)}";
}

// State transition is:
// if (next_lexeme, next_lexer_state) := lexer(top.lexer_state, next_byte) {
//     row_idx = scan(top.row_idx, next_lexeme)
//     push(LexerState { row_idx, next_byte, next_lexer_state })
// }
//
// The LLM thinks in tokens, while the parser only deals with lexemes. The data structure used to resolve this
// "impedance mismatch" is a stack of 'LexerState' items: tokens are broken down into single bytes when they go into
// this stack, and the bytes are assembled into lexemes by the lexer. The stack also manages a virtual stack of Earley
// sets via 'row_idx': the current Earley table/stack is rows 0 through 'row_idx'.
internal struct LexerState
{
    public uint RowIdx; // Index of corresponding row (Earley set)
    public StateID LexerStateId; // state after consuming 'byte'
    public bool HasByte;
    public byte Byte;

    public readonly byte? ByteOpt => HasByte ? Byte : null;

    public override readonly string ToString() =>
        $"LexerState {{ row_idx: {RowIdx}, lexer_state: {LexerStateId}, byte: {(HasByte ? $"Some({Byte})" : "None")} }}";
}

internal sealed class Captures
{
    public List<(string Name, byte[] Bytes)> CaptureList = [];
    public Dictionary<string, byte[]> CaptureMap = [];

    public Captures Clone() => new() { CaptureList = [.. CaptureList], CaptureMap = new Dictionary<string, byte[]>(CaptureMap) };

    public void Push((string Name, byte[] Bytes) cap)
    {
        var (name, bytes) = cap;
        // in Guidance, the __LIST_APPEND: ones are supposed to be appended not overwritten
        if (!name.StartsWith("__LIST_APPEND:", StringComparison.Ordinal))
        {
            if (CaptureMap.TryGetValue(name, out var old) && old.AsSpan().SequenceEqual(bytes)) return;
        }
        CaptureList.Add((name, bytes));
        CaptureMap[name] = bytes;
    }
}

internal sealed class BiasCache
{
    public StateID LexerState;
    public uint RowIdx;
    public bool HasPendingLexemeBytes;
    public SimpleVob Mask = null!;
}

internal sealed class SharedState
{
    public Lexer? LexerOpt;

    public SharedState Clone() => new() { LexerOpt = LexerOpt?.Clone() };
}

/// <summary>A computer of token masks (Rust trait <c>BiasComputer</c>).</summary>
public interface IBiasComputer
{
    SimpleVob ComputeBias(ref ParserRecognizer rec, ReadOnlySpan<byte> start);
    TokTrie.TokTrie Trie { get; }
}

public enum ParserErrorKind { Cancelled, LexerError, ParserError }

public sealed class ParserError(ParserErrorKind kind, string msg = "")
{
    public ParserErrorKind Kind { get; } = kind;
    public string Msg { get; } = msg;

    public StopReason StopReason() => Kind switch
    {
        ParserErrorKind.Cancelled => LLGuidance.StopReason.Cancelled,
        ParserErrorKind.LexerError => LLGuidance.StopReason.LexerTooComplex,
        _ => LLGuidance.StopReason.ParserTooComplex,
    };

    public string Message() => Kind switch
    {
        ParserErrorKind.Cancelled => "operation cancelled",
        ParserErrorKind.LexerError => $"lexer error: {Msg}",
        _ => $"parser error: {Msg}",
    };
}

public sealed class ParserState
{
    internal CancellationHandle? Cancellation;
    internal CGrammar Grammar;
    internal ITokenizerEnv TokEnv;
    internal Scratch Scratch;
    private int _trieLexerStack;
    private int _trieGrammarStack;
    internal Captures Captures;
    private uint _specialTokenMarkerToken;

    // These are updated also in speculative mode. Both are stacks only in the sense that items can be popped on
    // backtracking (when walking the token trie). Otherwise, they represent the full parsing history - items are not
    // popped in definitive mode.
    private RVec<LexerState> _lexerStack;
    private bool _lexerStackTopEos;
    private int _lexerStackFlushPosition;
    private RVec<Row> _rows;
    private int _rowsValidEnd;

    // These are only updated in definitive mode.
    private RVec<RowInfo> _rowInfos;
    internal int TokenIdx;
    internal List<byte> Bytes;
    // use u32 to save space
    internal RVec<uint> ByteToTokenIdx;

    private int _lastForceBytesLen;

    internal ParserStats Stats;
    internal ParserPerfCounters PerfCounters;
    private ParserLimits _limits;
    internal ParserMetrics Metrics;
    private long _maxAllItems;
    internal string? ParserError;
    private int _backtrackByteCount;

    // Cache for compute_bias - avoids recomputing identical masks when lexer state hasn't changed (common in long
    // lexemes, e.g. the interior of JSON strings)
    private BiasCache? _biasCache;

    // Port note: Rust's shared_box (the lexer moved out of the shared mutex for the duration of an operation).
    internal Lexer? SharedLexer;

    private ParserState(ITokenizerEnv tokEnv, CGrammar grammar, ParserLimits limits, ParserPerfCounters perfCounters)
    {
        Grammar = grammar;
        TokEnv = tokEnv;
        Scratch = new Scratch(grammar);
        Captures = new Captures();
        _lexerStack = new RVec<LexerState>(64);
        _rows = new RVec<Row>(16);
        _rowInfos = new RVec<RowInfo>(16);
        Bytes = [];
        ByteToTokenIdx = new RVec<uint>(16);
        Stats = new ParserStats();
        PerfCounters = perfCounters;
        _limits = limits;
        Metrics = new ParserMetrics();
    }

    internal ParserState Clone()
    {
        var c = (ParserState)MemberwiseClone();
        c.Scratch = Scratch.Clone();
        c.Captures = Captures.Clone();
        c._lexerStack = _lexerStack.Clone();
        c._rows = _rows.Clone();
        c._rowInfos = _rowInfos.Clone();
        c.Bytes = [.. Bytes];
        c.ByteToTokenIdx = ByteToTokenIdx.Clone();
        c.Stats = Stats.Clone();
        c._limits = _limits.Clone();
        c.Metrics = Metrics.Clone();
        c._biasCache = _biasCache is { } bc
            ? new BiasCache { LexerState = bc.LexerState, RowIdx = bc.RowIdx, HasPendingLexemeBytes = bc.HasPendingLexemeBytes, Mask = bc.Mask.Clone() }
            : null;
        c.SharedLexer = null;
        return c;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal bool IsCancelled() => Cancellation is { IsCancelled: true };

    internal void CheckCancelled() => Cancellation?.Check();

    // Create a new state for an empty parser. The parser starts in definitive mode.
    internal static (ParserState, Lexer) New(ITokenizerEnv tokEnv, CGrammar grammar, ParserLimits limits, ParserPerfCounters perfCounters)
    {
        var start = grammar.Start();
        var lexer = Earley.Lexer.From(grammar.LexerSpec, limits, true);
        if (limits.PrecomputeLargeLexemes)
        {
            var t0 = Stopwatch.GetTimestamp();
            lexer.Dfa.SetFuel(limits.InitialLexerFuel);
            foreach (var spec in grammar.LexerSpec.Lexemes)
            {
                var w = lexer.Dfa.LexemeWeight(spec.Idx);
                if (w > 1000)
                {
                    var allowed = grammar.LexerSpec.AllocLexemeSet();
                    allowed.Add(spec.Idx);
                    lexer.PrecomputeFor(tokEnv.TokTrie, allowed);
                }
            }
            perfCounters.Precompute.RecordSince(t0);
            if (lexer.Dfa.HasError)
                throw new LLGuidanceException(
                    "lexer precomputation failed; either increase limits.initial_lexer_fuel or disable limits.precompute_large_lexemes");
        }
        var lexerState = lexer.ADeadState(); // placeholder
        var specTok = tokEnv.TokTrie.GreedyTokenize([TokTrie.TokTrie.SPECIAL_TOKEN_MARKER]);
        var specialMarkerToken = specTok.Count == 1 ? specTok[0] : TokTrie.TokTrie.INVALID_TOKEN;
        var r = new ParserState(tokEnv, grammar, limits, perfCounters)
        {
            _specialTokenMarkerToken = specialMarkerToken,
            _trieLexerStack = int.MaxValue,
            TokenIdx = 0,
            _lastForceBytesLen = int.MaxValue,
            _maxAllItems = long.MaxValue,
            _backtrackByteCount = 0,
            _lexerStackTopEos = false,
            _lexerStackFlushPosition = 0,
            _trieGrammarStack = 0,
            SharedLexer = lexer,
        };
        r._lexerStack.Push(new LexerState { RowIdx = 0, LexerStateId = lexerState });

        r.Scratch.GrammarStack.Push(new GrammarStackNode
        {
            BackPtr = GrammarStackPtr.New(0),
            TokenHorizon = uint.MaxValue,
            GrammarId = LexemeClass.ROOT,
            StartItem = new Item(RhsPtr.FromIndex(0), 0),
            StartItemIdx = 0,
        });

        // Initialize the Earley table with the predictions in row 0.
        foreach (var rule in r.Grammar.RulesOf(start)) r.Scratch.AddUniqueArg(new Item(rule, 0), default);
        _ = r.PushRow(0, Lexeme.Bogus());
        if (!(r.NumRows() == 1 && r._rows.Count == 1)) throw new LLGuidanceException("Internal error: initial push failed");
        if (r._lexerStack.Count != 1) throw new InvalidOperationException("assertion failed: r.lexer_stack.len() == 1");

        // Set the correct initial lexer state
        if (!r.LexerSpec().AllowInitialSkip)
        {
            // Disallow initial SKIP if asked to. This is done, for example, we are trying to force the generation of
            // JSON to start.
            var skipId = r.LexerSpec().SkipId(LexemeClass.ROOT);
            var possible = r.Lexer().PossibleLexemes(r._rows[0].LexerStartState).Clone();
            possible.Remove(skipId);
            var newState = r.Lexer().StartState(possible);
            r._rows[0].LexerStartState = newState;
        }

        var state = r._rows[0].LexerStartState;
        r._lexerStack[0].LexerStateId = state;
        r.AssertDefinitive();

        r.SharedLexer = null;
        r.Stats.LexerCost = lexer.Dfa.TotalFuelSpent();
        return (r, lexer);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal Lexer Lexer() => SharedLexer!;

    private T WithItemsLimit<T>(long limit, string lbl, Func<ParserState, T> f)
    {
        _maxAllItems = Stats.AllItems + limit;
        var r = f(this);
        if (Stats.AllItems > _maxAllItems && ParserError == null)
            ParserError = $"Too many items (limit {limit}; {lbl}); try avoiding single-byte/short lexemes";
        _maxAllItems = long.MaxValue;
        return r;
    }

    internal SimpleVob ComputeBias(IBiasComputer computer, ReadOnlySpan<byte> start)
    {
        if (IsCancelled()) return computer.Trie.AllocTokenSet();
        var t0 = Stopwatch.GetTimestamp();

        // Check cache - only valid when start is empty (common case)
        if (start.IsEmpty)
        {
            var currState = LexerStateTop();
            var hasPending = HasPendingLexemeBytes();
            if (_biasCache is { } cache && cache.LexerState == currState.LexerStateId && cache.RowIdx == currState.RowIdx &&
                cache.HasPendingLexemeBytes == hasPending)
            {
                // Cache hit - return cloned mask
                var d0 = Stopwatch.GetElapsedTime(t0);
                Stats.ComputeTimeUs += d0.Ticks / 10;
                PerfCounters.ComputeBias.Record(d0);
                return cache.Mask.Clone();
            }
        }

        var limits = _limits;
        var dfa = Lexer().Dfa;
        dfa.SetFuel(limits.StepLexerFuel);
        dfa.SetMaxStates(limits.MaxLexerStates);

        _maxAllItems = Stats.AllItems + limits.StepMaxItems;
        var rec = new ParserRecognizer(this);
        var set = computer.ComputeBias(ref rec, start);
        if (Stats.AllItems > _maxAllItems && ParserError == null)
            ParserError = $"Too many items (limit {limits.StepMaxItems}; mask); try avoiding single-byte/short lexemes";
        _maxAllItems = long.MaxValue;

        if (IsCancelled()) return set;

        Stats.LexerCost = Lexer().Dfa.TotalFuelSpent();

        // The SPECIAL_TOKEN_MARKER should never be allowed by itself
        if (_specialTokenMarkerToken != TokTrie.TokTrie.INVALID_TOKEN) set.DisallowToken(_specialTokenMarkerToken);

        if (start.IsEmpty)
        {
            TrieStartedInner("token_ranges");
            if (FlushLexer())
            {
                foreach (var spec in TokenRangeLexemes())
                {
                    foreach (var range in spec.TokenRanges) set.AllowRange(range.Start, range.End);
                }
            }
            TrieFinishedInner();
        }

        var eos = computer.Trie.EosToken;
        if (eos != TokTrie.TokTrie.INVALID_TOKEN && start.IsEmpty && LexerAllowsEos()) set.AllowToken(eos);

        // Only complete masks can enter the cache.
        if (start.IsEmpty && !IsCancelled())
        {
            var currState = LexerStateTop();
            _biasCache = new BiasCache
            {
                LexerState = currState.LexerStateId,
                RowIdx = currState.RowIdx,
                HasPendingLexemeBytes = HasPendingLexemeBytes(),
                Mask = set.Clone(),
            };
        }

        var d = Stopwatch.GetElapsedTime(t0);
        Stats.ComputeTimeUs += d.Ticks / 10;
        PerfCounters.ComputeBias.Record(d);
        return set;
    }

    private bool CanAdvanceInner()
    {
        var row = CurrRow();
        for (var i = row.Start; i < row.End; i++)
        {
            var data = Grammar.SymDataDot(Scratch.Items[i].RhsPtr);
            if (data.Idx == CSymIdx.NULL) continue;
            if (data.IsTerminal || data.GenGrammar != null) return true;
        }
        return false;
    }

    internal bool CanAdvance() => HasPendingLexemeBytes() || CanAdvanceInner();

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal bool HasPendingLexemeBytes()
    {
        var rowIdx = NumRows() - 1;
        for (var i = _lexerStack.Count - 1; i >= 0; i--)
        {
            ref var back = ref _lexerStack[i];
            if ((int)back.RowIdx != rowIdx) break;
            if (back.HasByte) return true;
        }
        return false;
    }

    // Does the parse succeed in this Earley set? That is, does this Earley set contain a completed start rule?
    private bool RowIsAccepting()
    {
        var row = CurrRow();
        for (var i = row.Start; i < row.End; i++)
        {
            var pos = Scratch.Items[i].RhsPtr;
            var afterDot = Grammar.SymIdxDot(pos);
            if (afterDot == CSymIdx.NULL)
            {
                var lhs = Grammar.SymIdxLhs(pos);
                if (lhs == Grammar.Start()) return true;
            }
        }
        return false;
    }

    internal bool LexerAllowsEos()
    {
        if (HasPendingLexemeBytes())
        {
            var lexerState = LexerStateTop().LexerStateId;
            return Lexer().AllowsEos(lexerState);
        }
        // empty lexemes are not allowed
        return false;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private LexerState LexerStateTop() => _lexerStack[_lexerStack.Count - 1];

    internal StateID TopLexerState => _lexerStack[_lexerStack.Count - 1].LexerStateId;

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal LexerState CurrLexerState() => _lexerStack[_lexerStack.Count - 1];

    internal void InvalidateBiasCache() => _biasCache = null;

    /// <summary>Current size of the Earley table - that is, the number of Earley sets.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal int NumRows() =>
        // The number of rows is taken, not from the physical Earley table, but from the virtual Earley stack kept in
        // the lexer state.
        (int)LexerStateTop().RowIdx + 1;

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal void PopLexerStates(int n) => _lexerStack.Truncate(Math.Max(0, _lexerStack.Count - n));

    private void AssertDefinitiveInner()
    {
        if (!Scratch.Definitive) throw new InvalidOperationException("assertion failed: self.scratch.definitive");
        if (_backtrackByteCount != 0) throw new InvalidOperationException("assertion failed: self.backtrack_byte_count == 0");
        if (NumRows() != _rowInfos.Count) throw new InvalidOperationException($"num_rows={NumRows()} row_infos={_rowInfos.Count}");
    }

    private void AssertDefinitive()
    {
        AssertDefinitiveInner();
        if (LexerSpec().CanRollback()) CheckLexerBytesInvariant();
    }

    internal List<byte> GetBytes() => Bytes;

    internal int HiddenStart(Lexer lexer)
    {
        var lexerState = LexerStateTop().LexerStateId;
        var hiddenLen = lexer.PossibleHiddenLen(lexerState);
        if (hiddenLen == 0) return int.MaxValue;
        var lastLexemeVisibleLen = CurrRowBytes().Length - hiddenLen;
        var prefixLen = _rowInfos[NumRows() - 1].StartByteIdx;
        return prefixLen + lastLexemeVisibleLen;
    }

    internal float? Temperature()
    {
        var temp = -1000.0f;
        var row = CurrRow();
        for (var i = row.Start; i < row.End; i++)
        {
            var data = Grammar.SymDataDot(Scratch.Items[i].RhsPtr);
            if (data.IsTerminal) temp = Math.Max(temp, data.Props.Temperature);
        }
        return temp < 0.00000001f ? null : temp;
    }

    internal void Rollback(int nBytes)
    {
        if (ParserError != null) throw new LLGuidanceException("rollback: parser error");
        AssertDefinitive();
        if (nBytes > ByteToTokenIdx.Count) throw new LLGuidanceException($"rollback: too many bytes {nBytes} > {ByteToTokenIdx.Count}");

        var newLen = ByteToTokenIdx.Count - nBytes;
        ByteToTokenIdx.Truncate(newLen);
        Bytes.RemoveRange(newLen, Bytes.Count - newLen);
        _lexerStack.Truncate(newLen + 1);

        _rowInfos.Truncate(NumRows());
        TokenIdx = ByteToTokenIdx.Count > 0 ? (int)ByteToTokenIdx.Last : 0;
        _lastForceBytesLen = int.MaxValue;
        _lexerStackTopEos = false;
        _rowsValidEnd = NumRows();

        AssertDefinitive();
    }

    internal int ValidateTokens(ReadOnlySpan<uint> tokens)
    {
        AssertDefinitive();
        TrieStartedInner("validate_tokens");
        try
        {
            return ValidateTokensInner(tokens);
        }
        finally
        {
            TrieFinishedInner();
        }
    }

    private int ValidateTokensInner(ReadOnlySpan<uint> tokens)
    {
        Scratch.LogOverride = true;
        var appliedIdx = ByteToTokenIdx.Count;
        var trie = TokEnv.TokTrie;
        var recog = new ParserRecognizer(this);
        for (var tidx = 0; tidx < tokens.Length; tidx++)
        {
            var tok = tokens[tidx];
            if (recog.IsCancelled()) return tidx;
            if (trie.EosTokens.Contains(tok))
            {
                return appliedIdx == Bytes.Count && IsAcceptingInner() ? tidx + 1 : tidx;
            }

            if (appliedIdx >= Bytes.Count)
            {
                var savedParserState = SaveState();
                if (FlushAndCheckNumeric(tok) is { } idx)
                {
                    var numericBytes = trie.DecodeAsSpecial(tok);
                    AddNumericToken(idx, numericBytes);
                    continue; // next token please
                }
                RestoreState(savedParserState);
            }

            var tokenBytes = trie.DecodeRaw([tok]);
            if (appliedIdx < Bytes.Count && Bytes[appliedIdx] == TokTrie.TokTrie.SPECIAL_TOKEN_MARKER) tokenBytes = trie.DecodeAsSpecial(tok);

            foreach (var b in tokenBytes)
            {
                if (recog.IsCancelled()) return tidx;
                if (appliedIdx < Bytes.Count)
                {
                    if (Bytes[appliedIdx] == b) appliedIdx++;
                    else return tidx;
                }
                else
                {
                    // never push FF
                    if (b != TokTrie.TokTrie.SPECIAL_TOKEN_MARKER && recog.TryPushByte(b)) continue; // normal path
                    return tidx;
                }
            }
        }
        return tokens.Length; // all ok!
    }

    private void AddNumericToken(LexemeIdx idx, ReadOnlySpan<byte> tokBytes)
    {
        var lexerState = LexerStateTop();
        // the last lexer state will be pushed by advance_parser() below
        foreach (var b in tokBytes[..^1])
        {
            var ls = lexerState;
            ls.HasByte = true;
            ls.Byte = b;
            _lexerStack.Push(ls);
        }

        if (Scratch.Definitive)
        {
            Bytes.AddRange(tokBytes);
            for (var i = 0; i < tokBytes.Length; i++) ByteToTokenIdx.Push(checked((uint)TokenIdx));
        }
        var ok = AdvanceParser(PreLexeme.JustIdx(MatchingLexemesIdx.Single(idx)));
        if (!ok) throw new LLGuidanceException("failed to advance parser after adding bytes ignoring lexer");
        if (Scratch.Definitive)
        {
            var rowIdx = NumRows() - 1;
            _rowInfos[rowIdx].ApplyTokenIdx(TokenIdx);
        }
    }

    private LexemeIdx? FlushAndCheckNumeric(uint tokId)
    {
        if (FlushLexer())
        {
            foreach (var spec in TokenRangeLexemes())
            {
                if (spec.ContainsToken(tokId)) return spec.Idx;
            }
        }
        return null;
    }

    // apply_token() "pushes" the bytes in 'tokens' into the lexer and parser.
    internal int ApplyToken(ReadOnlySpan<byte> tokBytes, uint tokId)
    {
        AssertDefinitive();

        var checkLexerMaxTokens = false;
        var rowToApply = NumRows() - 1;

        // find first row to apply new token idx
        var appliedIdx0 = ByteToTokenIdx.Count;
        while (rowToApply > 0)
        {
            if (_rowInfos[rowToApply].StartByteIdx <= appliedIdx0) break;
            rowToApply--;
        }

        // tok_id normally matches tok_bytes, except when the caller was handling some byte prefix
        if (TokEnv.TokTrie.Token(tokId).SequenceEqual(tokBytes) && ByteToTokenIdx.Count == Bytes.Count)
        {
            TrieStartedInner("numeric_apply_token");
            var applies = FlushAndCheckNumeric(tokId).HasValue;
            TrieFinishedInner();
            if (applies)
            {
                // non-speculative now
                var rowIdx = NumRows() - 1;
                _rowInfos[rowIdx].ApplyTokenIdx(TokenIdx);

                _lexerStackFlushPosition = 0;
                var idx = FlushAndCheckNumeric(tokId)!.Value;
                AddNumericToken(idx, tokBytes);

                // if flush_lexer() added a stack entry
                if (_lexerStackFlushPosition > 0)
                {
                    // we make sure it's not on the top
                    if (!(_lexerStackFlushPosition + 1 < _lexerStack.Count))
                        throw new InvalidOperationException("assertion failed: self.lexer_stack_flush_position + 1 < self.lexer_stack.len()");
                    // and remove it
                    _lexerStack.RemoveAt(_lexerStackFlushPosition);
                }

                AssertDefinitive();
                return 0;
            }
        }

        for (var bidx = 0; bidx < tokBytes.Length; bidx++)
        {
            var b = tokBytes[bidx];
            CheckCancelled();
            checkLexerMaxTokens = false;
            var appliedIdx = ByteToTokenIdx.Count;
            if (appliedIdx >= Bytes.Count)
            {
                if (appliedIdx != Bytes.Count) throw new InvalidOperationException("assertion failed: applied_idx == self.bytes.len()");

                var rowIdx = NumRows() - 1;
                _rowInfos[rowIdx].ApplyTokenIdx(TokenIdx);

                var (ok, bt) = TryPushByteDefinitive(b);
                CheckCancelled();
                if (!ok)
                {
                    throw new LLGuidanceException(
                        $"token {RustFmt.DebugStr(TokTrie.Bytes.Utf8Lossy(tokBytes))} doesn't satisfy the grammar; byte {RustFmt.DebugChar(b)} fails parse");
                }
                if (bt > 0)
                {
                    ByteToTokenIdx.Truncate(Bytes.Count);
                    return bt + (tokBytes.Length - bidx - 1);
                }
                // if we didn't push a new row, and are at the end of the current token, check on max_tokens
                if (rowIdx == NumRows() - 1) checkLexerMaxTokens = true;
            }
            else
            {
                if (bidx == 0 && Bytes[appliedIdx] == TokTrie.TokTrie.SPECIAL_TOKEN_MARKER)
                {
                    if (TokEnv.TokTrie.TokenIdAtBytes(tokBytes) is { } tid)
                    {
                        var rest = System.Runtime.InteropServices.CollectionsMarshal.AsSpan(Bytes)[(appliedIdx + 1)..];
                        if (TokTrie.TokEnv.ParseNumericToken(rest) is { } nt && tid == nt.TokenId)
                        {
                            var tokidx = checked((uint)TokenIdx);
                            for (var i = 0; i < nt.NumBytes + 1; i++) ByteToTokenIdx.Push(tokidx);
                            break;
                        }
                    }
                }
                if (Bytes[appliedIdx] != b)
                {
                    throw new LLGuidanceException(
                        $"token {RustFmt.DebugStr(TokTrie.Bytes.Utf8Lossy(tokBytes))} doesn't satisfy the grammar; forced bytes: got {RustFmt.DebugChar(Bytes[appliedIdx])}; applying {RustFmt.DebugChar(b)}");
                }
            }

            ByteToTokenIdx.Push(checked((uint)TokenIdx));
        }

        for (var idx = rowToApply; idx < NumRows(); idx++)
        {
            // for all rows fully contained (so far) in the new token, reset token idx
            if (_rowInfos[idx].StartByteIdx >= appliedIdx0) _rowInfos[idx].SetTokenIdx(TokenIdx);
            else _rowInfos[idx].ApplyTokenIdx(TokenIdx); // otherwise, just apply it
        }

        if (checkLexerMaxTokens)
        {
            var rowIdx = NumRows() - 1;

            var popClasses = new HashSet<LexemeClass>();
            var stackPtr = _rows[rowIdx].GrammarStackPtr;
            while (stackPtr.AsUsize > 0)
            {
                var grmTop = Scratch.GrammarStack[stackPtr.AsUsize];
                if (grmTop.TokenHorizon <= (uint)TokenIdx + 1)
                {
                    popClasses.Add(grmTop.GrammarId);
                    stackPtr = grmTop.BackPtr;
                }
                else
                {
                    break;
                }
            }

            var info = _rowInfos[rowIdx];
            var infoTokens = Math.Max(0, TokenIdx + 1 - info.TokenIdxStart);
            var lexState = LexerStateTop().LexerStateId;
            var limit = LexerSpec().AllocLexemeSet();
            var numLimit = 0;
            var possibleLexemes = Lexer().PossibleLexemes(lexState);
            foreach (var l in possibleLexemes.Vob)
            {
                var lex = new LexemeIdx(l);
                var lexSpec = LexerSpec().LexemeSpec(lex);
                var maxTokens = lexSpec.MaxTokens;
                var classOk = !popClasses.Contains(lexSpec.Class);
                if (infoTokens < maxTokens && classOk) limit.Add(lex);
                else numLimit++;
            }
            if (numLimit > 0)
            {
                var newState = Lexer().LimitStateTo(lexState, limit);
                if (newState.IsDead)
                {
                    var (ok, bt) = TryPushByteDefinitive(null);
                    if (bt != 0) throw new InvalidOperationException("assertion failed: bt == 0");
                    if (!ok) return 0; // parse reject on max_tokens
                }
                else
                {
                    _lexerStack.Last.LexerStateId = newState;
                }
            }
        }

        var itemCount = CurrRow().Len;
        if (itemCount > _limits.MaxItemsInRow)
        {
            throw new LLGuidanceException(
                $"Current row has {itemCount} items; max is {_limits.MaxItemsInRow}; consider making your grammar left-recursive if it's right-recursive");
        }

        AssertDefinitive();
        return 0;
    }

    private List<LexemeSpec> TokenRangeLexemes()
    {
        var state = LexerStateTop().LexerStateId;
        var possible = Lexer().PossibleLexemes(state);
        return LexerSpec().TokenRangeLexemes(possible);
    }

    internal bool NeedsForceBytes() => Bytes.Count != _lastForceBytesLen;

    /// <summary>
    /// force_bytes() forces bytes into the parser, definitively. They must be, at each point, the only bytes allowed
    /// by the parser.
    /// </summary>
    internal void ForceBytes()
    {
        AssertDefinitive();
        if (!NeedsForceBytes()) return;
        WithItemsLimit<int>(_limits.StepMaxItems, "ff_tokens", static s =>
        {
            s.ForceBytesLoop();
            return 0;
        });
        AssertDefinitive();
        _lastForceBytesLen = Bytes.Count;
    }

    private void ForceBytesLoop()
    {
        while (ForcedByte() is { } b)
        {
            if (IsCancelled()) break;
            if (b == TokTrie.TokTrie.SPECIAL_TOKEN_MARKER)
            {
                if (HasPendingLexemeBytes()) throw new InvalidOperationException("assertion failed: !s.has_pending_lexeme_bytes()");
                var specs = TokenRangeLexemes();
                uint? uniqueTokenId = null;
                foreach (var s in specs)
                {
                    var stop = false;
                    foreach (var range in s.TokenRanges)
                    {
                        if (range.Start == range.End)
                        {
                            var t = range.Start;
                            if (uniqueTokenId == null || uniqueTokenId == t)
                            {
                                uniqueTokenId = t;
                            }
                            else
                            {
                                uniqueTokenId = null;
                                stop = true;
                                break;
                            }
                        }
                        else
                        {
                            uniqueTokenId = null;
                            stop = true;
                            break;
                        }
                    }
                    if (stop) break;
                }
                if (uniqueTokenId is { } tokenId)
                {
                    var bytes = Encoding.UTF8.GetBytes($"X[{tokenId}]");
                    bytes[0] = TokTrie.TokTrie.SPECIAL_TOKEN_MARKER;
                    var allOk = true;
                    foreach (var bb in bytes)
                    {
                        var (ok, bt) = TryPushByteDefinitive(bb);
                        if (bt != 0) throw new InvalidOperationException("assertion failed: bt == 0");
                        if (!ok)
                        {
                            allOk = false;
                            break;
                        }
                    }
                    if (!allOk) break; // shouldn't happen?
                    continue;
                }
                break; // non-determined special token
            }

            var (ok2, bt2) = TryPushByteDefinitive(b);
            if (CancellationCheckpoints.Enabled) CancellationCheckpoints.Checkpoint("forced");
            if (bt2 != 0) throw new InvalidOperationException("assertion failed: bt == 0");
            if (!ok2) break; // shouldn't happen?
        }
    }

    private bool SpecialPreLexeme(StateID state)
    {
        var possible = Lexer().PossibleLexemes(state);
        var specs = LexerSpec().TokenRangeLexemes(possible);
        var bytes = CurrRowBytes();
        // we get here "FF [ 1 2 3 4", no final ']'
        var s = Encoding.UTF8.GetString(bytes, 2, bytes.Length - 2);
        if (RustParse.TryParseU32(s, out var tokId))
        {
            var idx = specs.FindIndex(spec => spec.TokenRanges.Any(range => range.Contains(tokId)));
            if (idx >= 0)
            {
                var pre = new PreLexeme { Idx = MatchingLexemesIdx.Single(specs[idx].Idx), HasByte = true, Byte = (byte)']', ByteNextRow = false };
                return AdvanceParser(pre);
            }
            return false;
        }
        return false; // not a number; should never happen?
    }

    // Advance the parser or the lexer, depending on whether 'lex_result' is a pre-lexeme or not.
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal bool AdvanceLexerOrParser(LexerResult lexResult, LexerState curr)
    {
        switch (lexResult.Kind)
        {
            case LexerResultKind.State:
                // lexer advanced, but no lexeme - fast path
                _lexerStack.Push(new LexerState { RowIdx = curr.RowIdx, LexerStateId = lexResult.State, HasByte = true, Byte = lexResult.Byte });
                return true;
            case LexerResultKind.Error:
                return false;
            case LexerResultKind.Lexeme:
                return AdvanceParser(lexResult.Lexeme);
            default:
                return SpecialPreLexeme(lexResult.State);
        }
    }

    private void CheckLexerBytesInvariant()
    {
        var off = _lexerStackTopEos ? 2 : 1;
        if (_lexerStack.Count != Bytes.Count + off)
        {
            throw new InvalidOperationException(
                $"lexer_stack=[{string.Join(", ", _lexerStack.ToArray())}] bytes={RustFmt.DebugStr(TokTrie.Bytes.Utf8Lossy(Bytes.ToArray()))} {_lexerStack.Count}!={Bytes.Count}+{off}");
        }
    }

    internal void TrieStartedInner(string lbl)
    {
        AssertDefinitive();
        _trieLexerStack = _lexerStack.Count;
        _trieGrammarStack = Scratch.GrammarStack.Count;
        Scratch.Definitive = false;
        _rowsValidEnd = NumRows();
    }

    internal void TrieFinishedInner()
    {
        if (Scratch.Definitive) throw new InvalidOperationException("assertion failed: !self.scratch.definitive");
        if (!(_rowInfos.Count <= NumRows())) throw new InvalidOperationException("assertion failed: self.row_infos.len() <= self.num_rows()");

        // cleanup excessive grammar items (perf)
        if (!(Scratch.GrammarStack.Count >= _trieGrammarStack))
            throw new InvalidOperationException("assertion failed: self.scratch.grammar_stack.len() >= self.trie_grammar_stack");
        Scratch.GrammarStack.Truncate(_trieGrammarStack);

        // clean up stack
        PopLexerStates(_lexerStack.Count - _trieLexerStack);
        Scratch.Definitive = true;
        AssertDefinitive();
        _rowsValidEnd = NumRows();
        Scratch.LogOverride = false; // reset
        _lexerStackFlushPosition = 0;
    }

    private bool IsAcceptingInner() => FlushLexer() && RowIsAccepting();

    internal bool IsAccepting()
    {
        TrieStartedInner("is_accepting");
        var r = IsAcceptingInner();
        TrieFinishedInner();
        return r;
    }

    // try_push_byte_definitive() attempts to 'push' a byte (that is advance the parse with 'byte') into the parse in
    // definitive mode. Returns 'false' if this is not possible.
    private (bool, int) TryPushByteDefinitive(byte? b)
    {
        if (IsCancelled()) return (false, 0);
        if (!Scratch.Definitive) throw new InvalidOperationException("assertion failed: self.scratch.definitive");

        var curr = LexerStateTop();
        LexerResult res;
        if (b is { } bb)
        {
            Stats.DefinitiveBytes++;
            res = Lexer().Advance(curr.LexerStateId, bb, true, Cancellation);
        }
        else
        {
            res = Lexer().ForceLexemeEnd(curr.LexerStateId);
        }

        if (_backtrackByteCount != 0) throw new InvalidOperationException("assertion failed: self.backtrack_byte_count == 0");
        if (AdvanceLexerOrParser(res, curr))
        {
            if (b is { } bb2) Bytes.Add(bb2);
            var bt = _backtrackByteCount;
            _backtrackByteCount = 0;
            if (bt > 0)
            {
                if (!LexerSpec().HasStop) throw new InvalidOperationException("assertion failed: self.lexer_spec().has_stop");
                // reset cache in case we hit the same length again in future
                _lastForceBytesLen = int.MaxValue;
                Bytes.RemoveRange(Bytes.Count - bt, bt);
            }
            return (true, bt);
        }
        return (false, 0);
    }

    /// <summary>The current Earley set (row) as kept track of in the lexer stack.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private ref Row CurrRow() => ref _rows[(int)LexerStateTop().RowIdx];

    /// <summary>
    /// forced_byte() finds the unique byte allowed by the parser at this point, and returns it. If there is no such
    /// byte, forced_byte() returns 'None'.
    /// </summary>
    private byte? ForcedByte()
    {
        if (IsCancelled()) return null;
        if (IsAccepting()) return null; // in accept state, not forcing

        var lexState = LexerStateTop().LexerStateId;
        var quickRes = Lexer().NextByte(lexState);
        if (quickRes.Kind == NextByte.KindT.ForcedByte) return quickRes.B0;

        TrieStartedInner("forced_byte");
        try
        {
            var r = new ParserRecognizer(this);

            // if we've got two byte hint from the lexer, try both bytes
            if (quickRes.Kind == NextByte.KindT.SomeBytes2)
            {
                var a = quickRes.B0;
                var bb = quickRes.B1;
                if (r.TryPushByte(a))
                {
                    r.PopBytes(1);
                    if (r.TryPushByte(bb))
                    {
                        r.PopBytes(1);
                        return null;
                    }
                }
            }

            // otherwise, start iterating from any hint from the lexer, otherwise from ' '
            var some = quickRes.SomeBytes();
            var b0 = some.Length > 0 ? some[0] : (byte)' ';
            var b = b0;
            byte? byteSym = null;
            while (true)
            {
                if (r.TryPushByte(b))
                {
                    r.PopBytes(1);
                    if (byteSym.HasValue) return null; // more than one option
                    byteSym = b;
                }
                b = unchecked((byte)(b + 1));
                if (b == b0) break;
            }
            return byteSym;
        }
        finally
        {
            TrieFinishedInner();
        }
    }

    private int SaveState() => _lexerStack.Count;

    private void RestoreState(int lexerStackLength) => _lexerStack.Truncate(lexerStackLength);

    /// <summary>
    /// Advance the parser as if the current lexeme (if any) finished right here. Returns true if the parser was able
    /// to advance (or there were no pending bytes for a lexeme).
    /// </summary>
    private bool FlushLexer()
    {
        if (!HasPendingLexemeBytes()) return true;
        var curr = LexerStateTop();
        var lexResult = Lexer().TryLexemeEnd(curr.LexerStateId);
        var prevLen = _lexerStack.Count;
        var r = AdvanceLexerOrParser(lexResult, curr);
        if (_lexerStack.Count != prevLen)
        {
            if (_lexerStack.Count != prevLen + 1) throw new InvalidOperationException("assertion failed: self.lexer_stack.len() == prev_len + 1");
            if (!(prevLen > 0)) throw new InvalidOperationException("assertion failed: prev_len > 0");
            _lexerStackFlushPosition = prevLen;
        }
        if (_backtrackByteCount != 0) throw new InvalidOperationException("assertion failed: self.backtrack_byte_count == 0");
        return r;
    }

    internal bool ScanEos()
    {
        AssertDefinitive();

        var lexerEos = LexerAllowsEos();

        var prevStack = _lexerStack.Count;
        if (!FlushLexer())
        {
            if (_lexerStack.Count != prevStack) throw new InvalidOperationException("assertion failed: lexer_stack.len() == prev_stack");
            return false;
        }

        if (lexerEos) return true;
        // This is really for EOS tokens in the middle of the grammar that need to be eaten; so don't check for
        // accepting state here

        if (_lexerStack.Count != prevStack)
        {
            if (_lexerStack.Count != prevStack + 1) throw new InvalidOperationException("assertion failed: lexer_stack.len() == prev_stack + 1");
            _lexerStackTopEos = true;
        }

        AssertDefinitive();
        return false;
    }

    // this just copies current row
    private bool ScanSkipLexeme(Lexeme lexeme, SkipRepetition skipRepetition)
    {
        var src = CurrRow();
        var n = src.Len;
        if (n == 0) return false;
        Scratch.EnsureItems(src.End + n + 10);
        Scratch.NewRow(src.End);
        Scratch.PushLexemeIdx = lexeme.Idx;

        // we'll not re-run process_agenda() for the newly added row, so save its allowed lexemes
        // (this is unless we hit max_tokens case)
        StateID? lexStart = _rows[NumRows() - 1].LexerStartState;

        for (var i = src.Start; i < src.End; i++)
        {
            if (IsCancelled()) return false;
            Scratch.JustAddIdx(Scratch.Items[i], i);
            if (CancellationCheckpoints.Enabled) CancellationCheckpoints.Checkpoint("skip");
        }

        var (grammarId, maxTokenPtr) = MaybePopGrammarStack(lexeme.Idx);
        var hitMaxTokens = maxTokenPtr.HasValue;

        // no process_agenda() in the normal case
        if (maxTokenPtr is { } ptr)
        {
            // but we have to do it if we hit the max tokens case
            ProcessMaxTokens(ptr, lexeme);
            // process_agenda() will recompute push_allowed_lexemes etc
            lexStart = null;
            grammarId = Scratch.GrammarStack[Scratch.PushGrmTop.AsUsize].GrammarId;
        }
        else if (skipRepetition == SkipRepetition.Once)
        {
            var skipId = LexerSpec().SkipId(grammarId);
            var possible = Lexer().PossibleLexemes(lexStart!.Value).Clone();
            possible.Remove(skipId);
            lexStart = Lexer().StartState(possible);
        }

        // A max-token pop moves to the parent grammar, whose skip has not been consumed.
        var allowSkip = hitMaxTokens || skipRepetition == SkipRepetition.Unbounded;
        var pushRes = JustPushRow(grammarId, lexStart, allowSkip);
        if (!pushRes && IsCancelled()) return false;
        if (!pushRes) throw new InvalidOperationException("assertion failed: push_res");
        return true;
    }

    // scan() implements the version of Earley described in Kallmeyer 2018. An important difference is that in
    // scan(), the token scan is performed first, while in Kallmeyer it is performed last.
    // Returns false if the parse is exhausted, true otherwise. Lexeme body only used for captures (in definitive
    // mode) and debugging (lexeme.idx used always).
    private bool Scan(Lexeme lexeme)
    {
        var set = Lexer().LexemesFromIdx(lexeme.Idx);

        var lexSpec = LexerSpec();
        for (var k = 0; k < set.Len; k++)
        {
            var spec = lexSpec.LexemeSpec(set.Get(k));
            if (spec.IsSkip) return ScanSkipLexeme(lexeme, spec.SkipRepetition);
        }

        var rowIdx = NumRows() - 1;
        var items = _rows[rowIdx];
        Scratch.EnsureItems(items.End + items.Len + 10);
        Scratch.NewRow(items.End);
        Scratch.PushLexemeIdx = lexeme.Idx;

        // This loop performs the scan inference rule (slide 21 of Kallmeyer 2018). It is an initialization inference
        // rule, performed "just in time" at the beginning of the creation of each row
        for (var i = items.Start; i < items.End; i++)
        {
            if (IsCancelled()) return false;
            var item = Scratch.Items[i];
            var sym = Grammar.SymDataDot(item.RhsPtr);
            if (sym.Lexeme is { } idx && set.Contains(idx)) Scratch.JustAddIdx(item.AdvanceDot(), i);
        }

        // Perform the other inference rules on this Earley set.
        return PushRow(NumRows(), lexeme);
    }

    private (string, byte[]) MkCapture(string varName, ReadOnlySpan<byte> bytes) =>
        (varName, TokEnv.TokTrie.DecodeRawToDecode(bytes));

    private void ProcessOneCapture(CSymIdx lhs, int currIdx, Lexeme lexeme, bool isLexeme, int captureStart)
    {
        var symData = Grammar.SymData(lhs);

        if (symData.Props.StopCaptureName is { } stopName) Captures.Push(MkCapture(stopName, lexeme.HiddenBytes));

        if (symData.Props.CaptureName is { } varName)
        {
            var bytes = new List<byte>();
            if (captureStart < currIdx)
            {
                for (var k = captureStart; k < currIdx; k++) bytes.AddRange(_rowInfos[k].Lexeme.UpperVisibleBytes(isLexeme));
            }
            if (isLexeme || captureStart < currIdx) bytes.AddRange(lexeme.UpperVisibleBytes(isLexeme));
            Captures.Push(MkCapture(varName, System.Runtime.InteropServices.CollectionsMarshal.AsSpan(bytes)));
        }
    }

    private void ProcessCaptures(Item item, int currIdx, Lexeme lexeme, bool forLexeme)
    {
        var rule = item.RhsPtr;
        var forFullRule = Grammar.SymIdxDot(rule) == CSymIdx.NULL;

        if (forFullRule)
        {
            var lhs = Grammar.SymIdxLhs(rule);
            ProcessOneCapture(lhs, currIdx, lexeme, false, item.StartPos);
        }

        if (forLexeme)
        {
            var prevItem = item.RewindDot();
            var lexIdx = Grammar.SymIdxDot(prevItem.RhsPtr);
            if (lexIdx == CSymIdx.NULL) throw new InvalidOperationException("assertion failed: lex_idx != CSymIdx::NULL");
            ProcessOneCapture(lexIdx, currIdx, lexeme, true, currIdx);
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private void ProcessAgenda(int currIdx, Lexeme lexeme)
    {
        var agendaPtr = Scratch.RowStart;

        Scratch.PushAllowedLexemes.Clear();
        Scratch.PushAllowedGrammarIds.SetAll(false);

        // initial push - no lexemes scanned yet; otherwise items[row_start..lexemes_end] are all lexemes
        var lexemesEnd = Scratch.RowStart == 0 ? 0 : Scratch.RowEnd;

        // Agenda retrieval is a simplification of Kallmeyer 2018. There is no separate data structure for the agenda
        // -- the Earley table is used, so that adding to the Earley table (aka chart) also adds an item to the
        // agenda. No duplicate agenda items are added. Agenda items are never removed -- instead 'agenda_ptr' is
        // advanced through the combined agenda/chart. Only one pass is made.
        var grammar = Grammar;
        var scratch = Scratch;
        while (agendaPtr < scratch.RowEnd)
        {
            if (IsCancelled()) return;
            var itemIdx = agendaPtr;
            var item = scratch.Items[agendaPtr];
            agendaPtr++;

            var dotPtr = item.RhsPtr;
            var afterDot = grammar.SymIdxDot(dotPtr);

            if (scratch.Definitive)
            {
                var isLexeme = agendaPtr <= lexemesEnd;
                if (isLexeme || afterDot == CSymIdx.NULL) ProcessCaptures(item, currIdx, lexeme, isLexeme);
            }

            // If 'rule' is a complete Earley item ...
            if (afterDot == CSymIdx.NULL)
            {
                var lhs = grammar.SymIdxLhs(dotPtr);
                if (item.StartPos < currIdx)
                {
                    // if item.start_pos() == curr_idx, then we handled it below in the nullable check

                    // The main completion inference rule (slide 21 in Kallmeyer 2018)
                    var srow = _rows[item.StartPos];
                    for (var i = srow.Start; i < srow.End; i++)
                    {
                        if (IsCancelled()) return;
                        var item2 = scratch.Items[i];
                        if (grammar.SymIdxDot(item2.RhsPtr) == lhs) scratch.AddUnique(item2.AdvanceDot(), i);
                        if (CancellationCheckpoints.Enabled) CancellationCheckpoints.Checkpoint("agenda");
                    }
                }
            }
            else
            {
                // ... if 'rule' is an incompletion
                var symData = grammar.SymData(afterDot);
                if (symData.Lexeme is { } lx)
                {
                    scratch.PushAllowedGrammarIds.Set(symData.Props.GrammarId.AsUsize, true);
                    scratch.PushAllowedLexemes.Add(lx);
                }

                var condNullable = false;

                if (symData.GenGrammar != null)
                {
                    var node = MkGrammarStackNode(symData, currIdx);
                    scratch.AddUnique(node.StartItem, itemIdx);
                    node.StartItemIdx = scratch.FindItem(node.StartItem);
                    scratch.PushGrammarStack(node);
                }
                else
                {
                    // The top-down, or prediction, inference rule. (slide 20 in Kallmeyer 2018)
                    if (scratch.Parametric)
                    {
                        var paramHere = scratch.ItemArgs[itemIdx];
                        // param_dot is now parameter for sym_data (which is symbol at dot)
                        var paramDot = grammar.ParamValueDot(dotPtr).Eval(paramHere);

                        if (symData.CondNullable.Count != 0 && symData.CondNullable.Any(c => c.Eval(paramDot))) condNullable = true;

                        for (var ri = 0; ri < symData.Rules.Count; ri++)
                        {
                            if (IsCancelled()) return;
                            if (!symData.RulesCond[ri].Eval(paramDot)) continue; // skip this rule
                            var innerRule = symData.Rules[ri];
                            scratch.AddUniqueArg(new Item(innerRule, currIdx), paramDot);
                        }
                    }
                    else
                    {
                        var rules = symData.Rules;
                        for (var ri = 0; ri < rules.Count; ri++)
                        {
                            if (IsCancelled()) return;
                            scratch.AddUnique(new Item(rules[ri], currIdx), itemIdx);
                            if (CancellationCheckpoints.Enabled) CancellationCheckpoints.Checkpoint("agenda");
                        }
                    }
                }

                // The completion inference rule for nullable symbols (slide 20 in Kallmeyer 2018).
                if (symData.IsNullable || condNullable)
                {
                    scratch.AddUnique(item.AdvanceDot(), itemIdx);
                    if (scratch.Definitive && symData.Props.CaptureName is { } varName)
                    {
                        // nullable capture
                        Captures.Push((varName, []));
                    }
                }
            }
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private bool JustPushRow(LexemeClass grammarId, StateID? lexStart0, bool allowSkip)
    {
        if (IsCancelled()) return false;
        var rowLen = Scratch.RowLen;

        Stats.Rows++;

        if (rowLen == 0) return false;

        Stats.AllItems += rowLen;

        StateID lexStart;
        if (lexStart0 is { } l)
        {
            lexStart = l;
        }
        else
        {
            // accept a SKIP lexeme, if the grammar didn't finish
            LexemeClass? skipGrammarId = null;
            if (allowSkip)
            {
                if (Scratch.PushAllowedGrammarIds.Get(grammarId.AsUsize))
                {
                    skipGrammarId = grammarId;
                }
                else
                {
                    // A nested grammar may have completed on this lexeme. Find the nearest parent grammar that can
                    // accept the next lexeme.
                    var ptr = Scratch.PushGrmTop;
                    while (ptr.AsUsize > 0)
                    {
                        var top = Scratch.GrammarStack[ptr.AsUsize];
                        ptr = top.BackPtr;
                        var parentId = Scratch.GrammarStack[ptr.AsUsize].GrammarId;
                        if (Scratch.PushAllowedGrammarIds.Get(parentId.AsUsize))
                        {
                            skipGrammarId = parentId;
                            break;
                        }
                    }
                }
            }

            if (skipGrammarId is { } sg)
            {
                var skip = LexerSpec().SkipId(sg);
                Scratch.PushAllowedLexemes.Add(skip);
            }

            lexStart = Lexer().StartState(Scratch.PushAllowedLexemes);
        }

        // Add the working row to the parser state
        var idx = NumRows();

        var row = Scratch.WorkRow(lexStart);
        // If the physical 'rows' Vec is full, we push a new row; otherwise we put the new row at the end of the
        // virtual stack as tracked by the lexer.
        if (_rows.Count == 0 || _rows.Count == idx) _rows.Push(row);
        else _rows[idx] = row;
        _rowsValidEnd = idx + 1;

        if (Scratch.Definitive)
        {
            // Clear all row info data after the working row.
            if (_rowInfos.Count > idx) _rowInfos.Truncate(idx);

            // Typically, the current byte was not yet pushed, yet it's part of the previous lexeme. This is not true
            // for the first row (which is checked here), or when there is a transition byte (which is corrected in
            // lexer_state_for_added_row())
            var startByteIdx = Bytes.Count;
            if (startByteIdx > 0) startByteIdx++;

            _rowInfos.Push(new RowInfo
            {
                Lexeme = Lexeme.Bogus(),
                TokenIdxStart = TokenIdx,
                TokenIdxStop = TokenIdx,
                StartByteIdx = startByteIdx,
            });
        }

        return true;
    }

    private void ProcessMaxTokens(GrammarStackPtr ptr, Lexeme lexeme)
    {
        var currIdx = NumRows();
        var top = Scratch.GrammarStack[ptr.AsUsize];
        Scratch.PushGrmTop = top.BackPtr;
        var item = top.StartItem.AdvanceDot();
        // remove everything from the current row
        Scratch.RowEnd = Scratch.RowStart;
        Scratch.JustAddIdx(item, top.StartItemIdx);
        ProcessAgenda(currIdx, lexeme);
    }

    // push_row() does the agenda processing. There is an agenda for each Earley set (aka row).
    // Returns false if an empty Earley set is added (and therefore the parse is exhausted); and true otherwise.
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private bool PushRow(int currIdx, Lexeme lexeme)
    {
        var (grammarId, maxTokenPtr) = MaybePopGrammarStack(lexeme.Idx);

        ProcessAgenda(currIdx, lexeme);
        if (IsCancelled()) return false;

        if (maxTokenPtr is { } ptr)
        {
            if (currIdx != NumRows()) throw new InvalidOperationException("max_tokens on first row");
            ProcessMaxTokens(ptr, lexeme);
        }

        return JustPushRow(grammarId, null, true);
    }

    private GrammarStackNode MkGrammarStackNode(CSymbol symData, int currIdx)
    {
        // there should be only one rule
        if (symData.Rules.Count != 1) throw new InvalidOperationException("assertion failed: sym_data.rules.len() == 1");
        var startItem = new Item(symData.Rules[0], currIdx);
        // with one symbol
        if (Grammar.SymIdxDot(startItem.AdvanceDot().RhsPtr) != CSymIdx.NULL)
            throw new InvalidOperationException("assertion failed: rule with one symbol");
        var nestedSym = Grammar.SymDataDot(startItem.RhsPtr);
        var tokenHorizon = symData.Props.MaxTokens >= int.MaxValue - TokenIdx ? long.MaxValue : (long)symData.Props.MaxTokens + TokenIdx;
        return new GrammarStackNode
        {
            BackPtr = Scratch.PushGrmTop,
            TokenHorizon = unchecked((uint)tokenHorizon),
            GrammarId = nestedSym.Props.GrammarId,
            StartItem = startItem,
            StartItemIdx = int.MaxValue,
        };
    }

    // when this is called, the current row has only rules with lx at the dot
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private (LexemeClass, GrammarStackPtr?) MaybePopGrammarStack(MatchingLexemesIdx lx)
    {
        var set = Lexer().LexemesFromIdx(lx);
        var lexSpec = LexerSpec();
        GrammarStackPtr? maxTokenPtr = null;

        var grmStackTop = _rows.Count != 0 ? _rows[NumRows() - 1].GrammarStackPtr : GrammarStackPtr.New(0);

        while (grmStackTop.AsUsize > 0)
        {
            var grmTop = Scratch.GrammarStack[grmStackTop.AsUsize];
            if (SetHasClass(set, lexSpec, grmTop.GrammarId))
            {
                // token_idx is one behind
                if (grmTop.TokenHorizon <= (uint)TokenIdx)
                {
                    // mark that we need to do the max_token processing and where to pop the stack. We only pop one
                    // grammar off the stack. If more grammars have the same token horizon, they will get popped in
                    // the next step - we might overrun a bit.
                    maxTokenPtr = grmStackTop;
                }
                break;
            }
            grmStackTop = grmTop.BackPtr;
        }

        if (grmStackTop.AsUsize == 0 && !SetHasClass(set, lexSpec, LexemeClass.ROOT))
            throw new InvalidOperationException("grammar stack empty for non-root grammar");

        Scratch.PushGrmTop = grmStackTop;

        var topId = Scratch.GrammarStack[grmStackTop.AsUsize].GrammarId;
        return (topId, maxTokenPtr);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static bool SetHasClass(MatchingLexemes set, LexerSpec lexSpec, LexemeClass cls)
    {
        for (var i = 0; i < set.Len; i++)
        {
            if (lexSpec.LexemeSpec(set.Get(i)).Class == cls) return true;
        }
        return false;
    }

    // curr_row_bytes() looks in the lexer stack, and returns the bytes for the current row.
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private byte[] CurrRowBytes()
    {
        var rowIdx = NumRows() - 1;
        var n = 0;
        var i = _lexerStack.Count - 1;
        for (; i >= 0; i--)
        {
            ref var back = ref _lexerStack[i];
            if ((int)back.RowIdx != rowIdx) break;
            if (back.HasByte) n++;
        }
        var bytes = new byte[n];
        var w = 0;
        for (var j = i + 1; j < _lexerStack.Count; j++)
        {
            ref var back = ref _lexerStack[j];
            if (back.HasByte) bytes[w++] = back.Byte;
        }
        return bytes;
    }

    private LexerSpec LexerSpec() => Grammar.LexerSpec;

    private string AllowedLexemesDbg(StateID lexState) => LexerSpec().DbgLexemeSet(Lexer().PossibleLexemes(lexState));

    // mk_lexeme() converts a pre-lexeme for the current row into a lexeme (ie., it determines the bytes that go into
    // the lexeme), and returns it.
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private Lexeme MkLexeme(byte? b, PreLexeme preLexeme)
    {
        var bytes = CurrRowBytes();
        if (b is { } bb)
        {
            Array.Resize(ref bytes, bytes.Length + 1);
            bytes[^1] = bb;
        }
        var (hidden, isSuffix) = Lexer().LexemeProps(preLexeme.Idx);
        return new Lexeme(preLexeme.Idx, bytes, hidden, isSuffix);
    }

    private bool HasForcedBytes(LexemeSet allowedLexemes, ReadOnlySpan<byte> bytes)
    {
        // note that this is also used when computing token mask
        if (allowedLexemes.IsEmpty) return false;
        var matchedSomething = false;
        foreach (var lexemeIdx in allowedLexemes.Vob)
        {
            var lexSpec = LexerSpec().Lexemes[(int)lexemeIdx];
            if (lexSpec.IsSkip && lexSpec.Rx is RegexAst.NoMatch) continue;
            if (!LexerSpec().HasForcedBytes(lexSpec, bytes)) return false;
            matchedSomething = true;
        }
        return matchedSomething;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private LexerState LexerStateForAddedRow(Lexeme lexeme, byte? transitionByte)
    {
        // note, that while self.rows[] is updated, the lexer stack is not so the last added row is at
        // self.num_rows(), and not self.num_rows() - 1
        var addedRow = NumRows();
        var addedRowStartState = _rows[addedRow].LexerStartState;

        var noHidden = new LexerState
        {
            RowIdx = (uint)addedRow,
            LexerStateId = Lexer().TransitionStartState(addedRowStartState, transitionByte, Cancellation),
            HasByte = transitionByte.HasValue,
            Byte = transitionByte ?? 0,
        };

        if (Scratch.Definitive)
        {
            // save lexeme at the last row, before we mess with the stack
            _rowInfos[addedRow - 1].Lexeme = lexeme;
            // if there is a transition byte it means it goes to the next lexeme, and thus we were overeager assigning
            // start_byte_idx, so we need to correct it
            if (transitionByte.HasValue)
            {
                var newStart = Math.Max(0, _rowInfos[addedRow - 1].StartByteIdx - 1);
                _rowInfos[addedRow].StartByteIdx -= newStart;
            }
        }
        return noHidden;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private bool HandleHiddenBytes(LexerState noHidden, byte? lexemeByte, PreLexeme preLexeme)
    {
        var addedRowStartState = _rows[NumRows()].LexerStartState;

        // make sure we have a real lexeme
        var lexeme = MkLexeme(lexemeByte, preLexeme);
        var hiddenBytes = lexeme.HiddenBytes;
        var traceHere = Scratch.LogEnabled();

        if (HasForcedBytes(Lexer().PossibleLexemes(addedRowStartState), hiddenBytes))
        {
            var lexerState = addedRowStartState;
            // if the bytes are forced, we just advance the lexer by replacing the top lexer states
            var restoreFrom = _lexerStack.Count - (hiddenBytes.Length - 1);
            var removedStates = _lexerStack.AsSpan(restoreFrom, _lexerStack.Count - restoreFrom).ToArray();
            _lexerStack.Truncate(restoreFrom);
            for (var idx = 0; idx < hiddenBytes.Length; idx++)
            {
                var b = hiddenBytes[idx];
                var result = Lexer().Advance(lexerState, b, traceHere, Cancellation);
                if (CancellationCheckpoints.Enabled) CancellationCheckpoints.Checkpoint("hidden");
                if (IsCancelled())
                {
                    _lexerStack.Truncate(restoreFrom);
                    _lexerStack.AddRange(removedStates);
                    if (Scratch.Definitive) _rowInfos.Truncate((int)noHidden.RowIdx);
                    return false;
                }
                switch (result.Kind)
                {
                    case LexerResultKind.State:
                        lexerState = result.State;
                        break;
                    case LexerResultKind.SpecialToken:
                        throw new InvalidOperationException("hidden byte resulted in special token");
                    case LexerResultKind.Error:
                        throw new InvalidOperationException($"hidden byte failed; {RustFmt.DebugBytes(hiddenBytes)}");
                    default:
                    {
                        var secondLexeme = result.Lexeme;
                        if (idx != hiddenBytes.Length - 1) throw new InvalidOperationException("lexeme in the middle of hidden bytes");

                        // save current state, we'll need to pop it later
                        _lexerStack.Push(new LexerState { RowIdx = noHidden.RowIdx, LexerStateId = lexerState });
                        if (CancellationCheckpoints.Enabled) CancellationCheckpoints.Checkpoint("hidden_recursive");
                        var r = AdvanceParser(secondLexeme);
                        if (r)
                        {
                            // here, advance_parser() has pushed a state; we replace our state with it
                            var newTop = _lexerStack.Pop();
                            _lexerStack.Last = newTop;
                            return true;
                        }
                        // otherwise, we just pop our state. This shouldn't happen though (the parser was allowing this
                        // lexeme and now it doesn't like it)
                        _lexerStack.Pop();
                        if (IsCancelled())
                        {
                            _lexerStack.Truncate(restoreFrom);
                            _lexerStack.AddRange(removedStates);
                            if (Scratch.Definitive) _rowInfos.Truncate((int)noHidden.RowIdx);
                        }
                        return false;
                    }
                }
                _lexerStack.Push(new LexerState { RowIdx = noHidden.RowIdx, LexerStateId = lexerState, HasByte = true, Byte = b });
            }
            if (Scratch.Definitive) AssertDefinitiveInner();
        }
        else
        {
            if (Scratch.Definitive)
            {
                // set it up for matching after backtrack
                _lexerStack.Push(new LexerState { RowIdx = noHidden.RowIdx, LexerStateId = addedRowStartState });
                AssertDefinitiveInner();
                _backtrackByteCount = hiddenBytes.Length;
            }
            else
            {
                // prevent any further matches in this branch
                _lexerStack.Push(new LexerState { RowIdx = noHidden.RowIdx, LexerStateId = Lexer().ADeadState() });
            }
        }
        return true;
    }

    /// <summary>
    /// Advance the parser with given 'pre_lexeme'. On return, the lexer_state will be the state *after* consuming
    /// 'pre_lexeme'. As a special case, a following single byte lexeme is also consumed.
    /// </summary>
    // The new lexer state will be an initial lexer states when the lexing is lazy. If the lexing was greedy, it will
    // be an initial lexer state advanced to the byte which produced the greedy lexeme.
    [MethodImpl(MethodImplOptions.NoInlining)]
    private bool AdvanceParser(PreLexeme preLexeme)
    {
        if (IsCancelled()) return false;
        if (Stats.AllItems > _maxAllItems) return false;

        // this byte will be applied to the next lexeme
        var transitionByte = preLexeme.ByteNextRow ? preLexeme.ByteOpt : null;
        // this is the last byte of the lexeme
        var lexemeByte = preLexeme.ByteNextRow ? null : preLexeme.ByteOpt;
        var lexemeIdx = preLexeme.Idx;

        var lexeme = Scratch.Definitive ? MkLexeme(lexemeByte, preLexeme) : Lexeme.JustIdx(lexemeIdx);

        bool scanRes;
        if (!Scratch.Definitive && NumRows() < _rowsValidEnd && _rows[NumRows()].LexemeIdx == lexemeIdx)
        {
            // re-use pushed row
            Stats.CachedRows++;
            scanRes = true;
        }
        else
        {
            // Process this lexeme with the parser
            scanRes = Scan(lexeme);
        }

        if (!scanRes) return false;

        var noHidden = LexerStateForAddedRow(lexeme, transitionByte);
        if (IsCancelled())
        {
            if (Scratch.Definitive) _rowInfos.Truncate((int)noHidden.RowIdx);
            return false;
        }

        var (hidden, isSuffix) = Lexer().LexemeProps(lexemeIdx);
        if (hidden > 0 && !isSuffix) return HandleHiddenBytes(noHidden, lexemeByte, preLexeme);

        if (preLexeme.ByteNextRow && noHidden.LexerStateId.IsDead)
        {
            // clean up row infos if needed
            if (Scratch.Definitive) _rowInfos.Truncate((int)noHidden.RowIdx);
            return false;
        }
        if (transitionByte is { } tb)
        {
            // At this point there may be a single-byte lexeme after the one we just recognized. For example, assuming
            // C language, in the token "foo(", once we recognize the "foo" lexeme, we immediately have a single byte
            // "(" lexeme. We deal with these here.
            if (Lexer().CheckForSingleByteLexeme(noHidden.LexerStateId, tb) is { } secondLexeme)
            {
                noHidden.HasByte = false;
                noHidden.Byte = 0;
                _lexerStack.Push(noHidden);

                // disallow recursion depth > 2
                if (!preLexeme.ByteNextRow) throw new InvalidOperationException("assertion failed: pre_lexeme.byte_next_row");
                if (secondLexeme.ByteNextRow) throw new InvalidOperationException("assertion failed: !second_lexeme.byte_next_row");

                var r = AdvanceParser(secondLexeme);
                if (r)
                {
                    var newTop = _lexerStack.Pop();
                    _lexerStack.Last = newTop;
                    return true;
                }
                _lexerStack.Pop();
                return false;
            }
        }
        _lexerStack.Push(noHidden);
        if (Scratch.Definitive) AssertDefinitiveInner();
        return true;
    }

    internal static string ItemToString(CGrammar g, Item item, ParamValue param)
    {
        var r = $"{g.RuleToString(item.RhsPtr, ParamCond.True)} @{item.StartPos}";
        if (!param.IsDefault) r += $" ::{param}";
        return r;
    }

    internal string RowInfosDbg() => string.Join("\n", Enumerable.Range(0, _rowInfos.Count).Select(i => _rowInfos[i].Dbg(Lexer())));
}

/// <summary>Walks the token trie through the parser (Rust <c>ParserRecognizer</c>).</summary>
public struct ParserRecognizer : IRecognizer
{
    internal readonly ParserState State;

    internal ParserRecognizer(ParserState state) => State = state;

    internal readonly bool IsCancelled() => State.IsCancelled();

    internal readonly bool CheckSubsume(StateID state, int idx, ulong budget) =>
        State.Lexer().CheckSubsume(state, idx, budget, State.Cancellation);

    public readonly Lexer Lexer() => State.Lexer();

    public readonly StateID LexerState() => State.TopLexerState;

    public readonly ParserStats StatsMut() => State.Stats;

    public readonly ParserMetrics MetricsMut() => State.Metrics;

    public readonly bool CancellationEnabled() => State.Cancellation != null;

    public readonly bool CancellationRequested() => State.IsCancelled();

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public readonly void PopBytes(int num) => State.PopLexerStates(num);

    // For this Earley parser, collapse does nothing -- it is a no-op ("commit" - can no longer backtrack past this
    // point; this parser ignores it).
    public readonly void Collapse() { }

    public readonly void TrieStarted(string dbgLbl) => State.TrieStartedInner(dbgLbl);

    public readonly void TrieFinished() => State.TrieFinishedInner();

    public readonly string? GetError() => null;

    // try_push_byte() is the "speculative" version of try_push_byte_definitive(). It attempts to advance the lexer
    // and parser one byte.
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public readonly bool TryPushByte(byte b)
    {
        var state = State;
        var curr = state.CurrLexerState();
        var res = state.Lexer().Advance(curr.LexerStateId, b, false, state.Cancellation);
        var r = state.AdvanceLexerOrParser(res, curr);
        if (CancellationCheckpoints.Enabled) CancellationCheckpoints.Checkpoint("trie");
        return r;
    }

    public readonly void SaveStats(int nodesWalked) => State.Stats.TrieNodesWalked += nodesWalked;
}

public sealed class Parser
{
    private SharedState _shared;
    private ParserState _state;

    private Parser(SharedState shared, ParserState state)
    {
        _shared = shared;
        _state = state;
    }

    public Parser Clone()
    {
        var state = _state.Clone();
        state.Cancellation = state.Cancellation?.Snapshot();
        return new Parser(_shared, state);
    }

    internal void SetCancellationHandle(CancellationHandle handle) => _state.Cancellation = handle;

    internal CancellationHandle EnableCancellation()
    {
        if (_state.Cancellation is { } h) return h;
        var handle = new CancellationHandle();
        _state.Cancellation = handle;
        return handle;
    }

    internal CancellationHandle? CancellationHandle => _state.Cancellation;

    internal void CheckCancelled() => _state.CheckCancelled();

    public Parser(ITokenizerEnv tokEnv, CGrammar grammar, ParserLimits limits, ParserPerfCounters perfCounters)
    {
        var (state, lexer) = ParserState.New(tokEnv, grammar, limits, perfCounters);
        _shared = new SharedState { LexerOpt = lexer };
        _state = state;
    }

    /// <summary>
    /// A top-level method in this file. It is called by compute_mask_inner() in TokenParser in tokenparser.rs.
    /// </summary>
    public SimpleVob ComputeBias(IBiasComputer computer, ReadOnlySpan<byte> start)
    {
        lock (_shared)
        {
            _state.SharedLexer = _shared.LexerOpt;
            try
            {
                return _state.ComputeBias(computer, start);
            }
            finally
            {
                _state.SharedLexer = null;
            }
        }
    }

    public IReadOnlyList<(string Name, byte[] Bytes)> Captures => _state.Captures.CaptureList;

    public byte[]? GetCapture(string name) => _state.Captures.CaptureMap.TryGetValue(name, out var v) ? v : null;

    public ParserStats Stats => _state.Stats;

    public ParserPerfCounters PerfCounters => _state.PerfCounters;

    public ParserMetrics MetricsMut() => _state.Metrics;

    // The "hidden" feature must be supported for historical reasons. It is used for 'gen(stop="foo')'. The result of
    // this 'gen' must not include 'foo', even though the LLM generated 'foo'. The bytes in 'foo' are therefore said to
    // be "hidden".
    public int HiddenStart()
    {
        lock (_shared) return _state.HiddenStart(_shared.LexerOpt!);
    }

    public LexerStats LexerStats()
    {
        lock (_shared) return _shared.LexerOpt!.Dfa.Stats();
    }

    public ParserError? GetError()
    {
        if (_state.IsCancelled()) return new ParserError(ParserErrorKind.Cancelled);
        lock (_shared)
        {
            if (_shared.LexerOpt!.Dfa.GetError() is { } e) return new ParserError(ParserErrorKind.LexerError, e);
        }
        if (_state.ParserError is { } pe) return new ParserError(ParserErrorKind.ParserError, pe);
        return null;
    }

    public T WithRecognizer<T>(RecognizerFunc<T> f)
    {
        return WithShared(state =>
        {
            var rec = new ParserRecognizer(state);
            return f(ref rec);
        });
    }

    public delegate T RecognizerFunc<T>(ref ParserRecognizer rec);

    public List<byte> GetBytes() => _state.GetBytes();

    public ReadOnlySpan<byte> ForceBytes()
    {
        if (!_state.NeedsForceBytes()) return CurrentlyForcedBytes();
        var t0 = Stopwatch.GetTimestamp();
        var prevLen = CurrentlyForcedBytes().Length;
        WithShared(state =>
        {
            state.ForceBytes();
            return 0;
        });
        var r = CurrentlyForcedBytes();
        if (r.Length > prevLen) _state.PerfCounters.ForceBytes.RecordSince(t0);
        else _state.PerfCounters.ForceBytesEmpty.RecordSince(t0);
        return r;
    }

    public bool ScanEos() => WithShared(state => state.ScanEos());

    public List<string> GrammarWarnings() => _state.Grammar.LexerSpec.RenderWarnings();

    internal void ApplyForced(int byteIdx) => _state.ByteToTokenIdx.Resize(byteIdx, 0);

    internal void AdditionalBacktrack(int nBytes)
    {
        // we can be sometimes asked to backtrack more than we have in case the prompt was token-healed; see
        // https://github.com/guidance-ai/guidance/issues/1131
        var newLen = Math.Max(0, _state.ByteToTokenIdx.Count - nBytes);
        _state.ByteToTokenIdx.Truncate(newLen);
    }

    public int ApplyToken(ReadOnlySpan<byte> tokBytes, uint tokId)
    {
        var bytes = tokBytes.ToArray();
        try
        {
            return WithShared(state => state.ApplyToken(bytes, tokId));
        }
        finally
        {
            _state.TokenIdx++;
        }
    }

    private T WithShared<T>(Func<ParserState, T> f)
    {
        lock (_shared)
        {
            _state.SharedLexer = _shared.LexerOpt;
            try
            {
                return f(_state);
            }
            finally
            {
                _state.SharedLexer = null;
            }
        }
    }

    public void Rollback(int nBytes)
    {
        _state.Grammar.LexerSpec.CheckRollback();
        WithShared(state =>
        {
            state.Rollback(nBytes);
            return 0;
        });
    }

    /// <summary>Returns how many tokens can be applied.</summary>
    public int ValidateTokens(ReadOnlySpan<uint> tokens)
    {
        var arr = tokens.ToArray();
        return WithShared(state => state.ValidateTokens(arr));
    }

    public bool IsAccepting() => WithShared(state => state.IsAccepting());

    public ReadOnlySpan<byte> CurrentlyForcedBytes() =>
        System.Runtime.InteropServices.CollectionsMarshal.AsSpan(_state.Bytes)[_state.ByteToTokenIdx.Count..];

    public bool HasPendingLexemeBytes() => _state.HasPendingLexemeBytes();

    public CGrammar Grammar => _state.Grammar;

    public bool CanAdvance() => _state.CanAdvance();

    public float? Temperature() => _state.Temperature();

    public Parser DeepClone()
    {
        var copy = Clone();
        lock (_shared) copy._shared = _shared.Clone();
        return copy;
    }

    /// <summary>test_trigger_lexer_error: panics ("synthetic error") while the shared lexer is borrowed.</summary>
    public void TestTriggerLexerError() => WithShared<int>(_ => throw new InvalidOperationException("synthetic error"));

    public void InvalidateBiasCache() => _state.InvalidateBiasCache();

    internal int TokenIdx => _state.TokenIdx;
}
