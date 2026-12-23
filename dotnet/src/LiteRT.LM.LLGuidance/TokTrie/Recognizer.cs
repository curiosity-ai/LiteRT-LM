// Port of toktrie-1.9.1/src/toktree.rs (trait Recognizer, AnythingGoes, FixedRecognizer) and
// toktrie-1.9.1/src/recognizer.rs (FunctionalRecognizer, StackRecognizer, recognizer::AnythingGoes).

using System.Runtime.CompilerServices;

namespace LiteRT.LM.LLGuidance.TokTrie;

/// <summary>
/// Byte-level constraint interface used for trie-based token filtering (Rust trait <c>Recognizer</c>).
/// </summary>
/// <remarks>
/// Port note: Rust provides default bodies for <c>cancellation_enabled</c>, <c>cancellation_requested</c>,
/// <c>trie_started</c>, <c>get_error</c>, <c>save_stats</c> and <c>byte_allowed</c>. C# default interface methods
/// would box struct implementations (losing their mutations), so every member is abstract here (implement the
/// defaults as <c>false</c> / no-op / <c>null</c>) and <c>byte_allowed</c> is the static
/// <see cref="RecognizerExt.ByteAllowed{TRec}"/>. The trie walks are generic over the recognizer type
/// (<c>where TRec : IRecognizer</c>, passed by <c>ref</c>), so a struct recognizer gets a specialized, devirtualized
/// walk like Rust's monomorphized <c>impl Recognizer</c>.
/// </remarks>
public interface IRecognizer
{
    /// <summary>Opt in to bounded cancellation checks. Keep this stable for one traversal. (Rust default: false.)</summary>
    bool CancellationEnabled();

    /// <summary>Report a cancellation request during traversal. (Rust default: false.)</summary>
    bool CancellationRequested();

    /// <summary>for _ in 0..num { stack.pop() }</summary>
    void PopBytes(int num);

    /// <summary>X = stack.top(); stack.empty(); stack.push(X)</summary>
    void Collapse();

    /// <summary>Called when trie iteration ends, including after cancellation interrupts traversal.</summary>
    void TrieFinished();

    /// <summary>Called when iteration over the trie is started. (Rust default: no-op.)</summary>
    void TrieStarted(string dbgLbl);

    /// <summary>Combines push_byte and byte_allowed: push the byte if the top state transitions via it.</summary>
    bool TryPushByte(byte b);

    /// <summary>Errors to be reported to the user, if any. (Rust default: None.)</summary>
    string? GetError();

    /// <summary>(Rust default: no-op.)</summary>
    void SaveStats(int nodesWalked);
}

public static class RecognizerExt
{
    /// <summary>Port of the default <c>Recognizer::byte_allowed</c>: check if stack.top() transitions via byte.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static bool ByteAllowed<TRec>(ref TRec r, byte b) where TRec : IRecognizer
    {
        if (r.TryPushByte(b))
        {
            r.PopBytes(1);
            return true;
        }
        return false;
    }
}

/// <summary>Port of <c>toktrie::AnythingGoes</c> (toktree.rs): a <see cref="IRecognizer"/> accepting every byte.</summary>
public struct AnythingGoes : IRecognizer
{
    public readonly bool CancellationEnabled() => false;
    public readonly bool CancellationRequested() => false;
    public readonly void Collapse() { }
    public readonly void TrieFinished() { }
    public readonly void TrieStarted(string dbgLbl) { }
    public readonly void PopBytes(int num) { }
    public readonly bool TryPushByte(byte b) => true;
    public readonly string? GetError() => null;
    public readonly void SaveStats(int nodesWalked) { }
}

/// <summary>Port of the private <c>FixedRecognizer</c> (toktree.rs): accepts exactly the prefixes of a byte string.</summary>
internal struct FixedRecognizer : IRecognizer
{
    private readonly byte[] _bytes;
    private int _bytesPtr;

    public FixedRecognizer(ReadOnlySpan<byte> bytes)
    {
        _bytes = bytes.ToArray();
        _bytesPtr = 0;
    }

    public readonly bool CancellationEnabled() => false;
    public readonly bool CancellationRequested() => false;
    public readonly void Collapse() { }
    public readonly void TrieFinished() { }
    public readonly void TrieStarted(string dbgLbl) { }
    public readonly string? GetError() => null;
    public readonly void SaveStats(int nodesWalked) { }

    public void PopBytes(int num) => _bytesPtr -= num;

    public bool TryPushByte(byte b)
    {
        if (_bytesPtr < _bytes.Length && _bytes[_bytesPtr] == b)
        {
            _bytesPtr++;
            return true;
        }
        return false;
    }
}

/// <summary>
/// A pure state-transition recognizer (Rust trait <c>FunctionalRecognizer&lt;S: Copy&gt;</c>): all state lives in
/// <typeparamref name="TState"/>. Wrap it in a <see cref="StackRecognizer{TState, TRec}"/> to drive trie walks.
/// </summary>
public interface IFunctionalRecognizer<TState> where TState : struct
{
    /// <summary>The initial state, before any bytes have been processed.</summary>
    TState Initial();

    /// <summary>Extend the recognizer with the given byte if allowed (false = reject).</summary>
    bool TryAppend(TState state, byte b, out TState next);

    /// <summary>A diagnostic message for the given state. (Rust default: None.)</summary>
    string? GetError(TState state);
}

/// <summary>
/// Port of <c>StackRecognizer</c>: a stack-based adapter that wraps a functional recognizer and implements
/// <see cref="IRecognizer"/>. The stack is pre-allocated to <see cref="STACK_CAPACITY"/> entries and does not grow.
/// </summary>
/// <remarks>Port note: a mutable struct (like the Rust struct); keep it in a variable and pass it by <c>ref</c>.</remarks>
public struct StackRecognizer<TState, TRec> : IRecognizer
    where TState : struct
    where TRec : IFunctionalRecognizer<TState>
{
    /// <summary>Number of state entries pre-allocated for the stack.</summary>
    public const int STACK_CAPACITY = 300;

    private TRec _rec;
    private readonly TState[] _stack;
    private int _stackPtr;

    private StackRecognizer(TRec rec)
    {
        _rec = rec;
        _stack = new TState[STACK_CAPACITY];
        Array.Fill(_stack, rec.Initial());
        _stackPtr = 0;
    }

    /// <summary>Creates a new <c>StackRecognizer</c> with the stack holding the initial state.</summary>
    public static StackRecognizer<TState, TRec> From(TRec rec) => new(rec);

    /// <summary>Resets the stack to contain only the initial state.</summary>
    public void Reset()
    {
        _stackPtr = 0;
        _stack[0] = _rec.Initial();
    }

    public readonly TRec Recognizer() => _rec;

    /// <summary>Port note: Rust's recognizer_mut() returns &amp;mut R; a struct cannot return a ref to itself, so the
    /// C# port offers a setter instead.</summary>
    public void SetRecognizer(TRec rec) => _rec = rec;

    public readonly bool CancellationEnabled() => false;
    public readonly bool CancellationRequested() => false;
    public readonly void TrieStarted(string dbgLbl) { }
    public readonly void SaveStats(int nodesWalked) { }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public void PopBytes(int num) => _stackPtr -= num;

    public void TrieFinished() => _stackPtr = 0;

    public void Collapse()
    {
        _stack[0] = _stack[_stackPtr];
        _stackPtr = 0;
    }

    public readonly string? GetError() => _rec.GetError(_stack[_stackPtr]);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public bool TryPushByte(byte b)
    {
        if (_rec.TryAppend(_stack[_stackPtr], b, out var state))
        {
            _stackPtr++;
            _stack[_stackPtr] = state;
            return true;
        }
        return false;
    }

    public override readonly string ToString() => $"StackRecognizer {{ top: {_stack[_stackPtr]} }}";
}

/// <summary>Port of <c>toktrie::recognizer::AnythingGoes</c>: a functional recognizer accepting every byte.</summary>
public struct FunctionalAnythingGoes : IFunctionalRecognizer<FunctionalAnythingGoes.Unit>
{
    /// <summary>The Rust unit state <c>()</c>.</summary>
    public readonly struct Unit
    {
        public override string ToString() => "()";
    }

    public readonly Unit Initial() => default;

    public readonly bool TryAppend(Unit state, byte b, out Unit next)
    {
        next = state;
        return true;
    }

    public readonly string? GetError(Unit state) => null;
}
