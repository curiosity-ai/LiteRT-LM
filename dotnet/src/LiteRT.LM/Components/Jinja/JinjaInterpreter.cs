// Evaluation of minijinja 3.1.0 templates (src/vm/mod.rs, vm/context.rs, vm/state.rs, vm/macro_object.rs,
// compiler/codegen.rs semantics) with UndefinedBehavior::Lenient and no auto escaping (PromptTemplate renders a
// template named "template", which has no auto-escape extension).
//
// Port note: minijinja compiles the AST to bytecode and runs a stack VM; the port walks the AST directly, following the
// order in which the compiled instructions evaluate operands, look up names and store locals. Fuel / recursion limits
// are replaced by a fixed recursion limit.
using System.Text;

namespace LiteRT.LM.Components.Jinja;

internal sealed class JinjaFrame
{
    public readonly Dictionary<string, JinjaValue> Locals = new(StringComparer.Ordinal);
    public JinjaValue? Ctx;
    public JinjaLoop? Loop;
}

/// <summary>The environment: filters, tests and globals (Environment in environment.rs).</summary>
internal sealed class JinjaEnvironment
{
    public readonly Dictionary<string, JinjaFunction> Filters = new(StringComparer.Ordinal);
    public readonly Dictionary<string, JinjaFunction> Tests = new(StringComparer.Ordinal);
    public readonly Dictionary<string, JinjaValue> Globals = new(StringComparer.Ordinal);
    public Func<JinjaState, JinjaValue, string, List<JinjaValue>, JinjaValue>? UnknownMethodCallback;
    public JinjaSyntax Syntax = new();

    public JinjaEnvironment() => JinjaBuiltins.Register(this);
}

/// <summary>Render state (State in vm/state.rs): the environment and the frame stack.</summary>
internal sealed class JinjaState
{
    public JinjaEnvironment Env { get; }
    public List<JinjaFrame> Frames;
    public int Depth;

    public JinjaState(JinjaEnvironment env, List<JinjaFrame> frames)
    {
        Env = env;
        Frames = frames;
    }

    /// <summary>Context::load.</summary>
    public JinjaValue? Lookup(string name)
    {
        for (int i = Frames.Count - 1; i >= 0; i--)
        {
            var f = Frames[i];
            if (f.Locals.TryGetValue(name, out var v)) return v;
            if (f.Loop is not null && name == "loop") return JinjaValue.FromLoop(f.Loop);
            if (f.Ctx is not null && f.Ctx.GetAttrFast(name) is JinjaValue cv) return cv;
        }
        return Env.Globals.TryGetValue(name, out var g) ? g : null;
    }

    public void Store(string name, JinjaValue value) => Frames[^1].Locals[name] = value;
}

internal static class JinjaInterpreter
{
    private const int MaxRecursion = 500;

    public static string Render(JinjaEnvironment env, TemplateStmt template, JinjaValue context)
    {
        var root = new JinjaFrame { Ctx = context };
        var state = new JinjaState(env, [root]);
        var sb = new StringBuilder();
        // Template-level macros are visible before their definition point (minijinja hoists nothing; matching that,
        // they are defined in statement order like any other assignment).
        ExecBlock(state, template.Children, sb);
        return sb.ToString();
    }

    private static void ExecBlock(JinjaState state, List<Stmt> stmts, StringBuilder output)
    {
        foreach (var s in stmts) Exec(state, s, output);
    }

    private static void Exec(JinjaState state, Stmt stmt, StringBuilder output)
    {
        switch (stmt)
        {
            case EmitRawStmt raw:
                output.Append(raw.Raw);
                break;
            case EmitExprStmt emit:
                output.Append(Eval(state, emit.Expr).Display());
                break;
            case ForLoopStmt loop:
                ExecFor(state, loop, output);
                break;
            case IfCondStmt cond:
                ExecBlock(state, Eval(state, cond.Expr).IsTrue ? cond.TrueBody : cond.FalseBody, output);
                break;
            case WithBlockStmt with:
                state.Frames.Add(new JinjaFrame());
                try
                {
                    foreach (var (target, expr) in with.Assignments) Assign(state, target, Eval(state, expr));
                    ExecBlock(state, with.Body, output);
                }
                finally
                {
                    state.Frames.RemoveAt(state.Frames.Count - 1);
                }
                break;
            case SetStmt set:
                Assign(state, set.Target, Eval(state, set.Expr));
                break;
            case SetBlockStmt setBlock:
            {
                var captured = new StringBuilder();
                ExecBlock(state, setBlock.Body, captured);
                JinjaValue v = JinjaValue.FromString(captured.ToString());
                if (setBlock.Filter is not null) v = ApplyFilterChain(state, setBlock.Filter, v);
                Assign(state, setBlock.Target, v);
                break;
            }
            case AutoEscapeStmt ae:
            {
                var enabled = Eval(state, ae.Enabled);
                if (enabled.Tag != JinjaTag.Bool && enabled.AsStr is not ("html" or "json" or "none"))
                    throw JinjaException.InvalidOperation("invalid value to autoescape tag");
                // Port note: auto escaping inside {% autoescape %} blocks is not implemented; chat templates do not use it.
                if (enabled.IsTrue && enabled.AsStr is not "none")
                    throw new JinjaException("invalid operation", "autoescape blocks are not supported by the port");
                ExecBlock(state, ae.Body, output);
                break;
            }
            case FilterBlockStmt fb:
            {
                var captured = new StringBuilder();
                ExecBlock(state, fb.Body, captured);
                output.Append(ApplyFilterChain(state, fb.Filter, JinjaValue.FromString(captured.ToString())).Display());
                break;
            }
            case BlockStmt block:
                // Without inheritance a block renders in place inside its own frame.
                state.Frames.Add(new JinjaFrame());
                try { ExecBlock(state, block.Body, output); }
                finally { state.Frames.RemoveAt(state.Frames.Count - 1); }
                break;
            case MacroStmt macro:
                state.Store(macro.Name, MakeMacro(state, macro));
                break;
            case CallBlockStmt callBlock:
            {
                var caller = MakeMacro(state, callBlock.MacroDecl);
                var callee = Eval(state, callBlock.Call.Target);
                var args = EvalArgs(state, callBlock.Call.Args);
                AddKwarg(args, "caller", caller);
                output.Append(CallValue(state, callee, args).Display());
                break;
            }
            case DoStmt d:
                Eval(state, d.Call);
                break;
            case UnsupportedStmt u:
                throw new JinjaException("template not found", $"{u.Name} is not supported when rendering a single template");
            default:
                throw new InvalidOperationException("unknown statement");
        }
    }

    private static void AddKwarg(List<JinjaValue> args, string name, JinjaValue value)
    {
        if (args.Count > 0 && args[^1].IsKwargs) args[^1].Map!.Set(name, value);
        else
        {
            var m = new JinjaMap();
            m.Set(name, value);
            args.Add(JinjaValue.FromKwargs(m));
        }
    }

    private static JinjaValue ApplyFilterChain(JinjaState state, Expr filter, JinjaValue input)
    {
        if (filter is not FilterExpr f) throw new InvalidOperationException("filter chain expected");
        JinjaValue target = f.Target is null ? input : ApplyFilterChain(state, f.Target, input);
        var args = new List<JinjaValue> { target };
        args.AddRange(EvalArgs(state, f.Args));
        return CallFilter(state, f.Name, args);
    }

    private static void ExecFor(JinjaState state, ForLoopStmt loop, StringBuilder output)
    {
        var iterValue = Eval(state, loop.Iter);
        RunLoop(state, loop, iterValue, 0, output);
    }

    private static void RunLoop(JinjaState state, ForLoopStmt loop, JinjaValue iterValue, int depth, StringBuilder output)
    {
        if (++state.Depth > MaxRecursion) throw JinjaException.InvalidOperation("recursion limit exceeded");
        try
        {
            List<JinjaValue> items = iterValue.Iterate();
            if (loop.FilterExpr is not null)
            {
                var filtered = new List<JinjaValue>();
                var tmp = new JinjaFrame();
                state.Frames.Add(tmp);
                try
                {
                    foreach (var item in items)
                    {
                        Assign(state, loop.Target, item);
                        if (Eval(state, loop.FilterExpr).IsTrue) filtered.Add(item);
                    }
                }
                finally { state.Frames.RemoveAt(state.Frames.Count - 1); }
                items = filtered;
            }
            else items = [.. items];

            var lp = new JinjaLoop { Length = items.Count, Depth = depth, Items = items };
            var frame = new JinjaFrame { Loop = lp };
            if (loop.Recursive)
            {
                lp.Recurse = v =>
                {
                    var sb = new StringBuilder();
                    // The recursive call runs in the scope that encloses the loop.
                    var saved = state.Frames;
                    int idx = saved.IndexOf(frame);
                    state.Frames = idx >= 0 ? saved.GetRange(0, idx) : saved;
                    try { RunLoop(state, loop, v, depth + 1, sb); }
                    finally { state.Frames = saved; }
                    return JinjaValue.FromString(sb.ToString());
                };
            }
            state.Frames.Add(frame);
            try
            {
                for (int i = 0; i < items.Count; i++)
                {
                    lp.Index = i;
                    // Each iteration starts with a fresh scope: assignments in the body do not carry over.
                    frame.Locals.Clear();
                    Assign(state, loop.Target, items[i]);
                    ExecBlock(state, loop.Body, output);
                }
            }
            finally { state.Frames.RemoveAt(state.Frames.Count - 1); }
            if (items.Count == 0 && loop.ElseBody.Count > 0) ExecBlock(state, loop.ElseBody, output);
        }
        finally { state.Depth--; }
    }

    private static void Assign(JinjaState state, Expr target, JinjaValue value)
    {
        switch (target)
        {
            case VarExpr v:
                state.Store(v.Id, value);
                break;
            case ListExpr list:
            {
                // Vm::unpack_list
                if (!value.IsIterableValue || value.IsUndefined || value.IsNone)
                {
                    if (value.Tag is JinjaTag.Undefined or JinjaTag.None && list.Items.Count == 0) return;
                    if (!value.IsIterableValue) throw JinjaException.InvalidOperation("cannot unpack: not a sequence");
                }
                var items = value.Iterate();
                if (items.Count != list.Items.Count)
                    throw JinjaException.InvalidOperation($"sequence of wrong length (expected {list.Items.Count}, got {items.Count})");
                for (int i = 0; i < items.Count; i++) Assign(state, list.Items[i], items[i]);
                break;
            }
            case GetAttrExpr attr:
            {
                var obj = Eval(state, attr.Target);
                if (obj.Tag != JinjaTag.Namespace) throw JinjaException.InvalidOperation($"can only assign to namespaces, not {JinjaValue.KindName(obj.Kind)}");
                obj.Namespace![attr.Name] = value;
                break;
            }
            default:
                throw JinjaException.Syntax("invalid assignment target");
        }
    }

    // ---------------------------------------------------------------------------------------------- macros

    private static JinjaValue MakeMacro(JinjaState state, MacroStmt macro)
    {
        var closure = new List<JinjaFrame>(state.Frames);
        var env = state.Env;
        var argNames = macro.Args.Select(a => ((VarExpr)a).Id).ToList();
        int firstDefault = argNames.Count - macro.Defaults.Count;
        JinjaCallable? self = null;
        JinjaValue Invoke(JinjaState callerState, List<JinjaValue> args)
        {
            var kwargs = args.Count > 0 && args[^1].IsKwargs ? args[^1].Map! : null;
            int posCount = kwargs is null ? args.Count : args.Count - 1;
            if (posCount > argNames.Count) throw new JinjaException("too many arguments", "");
            var frame = new JinjaFrame();
            var macroState = new JinjaState(env, [.. closure, frame]) { Depth = callerState.Depth + 1 };
            if (macroState.Depth > MaxRecursion) throw JinjaException.InvalidOperation("recursion limit exceeded");
            var used = new HashSet<string>(StringComparer.Ordinal);
            for (int i = 0; i < argNames.Count; i++)
            {
                JinjaValue v = JinjaValue.Undefined;
                if (i < posCount) v = args[i];
                else if (kwargs is not null && kwargs.TryGet(argNames[i], out var kv))
                {
                    v = kv;
                    used.Add(argNames[i]);
                }
                if (v.IsUndefined && i >= firstDefault) v = Eval(macroState, macro.Defaults[i - firstDefault]);
                frame.Locals[argNames[i]] = v;
            }
            if (kwargs is not null)
            {
                foreach (var k in kwargs.Keys)
                {
                    string key = k.AsStr ?? "";
                    if (used.Contains(key)) continue;
                    if (key == "caller")
                    {
                        frame.Locals["caller"] = kwargs.TryGet(k, out var c) ? c : JinjaValue.Undefined;
                        continue;
                    }
                    throw new JinjaException("too many arguments", $"unknown keyword argument '{key}'");
                }
            }
            var sb = new StringBuilder();
            ExecBlock(macroState, macro.Body, sb);
            return JinjaValue.FromString(sb.ToString());
        }
        self = new JinjaCallable(macro.Name, Invoke, true);
        return JinjaValue.FromCallable(self);
    }

    // ---------------------------------------------------------------------------------------------- calls

    public static JinjaValue CallValue(JinjaState state, JinjaValue callee, List<JinjaValue> args)
    {
        if (callee.Tag == JinjaTag.Callable) return callee.Callable!.Fn(state, args);
        if (callee.Tag == JinjaTag.Loop) throw JinjaException.InvalidOperation("loop recursion cannot be called this way");
        if (callee.IsObject) throw JinjaException.InvalidOperation("object is not callable");
        throw JinjaException.InvalidOperation($"value of type {JinjaValue.KindName(callee.Kind)} is not callable");
    }

    private static string NormalizeName(string name) =>
        name.Any(c => c is ' ' or '\t' or '\n' or '\r' or '\x0C') ? new string(name.Where(c => c is not (' ' or '\t' or '\n' or '\r' or '\x0C')).ToArray()) : name;

    public static JinjaValue CallFilter(JinjaState state, string name, List<JinjaValue> args)
    {
        name = NormalizeName(name);
        if (!state.Env.Filters.TryGetValue(name, out var f)) throw new JinjaException("unknown filter", $"filter {name} is unknown");
        return f(state, args);
    }

    public static bool CallTest(JinjaState state, string name, List<JinjaValue> args)
    {
        name = NormalizeName(name);
        if (!state.Env.Tests.TryGetValue(name, out var t)) throw new JinjaException("unknown test", $"test {name} is unknown");
        return t(state, args).IsTrue;
    }

    private static List<JinjaValue> EvalArgs(JinjaState state, List<CallArg> args)
    {
        var rv = new List<JinjaValue>();
        JinjaMap? kwargs = null;
        foreach (var a in args)
        {
            switch (a.Kind)
            {
                case ArgKind.Pos:
                    rv.Add(Eval(state, a.Value));
                    break;
                case ArgKind.PosSplat:
                    rv.AddRange(Eval(state, a.Value).Iterate());
                    break;
                case ArgKind.Kwarg:
                    kwargs ??= new JinjaMap();
                    kwargs.Set(a.Name!, Eval(state, a.Value));
                    break;
                case ArgKind.KwargSplat:
                {
                    kwargs ??= new JinjaMap();
                    var v = Eval(state, a.Value);
                    if (v.Kind != JinjaKind.Map) throw JinjaException.InvalidOperation("attempted to apply keyword arguments from non map");
                    foreach (var k in v.Iterate()) kwargs.Set(k, v.GetItemOpt(k) ?? JinjaValue.Undefined);
                    break;
                }
            }
        }
        if (kwargs is not null) rv.Add(JinjaValue.FromKwargs(kwargs));
        return rv;
    }

    private static JinjaValue CallMethod(JinjaState state, JinjaValue target, string name, List<JinjaValue> args)
    {
        // Object::call_method: the loop object knows changed / cycle; other values have no methods.
        if (target.Tag == JinjaTag.Loop)
        {
            var lp = target.Loop!;
            if (name == "changed")
            {
                bool changed = lp.LastChanged is null || lp.LastChanged.Count != args.Count || !lp.LastChanged.Zip(args).All(p => JinjaOps.Eq(p.First, p.Second));
                if (changed) lp.LastChanged = [.. args];
                return JinjaValue.FromBool(changed);
            }
            if (name == "cycle")
            {
                if (args.Count == 0) return JinjaValue.Undefined;
                return args[(int)(lp.Index % args.Count)];
            }
        }
        if (state.Env.UnknownMethodCallback is { } cb)
        {
            try
            {
                return cb(state, target, name, args);
            }
            catch (JinjaException e) when (e.Kind == "unknown method")
            {
            }
        }
        if (target.IsObject && target.GetItemOpt(JinjaValue.FromString(name)) is JinjaValue member)
            return CallValue(state, member, args);
        throw new JinjaException("unknown method", $"{JinjaValue.KindName(target.Kind)} has no method named {name}");
    }

    // ---------------------------------------------------------------------------------------------- expressions

    public static JinjaValue Eval(JinjaState state, Expr expr)
    {
        switch (expr)
        {
            case ConstExpr c:
                return c.Value;
            case VarExpr v:
                return state.Lookup(v.Id) ?? JinjaValue.Undefined;
            case GetAttrExpr ga:
            {
                var target = Eval(state, ga.Target);
                if (target.GetAttrFast(ga.Name) is JinjaValue r) return r;
                if (target.IsUndefined) throw JinjaException.UndefinedError();
                return JinjaValue.Undefined;
            }
            case GetItemExpr gi:
            {
                var target = Eval(state, gi.Target);
                var key = Eval(state, gi.Subscript);
                if (target.GetItemOpt(key) is JinjaValue r) return r;
                if (target.IsUndefined) throw JinjaException.UndefinedError();
                return JinjaValue.Undefined;
            }
            case SliceExpr sl:
            {
                var target = Eval(state, sl.Target);
                var start = sl.Start is null ? JinjaValue.None : Eval(state, sl.Start);
                var stop = sl.Stop is null ? JinjaValue.None : Eval(state, sl.Stop);
                var step = sl.Step is null ? JinjaValue.None : Eval(state, sl.Step);
                return JinjaOps.Slice(target, start, stop, step);
            }
            case UnaryExpr u:
            {
                var v = Eval(state, u.Operand);
                return u.Op == "not" ? JinjaValue.FromBool(!v.IsTrue) : JinjaOps.Neg(v);
            }
            case BinExpr b:
                return EvalBin(state, b);
            case CompareExpr cmp:
            {
                // CompareAndPreserve chain: every comparison must hold; evaluation stops at the first false one.
                var left = Eval(state, cmp.First);
                foreach (var (op, e) in cmp.Ops)
                {
                    var right = Eval(state, e);
                    bool ok = op switch
                    {
                        "==" => JinjaOps.Eq(left, right),
                        "!=" => !JinjaOps.Eq(left, right),
                        "<" => JinjaOps.Cmp(left, right) < 0,
                        "<=" => JinjaOps.Cmp(left, right) <= 0,
                        ">" => JinjaOps.Cmp(left, right) > 0,
                        ">=" => JinjaOps.Cmp(left, right) >= 0,
                        "in" => JinjaOps.Contains(right, left),
                        _ => !JinjaOps.Contains(right, left),
                    };
                    if (!ok) return JinjaValue.False;
                    left = right;
                }
                return JinjaValue.True;
            }
            case IfExpr ie:
                if (Eval(state, ie.Test).IsTrue) return Eval(state, ie.TrueExpr);
                return ie.FalseExpr is null ? JinjaValue.Undefined : Eval(state, ie.FalseExpr);
            case FilterExpr f:
            {
                var args = new List<JinjaValue> { f.Target is null ? JinjaValue.Undefined : Eval(state, f.Target) };
                args.AddRange(EvalArgs(state, f.Args));
                return CallFilter(state, f.Name, args);
            }
            case TestExpr t:
            {
                var args = new List<JinjaValue> { Eval(state, t.Target) };
                args.AddRange(EvalArgs(state, t.Args));
                return JinjaValue.FromBool(CallTest(state, t.Name, args));
            }
            case CallExpr call:
                return EvalCall(state, call);
            case ListExpr l:
                return JinjaValue.FromList(l.Items.ConvertAll(i => Eval(state, i)));
            case TupleExpr tu:
                return JinjaValue.FromTuple(tu.Items.ConvertAll(i => Eval(state, i)));
            case MapExpr m:
            {
                var map = new JinjaMap();
                for (int i = 0; i < m.Keys.Count; i++)
                {
                    var k = Eval(state, m.Keys[i]);
                    var v = Eval(state, m.Values[i]);
                    map.Set(k, v);
                }
                return JinjaValue.FromMap(map);
            }
            default:
                throw new InvalidOperationException("unknown expression");
        }
    }

    private static JinjaValue EvalCall(JinjaState state, CallExpr call)
    {
        switch (call.Target)
        {
            case VarExpr v:
            {
                var args = EvalArgs(state, call.Args);
                var func = state.Lookup(v.Id) ?? throw new JinjaException("unknown function", $"{v.Id} is unknown");
                if (func.Tag == JinjaTag.Loop)
                {
                    if (args.Count != 1) throw JinjaException.InvalidOperation("loop() takes one argument");
                    var rec = func.Loop!.Recurse ?? throw JinjaException.InvalidOperation("cannot recurse outside of recursive loop");
                    return rec(args[0]);
                }
                return CallValue(state, func, args);
            }
            case GetAttrExpr ga:
            {
                var target = Eval(state, ga.Target);
                var args = EvalArgs(state, call.Args);
                return CallMethod(state, target, ga.Name, args);
            }
            default:
            {
                var callee = Eval(state, call.Target);
                var args = EvalArgs(state, call.Args);
                return CallValue(state, callee, args);
            }
        }
    }

    private static JinjaValue EvalBin(JinjaState state, BinExpr b)
    {
        switch (b.Op)
        {
            case "and":
            {
                var l = Eval(state, b.Left);
                return !l.IsTrue ? l : Eval(state, b.Right);
            }
            case "or":
            {
                var l = Eval(state, b.Left);
                return l.IsTrue ? l : Eval(state, b.Right);
            }
        }
        var left = Eval(state, b.Left);
        var right = Eval(state, b.Right);
        return b.Op switch
        {
            "+" => JinjaOps.Add(left, right),
            "-" => JinjaOps.Sub(left, right),
            "*" => JinjaOps.Mul(left, right),
            "/" => JinjaOps.Div(left, right),
            "//" => JinjaOps.IntDiv(left, right),
            "%" => JinjaOps.Rem(left, right),
            "**" => JinjaOps.Pow(left, right),
            "~" => JinjaOps.StringConcat(left, right),
            "==" => JinjaValue.FromBool(JinjaOps.Eq(left, right)),
            "!=" => JinjaValue.FromBool(!JinjaOps.Eq(left, right)),
            "<" => JinjaValue.FromBool(JinjaOps.Cmp(left, right) < 0),
            "<=" => JinjaValue.FromBool(JinjaOps.Cmp(left, right) <= 0),
            ">" => JinjaValue.FromBool(JinjaOps.Cmp(left, right) > 0),
            ">=" => JinjaValue.FromBool(JinjaOps.Cmp(left, right) >= 0),
            "in" => JinjaValue.FromBool(JinjaOps.Contains(right, left)),
            _ => throw new InvalidOperationException("unknown operator " + b.Op),
        };
    }
}
