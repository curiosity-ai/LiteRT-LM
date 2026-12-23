// Evaluation of minijinja 3.1.0 templates (src/vm/mod.rs, vm/context.rs, vm/state.rs, vm/macro_object.rs,
// vm/module_object.rs, compiler/codegen.rs semantics, output.rs captures, utils.rs write_escaped, environment.rs
// template store and defaults.rs default_auto_escape_callback) with UndefinedBehavior::Lenient. Auto escaping follows
// the template name (PromptTemplate renders a template named "template": none) and {% autoescape %} blocks; the
// multi-template tags (extends / blocks / super, include, import, from-import) load the environment's templates
// (PromptTemplate's environment holds just "template", which can include or import itself).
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
    /// <summary>The closure stores in this frame also go to (created by the first macro that encloses a value).</summary>
    public Dictionary<string, JinjaValue>? Closure;
    /// <summary>The closure a macro's frame reads from (closure_context).</summary>
    public Dictionary<string, JinjaValue>? ClosureContext;
}

/// <summary>AutoEscape (utils.rs); custom formats need a custom formatter, which PromptTemplate does not set.</summary>
internal enum JinjaAutoEscape { None, Html, Json }

/// <summary>The environment: filters, tests, globals and templates (Environment in environment.rs).</summary>
internal sealed class JinjaEnvironment
{
    public readonly Dictionary<string, JinjaFunction> Filters = new(StringComparer.Ordinal);
    public readonly Dictionary<string, JinjaFunction> Tests = new(StringComparer.Ordinal);
    public readonly Dictionary<string, JinjaValue> Globals = new(StringComparer.Ordinal);
    public readonly Dictionary<string, TemplateStmt> Templates = new(StringComparer.Ordinal);
    public Func<JinjaState, JinjaValue, string, List<JinjaValue>, JinjaValue>? UnknownMethodCallback;
    public JinjaSyntax Syntax = new();

    public JinjaEnvironment() => JinjaBuiltins.Register(this);

    /// <summary>Environment::add_template: compiles the source with the environment's syntax.</summary>
    public void AddTemplate(string name, string source) => Templates[name] = JinjaParser.Parse(source, Syntax);

    /// <summary>Environment::get_template (TemplateNotFound with Error::new_not_found's message).</summary>
    public TemplateStmt GetTemplate(string name) =>
        Templates.TryGetValue(name, out var t) ? t : throw new JinjaException("template not found", $"template {JinjaValue.RustStrDebug(name)} does not exist");

    /// <summary>defaults::default_auto_escape_callback: html / htm / xml are HTML, json / json5 / js / yaml / yml JSON
    /// (after stripping one .j2 / .jinja2 / .jinja suffix).</summary>
    public static JinjaAutoEscape InitialAutoEscape(string name)
    {
        foreach (var ext in (ReadOnlySpan<string>)[".j2", ".jinja2", ".jinja"])
        {
            if (name.EndsWith(ext, StringComparison.Ordinal))
            {
                name = name[..^ext.Length];
                break;
            }
        }
        int dot = name.LastIndexOf('.');
        return (dot < 0 ? name : name[(dot + 1)..]) switch
        {
            "html" or "htm" or "xml" => JinjaAutoEscape.Html,
            "json" or "json5" or "js" or "yaml" or "yml" => JinjaAutoEscape.Json,
            _ => JinjaAutoEscape.None,
        };
    }
}

/// <summary>The output with its capture stack (output.rs): a null entry discards (CaptureMode::Discard).</summary>
internal sealed class JinjaOutput(StringBuilder root)
{
    private readonly List<StringBuilder?> _captures = [];

    public bool IsDiscarding => _captures.Count > 0 && _captures[^1] is null;

    public void Write(string s)
    {
        if (_captures.Count == 0) root.Append(s);
        else _captures[^1]?.Append(s);
    }

    public void BeginCapture() => _captures.Add(new StringBuilder());

    public void BeginDiscard() => _captures.Add(null);

    /// <summary>Output::end_capture: the captured text is a safe string when auto escaping is on.</summary>
    public JinjaValue EndCapture(JinjaAutoEscape autoEscape)
    {
        var captured = _captures[^1];
        _captures.RemoveAt(_captures.Count - 1);
        if (captured is null) return JinjaValue.Undefined;
        return autoEscape != JinjaAutoEscape.None ? JinjaValue.FromSafeString(captured.ToString()) : JinjaValue.FromString(captured.ToString());
    }
}

/// <summary>A block's stack of definitions, child template first (BlockStack in vm/state.rs).</summary>
internal sealed class JinjaBlockStack
{
    public readonly List<(BlockStmt Block, string Template)> Layers = [];
    public int Depth;

    public (BlockStmt Block, string Template) Current => Layers[Depth];

    public bool Push()
    {
        if (Depth + 1 < Layers.Count)
        {
            Depth++;
            return true;
        }
        return false;
    }

    public void Pop() => Depth--;
}

/// <summary>The per-evaluation locals of Vm::eval_impl: the parent template an extends tag loaded and the auto escape
/// mode `{% autoescape true %}` falls back to.</summary>
internal sealed class JinjaEval
{
    public (TemplateStmt Template, string Name)? Parent;
    public JinjaAutoEscape InitialAutoEscape;
}

/// <summary>Render state (State in vm/state.rs): the environment, the frame stack, the template name, auto escaping,
/// the current block, the block stacks and the templates inheritance loaded.</summary>
internal sealed class JinjaState
{
    public JinjaEnvironment Env { get; }
    public List<JinjaFrame> Frames;
    public int Depth;
    public string Name = "template";
    public JinjaAutoEscape AutoEscape;
    public string? CurrentBlock;
    public Dictionary<string, JinjaBlockStack> Blocks = new(StringComparer.Ordinal);
    public HashSet<string> LoadedTemplates = new(StringComparer.Ordinal);
    public JinjaEval Eval = new();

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
            if (f.ClosureContext is not null && f.ClosureContext.TryGetValue(name, out var clv)) return clv;
            if (f.Ctx is not null && f.Ctx.GetAttrFast(name) is JinjaValue cv) return cv;
        }
        return Env.Globals.TryGetValue(name, out var g) ? g : null;
    }

    /// <summary>Context::known_variables (without globals), sorted like its BTreeSet.</summary>
    public SortedSet<string> KnownVariables()
    {
        var seen = new SortedSet<string>(StringComparer.Ordinal);
        for (int i = Frames.Count - 1; i >= 0; i--)
        {
            var f = Frames[i];
            foreach (var k in f.Locals.Keys) seen.Add(k);
            if (f.Loop is not null) seen.Add("loop");
            if (f.ClosureContext is not null)
            {
                foreach (var k in f.ClosureContext.Keys) seen.Add(k);
            }
            if (f.Ctx is not null)
            {
                foreach (var k in f.Ctx.Iterate())
                {
                    if (k.AsStr is string sk) seen.Add(sk);
                }
            }
        }
        return seen;
    }

    /// <summary>Context::store: into the top frame's locals and its closure.</summary>
    public void Store(string name, JinjaValue value)
    {
        var top = Frames[^1];
        if (top.Closure is not null) top.Closure[name] = value;
        top.Locals[name] = value;
    }

    /// <summary>Context::enclose: adds the current value of a name to the top frame's closure (creating it) if missing.</summary>
    public void Enclose(string name)
    {
        var top = Frames[^1];
        top.Closure ??= new Dictionary<string, JinjaValue>(StringComparer.Ordinal);
        if (!top.Closure.ContainsKey(name)) top.Closure[name] = Lookup(name) ?? JinjaValue.Undefined;
    }

    /// <summary>State::format: a value as printed with the current auto escaping (the default formatter).</summary>
    public string Format(JinjaValue value) => JinjaInterpreter.FormatEscaped(AutoEscape, value);
}

internal static class JinjaInterpreter
{
    private const int MaxRecursion = 500;

    // vm/mod.rs: the cost of an include against the recursion limit.
    private const int IncludeRecursionCost = 10;

    /// <summary>Template::render of the environment's template <paramref name="name"/>.</summary>
    public static string Render(JinjaEnvironment env, string name, JinjaValue context)
    {
        var template = env.GetTemplate(name);
        var root = new JinjaFrame { Ctx = context };
        var state = new JinjaState(env, [root])
        {
            Name = name,
            AutoEscape = JinjaEnvironment.InitialAutoEscape(name),
            Blocks = PrepareBlocks(template, name),
        };
        var sb = new StringBuilder();
        // Template-level macros are visible before their definition point (minijinja hoists nothing; matching that,
        // they are defined in statement order like any other assignment).
        EvalBody(state, template.Children, new JinjaOutput(sb));
        return sb.ToString();
    }

    /// <summary>vm::prepare_blocks: one stack per block of the template.</summary>
    private static Dictionary<string, JinjaBlockStack> PrepareBlocks(TemplateStmt template, string name)
    {
        var rv = new Dictionary<string, JinjaBlockStack>(StringComparer.Ordinal);
        foreach (var (blockName, block) in template.Blocks)
        {
            var stack = new JinjaBlockStack();
            stack.Layers.Add((block, name));
            rv[blockName] = stack;
        }
        return rv;
    }

    /// <summary>Vm::eval_state: runs instructions in a new evaluation (its own extends target and the auto escape mode
    /// `{% autoescape true %}` falls back to); after an extends tag the parent template runs when they end.</summary>
    private static void EvalBody(JinjaState state, List<Stmt> body, JinjaOutput output)
    {
        var saved = state.Eval;
        state.Eval = new JinjaEval { InitialAutoEscape = state.AutoEscape };
        try
        {
            ExecBlock(state, body, output);
            while (state.Eval.Parent is var (parent, parentName))
            {
                state.Eval.Parent = null;
                output.EndCapture(JinjaAutoEscape.None);
                state.Name = parentName;
                ExecBlock(state, parent.Children, output);
            }
        }
        finally
        {
            state.Eval = saved;
        }
    }

    private static void ExecBlock(JinjaState state, List<Stmt> stmts, JinjaOutput output)
    {
        foreach (var s in stmts) Exec(state, s, output);
    }

    /// <summary>utils::write_escaped with the default formatter: a value as printed in the given auto escape mode.</summary>
    public static string FormatEscaped(JinjaAutoEscape autoEscape, JinjaValue value)
    {
        // Safe strings bypass all of this.
        if (value.IsSafe) return value.StringValue!;
        switch (autoEscape)
        {
            case JinjaAutoEscape.Html:
                // write_with_html_escaping: numbers, booleans, none and undefined print as is; anything else is escaped.
                if (value.Kind is JinjaKind.Undefined or JinjaKind.None or JinjaKind.Bool or JinjaKind.Number) return value.Display();
                return JinjaBuiltins.HtmlEscape(value.Display());
            case JinjaAutoEscape.Json:
                try
                {
                    return JinjaJson.ToJson(value, JinjaJsonStyle.Compact, false);
                }
                catch (JinjaException)
                {
                    throw new JinjaException("could not serialize to value", "unable to format to JSON");
                }
            default:
                return value.Display();
        }
    }

    private static void Emit(JinjaState state, JinjaOutput output, JinjaValue value) => output.Write(FormatEscaped(state.AutoEscape, value));

    /// <summary>Vm::derive_auto_escape.</summary>
    private static JinjaAutoEscape DeriveAutoEscape(JinjaValue value, JinjaAutoEscape initial)
    {
        string? s = value.AsStr;
        bool isTrue = JinjaOps.Eq(value, JinjaValue.True);
        if (s == "html") return JinjaAutoEscape.Html;
        if (s == "json") return JinjaAutoEscape.Json;
        if (s == "none" || (s is null && !isTrue)) return JinjaAutoEscape.None;
        if (s is null) return initial == JinjaAutoEscape.None ? JinjaAutoEscape.Html : initial;
        throw JinjaException.InvalidOperation("invalid value to autoescape tag");
    }

    private static void Exec(JinjaState state, Stmt stmt, JinjaOutput output)
    {
        switch (stmt)
        {
            case EmitRawStmt raw:
                output.Write(raw.Raw);
                break;
            case EmitExprStmt emit:
                Emit(state, output, Eval(state, emit.Expr));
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
                output.BeginCapture();
                ExecBlock(state, setBlock.Body, output);
                JinjaValue v = output.EndCapture(state.AutoEscape);
                if (setBlock.Filter is not null) v = ApplyFilterChain(state, setBlock.Filter, v);
                Assign(state, setBlock.Target, v);
                break;
            }
            case AutoEscapeStmt ae:
            {
                var newAutoEscape = DeriveAutoEscape(Eval(state, ae.Enabled), state.Eval.InitialAutoEscape);
                var old = state.AutoEscape;
                state.AutoEscape = newAutoEscape;
                try { ExecBlock(state, ae.Body, output); }
                finally { state.AutoEscape = old; }
                break;
            }
            case FilterBlockStmt fb:
            {
                output.BeginCapture();
                ExecBlock(state, fb.Body, output);
                var captured = output.EndCapture(state.AutoEscape);
                Emit(state, output, ApplyFilterChain(state, fb.Filter, captured));
                break;
            }
            case BlockStmt block:
                // CallBlock: blocks do not render after an extends tag (the parent template renders them) or while the
                // output is discarded.
                if (state.Eval.Parent is null && !output.IsDiscarding) CallBlock(state, block.Name, output);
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
                Emit(state, output, CallValue(state, callee, args));
                break;
            }
            case DoStmt d:
                Eval(state, d.Call);
                break;
            case ExtendsStmt ext:
            {
                var name = Eval(state, ext.Name);
                if (state.Eval.Parent is not null) throw JinjaException.InvalidOperation("tried to extend a second time in a template");
                state.Eval.Parent = LoadBlocks(state, name);
                output.BeginDiscard();
                break;
            }
            case IncludeStmt inc:
                PerformInclude(state, Eval(state, inc.Name), output, inc.IgnoreMissing);
                break;
            case ImportStmt imp:
            {
                output.BeginCapture();
                state.Frames.Add(new JinjaFrame());
                JinjaValue module;
                try
                {
                    PerformInclude(state, Eval(state, imp.Expr), output, false);
                    var captured = output.EndCapture(state.AutoEscape);
                    // ExportLocals: names starting with an underscore are private.
                    var values = new JinjaMap();
                    foreach (var key in state.Frames[^1].Locals.Keys.Order(StringComparer.Ordinal))
                    {
                        if (!key.StartsWith('_')) values.Set(key, state.Frames[^1].Locals[key]);
                    }
                    module = JinjaValue.FromModule(values, captured);
                }
                finally
                {
                    state.Frames.RemoveAt(state.Frames.Count - 1);
                }
                Assign(state, imp.Name, module);
                break;
            }
            case FromImportStmt fi:
            {
                output.BeginDiscard();
                state.Frames.Add(new JinjaFrame());
                var values = new List<JinjaValue>();
                try
                {
                    PerformInclude(state, Eval(state, fi.Expr), output, false);
                    foreach (var (name, _) in fi.Names) values.Add(Eval(state, name));
                }
                finally
                {
                    state.Frames.RemoveAt(state.Frames.Count - 1);
                }
                for (int i = fi.Names.Count - 1; i >= 0; i--) Assign(state, fi.Names[i].Alias ?? fi.Names[i].Name, values[i]);
                output.EndCapture(state.AutoEscape);
                break;
            }
            default:
                throw new InvalidOperationException("unknown statement");
        }
    }

    // ---------------------------------------------------------------------------------------------- multi template

    /// <summary>Vm::load_blocks: the template an extends tag names; its blocks go below the current ones.</summary>
    private static (TemplateStmt, string) LoadBlocks(JinjaState state, JinjaValue name)
    {
        if (name.AsStr is not string n) throw JinjaException.InvalidOperation("template name was not a string");
        if (state.LoadedTemplates.Contains(n))
            throw JinjaException.InvalidOperation($"cycle in template inheritance. {JinjaValue.RustStrDebug(n)} was referenced more than once");
        var tmpl = state.Env.GetTemplate(n);
        state.LoadedTemplates.Add(n);
        foreach (var (blockName, block) in tmpl.Blocks)
        {
            if (!state.Blocks.TryGetValue(blockName, out var stack)) state.Blocks[blockName] = stack = new JinjaBlockStack();
            stack.Layers.Add((block, n));
        }
        return (tmpl, n);
    }

    /// <summary>Vm::call_block: renders the block's current definition in a new frame.</summary>
    private static void CallBlock(JinjaState state, string name, JinjaOutput output)
    {
        if (!state.Blocks.TryGetValue(name, out var stack)) throw new JinjaException("unknown block", $"block '{name}' not found");
        if (stack.Layers.Count == 1 && stack.Current.Block.Required)
            throw JinjaException.InvalidOperation($"Required block '{name}' not found");
        var (block, template) = stack.Current;
        RunBlockBody(state, block, template, name, output);
    }

    private static void RunBlockBody(JinjaState state, BlockStmt block, string template, string blockName, JinjaOutput output)
    {
        string savedName = state.Name;
        string? savedBlock = state.CurrentBlock;
        int frames = state.Frames.Count;
        state.Name = template;
        state.CurrentBlock = blockName;
        state.Frames.Add(new JinjaFrame());
        try
        {
            EvalBody(state, block.Body, output);
        }
        finally
        {
            state.Frames.RemoveRange(frames, state.Frames.Count - frames);
            state.Name = savedName;
            state.CurrentBlock = savedBlock;
        }
    }

    /// <summary>Vm::perform_super: renders the next definition of the current block (captured).</summary>
    private static JinjaValue PerformSuper(JinjaState state)
    {
        string name = state.CurrentBlock is string cb && state.Blocks.ContainsKey(cb)
            ? cb
            : throw JinjaException.InvalidOperation("cannot super outside of block");
        var stack = state.Blocks[name];
        if (!stack.Push()) throw JinjaException.InvalidOperation("no parent block exists");
        var sb = new StringBuilder();
        try
        {
            var (block, template) = stack.Current;
            RunBlockBody(state, block, template, name, new JinjaOutput(sb));
        }
        catch (JinjaException)
        {
            throw new JinjaException("could not render block", "error in super block");
        }
        finally
        {
            stack.Pop();
        }
        return state.AutoEscape != JinjaAutoEscape.None ? JinjaValue.FromSafeString(sb.ToString()) : JinjaValue.FromString(sb.ToString());
    }

    /// <summary>Vm::perform_include: renders the first existing template of the name or names, in the current context
    /// with the included template's blocks and initial auto escaping.</summary>
    private static void PerformInclude(JinjaState state, JinjaValue name, JinjaOutput output, bool ignoreMissing)
    {
        List<JinjaValue> choices = name.IsObject ? (name.IsIterableValue ? name.Iterate() : []) : [name];
        var tried = new List<JinjaValue>();
        foreach (var choice in choices)
        {
            if (choice.AsStr is not string n) throw JinjaException.InvalidOperation("template name was not a string");
            if (!state.Env.Templates.TryGetValue(n, out var tmpl))
            {
                tried.Add(choice);
                continue;
            }
            state.Depth += IncludeRecursionCost;
            if (state.Depth > MaxRecursion)
            {
                state.Depth -= IncludeRecursionCost;
                throw JinjaException.InvalidOperation("recursion limit exceeded");
            }
            string savedName = state.Name;
            var savedAutoEscape = state.AutoEscape;
            var savedBlocks = state.Blocks;
            var savedLoaded = state.LoadedTemplates;
            int frames = state.Frames.Count;
            // Context::take_closure: stores of the included template do not reach the includer's macros.
            var top = state.Frames[^1];
            var savedClosure = top.Closure;
            top.Closure = null;
            state.Name = n;
            state.AutoEscape = JinjaEnvironment.InitialAutoEscape(n);
            state.Blocks = PrepareBlocks(tmpl, n);
            state.LoadedTemplates = new HashSet<string>(savedLoaded, StringComparer.Ordinal);
            try
            {
                EvalBody(state, tmpl.Children, output);
            }
            catch (JinjaException)
            {
                throw new JinjaException("could not render include", $"error in \"{n}\"");
            }
            finally
            {
                if (state.Frames.Count > frames) state.Frames.RemoveRange(frames, state.Frames.Count - frames);
                top.Closure = savedClosure;
                state.Name = savedName;
                state.AutoEscape = savedAutoEscape;
                state.Blocks = savedBlocks;
                state.LoadedTemplates = savedLoaded;
                state.Depth -= IncludeRecursionCost;
            }
            return;
        }
        if (tried.Count > 0 && !ignoreMissing)
        {
            if (tried.Count == 1)
            {
                var sb = new StringBuilder();
                tried[0].Debug(sb);
                throw new JinjaException("template not found", $"tried to include non-existing template {sb}");
            }
            throw new JinjaException("template not found",
                $"tried to include one of multiple templates, none of which existed {JinjaValue.FromList(tried).Display()}");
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

    private static void ExecFor(JinjaState state, ForLoopStmt loop, JinjaOutput output)
    {
        var iterValue = Eval(state, loop.Iter);
        RunLoop(state, loop, iterValue, 0, output);
    }

    private static void RunLoop(JinjaState state, ForLoopStmt loop, JinjaValue iterValue, int depth, JinjaOutput output)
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
                    if (!v.IsIterableValue) throw JinjaException.InvalidOperation("cannot recurse because of non-iterable value");
                    var sb = new StringBuilder();
                    // The recursive call runs in the scope that encloses the loop.
                    var saved = state.Frames;
                    int idx = saved.IndexOf(frame);
                    state.Frames = idx >= 0 ? saved.GetRange(0, idx) : saved;
                    try { RunLoop(state, loop, v, depth + 1, new JinjaOutput(sb)); }
                    finally { state.Frames = saved; }
                    return state.AutoEscape != JinjaAutoEscape.None ? JinjaValue.FromSafeString(sb.ToString()) : JinjaValue.FromString(sb.ToString());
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
                // Vm::unpack_list: only iterable objects unpack (not strings, none or undefined).
                if (!value.IsObject || value.Tag == JinjaTag.Callable) throw new JinjaException("cannot unpack", "value is not iterable");
                var items = value.Iterate();
                if (items.Count != list.Items.Count)
                    throw new JinjaException("cannot unpack", $"sequence of wrong length (expected {list.Items.Count}, got {items.Count})");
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

    private sealed record MacroClosureInfo(string[] Enclosed, bool CallerReference);

    // The compiled form of a macro statement: the names it encloses and whether it references `caller`.
    private static readonly System.Runtime.CompilerServices.ConditionalWeakTable<MacroStmt, MacroClosureInfo> MacroClosures = new();

    /// <summary>Codegen::compile_macro_expression + Vm::build_macro: encloses the macro's free variables in the frame's
    /// closure and builds the macro object (vm/macro_object.rs).</summary>
    private static JinjaValue MakeMacro(JinjaState state, MacroStmt macro)
    {
        var (enclosed, callerReference) = MacroClosures.GetValue(macro, m =>
        {
            var undeclared = JinjaMeta.FindMacroClosure(m);
            bool caller = undeclared.Remove("caller");
            return new MacroClosureInfo([.. undeclared.Order(StringComparer.Ordinal)], caller);
        });
        foreach (var name in enclosed) state.Enclose(name);
        var closure = state.Frames[^1].Closure;
        var env = state.Env;
        string templateName = state.Name;
        var argNames = macro.Args.Select(a => ((VarExpr)a).Id).ToList();
        int firstDefault = argNames.Count - macro.Defaults.Count;
        JinjaValue Invoke(JinjaState callerState, List<JinjaValue> args)
        {
            // Macro::prepare_args
            var kwargs = args.Count > 0 && args[^1].IsKwargs ? args[^1].Map! : null;
            int posCount = kwargs is null ? args.Count : args.Count - 1;
            if (posCount > argNames.Count) throw new JinjaException("too many arguments", "");
            var used = new HashSet<string>(StringComparer.Ordinal);
            var values = new JinjaValue[argNames.Count];
            for (int i = 0; i < argNames.Count; i++)
            {
                JinjaValue? kwarg = kwargs is not null && kwargs.TryGet(argNames[i], out var kv) ? kv : null;
                if (i < posCount && kwarg is not null) throw new JinjaException("too many arguments", $"duplicate argument `{argNames[i]}`");
                if (i < posCount) values[i] = args[i];
                else if (kwarg is not null)
                {
                    used.Add(argNames[i]);
                    values[i] = kwarg;
                }
                else values[i] = JinjaValue.Undefined;
            }
            JinjaValue? caller = null;
            if (callerReference)
            {
                used.Add("caller");
                caller = kwargs is not null && kwargs.TryGet("caller", out var c) ? c : JinjaValue.Undefined;
            }
            if (kwargs is not null)
            {
                foreach (var k in kwargs.Keys)
                {
                    if (k.AsStr is string key && !used.Contains(key))
                        throw new JinjaException("too many arguments", $"unknown keyword argument `{key}`");
                }
            }

            // Vm::eval_macro: a frame over the base context, then the macro's frame reading the closure; the macro runs
            // with the caller's auto escaping, outside of any block.
            var frame = new JinjaFrame { ClosureContext = closure };
            var macroState = new JinjaState(env, [new JinjaFrame { Ctx = callerState.Frames[0].Ctx }, frame])
            {
                Depth = callerState.Depth + 1,
                Name = templateName,
                AutoEscape = callerState.AutoEscape,
                Blocks = callerState.Blocks,
                LoadedTemplates = callerState.LoadedTemplates,
            };
            if (macroState.Depth > MaxRecursion) throw JinjaException.InvalidOperation("recursion limit exceeded");
            if (caller is not null) macroState.Store("caller", caller);
            // The arguments are assigned last to first (the compiled macro pops them off the stack); a missing one takes
            // its default, evaluated in the macro's scope at that point.
            for (int i = argNames.Count - 1; i >= 0; i--)
            {
                var v = values[i];
                if (v.IsUndefined && i >= firstDefault) v = Eval(macroState, macro.Defaults[i - firstDefault]);
                macroState.Store(argNames[i], v);
            }
            var sb = new StringBuilder();
            EvalBody(macroState, macro.Body, new JinjaOutput(sb));
            return callerState.AutoEscape != JinjaAutoEscape.None ? JinjaValue.FromSafeString(sb.ToString()) : JinjaValue.FromString(sb.ToString());
        }
        return JinjaValue.FromCallable(new JinjaCallable(macro.Name, Invoke, true) { ArgNames = argNames, CallerReference = callerReference });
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
                if (v.Id == "super")
                {
                    if (args.Count != 0) throw JinjaException.InvalidOperation("super() takes no arguments");
                    return PerformSuper(state);
                }
                var func = state.Lookup(v.Id) ?? throw new JinjaException("unknown function", $"{v.Id} is unknown");
                if (func.Tag == JinjaTag.Loop)
                {
                    if (args.Count != 1) throw JinjaException.InvalidOperation("loop() takes one argument");
                    var rec = func.Loop!.Recurse ?? throw JinjaException.InvalidOperation("cannot recurse outside of recursive loop");
                    return rec(args[0]);
                }
                return CallValue(state, func, args);
            }
            case GetAttrExpr { Target: VarExpr { Id: "self" } } selfBlock:
            {
                // `self.name()` renders the block (CallType::Block, captured); the arguments are ignored.
                var sb = new StringBuilder();
                var output = new JinjaOutput(sb);
                output.BeginCapture();
                if (state.Eval.Parent is null) CallBlock(state, selfBlock.Name, output);
                return output.EndCapture(state.AutoEscape);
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

    /// <summary>ops::markup_concat: safe values as is, others formatted (escaped) like when printed.</summary>
    private static string MarkupPart(JinjaState state, JinjaValue v) => v.IsSafe ? v.StringValue! : state.Format(v);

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
        // Like in Jinja2, concatenating a plain string to a safe one escapes it when auto escaping is on.
        if (b.Op == "~" || (b.Op == "+" && left.Kind == JinjaKind.String && right.Kind == JinjaKind.String))
        {
            if (left.IsSafe != right.IsSafe && state.AutoEscape != JinjaAutoEscape.None)
                return JinjaValue.FromSafeString(MarkupPart(state, left) + MarkupPart(state, right));
        }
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
