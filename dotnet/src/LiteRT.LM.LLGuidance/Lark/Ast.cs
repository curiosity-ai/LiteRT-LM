// Port of llguidance-1.9.1/src/lark/ast.rs (the Lark grammar AST).

using System.Text.Json.Nodes;
using LiteRT.LM.LLGuidance.Earley;

namespace LiteRT.LM.LLGuidance.Lark;

/// <summary>An item in the grammar (rule, token, or statement).</summary>
internal abstract class Item
{
    public abstract Location Location { get; }

    public sealed class RuleItem(Rule rule) : Item
    {
        public Rule Rule { get; } = rule;
        public override Location Location => Rule.Expansions.Loc;
    }

    public sealed class TokenItem(TokenDef token) : Item
    {
        public TokenDef Token { get; } = token;
        public override Location Location => Token.Expansions.Loc;
    }

    public sealed class StatementItem(Location loc, Statement statement) : Item
    {
        public Statement Statement { get; } = statement;
        public override Location Location { get; } = loc;
    }
}

/// <summary>A grammar rule.</summary>
internal sealed class Rule
{
    public string Name = "";
    public bool CondInline;
    public bool PinTerminals;
    public List<string>? Params;
    public int? Priority;
    public Expansions Expansions = null!;
    public bool IsParametric;

    public Value? Stop;
    public Value? Suffix;
    public int? MaxTokens;
    public float? Temperature;
    public string? CaptureName;
    public string? StopCaptureName;

    public Value? StopLike() => Stop ?? Suffix;

    public Value? TakeStopLike()
    {
        if (Stop != null)
        {
            var s = Stop;
            Stop = null;
            return s;
        }
        var r = Suffix;
        Suffix = null;
        return r;
    }

    // follow guidance: "lazy": node.stop_regex != "",
    public bool IsLazy() => StopLike() switch
    {
        Value.LiteralString s => s.S.Length != 0,
        null => false,
        _ => true,
    };
}

/// <summary>A token definition.</summary>
internal sealed class TokenDef
{
    public string Name = "";
    public List<string>? Params;
    public int? Priority;
    public Expansions Expansions = null!;
}

/// <summary>Statements.</summary>
internal abstract class Statement
{
    public sealed class Ignore(Expansions e) : Statement
    {
        public Expansions Expansions { get; } = e;
    }

    public sealed class Import(string path, string? alias) : Statement
    {
        public string Path { get; } = path;
        public string? Alias { get; } = alias;
    }

    public sealed class MultiImport(string path, List<string> names) : Statement
    {
        public string Path { get; } = path;
        public List<string> Names { get; } = names;
    }

    public sealed class LLGuidance(JsonNode? value) : Statement
    {
        public JsonNode? Value { get; } = value;
    }

    public sealed class OverrideRule(Rule rule) : Statement
    {
        public Rule Rule { get; } = rule;
    }

    public sealed class Declare(List<string> names) : Statement
    {
        public List<string> Names { get; } = names;
    }
}

/// <summary>An alternative (OR) of productions in a grammar.</summary>
internal sealed class Expansions(Location loc, List<Alias> aliases)
{
    public Location Loc { get; } = loc;
    public List<Alias> Aliases { get; } = aliases;

    public Atom? SingleAtom() =>
        Aliases.Count == 1 && Aliases[0].ParamCond.IsTrue && Aliases[0].Conjuncts.Count == 1 && Aliases[0].Conjuncts[0].Exprs.Count == 1
            ? Aliases[0].Conjuncts[0].Exprs[0].Atom
            : null;

    public Atom? TakeSingleAtom()
    {
        if (SingleAtom() == null) return null;
        var conj = Aliases[0].Conjuncts;
        var exp = conj[^1];
        conj.RemoveAt(conj.Count - 1);
        var e = exp.Exprs[^1];
        exp.Exprs.RemoveAt(exp.Exprs.Count - 1);
        return e.Atom;
    }
}

/// <summary>An alias: possibly multiple conjuncts (AND).</summary>
internal sealed class Alias
{
    public List<Expansion> Conjuncts = [];
    public ParamCond ParamCond = ParamCond.True;
    public string? AliasName;
}

/// <summary>A concatenation of expressions.</summary>
internal sealed class Expansion(List<Expr> exprs)
{
    public List<Expr> Exprs { get; } = exprs;
}

internal sealed class Expr
{
    public Atom Atom = null!;
    public string? Op;
    public (int, int)? Range;
}

internal abstract class Atom
{
    public sealed class Group(Expansions e) : Atom
    {
        public Expansions Expansions { get; } = e;
    }

    public sealed class Maybe(Expansions e) : Atom
    {
        public Expansions Expansions { get; } = e;
    }

    public sealed class ValueAtom(Value v) : Atom
    {
        public Value Value { get; } = v;
    }

    public sealed class Not(Atom inner) : Atom
    {
        public Atom Inner { get; } = inner;
    }
}

internal abstract class Value
{
    public sealed class LiteralRange(string a, string b) : Value
    {
        public string A { get; } = a;
        public string B { get; } = b;
    }

    public sealed class Name(string n) : Value
    {
        public string N { get; } = n;
    }

    public sealed class NameParam(string n, ParamExpr p) : Value
    {
        public string N { get; } = n;
        public ParamExpr Param { get; } = p;
    }

    public sealed class LiteralString(string s, string flags) : Value
    {
        public string S { get; } = s;
        public string Flags { get; } = flags;
    }

    public sealed class LiteralRegex(string rx, string flags) : Value
    {
        public string Rx { get; } = rx;
        public string Flags { get; } = flags;
    }

    public sealed class GrammarRef(string r) : Value
    {
        public string Ref { get; } = r;
    }

    public sealed class SpecialToken(string t) : Value
    {
        public string Token { get; } = t;
    }

    public sealed class Json(JsonNode? v) : Value
    {
        public JsonNode? V { get; } = v;
    }

    public sealed class NestedLark(List<Item> items) : Value
    {
        public List<Item> Items { get; } = items;
    }

    public sealed class RegexExtValue(RegexExt r) : Value
    {
        public RegexExt R { get; } = r;
    }

    public sealed class TemplateUsage(string name, List<Value> values) : Value
    {
        public string N { get; } = name;
        public List<Value> Values { get; } = values;
    }
}
