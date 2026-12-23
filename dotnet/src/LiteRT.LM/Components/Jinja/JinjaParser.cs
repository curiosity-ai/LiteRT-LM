// Lexer and parser of minijinja 3.1.0 (src/compiler/lexer.rs, tokens.rs, parser.rs, ast.rs) with the default
// delimiters and the whitespace options PromptTemplate sets (trim_blocks, lstrip_blocks, keep_trailing_newline).
// Features as built for LiteRT-LM: builtins, macros, multi_template; no loop_controls, no unicode identifiers.
using System.Globalization;
using System.Numerics;
using System.Text;

namespace LiteRT.LM.Components.Jinja;

internal enum TokKind
{
    TemplateData, VariableStart, VariableEnd, BlockStart, BlockEnd, Ident, Str, Int, Float,
    Plus, Minus, Mul, Div, FloorDiv, Pow, Mod, Dot, Comma, Colon, Tilde, Assign, Pipe,
    Eq, Ne, Gt, Gte, Lt, Lte, BracketOpen, BracketClose, ParenOpen, ParenClose, BraceOpen, BraceClose,
}

internal readonly record struct Token(TokKind Kind, string Text, BigInteger Int = default, double Float = 0, int Line = 0);

internal sealed class JinjaSyntax
{
    public bool KeepTrailingNewline = true;
    public bool TrimBlocks = true;
    public bool LstripBlocks = true;
}

internal static class JinjaLexer
{
    private enum State { Template, Variable, Block }
    private enum Ws { Default, Preserve, Remove }

    private static Ws WsFrom(string s, int i) => i < s.Length ? s[i] switch { '-' => Ws.Remove, '+' => Ws.Preserve, _ => Ws.Default } : Ws.Default;

    private static bool IsAsciiWs(char c) => c is ' ' or '\t' or '\n' or '\x0C' or '\r';
    private static bool IsNl(char c) => c is '\r' or '\n';

    private static string TrimEndUnicode(string s) => s.TrimEnd(); // Rust str::trim_end (White_Space)

    /// <summary>lstrip_block.</summary>
    private static string LstripBlock(string s)
    {
        int end = s.Length;
        while (end > 0 && char.IsWhiteSpace(s[end - 1]) && !IsNl(s[end - 1])) end--;
        string trimmed = s[..end];
        if (trimmed.Length == 0 || trimmed[^1] == '\n') return trimmed;
        return s;
    }

    private static bool ShouldLstripBlock(bool flag, char marker, string source, int prefixEnd)
    {
        if (flag && marker != '{')
        {
            for (int i = prefixEnd - 1; i >= 0; i--)
            {
                char c = source[i];
                if (IsNl(c)) return true;
                if (!char.IsWhiteSpace(c)) return false;
            }
            return true;
        }
        return false;
    }

    /// <summary>skip_basic_tag: matches "{% name %}" bodies (block_str starts after "{%").</summary>
    private static (int Len, Ws Ws)? SkipBasicTag(string s, int pos, string name, bool skipWsControl)
    {
        int p = pos;
        if (skipWsControl && p < s.Length && (s[p] == '-' || s[p] == '+')) p++;
        while (p < s.Length && IsAsciiWs(s[p])) p++;
        if (string.CompareOrdinal(s, p, name, 0, name.Length) != 0 || p + name.Length > s.Length) return null;
        p += name.Length;
        while (p < s.Length && IsAsciiWs(s[p])) p++;
        Ws ws = Ws.Default;
        if (p < s.Length && s[p] == '-') { ws = Ws.Remove; p++; }
        else if (p < s.Length && s[p] == '+') { ws = Ws.Preserve; p++; }
        if (p + 2 <= s.Length && s[p] == '%' && s[p + 1] == '}') return (p - pos + 2, ws);
        return null;
    }

    public static List<Token> Tokenize(string input, JinjaSyntax syntax)
    {
        string source = input;
        if (!syntax.KeepTrailingNewline)
        {
            if (source.EndsWith('\n')) source = source[..^1];
            if (source.EndsWith('\r')) source = source[..^1];
        }
        var tokens = new List<Token>();
        var stack = new Stack<State>();
        stack.Push(State.Template);
        int pos = 0;
        int line = 1;
        bool trimLeading = false;
        int parenBalance = 0;

        void Advance(int n)
        {
            for (int i = pos; i < pos + n; i++) if (source[i] == '\n') line++;
            pos += n;
        }

        void SkipNewlineIfTrimBlocks()
        {
            if (!syntax.TrimBlocks) return;
            if (pos < source.Length && source[pos] == '\r') Advance(1);
            if (pos < source.Length && source[pos] == '\n') Advance(1);
        }

        void HandleTailWs(Ws ws)
        {
            if (ws == Ws.Default) SkipNewlineIfTrimBlocks();
            else if (ws == Ws.Remove) trimLeading = true;
        }

        while (pos < source.Length)
        {
            State state = stack.Count > 0 ? stack.Peek() : throw JinjaException.Syntax("unexpected input after end of variable block");
            if (state == State.Template)
            {
                if (trimLeading)
                {
                    trimLeading = false;
                    int k = pos;
                    while (k < source.Length && char.IsWhiteSpace(source[k])) k++;
                    Advance(k - pos);
                    if (pos >= source.Length) break;
                }
                // find_start_marker_memchr
                int start = -1;
                char marker = '\0';
                for (int i = pos; (i = source.IndexOf('{', i)) >= 0; i++)
                {
                    if (i + 1 < source.Length && source[i + 1] is '{' or '%' or '#') { start = i; marker = source[i + 1]; break; }
                }
                if (start < 0)
                {
                    tokens.Add(new Token(TokKind.TemplateData, source[pos..], Line: line));
                    Advance(source.Length - pos);
                    break;
                }
                Ws ws = WsFrom(source, start + 2);
                int skip = 2 + (ws == Ws.Default ? 0 : 1);
                string peeked = source[pos..start];
                string lead;
                if (ws == Ws.Default && ShouldLstripBlock(syntax.LstripBlocks, marker, source, start)) lead = LstripBlock(peeked);
                else if (ws == Ws.Remove) lead = TrimEndUnicode(peeked);
                else lead = peeked;
                if (lead.Length > 0) tokens.Add(new Token(TokKind.TemplateData, lead, Line: line));
                Advance(start - pos);

                // handle_start_marker
                if (marker == '#')
                {
                    int end = source.IndexOf("#}", pos + skip, StringComparison.Ordinal);
                    if (end < 0) throw JinjaException.Syntax("unexpected end of comment");
                    int rel = end - (pos + skip);
                    Ws tws = WsFrom(source, Math.Max(rel - 1, 0) + pos + skip);
                    Advance(end + 2 - pos);
                    HandleTailWs(tws);
                }
                else if (marker == '{')
                {
                    Advance(skip);
                    stack.Push(State.Variable);
                    tokens.Add(new Token(TokKind.VariableStart, "{{", Line: line));
                }
                else
                {
                    if (SkipBasicTag(source, pos + skip, "raw", false) is (int rawLen, Ws wsStart))
                    {
                        Advance(skip + rawLen);
                        HandleRaw(wsStart);
                    }
                    else
                    {
                        Advance(skip);
                        stack.Push(State.Block);
                        tokens.Add(new Token(TokKind.BlockStart, "{%", Line: line));
                    }
                }
                continue;
            }

            // tokenize_block_or_var
            int nonWs = pos;
            while (nonWs < source.Length && IsAsciiWs(source[nonWs])) nonWs++;
            if (nonWs > pos) { Advance(nonWs - pos); continue; }

            if (parenBalance == 0)
            {
                string endDelim = state == State.Block ? "%}" : "}}";
                if ((source[pos] == '-' || source[pos] == '+') && string.CompareOrdinal(source, pos + 1, endDelim, 0, 2) == 0 && pos + 3 <= source.Length)
                {
                    stack.Pop();
                    bool wasMinus = source[pos] == '-';
                    Advance(3);
                    tokens.Add(new Token(state == State.Block ? TokKind.BlockEnd : TokKind.VariableEnd, endDelim, Line: line));
                    if (wasMinus) trimLeading = true;
                    continue;
                }
                if (pos + 2 <= source.Length && string.CompareOrdinal(source, pos, endDelim, 0, 2) == 0)
                {
                    stack.Pop();
                    Advance(2);
                    tokens.Add(new Token(state == State.Block ? TokKind.BlockEnd : TokKind.VariableEnd, endDelim, Line: line));
                    if (state == State.Block) SkipNewlineIfTrimBlocks();
                    continue;
                }
            }

            TokKind? two = pos + 2 <= source.Length ? source.Substring(pos, 2) switch
            {
                "//" => TokKind.FloorDiv,
                "**" => TokKind.Pow,
                "==" => TokKind.Eq,
                "!=" => TokKind.Ne,
                ">=" => TokKind.Gte,
                "<=" => TokKind.Lte,
                _ => null,
            } : null;
            if (two is TokKind tk2)
            {
                tokens.Add(new Token(tk2, source.Substring(pos, 2), Line: line));
                Advance(2);
                continue;
            }
            char c = source[pos];
            TokKind? one = c switch
            {
                '+' => TokKind.Plus, '-' => TokKind.Minus, '*' => TokKind.Mul, '/' => TokKind.Div, '%' => TokKind.Mod,
                '.' => TokKind.Dot, ',' => TokKind.Comma, ':' => TokKind.Colon, '~' => TokKind.Tilde, '|' => TokKind.Pipe,
                '=' => TokKind.Assign, '>' => TokKind.Gt, '<' => TokKind.Lt,
                '(' => TokKind.ParenOpen, ')' => TokKind.ParenClose, '[' => TokKind.BracketOpen, ']' => TokKind.BracketClose,
                '{' => TokKind.BraceOpen, '}' => TokKind.BraceClose,
                _ => null,
            };
            if (c is '(' or '[' or '{') parenBalance++;
            if (c is ')' or ']' or '}') parenBalance--;
            if (one is TokKind tk1)
            {
                tokens.Add(new Token(tk1, c.ToString(), Line: line));
                Advance(1);
                continue;
            }
            if (c is '\'' or '"') { tokens.Add(EatString(c)); continue; }
            if (c is >= '0' and <= '9') { tokens.Add(EatNumber()); continue; }
            int idLen = LexIdentifier(source, pos);
            if (idLen == 0) throw JinjaException.Syntax("unexpected character");
            tokens.Add(new Token(TokKind.Ident, source.Substring(pos, idLen), Line: line));
            Advance(idLen);
        }
        return tokens;

        void HandleRaw(Ws wsStart)
        {
            int ptr = pos;
            while (true)
            {
                int block = source.IndexOf("{%", ptr, StringComparison.Ordinal);
                if (block < 0) throw JinjaException.Syntax("unexpected end of raw block");
                ptr = block + 2;
                if (SkipBasicTag(source, ptr, "endraw", true) is (int endLen, Ws wsNext))
                {
                    Ws ws = WsFrom(source, ptr);
                    string result = source[pos..block];
                    if (wsStart == Ws.Default && syntax.TrimBlocks)
                    {
                        if (result.StartsWith('\r')) result = result[1..];
                        if (result.StartsWith('\n')) result = result[1..];
                    }
                    else if (wsStart == Ws.Remove) result = result.TrimStart();
                    if (ws == Ws.Default && syntax.LstripBlocks) result = LstripBlock(result);
                    else if (ws == Ws.Remove) result = result.TrimEnd();
                    tokens.Add(new Token(TokKind.TemplateData, result, Line: line));
                    Advance(ptr + endLen - pos);
                    HandleTailWs(wsNext);
                    return;
                }
            }
        }

        Token EatString(char delim)
        {
            int i = pos + 1;
            bool escaped = false, hasEscapes = false;
            while (i < source.Length)
            {
                char ch = source[i];
                if (escaped) escaped = false;
                else if (ch == '\\') { escaped = true; hasEscapes = true; }
                else if (ch == delim) break;
                i++;
            }
            if (escaped || i >= source.Length) throw JinjaException.Syntax("unexpected end of string");
            string body = source[(pos + 1)..i];
            int ln = line;
            Advance(i + 1 - pos);
            return new Token(TokKind.Str, hasEscapes ? Unescape(body) : body, Line: ln);
        }

        Token EatNumber()
        {
            bool afterDot = pos > 0 && source[pos - 1] == '.';
            int radix = 10;
            if (pos + 2 <= source.Length && source[pos] == '0' && source[pos + 1] is 'b' or 'B' or 'o' or 'O' or 'x' or 'X')
            {
                radix = source[pos + 1] switch { 'b' or 'B' => 2, 'o' or 'O' => 8, _ => 16 };
                Advance(2);
            }
            // states: 0 RadixInteger, 1 Integer, 2 Fraction, 3 Exponent, 4 ExponentSign
            int st = radix == 10 ? 1 : 0;
            int len = 0;
            while (pos + len < source.Length && char.IsAsciiDigit(source[pos + len])) len++;
            bool hasUnderscore = false;
            while (pos + len < source.Length)
            {
                char ch = source[pos + len];
                if (ch == '.' && st == 1)
                {
                    if (afterDot) break;
                    int at = pos + len;
                    bool isExp = at + 2 < source.Length && source[at + 1] is 'e' or 'E'
                        && (source[at + 2] is '+' or '-' || char.IsAsciiDigit(source[at + 2]));
                    if (!isExp && LexIdentifier(source, pos + len + 1) > 0) break;
                    st = 2;
                }
                else if (ch is 'e' or 'E' && st is 1 or 2) st = 3;
                else if (ch is '+' or '-' && st == 3) st = 4;
                else if (char.IsAsciiDigit(ch) && st == 3) st = 4;
                else if (char.IsAsciiDigit(ch)) { }
                else if (char.IsAsciiHexDigit(ch) && st == 0 && radix == 16) { }
                else if (ch == '_') hasUnderscore = true;
                else break;
                len++;
            }
            bool isFloat = st is not (0 or 1);
            string num = source.Substring(pos, len);
            int ln = line;
            Advance(len);
            if (hasUnderscore)
            {
                if (num.EndsWith('_')) throw JinjaException.Syntax("'_' may not occur at end of number");
                num = num.Replace("_", "");
            }
            if (isFloat)
            {
                if (!double.TryParse(num, NumberStyles.Float, CultureInfo.InvariantCulture, out double f)) throw JinjaException.Syntax("invalid float");
                return new Token(TokKind.Float, num, Float: f, Line: ln);
            }
            // Integer literals go up to u128::MAX.
            BigInteger value = 0;
            if (num.Length == 0) throw JinjaException.Syntax("invalid integer (too large)");
            foreach (char d in num)
            {
                int digit = d <= '9' ? d - '0' : (char.ToLowerInvariant(d) - 'a' + 10);
                if (digit >= radix) throw JinjaException.Syntax("invalid integer (too large)");
                value = value * radix + digit;
                if (value > JinjaOps.U128Max) throw JinjaException.Syntax("invalid integer (too large)");
            }
            return new Token(TokKind.Int, num, Int: value, Line: ln);
        }
    }

    private static int LexIdentifier(string s, int pos)
    {
        int i = pos;
        while (i < s.Length)
        {
            char c = s[i];
            bool ok = c == '_' || (i == pos ? char.IsAsciiLetter(c) : char.IsAsciiLetterOrDigit(c));
            if (!ok) break;
            i++;
        }
        return i - pos;
    }

    /// <summary>utils::unescape.</summary>
    private static string Unescape(string s)
    {
        var sb = new StringBuilder(s.Length);
        int pendingSurrogate = 0;
        for (int i = 0; i < s.Length; i++)
        {
            char c = s[i];
            if (c != '\\')
            {
                if (pendingSurrogate != 0) throw new JinjaException("bad string escape", "");
                sb.Append(c);
                continue;
            }
            if (++i >= s.Length) throw new JinjaException("bad string escape", "");
            char d = s[i];
            void Push(char ch)
            {
                if (pendingSurrogate != 0) throw new JinjaException("bad string escape", "");
                sb.Append(ch);
            }
            switch (d)
            {
                case '"': case '\\': case '/': case '\'': Push(d); break;
                case 'b': Push('\b'); break;
                case 'f': Push('\f'); break;
                case 'n': Push('\n'); break;
                case 'r': Push('\r'); break;
                case 't': Push('\t'); break;
                case 'u':
                {
                    if (i + 4 >= s.Length) throw new JinjaException("bad string escape", "");
                    if (!ushort.TryParse(s.AsSpan(i + 1, 4), NumberStyles.AllowHexSpecifier, CultureInfo.InvariantCulture, out ushort val))
                        throw new JinjaException("bad string escape", "");
                    i += 4;
                    if (val >= 0xD800 && val <= 0xDBFF)
                    {
                        if (pendingSurrogate != 0) throw new JinjaException("bad string escape", "");
                        pendingSurrogate = val;
                    }
                    else if (val >= 0xDC00 && val <= 0xDFFF)
                    {
                        if (pendingSurrogate == 0) throw new JinjaException("bad string escape", "");
                        sb.Append((char)pendingSurrogate).Append((char)val);
                        pendingSurrogate = 0;
                    }
                    else Push((char)val);
                    break;
                }
                case 'x':
                {
                    if (i + 2 >= s.Length) throw new JinjaException("bad string escape", "");
                    if (!byte.TryParse(s.AsSpan(i + 1, 2), NumberStyles.AllowHexSpecifier, CultureInfo.InvariantCulture, out byte b))
                        throw new JinjaException("bad string escape", "");
                    i += 2;
                    Push((char)b);
                    break;
                }
                case >= '0' and <= '7':
                {
                    int v = d - '0';
                    for (int k = 0; k < 2 && i + 1 < s.Length && s[i + 1] is >= '0' and <= '7'; k++) { v = v * 8 + (s[++i] - '0'); }
                    Push((char)(byte)v);
                    break;
                }
                default: Push('\\'); Push(d); break;
            }
        }
        if (pendingSurrogate != 0) throw new JinjaException("bad string escape", "");
        return sb.ToString();
    }
}

// ------------------------------------------------------------------------------------------------- AST (ast.rs)

internal abstract record Expr;
internal sealed record VarExpr(string Id) : Expr;
internal sealed record ConstExpr(JinjaValue Value) : Expr;
internal sealed record SliceExpr(Expr Target, Expr? Start, Expr? Stop, Expr? Step) : Expr;
internal sealed record UnaryExpr(string Op, Expr Operand) : Expr;
internal sealed record BinExpr(string Op, Expr Left, Expr Right) : Expr;
internal sealed record CompareExpr(Expr First, List<(string Op, Expr Expr)> Ops) : Expr;
internal sealed record IfExpr(Expr Test, Expr TrueExpr, Expr? FalseExpr) : Expr;
internal sealed record FilterExpr(string Name, Expr? Target, List<CallArg> Args) : Expr;
internal sealed record TestExpr(string Name, Expr Target, List<CallArg> Args) : Expr;
internal sealed record GetAttrExpr(Expr Target, string Name) : Expr;
internal sealed record GetItemExpr(Expr Target, Expr Subscript) : Expr;
internal sealed record CallExpr(Expr Target, List<CallArg> Args) : Expr;
internal sealed record ListExpr(List<Expr> Items) : Expr;
internal sealed record TupleExpr(List<Expr> Items) : Expr;
internal sealed record MapExpr(List<Expr> Keys, List<Expr> Values) : Expr;

internal enum ArgKind { Pos, Kwarg, PosSplat, KwargSplat }
internal sealed record CallArg(ArgKind Kind, Expr Value, string? Name = null);

internal abstract record Stmt;
internal sealed record TemplateStmt(List<Stmt> Children) : Stmt
{
    /// <summary>The template's blocks by name (codegen's blocks map: every block statement, at any depth).</summary>
    public Dictionary<string, BlockStmt> Blocks { get; init; } = new(StringComparer.Ordinal);
}
internal sealed record EmitRawStmt(string Raw) : Stmt;
internal sealed record EmitExprStmt(Expr Expr) : Stmt;
internal sealed record ForLoopStmt(Expr Target, Expr Iter, Expr? FilterExpr, bool Recursive, List<Stmt> Body, List<Stmt> ElseBody) : Stmt;
internal sealed record IfCondStmt(Expr Expr, List<Stmt> TrueBody, List<Stmt> FalseBody) : Stmt;
internal sealed record WithBlockStmt(List<(Expr Target, Expr Expr)> Assignments, List<Stmt> Body) : Stmt;
internal sealed record SetStmt(Expr Target, Expr Expr) : Stmt;
internal sealed record SetBlockStmt(Expr Target, Expr? Filter, List<Stmt> Body) : Stmt;
internal sealed record AutoEscapeStmt(Expr Enabled, List<Stmt> Body) : Stmt;
internal sealed record FilterBlockStmt(Expr Filter, List<Stmt> Body) : Stmt;
internal sealed record BlockStmt(string Name, List<Stmt> Body, bool Required = false) : Stmt;
internal sealed record MacroStmt(string Name, List<Expr> Args, List<Expr> Defaults, List<Stmt> Body) : Stmt;
internal sealed record CallBlockStmt(CallExpr Call, MacroStmt MacroDecl) : Stmt;
internal sealed record DoStmt(CallExpr Call) : Stmt;
internal sealed record ExtendsStmt(Expr Name) : Stmt;
internal sealed record IncludeStmt(Expr Name, bool IgnoreMissing) : Stmt;
internal sealed record ImportStmt(Expr Expr, Expr Name) : Stmt;
internal sealed record FromImportStmt(Expr Expr, List<(Expr Name, Expr? Alias)> Names) : Stmt;

internal sealed class JinjaParser
{
    private static readonly HashSet<string> ReservedNames = ["true", "True", "false", "False", "none", "None", "loop", "self"];

    private readonly List<Token> _tokens;
    private int _pos;
    private int _depth;
    private bool _inMacro;
    private readonly Dictionary<string, BlockStmt> _blocks = new(StringComparer.Ordinal);

    private JinjaParser(List<Token> tokens) => _tokens = tokens;

    public static TemplateStmt Parse(string source, JinjaSyntax syntax)
    {
        var p = new JinjaParser(JinjaLexer.Tokenize(source, syntax));
        var body = p.Subparse(_ => false);
        return new TemplateStmt(body) { Blocks = p._blocks };
    }

    private Token? Current => _pos < _tokens.Count ? _tokens[_pos] : null;

    private Token? Next() => _pos < _tokens.Count ? _tokens[_pos++] : null;

    private bool Matches(TokKind k) => Current is Token t && t.Kind == k;
    private bool MatchesIdent(string name) => Current is Token t && t.Kind == TokKind.Ident && t.Text == name;

    private bool Skip(TokKind k)
    {
        if (!Matches(k)) return false;
        _pos++;
        return true;
    }

    private bool SkipIdent(string name)
    {
        if (!MatchesIdent(name)) return false;
        _pos++;
        return true;
    }

    private static string Describe(Token t) => t.Kind switch
    {
        TokKind.TemplateData => "template-data",
        TokKind.VariableStart => "start of variable block",
        TokKind.VariableEnd => "end of variable block",
        TokKind.BlockStart => "start of block",
        TokKind.BlockEnd => "end of block",
        TokKind.Ident => $"`{t.Text}`",
        TokKind.Str => "string",
        TokKind.Int => "integer",
        TokKind.Float => "float",
        _ => $"`{t.Text}`",
    };

    private Token Expect(TokKind k, string expected)
    {
        var t = Next();
        if (t is null) throw JinjaException.Syntax($"unexpected end of input, expected {expected}");
        if (t.Value.Kind != k) throw JinjaException.Syntax($"unexpected {Describe(t.Value)}, expected {expected}");
        return t.Value;
    }

    private void ExpectIdent(string name) => ExpectIdent(name, name);

    private void ExpectIdent(string name, string expected)
    {
        var t = Next();
        if (t is null) throw JinjaException.Syntax($"unexpected end of input, expected {expected}");
        if (t.Value.Kind != TokKind.Ident || t.Value.Text != name) throw JinjaException.Syntax($"unexpected {Describe(t.Value)}, expected {expected}");
    }

    private void Guard()
    {
        if (++_depth > 150) throw JinjaException.Syntax("template exceeds maximum recursion limits");
    }

    // --------------------------------------------------------------------------------------------- expressions

    public Expr ParseExpr()
    {
        Guard();
        try { return ParseIfExpr(); }
        finally { _depth--; }
    }

    private Expr ParseExprNoIf() => ParseOr();

    private Expr ParseIfExpr()
    {
        var expr = ParseOr();
        while (SkipIdent("if"))
        {
            var test = ParseOr();
            Expr? falseExpr = SkipIdent("else") ? ParseIfExpr() : null;
            expr = new IfExpr(test, expr, falseExpr);
        }
        return expr;
    }

    private Expr ParseOr()
    {
        var left = ParseAnd();
        while (SkipIdent("or")) left = new BinExpr("or", left, ParseAnd());
        return left;
    }

    private Expr ParseAnd()
    {
        var left = ParseNot();
        while (SkipIdent("and")) left = new BinExpr("and", left, ParseNot());
        return left;
    }

    private Expr ParseNot()
    {
        if (SkipIdent("not")) return new UnaryExpr("not", ParseNot());
        return ParseCompare();
    }

    private Expr ParseCompare()
    {
        var expr = ParseMath1();
        var ops = new List<(string, Expr)>();
        while (true)
        {
            string op;
            if (Current is not Token t) break;
            switch (t.Kind)
            {
                case TokKind.Eq: op = "=="; break;
                case TokKind.Ne: op = "!="; break;
                case TokKind.Lt: op = "<"; break;
                case TokKind.Lte: op = "<="; break;
                case TokKind.Gt: op = ">"; break;
                case TokKind.Gte: op = ">="; break;
                case TokKind.Ident when t.Text == "in": op = "in"; break;
                case TokKind.Ident when t.Text == "not":
                    _pos++;
                    ExpectIdent("in");
                    op = "not in";
                    break;
                default: goto done;
            }
            if (op != "not in") _pos++;
            ops.Add((op, ParseMath1()));
        }
    done:
        if (ops.Count == 0) return expr;
        if (ops.Count == 1)
        {
            var (op, rhs) = ops[0];
            if (op == "not in") return new UnaryExpr("not", new BinExpr("in", expr, rhs));
            return new BinExpr(op, expr, rhs);
        }
        return new CompareExpr(expr, ops);
    }

    private Expr ParseMath1()
    {
        var left = ParseConcat();
        while (Current is Token t && t.Kind is TokKind.Plus or TokKind.Minus)
        {
            _pos++;
            left = new BinExpr(t.Kind == TokKind.Plus ? "+" : "-", left, ParseConcat());
        }
        return left;
    }

    private Expr ParseConcat()
    {
        var left = ParseMath2();
        while (Skip(TokKind.Tilde)) left = new BinExpr("~", left, ParseMath2());
        return left;
    }

    private Expr ParseMath2()
    {
        var left = ParsePow();
        while (Current is Token t && t.Kind is TokKind.Mul or TokKind.Div or TokKind.FloorDiv or TokKind.Mod)
        {
            _pos++;
            string op = t.Kind switch { TokKind.Mul => "*", TokKind.Div => "/", TokKind.FloorDiv => "//", _ => "%" };
            left = new BinExpr(op, left, ParsePow());
        }
        return left;
    }

    private Expr ParsePow()
    {
        var left = ParseUnary();
        while (Skip(TokKind.Pow)) left = new BinExpr("**", left, ParseUnary());
        return left;
    }

    private Expr ParseUnaryOnly()
    {
        if (!Matches(TokKind.Minus)) return ParsePrimary();
        _pos++;
        var operand = ParseUnaryOnly();
        operand = ParsePostfix(operand);
        return new UnaryExpr("neg", operand);
    }

    private Expr ParseUnary()
    {
        var expr = ParseUnaryOnly();
        expr = ParsePostfix(expr);
        return ParseFilterExpr(expr);
    }

    private Expr ParsePostfix(Expr expr)
    {
        while (true)
        {
            if (Skip(TokKind.Dot))
            {
                var t = Next() ?? throw JinjaException.Syntax("unexpected end of input, expected identifier or integer");
                if (t.Kind == TokKind.Ident) expr = new GetAttrExpr(expr, t.Text);
                else if (t.Kind == TokKind.Int) expr = new GetItemExpr(expr, new ConstExpr(JinjaValue.FromInt(t.Int)));
                else throw JinjaException.Syntax($"unexpected {Describe(t)}, expected identifier or integer");
            }
            else if (Skip(TokKind.BracketOpen))
            {
                Expr? start = null, stop = null, step = null;
                bool isSlice = false;
                if (!Matches(TokKind.Colon)) start = ParseExpr();
                if (Skip(TokKind.Colon))
                {
                    isSlice = true;
                    if (!Matches(TokKind.BracketClose) && !Matches(TokKind.Colon)) stop = ParseExpr();
                    if (Skip(TokKind.Colon) && !Matches(TokKind.BracketClose)) step = ParseExpr();
                }
                Expect(TokKind.BracketClose, "`]`");
                if (!isSlice) expr = new GetItemExpr(expr, start ?? throw JinjaException.Syntax("empty subscript"));
                else expr = new SliceExpr(expr, start, stop, step);
            }
            else if (Matches(TokKind.ParenOpen))
            {
                expr = new CallExpr(expr, ParseArgs());
            }
            else break;
        }
        return expr;
    }

    private string ParseFilterTestName()
    {
        string name = Expect(TokKind.Ident, "identifier").Text;
        var sb = new StringBuilder(name);
        while (Skip(TokKind.Dot)) sb.Append('.').Append(Expect(TokKind.Ident, "identifier").Text);
        return sb.ToString();
    }

    private Expr ParseFilterExpr(Expr expr)
    {
        while (true)
        {
            if (Skip(TokKind.Pipe))
            {
                string name = ParseFilterTestName();
                var args = Matches(TokKind.ParenOpen) ? ParseArgs() : [];
                expr = new FilterExpr(name, expr, args);
            }
            else if (SkipIdent("is"))
            {
                bool negated = SkipIdent("not");
                string name = ParseFilterTestName();
                List<CallArg> args;
                if (Matches(TokKind.ParenOpen)) args = ParseArgs();
                else if (Current is Token t
                         && t.Kind is TokKind.Ident or TokKind.Str or TokKind.Int or TokKind.Float or TokKind.Plus or TokKind.Minus
                             or TokKind.BracketOpen or TokKind.BraceOpen
                         && !(t.Kind == TokKind.Ident && t.Text is "and" or "or" or "else" or "is"))
                {
                    var e = ParseUnaryOnly();
                    e = ParsePostfix(e);
                    args = [new CallArg(ArgKind.Pos, e)];
                }
                else args = [];
                expr = new TestExpr(name, expr, args);
                if (negated) expr = new UnaryExpr("not", expr);
            }
            else break;
        }
        return expr;
    }

    private List<CallArg> ParseArgs()
    {
        var args = new List<CallArg>();
        bool hasKwargs = false;
        Expect(TokKind.ParenOpen, "`(`");
        while (true)
        {
            if (Skip(TokKind.ParenClose)) break;
            if (args.Count > 0 || hasKwargs)
            {
                Expect(TokKind.Comma, "`,`");
                if (Skip(TokKind.ParenClose)) break;
            }
            int argType = Skip(TokKind.Pow) ? 2 : Skip(TokKind.Mul) ? 1 : 0;
            var expr = ParseExpr();
            if (argType == 0)
            {
                if (expr is VarExpr v && Skip(TokKind.Assign))
                {
                    hasKwargs = true;
                    args.Add(new CallArg(ArgKind.Kwarg, ParseExpr(), v.Id));
                }
                else if (hasKwargs) throw JinjaException.Syntax("non-keyword arg after keyword arg");
                else args.Add(new CallArg(ArgKind.Pos, expr));
            }
            else if (argType == 1) args.Add(new CallArg(ArgKind.PosSplat, expr));
            else
            {
                args.Add(new CallArg(ArgKind.KwargSplat, expr));
                hasKwargs = true;
            }
            if (args.Count > 2000) throw JinjaException.Syntax("Too many arguments in function call");
        }
        return args;
    }

    private Expr ParsePrimary()
    {
        Guard();
        try { return ParsePrimaryImpl(); }
        finally { _depth--; }
    }

    private Expr ParsePrimaryImpl()
    {
        var t = Next() ?? throw JinjaException.Syntax("unexpected end of input, expected expression");
        switch (t.Kind)
        {
            case TokKind.Ident:
                return t.Text switch
                {
                    "true" or "True" => new ConstExpr(JinjaValue.True),
                    "false" or "False" => new ConstExpr(JinjaValue.False),
                    "none" or "None" => new ConstExpr(JinjaValue.None),
                    _ => new VarExpr(t.Text),
                };
            case TokKind.Str:
            {
                var sb = new StringBuilder(t.Text);
                while (Current is Token n && n.Kind == TokKind.Str)
                {
                    sb.Append(n.Text);
                    _pos++;
                }
                return new ConstExpr(JinjaValue.FromString(sb.ToString()));
            }
            case TokKind.Int: return new ConstExpr(JinjaValue.FromInt(t.Int));
            case TokKind.Float: return new ConstExpr(JinjaValue.FromFloat(t.Float));
            case TokKind.ParenOpen: return ParseTupleOrExpression();
            case TokKind.BracketOpen: return ParseListExpr();
            case TokKind.BraceOpen: return ParseMapExpr();
            default: throw JinjaException.Syntax($"unexpected {Describe(t)}");
        }
    }

    private Expr ParseListExpr()
    {
        var items = new List<Expr>();
        while (true)
        {
            if (Skip(TokKind.BracketClose)) break;
            if (items.Count > 0)
            {
                Expect(TokKind.Comma, "`,`");
                if (Skip(TokKind.BracketClose)) break;
            }
            items.Add(ParseExpr());
        }
        return new ListExpr(items);
    }

    private Expr ParseMapExpr()
    {
        var keys = new List<Expr>();
        var values = new List<Expr>();
        while (true)
        {
            if (Skip(TokKind.BraceClose)) break;
            if (keys.Count > 0)
            {
                Expect(TokKind.Comma, "`,`");
                if (Skip(TokKind.BraceClose)) break;
            }
            keys.Add(ParseExpr());
            Expect(TokKind.Colon, "`:`");
            values.Add(ParseExpr());
        }
        return new MapExpr(keys, values);
    }

    private Expr ParseTupleOrExpression()
    {
        if (Skip(TokKind.ParenClose)) return new TupleExpr([]);
        var expr = ParseExpr();
        if (Matches(TokKind.Comma))
        {
            var items = new List<Expr> { expr };
            while (true)
            {
                if (Skip(TokKind.ParenClose)) break;
                Expect(TokKind.Comma, "`,`");
                if (Skip(TokKind.ParenClose)) break;
                items.Add(ParseExpr());
            }
            return new TupleExpr(items);
        }
        Expect(TokKind.ParenClose, "`)`");
        return expr;
    }

    // --------------------------------------------------------------------------------------------- statements

    private List<Stmt> Subparse(Func<Token, bool> endCheck)
    {
        var rv = new List<Stmt>();
        while (Next() is Token t)
        {
            switch (t.Kind)
            {
                case TokKind.TemplateData:
                    rv.Add(new EmitRawStmt(t.Text));
                    break;
                case TokKind.VariableStart:
                    rv.Add(new EmitExprStmt(ParseExpr()));
                    Expect(TokKind.VariableEnd, "end of variable block");
                    break;
                case TokKind.BlockStart:
                    if (Current is not Token kw) throw JinjaException.Syntax("unexpected end of input, expected keyword");
                    if (endCheck(kw)) return rv;
                    rv.Add(ParseStmt());
                    Expect(TokKind.BlockEnd, "end of block");
                    break;
                default:
                    throw JinjaException.Syntax($"unexpected {Describe(t)}");
            }
        }
        return rv;
    }

    private static Func<Token, bool> EndsWith(params string[] names) => t => t.Kind == TokKind.Ident && Array.IndexOf(names, t.Text) >= 0;

    private Stmt ParseStmt()
    {
        Guard();
        try { return ParseStmtUnprotected(); }
        finally { _depth--; }
    }

    private Stmt ParseStmtUnprotected()
    {
        var t = Next() ?? throw JinjaException.Syntax("unexpected end of input, expected block keyword");
        if (t.Kind != TokKind.Ident) throw JinjaException.Syntax($"unknown {Describe(t)}, expected statement");
        switch (t.Text)
        {
            case "for": return ParseFor();
            case "if": return ParseIfCond();
            case "with": return ParseWith();
            case "set": return ParseSet();
            case "autoescape":
            {
                var enabled = ParseExpr();
                Expect(TokKind.BlockEnd, "end of block");
                var body = Subparse(EndsWith("endautoescape"));
                _pos++;
                return new AutoEscapeStmt(enabled, body);
            }
            case "filter":
            {
                var filter = ParseFilterChain();
                Expect(TokKind.BlockEnd, "end of block");
                var body = Subparse(EndsWith("endfilter"));
                _pos++;
                return new FilterBlockStmt(filter, body);
            }
            case "block":
                return ParseBlock();
            case "macro": return ParseMacro();
            case "call": return ParseCallBlock();
            case "do":
            {
                var e = ParseExpr();
                if (e is not CallExpr call) throw JinjaException.Syntax("expected call expression in call block, got " + Describe(e));
                return new DoStmt(call);
            }
            case "extends": return new ExtendsStmt(ParseExpr());
            case "include": return ParseInclude();
            case "import": return ParseImport();
            case "from": return ParseFromImport();
            default:
                throw JinjaException.Syntax($"unknown statement {t.Text}");
        }
    }

    /// <summary>Expr::description.</summary>
    private static string Describe(Expr e) => e switch
    {
        VarExpr => "variable",
        ConstExpr => "constant",
        CallExpr => "call",
        ListExpr => "list literal",
        TupleExpr => "tuple literal",
        MapExpr => "map literal",
        TestExpr => "test expression",
        FilterExpr => "filter expression",
        _ => "expression",
    };

    /// <summary>Parser::parse_block.</summary>
    private BlockStmt ParseBlock()
    {
        if (_inMacro) throw JinjaException.Syntax("block tags in macros are not allowed");
        string name = Expect(TokKind.Ident, "identifier").Text;
        SkipIdent("scoped");
        bool required = SkipIdent("required");
        if (_blocks.ContainsKey(name)) throw JinjaException.Syntax($"block '{name}' defined twice");
        _blocks[name] = null!;
        Expect(TokKind.BlockEnd, "end of block");
        var body = Subparse(EndsWith("endblock"));
        _pos++;
        if (required && !body.All(st => st is EmitRawStmt raw && raw.Raw.Trim().Length == 0))
            throw JinjaException.Syntax("Required blocks can only contain comments or whitespace");
        if (Current is Token n && n.Kind == TokKind.Ident)
        {
            if (n.Text != name) throw JinjaException.Syntax("mismatching name on block. Got `" + n.Text + "`, expected `" + name + "`");
            _pos++;
        }
        var block = new BlockStmt(name, body, required);
        _blocks[name] = block;
        return block;
    }

    /// <summary>Parser::parse_include.</summary>
    private IncludeStmt ParseInclude()
    {
        var name = ParseExpr();
        bool skippedContext = SkipContextMarker();
        bool ignoreMissing = false;
        if (SkipIdent("ignore"))
        {
            ExpectIdent("missing", "missing keyword");
            if (!skippedContext) SkipContextMarker();
            ignoreMissing = true;
        }
        return new IncludeStmt(name, ignoreMissing);
    }

    /// <summary>Parser::parse_import.</summary>
    private ImportStmt ParseImport()
    {
        var expr = ParseExpr();
        ExpectIdent("as", "as");
        var name = ParseExpr();
        SkipContextMarker();
        return new ImportStmt(expr, name);
    }

    /// <summary>Parser::parse_from_import.</summary>
    private FromImportStmt ParseFromImport()
    {
        var expr = ParseExpr();
        var names = new List<(Expr, Expr?)>();
        ExpectIdent("import", "import");
        while (true)
        {
            if (SkipContextMarker() || Matches(TokKind.BlockEnd)) break;
            if (names.Count > 0) Expect(TokKind.Comma, "`,`");
            if (SkipContextMarker() || Matches(TokKind.BlockEnd)) break;
            var name = ParseAssignName(false);
            if (name is VarExpr v && v.Id.StartsWith('_')) throw JinjaException.Syntax("names starting with an underline can not be imported");
            Expr? alias = SkipIdent("as") ? ParseAssignName(false) : null;
            names.Add((name, alias));
        }
        return new FromImportStmt(expr, names);
    }

    /// <summary>Parser::skip_context_marker: `with context` / `without context` (no meaning in minijinja).</summary>
    private bool SkipContextMarker()
    {
        if (SkipIdent("with") || SkipIdent("without"))
        {
            ExpectIdent("context", "context");
            return true;
        }
        return false;
    }

    private Expr ParseAssignName(bool dotted)
    {
        var t = Expect(TokKind.Ident, "identifier");
        if (ReservedNames.Contains(t.Text)) throw JinjaException.Syntax($"cannot assign to reserved variable name {t.Text}");
        Expr rv = new VarExpr(t.Text);
        if (dotted)
        {
            while (Skip(TokKind.Dot)) rv = new GetAttrExpr(rv, Expect(TokKind.Ident, "identifier").Text);
        }
        return rv;
    }

    private Expr ParseAssignment(bool dotted)
    {
        var items = new List<Expr>();
        bool isTuple = false;
        while (true)
        {
            if (items.Count > 0) Expect(TokKind.Comma, "`,`");
            if (Matches(TokKind.ParenClose) || Matches(TokKind.VariableEnd) || Matches(TokKind.BlockEnd) || MatchesIdent("in")) break;
            if (Skip(TokKind.ParenOpen))
            {
                var rv = ParseAssignment(dotted);
                Expect(TokKind.ParenClose, "`)`");
                items.Add(rv);
            }
            else items.Add(ParseAssignName(dotted));
            if (Matches(TokKind.Comma)) isTuple = true;
            else break;
        }
        if (!isTuple && items.Count == 1) return items[0];
        return new ListExpr(items);
    }

    private Stmt ParseFor()
    {
        var target = ParseAssignment(false);
        ExpectIdent("in");
        var iter = ParseExprNoIf();
        Expr? filter = SkipIdent("if") ? ParseExpr() : null;
        bool recursive = SkipIdent("recursive");
        Expect(TokKind.BlockEnd, "end of block");
        var body = Subparse(EndsWith("endfor", "else"));
        List<Stmt> elseBody = [];
        if (SkipIdent("else"))
        {
            Expect(TokKind.BlockEnd, "end of block");
            elseBody = Subparse(EndsWith("endfor"));
        }
        _pos++;
        return new ForLoopStmt(target, iter, filter, recursive, body, elseBody);
    }

    private IfCondStmt ParseIfCond()
    {
        var expr = ParseExprNoIf();
        Expect(TokKind.BlockEnd, "end of block");
        var trueBody = Subparse(EndsWith("endif", "else", "elif"));
        List<Stmt> falseBody = [];
        var t = Next();
        if (t is Token e && e.Kind == TokKind.Ident && e.Text == "else")
        {
            Expect(TokKind.BlockEnd, "end of block");
            falseBody = Subparse(EndsWith("endif"));
            _pos++;
        }
        else if (t is Token el && el.Kind == TokKind.Ident && el.Text == "elif")
        {
            falseBody = [ParseIfCond()];
        }
        return new IfCondStmt(expr, trueBody, falseBody);
    }

    private Stmt ParseWith()
    {
        var assignments = new List<(Expr, Expr)>();
        while (!Matches(TokKind.BlockEnd))
        {
            if (assignments.Count > 0) Expect(TokKind.Comma, "comma");
            Expr target;
            if (Skip(TokKind.ParenOpen))
            {
                target = ParseAssignment(false);
                Expect(TokKind.ParenClose, "`)`");
            }
            else target = ParseAssignName(false);
            Expect(TokKind.Assign, "assignment operator");
            assignments.Add((target, ParseExpr()));
        }
        Expect(TokKind.BlockEnd, "end of block");
        var body = Subparse(EndsWith("endwith"));
        _pos++;
        return new WithBlockStmt(assignments, body);
    }

    private Stmt ParseSet()
    {
        var target = ParseAssignment(true);
        if (Matches(TokKind.BlockEnd) || Matches(TokKind.Pipe))
        {
            Expr? filter = Skip(TokKind.Pipe) ? ParseFilterChain() : null;
            Expect(TokKind.BlockEnd, "end of block");
            var body = Subparse(EndsWith("endset"));
            _pos++;
            return new SetBlockStmt(target, filter, body);
        }
        Expect(TokKind.Assign, "assignment operator");
        var expr = ParseExpr();
        if (Skip(TokKind.Comma))
        {
            var items = new List<Expr> { expr };
            while (true)
            {
                if (Matches(TokKind.BlockEnd)) break;
                items.Add(ParseExpr());
                if (!Skip(TokKind.Comma)) break;
            }
            expr = new TupleExpr(items);
        }
        return new SetStmt(target, expr);
    }

    private Expr ParseFilterChain()
    {
        Expr? filter = null;
        while (!Matches(TokKind.BlockEnd))
        {
            if (filter is not null) Expect(TokKind.Pipe, "`|`");
            string name = ParseFilterTestName();
            var args = Matches(TokKind.ParenOpen) ? ParseArgs() : [];
            filter = new FilterExpr(name, filter, args);
        }
        return filter ?? throw JinjaException.Syntax("expected a filter");
    }

    private void ParseMacroArgsAndDefaults(List<Expr> args, List<Expr> defaults)
    {
        while (true)
        {
            if (Skip(TokKind.ParenClose)) break;
            if (args.Count > 0)
            {
                Expect(TokKind.Comma, "`,`");
                if (Skip(TokKind.ParenClose)) break;
            }
            args.Add(ParseAssignName(false));
            if (Skip(TokKind.Assign)) defaults.Add(ParseExpr());
            else if (defaults.Count > 0) Expect(TokKind.Assign, "`=`");
        }
    }

    private MacroStmt ParseMacroOrCallBlockBody(List<Expr> args, List<Expr> defaults, string? name)
    {
        Expect(TokKind.BlockEnd, "end of block");
        bool oldInMacro = _inMacro;
        _inMacro = true;
        var body = Subparse(t => t.Kind == TokKind.Ident && (name is not null ? t.Text == "endmacro" : t.Text == "endcall"));
        _inMacro = oldInMacro;
        _pos++;
        return new MacroStmt(name ?? "caller", args, defaults, body);
    }

    private Stmt ParseMacro()
    {
        string name = Expect(TokKind.Ident, "identifier").Text;
        Expect(TokKind.ParenOpen, "`(`");
        var args = new List<Expr>();
        var defaults = new List<Expr>();
        ParseMacroArgsAndDefaults(args, defaults);
        return ParseMacroOrCallBlockBody(args, defaults, name);
    }

    private Stmt ParseCallBlock()
    {
        var args = new List<Expr>();
        var defaults = new List<Expr>();
        if (Skip(TokKind.ParenOpen)) ParseMacroArgsAndDefaults(args, defaults);
        var e = ParseExpr();
        if (e is not CallExpr call) throw JinjaException.Syntax("expected call expression in call block, got " + Describe(e));
        var decl = ParseMacroOrCallBlockBody(args, defaults, null);
        return new CallBlockStmt(call, decl);
    }
}
