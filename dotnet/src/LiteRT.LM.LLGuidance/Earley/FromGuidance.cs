// Port of llguidance-1.9.1/src/earley/from_guidance.rs (CompileCtx, GrammarInit::to_internal / validate /
// to_cgrammar, compile_grammar).

using System.Diagnostics;
using LiteRT.LM.LLGuidance.Json;
using LiteRT.LM.LLGuidance.TokTrie;

namespace LiteRT.LM.LLGuidance.Earley;

public static class FromGuidance
{
    private sealed class CompileCtx
    {
        public GrammarBuilder? Builder;
        public readonly Dictionary<GrammarId, int> GrammarByIdx = [];
        public (SymIdx, LexemeClass)[] GrammarRoots = [];

        private (SymIdx, LexemeClass) RunOne(GrammarWithLexer input)
        {
            var builder = Builder!;
            Builder = null;

            GrammarResult res;
            if (input.LarkGrammar is { } lark)
            {
                if (input.HasJsonSchema) throw new LLGuidanceException("cannot have both lark_grammar and json_schema");
                res = Lark.LarkCompiler.LarkToLLGuidance(builder, lark);
            }
            else if (input.HasJsonSchema)
            {
                res = new JsonCompileOptions().JsonToLlgWithOverrides(builder, input.JsonSchema);
            }
            else
            {
                throw new LLGuidanceException("grammar must have either lark_grammar or json_schema");
            }

            res.Builder.CheckLimits();

            var grammarId = res.Builder.Grammar.SymProps(res.StartNode).GrammarId;

            // restore builder
            Builder = res.Builder;
            return (res.StartNode, grammarId);
        }

        public (Grammar, LexerSpec) Run(TopLevelGrammar input)
        {
            for (var idx = 0; idx < input.Grammars.Count; idx++)
            {
                var grm = input.Grammars[idx];
                if (grm.LarkGrammar == null && !grm.HasJsonSchema) throw new LLGuidanceException("grammar must have either lark_grammar or json_schema");
                if (grm.Name is { } n0)
                {
                    var n = new GrammarId(n0);
                    if (GrammarByIdx.ContainsKey(n)) throw new LLGuidanceException($"duplicate grammar name: {n}");
                    GrammarByIdx[n] = idx;
                }
            }

            for (var idx = 0; idx < input.Grammars.Count; idx++) GrammarRoots[idx] = RunOne(input.Grammars[idx]);

            var grammarByIdx = new Dictionary<GrammarId, (SymIdx, LexemeClass)>();
            foreach (var (k, v) in GrammarByIdx) grammarByIdx[k] = GrammarRoots[v];

            var builder = Builder!;
            var warnings = builder.GetWarnings();
            var grammar = builder.Grammar;
            var lexerSpec = builder.Regex.Spec;

            grammar.ResolveGrammarRefs(lexerSpec, grammarByIdx);

            if (lexerSpec.GrammarWarnings.Count != 0) throw new InvalidOperationException("assertion failed: lexer_spec.grammar_warnings.is_empty()");
            lexerSpec.GrammarWarnings = warnings;
            return (grammar, lexerSpec);
        }
    }

    public static (Grammar, LexerSpec) ToInternal(GrammarInit init, ITokenizerEnv? tokEnv, ParserLimits limits)
    {
        if (init.Internal is { } internalG) return internalG;
        var input = init.Serialized!;
        if (input.Grammars.Count == 0) throw new LLGuidanceException("empty grammars array");
        var builder = new GrammarBuilder(tokEnv, limits.Clone());
        var ctx = new CompileCtx
        {
            Builder = builder,
            GrammarRoots = Enumerable.Repeat((SymIdx.BOGUS, LexemeClass.ROOT), input.Grammars.Count).ToArray(),
        };
        return ctx.Run(input);
    }

    public static ValidationResult Validate(GrammarInit init, ITokenizerEnv? tokEnv, ParserLimits limits)
    {
        try
        {
            var (_, lexSpec) = ToInternal(init, tokEnv, limits);
            return ValidationResult.FromWarning(lexSpec.RenderWarnings());
        }
        catch (LLGuidanceException e)
        {
            return ValidationResult.FromError(e.Message);
        }
    }

    public static CGrammar ToCGrammar(GrammarInit init, ITokenizerEnv? tokEnv, Logger logger, ParserLimits limits, List<string> extraLexemes)
    {
        var t0 = Stopwatch.GetTimestamp();
        var (grammar, lexerSpec) = ToInternal(init, tokEnv, limits.Clone());
        lexerSpec.AddExtraLexemes(extraLexemes);
        return CompileGrammar(t0, grammar, lexerSpec, logger, limits);
    }

    private static CGrammar CompileGrammar(long t0, Grammar grammar, LexerSpec lexerSpec, Logger logger, ParserLimits limits)
    {
        var logGrammar = logger.LevelEnabled(3) || (logger.LevelEnabled(2) && grammar.IsSmall());
        if (logGrammar) logger.WriteInfo($"{lexerSpec}\n{grammar.ToString(lexerSpec)}\n\n");
        else if (logger.LevelEnabled(2)) logger.WriteInfo($"Grammar: (skipping body; log_level=3 will print it); {grammar.Stats()}\n");

        var t1 = Stopwatch.GetTimestamp();
        grammar = grammar.Optimize();

        if (logGrammar) logger.WriteInfo($"  == Optimize ==>\n{grammar.ToString(lexerSpec)}");
        else if (logger.LevelEnabled(2)) logger.WriteInfo($"  ==> {grammar.Stats()}\n");

        var grammars = grammar.Compile(lexerSpec, limits);

        if (logger.LevelEnabled(2))
            logger.WriteInfo($"build grammar: {Stopwatch.GetElapsedTime(t0, t1)}; optimize: {Stopwatch.GetElapsedTime(t1)}\n");

        return grammars;
    }
}
