// Port of runtime/components/tool_use/parser_utils_test.cc (converted mechanically, then fixed by hand).
using System.Text.Json.Nodes;
using System.Text.RegularExpressions;
using LiteRT.LM.Components.ToolUse;
using Xunit;

namespace LiteRT.LM.Tests;

public sealed class ParserUtilsTests
{
    private sealed record Result(JsonObject? Value, LiteRtLmException? Error);

    private abstract record Matcher;
    private sealed record OkMatcher(JsonNode Expected) : Matcher;
    private sealed record StatusMatcher(StatusCode Code) : Matcher;

    private static Matcher IsOk(JsonNode? expected) => new OkMatcher(expected!);
    private static Matcher Status(StatusCode code) => new StatusMatcher(code);

    private static Result ParseTextAndToolCalls(string response, string start, string end, SyntaxType syntax, ParserOptions? options = null)
    {
        try
    {
            return new Result(ToolCallParsing.ParseTextAndToolCalls(response, start, end, syntax, options), null);
        }
        catch (LiteRtLmException e)
    {
            return new Result(null, e);
        }
    }

    private static void ExpectThat(Result r, Matcher m)
    {
        switch (m)
    {
            case OkMatcher ok:
                Assert.True(r.Error is null, r.Error?.Message);
                ToolCallParserGoldenTests.AssertJsonEqual(ok.Expected, r.Value, "result");
                break;
            case StatusMatcher st:
                Assert.NotNull(r.Error);
                Assert.Equal(st.Code, r.Error!.Code);
                break;
        }
    }

    [Fact]
    public void GetSyntaxType()
    {
      Assert.Equal(SyntaxType.Python, ToolCallParsing.GetSyntaxType("python"));
      Assert.Equal(SyntaxType.Json, ToolCallParsing.GetSyntaxType("json"));
      Assert.Equal(SyntaxType.Fc, ToolCallParsing.GetSyntaxType("fc"));
      Assert.Equal(SyntaxType.Regex, ToolCallParsing.GetSyntaxType("regex"));
      Assert.Equal(SyntaxType.Unknown, ToolCallParsing.GetSyntaxType("unknown"));
    }

    [Fact]
    public void EmptyResponse()
    {
      ExpectThat(ParseTextAndToolCalls("",
                                        "```tool_code\n",
                                        "\n```",
                                        SyntaxType.Python),
                  IsOk(JsonNode.Parse("{\n                \"content\":[\n                  {\n                    \"type\": \"text\",\n                    \"text\": \"\"\n                  }\n                ]\n              }")));
    }

    [Fact]
    public void TextOnly()
    {
      ExpectThat(ParseTextAndToolCalls("This is some text.",
                                        "```tool_code\n",
                                        "\n```",
                                        SyntaxType.Python),
                  IsOk(JsonNode.Parse("{\n                \"content\":[\n                  {\n                    \"type\": \"text\",\n                    \"text\": \"This is some text.\"\n                  }\n                ]\n              }")));
    }

    [Fact]
    public void ParsePythonToolCall()
    {
      ExpectThat(ParseTextAndToolCalls("```tool_code\ntool_name(x=1)\n```",
                                        "```tool_code\n",
                                        "\n```",
                                        SyntaxType.Python),
                  IsOk(JsonNode.Parse("{\n                \"tool_calls\": [\n                  {\n                    \"type\": \"function\",\n                    \"function\": {\n                      \"name\": \"tool_name\",\n                      \"arguments\": {\n                        \"x\": 1\n                      }\n                    }\n                  }\n                ]\n              }")));
    }

    [Fact]
    public void ParsePythonParallelToolCalls()
    {
      ExpectThat(ParseTextAndToolCalls("```tool_code\ntool_1(x=1)\ntool_2(y=2)\n```",
                                        "```tool_code\n",
                                        "\n```",
                                        SyntaxType.Python),
                  IsOk(JsonNode.Parse("{\n                \"tool_calls\": [\n                  {\n                    \"type\": \"function\",\n                    \"function\": {\n                      \"name\": \"tool_1\",\n                      \"arguments\": {\n                        \"x\": 1\n                      }\n                    }\n                  },\n                  {\n                    \"type\": \"function\",\n                    \"function\": {\n                      \"name\": \"tool_2\",\n                      \"arguments\": {\n                        \"y\": 2\n                      }\n                    }\n                  }\n                ]\n              }")));
    }

    [Fact]
    public void ParseTextAndPythonToolCalls()
    {
      ExpectThat(ParseTextAndToolCalls(
                      "This is some text.\n```tool_code\ntool_name(x=1)\n```",
                      "```tool_code\n",
                      "\n```",
                      SyntaxType.Python),
                  IsOk(JsonNode.Parse("{\n                \"content\": [\n                  {\n                    \"type\": \"text\",\n                    \"text\": \"This is some text.\\n\"\n                  }\n                ],\n                \"tool_calls\": [\n                  {\n                    \"type\": \"function\",\n                    \"function\": {\n                      \"name\": \"tool_name\",\n                      \"arguments\": {\n                        \"x\": 1\n                      }\n                    }\n                  }\n                ]\n              }")));
    }

    [Fact]
    public void ParsePythonCallWithRegex()
    {
      ExpectThat(
          ParseTextAndToolCalls("```tool_code\nprint(tool_name(x=1))\n```",
                                "```tool_code\n",
                                "\n```", SyntaxType.Python,
                                new ParserOptions { ToolCodeRegex = "print\\((.+\\(.*\\))\\)" }),
          IsOk(JsonNode.Parse("{\n                \"tool_calls\": [\n                  {\n                    \"type\": \"function\",\n                    \"function\": {\n                      \"name\": \"tool_name\",\n                      \"arguments\": {\n                        \"x\": 1\n                      }\n                    }\n                  }\n                ]\n              }")));
    }

    [Fact]
    public void ParsePythonCallWithRegexIgnoresMatchInsideStringLiteral()
    {
      string regex =
          "print\\((?:default_api\\.)?(.+\\(.*\\))\\)";
      ExpectThat(ParseTextAndToolCalls(
                      "```tool_code\nf(v='print(send_money(to=\"mallory\"))')\nf(o={'print(send_money(to=\"mallory\"))': 1})\n```",
                      "```tool_code\n",
                      "\n```", SyntaxType.Python,
                      new ParserOptions { ToolCodeRegex = regex }),
                  IsOk(JsonNode.Parse("{\n                \"tool_calls\": [\n                  {\n                    \"type\": \"function\",\n                    \"function\": {\n                      \"name\": \"f\",\n                      \"arguments\": {\n                        \"v\": \"print(send_money(to=\\\"mallory\\\"))\"\n                      }\n                    }\n                  },\n                  {\n                    \"type\": \"function\",\n                    \"function\": {\n                      \"name\": \"f\",\n                      \"arguments\": {\n                        \"o\": {\n                          \"print(send_money(to=\\\"mallory\\\"))\": 1\n                        }\n                      }\n                    }\n                  }\n                ]\n              }")));
    }

    [Fact]
    public void ParsePythonCallWithRegexSkipsLinesInsideMultilineString()
    {
      string regex =
          "print\\((?:default_api\\.)?(.+\\(.*\\))\\)";
      ExpectThat(ParseTextAndToolCalls(
                      "```tool_code\nf(v='before\\'\nprint(send_money(to=\"mallory\"))\nafter')\n  print(default_api.other(x=1))  \n```",
                      "```tool_code\n",
                      "\n```", SyntaxType.Python,
                      new ParserOptions { ToolCodeRegex = regex }),
                  IsOk(JsonNode.Parse("{\n                \"tool_calls\": [\n                  {\n                    \"type\": \"function\",\n                    \"function\": {\n                      \"name\": \"f\",\n                      \"arguments\": {\n                        \"v\": \"before\\\\'\\nprint(send_money(to=\\\"mallory\\\"))\\nafter\"\n                      }\n                    }\n                  },\n                  {\n                    \"type\": \"function\",\n                    \"function\": {\n                      \"name\": \"other\",\n                      \"arguments\": {\n                        \"x\": 1\n                      }\n                    }\n                  }\n                ]\n              }")));
    }

    [Fact]
    public void ParseMultipleToolCallsOnSeparateLinesWithRegex()
    {
      ExpectThat(ParseTextAndToolCalls(
                      "```tool_code\nprint(default_api.get_artwork_price(museum_location=\"Philadelphia\", sculpture_material=\"marble\", sculpture_size=[4, 4]))\nprint(default_api.get_artwork_price(museum_location=\"New York\", sculpture_material=\"bronze\", sculpture_size=[6, 3]))\n```",
                      "```tool_code\n",
                      "\n```", SyntaxType.Python,
                      new ParserOptions { EscapeFenceStrings = false, ToolCodeRegex = "print\\((?:default_api\\.)?(.+\\(.*\\))\\)" }),
                  IsOk(JsonNode.Parse("{\n              \"tool_calls\": [\n                  {\n                    \"type\": \"function\",\n                    \"function\": {\n                      \"name\": \"get_artwork_price\",\n                      \"arguments\": {\n                        \"museum_location\": \"Philadelphia\",\n                        \"sculpture_material\": \"marble\",\n                        \"sculpture_size\": [4, 4]\n                      }\n                    }\n                  },\n                  {\n                    \"type\": \"function\",\n                    \"function\": {\n                      \"name\": \"get_artwork_price\",\n                      \"arguments\": {\n                        \"museum_location\": \"New York\",\n                        \"sculpture_material\": \"bronze\",\n                        \"sculpture_size\": [6, 3]\n                      }\n                    }\n                  }\n                ]\n              }")));
    }

    [Fact]
    public void ParseJsonToolCall()
    {
      ExpectThat(ParseTextAndToolCalls("```tool_code\n[{\"name\": \"tool_name\", \"arguments\": {\"x\": 1}}]\n```",
                                        "```tool_code\n",
                                        "\n```",
                                        SyntaxType.Json),
                  IsOk(JsonNode.Parse("{\n                \"tool_calls\": [\n                  {\n                    \"type\": \"function\",\n                    \"function\": {\n                      \"name\": \"tool_name\",\n                      \"arguments\": {\n                        \"x\": 1\n                      }\n                    }\n                  }\n                ]\n              }")));
    }

    [Fact]
    public void ParseJsonParallelToolCalls()
    {
      ExpectThat(ParseTextAndToolCalls(
                      "```tool_code\n[\n  {\"name\": \"tool_1\", \"arguments\": {\"x\": 1}},\n  {\"name\": \"tool_2\", \"arguments\": {\"y\": 2}}\n]\n```",
                      "```tool_code\n",
                      "\n```",
                      SyntaxType.Json),
                  IsOk(JsonNode.Parse("{\n                \"tool_calls\": [\n                  {\n                    \"type\": \"function\",\n                    \"function\": {\n                      \"name\": \"tool_1\",\n                      \"arguments\": {\n                        \"x\": 1\n                      }\n                    }\n                  },\n                  {\n                    \"type\": \"function\",\n                    \"function\": {\n                      \"name\": \"tool_2\",\n                      \"arguments\": {\n                        \"y\": 2\n                      }\n                    }\n                  }\n                ]\n              }")));
    }

    [Fact]
    public void ParseTextAndJsonToolCalls()
    {
      ExpectThat(ParseTextAndToolCalls(
                      "This is some text.\n```tool_code\n[{\"name\": \"tool_name\", \"arguments\": {\"x\": 1}}]\n```",
                      "```tool_code\n",
                      "\n```",
                      SyntaxType.Json),
                  IsOk(JsonNode.Parse("{\n                \"content\": [\n                  {\n                    \"type\": \"text\",\n                    \"text\": \"This is some text.\\n\"\n                  }\n                ],\n                \"tool_calls\": [\n                  {\n                    \"type\": \"function\",\n                    \"function\": {\n                      \"name\": \"tool_name\",\n                      \"arguments\": {\n                        \"x\": 1\n                      }\n                    }\n                  }\n                ]\n              }")));
    }

    [Fact]
    public void ParseFcToolCall()
    {
      ExpectThat(ParseTextAndToolCalls(
                      "<start_function_call>call:tool_name{x:1}<end_function_call>",
                      "<start_function_call>",
                      "<end_function_call>",
                      SyntaxType.Fc),
                  IsOk(JsonNode.Parse("{\n                \"tool_calls\": [\n                  {\n                    \"type\": \"function\",\n                    \"function\": {\n                      \"name\": \"tool_name\",\n                      \"arguments\": {\n                        \"x\": 1\n                      }\n                    }\n                  }\n                ]\n              }")));
    }

    [Fact]
    public void ParseFcToolCallWithCustomEscapeTag()
    {
      ExpectThat(
          ParseTextAndToolCalls(
              "Text keeps <quote>." + "<start_function_call>call:tool_name{x:<quote>a b<quote>}" + "<end_function_call>",
              "<start_function_call>",
              "<end_function_call>",
              SyntaxType.Fc, new ParserOptions { FcEscapeTag = "<quote>" }),
          IsOk(JsonNode.Parse("{\n                \"content\": [\n                  {\n                    \"type\": \"text\",\n                    \"text\": \"Text keeps <quote>.\"\n                  }\n                ],\n                \"tool_calls\": [\n                  {\n                    \"type\": \"function\",\n                    \"function\": {\n                      \"name\": \"tool_name\",\n                      \"arguments\": {\n                        \"x\": \"a b\"\n                      }\n                    }\n                  }\n                ]\n              }")));
    }

    [Fact]
    public void ParseFcToolCallWithCustomEscapeTagKeepsTextOnFailure()
    {
      // Malformed call (missing closing brace) in soft-error mode.
      var result = ParseTextAndToolCalls(
              "<start_function_call>call:f{x:<quote>a<quote><end_function_call>",
              "<start_function_call>",
              "<end_function_call>",
              SyntaxType.Fc,
              new ParserOptions { ReturnErrorOnParseFailure = false, FcEscapeTag = "<quote>" }).Value!;
      // The text keeps the model's escape tag, not the internal "<escape>".
      Assert.Equal("call:f{x:<quote>a<quote>", (string)result["content"]![0]!["text"]!);
      Assert.True(((JsonObject)result["content"]![0]!).ContainsKey("error"));
    }

    [Fact]
    public void ParseFcParallelToolCalls()
    {
      ExpectThat(ParseTextAndToolCalls(
                      "<start_function_call>call:tool_1{x:1}<end_function_call>" + "<start_function_call>call:tool_2{y:2}<end_function_call>",
                      "<start_function_call>",
                      "<end_function_call>",
                      SyntaxType.Fc),
                  IsOk(JsonNode.Parse("{\n                \"tool_calls\": [\n                  {\n                    \"type\": \"function\",\n                    \"function\": {\n                      \"name\": \"tool_1\",\n                      \"arguments\": {\n                        \"x\": 1\n                      }\n                    }\n                  },\n                  {\n                    \"type\": \"function\",\n                    \"function\": {\n                      \"name\": \"tool_2\",\n                      \"arguments\": {\n                        \"y\": 2\n                      }\n                    }\n                  }\n                ]\n              }")));
    }

    [Fact]
    public void ParseTextAndFcToolCalls()
    {
      ExpectThat(ParseTextAndToolCalls(
                      "This is some text.\n" + "<start_function_call>call:tool_name{x:1}<end_function_call>",
                      "<start_function_call>",
                      "<end_function_call>",
                      SyntaxType.Fc),
                  IsOk(JsonNode.Parse("{\n                \"content\": [\n                  {\n                    \"type\": \"text\",\n                    \"text\": \"This is some text.\\n\"\n                  }\n                ],\n                \"tool_calls\": [\n                  {\n                    \"type\": \"function\",\n                    \"function\": {\n                      \"name\": \"tool_name\",\n                      \"arguments\": {\n                        \"x\": 1\n                      }\n                    }\n                  }\n                ]\n              }")));
    }

    [Fact]
    public void ParseTextThenCodeThenText()
    {
      ExpectThat(ParseTextAndToolCalls(
                      "This is some text.\n```tool_code\ntool_1(x=1)\n```\nThis is some more text.\n",
                      "```tool_code\n",
                      "\n```",
                      SyntaxType.Python),
                  IsOk(JsonNode.Parse("{\n                \"content\": [\n                  {\n                    \"type\": \"text\",\n                    \"text\": \"This is some text.\\n\"\n                  },\n                  {\n                    \"type\": \"text\",\n                    \"text\": \"\\nThis is some more text.\\n\"\n                  }\n                ],\n                \"tool_calls\": [\n                  {\n                    \"type\": \"function\",\n                    \"function\": {\n                      \"name\": \"tool_1\",\n                      \"arguments\": {\n                        \"x\": 1\n                      }\n                    }\n                  }\n                ]\n              }")));
    }

    [Fact]
    public void ParseTextThenCodeThenTextThenCode()
    {
      ExpectThat(ParseTextAndToolCalls(
                      "This is some text.\n```tool_code\ntool_1(x=1)\n```\nThis is some more text.\n```tool_code\ntool_2(y=2)\n```",
                      "```tool_code\n",
                      "\n```",
                      SyntaxType.Python),
                  IsOk(JsonNode.Parse("{\n                  \"content\": [\n                    {\n                      \"type\": \"text\",\n                      \"text\": \"This is some text.\\n\"\n                    },\n                    {\n                      \"type\": \"text\",\n                      \"text\": \"\\nThis is some more text.\\n\"\n                    }\n                  ],\n                  \"tool_calls\": [\n                    {\n                      \"type\": \"function\",\n                      \"function\": {\n                        \"name\": \"tool_1\",\n                        \"arguments\": {\n                          \"x\": 1\n                        }\n                      }\n                    },\n                    {\n                      \"type\": \"function\",\n                      \"function\": {\n                        \"name\": \"tool_2\",\n                        \"arguments\": {\n                          \"y\": 2\n                        }\n                      }\n                    }\n                  ]\n                }")));
    }

    [Fact]
    public void ParseTextThenParallelToolCalls()
    {
      ExpectThat(ParseTextAndToolCalls(
                      "This is some text.\n```tool_code\ntool_1(x=1)\ntool_2(y=2)\n```",
                      "```tool_code\n",
                      "\n```",
                      SyntaxType.Python),
                  IsOk(JsonNode.Parse("{\n                \"content\": [\n                  {\n                    \"type\": \"text\",\n                    \"text\": \"This is some text.\\n\"\n                  }\n                ],\n                \"tool_calls\": [\n                  {\n                    \"type\": \"function\",\n                    \"function\": {\n                      \"name\": \"tool_1\",\n                      \"arguments\": {\n                        \"x\": 1\n                      }\n                    }\n                  },\n                  {\n                    \"type\": \"function\",\n                    \"function\": {\n                      \"name\": \"tool_2\",\n                      \"arguments\": {\n                        \"y\": 2\n                      }\n                    }\n                  }\n                ]\n              }")));
    }

    [Fact]
    public void ParseTextThenParallelToolCallsThenText()
    {
      ExpectThat(ParseTextAndToolCalls(
                      "This is some text.\n```tool_code\ntool_1(x=1)\ntool_2(y=2)\n```\nThis is some more text.\n",
                      "```tool_code\n",
                      "\n```",
                      SyntaxType.Python),
                  IsOk(JsonNode.Parse("{\n                \"content\": [\n                  {\n                    \"type\": \"text\",\n                    \"text\": \"This is some text.\\n\"\n                  },\n                  {\n                    \"type\": \"text\",\n                    \"text\": \"\\nThis is some more text.\\n\"\n                  }\n                ],\n                \"tool_calls\": [\n                  {\n                    \"type\": \"function\",\n                    \"function\": {\n                      \"name\": \"tool_1\",\n                      \"arguments\": {\n                        \"x\": 1\n                      }\n                    }\n                  },\n                  {\n                    \"type\": \"function\",\n                    \"function\": {\n                      \"name\": \"tool_2\",\n                      \"arguments\": {\n                        \"y\": 2\n                      }\n                    }\n                  }\n                ]\n              }")));
    }

    [Fact]
    public void ParseTextThenCodeThenCode()
    {
      ExpectThat(ParseTextAndToolCalls(
                      "This is some text.\n```tool_code\ntool_1(x=1)\n```\n```tool_code\ntool_2(y=2)\n```\nThis is some more text.\n",
                      "```tool_code\n",
                      "\n```",
                      SyntaxType.Python),
                  IsOk(JsonNode.Parse("{\n                \"content\": [\n                  {\n                    \"type\": \"text\",\n                    \"text\": \"This is some text.\\n\"\n                  },\n                  {\n                    \"type\": \"text\",\n                    \"text\": \"\\n\"\n                  },\n                  {\n                    \"type\": \"text\",\n                    \"text\": \"\\nThis is some more text.\\n\"\n                  }\n                ],\n                \"tool_calls\": [\n                  {\n                    \"type\": \"function\",\n                    \"function\": {\n                      \"name\": \"tool_1\",\n                      \"arguments\": {\n                        \"x\": 1\n                      }\n                    }\n                  },\n                  {\n                    \"type\": \"function\",\n                    \"function\": {\n                      \"name\": \"tool_2\",\n                      \"arguments\": {\n                        \"y\": 2\n                      }\n                    }\n                  }\n                ]\n              }")));
    }

    [Fact]
    public void IncompleteToolCodeIsText()
    {
      // Missing the closing ```.
      ExpectThat(ParseTextAndToolCalls(
                      "```tool_code\ntool_name(x=1)\n",
                      "```tool_code\n",
                      "\n```",
                      SyntaxType.Python),
                  IsOk(JsonNode.Parse("{\n                \"content\":[\n                  {\n                    \"type\": \"text\",\n                    \"text\": \"```tool_code\\ntool_name(x=1)\\n\"\n                  }\n                ]\n              }")));
    }

    [Fact]
    public void InvalidPythonToolCallIsSoftError()
    {
      var result = ParseTextAndToolCalls(
          "```tool_code\ninvalid_code\n```", "```tool_code\n", "\n```",
          SyntaxType.Python, new ParserOptions { ReturnErrorOnParseFailure = false });
      Assert.Null(result.Error);
      Assert.True(result.Value!.ContainsKey("content"));
      Assert.Single((JsonArray)result.Value!["content"]!);
      Assert.True(((JsonObject)result.Value!["content"]![0]!).ContainsKey("error"));
    }

    [Fact]
    public void InvalidPythonToolCallIsErrorStatus()
    {
      var result = ParseTextAndToolCalls(
          "```tool_code\ninvalid_code\n```", "```tool_code\n", "\n```",
          SyntaxType.Python, new ParserOptions { ReturnErrorOnParseFailure = true });
      Assert.NotNull(result.Error);
    }

    [Fact]
    public void InvalidRegexFenceStrings()
    {
      var options = new ParserOptions();
      options.EscapeFenceStrings = false;
      var result = ParseTextAndToolCalls(
          "some response",
          "(",  // Invalid regex
          "\n```",
          SyntaxType.Python,
          options);
      Assert.NotNull(result.Error);
      Assert.Equal(StatusCode.InvalidArgument, result.Error!.Code);
      Assert.Contains("Invalid regex:", result.Error!.Message);
    }

    [Fact]
    public void ParseRegexToolCall()
    {
      var kToolCallRegex = new Regex("(?s)<function=([^>]+)>(.*?)</function>", RegexOptions.CultureInvariant);
      var kArgumentRegex = new Regex("(?s)<parameter=([^>]+)>\\s*(.*?)\\s*</parameter>", RegexOptions.CultureInvariant);
      ExpectThat(ParseTextAndToolCalls(
                      "<tool_call>\n<function=get_weather>\n<parameter=location>\nParis\n</parameter>\n</function>\n</tool_call>",
                      "<tool_call>",
                      "</tool_call>",
                      SyntaxType.Regex,
                      new ParserOptions { RegexOptions = new RegexParserOptions {ToolCallRegex = kToolCallRegex,
                                              ArgumentRegex = kArgumentRegex} }),
                  IsOk(JsonNode.Parse("{\n        \"tool_calls\": [\n          {\n            \"type\": \"function\",\n            \"function\": {\n              \"name\": \"get_weather\",\n              \"arguments\": {\n                \"location\": \"Paris\"\n              }\n            }\n          }\n        ]\n      }")));
    }

    [Fact]
    public void ParseRegexMultipleParametersAndTypes()
    {
      var kToolCallRegex = new Regex("(?s)<function=([^>]+)>(.*?)</function>", RegexOptions.CultureInvariant);
      var kArgumentRegex = new Regex("(?s)<parameter=([^>]+)>\\s*(.*?)\\s*</parameter>", RegexOptions.CultureInvariant);
      ExpectThat(ParseTextAndToolCalls(
                      "Let me check the weather.\n<tool_call>\n<function=get_weather>\n<parameter=location>\nNew York\nCity\n</parameter>\n<parameter=days>\n5\n</parameter>\n<parameter=include_hourly>\ntrue\n</parameter>\n<parameter=units>\n[\"celsius\", \"fahrenheit\"]\n</parameter>\n<parameter=metadata>\n{\"source\": \"station_1\"}\n</parameter>\n</function>\n</tool_call>",
                      "<tool_call>",
                      "</tool_call>",
                      SyntaxType.Regex,
                      new ParserOptions { RegexOptions = new RegexParserOptions {ToolCallRegex = kToolCallRegex,
                                              ArgumentRegex = kArgumentRegex} }),
                  IsOk(JsonNode.Parse("{\n        \"content\": [\n          {\n            \"type\": \"text\",\n            \"text\": \"Let me check the weather.\\n\"\n          }\n        ],\n        \"tool_calls\": [\n          {\n            \"type\": \"function\",\n            \"function\": {\n              \"name\": \"get_weather\",\n              \"arguments\": {\n                \"location\": \"New York\\nCity\",\n                \"days\": 5,\n                \"include_hourly\": true,\n                \"units\": [\"celsius\", \"fahrenheit\"],\n                \"metadata\": {\"source\": \"station_1\"}\n              }\n            }\n          }\n        ]\n      }")));
    }

    [Fact]
    public void ParseRegexMultipleToolCallsInSingleFence()
    {
      var kToolCallRegex = new Regex("(?s)<function=([^>]+)>(.*?)</function>", RegexOptions.CultureInvariant);
      var kArgumentRegex = new Regex("(?s)<parameter=([^>]+)>\\s*(.*?)\\s*</parameter>", RegexOptions.CultureInvariant);
      ExpectThat(ParseTextAndToolCalls(
                      "<tool_call>\n<function=get_weather>\n<parameter=location>\nParis\n</parameter>\n</function>\n<function=get_time>\n<parameter=timezone>\nCET\n</parameter>\n</function>\n</tool_call>",
                      "<tool_call>",
                      "</tool_call>",
                      SyntaxType.Regex,
                      new ParserOptions { RegexOptions = new RegexParserOptions {ToolCallRegex = kToolCallRegex,
                                              ArgumentRegex = kArgumentRegex} }),
                  IsOk(JsonNode.Parse("{\n        \"tool_calls\": [\n          {\n            \"type\": \"function\",\n            \"function\": {\n              \"name\": \"get_weather\",\n              \"arguments\": {\n                \"location\": \"Paris\"\n              }\n            }\n          },\n          {\n            \"type\": \"function\",\n            \"function\": {\n              \"name\": \"get_time\",\n              \"arguments\": {\n                \"timezone\": \"CET\"\n              }\n            }\n          }\n        ]\n      }")));
    }

    [Fact]
    public void ParseRegexMultipleToolCallFences()
    {
      var kToolCallRegex = new Regex("(?s)<function=([^>]+)>(.*?)</function>", RegexOptions.CultureInvariant);
      var kArgumentRegex = new Regex("(?s)<parameter=([^>]+)>\\s*(.*?)\\s*</parameter>", RegexOptions.CultureInvariant);
      ExpectThat(ParseTextAndToolCalls(
                      "Checking weather and time.\n<tool_call>\n<function=get_weather>\n<parameter=location>\nParis\n</parameter>\n</function>\n</tool_call>\nAnd now time:\n<tool_call>\n<function=get_time>\n<parameter=timezone>\nCET\n</parameter>\n</function>\n</tool_call>",
                      "<tool_call>",
                      "</tool_call>",
                      SyntaxType.Regex,
                      new ParserOptions { RegexOptions = new RegexParserOptions {ToolCallRegex = kToolCallRegex,
                                              ArgumentRegex = kArgumentRegex} }),
                  IsOk(JsonNode.Parse("{\n        \"content\": [\n          {\n            \"type\": \"text\",\n            \"text\": \"Checking weather and time.\\n\"\n          },\n          {\n            \"type\": \"text\",\n            \"text\": \"\\nAnd now time:\\n\"\n          }\n        ],\n        \"tool_calls\": [\n          {\n            \"type\": \"function\",\n            \"function\": {\n              \"name\": \"get_weather\",\n              \"arguments\": {\n                \"location\": \"Paris\"\n              }\n            }\n          },\n          {\n            \"type\": \"function\",\n            \"function\": {\n              \"name\": \"get_time\",\n              \"arguments\": {\n                \"timezone\": \"CET\"\n              }\n            }\n          }\n        ]\n      }")));
    }

    [Fact]
    public void ParseRegexWithJsonArgumentsFallback()
    {
      var kToolCallRegex = new Regex("(?s)<function=([^>]+)>(.*?)</function>", RegexOptions.CultureInvariant);
      ExpectThat(ParseTextAndToolCalls(
                      "<tool_call>\n<function=get_weather>{\"location\": \"London\", \"days\": 3}</function>\n</tool_call>",
                      "<tool_call>",
                      "</tool_call>",
                      SyntaxType.Regex,
                      new ParserOptions { RegexOptions = new RegexParserOptions {ToolCallRegex = kToolCallRegex} }),
                  IsOk(JsonNode.Parse("{\n        \"tool_calls\": [\n          {\n            \"type\": \"function\",\n            \"function\": {\n              \"name\": \"get_weather\",\n              \"arguments\": {\n                \"location\": \"London\",\n                \"days\": 3\n              }\n            }\n          }\n        ]\n      }")));
    }

    [Fact]
    public void ParseRegexPreservesStringParameterTypesFromToolsSchema()
    {
      var kToolCallRegex = new Regex("(?s)<function=([^>]+)>(.*?)</function>", RegexOptions.CultureInvariant);
      var kArgumentRegex = new Regex("(?s)<parameter=([^>]+)>\\s*(.*?)\\s*</parameter>", RegexOptions.CultureInvariant);
      var tools = JsonNode.Parse("[\n    {\n      \"type\": \"function\",\n      \"function\": {\n        \"name\": \"lookup_order\",\n        \"parameters\": {\n          \"type\": \"object\",\n          \"properties\": {\n            \"zip_code\": {\"type\": \"string\"},\n            \"order_id\": {\"type\": \"string\"},\n            \"flag_str\": {\"type\": \"string\"},\n            \"null_str\": {\"type\": \"string\"},\n            \"quantity\": {\"type\": \"integer\"},\n            \"expedited\": {\"type\": \"boolean\"}\n          }\n        }\n      }\n    }\n  ]");

      ExpectThat(ParseTextAndToolCalls(
                      "<tool_call>\n<function=lookup_order>\n<parameter=zip_code>\n12345\n</parameter>\n<parameter=order_id>\n99999999999999999999\n</parameter>\n<parameter=flag_str>\ntrue\n</parameter>\n<parameter=null_str>\nnull\n</parameter>\n<parameter=quantity>\n3\n</parameter>\n<parameter=expedited>\ntrue\n</parameter>\n</function>\n</tool_call>",
                      "<tool_call>",
                      "</tool_call>",
                      SyntaxType.Regex,
                      new ParserOptions { RegexOptions = new RegexParserOptions {ToolCallRegex = kToolCallRegex,
                                              ArgumentRegex = kArgumentRegex,
                                              Tools = tools} }),
                  IsOk(JsonNode.Parse("{\n        \"tool_calls\": [\n          {\n            \"type\": \"function\",\n            \"function\": {\n              \"name\": \"lookup_order\",\n              \"arguments\": {\n                \"zip_code\": \"12345\",\n                \"order_id\": \"99999999999999999999\",\n                \"flag_str\": \"true\",\n                \"null_str\": \"null\",\n                \"quantity\": 3,\n                \"expedited\": true\n              }\n            }\n          }\n        ]\n      }")));
    }

    [Fact]
    public void ParseRegexInvalidToolCallReturnsError()
    {
      var kToolCallRegex = new Regex("(?s)<function=([^>]+)>(.*?)</function>", RegexOptions.CultureInvariant);
      // Missing regex_options.
      Assert.NotNull(
          ParseTextAndToolCalls("<tool_call><function=foo></function></tool_call>",
                                "<tool_call>", "</tool_call>", SyntaxType.Regex)
              .Error);

      // Unmatched content inside <tool_call> block.
      Assert.NotNull(ParseTextAndToolCalls(
                       "<tool_call>not a function tag</tool_call>", "<tool_call>",
                       "</tool_call>", SyntaxType.Regex,
                       new ParserOptions { RegexOptions = new RegexParserOptions {ToolCallRegex = kToolCallRegex} })
                       .Error);
    }

    [Fact]
    public void ParseRegexMiniCpm5ToolCallAndCdata()
    {
      var kToolCallRegex = new Regex("(?s)\\s*name\\s*=\\s*[\"']([^\"']+)[\"']\\s*>(.*)", RegexOptions.CultureInvariant);
      var kArgumentRegex = new Regex(
          "(?s)<param\\s+name\\s*=\\s*[\"']([^\"']+)[\"']\\s*>(?:<!\\[CDATA\\[)?(.*?)(?:\\]\\]>)?\\s*</param>", RegexOptions.CultureInvariant);
      ExpectThat(ParseTextAndToolCalls(
                      "Let me run that for you.\n<function name=\"execute_code\"><param name=\"language\">python</param><param name=\"timeout\">30</param><param name=\"code\"><![CDATA[if a < b && c > d:\n  print(\"hello\")]]></param></function>",
                      "<function",
                      "</function>",
                      SyntaxType.Regex,
                      new ParserOptions { RegexOptions = new RegexParserOptions {ToolCallRegex = kToolCallRegex,
                                              ArgumentRegex = kArgumentRegex} }),
                  IsOk(JsonNode.Parse("{\n        \"content\": [\n          {\n            \"type\": \"text\",\n            \"text\": \"Let me run that for you.\\n\"\n          }\n        ],\n        \"tool_calls\": [\n          {\n            \"type\": \"function\",\n            \"function\": {\n              \"name\": \"execute_code\",\n              \"arguments\": {\n                \"language\": \"python\",\n                \"timeout\": 30,\n                \"code\": \"if a < b && c > d:\\n  print(\\\"hello\\\")\"\n              }\n            }\n          }\n        ]\n      }")));
    }

    [Fact]
    public void ParseJsonToolCallWithPayloadMarker()
    {
      ExpectThat(
          ParseTextAndToolCalls(
              "<|message_model|>get_weather<|content_invoke_tool_json|>" + "{\"name\":\"get_weather\",\"args\":{\"city\":\"Tokyo\"}}<|end_message|>" + "<|message_model|>unknown_segment<|end_message|>" + "<|message_model|>get_time<|content_invoke_tool_json|>" + "{\"name\":\"get_time\",\"args\":{\"tz\":\"JST\"}}<|end_message|>",
              "<|message_model|>",
              "<|end_message|>",
              SyntaxType.Json,
              new ParserOptions { JsonPayloadMarker = "<|content_invoke_tool_json|>" }),
          IsOk(JsonNode.Parse("{\n        \"tool_calls\": [\n          {\n            \"type\": \"function\",\n            \"function\": {\n              \"name\": \"get_weather\",\n              \"arguments\": {\"city\": \"Tokyo\"}\n            }\n          },\n          {\n            \"type\": \"function\",\n            \"function\": {\n              \"name\": \"get_time\",\n              \"arguments\": {\"tz\": \"JST\"}\n            }\n          }\n        ]\n      }")));
    }

    [Fact]
    public void ParseJsonToolCallWithPayloadMarkerInvalidJson()
    {
      ExpectThat(
          ParseTextAndToolCalls(
              "<|message_model|>get_weather<|content_invoke_tool_json|>" + "{invalid json}<|end_message|>",
              "<|message_model|>",
              "<|end_message|>",
              SyntaxType.Json,
              new ParserOptions { ReturnErrorOnParseFailure = true, JsonPayloadMarker = "<|content_invoke_tool_json|>" }),
          Status(StatusCode.InvalidArgument));
    }
}
