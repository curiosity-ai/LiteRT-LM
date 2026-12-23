// Port of runtime/components/prompt_template_noop_test.cc.
//
// Port note: the upstream test also copies, copy-assigns and moves the template and checks that a moved-from template
// has an empty source. PromptTemplate is an immutable reference type in the port (copies share it and there is no
// moved-from state), so those steps reduce to the copy keeping the source.
using LiteRT.LM.Components;
using Xunit;

namespace LiteRT.LM.Tests;

public sealed class PromptTemplateNoopTests
{
    [Fact]
    public void ApplyReturnsUnimplemented()
    {
        var promptTemplate = PromptTemplate.CreateNoop("{{ messages[0].content }}");
        Assert.Equal("{{ messages[0].content }}", promptTemplate.TemplateSource);
        Assert.False(promptTemplate.Capabilities.SupportsSingleTurn);

        PromptTemplate copy = promptTemplate;
        Assert.Equal("{{ messages[0].content }}", copy.TemplateSource);

        var input = new PromptTemplateInput();
        var e = Assert.Throws<LiteRtLmException>(() => promptTemplate.Apply(input));
        Assert.Equal(StatusCode.Unimplemented, e.Code);
        Assert.Equal(StatusCode.Unimplemented, Assert.Throws<LiteRtLmException>(() => promptTemplate.GetUndeclaredVariables()).Code);
    }

    [Fact]
    public void KeepsTheSourceUnedited()
    {
        // The noop template does not apply EditTemplateForMinijinja (that lives in the minijinja implementation).
        var promptTemplate = PromptTemplate.CreateNoop("{{ s.strip() }}{% if is_appending_to_prefill %}{% endif %}");
        Assert.Equal("{{ s.strip() }}{% if is_appending_to_prefill %}{% endif %}", promptTemplate.TemplateSource);
        Assert.False(promptTemplate.Capabilities.SupportsSingleTurn);
    }
}
