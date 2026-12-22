// Port of GetDefaultJinjaPromptTemplate (runtime/util/model_type_utils.cc): the fallback chat templates used when a
// model has `prompt_templates` but no `jinja_prompt_template`. The template texts are copied verbatim (generated from
// the C++ source).
using Litert.Lm.Proto;

namespace LiteRT.LM.Conversation;

internal static class DefaultPromptTemplates
{
    private const string FunctionGemma = """
{{ bos_token }}
{%- set ns = namespace(prev_message_type=None) -%}
{#- Tool Declarations -#}
{%- set loop_messages = messages -%}
{%- if tools or (messages and messages[0]['role'] == 'system') -%}
    {{- '<start_of_turn>developer\n' -}}
    {%- if messages and messages[0]['role'] == 'system' -%}
        {%- for item in messages[0]['content'] -%}
            {%- if item['type'] == 'text' -%}
                {{- item['text'] | trim -}}
            {%- endif -%}
        {%- endfor -%}
        {%- set loop_messages = messages[1:] -%}
        {%- if tools -%}
            {{- '\n\n' -}}
        {%- endif -%}
    {%- endif -%}
    {%- for tool in tools %}
        {{- '<start_function_declaration>' -}}
        {{- tool | trim }}
        {{- '<end_function_declaration>' -}}
    {%- endfor %}
    {{- '<end_of_turn>\n'}}
{%- endif %}
{#- Loop through messages. -#}
{%- for message in loop_messages -%}
    {%- if (message['role'] == 'assistant') -%}
        {#- Rename "assistant" to "model". -#}
        {%- set role = "model" -%}
    {%- else -%}
        {%- set role = message['role'] -%}
    {%- endif -%}
    {%- if role != 'tool' -%}
        {%- if ns.prev_message_type == 'tool_call' -%}
            {{ raise_exception("Tool call must be followed by a tool response.") }}
        {%- endif -%}
        {%- if ns.prev_message_type != 'tool_response' -%}
            {{- '<start_of_turn>' + role + '\n'}}
        {%- endif -%}
        {%- set ns.prev_message_type = None -%}
        {%- if 'content' in message -%}
            {%- for item in message['content'] -%}
                {%- if item['type'] == 'text' -%}
                    {{ item['text'] | trim }}
                {%- endif -%}
            {%- endfor -%}
            {%- set ns.prev_message_type = 'content' -%}
        {%- endif -%}
        {%- if 'tool_calls' in message and message['tool_calls'] and message['tool_calls'] is iterable -%}
            {#- Tool Calls -#}
            {%- for tool_call in message['tool_calls'] -%}
                {%- if 'function' in tool_call -%}
                    {%- set tool_call = tool_call['function'] -%}
                {%- endif -%}
                {{-  '<start_function_call>call:' + tool_call['name'] + '{' -}}
                {%- if 'arguments' in tool_call -%}
                    {%- for key in tool_call['arguments'] -%}
                        {{- key + ':' + tool_call['arguments'][key] -}}
                        {% if not loop.last %}
                            {{- ',' -}}
                        {% endif %}
                    {%- endfor %}
                {%- endif -%}
                {{- '}' + '<end_function_call>' -}}
            {%- endfor -%}
            {%- if loop.last -%}
                {{ '<start_function_response>' }}
            {%- endif -%}
            {%- set ns.prev_message_type = 'tool_call' -%}
        {%- endif -%}
    {%- else -%}
        {#- Tool Responses -#}
        {%- if 'content' in message -%}
            {%- for item in message['content'] -%}
                {%- if item['type'] == 'text' -%}
                    {{ '<start_function_response>response:' + item['text'] + '<end_function_response>' }}
                {%- else -%}
                    {{ raise_exception("Invalid content type for tool response.") }}
                {%- endif -%}
            {%- endfor -%}
        {%- endif -%}
        {%- set ns.prev_message_type = 'tool_response' -%}
    {%- endif -%}
    {%- if ns.prev_message_type not in ['tool_call', 'tool_response'] -%}
        {{ '<end_of_turn>\n' }}
    {%- endif -%}
{%- endfor -%}
{%- if add_generation_prompt -%}
    {%- if ns.prev_message_type == 'tool_call' -%}
        {{- '<start_function_response>' -}}
    {%- elif ns.prev_message_type != 'tool_response' -%}
        {{- '<start_of_turn>model\n' -}}
    {%- endif -%}
{%- endif -%}
""";

    private const string Gemma3 = """
{{ bos_token }}
{%- if messages and messages[0]['role'] == 'system' -%}
    {%- set first_user_prefix = messages[0]['content'][0]['text'] + '\n\n' -%}
    {%- set loop_messages = messages[1:] -%}
{%- else -%}
    {%- set first_user_prefix = "" -%}
    {%- set loop_messages = messages -%}
{%- endif -%}
{%- for message in loop_messages -%}
    {%- if (message['role'] == 'user') != (loop.index0 % 2 == 0) -%}
        {{ raise_exception("Conversation roles must alternate user/assistant/user/assistant/...") }}
    {%- endif -%}
    {%- if (message['role'] == 'assistant') -%}
        {%- set role = "model" -%}
    {%- else -%}
        {%- set role = message['role'] -%}
    {%- endif -%}
    {{ '<start_of_turn>' + role + '
' + (first_user_prefix if loop.first else "") }}
    {%- for item in message['content'] -%}
        {%- if item['type'] == 'image' -%}
            {{ '<start_of_image>' }}
        {%- elif item['type'] == 'text' -%}
            {{ item['text'] | trim }}
        {%- endif -%}
    {%- endfor -%}
    {{ '<end_of_turn>
' }}
{%- endfor -%}
{%- if add_generation_prompt -%}
    {{'<start_of_turn>model\n'}}
{%- endif -%}
""";

    private const string Gemma3N = """
{{ bos_token }}
{%- if tools %}
    {{- '<start_of_turn>system\n' }}
    {%- for tool in tools %}
        {{- tool | trim }}
        {{- "\n\n" }}
    {%- endfor %}
    {{- '<end_of_turn>\n'}}
{%- endif %}
{%- if messages and messages[0]['role'] == 'system' -%}
    {%- set first_user_prefix = messages[0]['content'][0]['text'] + '\n\n' -%}
    {%- set loop_messages = messages[1:] -%}
{%- else -%}
    {%- set first_user_prefix = "" -%}
    {%- set loop_messages = messages -%}
{%- endif -%}
{%- for message in loop_messages -%}
    {%- if (message['role'] == 'assistant') -%}
        {%- set role = "model" -%}
    {%- elif (message['role'] == 'tool') -%}
        {%- set is_tool = True -%}
        {%- set role = "user" -%}
    {%- else -%}
        {%- set role = message['role'] -%}
    {%- endif -%}
    {{ '<start_of_turn>' + role + '\n' + (first_user_prefix if loop.first else "") }}
    {%- if is_tool -%}
        {{ '```tool_outputs\n' }}
    {%- endif -%}
    {%- if 'content' in message -%}
        {%- for item in message['content'] -%}
            {%- if item['type'] == 'audio' -%}
                {{ '<audio_soft_token>' }}
            {%- elif item['type'] == 'image' -%}
                {{ '<image_soft_token>' }}
            {%- elif item['type'] == 'text' -%}
                {{ item['text'] | trim }}
            {%- endif -%}
            {%- if is_tool -%}
                {{ '\n' }}
            {%- endif -%}
        {%- endfor -%}
    {%- endif -%}
    {%- if is_tool -%}
        {{ '```' }}
        {%- set is_tool = False -%}
    {%- endif -%}
    {%- if 'tool_calls' in message -%}
        {{- '```tool_code\n' -}}
        {%- for tool_call in message['tool_calls'] -%}
            {%- if 'function' in tool_call -%}
                {%- set tool_call = tool_call['function'] -%}
            {%- endif -%}
            {{-  tool_call['name'] + '(' -}}
            {%- if 'arguments' in tool_call -%}
                {%- for key in tool_call['arguments'] -%}
                    {{- key + '=' + tool_call['arguments'][key] -}}
                    {% if not loop.last %}
                        {{- ', ' -}}
                    {% endif %}
                {%- endfor %}
            {{- ')\n' -}}
            {%- endif -%}
        {%- endfor -%}
        {{- '```' -}}
    {%- endif -%}
    {{ '<end_of_turn>\n' }}
{%- endfor -%}
{%- if add_generation_prompt -%}
    {{'<start_of_turn>model\n'}}
{%- endif -%}
""";

    // absl::Substitute formats: $0..$6 = user / model / system prefixes, user / model / system suffixes, model prefix.
    private const string FastVlmFormat = """
{{%- for message in messages -%}}{{%- if message.role == 'user' %}}{0}{{% elif message.role == 'assistant' %}}{1}{{% elif message.role == 'system' %}}{2}{{% endif -%}}{{%- for item in message['content'] %}}{{%- if item['type'] == 'text' %}}{{{{ item['text'] }}}}{{% elif item['type'] == 'image' -%}}<image_soft_token>{{%- elif item['type'] == 'audio' -%}}{{%- endif -%}}{{%- endfor -%}}{{%- if message.role == 'user' %}}{3}{{% elif message.role == 'assistant' %}}{4}{{% elif message.role == 'system' %}}{5}{{% endif -%}}{{%- endfor -%}}{{%- if add_generation_prompt %}}{6}{{% endif -%}}
""";

    private const string GenericFormat = """
{{%- for message in messages -%}}{{%- if message.role == 'user' %}}{0}{{% elif message.role == 'assistant' %}}{1}{{% elif message.role == 'system' %}}{2}{{% endif -%}}{{%- for item in message.content %}}{{%- if item.type == 'text' %}}{{{{ item.text }}}}{{% elif item.type == 'image' -%}}{{{{ '<start_of_image>' }}}}{{%- elif item.type == 'audio' -%}}{{{{ '<start_of_audio>' }}}}{{%- endif -%}}{{%- endfor -%}}{{%- if message.role == 'user' %}}{3}{{% elif message.role == 'assistant' %}}{4}{{% elif message.role == 'system' %}}{5}{{% endif -%}}{{%- endfor -%}}{{%- if add_generation_prompt %}}{6}{{% endif -%}}
""";

    private static string Fill(string format, PromptTemplates t) => string.Format(System.Globalization.CultureInfo.InvariantCulture, format,
        t.User?.Prefix ?? "", t.Model?.Prefix ?? "", t.System?.Prefix ?? "",
        t.User?.Suffix ?? "", t.Model?.Suffix ?? "", t.System?.Suffix ?? "", t.Model?.Prefix ?? "");

    public static string Get(PromptTemplates promptTemplates, LlmModelType modelType) => modelType.ModelTypeCase switch
    {
        LlmModelType.ModelTypeOneofCase.FunctionGemma => FunctionGemma,
        LlmModelType.ModelTypeOneofCase.Gemma3 => Gemma3,
        LlmModelType.ModelTypeOneofCase.Gemma3N => Gemma3N,
        LlmModelType.ModelTypeOneofCase.Minicpmv4 or LlmModelType.ModelTypeOneofCase.FastVlm => Fill(FastVlmFormat, promptTemplates),
        LlmModelType.ModelTypeOneofCase.Qwen3 or LlmModelType.ModelTypeOneofCase.Qwen2P5 or LlmModelType.ModelTypeOneofCase.GenericModel
            or LlmModelType.ModelTypeOneofCase.Gemma4 or LlmModelType.ModelTypeOneofCase.Qwen4 => Fill(GenericFormat, promptTemplates),
        LlmModelType.ModelTypeOneofCase.None => throw LiteRtLmException.InvalidArgument("LlmModelType is not set."),
        _ => throw LiteRtLmException.InvalidArgument("Unsupported model type for template."),
    };
}
