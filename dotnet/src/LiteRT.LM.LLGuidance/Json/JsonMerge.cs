// Port of llguidance-1.9.1/src/json/mod.rs (json_merge).

using System.Text.Json.Nodes;

namespace LiteRT.LM.LLGuidance.Json;

public static class JsonMerge
{
    /// <summary>Merge <paramref name="b"/> into <paramref name="a"/> (objects recursively; anything else replaces).
    /// Returns the merged value (a itself when it is an object).</summary>
    public static JsonNode? Merge(JsonNode? a, JsonNode? b)
    {
        if (a is JsonObject ao && b is JsonObject bo)
        {
            foreach (var (k, v) in bo)
            {
                ao.TryGetPropertyValue(k, out var existing);
                var merged = Merge(existing, v);
                if (existing != null && ReferenceEquals(existing, merged)) continue;
                if (ao.ContainsKey(k)) ao[k] = merged;
                else ao.Add(k, merged);
            }
            return ao;
        }
        return b?.DeepClone();
    }
}
