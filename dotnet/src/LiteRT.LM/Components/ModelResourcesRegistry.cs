// Port of ModelResourcesRegistry of runtime/executor/executor_backend_registry.{h,cc}: model file formats that the
// engine loads with their own ModelResources, matched by a predicate on the model assets.
// Port notes: only the predicate (format name) registrations are ported; the extension / magic-bytes registrations
// are not (no format registers one). ModelResourcesHfDir registers itself when the registry is first used (upstream
// links it with alwayslink and a static registration).
using LiteRT.LM.Executor;

namespace LiteRT.LM.Components;

/// <summary>Port of <c>ModelResourcesRegistry</c>.</summary>
public sealed class ModelResourcesRegistry
{
    private sealed record Entry(string FormatName, Func<ModelAssets, bool> Matcher, Func<ModelAssets, ModelResources> Creator);

    private readonly object _mutex = new();
    private readonly List<Entry> _entries = [];

    private static readonly Lazy<ModelResourcesRegistry> LazyInstance = new(() =>
    {
        var registry = new ModelResourcesRegistry();
        // LITERT_LM_REGISTER_MODEL_RESOURCES(ModelResourcesHfDir::kFormatName, ...).
        registry.Register(ModelResourcesHfDir.FormatName, ModelResourcesHfDir.CanLoad, ModelResourcesHfDir.Create);
        return registry;
    });

    /// <summary>Port of <c>Instance</c>.</summary>
    public static ModelResourcesRegistry Instance => LazyInstance.Value;

    /// <summary>Port of <c>Register(format_name, matcher, creator)</c>: replaces an entry of the same name; invalid
    /// registrations are ignored.</summary>
    public void Register(string formatName, Func<ModelAssets, bool> matcher, Func<ModelAssets, ModelResources> creator)
    {
        if (formatName.Length == 0 || formatName[0] == '.') return;
        string lowerName = formatName.ToLowerInvariant();
        lock (_mutex)
        {
            int i = _entries.FindIndex(e => e.FormatName == lowerName);
            if (i >= 0) _entries[i] = new Entry(lowerName, matcher, creator);
            else _entries.Add(new Entry(lowerName, matcher, creator));
        }
    }

    /// <summary>Port of <c>TryRegister(format_name, matcher, creator)</c>.</summary>
    public void TryRegister(string formatName, Func<ModelAssets, bool> matcher, Func<ModelAssets, ModelResources> creator)
    {
        if (formatName.Length == 0) throw LiteRtLmException.InvalidArgument("Format name must not be empty.");
        if (formatName[0] == '.') throw LiteRtLmException.InvalidArgument($"Predicate format name must not start with '.': {formatName}");
        string lowerName = formatName.ToLowerInvariant();
        lock (_mutex)
        {
            if (_entries.Any(e => e.FormatName == lowerName))
                throw new LiteRtLmException(StatusCode.AlreadyExists, $"ModelResources loader already registered for format: {lowerName}");
            _entries.Add(new Entry(lowerName, matcher, creator));
        }
    }

    /// <summary>Port of <c>Unregister</c>.</summary>
    public void Unregister(string formatName)
    {
        if (formatName.Length == 0) throw LiteRtLmException.NotFound("No ModelResources loader registered for empty key.");
        string lowerKey = formatName.ToLowerInvariant();
        lock (_mutex)
        {
            if (_entries.RemoveAll(e => e.FormatName == lowerKey) > 0) return;
        }
        throw LiteRtLmException.NotFound($"No ModelResources loader registered for: {formatName}");
    }

    /// <summary>Port of <c>IsRegistered</c>.</summary>
    public bool IsRegistered(string formatName)
    {
        if (formatName.Length == 0 || formatName[0] == '.') return false;
        string lowerKey = formatName.ToLowerInvariant();
        lock (_mutex)
            return _entries.Any(e => e.FormatName == lowerKey);
    }

    private Entry? FindMatchingEntry(ModelAssets modelAssets)
    {
        Entry[] snapshot;
        lock (_mutex)
            snapshot = [.. _entries];
        foreach (var entry in snapshot)
            if (entry.Matcher(modelAssets)) return entry;
        return null;
    }

    /// <summary>Port of <c>CanLoad</c>.</summary>
    public bool CanLoad(ModelAssets modelAssets) => FindMatchingEntry(modelAssets) is not null;

    /// <summary>Port of <c>Create</c>.</summary>
    public ModelResources Create(ModelAssets modelAssets) =>
        (FindMatchingEntry(modelAssets) ?? throw LiteRtLmException.NotFound("No registered ModelResources loader matches the given ModelAssets."))
        .Creator(modelAssets);
}
