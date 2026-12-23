// Port of llguidance-1.9.1/src/logging.rs (Logger).

using System.Text;

namespace LiteRT.LM.LLGuidance;

public sealed class Logger
{
    private uint _effectiveLevel;
    private uint _bufferLevel;
    private uint _stderrLevel;
    private StringBuilder _buffer = new();

    // The buffer_level is used to determine the level of messages that are stored in a buffer in the sequence object.
    // The stderr_level is just for printing stuff out on stderr.
    // 0 - no output; 1 - warnings only; 2 - info output
    public Logger(uint bufferLevel, uint stderrLevel)
    {
        _bufferLevel = bufferLevel;
        _stderrLevel = stderrLevel;
        _effectiveLevel = Math.Max(bufferLevel, stderrLevel);
    }

    /// <summary>Clone with clean logs (like Rust's Clone impl).</summary>
    public Logger Clone() => new(_bufferLevel, _stderrLevel) { _effectiveLevel = _effectiveLevel };

    public void Warn(string s)
    {
        if (LevelEnabled(1))
        {
            WriteWarning("Warning: ");
            WriteWarning(s);
            WriteWarning("\n");
        }
    }

    public void Info(string s)
    {
        if (LevelEnabled(2))
        {
            WriteInfo(s);
            WriteInfo("\n");
        }
    }

    public void WriteWarning(string s) => WriteLevel(1, s);

    public void WriteInfo(string s) => WriteLevel(2, s);

    public void WriteBuffer(string s) => _buffer.Append(s);

    public void WriteLevel(uint level, string s)
    {
        if (_bufferLevel >= level) _buffer.Append(s);
        if (_stderrLevel >= level) Console.Error.Write(s);
    }

    public bool LevelEnabled(uint level) => level <= _effectiveLevel;

    public uint EffectiveLevel => _effectiveLevel;
    public uint BufferLevel => _bufferLevel;
    public uint StderrLevel => _stderrLevel;

    public void SetBufferLevel(uint bufferLevel)
    {
        _bufferLevel = bufferLevel;
        _effectiveLevel = Math.Max(_effectiveLevel, _bufferLevel);
    }

    public void SetStderrLevel(uint stderrLevel)
    {
        _stderrLevel = stderrLevel;
        _effectiveLevel = Math.Max(_effectiveLevel, _stderrLevel);
    }

    public string GetBuffer() => _buffer.ToString();

    public string GetAndClearLogs()
    {
        var s = _buffer.ToString();
        _buffer = new StringBuilder();
        return s;
    }
}
