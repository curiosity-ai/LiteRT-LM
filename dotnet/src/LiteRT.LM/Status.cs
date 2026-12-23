// absl::Status for the port: errors are exceptions that carry upstream's status code and message.
namespace LiteRT.LM;

/// <summary>The codes of <c>absl::StatusCode</c>.</summary>
public enum StatusCode
{
    Ok = 0,
    Cancelled = 1,
    Unknown = 2,
    InvalidArgument = 3,
    DeadlineExceeded = 4,
    NotFound = 5,
    AlreadyExists = 6,
    PermissionDenied = 7,
    ResourceExhausted = 8,
    FailedPrecondition = 9,
    Aborted = 10,
    OutOfRange = 11,
    Unimplemented = 12,
    Internal = 13,
    Unavailable = 14,
    DataLoss = 15,
    Unauthenticated = 16,
}

/// <summary>A failed LiteRT-LM operation (upstream returns a non-OK <c>absl::Status</c>).</summary>
public class LiteRtLmException(StatusCode code, string message, Exception? inner = null) : Exception(message, inner)
{
    public StatusCode Code { get; } = code;

    public static LiteRtLmException InvalidArgument(string message) => new(StatusCode.InvalidArgument, message);
    public static LiteRtLmException NotFound(string message) => new(StatusCode.NotFound, message);
    public static LiteRtLmException Internal(string message) => new(StatusCode.Internal, message);
    public static LiteRtLmException FailedPrecondition(string message) => new(StatusCode.FailedPrecondition, message);
    public static LiteRtLmException Unimplemented(string message) => new(StatusCode.Unimplemented, message);
    public static LiteRtLmException OutOfRange(string message) => new(StatusCode.OutOfRange, message);

    /// <summary>Port of <c>DependentTaskFailedError</c> (util/status_macros.h): an Internal error that marks a task
    /// skipped because a task it depends on failed (TaskState kDependentTaskFailed).</summary>
    public static LiteRtLmException DependentTaskFailedError(string message) => new DependentTaskFailedException(message);

    /// <summary>Port of <c>IsDependentTaskFailedError</c>.</summary>
    public static bool IsDependentTaskFailedError(Exception? error) =>
        error is DependentTaskFailedException { Code: StatusCode.Internal };
}

/// <summary>The error of <see cref="LiteRtLmException.DependentTaskFailedError"/>.</summary>
/// <remarks>Port note: upstream tags an InternalError with the kDependentTaskFailedPayloadUrl payload; the port uses a
/// subclass instead.</remarks>
public sealed class DependentTaskFailedException(string message) : LiteRtLmException(StatusCode.Internal, message);

/// <summary>Port of <c>absl::StatusOr&lt;T&gt;</c> for callbacks, where an error cannot be thrown to the caller: either a
/// value or the exception that stands for the failed status (usually a <see cref="LiteRtLmException"/>).</summary>
public readonly struct StatusOr<T>
{
    private readonly T? _value;

    public StatusOr(T value)
    {
        _value = value;
        Error = null;
    }

    public StatusOr(Exception error)
    {
        _value = default;
        Error = error ?? throw new ArgumentNullException(nameof(error));
    }

    /// <summary><c>ok()</c>.</summary>
    public bool Ok => Error is null;

    /// <summary>The failed status (null when <see cref="Ok"/>).</summary>
    public Exception? Error { get; }

    /// <summary><c>status().code()</c>: Ok, the code of a <see cref="LiteRtLmException"/>, or Unknown.</summary>
    public StatusCode Code => Error switch
    {
        null => StatusCode.Ok,
        LiteRtLmException e => e.Code,
        _ => StatusCode.Unknown,
    };

    /// <summary><c>status().message()</c> ("" when <see cref="Ok"/>).</summary>
    public string Message => Error?.Message ?? "";

    /// <summary><c>value()</c>: the value, or the error rethrown.</summary>
    public T Value
    {
        get
        {
            if (Error is not null) System.Runtime.ExceptionServices.ExceptionDispatchInfo.Throw(Error);
            return _value!;
        }
    }

    public static implicit operator StatusOr<T>(T value) => new(value);

    public static implicit operator StatusOr<T>(Exception error) => new(error);

    public override string ToString() => Ok ? $"OK: {_value}" : $"{Code}: {Message}";
}
