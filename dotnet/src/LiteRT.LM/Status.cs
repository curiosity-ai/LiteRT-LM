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
    public static LiteRtLmException AlreadyExists(string message) => new(StatusCode.AlreadyExists, message);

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

/// <summary>Port of the absl::Status conversions of LiteRT's <c>LITERT_ASSIGN_OR_RETURN</c> /
/// <c>LITERT_RETURN_IF_ERROR</c> (litert/cc/litert_macros.h): an absl::Status returned through them goes to a
/// LiteRtStatus (<c>ToLiteRtStatus</c>) and back (<c>ErrorStatusBuilder::ToAbslStatus</c>), which changes some codes
/// (FAILED_PRECONDITION becomes INTERNAL, INTERNAL becomes UNKNOWN, CANCELLED becomes DEADLINE_EXCEEDED, ...). Callers
/// see the converted codes, so the port converts them where upstream uses the macros.</summary>
public static class LiteRtStatusMacros
{
    /// <summary>The code an absl::Status of <paramref name="code"/> has after the round trip.</summary>
    public static StatusCode RoundTrip(StatusCode code) => code switch
    {
        StatusCode.Ok => StatusCode.Ok,
        // kCancelled and kDeadlineExceeded -> kLiteRtStatusErrorTimeoutExpired -> DeadlineExceeded.
        StatusCode.Cancelled or StatusCode.DeadlineExceeded => StatusCode.DeadlineExceeded,
        StatusCode.InvalidArgument => StatusCode.InvalidArgument,
        // kNotFound and kUnavailable -> kLiteRtStatusErrorNotFound.
        StatusCode.NotFound or StatusCode.Unavailable => StatusCode.NotFound,
        // -> kLiteRtStatusErrorRuntimeFailure -> Internal.
        StatusCode.AlreadyExists or StatusCode.PermissionDenied or StatusCode.ResourceExhausted or StatusCode.FailedPrecondition
            or StatusCode.Aborted or StatusCode.DataLoss or StatusCode.Unauthenticated => StatusCode.Internal,
        StatusCode.OutOfRange => StatusCode.OutOfRange,
        StatusCode.Unimplemented => StatusCode.Unimplemented,
        // kInternal, kUnknown -> kLiteRtStatusErrorUnknown -> Unknown.
        _ => StatusCode.Unknown,
    };

    /// <summary><c>LITERT_ASSIGN_OR_RETURN(auto value, f())</c>: the value, or the error with its converted code.</summary>
    public static T Propagate<T>(Func<T> f)
    {
        try
        {
            return f();
        }
        catch (LiteRtLmException e) when (RoundTrip(e.Code) != e.Code)
        {
            throw new LiteRtLmException(RoundTrip(e.Code), e.Message, e);
        }
    }

    /// <summary><c>LITERT_RETURN_IF_ERROR(f())</c>.</summary>
    public static void Propagate(Action f) => Propagate<bool>(() =>
    {
        f();
        return true;
    });
}
