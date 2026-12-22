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
}
