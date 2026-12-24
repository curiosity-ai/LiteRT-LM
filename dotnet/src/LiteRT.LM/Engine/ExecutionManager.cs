// Port of runtime/framework/resource_management/threaded_execution_manager.{h,cc} (with the TaskInfo / SessionInfo of
// execution_manager.h): the tasks of the engine's sessions (prefill, decode, text scoring, clone) with their states,
// dependencies, cancellation flags and callbacks. A task waits for the tasks it depends on; one that depends on a
// failed / cancelled task ends as DependentTaskFailed / DependentTaskCancelled without running, and one that follows a
// task that filled the context ends as MaxNumTokensReached. Callbacks receive Created, Queued and Processing, the
// streamed decode responses, and finally the end state (or the error).
//
// Port notes:
// - Upstream runs the tasks on a one-thread execution pool and the final callbacks on a one-thread callback pool (the
//   execution thread waits for each final callback before it starts the next task). The port runs both on one serial
//   pump: a thread-pool work item when an asynchronous call queues a task, or the waiting thread itself when a blocking
//   call (WaitUntilDone, the synchronous session API) finds the pump idle, so that synchronous calls run on the
//   caller's thread as before. A final callback runs on the pump right after its task, before the next task starts,
//   and may itself wait for tasks (they then run nested on the pump, like upstream's callback thread yields to the
//   execution thread). A task body (e.g. a streaming decode callback) must not wait for other tasks: upstream
//   deadlocks there, the port fails the wait with FailedPrecondition.
// - While a blocking call pumps tasks on its own thread, its timeout is checked between tasks only.
// - The executor mutex of the resource manager is Engine.ExecutorLock (held by the task bodies and by the session
//   operations that use the executor on the caller's thread: checkpoints, rewinds, GetCurrentStep).
// - Exceptions are statuses: a task body's exception fails the task with it, and a callback receives it as the error of
//   its StatusOr. An exception thrown by a callback itself (which upstream cannot have) is kept and rethrown by the next
//   WaitUntilDone of the task, its session or the engine.
// - The runtime debugger and the progress callbacks of chunked prefills are not ported.
using System.Diagnostics;
using System.Runtime.ExceptionServices;
using LiteRT.LM.Components;
using LiteRT.LM.Executor;

namespace LiteRT.LM.Engine;

/// <summary>Port of <c>ThreadedExecutionManager</c> (the task graph and its scheduling).</summary>
internal sealed class ExecutionManager(Engine engine)
{
    /// <summary>Port of <c>TaskInfo</c>.</summary>
    private sealed class TaskInfo
    {
        public required Session Session;
        public Action? Task;
        public TaskState TaskState = TaskState.Unknown;
        public HashSet<int> DependentTasks = [];
        public readonly HashSet<int> FollowingTasks = [];
        public required CancellationTokenSource Cancelled;
        public Action<StatusOr<Responses>>? Callback;
        /// <summary>The first exception a callback of the task threw (not yet rethrown).</summary>
        public Exception? CallbackError;
    }

    /// <summary>Port of <c>ActiveCallbackContext</c>: the tasks and sessions whose final callbacks run on this
    /// thread.</summary>
    private sealed record ActiveCallbackContext(ExecutionManager Runner, List<int> TaskIds, List<Session> Sessions);

    [ThreadStatic] private static ActiveCallbackContext? t_activeCallbackContext;
    /// <summary>The manager whose pump runs on this thread.</summary>
    [ThreadStatic] private static ExecutionManager? t_pumpOf;
    /// <summary>The number of task bodies running on this thread.</summary>
    [ThreadStatic] private static int t_taskDepth;

    private readonly Engine _engine = engine;
    // session_and_task_lookup_mutex_.
    private readonly object _lock = new();
    private readonly Dictionary<int, TaskInfo> _taskLookup = [];
    private int _nextTaskId;
    // progress_count_: the number of finished tasks and decode steps, for the stall timeout of WaitUntilSessionDone.
    private long _progressCount;
    private readonly HashSet<int> _activeCallbackTaskIds = [];
    private readonly Dictionary<Session, int> _pendingCallbackSessions = new(ReferenceEqualityComparer.Instance);
    // The serial pump of the tasks (the execution thread pool).
    private readonly Queue<Action> _executionQueue = new();
    private bool _pumping;
    private bool _pumpScheduled;
    /// <summary>The first exception a callback threw that no wait rethrew yet.</summary>
    private Exception? _unobservedCallbackError;

    /// <summary>Test seam, a port of session_advanced_test's <c>TimeoutExecutionManager</c>: while set, the waits
    /// (WaitUntilDone, WaitUntilSessionDone, WaitUntilAllDone) return <see cref="TimeoutForTesting.WaitStatus"/> at once
    /// without running any task, queued tasks are held (not run), HasActiveTasks returns
    /// <see cref="TimeoutForTesting.HasActiveTasks"/>, and the waited, cancelled and released sessions are recorded. The
    /// cancellations and releases still take effect.</summary>
    internal sealed class TimeoutForTesting
    {
        /// <summary>The status of every wait: null for OK, else the exception it throws.</summary>
        public LiteRtLmException? WaitStatus { get; set; }
        public bool HasActiveTasks { get; set; }
        /// <summary>The session ids of the WaitUntilSessionDone calls.</summary>
        public List<int> WaitedSessions { get; } = [];
        public List<int> CancelledSessions { get; } = [];
        public List<int> ReleasedSessions { get; } = [];
        /// <summary>"cancel" (CancelAllTasksInSession) and "release" (ReleaseSession), in order.</summary>
        public List<string> Events { get; } = [];
    }

    /// <summary>See <see cref="TimeoutForTesting"/>.</summary>
    internal TimeoutForTesting? Timeout { get; set; }

    /// <summary>Port of <c>GetNewTaskId</c>.</summary>
    public int GetNewTaskId() => Interlocked.Increment(ref _nextTaskId) - 1;

    /// <summary>Port of <c>RecordProgress</c>.</summary>
    private void RecordProgress() => Interlocked.Increment(ref _progressCount);

    private static string SessionName(Session s) => $"Session {s.SessionId}";

    /// <summary>Invokes <paramref name="callback"/>; an exception it throws is kept for the next wait.</summary>
    private void InvokeCallback(TaskInfo? task, Action<StatusOr<Responses>>? callback, StatusOr<Responses> responses)
    {
        if (callback is null) return;
        try
        {
            callback(responses);
        }
        catch (Exception e)
        {
            lock (_lock)
            {
                if (task is not null) task.CallbackError ??= e;
                _unobservedCallbackError ??= e;
            }
        }
    }

    /// <summary>Port of <c>CreateTask</c>.</summary>
    private void CreateTask(Session session, int taskId, Action task, IEnumerable<int> dependentTasks, CancellationTokenSource cancelled,
        Action<StatusOr<Responses>> callback)
    {
        lock (_lock)
        {
            if (session.IsReleased)
                throw LiteRtLmException.InvalidArgument($"{SessionName(session)} not found in session list. Task {taskId} cannot be created.");
            if (_taskLookup.ContainsKey(taskId)) throw LiteRtLmException.InvalidArgument($"Task {taskId} already exists in task list.");
            var taskState = TaskState.Created;
            var remaining = new HashSet<int>();
            foreach (int depTaskId in dependentTasks)
            {
                if (!_taskLookup.TryGetValue(depTaskId, out var dep))
                {
                    if (depTaskId >= Volatile.Read(ref _nextTaskId)) throw LiteRtLmException.InvalidArgument($"Dependency task {depTaskId} is invalid.");
                    continue;
                }
                if (TaskStates.IsTaskEndState(dep.TaskState))
                {
                    switch (dep.TaskState)
                    {
                        case TaskState.Failed:
                        case TaskState.DependentTaskFailed:
                            taskState = TaskState.DependentTaskFailed;
                            break;
                        case TaskState.Cancelled:
                        case TaskState.DependentTaskCancelled:
                            if (taskState != TaskState.DependentTaskFailed) taskState = TaskState.DependentTaskCancelled;
                            break;
                        case TaskState.Done:
                            break;
                        case TaskState.MaxNumTokensReached:
                            if (taskState == TaskState.Created) taskState = TaskState.MaxNumTokensReached;
                            break;
                    }
                }
                else if (dep.TaskState != TaskState.LastCallbackQueued)
                {
                    // The dependency task is not finished, so this new task must follow it.
                    dep.FollowingTasks.Add(taskId);
                    remaining.Add(depTaskId);
                }
            }
            if (!TaskStates.IsTaskEndState(taskState)) session.ActiveTasks.Add(taskId);
            var info = new TaskInfo
            {
                Session = session, TaskState = taskState, Task = task, DependentTasks = remaining, Cancelled = cancelled, Callback = callback,
            };
            _taskLookup.Add(taskId, info);
            InvokeCallback(info, info.Callback, new Responses(taskState));
            // Without dependency tasks the task is queued at once; otherwise when all of them are done.
            if (taskState == TaskState.Created && info.DependentTasks.Count == 0) QueueTask(taskId);
        }
    }

    /// <summary>Port of <c>QueueTask</c> (under the lock).</summary>
    private void QueueTask(int taskId)
    {
        if (!_taskLookup.TryGetValue(taskId, out var info)) throw LiteRtLmException.InvalidArgument($"Task {taskId} not found in task list.");
        if (info.TaskState != TaskState.Created)
        {
            var error = LiteRtLmException.FailedPrecondition($"Task {taskId} is not in Created state.");
            InvokeCallback(info, info.Callback, error);
            throw error;
        }
        if (info.DependentTasks.Count > 0)
        {
            var error = LiteRtLmException.InvalidArgument($"Task {taskId} has dependent tasks not finished.");
            InvokeCallback(info, info.Callback, error);
            throw error;
        }
        var task = info.Task!;
        info.Task = null;
        Schedule(task);
        InvokeCallback(info, info.Callback, new Responses(TaskState.Queued));
        UpdateTaskState(taskId, TaskState.Queued);
    }

    /// <summary>Port of <c>StartTask</c>: the task's session, cancellation flag and callback, or null when the task was
    /// cancelled before it started.</summary>
    private (Session Session, CancellationTokenSource Cancelled, Action<StatusOr<Responses>> Callback)? StartTask(int taskId)
    {
        lock (_lock)
        {
            if (!_taskLookup.TryGetValue(taskId, out var info)) throw LiteRtLmException.InvalidArgument($"Task {taskId} not found in task list.");
            // If the task is cancelled, we don't need to start it.
            if (info.TaskState == TaskState.Cancelled) return null;
            if (info.Callback is null) throw LiteRtLmException.InvalidArgument($"Task {taskId} has no callback.");
            if (info.TaskState != TaskState.Queued)
            {
                var error = LiteRtLmException.FailedPrecondition($"Task {taskId} is not in Queued state.");
                InvokeCallback(info, info.Callback, error);
                throw error;
            }
            InvokeCallback(info, info.Callback, new Responses(TaskState.Processing));
            UpdateTaskState(taskId, TaskState.Processing);
            if (info.Session.IsReleased) throw LiteRtLmException.InvalidArgument($"{SessionName(info.Session)} not found in session list.");
            var callback = info.Callback;
            info.Callback = null;
            return (info.Session, info.Cancelled, callback);
        }
    }

    /// <summary>Port of <c>FinishTask</c>: sets the task's end state, starts or ends the tasks that follow it, then
    /// invokes the task's callback and those of the tasks that ended with it.</summary>
    private void FinishTask(int taskId, StatusOr<Responses> responses, Action<StatusOr<Responses>> callback)
    {
        var dependentCallbacks = new List<(Session Session, TaskInfo Task, Action<StatusOr<Responses>> Callback)>();
        var dependentTaskState = TaskState.DependentTaskFailed;
        var callbackTaskIds = new List<int> { taskId };
        var callbackSessions = new List<Session>();
        Session taskSession;
        TaskInfo info;
        lock (_lock)
        {
            LiteRtLmException InvokeCallbackAndFail(LiteRtLmException error)
            {
                InvokeCallback(null, callback, error);
                UpdateTaskState(taskId, TaskState.Failed);
                return error;
            }
            if (!_taskLookup.TryGetValue(taskId, out var found)) throw LiteRtLmException.InvalidArgument($"Task {taskId} not found in task list.");
            info = found;
            if (info.TaskState != TaskState.Processing) throw InvokeCallbackAndFail(LiteRtLmException.FailedPrecondition($"Task {taskId} is not in Processing state."));
            taskSession = info.Session;
            callbackSessions.Add(taskSession);
            if (!responses.Ok || responses.Value.TaskState == TaskState.Cancelled)
            {
                var followingWaitingTasks = FollowingWaitingTasks(taskId);
                foreach (int depTaskId in followingWaitingTasks)
                {
                    callbackTaskIds.Add(depTaskId);
                    if (_taskLookup.TryGetValue(depTaskId, out var dep)) callbackSessions.Add(dep.Session);
                }
                dependentTaskState = responses.Ok ? TaskState.DependentTaskCancelled : TaskState.DependentTaskFailed;
                dependentCallbacks = UpdateAllTasksToState(followingWaitingTasks, dependentTaskState);
            }
            else if (responses.Value.TaskState is TaskState.Done or TaskState.MaxNumTokensReached)
            {
                foreach (int followingTaskId in info.FollowingTasks)
                {
                    if (!_taskLookup.TryGetValue(followingTaskId, out var following))
                        throw InvokeCallbackAndFail(LiteRtLmException.InvalidArgument($"Following task {followingTaskId} not found in task list."));
                    if (TaskStates.IsTaskEndState(following.TaskState)) continue;
                    if (following.TaskState != TaskState.Created)
                        throw InvokeCallbackAndFail(LiteRtLmException.InvalidArgument(
                            $"Following task {followingTaskId} is not in Created state. Task state: {following.TaskState}"));
                    if (!following.DependentTasks.Contains(taskId))
                        throw InvokeCallbackAndFail(LiteRtLmException.InvalidArgument($"Following task {followingTaskId} does not depend on task {taskId}"));
                    following.DependentTasks.Remove(taskId);
                    if (following.DependentTasks.Count == 0) QueueTask(followingTaskId);
                }
            }
            else if (!TaskStates.IsTaskEndState(responses.Value.TaskState))
            {
                throw InvokeCallbackAndFail(LiteRtLmException.InvalidArgument(
                    $"Expected task state for responses to be end state, but got {responses.Value.TaskState}"));
            }
            UpdateTaskState(taskId, responses.Ok ? responses.Value.TaskState : TaskState.Failed);
            foreach (int id in callbackTaskIds) _activeCallbackTaskIds.Add(id);
            foreach (var s in callbackSessions) _pendingCallbackSessions[s] = _pendingCallbackSessions.GetValueOrDefault(s) + 1;
        }
        // The callback thread pool's work item: the callbacks of the task and of the tasks that ended with it, for the
        // sessions that are still alive.
        var previousContext = t_activeCallbackContext;
        t_activeCallbackContext = new ActiveCallbackContext(this, callbackTaskIds, callbackSessions);
        try
        {
            if (!taskSession.IsReleased) InvokeCallback(info, callback, responses);
            foreach (var (depSession, depTask, depCallback) in dependentCallbacks)
                if (!depSession.IsReleased) InvokeCallback(depTask, depCallback, new Responses(dependentTaskState));
        }
        finally
        {
            t_activeCallbackContext = previousContext;
            lock (_lock)
            {
                foreach (int id in callbackTaskIds) _activeCallbackTaskIds.Remove(id);
                foreach (var s in callbackSessions)
                    if (_pendingCallbackSessions.TryGetValue(s, out int n))
                    {
                        if (n <= 1) _pendingCallbackSessions.Remove(s);
                        else _pendingCallbackSessions[s] = n - 1;
                    }
                Monitor.PulseAll(_lock);
            }
        }
    }

    /// <summary>Port of <c>FinishTaskAndLogErrors</c>.</summary>
    private void FinishTaskAndLogErrors(int taskId, StatusOr<Responses> responses, Action<StatusOr<Responses>> callback)
    {
        try
        {
            FinishTask(taskId, responses, callback);
        }
        catch (LiteRtLmException e)
        {
            Trace.TraceError($"Failed to finish task: {e.Message} with task id: {taskId}");
        }
    }

    /// <summary>Port of <c>FollowingWaitingTasks</c> (under the lock): the tasks that wait for the task, directly or
    /// through other waiting tasks.</summary>
    private HashSet<int> FollowingWaitingTasks(int taskId)
    {
        var followingWaitingTasks = new HashSet<int>();
        foreach (int followingTaskId in _taskLookup[taskId].FollowingTasks)
        {
            if (!_taskLookup.TryGetValue(followingTaskId, out var following))
                throw LiteRtLmException.InvalidArgument($"Following task {followingTaskId} not found in task list.");
            if (!following.DependentTasks.Contains(taskId))
                throw LiteRtLmException.InvalidArgument($"Following task {followingTaskId} does not depend on task {taskId}");
            if (!TaskStates.IsTaskEndState(following.TaskState))
            {
                followingWaitingTasks.Add(followingTaskId);
                followingWaitingTasks.UnionWith(FollowingWaitingTasks(followingTaskId));
            }
        }
        return followingWaitingTasks;
    }

    /// <summary>Port of <c>UpdateTaskState</c> (under the lock).</summary>
    private void UpdateTaskState(int taskId, TaskState taskState)
    {
        if (!_taskLookup.TryGetValue(taskId, out var info)) throw LiteRtLmException.InvalidArgument($"Task {taskId} not found in task list.");
        if (!TaskStates.IsTaskEndState(info.TaskState) && TaskStates.IsTaskEndState(taskState))
        {
            if (!info.Session.IsReleased && info.Session.ActiveTasks.Contains(taskId)) info.Session.ActiveTasks.Remove(taskId);
            else
            {
                var error = LiteRtLmException.Internal($"Task {taskId} is not in active tasks of session {info.Session.SessionId}");
                InvokeCallback(info, info.Callback, error);
                throw error;
            }
        }
        info.TaskState = taskState;
        if (TaskStates.IsTaskEndState(taskState)) RecordProgress();
    }

    /// <summary>Port of <c>UpdateAllTasksToState</c> (under the lock): the callbacks to invoke with the new state.</summary>
    private List<(Session, TaskInfo, Action<StatusOr<Responses>>)> UpdateAllTasksToState(HashSet<int> taskIds, TaskState taskState)
    {
        var callbacksToInvoke = new List<(Session, TaskInfo, Action<StatusOr<Responses>>)>(taskIds.Count);
        foreach (int taskId in taskIds)
        {
            if (!_taskLookup.TryGetValue(taskId, out var info)) throw LiteRtLmException.InvalidArgument($"Task {taskId} not found in task list.");
            info.DependentTasks.Clear();
            if (info.Callback is not null)
            {
                callbacksToInvoke.Add((info.Session, info, info.Callback));
                info.Callback = null;
            }
            UpdateTaskState(taskId, taskState);
        }
        return callbacksToInvoke;
    }

    // ---- The serial pump (the execution thread pool) ----

    /// <summary>Queues <paramref name="task"/> for the pump (under the lock), starting a pump on the thread pool when
    /// none runs.</summary>
    private void Schedule(Action task)
    {
        _executionQueue.Enqueue(task);
        if (!_pumping && !_pumpScheduled && Timeout is null)
        {
            _pumpScheduled = true;
            ThreadPool.UnsafeQueueUserWorkItem(static m => m.PoolPump(), this, preferLocal: false);
        }
        Monitor.PulseAll(_lock);
    }

    private void PoolPump()
    {
        lock (_lock)
        {
            _pumpScheduled = false;
            if (_pumping) return;
            _pumping = true;
        }
        RunPump(null);
    }

    /// <summary>Runs the queued tasks on this thread, which owns the pump, until the queue is empty or
    /// <paramref name="until"/> (evaluated under the lock) holds; then releases the pump.</summary>
    private void RunPump(Func<bool>? until)
    {
        var previous = t_pumpOf;
        t_pumpOf = this;
        try
        {
            while (true)
            {
                Action next;
                lock (_lock)
                {
                    if (_executionQueue.Count == 0 || (until?.Invoke() ?? false))
                    {
                        ReleasePump();
                        return;
                    }
                    next = _executionQueue.Dequeue();
                }
                RunTask(next);
            }
        }
        catch
        {
            lock (_lock) ReleasePump();
            throw;
        }
        finally
        {
            t_pumpOf = previous;
        }
    }

    /// <summary>Releases the pump (under the lock); queued tasks get a pump on the thread pool.</summary>
    private void ReleasePump()
    {
        _pumping = false;
        if (_executionQueue.Count > 0 && !_pumpScheduled && Timeout is null)
        {
            _pumpScheduled = true;
            ThreadPool.UnsafeQueueUserWorkItem(static m => m.PoolPump(), this, preferLocal: false);
        }
        Monitor.PulseAll(_lock);
    }

    private void RunTask(Action task)
    {
        // A task that runs nested in a final callback is not part of that callback.
        var callbackContext = t_activeCallbackContext;
        t_activeCallbackContext = null;
        t_taskDepth++;
        try
        {
            task();
        }
        catch (Exception e)
        {
            // The task bodies report their failures through FinishTask; this is a failure of the manager itself.
            lock (_lock) _unobservedCallbackError ??= e;
        }
        finally
        {
            t_taskDepth--;
            t_activeCallbackContext = callbackContext;
        }
    }

    /// <summary>Waits until <paramref name="done"/> (evaluated under the lock) holds, running the queued tasks on this
    /// thread while the pump is idle. With <paramref name="stall"/>, the timeout restarts whenever a task makes
    /// progress. False when the timeout is reached.</summary>
    private bool Await(Func<bool> done, TimeSpan timeout, bool stall)
    {
        bool isCallbackThread = t_activeCallbackContext?.Runner == this;
        Monitor.Enter(_lock);
        try
        {
            if (done()) return true;
            long start = Stopwatch.GetTimestamp();
            long seenProgressCount = Volatile.Read(ref _progressCount);
            while (!done())
            {
                if (t_pumpOf == this)
                {
                    // A final callback on the pump waits: the tasks run nested on the pump.
                    if (t_taskDepth > 0 && !isCallbackThread)
                        throw LiteRtLmException.FailedPrecondition("A task of the execution manager cannot wait for the execution manager's tasks.");
                    if (_executionQueue.Count > 0)
                    {
                        var next = _executionQueue.Dequeue();
                        Monitor.Exit(_lock);
                        try
                        {
                            RunTask(next);
                        }
                        finally
                        {
                            Monitor.Enter(_lock);
                        }
                        continue;
                    }
                }
                else if (!_pumping && _executionQueue.Count > 0)
                {
                    // The pump is idle: this thread runs the tasks.
                    _pumping = true;
                    Monitor.Exit(_lock);
                    try
                    {
                        RunPump(done);
                    }
                    finally
                    {
                        Monitor.Enter(_lock);
                    }
                    continue;
                }
                var elapsed = Stopwatch.GetElapsedTime(start);
                if (elapsed >= timeout)
                {
                    long progressCount = Volatile.Read(ref _progressCount);
                    if (!stall || progressCount == seenProgressCount) return false;
                    // Progress was made in this round: wait another round.
                    seenProgressCount = progressCount;
                    start = Stopwatch.GetTimestamp();
                    continue;
                }
                var remaining = timeout - elapsed;
                // Monitor.Wait takes at most int.MaxValue milliseconds.
                Monitor.Wait(_lock, remaining > TimeSpan.FromDays(1) ? TimeSpan.FromDays(1) : remaining);
            }
            return true;
        }
        finally
        {
            Monitor.Exit(_lock);
        }
    }

    /// <summary>Rethrows the first exception a callback threw that no wait rethrew yet (under the lock).</summary>
    private static void ThrowCallbackError(ref Exception? error)
    {
        if (error is null) return;
        var e = error;
        error = null;
        ExceptionDispatchInfo.Throw(e);
    }

    /// <summary>Port of <c>WaitUntilDone(task_id, timeout)</c>: DeadlineExceeded when the task does not end (and its
    /// callback return) within <paramref name="timeout"/>.</summary>
    public void WaitUntilDone(int taskId, TimeSpan timeout)
    {
        if (Timeout is { } seam)
        {
            if (seam.WaitStatus is { } status) throw status;
            return;
        }
        var context = t_activeCallbackContext;
        bool isReentrantTaskCallback = context?.Runner == this && context.TaskIds.Contains(taskId);
        bool TaskDone() => _taskLookup.TryGetValue(taskId, out var info) && TaskStates.IsTaskEndState(info.TaskState) &&
                           (isReentrantTaskCallback || !_activeCallbackTaskIds.Contains(taskId));
        if (!Await(TaskDone, timeout, stall: false))
            throw new LiteRtLmException(StatusCode.DeadlineExceeded, $"Task {taskId} did not complete within the timeout of {FormatDuration(timeout)}.");
        lock (_lock)
        {
            if (_taskLookup.TryGetValue(taskId, out var info) && info.CallbackError is not null)
            {
                if (ReferenceEquals(_unobservedCallbackError, info.CallbackError)) _unobservedCallbackError = null;
                ThrowCallbackError(ref info.CallbackError);
            }
        }
    }

    /// <summary>Port of <c>WaitUntilSessionDone</c>: waits until the session has no active task or pending callback;
    /// DeadlineExceeded only if no task made progress for <paramref name="stallTimeout"/>.</summary>
    public void WaitUntilSessionDone(Session session, TimeSpan stallTimeout)
    {
        if (Timeout is { } seam)
        {
            seam.WaitedSessions.Add(session.SessionId);
            if (seam.WaitStatus is { } status) throw status;
            return;
        }
        var context = t_activeCallbackContext;
        bool isReentrantSessionCallback = context?.Runner == this && context.Sessions.Exists(s => ReferenceEquals(s, session));
        // Port note: a session released while the wait runs (e.g. closed by a conversation disposed in a callback that
        // this wait runs) ends the wait: its tasks are gone. Upstream waits for it until the stall timeout.
        bool SessionDone() => session.IsReleased || (session.ActiveTasks.Count == 0 &&
                              (isReentrantSessionCallback || !_pendingCallbackSessions.ContainsKey(session)));
        if (!Await(SessionDone, stallTimeout, stall: true))
            throw new LiteRtLmException(StatusCode.DeadlineExceeded, $"{SessionName(session)} made no progress for {FormatDuration(stallTimeout)}.");
        lock (_lock)
        {
            foreach (var info in _taskLookup.Values)
                if (ReferenceEquals(info.Session, session) && info.CallbackError is not null)
                {
                    if (ReferenceEquals(_unobservedCallbackError, info.CallbackError)) _unobservedCallbackError = null;
                    ThrowCallbackError(ref info.CallbackError);
                }
        }
    }

    /// <summary>Port of <c>WaitUntilAllDone</c>: waits until no task is queued or running and no callback pending.</summary>
    public void WaitUntilAllDone(TimeSpan timeout)
    {
        if (Timeout is { } seam)
        {
            if (seam.WaitStatus is { } status) throw status;
            return;
        }
        var context = t_activeCallbackContext;
        bool AllDone() => _executionQueue.Count == 0 && (!_pumping || t_pumpOf == this) &&
                          _activeCallbackTaskIds.Count <= (context?.Runner == this ? context.TaskIds.Count : 0);
        if (!Await(AllDone, timeout, stall: false))
            throw new LiteRtLmException(StatusCode.DeadlineExceeded, $"Timed out waiting for the tasks to be done ({FormatDuration(timeout)}).");
        lock (_lock)
        {
            foreach (var info in _taskLookup.Values)
                if (ReferenceEquals(info.CallbackError, _unobservedCallbackError)) info.CallbackError = null;
            ThrowCallbackError(ref _unobservedCallbackError);
        }
    }

    private static string FormatDuration(TimeSpan d) =>
        d.TotalMinutes >= 1 && d.TotalMinutes == Math.Floor(d.TotalMinutes) ? $"{d.TotalMinutes}m" : $"{d.TotalSeconds}s";

    // ---- Sessions ----

    /// <summary>Port of <c>CancelAllTasksInSession</c>: sets the cancellation flags of the session's active tasks.</summary>
    public void CancelAllTasksInSession(Session session)
    {
        if (Timeout is { } seam)
        {
            seam.Events.Add("cancel");
            seam.CancelledSessions.Add(session.SessionId);
        }
        List<CancellationTokenSource> flags = [];
        lock (_lock)
        {
            if (session.IsReleased) throw LiteRtLmException.InvalidArgument($"{SessionName(session)} not found in session list.");
            foreach (int taskId in session.ActiveTasks) flags.Add(_taskLookup[taskId].Cancelled);
        }
        foreach (var flag in flags) Cancel(flag);
    }

    /// <summary>Sets a task's cancellation flag.</summary>
    internal static void Cancel(CancellationTokenSource flag)
    {
        try
        {
            flag.Cancel();
        }
        catch (ObjectDisposedException)
        {
        }
    }

    /// <summary>Port of <c>HasActiveTasks</c>.</summary>
    public bool HasActiveTasks(Session session)
    {
        if (Timeout is { } seam) return seam.HasActiveTasks;
        var context = t_activeCallbackContext;
        int currentCallbackCount = context?.Runner == this ? context.Sessions.Count(s => ReferenceEquals(s, session)) : 0;
        lock (_lock)
        {
            if (session.IsReleased) return false;
            if (session.ActiveTasks.Count > 0) return true;
            return _pendingCallbackSessions.TryGetValue(session, out int n) && n > currentCallbackCount;
        }
    }

    /// <summary>The bookkeeping of <c>ReleaseSession</c>: marks the session released and drops its tasks.</summary>
    public void ReleaseSession(Session session)
    {
        if (Timeout is { } seam)
        {
            seam.Events.Add("release");
            seam.ReleasedSessions.Add(session.SessionId);
        }
        lock (_lock)
        {
            if (session.IsReleased) throw LiteRtLmException.InvalidArgument($"{SessionName(session)} not found in session list.");
            session.IsReleased = true;
            foreach (var id in _taskLookup.Where(kv => ReferenceEquals(kv.Value.Session, session)).Select(kv => kv.Key).ToList())
                _taskLookup.Remove(id);
            Monitor.PulseAll(_lock);
        }
    }

    /// <summary>Whether any of <paramref name="taskIds"/> ended in <paramref name="state"/>.</summary>
    public bool AnyTaskInState(IEnumerable<int> taskIds, TaskState state)
    {
        lock (_lock)
        {
            foreach (int id in taskIds)
                if (_taskLookup.TryGetValue(id, out var info) && info.TaskState == state) return true;
            return false;
        }
    }

    // ---- The tasks ----

    /// <summary>The common start of the task bodies: StartTask (a failure finishes the task with it), then the
    /// cancellation check. Null when the task does not run.</summary>
    private (Session Session, CancellationTokenSource Cancelled, Action<StatusOr<Responses>> Callback)? BeginTask(int taskId)
    {
        (Session, CancellationTokenSource, Action<StatusOr<Responses>>)? taskInfo;
        try
        {
            taskInfo = StartTask(taskId);
        }
        catch (Exception e)
        {
            FinishTaskAndLogErrors(taskId, e, _ => { });
            return null;
        }
        // A null task info means that the task was cancelled before it started.
        if (taskInfo is not { } started) return null;
        if (started.Item2.IsCancellationRequested)
        {
            FinishTaskAndLogErrors(taskId, new Responses(TaskState.Cancelled), started.Item3);
            return null;
        }
        return taskInfo;
    }

    /// <summary>Port of <c>AddPrefillTask</c>.</summary>
    public void AddPrefillTask(Session session, int taskId, List<InputData> inputs, IEnumerable<int> depTasks, CancellationTokenSource cancelled,
        Action<StatusOr<Responses>>? callback)
    {
        callback ??= _ => { };
        void Task()
        {
            if (BeginTask(taskId) is not { } started) return;
            var (sessionInfo, cancelledFlag, taskCallback) = started;
            StatusOr<Responses> responses;
            lock (_engine.ExecutorLock) responses = RunPrefill(sessionInfo, inputs, cancelledFlag);
            FinishTaskAndLogErrors(taskId, responses, taskCallback);
        }
        CreateTask(session, taskId, Task, depTasks, cancelled, callback);
    }

    private StatusOr<Responses> RunPrefill(Session sessionInfo, List<InputData> inputs, CancellationTokenSource cancelled)
    {
        try
        {
            // AcquireExecutorWithContextHandler includes the context switching, so it comes before any executor run.
            _engine.EnsureActive(sessionInfo);
            if (cancelled.IsCancellationRequested) return new Responses(TaskState.Cancelled);
            ExecutorInputs executorInputs;
            try
            {
                executorInputs = _engine.ProcessAndCombineContents(inputs, sessionInfo.BenchmarkInfo);
            }
            catch (LiteRtLmException e) when (e.Message == "No token IDs found in preprocessed_contents." && sessionInfo.Config.AudioModalityEnabled)
            {
                if (!_engine.AcquireAudioExecutor().GetAudioExecutorProperties().IsStreamingModel) throw;
                // An audio chunk smaller than the streaming encoder's input is buffered and processed with the next chunk:
                // the empty prefill is skipped and the task is done.
                return new Responses(TaskState.Done);
            }
            if (cancelled.IsCancellationRequested) return new Responses(TaskState.Cancelled);
            var responses = Tasks.Prefill(_engine.Locked(sessionInfo), executorInputs, sessionInfo.BenchmarkInfo, waitForCompletion: true,
                sessionInfo.RandomState);
            if (cancelled.IsCancellationRequested) return new Responses(TaskState.Cancelled);
            UpdateLastPrefillTokenId(_engine.Locked(sessionInfo), sessionInfo);
            return responses;
        }
        catch (Exception e)
        {
            return e;
        }
    }

    /// <summary>Port of <c>UpdateLastPrefillTokenId</c>: makes the last token of the context that
    /// <paramref name="executor"/> holds the token that the next decode of the session starts from. After a prefill, that
    /// is the last token of the prefill; after a rewind, it is the last token that remains. That token can be one that a
    /// decode sampled: a decode ends with its last sampled token as the pending input token of the executor. An external
    /// sampler takes this token from the session, not from the executor, so it has to follow every change of the
    /// context.</summary>
    internal static void UpdateLastPrefillTokenId(LlmExecutor executor, Session sessionInfo)
    {
        int currentStep = executor.CurrentStep;
        if (currentStep <= 0)
        {
            // An empty context has no token to start from, like a new session.
            sessionInfo.LastPrefillTokenId = 0;
            return;
        }
        var tokenIds = executor.ProcessedTokens.GetTokenAtStep(currentStep - 1);
        if (tokenIds.Length == 0)
            throw LiteRtLmException.Internal($"The executor is at step {currentStep}, but it holds no token for the step before it.");
        // A decode step holds one token per output candidate. The session continues from the first candidate, like the
        // compiled model executor when it prefills after a decode.
        sessionInfo.LastPrefillTokenId = tokenIds[0];
    }

    /// <summary>Port of <c>AddDecodeTask</c>. <paramref name="extraCancellation"/> (the port's CancellationToken of the
    /// synchronous RunDecode) cancels the decode steps like the task's flag, but doesn't keep the task from starting.</summary>
    public void AddDecodeTask(Session session, int taskId, IEnumerable<int> depTasks, DecodeConfig decodeConfig, int maxOutputTokens,
        CancellationTokenSource cancelled, Action<StatusOr<Responses>>? callback, CancellationToken extraCancellation = default)
    {
        callback ??= _ => { };
        void Task()
        {
            if (BeginTask(taskId) is not { } started) return;
            var (sessionInfo, cancelledFlag, taskCallback) = started;
            StatusOr<Responses> responses;
            lock (_engine.ExecutorLock) responses = RunDecode(taskId, sessionInfo, decodeConfig, maxOutputTokens, cancelledFlag, taskCallback, extraCancellation);
            FinishTaskAndLogErrors(taskId, responses, taskCallback);
        }
        CreateTask(session, taskId, Task, depTasks, cancelled, callback);
    }

    private StatusOr<Responses> RunDecode(int taskId, Session sessionInfo, DecodeConfig decodeConfig, int maxOutputTokens,
        CancellationTokenSource cancelled, Action<StatusOr<Responses>> callback, CancellationToken extraCancellation)
    {
        TaskInfo? taskInfo;
        lock (_lock) taskInfo = _taskLookup.GetValueOrDefault(taskId);
        StatusOr<Responses> responses;
        LockedLlmExecutor executor;
        ExecutorStats? statsBeforeDecode;
        try
        {
            _engine.EnsureActive(sessionInfo);
            if (cancelled.IsCancellationRequested) return new Responses(TaskState.Cancelled);
            int numOutputCandidates = sessionInfo.Config.NumOutputCandidates;
            sessionInfo.StopTokenDetector.ResetBatch(numOutputCandidates);
            executor = _engine.Locked(sessionInfo);
            // The executor stays acquired until the turn ends, so the difference of the two snapshots holds this turn's
            // steps only.
            // With an external sampler, each output candidate's decode starts from the session's last prefill token.
            Sampler? externalSampler = null;
            int[]? decodedIds = null;
            if (sessionInfo.Sampler is { } sampler)
            {
                externalSampler = sampler;
                decodedIds = [.. Enumerable.Repeat(sessionInfo.LastPrefillTokenId, numOutputCandidates)];
            }
            statsBeforeDecode = executor.GetCumulativeExecutorStats();
            // Records each decode step as progress for WaitUntilSessionDone and skips the streaming callbacks once the task
            // is cancelled or the session released.
            var cancelledToken = cancelled.Token;
            void DecodeCallback(Responses r)
            {
                RecordProgress();
                if (cancelledToken.IsCancellationRequested || sessionInfo.IsReleased) return;
                // A callback's exception doesn't fail the decode: it is kept for the next wait.
                InvokeCallback(taskInfo, callback, r);
            }
            using var linked = extraCancellation.CanBeCanceled ? CancellationTokenSource.CreateLinkedTokenSource(cancelledToken, extraCancellation) : null;
            try
            {
                responses = Tasks.Decode(executor, _engine.Tokenizer, sessionInfo.StopTokenDetector, numOutputCandidates, sessionInfo.RandomState,
                    maxOutputTokens, DecodeCallback, linked?.Token ?? cancelledToken, decodeConfig, sessionInfo.Config.SpeculativeDecodingConfig,
                    sessionInfo.BenchmarkInfo, externalSampler, decodedIds);
            }
            catch (LiteRtLmException e) when (e.Code == StatusCode.Cancelled)
            {
                responses = new Responses(TaskState.Cancelled);
            }
        }
        catch (Exception e)
        {
            return e;
        }
        if (cancelled.IsCancellationRequested) responses = new Responses(TaskState.Cancelled);
        if (responses.Ok && statsBeforeDecode is not null && executor.GetCumulativeExecutorStats() is { } statsAfterDecode)
        {
            // A turn cancelled before its first step has no stats, as if it had been cancelled before it started.
            var turnStats = ExecutorStats.Subtract(statsAfterDecode, statsBeforeDecode);
            if (!turnStats.IsEmpty) responses.Value.ExecutorStats = turnStats;
        }
        return responses;
    }

    /// <summary>Port of <c>AddCloneSessionTask</c>: the task of <paramref name="clonedSession"/> that gives it
    /// <paramref name="session"/>'s context (shared), runtime config and state, random state, last prefill token and
    /// benchmark info.</summary>
    public void AddCloneSessionTask(Session session, int taskId, IEnumerable<int> depTasks, Session clonedSession, CancellationTokenSource cancelled,
        Action<StatusOr<Responses>>? callback)
    {
        callback ??= _ => { };
        void Task()
        {
            if (BeginTask(taskId) is not { } started) return;
            var (_, cancelledFlag, taskCallback) = started;
            StatusOr<Responses> result = new Responses(TaskState.Done);
            try
            {
                lock (_engine.ExecutorLock)
                {
                    if (session.IsReleased) throw LiteRtLmException.InvalidArgument($"{SessionName(session)} not found in session list.");
                    if (clonedSession.IsReleased)
                        throw LiteRtLmException.InvalidArgument($"Cloned session {clonedSession.SessionId} not found in session list.");
                    // The clone gets a sampler of its own, like the original's.
                    var clonedSampler = session.Sampler is null ? null
                        : SamplerFactory.CreateSampler(session.Config.SamplerBackend, session.Config.NumOutputCandidates, session.Config.SamplerParams);
                    _engine.CloneContextHandler(session, clonedSession);
                    clonedSession.Sampler = clonedSampler;
                    clonedSession.AudioContext = _engine.CloneAudioContextOf(session);
                    // The clone continues from the original's random state.
                    clonedSession.RandomState = session.RandomState.Clone();
                    clonedSession.LastPrefillTokenId = session.LastPrefillTokenId;
                    clonedSession.BenchmarkInfo = session.BenchmarkInfo?.Clone();
                }
            }
            catch (Exception e)
            {
                result = e;
            }
            if (cancelledFlag.IsCancellationRequested) result = new Responses(TaskState.Cancelled);
            FinishTaskAndLogErrors(taskId, result, taskCallback);
        }
        CreateTask(clonedSession, taskId, Task, depTasks, cancelled, callback);
    }

    /// <summary>Port of <c>AddTextScoringTask</c>.</summary>
    public void AddTextScoringTask(Session session, int taskId, IEnumerable<int> depTasks, IReadOnlyList<string> targetText, bool storeTokenLengths,
        CancellationTokenSource cancelled, Action<StatusOr<Responses>>? callback)
    {
        callback ??= _ => { };
        void Task()
        {
            if (BeginTask(taskId) is not { } started) return;
            var (sessionInfo, cancelledFlag, taskCallback) = started;
            StatusOr<Responses> responses;
            try
            {
                lock (_engine.ExecutorLock)
                {
                    _engine.EnsureActive(sessionInfo);
                    if (cancelledFlag.IsCancellationRequested) responses = new Responses(TaskState.Cancelled);
                    else
                    {
                        // The execution manager feeds the last prefill token to each output candidate.
                        int[] decodedIds = [.. Enumerable.Repeat(sessionInfo.LastPrefillTokenId, sessionInfo.Config.NumOutputCandidates)];
                        // TODO(b/435040163) upstream: the scoring temperature is hardcoded to 1.
                        var r = Tasks.Score(_engine.Locked(sessionInfo), _engine.Tokenizer, targetText, 1.0f, decodedIds, storeTokenLengths);
                        r.Texts.AddRange(targetText);
                        responses = r;
                    }
                }
            }
            catch (Exception e)
            {
                responses = e;
            }
            if (cancelledFlag.IsCancellationRequested) responses = new Responses(TaskState.Cancelled);
            FinishTaskAndLogErrors(taskId, responses, taskCallback);
        }
        CreateTask(session, taskId, Task, depTasks, cancelled, callback);
    }
}
