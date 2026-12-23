// Port of minijinja 3.1.0 src/compiler/meta.rs (find_undeclared without nested tracking), used by
// Template::undeclared_variables(false).
namespace LiteRT.LM.Components.Jinja;

internal static class JinjaMeta
{
    private sealed class Tracker
    {
        public readonly HashSet<string> Out = new(StringComparer.Ordinal);
        public readonly List<HashSet<string>> Assigned = [new(StringComparer.Ordinal)];

        public bool IsAssigned(string name) => Assigned.Any(x => x.Contains(name));
        public void Assign(string name) => Assigned[^1].Add(name);
        public void Push() => Assigned.Add(new(StringComparer.Ordinal));
        public void Pop() => Assigned.RemoveAt(Assigned.Count - 1);
    }

    public static HashSet<string> FindUndeclared(TemplateStmt template)
    {
        var state = new Tracker();
        state.Assign("self");
        foreach (var s in template.Children) Walk(s, state);
        return state.Out;
    }

    /// <summary>meta::find_macro_closure: the names a macro's body reads without assigning them.</summary>
    public static HashSet<string> FindMacroClosure(MacroStmt m)
    {
        var state = new Tracker();
        VisitMacro(m, state, false);
        return state.Out;
    }

    private static void VisitOpt(Expr? e, Tracker state)
    {
        if (e is not null) Visit(e, state);
    }

    private static void VisitArgs(List<CallArg> args, Tracker state)
    {
        foreach (var a in args) Visit(a.Value, state);
    }

    private static void Visit(Expr expr, Tracker state)
    {
        switch (expr)
        {
            case VarExpr v:
                if (!state.IsAssigned(v.Id))
                {
                    state.Out.Add(v.Id);
                    state.Assign(v.Id);
                }
                break;
            case ConstExpr:
                break;
            case UnaryExpr u:
                Visit(u.Operand, state);
                break;
            case BinExpr b:
                Visit(b.Left, state);
                Visit(b.Right, state);
                break;
            case CompareExpr c:
                Visit(c.First, state);
                foreach (var (_, e) in c.Ops) Visit(e, state);
                break;
            case IfExpr i:
                Visit(i.Test, state);
                Visit(i.TrueExpr, state);
                VisitOpt(i.FalseExpr, state);
                break;
            case FilterExpr f:
                VisitOpt(f.Target, state);
                VisitArgs(f.Args, state);
                break;
            case TestExpr t:
                Visit(t.Target, state);
                VisitArgs(t.Args, state);
                break;
            case GetAttrExpr g:
                Visit(g.Target, state);
                break;
            case GetItemExpr g:
                Visit(g.Target, state);
                Visit(g.Subscript, state);
                break;
            case SliceExpr s:
                // meta.rs visits the bounds of a slice but not the sliced expression.
                VisitOpt(s.Start, state);
                VisitOpt(s.Stop, state);
                VisitOpt(s.Step, state);
                break;
            case CallExpr c:
                Visit(c.Target, state);
                VisitArgs(c.Args, state);
                break;
            case ListExpr l:
                foreach (var e in l.Items) Visit(e, state);
                break;
            case TupleExpr t:
                foreach (var e in t.Items) Visit(e, state);
                break;
            case MapExpr m:
                for (int i = 0; i < m.Keys.Count; i++)
                {
                    Visit(m.Keys[i], state);
                    Visit(m.Values[i], state);
                }
                break;
        }
    }

    private static void TrackAssign(Expr expr, Tracker state)
    {
        switch (expr)
        {
            case VarExpr v:
                state.Assign(v.Id);
                break;
            case ListExpr l:
                foreach (var e in l.Items) TrackAssign(e, state);
                break;
            case TupleExpr t:
                foreach (var e in t.Items) TrackAssign(e, state);
                break;
        }
    }

    private static void VisitMacro(MacroStmt m, Tracker state, bool declareCaller)
    {
        if (declareCaller) state.Assign("caller");
        foreach (var a in m.Args) TrackAssign(a, state);
        foreach (var d in m.Defaults) Visit(d, state);
        foreach (var s in m.Body) Walk(s, state);
    }

    private static void WalkAll(List<Stmt> body, Tracker state)
    {
        foreach (var s in body) Walk(s, state);
    }

    private static void Walk(Stmt node, Tracker state)
    {
        switch (node)
        {
            case EmitExprStmt e:
                Visit(e.Expr, state);
                break;
            case EmitRawStmt:
                break;
            case ForLoopStmt f:
                state.Push();
                state.Assign("loop");
                Visit(f.Iter, state);
                TrackAssign(f.Target, state);
                VisitOpt(f.FilterExpr, state);
                WalkAll(f.Body, state);
                state.Pop();
                state.Push();
                WalkAll(f.ElseBody, state);
                state.Pop();
                break;
            case IfCondStmt i:
                Visit(i.Expr, state);
                state.Push();
                WalkAll(i.TrueBody, state);
                state.Pop();
                state.Push();
                WalkAll(i.FalseBody, state);
                state.Pop();
                break;
            case WithBlockStmt w:
                state.Push();
                foreach (var (target, expr) in w.Assignments)
                {
                    TrackAssign(target, state);
                    Visit(expr, state);
                }
                WalkAll(w.Body, state);
                state.Pop();
                break;
            case SetStmt s:
                TrackAssign(s.Target, state);
                Visit(s.Expr, state);
                break;
            case AutoEscapeStmt a:
                state.Push();
                WalkAll(a.Body, state);
                state.Pop();
                break;
            case FilterBlockStmt fb:
                state.Push();
                WalkAll(fb.Body, state);
                state.Pop();
                break;
            case SetBlockStmt sb:
                TrackAssign(sb.Target, state);
                state.Push();
                WalkAll(sb.Body, state);
                state.Pop();
                break;
            case BlockStmt b:
                state.Push();
                state.Assign("super");
                WalkAll(b.Body, state);
                state.Pop();
                break;
            case ExtendsStmt or IncludeStmt:
                break;
            case ImportStmt imp:
                TrackAssign(imp.Name, state);
                break;
            case FromImportStmt fi:
                foreach (var (name, alias) in fi.Names) TrackAssign(alias ?? name, state);
                break;
            case MacroStmt m:
                state.Assign(m.Name);
                state.Push();
                VisitMacro(m, state, true);
                state.Pop();
                break;
            case CallBlockStmt cb:
                Visit(cb.Call.Target, state);
                VisitArgs(cb.Call.Args, state);
                state.Push();
                VisitMacro(cb.MacroDecl, state, true);
                state.Pop();
                break;
            case DoStmt d:
                Visit(d.Call.Target, state);
                VisitArgs(d.Call.Args, state);
                break;
        }
    }
}
