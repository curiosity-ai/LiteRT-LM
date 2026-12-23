import re, sys
src = open(sys.argv[1]).read()
body = src[src.index("let r = match name {"):src.index("_ => return None")]
arms = re.split(r'\n\s+"([a-z0-9\-]+)" => ', body)
out = []
for i in range(1, len(arms), 2):
    name, arm = arms[i], arms[i+1]
    # strip comments
    lines = [re.sub(r'//[^"\n]*$', '', l) for l in arm.split('\n')]
    arm = '\n'.join(lines)
    parts = re.findall(r'r"((?:[^"])*)"', arm)
    out.append((name, ''.join(parts)))
def cs(s): return '@"' + s.replace('"', '""') + '"'
print("// Port of llguidance-1.9.1/src/json/formats.rs (lookup_format). GENERATED from the crate source by")
print("// tools/golden/gen_llg_formats.py; do not edit.\n")
print("namespace LiteRT.LM.LLGuidance.Json;\n")
print("internal static class Formats\n{")
print("    public static string? LookupFormat(string name) => name switch\n    {")
for n, r in out:
    print(f'        "{n}" => {cs(r)},')
print("        _ => null,\n    };\n}")
