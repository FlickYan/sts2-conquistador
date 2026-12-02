using Mono.Cecil;

namespace Sts2Inspector;

/// <summary>
/// Lightweight Mono.Cecil inspector for querying sts2.dll types, methods, properties, and enums
/// across game updates without needing external decompilers.
/// </summary>
internal static class Program
{
    private static int Main(string[] args)
    {
        if (args.Length < 2)
        {
            Console.WriteLine("Usage: Sts2Inspector <path-to-sts2.dll> <TypeNameSubstring> [TypeNameSubstring2 ...]");
            return 1;
        }

        var dllPath = Path.GetFullPath(args[0]);
        var resolver = new DefaultAssemblyResolver();
        resolver.AddSearchDirectory(Path.GetDirectoryName(dllPath)!);

        using var module = ModuleDefinition.ReadModule(dllPath, new ReaderParameters
        {
            AssemblyResolver = resolver,
            ReadingMode = ReadingMode.Deferred,
        });

        var dumpCalls = args.Length > 2 && args[1] == "--calls";
        var queries = dumpCalls ? args[2..] : args[1..];
        foreach (var q in queries)
        {
            Console.WriteLine($"================ QUERY: {q} ================");
            var matches = module.Types
                .Where(t => t.Name.Contains(q, StringComparison.OrdinalIgnoreCase) ||
                            t.FullName.Contains(q, StringComparison.OrdinalIgnoreCase))
                .OrderBy(t => t.FullName)
                .ToList();

            if (matches.Count == 0)
            {
                Console.WriteLine("  (no matching types)");
                continue;
            }

            if (dumpCalls)
            {
                foreach (var t in matches.Take(5))
                {
                    Console.WriteLine($"TYPE {t.FullName}");
                    var allTypes = new List<TypeDefinition> { t };
                    allTypes.AddRange(t.NestedTypes);
                    foreach (var nt in allTypes)
                    {
                        foreach (var m in nt.Methods.Where(m => m.HasBody))
                        {
                            Console.WriteLine($"  METHOD {nt.Name}.{m.Name}:");
                            foreach (var ins in m.Body.Instructions)
                            {
                                if (ins.Operand is MethodReference mr)
                                    Console.WriteLine($"    {ins.OpCode} {mr.DeclaringType.Name}.{mr.Name}");
                                else if (ins.Operand is string s)
                                    Console.WriteLine($"    ldstr \"{s}\"");
                            }
                        }
                    }
                }
                continue;
            }

            foreach (var t in matches.Take(20))
            {
                Console.WriteLine($"TYPE {t.FullName} (Base: {t.BaseType?.FullName ?? "none"})");
                if (t.IsEnum)
                {
                    foreach (var f in t.Fields.Where(f => f.HasConstant))
                        Console.WriteLine($"  ENUM {f.Name} = {f.Constant}");
                    continue;
                }
                foreach (var f in t.Fields.Where(f => !f.Name.Contains("k__BackingField")))
                {
                    var attrs = string.Join(" ", f.CustomAttributes.Select(a =>
                        a.AttributeType.Name + "(" + string.Join(",", a.ConstructorArguments.Select(ca => ca.Value)) + ")"));
                    Console.WriteLine($"  FIELD {f.FieldType.Name} {f.Name} {attrs}");
                }
                foreach (var p in t.Properties)
                    Console.WriteLine($"  PROP {p.PropertyType.Name} {p.Name}");
                foreach (var e in t.Events)
                    Console.WriteLine($"  EVENT {e.EventType.FullName} {e.Name}");
                foreach (var m in t.Methods.Where(m => !m.IsGetter && !m.IsSetter && !m.Name.StartsWith("<")))
                {
                    var parms = string.Join(", ", m.Parameters.Select(p => $"{p.ParameterType.Name} {p.Name}"));
                    var mod = m.IsStatic ? "static " : "";
                    var vis = m.IsPublic ? "public " : (m.IsAssembly ? "internal " : "private ");
                    Console.WriteLine($"  METH {vis}{mod}{m.ReturnType.Name} {m.Name}({parms})");
                }
            }
        }
        return 0;
    }
}
