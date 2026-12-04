using Mono.Cecil;
using Mono.Cecil.Cil;

namespace Sts2Patcher;

/// <summary>
/// Non-destructive IL patcher for Slay the Spire 2 headless execution.
/// Reads untouched DLLs from gamebin/raw/ and writes patched output to gamebin/patched/.
/// Adapted from the MIT-licensed sts2-cli headless patching technique.
/// </summary>
internal static class Program
{
    private static int Main(string[] args)
    {
        var repoRoot = Path.GetFullPath(Path.Combine(AppContext.BaseDirectory, "..", "..", "..", "..", ".."));
        var rawDir = args.Length > 0 ? Path.GetFullPath(args[0]) : Path.Combine(repoRoot, "gamebin", "raw");
        var outDir = args.Length > 1 ? Path.GetFullPath(args[1]) : Path.Combine(repoRoot, "gamebin", "patched");

        var srcDll = Path.Combine(rawDir, "sts2.dll");
        if (!File.Exists(srcDll))
        {
            Console.Error.WriteLine($"[ERROR] sts2.dll not found at: {srcDll}");
            Console.Error.WriteLine("Run `python3 scripts/import_game.py` first.");
            return 1;
        }

        Directory.CreateDirectory(outDir);

        // Copy all supporting DLLs untouched into patched/
        foreach (var file in Directory.GetFiles(rawDir, "*.dll"))
        {
            var name = Path.GetFileName(file);
            if (string.Equals(name, "sts2.dll", StringComparison.OrdinalIgnoreCase))
                continue;
            File.Copy(file, Path.Combine(outDir, name), overwrite: true);
        }

        var resolver = new DefaultAssemblyResolver();
        resolver.AddSearchDirectory(rawDir);

        using var module = ModuleDefinition.ReadModule(srcDll, new ReaderParameters
        {
            AssemblyResolver = resolver,
            ReadingMode = ReadingMode.Deferred,
        });

        int yieldPatches = 0;
        int queueWaitPatches = 0;
        int audioPatches = 0;

        // Patch 1: YieldAwaiter.get_IsCompleted -> true (prevents async deadlocks in headless mode)
        foreach (var type in module.Types)
        {
            foreach (var nested in type.NestedTypes)
            {
                foreach (var nested2 in nested.NestedTypes)
                {
                    if (nested2.Name.Contains("YieldAwaiter", StringComparison.Ordinal) || nested2.Name == "<>c")
                    {
                        foreach (var method in nested2.Methods)
                        {
                            if (method.Name == "get_IsCompleted" && method.Body != null)
                            {
                                var il = method.Body.GetILProcessor();
                                il.Body.Instructions.Clear();
                                il.Emit(OpCodes.Ldc_I4_1);
                                il.Emit(OpCodes.Ret);
                                yieldPatches++;
                                Console.WriteLine($"  [PATCH] {type.Name}.{nested.Name}.{nested2.Name}.get_IsCompleted -> true");
                            }
                        }
                    }
                }
            }
        }

        // Patch 2: WaitUntilQueueIsEmptyOrWaitingOnNonPlayerDrivenAction -> Task.CompletedTask
        foreach (var type in module.Types)
        {
            foreach (var method in type.Methods)
            {
                if (method.Name == "WaitUntilQueueIsEmptyOrWaitingOnNonPlayerDrivenAction" && method.Body != null)
                {
                    var il = method.Body.GetILProcessor();
                    il.Body.Instructions.Clear();
                    var completedProp = module.ImportReference(
                        typeof(Task).GetProperty(nameof(Task.CompletedTask))!.GetGetMethod()!);
                    il.Emit(OpCodes.Call, completedProp);
                    il.Emit(OpCodes.Ret);
                    queueWaitPatches++;
                    Console.WriteLine($"  [PATCH] {type.Name}.{method.Name} -> Task.CompletedTask");
                }
            }
        }

        // Patch 3: NDebugAudioManager.Play/Stop/StopAll -> no-op (prevents headless event audio NRE / Godot audio JIT issues)
        foreach (var type in module.Types)
        {
            if (type.Name == "NDebugAudioManager")
            {
                foreach (var method in type.Methods)
                {
                    if (method.Body == null) continue;
                    if (method.Name == "Play")
                    {
                        var il = method.Body.GetILProcessor();
                        il.Body.Variables.Clear();
                        il.Body.ExceptionHandlers.Clear();
                        il.Body.Instructions.Clear();
                        il.Emit(OpCodes.Ldc_I4_0);
                        il.Emit(OpCodes.Ret);
                        audioPatches++;
                        Console.WriteLine($"  [PATCH] {type.Name}.{method.Name} -> return 0");
                    }
                    else if (method.Name is "Stop" or "StopAll")
                    {
                        var il = method.Body.GetILProcessor();
                        il.Body.Variables.Clear();
                        il.Body.ExceptionHandlers.Clear();
                        il.Body.Instructions.Clear();
                        il.Emit(OpCodes.Ret);
                        audioPatches++;
                        Console.WriteLine($"  [PATCH] {type.Name}.{method.Name} -> no-op");
                    }
                }
            }
        }

        // Patch 4: NGame.ScreenRumble / ScreenShake -> no-op body + change callvirt -> call so null NGame.Instance never NREs
        int vfxPatches = 0;
        var safeNoOpTargets = new HashSet<string>(StringComparer.Ordinal);
        foreach (var type in module.Types)
        {
            if (type.Name == "NGame")
            {
                foreach (var method in type.Methods)
                {
                    if (method.Body != null && method.ReturnType.FullName == "System.Void" &&
                        (method.Name.StartsWith("ScreenShake", StringComparison.Ordinal) ||
                         method.Name.StartsWith("ScreenRumble", StringComparison.Ordinal) ||
                         method.Name == "DoHitStop" ||
                         method.Name == "SetScreenShakeTarget" ||
                         method.Name == "ClearScreenShakeTarget" ||
                         method.Name == "SetScreenshakeMultiplier"))
                    {
                        var il = method.Body.GetILProcessor();
                        il.Body.Variables.Clear();
                        il.Body.ExceptionHandlers.Clear();
                        il.Body.Instructions.Clear();
                        il.Emit(OpCodes.Ret);
                        safeNoOpTargets.Add(method.FullName);
                        vfxPatches++;
                        Console.WriteLine($"  [PATCH] {type.Name}.{method.Name} -> no-op");
                    }
                }
            }
        }
        if (safeNoOpTargets.Count > 0)
        {
            static void RewriteCallvirts(TypeDefinition t, HashSet<string> targets, ref int count)
            {
                foreach (var m in t.Methods)
                {
                    if (!m.HasBody) continue;
                    foreach (var ins in m.Body.Instructions)
                    {
                        if (ins.OpCode == OpCodes.Callvirt && ins.Operand is MethodReference mr && targets.Contains(mr.FullName))
                        {
                            ins.OpCode = OpCodes.Call;
                            count++;
                        }
                    }
                }
                foreach (var nt in t.NestedTypes)
                    RewriteCallvirts(nt, targets, ref count);
            }
            foreach (var type in module.Types)
                RewriteCallvirts(type, safeNoOpTargets, ref vfxPatches);
        }

        // Convert PE header to AnyCPU (ILOnly, I386, non-32bit-required) so a Mac ARM64 Steam sts2.dll
        // runs identically on macOS ARM64, Linux x86_64 (Kaggle / Modal), and Windows x64!
        module.Architecture = TargetArchitecture.I386;
        module.Attributes = (module.Attributes | ModuleAttributes.ILOnly)
            & ~(ModuleAttributes.Required32Bit | ModuleAttributes.Preferred32Bit);

        var outDll = Path.Combine(outDir, "sts2.dll");
        module.Write(outDll);
        Console.WriteLine($"Patched sts2.dll written to {outDll} (yield={yieldPatches}, queueWait={queueWaitPatches}, audio={audioPatches}, vfx={vfxPatches})");

        if (yieldPatches == 0 && queueWaitPatches == 0)
        {
            Console.Error.WriteLine("[WARN] 0 IL patches matched! Game version may have refactored async helpers.");
            return 2;
        }
        return 0;
    }
}
