// .NET 10, no NuGet dependencies. Run from the repository root:
// dotnet run scripts/verify-npm-audit-policy.cs -- [python-interpreter]
// To verify a real report: -- <python> <matrix-directory> <audit-json>
// Executes the existing CI Python checker; it does not reimplement its policy.
using System.Diagnostics;
using System.Text.Json.Nodes;

var python = args.Length > 0 ? args[0] : OperatingSystem.IsWindows() ? "python" : "python3";
var lines = await File.ReadAllLinesAsync(".github/workflows/security.yml");
var start = Array.FindIndex(lines, line => line.Trim() == "python3 - \"$RUNNER_TEMP/audit.json\" <<'PY'");
if (start < 0) throw new Exception("CI audit checker not found");
var end = Array.FindIndex(lines, start + 1, line => line.Trim() == "PY");
if (end < 0) throw new Exception("CI audit checker terminator not found");
var source = string.Join('\n', lines[(start + 1)..end].Select(line => line.Length >= 10 ? line[10..] : line));

async Task<(int Code, string Output)> Run(string directory, string matrixDirectory, string audit)
{
    var info = new ProcessStartInfo(python)
    {
        WorkingDirectory = directory, UseShellExecute = false, CreateNoWindow = true,
        RedirectStandardOutput = true, RedirectStandardError = true
    };
    info.Environment["AUDIT_DIRECTORY"] = matrixDirectory;
    foreach (var argument in new[] { "-c", source, audit }) info.ArgumentList.Add(argument);
    using var process = Process.Start(info)!;
    var stdout = process.StandardOutput.ReadToEndAsync();
    var stderr = process.StandardError.ReadToEndAsync();
    using var timeout = new CancellationTokenSource(TimeSpan.FromSeconds(15));
    try { await process.WaitForExitAsync(timeout.Token); }
    catch (OperationCanceledException) { process.Kill(entireProcessTree: true); throw; }
    return (process.ExitCode, await stdout + await stderr);
}

if (args.Length == 3)
{
    var result = await Run(Path.GetFullPath(args[1]), args[1].Replace('\\', '/'), Path.GetFullPath(args[2]));
    Console.Write(result.Output);
    return result.Code;
}
if (args.Length > 1) throw new ArgumentException("Expected interpreter alone, or interpreter/directory/report");
var scenarios = new[]
{
    new Scenario("existing bundled exception", true, Node: "node_modules/npm/node_modules/tar", Bundled: true),
    new Scenario("approved OpenCode dev entry", true),
    new Scenario("approved private E2E entry", true, Directory: "e2e/wrap/tools", Dev: false, Private: true, Package: "headroom-wrap-e2e-tools"),
    new Scenario("OpenCode production entry denied", false, Dev: false),
    new Scenario("another directory denied", false, Directory: "docs"),
    new Scenario("missing directory denied", false, Directory: ""),
    new Scenario("non-private E2E denied", false, Directory: "e2e/wrap/tools", Package: "headroom-wrap-e2e-tools"),
    new Scenario("another private package denied", false, Directory: "e2e/wrap/tools", Private: true),
    new Scenario("another lock path denied", false, Node: "node_modules/other/node_modules/tar"),
    new Scenario("another version denied", false, Version: "7.5.23"),
    new Scenario("another pinned version denied", false, Version: "7.5.23", Pin: "7.5.23"),
    new Scenario("another advisory denied", false, Advisory: "GHSA-other-advisory"),
    new Scenario("expired policy denied", false, Expires: "2000-01-01"),
    new Scenario("extended cutoff denied", false, Expires: "2026-12-16"),
    new Scenario("unlisted finding denied", false, Unlisted: true),
    new Scenario("stale exception denied", false, Empty: true),
    new Scenario("missing inherited finding denied", false, InheritedMissing: true)
};
foreach (var scenario in scenarios)
{
    var directory = Path.Combine(Path.GetTempPath(), "headroom-audit-" + Guid.NewGuid().ToString("N"));
    Directory.CreateDirectory(directory);
    try
    {
        var policy = new JsonObject
        {
            ["expires"] = scenario.Expires,
            ["advisories"] = new JsonObject { [scenario.Advisory] = new JsonObject { [scenario.Node] = scenario.Pin } }
        };
        var locked = new JsonObject { ["packages"] = new JsonObject { [scenario.Node] = new JsonObject
        {
            ["version"] = scenario.Version, ["dev"] = scenario.Dev, ["inBundle"] = scenario.Bundled
        } } };
        var report = new JsonObject { ["vulnerabilities"] = new JsonObject() };
        if (!scenario.Empty)
            report["vulnerabilities"]!["tar"] = new JsonObject
            {
                ["via"] = scenario.InheritedMissing ? new JsonArray("absent-package") : new JsonArray(new JsonObject
                {
                    ["url"] = "https://github.com/advisories/" + (scenario.Unlisted ? "GHSA-unlisted" : scenario.Advisory), ["severity"] = "high"
                }),
                ["nodes"] = new JsonArray(scenario.Node)
            };
        var package = new JsonObject { ["name"] = scenario.Package, ["private"] = scenario.Private };
        foreach (var (name, value) in new[] { ("npm-audit-exceptions.json", policy), ("package-lock.json", locked), ("audit.json", report), ("package.json", package) })
            await File.WriteAllTextAsync(Path.Combine(directory, name), value.ToJsonString());
        var result = await Run(directory, scenario.Directory, Path.Combine(directory, "audit.json"));
        var expected = scenario.Allowed && DateOnly.FromDateTime(DateTime.Today) <= DateOnly.Parse(scenario.Expires);
        if ((result.Code == 0) != expected) throw new Exception(scenario.Name + ": " + result.Output);
        Console.WriteLine("PASS " + scenario.Name);
    }
    finally
    {
        // Delete only this fixture's four known files; no recursive cleanup.
        foreach (var name in new[] { "npm-audit-exceptions.json", "package-lock.json", "audit.json", "package.json" })
            File.Delete(Path.Combine(directory, name));
        Directory.Delete(directory);
    }
}
Console.WriteLine($"PASS all {scenarios.Length} CI policy cases");
return 0;

record Scenario(string Name, bool Allowed, string Directory = "plugins/opencode", bool Dev = true,
    bool Private = false, string Package = "fixture", string Node = "node_modules/tar", bool Bundled = false,
    string Version = "7.5.22", string Pin = "7.5.22", string Advisory = "GHSA-25mm-r35j-6hgm",
    string Expires = "2026-12-15", bool Unlisted = false, bool Empty = false, bool InheritedMissing = false);
