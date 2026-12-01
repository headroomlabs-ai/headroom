// Run from the repository root with .NET 10 and Bash:
// dotnet run scripts/verify-stale-label.cs -- [git-ref] [--live]
// --live invokes the real gh CLI and GitHub label API. It re-upserts only the
// existing stale label; it never runs actions/stale or closes issues/PRs.
using System.Diagnostics;

var live = args.Contains("--live");
var revision = args.FirstOrDefault(arg => arg != "--live") ?? "HEAD";
var bash = OperatingSystem.IsWindows()
    ? Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.ProgramFiles), "Git", "bin", "bash.exe")
    : "bash";

async Task<(int Code, string Output)> Run(string executable, params string[] arguments)
{
    var info = new ProcessStartInfo(executable)
    {
        UseShellExecute = false, CreateNoWindow = true,
        RedirectStandardOutput = true, RedirectStandardError = true
    };
    // Never inherit HTTP debug logging that could print authentication headers.
    info.Environment["GH_DEBUG"] = "";
    foreach (var argument in arguments) info.ArgumentList.Add(argument);
    using var process = Process.Start(info) ?? throw new Exception("Process failed to start");
    var output = process.StandardOutput.ReadToEndAsync();
    var error = process.StandardError.ReadToEndAsync();
    using var timeout = new CancellationTokenSource(TimeSpan.FromSeconds(60));
    try { await process.WaitForExitAsync(timeout.Token); }
    catch (OperationCanceledException) { process.Kill(entireProcessTree: true); throw; }
    return (process.ExitCode, await output + await error);
}

var workflow = await Run("git", "show", revision + ":.github/workflows/stale.yml");
if (workflow.Code != 0) throw new Exception(workflow.Output);
var lines = workflow.Output.Replace("\r", "").Split('\n');
var step = Array.FindIndex(lines, line => line.Trim() == "- name: Ensure stale label exists");
var start = step < 0 ? -1 : Array.FindIndex(lines, step, line => line.Trim() == "run: |");
if (start < 0) throw new Exception("Stale label step not found");
var script = new List<string>();
foreach (var line in lines.Skip(start + 1))
{
    if (line.Length > 0 && !line.StartsWith("          ")) break;
    script.Add(line.Length >= 10 ? line[10..] : line);
}
var body = string.Join('\n', script).Replace("${{ github.repository }}", "headroomlabs-ai/headroom");
if (string.IsNullOrWhiteSpace(body)) throw new Exception("Stale label step is empty");

// In live mode, establish that the idempotent upsert will preserve metadata.
const string expectedLabel = "status: stale|ededed|No recent activity; may be closed if it stays inactive";
async Task CheckLabel()
{
    var label = await Run("gh", "api", "repos/headroomlabs-ai/headroom/labels/status:%20stale",
        "--jq", "[.name,.color,.description] | join(\"|\")");
    if (label.Code != 0 || label.Output.Trim() != expectedLabel)
        throw new Exception("Live test requires the existing label with unchanged metadata");
}
if (live) await CheckLabel();
var failed = false;
foreach (var failures in new[] { 0, 1, 2, 3 })
{
    // Real gh processes encounter refused local proxy connections for the first
    // N calls, then contact GitHub normally. No synthetic CLI/API result is used.
    var invoke = live
        ? "if [ $calls -le " + failures + " ]; then HTTPS_PROXY=http://127.0.0.1:1 HTTP_PROXY=http://127.0.0.1:1 ALL_PROXY=http://127.0.0.1:1 NO_PROXY= command gh \"$@\"; else command gh \"$@\"; fi"
        : "[ $calls -gt " + failures + " ]";
    var harness = "calls=0\nsleeps=0\n" +
        "gh() { calls=$((calls+1)); [ \"$*\" = 'label create status: stale --repo headroomlabs-ai/headroom --color ededed --description No recent activity; may be closed if it stays inactive --force' ] || exit 99; " + invoke + "; }\n" +
        "sleep() { sleeps=$((sleeps+1)); [ \"$1\" -eq $((sleeps*5)) ] || exit 98; " + (live ? "command sleep \"$@\"; " : "") + "}\n" +
        "trap 'echo RESULT:$calls:$sleeps' EXIT\n";
    var run = await Run(bash, "--noprofile", "--norc", "-e", "-c", harness + body);
    var calls = Math.Min(failures + 1, 3);
    var expectedExit = failures == 3 ? 1 : 0;
    var passed = run.Code == expectedExit && run.Output.Contains($"RESULT:{calls}:{Math.Min(failures, 2)}");
    Console.WriteLine($"{(passed ? "PASS" : "FAIL")} {(live ? "live" : "offline")} initial failures={failures}, expected calls={calls}, expected exit={expectedExit}, observed exit={run.Code}");
    Console.Write(run.Output);
    failed |= !passed;
}
if (live) await CheckLabel();
return failed ? 1 : 0;
