// Run from the repository root with .NET 10 and Bash:
// dotnet run scripts/verify-stale-label.cs -- [git-ref] [--live|--self-test]
// --live invokes the real gh CLI and GitHub label API. It re-upserts only the
// existing stale label; it never runs actions/stale or closes issues/PRs.
using System.Diagnostics;
using System.Security.Cryptography;
using System.Text;

static (string Revision, bool Live, bool SelfTest) ParseArguments(string[] values)
{
    string? revision = null;
    string? mode = null;
    foreach (var value in values)
    {
        if (value is "--live" or "--self-test")
        {
            if (mode != null) throw new ArgumentException("Specify one mode exactly once");
            mode = value;
        }
        else if (value.StartsWith('-')) throw new ArgumentException("Unknown option: " + value);
        else if (revision != null) throw new ArgumentException("Specify at most one git revision");
        else revision = value;
    }
    if (mode == "--self-test" && revision != null)
        throw new ArgumentException("--self-test does not accept a git revision");
    return (revision ?? "HEAD", mode == "--live", mode == "--self-test");
}

(string revision, bool live, bool selfTest) parsed;
try { parsed = ParseArguments(args); }
catch (ArgumentException error) { Console.Error.WriteLine(error.Message); return 2; }
var (revision, live, selfTest) = parsed;
var bash = OperatingSystem.IsWindows()
    ? Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.ProgramFiles), "Git", "bin", "bash.exe")
    : "bash";

async Task<(int Code, string Output, string Error)> Run(string executable, params string[] arguments)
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
    return (process.ExitCode, await output, await error);
}

const string expectedLabel = "status: stale|ededed|No recent activity; may be closed if it stays inactive";
const string ghGuard = "[ \"$#\" -eq 10 ] && [ \"$1\" = label ] && [ \"$2\" = create ] && [ \"$3\" = 'status: stale' ] && [ \"$4\" = --repo ] && [ \"$5\" = headroomlabs-ai/headroom ] && [ \"$6\" = --color ] && [ \"$7\" = ededed ] && [ \"$8\" = --description ] && [ \"$9\" = 'No recent activity; may be closed if it stays inactive' ] && [ \"${10}\" = --force ] || exit 99; ";
const string sleepGuard = "[ \"$#\" -eq 1 ] && [ \"$1\" -eq $((sleeps*5)) ] || exit 98; ";

void RequireReviewedSource(string source)
{
    var hash = Convert.ToHexString(SHA256.HashData(Encoding.UTF8.GetBytes(source))).ToLowerInvariant();
    // Only these two independently reviewed shell bodies may execute locally.
    // Updating this list requires reviewing the complete new body first. An
    // arbitrary contributor revision is NOT made safe by the gh/sleep wrappers.
    if (hash is not ("601acaf292d8efa456e8dfb4959f243f51656f95f1bebbbc121e83c994fc8e35" or
                     "b4f0a5de89dc6ce729d35e56a7a694319cd4daf030227243e0942b3cb559011b"))
        throw new Exception("Unreviewed workflow source refused before execution: " + hash);
}

void ValidateLabel((int Code, string Output, string Error) result)
{
    if (result.Code != 0 || result.Output.Trim() != expectedLabel)
        throw new Exception("Live test requires the existing label with unchanged metadata");
}

if (selfTest)
{
    foreach (var invalid in new[] { new[] { "--lve" }, new[] { "HEAD", "other" }, new[] { "--live", "--live" }, new[] { "--live", "--self-test" }, new[] { "HEAD", "--self-test" } })
    {
        var refused = false;
        try { ParseArguments(invalid); }
        catch (ArgumentException) { refused = true; }
        if (!refused) throw new Exception("Invalid CLI arguments were accepted");
    }
    if (ParseArguments(["--live"]).Live != true || ParseArguments(["HEAD"]).Live)
        throw new Exception("CLI mode selection regression");
    var valid = new[] { "label", "create", "status: stale", "--repo", "headroomlabs-ai/headroom", "--color", "ededed", "--description", "No recent activity; may be closed if it stays inactive", "--force" };
    var malformed = new[] { "label", "create", "status:", "stale", "--repo", "headroomlabs-ai/headroom", "--color", "ededed", "--description", "No recent activity; may be closed if it stays inactive", "--force" };
    foreach (var (values, expected) in new[] { (valid, 0), (malformed, 99) })
    {
        var result = await Run(bash, new[] { "--noprofile", "--norc", "-c", ghGuard + "exit 0", "probe" }.Concat(values).ToArray());
        if (result.Code != expected) throw new Exception("Argument-boundary guard regression");
    }
    var sleep = await Run(bash, "--noprofile", "--norc", "-c", "sleeps=1; " + sleepGuard + "exit 0", "probe", "5", "10");
    if (sleep.Code != 98) throw new Exception("Extra sleep operand was accepted");
    ValidateLabel(await Run(bash, "--noprofile", "--norc", "-c", "printf '%s\\n' '" + expectedLabel + "'; printf 'upgrade notice\\n' >&2"));
    var rejected = false;
    try { RequireReviewedSource("echo unreviewed-command"); }
    catch (Exception error) when (error.Message.StartsWith("Unreviewed workflow source refused")) { rejected = true; }
    if (!rejected) throw new Exception("Unreviewed source was accepted");
    Console.WriteLine("PASS self-tests: CLI options, argument boundaries, sleep arity, stderr notices, unreviewed-source rejection");
    return 0;
}

var resolved = await Run("git", "rev-parse", "--verify", "--end-of-options", revision + "^{commit}");
if (resolved.Code != 0) throw new Exception("Invalid commit revision");
var workflow = await Run("git", "show", "--no-ext-diff", "--no-textconv", resolved.Output.Trim() + ":.github/workflows/stale.yml");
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
RequireReviewedSource(body);

// In live mode, establish that the idempotent upsert will preserve metadata.
async Task CheckLabel()
{
    var label = await Run("gh", "api", "repos/headroomlabs-ai/headroom/labels/status:%20stale",
        "--jq", "[.name,.color,.description] | join(\"|\")");
    ValidateLabel(label);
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
        "gh() { calls=$((calls+1)); " + ghGuard + invoke + "; }\n" +
        "sleep() { sleeps=$((sleeps+1)); " + sleepGuard + (live ? "command sleep \"$@\"; " : "") + "}\n" +
        "trap 'echo RESULT:$calls:$sleeps' EXIT\n";
    var run = await Run(bash, "--noprofile", "--norc", "-e", "-c", harness + body);
    var calls = Math.Min(failures + 1, 3);
    var expectedExit = failures == 3 ? 1 : 0;
    var passed = run.Code == expectedExit && run.Output.Contains($"RESULT:{calls}:{Math.Min(failures, 2)}");
    Console.WriteLine($"{(passed ? "PASS" : "FAIL")} {(live ? "live" : "offline")} initial failures={failures}, expected calls={calls}, expected exit={expectedExit}, observed exit={run.Code}");
    Console.Write(run.Output);
    Console.Error.Write(run.Error);
    failed |= !passed;
}
if (live) await CheckLabel();
return failed ? 1 : 0;
