using System.Text.Json;

var builder = WebApplication.CreateBuilder(args);
var app = builder.Build();

app.MapGet("/health", () => Results.Json(new { status = "ok", role = "sfd_bridge_dotnet" }));

app.MapPost("/context", async (HttpRequest req) =>
{
    if (!CheckToken(req)) return Results.Unauthorized();
    var txt = await new StreamReader(req.Body).ReadToEndAsync();
    using var doc = JsonDocument.Parse(txt);
    var n = CountGridIds(doc.RootElement);
    return Results.Json(new { ok = true, grid_count = n });
});

app.MapPost("/execute", async (HttpRequest req) =>
{
    if (!CheckToken(req)) return Results.Unauthorized();
    using var doc = await JsonDocument.ParseAsync(req.Body);
    var root = doc.RootElement;
    if (!root.TryGetProperty("steps", out var stepsEl) || stepsEl.ValueKind != JsonValueKind.Array)
    {
        return Results.Json(new
        {
            ok = false,
            error_code = "INVALID_JSON",
            message = "steps array required",
            results = Array.Empty<object>(),
        });
    }

    var results = new List<object>();
    var i = 0;
    foreach (var step in stepsEl.EnumerateArray())
    {
        if (!step.TryGetProperty("op", out var opEl))
        {
            results.Add(new { step_index = i, ok = false, op = "", executor_hint = "MISSING_FIELD", message = "op required" });
            return Results.Json(new { ok = false, results, error_code = "MISSING_FIELD" });
        }
        var op = opEl.GetString() ?? "";
        if (op is not ("InitSfdSystem" or "SetActiveGrid" or "CreatePanel" or "CreateStiffener" or "CreateOpening"))
        {
            results.Add(new { step_index = i, ok = false, op, executor_hint = "UNKNOWN_OP", message = $"Unknown op: {op}" });
            return Results.Json(new { ok = false, results, error_code = "UNKNOWN_OP" });
        }
        results.Add(new { step_index = i, ok = true, op, echo = new Dictionary<string, string> { ["stub"] = "dotnet" } });
        i++;
    }
    return Results.Json(new { ok = true, trace_id = (string?)null, catia_connected = (bool?)null, results });
});

var bind = Environment.GetEnvironmentVariable("SFD_BRIDGE_BIND") ?? "127.0.0.1";
var port = int.TryParse(Environment.GetEnvironmentVariable("SFD_BRIDGE_PORT"), out var p) ? p : 8765;
app.Urls.Add($"http://{bind}:{port}");
app.Run();

static bool CheckToken(HttpRequest req)
{
    var t = Environment.GetEnvironmentVariable("SFD_BRIDGE_TOKEN")?.Trim() ?? "";
    if (string.IsNullOrEmpty(t)) return true;
    var h = req.Headers["X-SFD-Token"].ToString();
    return string.Equals(h, t, StringComparison.Ordinal);
}

static int CountGridIds(JsonElement root)
{
    if (root.ValueKind != JsonValueKind.Object)
        return 0;
    var n = 0;
    if (root.TryGetProperty("grid_dictionary", out var gd) && gd.ValueKind == JsonValueKind.Object)
    {
        foreach (var prop in gd.EnumerateObject())
        {
            if (prop.Value.ValueKind != JsonValueKind.Array) continue;
            foreach (var item in prop.Value.EnumerateArray())
            {
                if (item.TryGetProperty("id", out _))
                    n++;
            }
        }
    }
    if (root.TryGetProperty("semantic_aliases", out var al) && al.ValueKind == JsonValueKind.Object)
        n += al.EnumerateObject().Count();
    return n;
}
