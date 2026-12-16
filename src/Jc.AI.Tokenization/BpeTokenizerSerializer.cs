using System.Text.Json;
using System.Text.Json.Serialization;

namespace Jc.AI.Tokenization;

public static class BpeTokenizerSerializer
{
    private const int CurrentVersion = 1;

    public static string ToJson(BpeTokenizer tokenizer)
    {
        ArgumentNullException.ThrowIfNull(tokenizer);
        return JsonSerializer.Serialize(ToModelFile(tokenizer), BpeTokenizerJsonContext.Default.BpeModelFile);
    }

    public static BpeTokenizer FromJson(string json)
    {
        ArgumentNullException.ThrowIfNull(json);

        BpeModelFile? model;
        try
        {
            model = JsonSerializer.Deserialize(json, BpeTokenizerJsonContext.Default.BpeModelFile);
        }
        catch (JsonException error)
        {
            throw new InvalidOperationException("Invalid BPE model JSON.", error);
        }

        return FromModelFile(model);
    }

    public static void WriteTo(BpeTokenizer tokenizer, Stream stream)
    {
        ArgumentNullException.ThrowIfNull(tokenizer);
        ArgumentNullException.ThrowIfNull(stream);

        JsonSerializer.Serialize(stream, ToModelFile(tokenizer), BpeTokenizerJsonContext.Default.BpeModelFile);
    }

    public static BpeTokenizer ReadFrom(Stream stream)
    {
        ArgumentNullException.ThrowIfNull(stream);

        BpeModelFile? model;
        try
        {
            model = JsonSerializer.Deserialize(stream, BpeTokenizerJsonContext.Default.BpeModelFile);
        }
        catch (JsonException error)
        {
            throw new InvalidOperationException("Invalid BPE model JSON.", error);
        }

        return FromModelFile(model);
    }

    public static void Save(BpeTokenizer tokenizer, string path)
    {
        ArgumentNullException.ThrowIfNull(tokenizer);
        if (string.IsNullOrWhiteSpace(path))
        {
            throw new ArgumentException("A BPE model path is required.", nameof(path));
        }

        var temporary = path + "." + Guid.NewGuid().ToString("N") + ".tmp";
        try
        {
            using (var stream = File.Create(temporary))
            {
                WriteTo(tokenizer, stream);
            }

            File.Move(temporary, path, overwrite: true);
        }
        finally
        {
            File.Delete(temporary);
        }
    }

    public static BpeTokenizer Load(string path)
    {
        if (string.IsNullOrWhiteSpace(path))
        {
            throw new ArgumentException("A BPE model path is required.", nameof(path));
        }

        using var stream = File.OpenRead(path);
        return ReadFrom(stream);
    }

    private static BpeModelFile ToModelFile(BpeTokenizer tokenizer) =>
        new(
            CurrentVersion,
            new Dictionary<string, int> { [BpeTokenizer.EndTokenText] = BpeTokenizer.EndToken },
            [.. tokenizer.Merges.Select(merge => new[] { merge.Left, merge.Right })]);

    private static BpeTokenizer FromModelFile(BpeModelFile? model)
    {
        if (model is null || model.Version != CurrentVersion || model.SpecialTokens is null || model.Merges is null)
        {
            throw new InvalidOperationException(
                "Expected a version-1 BPE model with specialTokens and merges.");
        }

        if (model.SpecialTokens.Count != 1 ||
            !model.SpecialTokens.TryGetValue(BpeTokenizer.EndTokenText, out var endTokenId) ||
            endTokenId != BpeTokenizer.EndToken)
        {
            throw new InvalidOperationException(
                $"Expected specialTokens to contain only {BpeTokenizer.EndTokenText}: {BpeTokenizer.EndToken}.");
        }

        var merges = new BpeTokenizer.Merge[model.Merges.Length];
        for (var i = 0; i < model.Merges.Length; i++)
        {
            var pair = model.Merges[i];
            if (pair is not { Length: 2 })
            {
                throw new ArgumentException(
                    $"Invalid merge at index {i}. Each merge must be a two-element [left, right] array.");
            }

            merges[i] = new BpeTokenizer.Merge(pair[0], pair[1]);
        }

        return BpeTokenizer.FromMerges(merges);
    }
}

internal sealed record BpeModelFile(int Version, Dictionary<string, int> SpecialTokens, int[][] Merges);

[JsonSourceGenerationOptions(
    PropertyNamingPolicy = JsonKnownNamingPolicy.CamelCase,
    WriteIndented = true)]
[JsonSerializable(typeof(BpeModelFile))]
internal partial class BpeTokenizerJsonContext : JsonSerializerContext;
