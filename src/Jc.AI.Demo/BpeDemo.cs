using System.Text;
using System.Text.Json;
using Jc.AI.Tokenization;

namespace Jc.AI.Demo;

internal static class BpeDemo
{
    public const string DefaultText = "Mira visits Zürich 😀.";

    public static void TrainAndRun(string input, int maxMerges)
    {
        var training = Dataset.Load();
        var validation = File.ReadAllText(Path.Combine(AppContext.BaseDirectory, "data", "validation.txt"));
        var tokenizer = BpeTokenizer.Train(training, maxMerges);
        var inputIds = tokenizer.Encode(input);
        var validationIds = tokenizer.Encode(validation);
        Console.WriteLine("Phase 6: byte-based BPE (whole-text merges).");
        Console.WriteLine($"Merge budget: {maxMerges}; learned: {tokenizer.Merges.Count}");
        for (var i = 0; i < tokenizer.Merges.Count; i++)
        {
            var merge = tokenizer.Merges[i];
            var bytes = tokenizer.GetTokenBytes(257 + i);
            var preview = bytes.All(value => value < 128)
                ? "; text=" + JsonSerializer.Serialize(Encoding.ASCII.GetString(bytes))
                : "";
            Console.WriteLine(
                $"{257 + i}: {merge.Left} + {merge.Right}; count={merge.Count}; hex={Convert.ToHexString(bytes)}{preview}");
        }

        Console.WriteLine(
            $"Vocabulary: {tokenizer.VocabularySize} IDs (256 bytes + 1 reserved end token + {tokenizer.Merges.Count} merges)");
        PrintCounts("Training", training, tokenizer.Encode(training));
        PrintCounts("Validation", validation, validationIds);
        var character = new CharacterTokenizer(training);
        Console.WriteLine(input.All(value => character.Vocabulary.Contains(value))
            ? $"Character tokenizer: {character.Encode(input).Length} tokens for this input"
            : "Character tokenizer: cannot encode this input (unknown code units)");

        Directory.CreateDirectory("artifacts");
        const string path = "artifacts/bpe.json";
        BpeTokenizerSerializer.Save(tokenizer, path);
        var loaded = BpeTokenizerSerializer.Load(path);
        if (!loaded.Encode(input).SequenceEqual(inputIds))
        {
            throw new InvalidOperationException("Reloaded BPE rules changed token IDs.");
        }

        Console.WriteLine($"Saved and reloaded: {path}; token IDs identical");
        PrintSample(input, loaded);
    }

    public static void LoadAndRun(string path, string input)
    {
        var tokenizer = BpeTokenizerSerializer.Load(path);
        Console.WriteLine($"Loaded: {path}; vocabulary: {tokenizer.VocabularySize} IDs");
        PrintSample(input, tokenizer);
    }

    private static void PrintCounts(string label, string text, int[] ids) =>
        Console.WriteLine(
            $"{label}: {text.Length} UTF-16 units; {Encoding.UTF8.GetByteCount(text)} UTF-8 bytes; {ids.Length} BPE tokens");

    private static void PrintSample(string input, BpeTokenizer tokenizer)
    {
        var ids = tokenizer.Encode(input);
        var decoded = tokenizer.Decode(ids);
        if (decoded != input)
        {
            throw new InvalidOperationException("BPE round trip changed the input.");
        }

        Console.WriteLine($"Input: {JsonSerializer.Serialize(input)}");
        PrintCounts("Input counts", input, ids);
        Console.WriteLine($"Token IDs: [{string.Join(", ", ids)}]");
        Console.WriteLine($"Decoded: {JsonSerializer.Serialize(decoded)}");
        Console.WriteLine("Round trip: exact");
    }
}
