using System.Text;
using System.Text.Json;

namespace Jc.AI.Tokenization;

public sealed class BpeTokenizer : ITokenizer
{
    public const int EndToken = 256;
    public const int MaxMerges = 64;
    private static readonly UTF8Encoding Utf8 = new(false, true);
    private static readonly JsonSerializerOptions JsonOptions = new() { WriteIndented = true };
    private readonly List<byte[]> _pieces = new();
    internal IReadOnlyList<Merge> Merges { get; }
    public int VocabularySize => _pieces.Count;

    internal sealed record Merge(int Left, int Right, int Count);

    internal sealed record ModelFile(int Version, Merge[] Merges);

    private BpeTokenizer(Merge[] merges)
    {
        if (merges.Length > MaxMerges)
        {
            throw new ArgumentException($"Too many merges: {merges.Length} > {MaxMerges}");
        }

        for (var id = 0; id < 256; id++)
        {
            _pieces.Add([(byte)id]);
        }

        _pieces.Add([]); // Reserve 256 for end-of-example
        var seen = new HashSet<(int, int)>();
        foreach (var merge in merges)
        {
            if (merge is null || merge.Count <= 0 || !IsTextToken(merge.Left) || !IsTextToken(merge.Right) ||
                !seen.Add((merge.Left, merge.Right)))
            {
                throw new ArgumentException(
                    $"Invalid merge: {merge}. Use distinct pairs of existing text tokens and a positive count.");
            }

            if (_pieces[merge.Left].Length + _pieces[merge.Right].Length > 4096)
            {
                throw new ArgumentException("A BPE token exceeds the 4096-byte limit.");
            }

            _pieces.Add([.. _pieces[merge.Left], .. _pieces[merge.Right]]);
        }

        Merges = Array.AsReadOnly([.. merges]);
    }

    public int[] Encode(string text)
    {
        return Encode(text, Merges.Count);
    }

    public int[] Encode(string text, int maxMerges)
    {
        if (maxMerges < 0 || maxMerges > Merges.Count)
        {
            throw new ArgumentOutOfRangeException(nameof(maxMerges), maxMerges,
                $"Must be between 0 and {Merges.Count}.");
        }

        var ids = ByteIds(text);
        for (var i = 0; i < maxMerges && ids.Length > 1; i++)
        {
            var merge = Merges[i];
            ids = Replace(ids, merge.Left, merge.Right, 257 + i);
        }

        return ids;
    }

    public byte[] GetTokenBytes(int id)
    {
        if (!IsTextToken(id))
        {
            throw new ArgumentException($"Invalid token id: {id}. Must be a text token.");
        }

        return [.. _pieces[id]];
    }

    public string Decode(IEnumerable<int> tokenIds)
    {
        var bytes = new List<byte>();
        foreach (var id in tokenIds)
        {
            bytes.AddRange(GetTokenBytes(id));
        }

        try
        {
            return Utf8.GetString(bytes.ToArray());
        }
        catch (DecoderFallbackException error)
        {
            throw new InvalidOperationException("BPE token bytes do not form valid UTF-8 text.", error);
        }
    }

    public string ToJson() =>
        JsonSerializer.Serialize(new ModelFile(1, [.. Merges]), JsonOptions);

    public static BpeTokenizer FromJson(string json)
    {
        ModelFile? model;
        try
        {
            model = JsonSerializer.Deserialize<ModelFile>(json);
        }
        catch (JsonException error)
        {
            throw new InvalidOperationException("Invalid BPE model JSON.", error);
        }

        if (model is null || model.Version != 1 || model.Merges is null)
        {
            throw new InvalidOperationException("Expected a version-1 BPE model with merge rules.");
        }

        return new BpeTokenizer(model.Merges);
    }

    public void Save(string path)
    {
        if (string.IsNullOrWhiteSpace(path))
        {
            throw new ArgumentException("A BPE model path is required.", nameof(path));
        }

        var temporary = path + "." + Guid.NewGuid().ToString("N") + ".tmp";
        try
        {
            File.WriteAllText(temporary, ToJson());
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

        return FromJson(File.ReadAllText(path));
    }

    public static BpeTokenizer Train(string trainingText, int maxMerges = MaxMerges)
    {
        if (maxMerges < 0 || maxMerges > MaxMerges)
        {
            throw new ArgumentOutOfRangeException(nameof(maxMerges), maxMerges, $"Must be between 0 and {MaxMerges}.");
        }

        var ids = ByteIds(trainingText);
        var merges = new List<Merge>();
        while (merges.Count < maxMerges && ids.Length > 1)
        {
            var counts = new Dictionary<(int Left, int Right), int>();
            for (var i = 1; i < ids.Length; i++)
            {
                var pair = (ids[i - 1], ids[i]);
                counts[pair] = counts.GetValueOrDefault(pair) + 1;
            }

            var best = counts.OrderByDescending(pair => pair.Value).ThenBy(pair => pair.Key.Left)
                .ThenBy(pair => pair.Key.Right).First();
            var newId = 257 + merges.Count;
            merges.Add(new Merge(best.Key.Left, best.Key.Right, best.Value));
            ids = Replace(ids, best.Key.Left, best.Key.Right, newId);
        }

        return new BpeTokenizer([.. merges]);
    }

    private bool IsTextToken(int id) => id >= 0 && id < _pieces.Count && id != EndToken;

    private static int[] ByteIds(string text)
    {
        try
        {
            return [.. Utf8.GetBytes(text).Select(value => (int)value)];
        }
        catch (EncoderFallbackException error)
        {
            throw new InvalidOperationException(
                "BPE input must be well-formed Unicode; unpaired UTF-16 surrogates are invalid.", error);
        }
    }

    private static int[] Replace(int[] ids, int left, int right, int newId)
    {
        var result = new List<int>();
        for (var i = 0; i < ids.Length; i++)
        {
            if (i + 1 < ids.Length && ids[i] == left && ids[i + 1] == right)
            {
                result.Add(newId);
                i++;
            }
            else result.Add(ids[i]);
        }

        return result.ToArray();
    }
}