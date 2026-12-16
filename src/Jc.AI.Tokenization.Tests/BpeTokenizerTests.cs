using System.Text.Json;

namespace Jc.AI.Tokenization.Tests;

public class BpeTokenizerTests
{
    private static string ReadFacts() =>
        File.ReadAllText(Path.Combine(TestContext.CurrentContext.TestDirectory, "data", "facts.txt"));

    private static string[] RoundTripExamples(string facts) =>
    [
        "",
        "a",
        facts,
        " \t\r\n\0",
        "Mira Mira!",
        "café e\u0301 😀",
        "雪 Ελληνικά العربية",
        "<|end|>"
    ];

    [Test]
    public void TrainAndEncode_Abab_LearnsRankedMergesAndSupportsMergePrefixes()
    {
        var toy = BpeTokenizer.Train("abab", 2);

        using (Assert.EnterMultipleScope())
        {
            Assert.That(toy.Encode("abab", 0), Is.EqualTo([97, 98, 97, 98]));
            Assert.That(toy.Encode("abab", 1), Is.EqualTo([257, 257]));
            Assert.That(toy.Merges[0], Is.EqualTo(new BpeTokenizer.Merge(97, 98, 2)));
            Assert.That(toy.Merges[1], Is.EqualTo(new BpeTokenizer.Merge(257, 257, 1)));
            Assert.That(toy.Encode("abab"), Is.EqualTo([258]));
            Assert.That(toy.Decode([258]), Is.EqualTo("abab"));
        }
    }

    [TestCase(-1)]
    [TestCase(3)]
    public void Encode_MergeStepOutOfRange_Throws(int maxMerges)
    {
        var toy = BpeTokenizer.Train("abab", 2);

        Assert.Throws<ArgumentOutOfRangeException>(() => toy.Encode("abab", maxMerges));
    }

    [Test]
    public void TrainAndEncode_OverlappingPairs_CountsOverlapsAndReplacesLeftToRight()
    {
        var overlap = BpeTokenizer.Train("aaaa", 1);

        using (Assert.EnterMultipleScope())
        {
            Assert.That(overlap.Merges[0].Count, Is.EqualTo(3));
            Assert.That(overlap.Encode("aaaa"), Is.EqualTo([257, 257]));
            Assert.That(overlap.Encode("aaa"), Is.EqualTo([257, 97]));
        }
    }

    [Test]
    public void Train_TiedPairCounts_BreaksTiesDeterministicallyByTokenId()
    {
        var tokenizer = BpeTokenizer.Train("abac", 1);

        Assert.That(tokenizer.Merges[0].Right, Is.EqualTo(98));
    }

    [TestCase("")]
    [TestCase("x")]
    public void Train_ShortText_LearnsNoMerges(string trainingText)
    {
        var tokenizer = BpeTokenizer.Train(trainingText);

        Assert.That(tokenizer.Merges, Is.Empty);
    }

    [Test]
    public void Train_ZeroMerges_FallsBackToUtf8Bytes()
    {
        var raw = BpeTokenizer.Train("abc", 0);

        using (Assert.EnterMultipleScope())
        {
            Assert.That(raw.VocabularySize, Is.EqualTo(257));
            Assert.That(raw.Encode("😀"), Is.EqualTo([240, 159, 152, 128]));
        }
    }

    [Test]
    public void Train_Facts_IsDeterministic()
    {
        var facts = ReadFacts();

        var first = BpeTokenizer.Train(facts);
        var second = BpeTokenizer.Train(facts);

        Assert.That(BpeTokenizerSerializer.ToJson(first), Is.EqualTo(BpeTokenizerSerializer.ToJson(second)));
    }

    [Test]
    public void EncodeAndDecode_RoundTripsUnicodeAndWhitespaceWithoutSpecialTokensOrMutation()
    {
        var facts = ReadFacts();
        var tokenizer = BpeTokenizer.Train(facts);
        var before = BpeTokenizerSerializer.ToJson(tokenizer);

        using (Assert.EnterMultipleScope())
        {
            foreach (var text in RoundTripExamples(facts))
            {
                var ids = tokenizer.Encode(text);
                Assert.That(tokenizer.Decode(ids), Is.EqualTo(text));
                Assert.That(ids, Does.Not.Contain(BpeTokenizer.EndToken));
            }

            Assert.That(BpeTokenizerSerializer.ToJson(tokenizer), Is.EqualTo(before));
        }
    }

    [Test]
    public void GetTokenBytes_ReturnsDefensiveCopy()
    {
        var toy = BpeTokenizer.Train("abab", 2);

        var bytes = toy.GetTokenBytes(258);
        bytes[0] = 0;

        Assert.That(toy.Decode([258]), Is.EqualTo("abab"));
    }

    [Test]
    public void ToJson_WritesCompactVersionedSchemaWithSpecialTokens()
    {
        var toy = BpeTokenizer.Train("abab", 2);

        using var document = JsonDocument.Parse(BpeTokenizerSerializer.ToJson(toy));
        var root = document.RootElement;

        using (Assert.EnterMultipleScope())
        {
            Assert.That(root.GetProperty("version").GetInt32(), Is.EqualTo(1));
            Assert.That(root.GetProperty("specialTokens").GetProperty(BpeTokenizer.EndTokenText).GetInt32(),
                Is.EqualTo(BpeTokenizer.EndToken));
            var merges = root.GetProperty("merges");
            Assert.That(merges.GetArrayLength(), Is.EqualTo(2));
            Assert.That(merges[0].EnumerateArray().Select(e => e.GetInt32()).ToArray(), Is.EqualTo([97, 98]));
            Assert.That(merges[1].EnumerateArray().Select(e => e.GetInt32()).ToArray(), Is.EqualTo([257, 257]));
        }
    }

    [Test]
    public void WriteToAndReadFromStream_RoundTripsRulesAndEncoding()
    {
        var facts = ReadFacts();
        var tokenizer = BpeTokenizer.Train(facts);
        using var stream = new MemoryStream();

        BpeTokenizerSerializer.WriteTo(tokenizer, stream);
        stream.Position = 0;
        var loaded = BpeTokenizerSerializer.ReadFrom(stream);

        using (Assert.EnterMultipleScope())
        {
            Assert.That(loaded.Merges.Select(m => (m.Left, m.Right)),
                Is.EqualTo(tokenizer.Merges.Select(m => (m.Left, m.Right))));
            Assert.That(loaded.Merges.All(m => m.Count is null), Is.True);
            Assert.That(loaded.Encode(facts), Is.EqualTo(tokenizer.Encode(facts)));
        }
    }

    [Test]
    public void SaveAndLoad_PreservesRulesAndOverwritesWithoutTemporaryFiles()
    {
        var facts = ReadFacts();
        var tokenizer = BpeTokenizer.Train(facts);
        var raw = BpeTokenizer.Train("abc", 0);
        var examples = RoundTripExamples(facts);

        var directory = Path.Combine(Path.GetTempPath(), "jcai-bpe-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(directory);
        try
        {
            var path = Path.Combine(directory, "bpe.json");
            BpeTokenizerSerializer.Save(tokenizer, path);
            var loaded = BpeTokenizerSerializer.Load(path);

            using (Assert.EnterMultipleScope())
            {
                Assert.That(loaded.Merges.Select(m => (m.Left, m.Right)),
                    Is.EqualTo(tokenizer.Merges.Select(m => (m.Left, m.Right))));
                foreach (var text in examples)
                {
                    var loadedIds = loaded.Encode(text);
                    Assert.That(loadedIds, Is.EqualTo(tokenizer.Encode(text)));
                    Assert.That(loaded.Decode(loadedIds), Is.EqualTo(text));
                }
            }

            BpeTokenizerSerializer.Save(raw, path);

            using (Assert.EnterMultipleScope())
            {
                Assert.That(BpeTokenizerSerializer.Load(path).Merges, Is.Empty);
                Assert.That(Directory.GetFiles(directory), Has.Length.EqualTo(1));
            }
        }
        finally
        {
            Directory.Delete(directory, recursive: true);
        }
    }

    [TestCase(-1)]
    [TestCase(65)]
    public void Train_InvalidMergeBudget_Throws(int maxMerges)
    {
        Assert.Throws<ArgumentOutOfRangeException>(() => BpeTokenizer.Train("abc", maxMerges));
    }

    [Test]
    public void Encode_UnpairedUtf16Surrogate_Throws()
    {
        var raw = BpeTokenizer.Train("abc", 0);

        Assert.Throws<InvalidOperationException>(() => raw.Encode("\ud800"));
    }

    [Test]
    public void Decode_InvalidUtf8ByteSequence_Throws()
    {
        var raw = BpeTokenizer.Train("abc", 0);

        Assert.Throws<InvalidOperationException>(() => raw.Decode([255]));
    }

    [Test]
    public void LoadAndSave_EmptyPath_Throws()
    {
        var raw = BpeTokenizer.Train("abc", 0);

        using (Assert.EnterMultipleScope())
        {
            Assert.Throws<ArgumentException>(() => BpeTokenizerSerializer.Load(""));
            Assert.Throws<ArgumentException>(() => BpeTokenizerSerializer.Save(raw, ""));
        }
    }

    [Test]
    public void DecodeAndGetTokenBytes_InvalidOrReservedTokenId_Throws()
    {
        var tokenizer = BpeTokenizer.Train(ReadFacts());

        using (Assert.EnterMultipleScope())
        {
            foreach (var id in new[] { -1, BpeTokenizer.EndToken, tokenizer.VocabularySize })
            {
                Assert.Throws<ArgumentException>(() => tokenizer.Decode([id]), $"Decode({id})");
                Assert.Throws<ArgumentException>(() => tokenizer.GetTokenBytes(id), $"GetTokenBytes({id})");
            }
        }
    }

    [TestCase("{")]
    [TestCase("null")]
    [TestCase("{}")]
    [TestCase("""{"version":2,"specialTokens":{"<|end|>":256},"merges":[]}""")]
    [TestCase("""{"version":1,"specialTokens":null,"merges":[]}""")]
    [TestCase("""{"version":1,"specialTokens":{},"merges":[]}""")]
    [TestCase("""{"version":1,"specialTokens":{"<|end|>":255},"merges":[]}""")]
    [TestCase("""{"version":1,"specialTokens":{"<|end|>":256,"<|pad|>":257},"merges":[]}""")]
    [TestCase("""{"version":1,"specialTokens":{"<|end|>":256},"merges":null}""")]
    public void FromJson_MalformedEnvelopeOrSpecialTokens_Throws(string json)
    {
        Assert.Throws<InvalidOperationException>(() => BpeTokenizerSerializer.FromJson(json));
    }

    [TestCase("""{"version":1,"specialTokens":{"<|end|>":256},"merges":[null]}""")]
    [TestCase("""{"version":1,"specialTokens":{"<|end|>":256},"merges":[[97]]}""")]
    [TestCase("""{"version":1,"specialTokens":{"<|end|>":256},"merges":[[97,98,1]]}""")]
    [TestCase("""{"version":1,"specialTokens":{"<|end|>":256},"merges":[[257,97]]}""")]
    [TestCase("""{"version":1,"specialTokens":{"<|end|>":256},"merges":[[256,97]]}""")]
    [TestCase("""{"version":1,"specialTokens":{"<|end|>":256},"merges":[[97,98],[97,98]]}""")]
    public void FromJson_InvalidMergeRules_Throws(string json)
    {
        Assert.Throws<ArgumentException>(() => BpeTokenizerSerializer.FromJson(json));
    }

    [Test]
    public void FromJson_OversizedExpandedToken_Throws()
    {
        var oversized = Enumerable.Range(0, 13)
            .Select(i => new[] { i == 0 ? 97 : 256 + i, i == 0 ? 97 : 256 + i })
            .ToArray();
        var json = JsonSerializer.Serialize(
            new BpeModelFile(1, new Dictionary<string, int> { [BpeTokenizer.EndTokenText] = BpeTokenizer.EndToken }, oversized),
            BpeTokenizerJsonContext.Default.BpeModelFile);

        Assert.Throws<ArgumentException>(() => BpeTokenizerSerializer.FromJson(json));
    }
}
