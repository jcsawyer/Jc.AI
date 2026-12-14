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

        Assert.That(first.ToJson(), Is.EqualTo(second.ToJson()));
    }

    [Test]
    public void EncodeAndDecode_RoundTripsUnicodeAndWhitespaceWithoutSpecialTokensOrMutation()
    {
        var facts = ReadFacts();
        var tokenizer = BpeTokenizer.Train(facts);
        var before = tokenizer.ToJson();

        using (Assert.EnterMultipleScope())
        {
            foreach (var text in RoundTripExamples(facts))
            {
                var ids = tokenizer.Encode(text);
                Assert.That(tokenizer.Decode(ids), Is.EqualTo(text));
                Assert.That(ids, Does.Not.Contain(BpeTokenizer.EndToken));
            }

            Assert.That(tokenizer.ToJson(), Is.EqualTo(before));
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
            tokenizer.Save(path);
            var loaded = BpeTokenizer.Load(path);

            using (Assert.EnterMultipleScope())
            {
                Assert.That(loaded.Merges, Is.EqualTo(tokenizer.Merges));
                foreach (var text in examples)
                {
                    var loadedIds = loaded.Encode(text);
                    Assert.That(loadedIds, Is.EqualTo(tokenizer.Encode(text)));
                    Assert.That(loaded.Decode(loadedIds), Is.EqualTo(text));
                }
            }

            raw.Save(path);

            using (Assert.EnterMultipleScope())
            {
                Assert.That(BpeTokenizer.Load(path).Merges, Is.Empty);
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
            Assert.Throws<ArgumentException>(() => BpeTokenizer.Load(""));
            Assert.Throws<ArgumentException>(() => raw.Save(""));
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
    [TestCase("""{"Version":2,"Merges":[]}""")]
    [TestCase("""{"Version":1,"Merges":null}""")]
    public void FromJson_MalformedEnvelopeOrVersion_Throws(string json)
    {
        Assert.Throws<InvalidOperationException>(() => BpeTokenizer.FromJson(json));
    }

    [TestCase("""{"Version":1,"Merges":[null]}""")]
    [TestCase("""{"Version":1,"Merges":[{"Left":257,"Right":97,"Count":1}]}""")]
    [TestCase("""{"Version":1,"Merges":[{"Left":256,"Right":97,"Count":1}]}""")]
    [TestCase("""{"Version":1,"Merges":[{"Left":97,"Right":98}]}""")]
    [TestCase("""{"Version":1,"Merges":[{"Left":97,"Right":98,"Count":0}]}""")]
    [TestCase("""{"Version":1,"Merges":[{"Left":97,"Right":98,"Count":1},{"Left":97,"Right":98,"Count":1}]}""")]
    public void FromJson_InvalidMergeRules_Throws(string json)
    {
        Assert.Throws<ArgumentException>(() => BpeTokenizer.FromJson(json));
    }

    [Test]
    public void FromJson_OversizedExpandedToken_Throws()
    {
        var oversized = Enumerable.Range(0, 13)
            .Select(i => new BpeTokenizer.Merge(i == 0 ? 97 : 256 + i, i == 0 ? 97 : 256 + i, 1))
            .ToArray();
        var json = JsonSerializer.Serialize(new BpeTokenizer.ModelFile(1, oversized));

        Assert.Throws<ArgumentException>(() => BpeTokenizer.FromJson(json));
    }
}
