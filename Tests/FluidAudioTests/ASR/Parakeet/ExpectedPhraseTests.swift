import Foundation
import Testing

@testable import FluidAudio

struct ExpectedPhraseTests {
    @Test func maskFollowsNormalizedScalarsAcrossMerges() throws {
        let tokenizer = ParakeetTokenizer(
            vocabulary: [0: "<unk>", 1: "▁", 2: "▁é", 3: "1", 4: "2", 5: "▁d", 6: "o", 7: "s", 8: "do", 9: "▁do"])
        let result = try tokenizer.encode("e\u{301} １２ dos", mask: "00110111")
        #expect(result.tokens == [2, 1, 3, 4, 9, 7])
        #expect(result.unboosted == [false, false, true, true, true, true])
        let unknown = try tokenizer.encode("🦊🤷", mask: "01")
        #expect(unknown.tokens == [1, 0])
        #expect(unknown.unboosted == [false, true])
        #expect(try tokenizer.encode("12", mask: "1").tokens.isEmpty)
        #expect(try tokenizer.encode("12", mask: "1x").tokens.isEmpty)
    }

    @Test func maskedTokenCanAdvanceButCannotOverrideTheWinner() throws {
        let encodings = [
            ParakeetTokenizer.Encoding(tokens: [1, 2, 3], unboosted: [false, true, false]),
            ParakeetTokenizer.Encoding(tokens: [1, 4], unboosted: [false, true]),
        ]
        var matcher = try #require(try PhraseMatcher(encodings: encodings, bonus: 3, topK: 5))
        let decision = TdtJointDecision(
            token: 0, probability: 0.6, durationBin: 1, topKIds: [0, 1, 2, 3, 4], topKLogits: [5, 4, 4, 4, 4])
        func selected(_ winner: Int = 0) throws -> Int {
            var label = winner
            var score: Float = 0.6
            try matcher.select(
                decision, label: &label, score: &score, blankId: 8192, language: nil, vocabulary: nil)
            return label
        }
        #expect(try selected() == 1)
        matcher.accept(1)
        #expect(try selected() == 0)
        #expect(try selected(2) == 2)
        matcher.accept(2)
        #expect(try selected() == 3)
    }

    @Test func singlePhraseIsOneVariant() {
        let single = ExpectedPhrase(text: "a||b", bonus: 2, topK: 3)
        #expect(single.texts == ["a||b"])
        #expect(single.text == "a||b")
        #expect(ExpectedPhrase(texts: ["a", "b"], bonus: 2, topK: 3).text == "a")
        #expect(ExpectedPhrase(texts: [], bonus: 2, topK: 3).text.isEmpty)
    }

    @Test func variantsCompeteUsingOriginalLogits() throws {
        let matcher = try #require(try PhraseMatcher(variants: [[30], [20], [40]], bonus: 2, topK: 3))
        func choose(_ ids: [Int], _ logits: [Float], language: Language? = nil) throws -> (Int, Float) {
            let decision = TdtJointDecision(
                token: ids[0], probability: 0.6, durationBin: 1, topKIds: ids, topKLogits: logits)
            var label = decision.token
            var score = decision.probability
            try matcher.select(
                decision, label: &label, score: &score, blankId: 8192, language: language,
                vocabulary: [10: "A", 30: "B", 20: "C", 40: "Я"])
            return (label, score)
        }
        let best = try choose([10, 30, 40, 20], [4, 2.5, 3.5, 3])
        #expect(best.0 == 40)
        #expect(abs(best.1 - 0.6 * expf(-0.5)) < 0.00001)
        #expect(try choose([10, 30, 40, 20], [4, 2.5, 3.5, 3], language: .spanish).0 == 20)
        #expect(try choose([10, 20, 30], [4, 3, 3]).0 == 30)
        #expect(try choose([10, 50, 20, 30], [4, 4, 3, 3]).0 == 20)
        #expect(try choose([10, 20, 30], [4, 2, 2]).0 == 10)
        let unchanged = try choose([40, 20, 30], [4, 3, 3])
        #expect(unchanged.0 == 40)
        #expect(unchanged.1 == 0.6)
    }

    @Test func everyPathConsumesAcceptedTokensIndependently() throws {
        var matcher = try #require(try PhraseMatcher(variants: [[1, 2], [1, 3, 4], [2, 5]], bonus: 2, topK: 2))
        for token in [1, 3, 1, 2] { matcher.accept(token) }
        let decision = TdtJointDecision(
            token: 10, probability: 0.6, durationBin: 1, topKIds: [10, 5], topKLogits: [4, 3])
        var label = decision.token
        var score = decision.probability
        try matcher.select(decision, label: &label, score: &score, blankId: 8192, language: nil, vocabulary: nil)
        #expect(label == 5)
        matcher.accept(label)
        #expect(matcher.next == 1)
        for token in [1, 3, 4] { matcher.accept(token) }
        #expect(matcher.next == nil)
    }

    @Test(arguments: [false, true])
    func spanishFilterPrecedesTheHint(flushing: Bool) throws {
        let decision = TdtJointDecision(
            token: 40, probability: 0.6, durationBin: 1, topKIds: [40, 30, 20], topKLogits: [11, 10, 9.7])
        let matcher = try #require(try PhraseMatcher(tokens: [20], bonus: 0.5, topK: 2))
        let result = try TdtDecoderV3.selectToken(
            decision, blankId: 8192, language: .spanish, vocabulary: [40: "Я", 30: "A", 20: "B"],
            bias: nil, allowed: { _ in true }, matcher: matcher, flushing: flushing)
        #expect(result.token == 20)
    }

    @Test(arguments: [false, true])
    func tiedSpanishReplacementsPreferLowerId(flushing: Bool) throws {
        let decision = TdtJointDecision(
            token: 40, probability: 0.6, durationBin: 1, topKIds: [40, 30, 20], topKLogits: [11, 10, 10])
        let result = try TdtDecoderV3.selectToken(
            decision, blankId: 8192, language: .spanish, vocabulary: [40: "Я", 30: "A", 20: "B"],
            bias: nil, allowed: { _ in true }, matcher: nil, flushing: flushing)
        #expect(result.token == 20)
    }

    @Test func testMergeRankAndWhitespace() throws {
        let tokenizer = ParakeetTokenizer(vocabulary: [
            0: "<unk>", 274: "en", 275: " s", 281: "in", 334: " in", 381: "ing",
            475: " si", 513: "si", 1490: " sin", 5264: "sin", 6266: " sing",
            7863: " ", 7866: "i", 7867: "n", 7870: "s", 7881: "g",
        ])
        #expect(try tokenizer.encode("ｓ  in\n") == [275, 7863, 334, 7863])
        #expect(try tokenizer.encode("sing") == [6266])
        #expect(try tokenizer.encode("🦊🤷") == [7863, 0])
        #expect(try tokenizer.encode("") == [])
        #expect(try tokenizer.encode("  ") == [])
        #expect(try tokenizer.encode("\u{0085}") == [7863, 0])
        #expect(try tokenizer.encode("▁") == [])
        #expect(try tokenizer.encode("\u{200B}") == [])
        #expect(try tokenizer.encode("\0s") == [7863, 0, 7870])
        let noScalar = ParakeetTokenizer(vocabulary: [0: "<unk>", 7863: "▁", 1451: "▁x"])
        #expect(try noScalar.encode("x") == [1451])
        let noMerge = ParakeetTokenizer(vocabulary: [0: "<unk>", 7863: "▁", 7950: "x"])
        #expect(try noMerge.encode("x") == [7863, 7950])
    }

    @Test func testOverlappingWordPrefixesAndRestart() throws {
        var matcher = try #require(try PhraseMatcher(tokens: [1, 2, 1, 3, 1], bonus: 2, topK: 2))
        for token in [1, 2, 1, 2, 1] { matcher.accept(token) }
        #expect(matcher.next == 3)
        matcher.accept(3)
        matcher.accept(1)
        #expect(matcher.next == nil)
        matcher.accept(2)
        #expect(matcher.next == nil)
    }

    @Test func completedPhraseCannotBoostAnotherCopy() throws {
        var matcher = try #require(try PhraseMatcher(tokens: [20], bonus: 2, topK: 2))
        let decision = TdtJointDecision(
            token: 10, probability: 0.6, durationBin: 1, topKIds: [10, 20], topKLogits: [3, 2])
        for winner in [20, 10, 10] {
            var label = decision.token
            var score = decision.probability
            try matcher.select(decision, label: &label, score: &score, blankId: 8192, language: nil, vocabulary: nil)
            #expect(label == winner)
            matcher.accept(label)
        }
    }

    @Test func realSpanishRecordingIsNotRepeated() async throws {
        let url = try #require(
            Bundle.module.url(
                forResource: "Fixtures/dral-es-002-3.34-3s-16k-mono", withExtension: "wav"
            ) ?? Bundle.module.url(forResource: "dral-es-002-3.34-3s-16k-mono", withExtension: "wav"))
        let audio = try AudioConverter().resampleAudioFile(url)
        let models = try await AsrModels.downloadAndLoad(version: .v3)
        let manager = AsrManager(models: models)
        func hear(_ expected: ExpectedPhrase?) async throws -> String {
            var state = TdtDecoderState.make(decoderLayers: models.version.decoderLayers)
            return try await manager.transcribe(
                audio, decoderState: &state, language: .spanish, expected: expected
            ).text
        }
        let plain = try await hear(nil)
        for texts in [[], [" ", "▁"]] {
            let unhinted = try await hear(ExpectedPhrase(texts: texts, bonus: 2, topK: 8))
            #expect(unhinted.utf8.elementsEqual(plain.utf8))
        }
        let text = "Lo estoy interpretando como yo quiero, como yo pienso."
        let silent = try await hear(ExpectedPhrase(text: text, bonus: 0, topK: 8))
        #expect(silent.utf8.elementsEqual(plain.utf8))
        for blank in ["", " \t\n", "▁", "\u{200B}"] {
            let result = try await hear(ExpectedPhrase(text: blank, bonus: 2, topK: 8))
            #expect(result.utf8.elementsEqual(plain.utf8))
        }
        let hinted = try await hear(ExpectedPhrase(text: text, bonus: 2, topK: 8))
        let variants = try await hear(ExpectedPhrase(texts: ["", text, text], bonus: 2, topK: 8))
        #expect(variants.utf8.elementsEqual(hinted.utf8))
        #expect(hinted.count <= max(plain.count, text.count))
        #expect(hinted.lowercased().components(separatedBy: "lo estoy interpretando").count == 2)
        #expect(hinted.lowercased().contains("como yo pienso"))
        await manager.cleanup()
    }

    @Test func testWindowResumesBeforeReplayedAudio() throws {
        let initial = try #require(try PhraseMatcher(tokens: [1, 2, 3, 4, 5], bonus: 1, topK: 2))
        var second = ChunkProcessor.phraseSeed(initial, before: 20, in: [(1, 5, 1, 1), (2, 20, 1, 1), (3, 22, 1, 1)])
        #expect(second.next == 2)
        second.accept(2)
        #expect(second.next == 3)
        let third = ChunkProcessor.phraseSeed(
            initial, before: 40, in: [(1, 5, 1, 1), (2, 21, 1, 1), (3, 22, 1, 1), (4, 36, 1, 1)])
        #expect(third.next == 5)
        #expect(initial.next == 1)
    }

    @Test func testEqualLogitsAtCutoffFavorLowerId() throws {
        let decision = TdtJointDecision(
            token: 10, probability: 0.5, durationBin: 0, topKIds: [30, 10, 20], topKLogits: [3, 4, 3])
        for target in [30, 20] {
            let matcher = try #require(try PhraseMatcher(tokens: [target], bonus: 2, topK: 2))
            var label = decision.token
            var score = decision.probability
            try matcher.select(decision, label: &label, score: &score, blankId: 8192, language: nil, vocabulary: nil)
            #expect(label == (target == 20 ? 20 : 10))
        }
    }

    @Test func testOnlyStrictWinWithinKChangesTheWinner() throws {
        let decision = TdtJointDecision(
            token: 10, probability: 0.6, durationBin: 2, topKIds: [10, 30, 20], topKLogits: [4, 2, 3])
        func select(_ id: Int, _ bonus: Float, winner: Int = 10, language: Language? = nil) throws -> Int {
            let matcher = try PhraseMatcher(tokens: [id], bonus: bonus, topK: 2)
            var label = winner
            var score = decision.probability
            try matcher?.select(
                decision, label: &label, score: &score, blankId: 8192, language: language,
                vocabulary: [10: " hi", 20: " да", 30: " go"])
            return label
        }
        #expect(try select(20, 0) == 10)
        #expect(try select(20, 1) == 10)
        #expect(try select(20, 2) == 20)
        #expect(try select(20, 2, language: .english) == 10)
        #expect(try select(30, 8) == 10)
        #expect(try select(30, 8, language: .english) == 30)
        #expect(try select(20, 2, winner: 8192) == 8192)
        #expect(throws: (any Error).self) { try select(20, .infinity) }
    }
}
