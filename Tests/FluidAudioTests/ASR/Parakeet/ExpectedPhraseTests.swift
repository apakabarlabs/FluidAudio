import Foundation
import Testing

@testable import FluidAudio

struct ExpectedPhraseTests {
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
        let text = "Lo estoy interpretando como yo quiero, como yo pienso."
        let silent = try await hear(ExpectedPhrase(text: text, bonus: 0, topK: 8))
        #expect(silent.utf8.elementsEqual(plain.utf8))
        for blank in ["", " \t\n", "▁", "\u{200B}"] {
            let result = try await hear(ExpectedPhrase(text: blank, bonus: 2, topK: 8))
            #expect(result.utf8.elementsEqual(plain.utf8))
        }
        let hinted = try await hear(ExpectedPhrase(text: text, bonus: 2, topK: 8))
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
