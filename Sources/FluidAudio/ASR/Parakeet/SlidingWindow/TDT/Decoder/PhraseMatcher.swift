import Foundation

/// A task carries only the initial matcher. Independent windows and retries each advance their own copy.
struct PhraseMatcher: Sendable {
    @TaskLocal static var initial: PhraseMatcher?

    private var paths: [PhrasePath]
    private let bonus: Float
    private let topK: Int

    init?(tokens: [Int], bonus: Float, topK: Int) throws {
        try self.init(variants: [tokens], bonus: bonus, topK: topK)
    }

    init?(variants: [[Int]], bonus: Float, topK: Int) throws {
        try self.init(
            encodings: variants.map { .init(tokens: $0, unboosted: Array(repeating: false, count: $0.count)) },
            bonus: bonus, topK: topK)
    }

    init?(encodings: [ParakeetTokenizer.Encoding], bonus: Float, topK: Int) throws {
        guard bonus != 0 else { return nil }
        guard !encodings.isEmpty, encodings.allSatisfy({ !$0.tokens.isEmpty && $0.tokens.count == $0.unboosted.count }),
            bonus.isFinite, bonus > 0, topK > 0
        else {
            throw ASRError.processingFailed("Invalid expected phrase or scoring parameters")
        }
        paths = encodings.map(PhrasePath.init)
        self.bonus = bonus
        self.topK = topK
    }

    var next: Int? { paths.lazy.compactMap(\.next).first }

    mutating func accept(_ token: Int) {
        for index in paths.indices { paths[index].accept(token) }
    }
}

private struct PhrasePath: Sendable {
    private let tokens: [Int]
    private let failure: [Int]
    private var position = 0

    private let unboosted: [Bool]
    var candidate: Int? { position < tokens.count && !unboosted[position] ? tokens[position] : nil }

    init(_ encoding: ParakeetTokenizer.Encoding) {
        let tokens = encoding.tokens
        unboosted = encoding.unboosted
        self.tokens = tokens
        var links = Array(repeating: 0, count: tokens.count)
        for index in tokens.indices.dropFirst() {
            var length = links[index - 1]
            while length > 0 && tokens[length] != tokens[index] {
                length = links[length - 1]
            }
            if tokens[length] == tokens[index] { length += 1 }
            links[index] = length
        }
        failure = links
    }

    var next: Int? { position < tokens.count ? tokens[position] : nil }

    mutating func accept(_ token: Int) {
        guard position < tokens.count else { return }
        while position > 0 && next != token {
            position = failure[position - 1]
        }
        if next == token { position += 1 }
    }

}

extension PhraseMatcher {
    func select(
        _ decision: TdtJointDecision, label: inout Int, score: inout Float,
        blankId: Int, language: Language?, vocabulary: [Int: String]?
    ) throws {
        guard next != nil, !paths.contains(where: { $0.next == label }) else { return }
        guard let ids = decision.topKIds, let logits = decision.topKLogits, ids.count >= topK, logits.count == ids.count
        else {
            throw ASRError.processingFailed("Expected phrase requires at least \(topK) joint predictions")
        }
        guard topK > 1, label != blankId, let winner = ids.firstIndex(of: label), logits[winner].isFinite
        else { return }
        func eligible(_ id: Int) -> Bool {
            guard let language, id != blankId else { return true }
            guard let piece = vocabulary?[id], TokenLanguageFilter.matches(piece, language: language) else {
                return false
            }
            return !TdtDecoderV3.englishBlocklistApplies(to: language) || !TdtDecoderV3.englishBlocklistIds.contains(id)
        }
        func withinTopK(_ target: Int) -> Bool {
            var ahead = 0
            for index in ids.indices {
                let better =
                    logits[index] > logits[target]
                    || (logits[index] == logits[target] && ids[index] < ids[target])
                guard better, logits[index].isFinite, eligible(ids[index]) else { continue }
                ahead += 1
                if ahead >= topK { return false }
            }
            return true
        }
        var best: Int?
        for path in paths {
            guard let token = path.candidate, token != blankId, let target = ids.firstIndex(of: token),
                logits[target].isFinite, logits[target] + bonus > logits[winner]
            else { continue }
            if let best, logits[target] <= logits[best] { continue }
            guard eligible(token), withinTopK(target) else { continue }
            best = target
        }
        guard let target = best else { return }
        label = ids[target]
        score = TdtDurationMapping.clampProbability(score * expf(logits[target] - logits[winner]))
    }
}
