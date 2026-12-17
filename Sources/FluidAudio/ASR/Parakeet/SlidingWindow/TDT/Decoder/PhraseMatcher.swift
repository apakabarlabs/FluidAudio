import Foundation

/// A task carries only the initial matcher. Independent windows and retries each advance their own copy.
struct PhraseMatcher: Sendable {
    @TaskLocal static var initial: PhraseMatcher?

    private let tokens: [Int]
    private let failure: [Int]
    private let bonus: Float
    private let topK: Int
    private var position = 0

    init?(tokens: [Int], bonus: Float, topK: Int) throws {
        guard bonus != 0 else { return nil }
        guard !tokens.isEmpty, bonus.isFinite, bonus > 0, topK > 0 else {
            throw ASRError.processingFailed("Invalid expected phrase or scoring parameters")
        }
        self.tokens = tokens
        self.bonus = bonus
        self.topK = topK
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

    func select(
        _ decision: TdtJointDecision, label: inout Int, score: inout Float,
        blankId: Int, language: Language?, vocabulary: [Int: String]?
    ) throws {
        guard let next else { return }
        guard let ids = decision.topKIds, let logits = decision.topKLogits, ids.count >= topK else {
            throw ASRError.processingFailed("Expected phrase requires at least \(topK) joint predictions")
        }
        guard topK > 1, label != blankId, next != blankId, next != label,
            let target = ids.firstIndex(of: next), let winner = ids.firstIndex(of: label),
            logits[target].isFinite, logits[winner].isFinite,
            logits[target] + bonus > logits[winner]
        else { return }
        func eligible(_ id: Int) -> Bool {
            guard let language, id != blankId else { return true }
            guard let piece = vocabulary?[id], TokenLanguageFilter.matches(piece, language: language) else {
                return false
            }
            return !TdtDecoderV3.englishBlocklistApplies(to: language) || !TdtDecoderV3.englishBlocklistIds.contains(id)
        }
        guard eligible(next) else { return }
        var ahead = 0
        for index in ids.indices {
            let better = logits[index] > logits[target] || (logits[index] == logits[target] && ids[index] < next)
            guard better, logits[index].isFinite, eligible(ids[index]) else { continue }
            ahead += 1
            if ahead >= topK { return }
        }
        label = next
        score = TdtDurationMapping.clampProbability(score * expf(logits[target] - logits[winner]))
    }
}
