import Foundation

/// A per-recording hint for the Parakeet TDT joint decoder.
public struct ExpectedPhrase: Sendable {
    public let texts: [String]
    public var text: String { texts.first ?? "" }
    public let bonus: Float
    public let topK: Int

    public init(text: String, bonus: Float, topK: Int) {
        self.init(texts: [text], bonus: bonus, topK: topK)
    }

    /// Variants share one logit bonus within the first topK predictions. Earlier variants win ties.
    public init(texts: [String], bonus: Float, topK: Int) {
        self.texts = texts
        self.bonus = bonus
        self.topK = topK
    }
}

struct ParakeetTokenizer {
    private let ids: [String: Int]

    init(vocabulary: [Int: String]) {
        ids = Dictionary(
            vocabulary.map { ($0.value.replacingOccurrences(of: "▁", with: " "), $0.key) },
            uniquingKeysWith: min)
    }

    func encode(_ text: String) throws -> [Int] {
        let normalized = text.precomposedStringWithCompatibilityMapping.unicodeScalars.compactMap(Self.normalize)
        guard normalized.contains(where: { $0 != " " }) else { return [] }
        return try String(String.UnicodeScalarView(normalized)).components(separatedBy: " ").flatMap {
            try encodeWord(" " + $0)
        }
    }

    // SentencePiece nmt_nfkc control and spacing mappings in the Parakeet tokenizer.
    private static func normalize(_ scalar: Unicode.Scalar) -> Unicode.Scalar? {
        switch scalar.value {
        case 9, 10, 12, 13, 0x1680, 0x200B, 0x200C, 0x200E, 0x200F, 0x2028, 0x2029, 0x2581, 0xFEFF, 0xFFFD:
            return " "
        case 1...8, 11, 14...31, 127, 143, 159:
            return nil
        default:
            return scalar
        }
    }

    private func encodeWord(_ word: String) throws -> [Int] {
        var pieces = word.unicodeScalars.map(String.init)
        while let index = nextMerge(pieces) {
            pieces[index] += pieces.remove(at: index + 1)
        }
        var result: [Int] = []
        for piece in pieces {
            if let id = ids[piece] {
                result.append(id)
                continue
            }
            guard let unknown = ids["<unk>"] else { throw EncodingError.unknownPiece }
            if result.last != unknown { result.append(unknown) }
        }
        return result
    }

    private enum EncodingError: Error { case unknownPiece }

    // Ultra's BPE merge table orders every valid split by output ID, then left scalar count.
    private func nextMerge(_ pieces: [String]) -> Int? {
        var best: (Int, Int, Int)?
        for index in pieces.indices.dropLast() {
            guard let id = ids[pieces[index] + pieces[index + 1]] else { continue }
            let rank = (id, pieces[index].unicodeScalars.count, index)
            if let best, best <= rank { continue }
            best = rank
        }
        return best?.2
    }
}
