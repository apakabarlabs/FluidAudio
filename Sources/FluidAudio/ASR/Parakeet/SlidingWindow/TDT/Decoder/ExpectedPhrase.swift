import Foundation

/// A per-recording hint for the Parakeet TDT joint decoder.
public struct ExpectedPhrase: Sendable {
    public let texts: [String]
    /// Optional masks parallel to texts. One ASCII bit per NFKC Unicode scalar.
    /// A token overlapping a 1 must win without the bonus. Empty masks allow every position.
    /// An invalid bit or length disables that spelling.
    public let masks: [String]
    public var text: String { texts.first ?? "" }
    public let bonus: Float
    public let topK: Int

    public init(text: String, bonus: Float, topK: Int) {
        self.init(texts: [text], bonus: bonus, topK: topK)
    }

    /// Variants share one logit bonus within the first topK predictions. Earlier variants win ties.
    public init(texts: [String], bonus: Float, topK: Int) {
        self.init(texts: texts, masks: [], bonus: bonus, topK: topK)
    }

    /// Supply one mask per spelling, or an empty array for unmasked scoring.
    public init(texts: [String], masks: [String], bonus: Float, topK: Int) {
        self.texts = texts
        self.masks = masks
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
        try encode(text, mask: "").tokens
    }

    struct Encoding {
        var tokens: [Int] = []
        var unboosted: [Bool] = []
    }

    func encode(_ text: String, mask: String) throws -> Encoding {
        let scalars = text.precomposedStringWithCompatibilityMapping.unicodeScalars
        let bits = Array(mask.utf8)
        guard bits.isEmpty || (bits.count == scalars.count && bits.allSatisfy({ $0 == 48 || $0 == 49 })) else {
            return Encoding()
        }
        var word = " "
        var blocked = [false]
        var result = Encoding()
        var hasContent = false
        for (index, scalar) in scalars.enumerated() {
            guard let next = Self.normalize(scalar) else { continue }
            if next == " " {
                try encodeWord(word, blocked: blocked, into: &result)
                word = " "
                blocked.removeAll(keepingCapacity: true)
            } else {
                word.unicodeScalars.append(next)
                hasContent = true
            }
            blocked.append(!bits.isEmpty && bits[index] == 49)
        }
        guard hasContent else { return Encoding() }
        try encodeWord(word, blocked: blocked, into: &result)
        return result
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

    private func encodeWord(_ word: String, blocked: [Bool], into result: inout Encoding) throws {
        var pieces = word.unicodeScalars.map(String.init)
        while let index = nextMerge(pieces) {
            pieces[index] += pieces.remove(at: index + 1)
        }
        var start = 0
        let first = result.tokens.count
        for piece in pieces {
            let end = start + piece.unicodeScalars.count
            let unboosted = blocked[start..<end].contains(true)
            start = end
            if let id = ids[piece] {
                result.tokens.append(id)
                result.unboosted.append(unboosted)
                continue
            }
            guard let unknown = ids["<unk>"] else { throw EncodingError.unknownPiece }
            if result.tokens.count == first || result.tokens.last != unknown {
                result.tokens.append(unknown)
                result.unboosted.append(unboosted)
            } else if unboosted {
                result.unboosted[result.unboosted.count - 1] = true
            }
        }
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
