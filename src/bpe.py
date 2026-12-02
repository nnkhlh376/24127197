"""Byte-Pair Encoding tự cài (Sennrich, Haddow & Birch, 2016), thay cho thư viện `tokenizers` (không có trong đề).

Huấn luyện: mỗi từ là chuỗi ký tự + ký hiệu kết thúc từ "</w>". Lặp lại: đếm mọi cặp ký hiệu liền kề (có trọng số
theo tần suất từ), ghép cặp nhiều nhất thành một ký hiệu mới. Danh sách phép ghép theo thứ tự chính là mô hình.
Mã hóa từ mới: áp dụng lần lượt các phép ghép theo thứ hạng (phép học trước được ưu tiên).
"""
import heapq
from collections import Counter, defaultdict

END = '</w>'


def _merge(symbols, pair, new):
    out, i = [], 0
    while i < len(symbols):
        if i < len(symbols) - 1 and symbols[i] == pair[0] and symbols[i + 1] == pair[1]:
            out.append(new)
            i += 2
        else:
            out.append(symbols[i])
            i += 1
    return out


class BPE:
    def __init__(self, num_merges):
        self.num_merges = num_merges
        self.merges = []          # [(a, b), ...] theo thứ tự học
        self.alphabet = set()     # ký hiệu ban đầu (ký tự + "</w>") thấy trong train

    def fit(self, word_counts, verbose_every=0):
        """word_counts: {từ: tần suất} từ train. Đếm cặp tăng dần (incremental) + heap để chọn cặp lớn nhất nhanh."""
        words = list(word_counts)
        freqs = [word_counts[w] for w in words]
        symbols = [list(w) + [END] for w in words]
        self.alphabet = {s for sym in symbols for s in sym}
        pair_counts, pair_where = Counter(), defaultdict(set)
        for i, (sym, f) in enumerate(zip(symbols, freqs)):
            for p in zip(sym, sym[1:]):
                pair_counts[p] += f
                pair_where[p].add(i)
        # Heap theo (-số lần, cặp): khi bằng số lần, cặp nhỏ hơn theo thứ tự chữ cái được chọn -> tất định.
        heap = [(-c, p) for p, c in pair_counts.items()]
        heapq.heapify(heap)
        self.merges = []
        while len(self.merges) < self.num_merges and heap:
            neg, pair = heapq.heappop(heap)
            current = pair_counts.get(pair, 0)
            if current <= 0:
                continue
            if -neg != current:                     # mục cũ trong heap: đẩy lại với số đếm hiện tại
                heapq.heappush(heap, (-current, pair))
                continue
            new = pair[0] + pair[1]
            self.merges.append(pair)
            changed = set()
            for i in pair_where.pop(pair, ()):
                sym, f = symbols[i], freqs[i]
                for p in zip(sym, sym[1:]):
                    pair_counts[p] -= f
                merged = _merge(sym, pair, new)
                symbols[i] = merged
                for p in zip(merged, merged[1:]):
                    pair_counts[p] += f
                    pair_where[p].add(i)
                    changed.add(p)
            pair_counts.pop(pair, None)
            for p in changed:
                if p != pair and pair_counts[p] > 0:
                    heapq.heappush(heap, (-pair_counts[p], p))
            if verbose_every and len(self.merges) % verbose_every == 0:
                print(f'  {len(self.merges)} phép ghép, gần nhất: {pair} ({current} lần)')
        return self

    def vocab(self, k=None):
        """Từ vựng khi dùng k phép ghép đầu: bảng chữ cái ban đầu + các ký hiệu được tạo ra."""
        merges = self.merges[:k]
        return self.alphabet | {a + b for a, b in merges}

    def encoder(self, k=None):
        """Trả về hàm mã hóa một từ, dùng k phép ghép đầu (k=None: tất cả); có cache theo từ."""
        ranks = {p: r for r, p in enumerate(self.merges[:k])}
        cache = {}

        def encode_word(word):
            if word in cache:
                return cache[word]
            sym = list(word) + [END]
            while len(sym) > 1:
                best = min(zip(sym, sym[1:]), key=lambda p: ranks.get(p, float('inf')))
                if best not in ranks:
                    break
                sym = _merge(sym, best, best[0] + best[1])
            cache[word] = sym
            return sym
        return encode_word
