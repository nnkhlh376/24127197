"""Pipeline làm sạch văn bản IMDb (text/02); mỗi bước là một hàm riêng để đo tác động từng bước.

Thứ tự các bước quan trọng: ví dụ phải bỏ HTML trước khi bỏ ký tự đặc biệt (nếu không "<br />" thành "br"),
và phải đổi điểm "7/10" thành token trước khi xóa số.
"""
import html
import re
import unicodedata

# Ký tự điều khiển C1 trong IMDb thực ra là ký tự Windows-1252 bị giải mã sai (text/01, mục 1).
CP1252_FIXES = {
    '\x85': '...', '\x91': "'", '\x92': "'", '\x93': '"', '\x94': '"', '\x96': ' - ', '\x97': ' - ',
    '‘': "'", '’': "'", '´': "'", '`': "'", '“': '"', '”': '"',
    '–': ' - ', '—': ' - ', '…': '...',
}
_CP1252_RE = re.compile('|'.join(map(re.escape, CP1252_FIXES)))
_HTML_TAG = re.compile(r'<[^>]+>')
_URL = re.compile(r'(?:https?://|www\.)\S+')
_MENTION = re.compile(r'(?<![\w@])@[a-z_]\w*')
_HASHTAG = re.compile(r'(?<![\w#])#([a-z_]\w*)')          # chỉ hashtag bắt đầu bằng chữ; "#1" là số thứ tự
_RATING = re.compile(r'(?<![\d.])(\d{1,2})(?:\.\d+)?\s*(?:/|out\s+of)\s*10(?!\d|\.\d)')  # "4/10." vẫn khớp
_NUMBER = re.compile(r'(?<![\w.])\d+(?:[.,:]\d+)*(?![\w])')  # số đứng riêng; giữ "80s", "1st", "3d", "mst3k"
_PUNCT_KEEP = re.compile(r'([!?])+')                        # chuỗi "!!!" hoặc "?!" -> một token mỗi loại
_NOT_ALLOWED = re.compile(r"[^a-z0-9_'!? ]+")
_LOOSE_APOSTROPHE = re.compile(r"(?<![a-z])'|'(?![a-z])")    # nháy không nằm giữa hai chữ cái (dấu trích dẫn)
_SPACES = re.compile(r'\s+')


def lowercase(text):
    return text.lower()


def remove_html(text):
    """Giải mã entity (&amp;, &#345;) rồi thay thẻ HTML bằng khoảng trắng (không xóa hẳn để không dính từ)."""
    return _HTML_TAG.sub(' ', html.unescape(text))


def normalize_unicode(text):
    """Sửa lỗi cp1252, thống nhất dấu nháy, bỏ dấu (é -> e) bằng NFKD."""
    text = _CP1252_RE.sub(lambda m: CP1252_FIXES[m.group()], text)
    decomposed = unicodedata.normalize('NFKD', text)
    return ''.join(ch for ch in decomposed if not unicodedata.combining(ch))


def remove_urls(text):
    return _URL.sub(' ', text)


def remove_mentions(text):
    return _MENTION.sub(' ', text)


def remove_hashtags(text):
    """Bỏ ký hiệu # nhưng giữ chữ: "#spoilers" -> "spoilers". "#1" không phải hashtag nên không động tới."""
    return _HASHTAG.sub(r'\1', text)


def handle_numbers(text):
    """Có điều kiện: điểm "7/10", "7 out of 10" -> token "rating_7"; xóa số đứng riêng; giữ từ lẫn số."""
    text = _RATING.sub(lambda m: f' rating_{min(int(m.group(1)), 10)} ', text)
    return _NUMBER.sub(' ', text)


def remove_special_chars(text):
    """Giữ chữ, số còn lại, "_", nháy giữa từ (don't) và "!"/"?" (tách thành token riêng); bỏ phần còn lại."""
    text = _PUNCT_KEEP.sub(lambda m: ' ' + ' '.join(dict.fromkeys(m.group())) + ' ', text)
    text = _NOT_ALLOWED.sub(' ', text)
    return _LOOSE_APOSTROPHE.sub(' ', text)


def normalize_whitespace(text):
    return _SPACES.sub(' ', text).strip()


STEPS = [
    ('lowercase', lowercase),
    ('html', remove_html),
    ('unicode', normalize_unicode),
    ('url', remove_urls),
    ('mention', remove_mentions),
    ('hashtag', remove_hashtags),
    ('numbers', handle_numbers),
    ('special_chars', remove_special_chars),
    ('whitespace', normalize_whitespace),
]


def clean_text(text, upto=None, skip=()):
    """Chạy các bước theo thứ tự; `upto` dừng sau bước có tên đó, `skip` bỏ qua các bước được nêu."""
    for name, step in STEPS:
        if name not in skip:
            text = step(text)
        if name == upto:
            break
    return text


def clean_for_sentences(text):
    """Bản làm sạch nhẹ cho tách câu: giữ dấu câu và số, chỉ chạy tới bước hashtag rồi chuẩn hóa khoảng trắng."""
    return normalize_whitespace(clean_text(text, upto='hashtag'))
