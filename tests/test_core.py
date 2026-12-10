import numpy as np
import pytest

from lmt.audio import atempo_filter
from lmt.dub import DubSettings, apply_ducking, normalize, plan_placements, trim_silence
from lmt.langs import iso639_2, nllb_code, same_language
from lmt.segments import Segment, format_timestamp, to_srt, wrap_subtitle
from lmt.translit import latin_to_cyrillic


@pytest.mark.parametrize("sec,expected", [
    (0, "00:00:00,000"), (1.5, "00:00:01,500"), (61.0004, "00:01:01,000"),
    (3725.999, "01:02:05,999"), (-1, "00:00:00,000"), (59.9996, "00:01:00,000"),
])
def test_format_timestamp(sec, expected):
    assert format_timestamp(sec) == expected


def test_wrap_keeps_all_text_and_two_lines():
    text = "Bu juda uzun gap bo'lib, u subtitrda ikki qatordan oshmasligi kerak, lekin hech bir so'z yo'qolmasligi shart"
    out = wrap_subtitle(text)
    assert len(out.splitlines()) <= 2
    assert out.replace("\n", " ") == text


def test_to_srt_numbering_skips_empty():
    srt = to_srt([Segment(0, 1, "Salom"), Segment(1, 2, "  "), Segment(2, 2, "Xayr")])
    blocks = srt.strip().split("\n\n")
    assert len(blocks) == 2
    assert blocks[0] == "1\n00:00:00,000 --> 00:00:01,000\nSalom"
    assert blocks[1].startswith("2\n00:00:02,000 --> 00:00:02,500")  # end<=start tuzatiladi


def test_lang_codes():
    assert nllb_code("uz") == "uzn_Latn"
    assert nllb_code("ru") == "rus_Cyrl"
    assert nllb_code("en") == "eng_Latn"
    assert nllb_code("ko") == "kor_Hang"
    assert nllb_code("eng_Latn") == "eng_Latn"
    assert iso639_2("uz") == "uzb" and iso639_2("xx") == "und"
    assert same_language("uz", "uzn_Latn") and not same_language("uz", "ru")
    with pytest.raises(ValueError):
        nllb_code("xx")


@pytest.mark.parametrize("lat,cyr", [
    ("Salom, dunyo!", "Салом, дунё!"),
    ("O'zbekiston", "Ўзбекистон"),
    ("g'alaba", "ғалаба"),
    ("Shahar choy", "Шаҳар чой"),
    ("yo'l", "йўл"),
    ("ma'no", "маъно"),
    ("ertaga keldi", "эртага келди"),
    ("yaxshi yurak", "яхши юрак"),
    ("SHAHAR", "ШАҲАР"),
    ("bo‘ldi", "бўлди"),
])
def test_translit(lat, cyr):
    assert latin_to_cyrillic(lat) == cyr


def test_atempo_chain():
    assert atempo_filter(1.25) == "atempo=1.250000"
    assert atempo_filter(3.0) == "atempo=2.000000,atempo=1.500000"
    assert atempo_filter(0.3).startswith("atempo=0.500000,")


def test_trim_and_normalize():
    x = np.concatenate([np.zeros(100), np.full(50, 0.5), np.zeros(100)]).astype(np.float32)
    assert trim_silence(x).size == 50
    y = normalize(np.full(100, 0.01, np.float32), 0.1)
    assert abs(float(np.sqrt(np.mean(y ** 2))) - 0.1) < 1e-4
    assert trim_silence(np.zeros(10, np.float32)).size == 0


def test_ducking_shape():
    t = np.ones(1000, np.float32)
    apply_ducking(t, [(400, 600)], 0.2, 50)
    assert np.allclose(t[400:600], 0.2)
    assert np.allclose(t[:350], 1.0) and np.allclose(t[650:], 1.0)
    assert 0.2 < t[375] < 1.0 and np.all(np.diff(t[350:400]) <= 0)


def test_placements_no_overlap_and_bounded_delay():
    r = 1000
    s = DubSettings(rate=r, max_speedup=1.0, max_delay=0.5, gap=0.0)  # tezlashtirishsiz, ffmpeg kerak emas
    segs = [Segment(0, 1, "a"), Segment(1, 2, "b"), Segment(2, 3, "c")]
    clips = [np.ones(3000, np.float32), np.ones(500, np.float32), np.ones(500, np.float32)]
    pl = plan_placements(segs, clips, 10 * r, s)
    # 1-bo'lak 3s, lekin keyingi gap 1s da boshlanadi: 1.5s gacha kesiladi
    assert pl[0].trimmed and pl[0].audio.size == 1500
    ends = [p.start + p.audio.size for p in pl]
    assert all(pl[i + 1].start >= ends[i] for i in range(len(pl) - 1))
    assert pl[1].start == 1500 and pl[2].start == 2000


def test_group_and_split():
    from lmt.segments import group_sentences, split_proportional
    segs = [Segment(0, 3, "He tells us that at this"), Segment(3, 6, "festive season it rains."),
            Segment(6, 8, "Good."), Segment(10, 11, "Far"), Segment(11, 40, "too long to merge here")]
    assert group_sentences(segs) == [[0, 1], [2], [3], [4]]
    parts = split_proportional("Bu bayram mavsumida yomg'ir yog'adi deb aytadi", [10, 10])
    assert len(parts) == 2 and all(parts)
    assert " ".join(parts) == "Bu bayram mavsumida yomg'ir yog'adi deb aytadi"
    assert split_proportional("Bir", [5, 5, 5]) == ["Bir", "", ""]
    assert split_proportional("bir ikki uch", [1, 1, 1]) == ["bir", "ikki", "uch"]


def test_split_for_tts_bounds():
    from lmt.tts import split_for_tts
    text = "Qisqa gap. " + ", ".join(["juda uzun bo'lak matn"] * 20) + ". Oxiri!"
    chunks = split_for_tts(text, max_chars=60)
    assert chunks[0] == "Qisqa gap." and chunks[-1] == "Oxiri!"
    assert all(len(c) <= 60 for c in chunks)
    assert " ".join(chunks).replace(" ", "") == text.replace(" ", "")


def test_pick_reference_longest_run():
    import numpy as np
    from lmt.dub import pick_reference
    from lmt.segments import Segment
    rate = 100
    audio = np.arange(30 * rate, dtype=np.float32)
    segs = [Segment(0, 2, "a"), Segment(5, 8, "b"), Segment(8.2, 12, "c"), Segment(13, 30, "d")]
    clip = pick_reference(audio, rate, segs, max_sec=10)
    assert clip[0] == 13 * rate and len(clip) == 10 * rate
    assert pick_reference(audio, rate, [Segment(0, 2, "a")]) is None


def test_normalize_numbers_uz():
    from lmt.numbers import normalize_numbers, number_to_words
    assert number_to_words(0) == "nol"
    assert number_to_words(1000) == "ming"
    assert number_to_words(2026) == "ikki ming yigirma olti"
    assert number_to_words(115) == "bir yuz o'n besh".replace("bir yuz", "yuz")
    assert normalize_numbers("Corona 15-da yangi") == "Corona o'n beshda yangi"
    assert normalize_numbers("3-chi qadam") == "uchinchi qadam"
    assert normalize_numbers("20-asr") == "yigirmanchi asr"
    assert normalize_numbers("2026-yil") == "ikki ming yigirma oltinchi yil"
    assert normalize_numbers("1,5 kg va 100%") == "bir butun besh kg va yuz foiz"
    assert normalize_numbers("v2.0 versiya") == "v2.0 versiya"
