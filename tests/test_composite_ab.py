"""What the independent A/B judge is shown: `app.dgen_ab.composite_ab`'s picture, read back.

`scripts/run_dgen_ab.py` hands the judge one PNG per order (baseline | refined, then refined |
baseline) and asks which side, "A" or "B", shows the better plant, so a verdict rests on which
sheet is on which side and under which letter. The one test the function had
(`tests/test_dgen_ab.py::test_composite_ab_is_wider_side_by_side_png`) composed two 8 x 8 sheets
of one height and checked `width >= 16` and `height >= 8`, so 46 of the function's 90 mutants
survived the nightly (#195): a sheet pasted over the label strip or one pixel off, a black strip,
white letters on the white strip, a letter in the wrong place, and every line that scales a
shorter sheet, which no test reached.

Each test below decodes the PNG and compares every pixel of it: the two halves with the sheets
that went in, and the strip with the letters the layout puts there. The letters' shapes come from
PIL's default font, which is not the same in every Pillow build, so the strip is compared with
PIL's own drawing of the expected letters at the expected places (`_label_strip`), and the
arguments of each `text` call are compared as well, which no font can blur.
"""

import inspect
import io

from PIL import Image, ImageDraw

from app.dgen_ab import composite_ab

WHITE = (255, 255, 255)
BLACK = (0, 0, 0)
RED, GREEN, BLUE, GREY = (200, 30, 30), (30, 160, 60), (40, 60, 200), (90, 90, 90)


def _png(im):
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return buf.getvalue()


def _differences(got, want):
    """Where picture `got` is not picture `want`: [] when mode, size and every pixel match, else
    the two (mode, size) pairs, or the first few differing pixels as (x, y, got, want)."""
    if (got.mode, got.size) != (want.mode, want.size):
        return [((got.mode, got.size), (want.mode, want.size))]
    n = len(got.getbands())
    ours, theirs = got.tobytes(), want.tobytes()
    found = []
    for i in range(0, len(ours), n):
        if ours[i : i + n] != theirs[i : i + n]:
            at = i // n
            found.append(
                (at % got.width, at // got.width, tuple(ours[i : i + n]), tuple(theirs[i : i + n]))
            )
            if len(found) == 4:
                break
    return found


def _sheet(width, height, blue):
    """A sheet whose every pixel says where it came from: red is its column, green its row."""
    data = bytes(v for y in range(height) for x in range(width) for v in (x, y, blue))
    return Image.frombytes("RGB", (width, height), data)


def _quadrants():
    """A 32 x 21 sheet in four plain blocks, cut at x=16 and y=10: red | green over blue | grey."""
    im = Image.new("RGB", (32, 21), RED)
    im.paste(GREEN, (16, 0, 32, 10))
    im.paste(BLUE, (0, 10, 16, 21))
    im.paste(GREY, (16, 10, 32, 21))
    return im


def _label_strip(width, letters, fill=BLACK, y=2):
    """The 16-px strip as it should be: white, with each `(x, letter)` drawn from `(x, 2)` in
    black. The control test at the bottom passes another `fill` or `y` to get a wrong strip."""
    strip = Image.new("RGB", (width, 16), WHITE)
    draw = ImageDraw.Draw(strip)
    for x, letter in letters:
        draw.text((x, y), letter, fill=fill)
    return strip


def _compose(monkeypatch, left, right):
    """`composite_ab` on two PIL images: the decoded picture, and the arguments of every `text`
    call made while it was drawn (named as PIL's own signature names them, `self` left out)."""
    texts = []
    real_text = ImageDraw.ImageDraw.text

    def text(self, *args, **kwargs):
        passed = dict(inspect.signature(real_text).bind(self, *args, **kwargs).arguments)
        del passed["self"]
        texts.append(passed)
        return real_text(self, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(ImageDraw.ImageDraw, "text", text)
        png = composite_ab(_png(left), _png(right))
    assert type(png) is bytes
    assert png[:8] == b"\x89PNG\r\n\x1a\n"
    img = Image.open(io.BytesIO(png))
    assert (img.format, img.mode) == ("PNG", "RGB")
    return img, texts


def test_two_sheets_of_one_height_sit_unscaled_under_a_white_strip_lettered_a_and_b(monkeypatch):
    left, right = _sheet(41, 30, blue=10), _sheet(27, 30, blue=200)

    img, texts = _compose(monkeypatch, left, right)

    assert img.size == (68, 46)  # 41 + 27 wide; the 16-px strip over the sheets' 30 rows
    # Below the strip each sheet is there pixel for pixel, the left one from x=0 and the right
    # one from x=41 ...
    assert _differences(img.crop((0, 16, 41, 46)), left) == []
    assert _differences(img.crop((41, 16, 68, 46)), right) == []
    # ... which is, read off the four outer corners by hand (red = column, green = row):
    assert img.getpixel((0, 16)) == (0, 0, 10)
    assert img.getpixel((40, 45)) == (40, 29, 10)
    assert img.getpixel((41, 16)) == (0, 0, 200)
    assert img.getpixel((67, 45)) == (26, 29, 200)
    # The strip: a black "A" from the middle of the left sheet (41 // 2) and a black "B" from the
    # middle of the right one (41 + 27 // 2), each 2 px down, and white everywhere else. Both
    # widths are odd, so a middle worked out as 20.5 or 54.5 is not the one asked for.
    assert texts == [
        {"xy": (20, 2), "text": "A", "fill": (0, 0, 0)},
        {"xy": (54, 2), "text": "B", "fill": (0, 0, 0)},
    ]
    assert _differences(img.crop((0, 0, 68, 16)), _label_strip(68, [(20, "A"), (54, "B")])) == []


def test_the_other_order_swaps_the_sheets_and_leaves_the_letters_where_they_were(monkeypatch):
    """The script judges every pair twice, baseline | refined and refined | baseline, and
    `verdict_both_orders` reads a refined win as "B" then "A": the sheets change sides, the
    letters do not."""
    first, second = _sheet(41, 30, blue=10), _sheet(27, 30, blue=200)

    img, texts = _compose(monkeypatch, second, first)

    assert img.size == (68, 46)
    assert _differences(img.crop((0, 16, 27, 46)), second) == []
    assert _differences(img.crop((27, 16, 68, 46)), first) == []
    assert texts == [
        {"xy": (13, 2), "text": "A", "fill": (0, 0, 0)},  # 27 // 2
        {"xy": (47, 2), "text": "B", "fill": (0, 0, 0)},  # 27 + 41 // 2
    ]
    assert _differences(img.crop((0, 0, 68, 16)), _label_strip(68, [(13, "A"), (47, "B")])) == []


def test_a_shorter_sheet_is_scaled_up_to_the_taller_ones_height_on_either_side(monkeypatch):
    """32 x 21 beside 11 x 40: the short sheet becomes 61 x 40 (32 * 40 / 21 = 60.95, rounded,
    not cut to 60), the tall one is not touched, and the letters follow the scaled widths."""
    short, tall = _quadrants(), _sheet(11, 40, blue=200)
    scaled = short.resize((61, 40))

    # The short sheet on the left.
    img, texts = _compose(monkeypatch, short, tall)
    assert img.size == (72, 56)  # 61 + 11 wide; the strip over 40 rows
    # The scaled half is the whole sheet, the same way up: well inside each block (the blocks
    # now meet near x=30 and y=35) the colour is the block's own ...
    assert [img.getpixel(p) for p in ((15, 25), (45, 25), (15, 46), (45, 46))] == [
        RED,
        GREEN,
        BLUE,
        GREY,
    ]
    # ... and every pixel is PIL's own resize of the sheet to 61 x 40.
    assert _differences(img.crop((0, 16, 61, 56)), scaled) == []
    assert _differences(img.crop((61, 16, 72, 56)), tall) == []
    assert texts == [
        {"xy": (30, 2), "text": "A", "fill": (0, 0, 0)},  # 61 // 2
        {"xy": (66, 2), "text": "B", "fill": (0, 0, 0)},  # 61 + 11 // 2
    ]
    assert _differences(img.crop((0, 0, 72, 16)), _label_strip(72, [(30, "A"), (66, "B")])) == []

    # The short sheet on the right: the same picture 11 px further in.
    img, texts = _compose(monkeypatch, tall, short)
    assert img.size == (72, 56)
    assert _differences(img.crop((0, 16, 11, 56)), tall) == []
    assert [img.getpixel(p) for p in ((26, 25), (56, 25), (26, 46), (56, 46))] == [
        RED,
        GREEN,
        BLUE,
        GREY,
    ]
    assert _differences(img.crop((11, 16, 72, 56)), scaled) == []
    assert texts == [
        {"xy": (5, 2), "text": "A", "fill": (0, 0, 0)},  # 11 // 2
        {"xy": (41, 2), "text": "B", "fill": (0, 0, 0)},  # 11 + 61 // 2
    ]
    assert _differences(img.crop((0, 0, 72, 16)), _label_strip(72, [(5, "A"), (41, "B")])) == []


def test_a_sheet_with_an_alpha_channel_is_read_as_its_colours_alone(monkeypatch):
    """Alpha is dropped, not blended, and before any scaling. An opaque RGBA sheet gives the
    picture its RGB twin gives. A see-through pixel keeps the colour stored under it, also in a
    half that is scaled: scaled with its alpha it would come out black. Sheets from
    `render_sheet` are opaque RGB, so this pins what the function does with other input, not
    something the A/B run meets."""
    left, right = _sheet(41, 30, blue=10), _sheet(27, 30, blue=200)
    plain = composite_ab(_png(left), _png(right))
    assert composite_ab(_png(left.convert("RGBA")), _png(right)) == plain
    assert composite_ab(_png(left), _png(right.convert("RGBA"))) == plain

    clear = Image.new("RGBA", (32, 21), (200, 100, 50, 0))  # see-through everywhere
    tall = _sheet(11, 40, blue=200)
    stored = Image.new("RGB", (61, 40), (200, 100, 50))

    img, _ = _compose(monkeypatch, clear, tall)
    assert img.size == (72, 56)
    assert _differences(img.crop((0, 16, 61, 56)), stored) == []
    assert _differences(img.crop((61, 16, 72, 56)), tall) == []

    img, _ = _compose(monkeypatch, tall, clear)
    assert img.size == (72, 56)
    assert _differences(img.crop((0, 16, 11, 56)), tall) == []
    assert _differences(img.crop((11, 16, 72, 56)), stored) == []


def test_the_strip_the_tests_compare_with_tells_letters_places_and_colours_apart():
    """A control on the yardstick. The strip comparisons above set the picture against PIL's own
    drawing, and two blank strips would compare equal: so the drawing must put ink down, and a
    strip with nothing drawn, white letters, the letters swapped or in lower case, a letter one
    pixel off or a fill one step off black in any channel must each be a different strip."""
    want = _label_strip(68, [(20, "A"), (54, "B")])
    assert _differences(_label_strip(68, [(20, "A"), (54, "B")]), want) == []  # it repeats exactly
    others = {
        "nothing drawn": _label_strip(68, []),
        "white letters": _label_strip(68, [(20, "A"), (54, "B")], fill=WHITE),
        "letters swapped": _label_strip(68, [(20, "B"), (54, "A")]),
        "lower case": _label_strip(68, [(20, "a"), (54, "b")]),
        "A one px right": _label_strip(68, [(21, "A"), (54, "B")]),
        "B one px left": _label_strip(68, [(20, "A"), (53, "B")]),
        "one px down": _label_strip(68, [(20, "A"), (54, "B")], y=3),
        "red one step up": _label_strip(68, [(20, "A"), (54, "B")], fill=(1, 0, 0)),
        "green one step up": _label_strip(68, [(20, "A"), (54, "B")], fill=(0, 1, 0)),
        "blue one step up": _label_strip(68, [(20, "A"), (54, "B")], fill=(0, 0, 1)),
    }
    assert [name for name, strip in others.items() if _differences(strip, want) == []] == []
    # ... and a strip with nothing drawn is all white, so "white everywhere else" is checked too.
    assert _differences(others["nothing drawn"], Image.new("RGB", (68, 16), WHITE)) == []
