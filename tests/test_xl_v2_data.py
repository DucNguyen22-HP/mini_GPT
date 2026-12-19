import pytest

from scripts.data.build_xl_v2 import DocumentFilter, load_registry, wikibooks_domain, wiki_paragraphs


def test_no_cross_split():
    kept = "sáng hôm đó người mẹ dắt hai đứa trẻ qua cánh đồng rồi ghé thăm một người bạn"
    filt = DocumentFilter()
    filt.protect("held", kept)
    assert filt.reject("held", "một bản khác của tác phẩm") == "heldout_work"
    assert filt.reject("new", kept + " ở xa") == "near_duplicate_heldout"


def test_no_unapproved_source(tmp_path):
    path = tmp_path / "registry.json"
    path.write_text('{"other": {"approved": false, "license": "CC BY"}}', encoding="utf-8")
    with pytest.raises(ValueError, match="approved"):
        load_registry(path)


def test_exact_duplicate_document_normalizes_whitespace():
    filt = DocumentFilter()
    assert filt.accept("one", "Ăn cơm rồi  đi học.") is None
    assert filt.accept("two", "ăn cơm rồi đi học.") == "duplicate_document"


def test_wikibooks_titles_use_specific_domains():
    assert wikibooks_domain("Nấu ăn:Cháo gà", "hướng dẫn nấu món này") == "daily"
    assert wikibooks_domain("Lập trình C/Vòng lặp", "vòng lặp for sử dụng điều kiện") is None
    assert wikibooks_domain("Sách trẻ em/Hệ Mặt Trời", "mặt trời là một ngôi sao") == "explanation"


def test_article_paragraphs_remove_inline_markup():
    text = "Để nấu cháo gà cho nhiều người, ta chuẩn bị sẵn gạo tẻ vừa đủ, một ít hành lá và thịt gà. <kbd>Một bước tiếp theo</kbd> là thái nhỏ hành lá trước khi nêm gia vị. [12]"
    result = wiki_paragraphs(text)
    assert len(result) == 1
    assert "<kbd>" not in result[0] and "[12]" not in result[0]
