"""
Writes the small documents used by the system tests (tests/system/fixtures/):
  notice.txt, notice.docx (minimal Word file), notice.pdf (one page with a real text layer), notice.doc (old format,
  must be refused), empty.txt. Standard library only.   python tests/system/make_fixtures.py
"""
import zipfile
from pathlib import Path

OUT = Path(__file__).resolve().parent / "fixtures"
PARAS = ["The school will be closed tomorrow.", "Children do not need to come to class. Classes start again on Monday."]


def txt():
    (OUT / "notice.txt").write_text("\n\n".join(PARAS) + "\n", encoding="utf-8")
    (OUT / "empty.txt").write_text("", encoding="utf-8")
    (OUT / "notice.doc").write_bytes(b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1" + b"\0" * 504)   # OLE header = old .doc


def docx():
    body = "".join(f'<w:p><w:r><w:t xml:space="preserve">{p}</w:t></w:r></w:p>' for p in PARAS)
    files = {
        "[Content_Types].xml": '<?xml version="1.0" encoding="UTF-8" standalone="yes"?><Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types"><Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/><Default Extension="xml" ContentType="application/xml"/><Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/></Types>',
        "_rels/.rels": '<?xml version="1.0" encoding="UTF-8" standalone="yes"?><Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships"><Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="word/document.xml"/></Relationships>',
        "word/document.xml": '<?xml version="1.0" encoding="UTF-8" standalone="yes"?><w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:body>' + body + '</w:body></w:document>',
    }
    with zipfile.ZipFile(OUT / "notice.docx", "w", zipfile.ZIP_DEFLATED) as z:
        for name, data in files.items():
            z.writestr(name, data)


def pdf():
    lines = ["BT /F1 14 Tf 72 720 Td 18 TL"] + [f"({p}) '" for p in PARAS[:1]] + ["T*"] + \
            [f"({s}) '" for s in ["Children do not need to come to class.", "Classes start again on Monday."]] + ["ET"]
    stream = "\n".join(lines).encode()
    objs = [b"<< /Type /Catalog /Pages 2 0 R >>",
            b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >>",
            b"<< /Length %d >>\nstream\n" % len(stream) + stream + b"\nendstream",
            b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>"]
    out = bytearray(b"%PDF-1.4\n")
    offs = []
    for i, o in enumerate(objs, 1):
        offs.append(len(out))
        out += b"%d 0 obj\n" % i + o + b"\nendobj\n"
    x = len(out)
    out += b"xref\n0 %d\n0000000000 65535 f \n" % (len(objs) + 1) + b"".join(b"%010d 00000 n \n" % o for o in offs)
    out += b"trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n" % (len(objs) + 1, x)
    (OUT / "notice.pdf").write_bytes(bytes(out))


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    txt(); docx(); pdf()
    print("written:", ", ".join(sorted(p.name for p in OUT.iterdir())))
