from PyPDF2 import PdfReader


def extract_text_from_pdf(path):
    reader = PdfReader(path)
    print("--------------------------------")
    print(reader.pages)
    print(path)
    print("--------------------------------")
    texts = []
    # just for 3 pages
    for i, page in enumerate(reader.pages[:3]):
        txt = page.extract_text() or ""
        texts.append((i+1, txt))  # keep page number
    return texts


print(extract_text_from_pdf("data/bio.pdf"))
