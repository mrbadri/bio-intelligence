import fitz  # PyMuPDF
import os


def extract_text_and_images(pdf_path, output_folder="pdf_extract"):
    os.makedirs(output_folder, exist_ok=True)
    doc = fitz.open(pdf_path)
    results = []

    for page_index in range(7):
        page = doc[page_index]

        # 📝 استخراج متن
        text = page.get_text("text")  # حالت ساده (فقط متن خطی)
        # اگر ساختار دقیق‌تر بخوای (با مختصات): page.get_text("blocks")

        # 🖼 استخراج تصاویر
        image_files = []
        for img_index, img in enumerate(page.get_images(full=True)):
            xref = img[0]
            base_image = doc.extract_image(xref)
            image_bytes = base_image["image"]
            image_ext = base_image["ext"]

            filename = f"page{page_index+1}_img{img_index+1}.{image_ext}"
            filepath = os.path.join(output_folder, filename)

            with open(filepath, "wb") as f:
                f.write(image_bytes)

            image_files.append(filepath)

        results.append({
            "page": page_index + 1,
            "text": text,
            "images": image_files
        })

    doc.close()
    return results


# Example usage
data = extract_text_and_images("data/bio.pdf")

for page in data:
    print(f"\n📄 Page {page['page']}")
    print("متن:")
    print(page["text"][:300], "...")
    print("عکس‌ها:", page["images"])
