import re
import torch
from PIL import Image, ImageDraw
from transformers import AutoProcessor, AutoModelForCausalLM

# CPU / GPU を自動判定
device      = "cuda:0" if torch.cuda.is_available() else "cpu"
torch_dtype = torch.float16 if torch.cuda.is_available() else torch.float32

# モデルのロード
model = AutoModelForCausalLM.from_pretrained(
    "microsoft/Florence-2-base",
    torch_dtype=torch_dtype,
    trust_remote_code=True
).to(device)

processor = AutoProcessor.from_pretrained(
    "microsoft/Florence-2-base",
    trust_remote_code=True
)

image = Image.open("../plate_17.png").convert("RGB")

# --- Step1: OPEN_VOCABULARY_DETECTION でプレートのbboxを取得 ---
prompt     = "<OPEN_VOCABULARY_DETECTION>"
text_input = "large blue plate"

inputs = processor(
    text=prompt + text_input,
    images=image,
    return_tensors="pt"
).to(device, torch_dtype)

generated_ids = model.generate(
    input_ids=inputs["input_ids"],
    pixel_values=inputs["pixel_values"],
    max_new_tokens=1024,
    do_sample=False,
    num_beams=3,
)

generated_text = processor.batch_decode(
    generated_ids, skip_special_tokens=False
)[0]

parsed = processor.post_process_generation(
    generated_text,
    task=prompt,
    image_size=(image.width, image.height)
)

print(parsed)

bboxes = parsed["<OPEN_VOCABULARY_DETECTION>"]["bboxes"]
labels = parsed["<OPEN_VOCABULARY_DETECTION>"]["bboxes_labels"]

# bbox を画像に描画
draw = ImageDraw.Draw(image)
for bbox, label in zip(bboxes, labels):
    x1, y1, x2, y2 = bbox
    draw.rectangle([x1, y1, x2, y2], outline="red", width=3)
    draw.text((x1, y1), label, fill="red")

#image.save("result.png")
#print("result.png に保存しました")

# --- Step2: 各bboxに対してVQAでチーム番号を認識 ---
for i, bbox in enumerate(bboxes):
    x1, y1, x2, y2 = map(int, bbox)
    roi_pil = image.crop((x1, y1, x2, y2))

    vqa_prompt = "<VQA>"
    #vqa_text   = "What is the largest number?"
    vqa_text = "What is the largest number in the center?"

    inputs = processor(
        text=vqa_prompt + vqa_text,
        images=roi_pil,
        return_tensors="pt"
    ).to(device, torch_dtype)

    generated_ids = model.generate(
        input_ids=inputs["input_ids"],
        pixel_values=inputs["pixel_values"],
        max_new_tokens=32,
        do_sample=False,
        num_beams=3,
    )

    generated_text = processor.batch_decode(
        generated_ids, skip_special_tokens=False
    )[0]

    vqa_parsed = processor.post_process_generation(
        generated_text,
        task=vqa_prompt,
        image_size=(roi_pil.width, roi_pil.height)
    )

    result = vqa_parsed.get("<VQA>", "")
    print(f"bbox {i} VQA結果: {result}")

    # 数字のみ抽出
    digits = re.search(r'\d+', result)
    team_number = digits.group() if digits else None
    # 既知の固定文字列を除去
    fixed_strings = ["2025"]
    for s in fixed_strings:
        team_number = team_number.replace(s, "")

    print(f"bbox {i} チーム番号: {team_number}")
