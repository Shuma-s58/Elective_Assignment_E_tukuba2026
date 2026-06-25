import torch
import requests
from PIL import Image, ImageDraw
from transformers import AutoProcessor, AutoModelForCausalLM

# CPU / GPU を自動判定
device     = "cuda:0" if torch.cuda.is_available() else "cpu"
torch_dtype = torch.float16 if torch.cuda.is_available() else torch.float32

# モデルのロード（初回はHugging Faceから自動ダウンロード、約470MB）
model = AutoModelForCausalLM.from_pretrained(
    "microsoft/Florence-2-base",
    torch_dtype=torch_dtype,
    trust_remote_code=True
).to(device)

processor = AutoProcessor.from_pretrained(
    "microsoft/Florence-2-base",
    trust_remote_code=True
)

# テスト用画像（公式が用意している車の写真）
#url = "https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/transformers/tasks/car.jpg"
#image = Image.open(requests.get(url, stream=True).raw)
image = Image.open("box_label.png").convert("RGB")

# タスク: 物体検出（Object Detection）
#prompt = "<OD>"
prompt = "<OPEN_VOCABULARY_DETECTION>"
#text_input = "large blue rectangle"
text_input = "white signs"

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

# bbox を画像に描画して保存
draw = ImageDraw.Draw(image)

bboxes = parsed["<OPEN_VOCABULARY_DETECTION>"]["bboxes"]
labels = parsed["<OPEN_VOCABULARY_DETECTION>"]["bboxes_labels"]

for bbox, label in zip(bboxes, labels):
    x1, y1, x2, y2 = bbox
    draw.rectangle([x1, y1, x2, y2], outline="red", width=3)
    draw.text((x1, y1), label, fill="red")

image.save("box_result.png")
print("box_result.png に保存しました")
