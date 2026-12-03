"""Validate real CLIP outputs and MOBV gradients in either supported environment."""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "core")]
os.environ["REVOKE_CONFIG"] = str(ROOT / "config" / "revoke_qwen3_mllmu.json")
import torch
from PIL import Image
from transformers import CLIPProcessor
from revoke_train import MultiOnlyMOBV
from model_compat import clip_projected_features


def main():
    device = 'cuda'
    model = MultiOnlyMOBV(str(ROOT / 'assets/VLMs/CLIP')).to(device).eval()
    processor = CLIPProcessor.from_pretrained(ROOT / 'assets/VLMs/CLIP', local_files_only=True)
    inputs = processor(text=['a portrait', 'a person'], images=[Image.new('RGB', (224, 224))] * 2,
                       padding=True, return_tensors='pt').to(device)
    with torch.no_grad():
        image, text = model.encode_components(inputs.input_ids, inputs.attention_mask, inputs.pixel_values)
        reference = model.clip(**inputs)
        torch.testing.assert_close(image, reference.image_embeds)
        torch.testing.assert_close(text, reference.text_embeds)
        absent_image, _ = model.encode_components(inputs.input_ids, inputs.attention_mask)
        assert torch.count_nonzero(absent_image) == 0
        assert clip_projected_features(image) is image
    output = model(inputs.input_ids, inputs.attention_mask, inputs.pixel_values)
    output[:, 0].sum().backward()
    assert any(p.grad is not None and bool(p.grad.abs().sum() > 0) for p in model.multi_mlp.parameters())
    assert all(p.grad is None for p in model.clip.parameters())
    print('PASS: projected CLIP features match native forward; MOBV gradients valid; CLIP remains frozen')


if __name__ == '__main__':
    main()
