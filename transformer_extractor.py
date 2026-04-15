import torch
from transformers import DonutProcessor, VisionEncoderDecoderModel
from PIL import Image
import re

class HeavyArtilleryExtractor:
    def __init__(self):
        print("[SYSTEM] Loading Heavy Artillery (Donut-FUNSD)... This might take a minute.")
        # We use the model specifically fine-tuned to extract key-value pairs from messy forms
        self.processor = DonutProcessor.from_pretrained("naver-clova-ix/donut-base-finetuned-funsd")
        self.model = VisionEncoderDecoderModel.from_pretrained("naver-clova-ix/donut-base-finetuned-funsd")
        
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model.to(self.device)
        print(f"[SYSTEM] Donut loaded on {self.device.upper()}")

    def process_form(self, image_path: str):
        print(f"[EXTRACTING] Scanning {image_path} with Vision Transformer...")
        image = Image.open(image_path).convert("RGB")
        
        # Prepare the image for the ViT encoder
        pixel_values = self.processor(image, return_tensors="pt").pixel_values.to(self.device)
        
        # We prompt the decoder to extract the document structure
        task_prompt = "<s_funsd>"
        decoder_input_ids = self.processor.tokenizer(task_prompt, add_special_tokens=False, return_tensors="pt").input_ids.to(self.device)

        # Generate the structured output
        outputs = self.model.generate(
            pixel_values,
            decoder_input_ids=decoder_input_ids,
            max_length=self.model.decoder.config.max_position_embeddings,
            pad_token_id=self.processor.tokenizer.pad_token_id,
            eos_token_id=self.processor.tokenizer.eos_token_id,
            use_cache=True,
            
            # --- THE FIX: ANTI-HALLUCINATION GUARDRAILS ---
            bad_words_ids=[[self.processor.tokenizer.unk_token_id]], # Don't output <unk>
            repetition_penalty=1.5,     # Heavily penalize repeating the same character (like :::)
            no_repeat_ngram_size=3,     # Forbid repeating the same 3-token sequence
            num_beams=4,                # Explore 4 different text paths simultaneously
            early_stopping=True,        # Stop as soon as a valid end token is found
            # ----------------------------------------------
            
            return_dict_in_generate=True,
        )

        sequence = self.processor.batch_decode(outputs.sequences)[0]
        sequence = sequence.replace(self.processor.tokenizer.eos_token, "").replace(self.processor.tokenizer.pad_token, "")
        sequence = re.sub(r"<.*?>", "", sequence, count=1).strip()  # remove first task start token
        
        # Convert the generated sequence directly into a Python dictionary
        extracted_data = self.processor.token2json(sequence)
        
        return extracted_data

# --- Quick Test ---
if __name__ == "__main__":
    import sys
    extractor = HeavyArtilleryExtractor()
    # Pass your blurry fax image here
    result = extractor.process_form(r"C:\Users\Heavenly\Desktop\Projects\python\AI-training-hackathon\OCR-Module\Test\0001129658_blur.tiff")
    print("\n[TARGET ACQUIRED] Extracted JSON:")
    print(result)