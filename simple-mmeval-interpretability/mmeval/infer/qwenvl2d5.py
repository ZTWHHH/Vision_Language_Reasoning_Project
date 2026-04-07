import re
import copy
import os

import torch
import numpy as np
from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor, AutoTokenizer
from qwen_vl_utils import process_vision_info

from mmeval.infer.task import Task
from mmeval.utils import constants
from mmeval.utils.argparser import parse_args, parse_model_kwargs, parse_gen_kwargs
from mmeval.utils.scorer import IncrementalLMScorer, target_tokens


class TaskRunner(Task):
    def __init__(self, args):
        self.args = args
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        if "AWQ" in args.model_name_or_path or "GPTQ" in args.model_name_or_path:
            self.dtype = torch.float16
        else:
            self.dtype = getattr(args, "dtype") or "auto"
            
        self.default_model_kwargs = {"attn_implementation":"flash_attention_2", "device_map": "auto"}
        # Force deterministic greedy decoding for evaluation stability.
        # This avoids multinomial sampling failures when probability tensors contain NaN/Inf.
        self.default_gen_kwargs = {"max_new_tokens": 128, "do_sample": False}
        self.model_kwargs = parse_model_kwargs(args, self.default_model_kwargs)
        self.gen_kwargs = parse_gen_kwargs(args, self.default_gen_kwargs)

        self.attn_analysis = getattr(args, "attn_analysis", False)
        if self.attn_analysis:
            self.model_kwargs["attn_implementation"] = "eager"

        super().__init__(args)
        
    def load_model(self, args):
        self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(args.model_name_or_path, torch_dtype=self.dtype, **self.model_kwargs)
        adapter_path = getattr(args, "adapter_path", None)
        if adapter_path:
            if not os.path.isdir(adapter_path):
                raise FileNotFoundError(f"LoRA adapter path not found: {adapter_path}")
            try:
                from peft import PeftModel
            except ImportError as exc:
                raise ImportError(
                    "PEFT is required when --adapter_path is set. "
                    "Please install peft in the qwenvl inference environment."
                ) from exc
            # Keep the PEFT wrapper for inference stability in long attention-analysis runs.
            # Some environments show intermittent CUDA device-side asserts after merge.
            self.model = PeftModel.from_pretrained(self.model, adapter_path)

        self.model.eval()
        self.tokenizer = AutoTokenizer.from_pretrained(args.model_name_or_path)
        min_pixels = 256 * 28 * 28
        max_pixels = 1280 * 28 * 28
        self.processor = AutoProcessor.from_pretrained(args.model_name_or_path, min_pixels=min_pixels, max_pixels=max_pixels)

        if self.attn_analysis:
            from mmeval.interpretability.analyzer import AttentionAnalyzer
            self.attn_analyzer = AttentionAnalyzer(
                tokenizer=self.tokenizer,
                model_path=args.model_name_or_path,
                out_dir=args.out_dir,
                rank=getattr(args, "rank", 0),
                grid_size=getattr(args, "grid_size", 0),
                debug_attn_samples=getattr(args, "debug_attn_samples", 5),
                expected_frames=getattr(args, "expected_frames", 0),
            )

    def parse_input(self, message):
        question = message["prompt"]
        # placeholder <>, can be image, video, etc.
        q_chunks = re.split(r'(<(?:image|video)>)', question)
        media_list = message.get('media', [])

        messages = [
            {
                "role": "user",
                "content": []
            }
        ]

        media_idx = 0
        for chunk in q_chunks:
            if len(chunk.strip()) == 0:
                continue
            if chunk == constants.image:
                media = media_list[media_idx]
                media_idx += 1
                messages[0]["content"].append(
                    {
                        "type": "image",
                        "image": media
                    }
                )       
            elif chunk == constants.video:
                media = media_list[media_idx]
                media_idx += 1
                messages[0]["content"].append(
                    {
                        "type": "video",
                        "video": media,
                        "max_pixels": 360 * 420,
                        "fps": 1.0,
                    }
                )
            else:
                messages[0]["content"].append(
                    {
                        "type": "text",
                        "text": chunk
                    }
                )

        return messages

    def _generate_response(self, inputs):
        generated_ids = self.model.generate(**inputs, **self.gen_kwargs)
        generated_ids_trimmed = [
            out_ids[len(in_ids) :] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
        ]

        output_text = self.processor.batch_decode(
            generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )

        return output_text

    def _score_choices(self, text, image_inputs, video_inputs, message):
        contents = message["choices"]
        full = [text + content for content in contents]

        full_encoded = [self.processor(text=i, images=image_inputs, videos=video_inputs, return_tensors="pt").to(self.device) for i in full]
        prompt_encoded = self.processor(text=text, images=image_inputs, videos=video_inputs, return_tensors="pt").to(self.device)
        target_toks = target_tokens(self.tokenizer, contents)

        scorer = IncrementalLMScorer(self.model, self.device, tokenizer=self.tokenizer)
        scores = scorer.conditional_score(target_toks, full_encoded, prompt_encoded)
        
        return {
            "score": scores,
            "response": contents[np.argmax(scores)]
        }

    def run_sample(self, sample: dict):
        ori_sample = copy.deepcopy(sample)
        message = sample["messages"][0]
        
        user_message = self.parse_input(message)
        
        text = self.processor.apply_chat_template(
            user_message, tokenize=False, add_generation_prompt=True
        )

        image_inputs, video_inputs, video_kwargs = process_vision_info(user_message, return_video_kwargs=True)

        inputs = self.processor(
            text=[text],
            images=image_inputs,
            videos=video_inputs,
            padding=True,
            return_tensors="pt",
            **video_kwargs,
        )
        inputs = inputs.to(self.device)

        if self.attn_analysis:
            sample_type = str(sample.get("type", "MC")).upper()
            if sample_type == "OE":
                response = self._generate_response(inputs)
                generated_text = response[0] if isinstance(response, list) else response
                scoring = self.attn_analyzer.analyze(
                    self.model,
                    inputs,
                    sample,
                    generated_response=generated_text,
                )
                ori_sample["messages"].append({"role": "assistant", "response": generated_text})
                ori_sample["response"] = generated_text
                ori_sample["gold_answer"] = scoring["gold_answer"]
                ori_sample["vqa_accuracy"] = scoring["vqa_accuracy"]
                ori_sample["correct"] = scoring["correct"]
                ori_sample["top1_top2_margin"] = scoring["top1_top2_margin"]
            else:
                scoring = self.attn_analyzer.analyze(self.model, inputs, sample)
                ori_sample["messages"].append({"role": "assistant", "response": scoring["pred_letter"]})
                ori_sample["pred_letter"] = scoring["pred_letter"]
                ori_sample["correct"] = scoring["correct"]
                ori_sample["abc_logits"] = scoring["abc_logits"]
                ori_sample["abc_logprobs"] = scoring["abc_logprobs"]
                ori_sample["abc_logprobs_3way"] = scoring["abc_logprobs_3way"]
                ori_sample["top1_top2_margin"] = scoring["top1_top2_margin"]
        elif self.args.score_target:
            ori_sample.update(self._score_choices(text, image_inputs, video_inputs, message))
        else:
            response = self._generate_response(inputs)
            ori_sample["messages"].append({"role": "assistant", "response": response})

        return ori_sample


if __name__ == "__main__":
    args = parse_args()
    model_evaluator = TaskRunner(args)
    try:
        model_evaluator.inference_dataset()
    finally:
        if hasattr(model_evaluator, "attn_analyzer"):
            model_evaluator.attn_analyzer.flush()
