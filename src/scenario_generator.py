"""
What-If Scenario Generator using BART
Generates hypothetical scenarios based on image captions
"""

import torch
from transformers import BartTokenizer, BartForConditionalGeneration
from typing import List, Dict, Union
import random

from config import (
    BART_MODEL_NAME,
    SCENARIO_GEN_CONFIG,
    DEVICE
)


class ScenarioGenerator:
    """BART-based what-if scenario generator"""

    def __init__(self, model_name: str = BART_MODEL_NAME):
        """
        Initialize the scenario generator

        Args:
            model_name: BART model name or path
        """
        print(f"Initializing What-If Scenario Generator...")
        print(f"Loading model: {model_name}")

        self.tokenizer = BartTokenizer.from_pretrained(model_name)
        self.model = BartForConditionalGeneration.from_pretrained(model_name)
        self.model = self.model.to(DEVICE)
        self.model.eval()

        print(f"Model loaded successfully on {DEVICE}!")

        # Define what-if scenario templates
        self.templates = [
            "What if {caption}, but instead it was {change}?",
            "Imagine {caption}. Now imagine if {change}.",
            "What would happen if {caption} became {change}?",
            "Consider this: {caption}. What if {change}?",
            "Transform this scene: {caption}. Make it so that {change}.",
        ]

        # Define transformation types
        self.transformations = [
            ("location", ["in space", "underwater", "on a mountain", "in a futuristic city", "in ancient times"]),
            ("weather", ["during a storm", "at sunset", "in the rain", "under northern lights", "in fog"]),
            ("style", ["in anime style", "as a watercolor painting", "in cyberpunk style", "as a vintage photo", "in minimalist design"]),
            ("emotion", ["happy and cheerful", "mysterious and dark", "magical and whimsical", "dramatic and intense", "peaceful and serene"]),
            ("action", ["flying", "dancing", "glowing", "floating", "transforming"]),
            ("size", ["giant-sized", "tiny and miniature", "enormous", "microscopic", "towering"]),
            ("time", ["in slow motion", "frozen in time", "rapidly aging", "reversing", "looping endlessly"]),
        ]

    def _create_prompt(self, caption: str, transformation_type: str = None) -> str:
        """
        Create a prompt for scenario generation

        Args:
            caption: Original image caption
            transformation_type: Type of transformation to apply (optional)

        Returns:
            Formatted prompt
        """
        # Select random transformation if not specified
        if transformation_type is None:
            transformation_type = random.choice([t[0] for t in self.transformations])

        # Get transformation options
        changes = None
        for trans_type, options in self.transformations:
            if trans_type == transformation_type:
                changes = options
                break

        if changes is None:
            changes = ["something different"]

        change = random.choice(changes)

        # Create prompt using template
        template = random.choice(self.templates)
        prompt = f"Generate a creative what-if scenario: {caption}. Transform it with: {change}"

        return prompt

    def generate_scenario(
        self,
        caption: str,
        transformation_type: str = None,
        **generation_kwargs
    ) -> str:
        """
        Generate a what-if scenario from a caption

        Args:
            caption: Original image caption
            transformation_type: Type of transformation (optional)
            **generation_kwargs: Additional generation parameters

        Returns:
            Generated what-if scenario
        """
        # Create prompt
        prompt = self._create_prompt(caption, transformation_type)

        # Prepare generation config
        gen_config = SCENARIO_GEN_CONFIG.copy()
        gen_config.update(generation_kwargs)
        gen_config["num_return_sequences"] = 1  # Single scenario

        # Tokenize
        inputs = self.tokenizer(
            prompt,
            return_tensors="pt",
            max_length=512,
            truncation=True,
            padding=True
        )
        inputs = {k: v.to(DEVICE) for k, v in inputs.items()}

        # Generate
        with torch.no_grad():
            output_ids = self.model.generate(
                **inputs,
                max_length=gen_config["max_length"],
                min_length=gen_config["min_length"],
                num_beams=gen_config["num_beams"],
                temperature=gen_config["temperature"],
                top_k=gen_config["top_k"],
                top_p=gen_config["top_p"],
                repetition_penalty=gen_config["repetition_penalty"],
                num_return_sequences=gen_config["num_return_sequences"]
            )

        # Decode
        scenario = self.tokenizer.decode(output_ids[0], skip_special_tokens=True)

        return scenario

    def generate_multiple_scenarios(
        self,
        caption: str,
        num_scenarios: int = 3,
        diverse: bool = True,
        **generation_kwargs
    ) -> List[str]:
        """
        Generate multiple what-if scenarios

        Args:
            caption: Original image caption
            num_scenarios: Number of scenarios to generate
            diverse: Whether to use different transformation types
            **generation_kwargs: Additional generation parameters

        Returns:
            List of generated scenarios
        """
        scenarios = []

        if diverse:
            # Use different transformation types for diversity
            trans_types = [t[0] for t in self.transformations]
            random.shuffle(trans_types)

            for i in range(num_scenarios):
                trans_type = trans_types[i % len(trans_types)]
                scenario = self.generate_scenario(caption, trans_type, **generation_kwargs)
                scenarios.append(scenario)
        else:
            # Generate multiple scenarios with same approach
            for _ in range(num_scenarios):
                scenario = self.generate_scenario(caption, **generation_kwargs)
                scenarios.append(scenario)

        return scenarios

    def generate_structured_scenarios(
        self,
        caption: str,
        **generation_kwargs
    ) -> Dict[str, str]:
        """
        Generate structured what-if scenarios covering different aspects

        Args:
            caption: Original image caption
            **generation_kwargs: Additional generation parameters

        Returns:
            Dictionary mapping transformation type to scenario
        """
        scenarios = {}

        for trans_type, _ in self.transformations:
            scenario = self.generate_scenario(caption, trans_type, **generation_kwargs)
            scenarios[trans_type] = scenario

        return scenarios

    def enhance_caption_creatively(
        self,
        caption: str,
        style: str = "creative",
        **generation_kwargs
    ) -> str:
        """
        Enhance a caption with creative additions

        Args:
            caption: Original caption
            style: Enhancement style (creative, dramatic, whimsical, etc.)
            **generation_kwargs: Additional generation parameters

        Returns:
            Enhanced caption
        """
        style_prompts = {
            "creative": f"Enhance this description creatively: {caption}",
            "dramatic": f"Make this description more dramatic and intense: {caption}",
            "whimsical": f"Add whimsical and magical elements to: {caption}",
            "detailed": f"Add vivid sensory details to: {caption}",
            "poetic": f"Transform into a poetic description: {caption}"
        }

        prompt = style_prompts.get(style, style_prompts["creative"])

        # Tokenize
        inputs = self.tokenizer(
            prompt,
            return_tensors="pt",
            max_length=512,
            truncation=True,
            padding=True
        )
        inputs = {k: v.to(DEVICE) for k, v in inputs.items()}

        # Prepare generation config
        gen_config = SCENARIO_GEN_CONFIG.copy()
        gen_config.update(generation_kwargs)

        # Generate
        with torch.no_grad():
            output_ids = self.model.generate(
                **inputs,
                max_length=gen_config["max_length"],
                min_length=gen_config["min_length"],
                num_beams=gen_config["num_beams"],
                temperature=gen_config["temperature"],
                top_k=gen_config["top_k"],
                top_p=gen_config["top_p"],
                repetition_penalty=gen_config["repetition_penalty"]
            )

        # Decode
        enhanced = self.tokenizer.decode(output_ids[0], skip_special_tokens=True)

        return enhanced


def demo():
    """Demo function to test scenario generation"""
    print("=" * 80)
    print("What-If Scenario Generator Demo")
    print("=" * 80)

    # Initialize generator
    generator = ScenarioGenerator()

    # Sample captions
    test_captions = [
        "A cat sitting on a red chair in a cozy room",
        "A cartoon character flying through the sky with balloons",
        "A peaceful landscape with mountains and a lake",
    ]

    for i, caption in enumerate(test_captions, 1):
        print(f"\n{'='*80}")
        print(f"Test {i}")
        print(f"{'='*80}")
        print(f"\nOriginal Caption: {caption}")

        # Generate single scenario
        print("\n--- Single What-If Scenario ---")
        scenario = generator.generate_scenario(caption)
        print(scenario)

        # Generate multiple diverse scenarios
        print("\n--- Multiple Diverse Scenarios ---")
        scenarios = generator.generate_multiple_scenarios(caption, num_scenarios=3)
        for j, s in enumerate(scenarios, 1):
            print(f"{j}. {s}")

        # Generate structured scenarios
        print("\n--- Structured Scenarios by Type ---")
        structured = generator.generate_structured_scenarios(caption)
        for trans_type, scenario in list(structured.items())[:3]:  # Show first 3
            print(f"{trans_type.capitalize()}: {scenario}")


if __name__ == "__main__":
    demo()
