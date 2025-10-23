import re
import random
from typing import List, Dict, Any

class PostProcessor:
    """
    Applies rule-based transformations for lightweight text humanization.
    """

    def __init__(self):
        self.filler_words = ["well", "you know", "like", "actually", "basically"]
        self.hedging_words = ["maybe", "probably", "it seems", "I think", "perhaps"]
        self.transitions = ["also", "and", "but", "so", "then", "however"]

    def humanize_text(self, text: str, rules: Dict[str, Any] = None) -> str:
        """
        Apply humanization transformations to text.

        Args:
            text: Input text to humanize
            rules: Dictionary of transformation rules

        Returns:
            Humanized text
        """
        if rules is None:
            rules = {
                "add_fillers": True,
                "add_hedging": True,
                "vary_sentence_length": True,
                "add_contractions": True,
                "randomize_structure": False
            }

        processed_text = text

        if rules.get("add_contractions", False):
            processed_text = self._add_contractions(processed_text)

        if rules.get("vary_sentence_length", False):
            processed_text = self._vary_sentence_length(processed_text)

        if rules.get("add_fillers", False):
            processed_text = self._add_filler_words(processed_text)

        if rules.get("add_hedging", False):
            processed_text = self._add_hedging(processed_text)

        if rules.get("randomize_structure", False):
            processed_text = self._randomize_sentence_structure(processed_text)

        return processed_text

    def _add_contractions(self, text: str) -> str:
        """Replace formal phrases with contractions."""
        contractions = {
            r'\bdo not\b': "don't",
            r'\bcannot\b': "can't",
            r'\bwill not\b': "won't",
            r'\bshould not\b': "shouldn't",
            r'\bwould not\b': "wouldn't",
            r'\bhave not\b': "haven't",
            r'\bhas not\b': "hasn't",
            r'\bit is\b': "it's",
            r'\bI am\b': "I'm",
            r'\bwe are\b': "we're",
            r'\bthey are\b': "they're",
            r'\bthat is\b': "that's",
            r'\bthere is\b': "there's"
        }

        for pattern, replacement in contractions.items():
            text = re.sub(pattern, replacement, text, flags=re.IGNORECASE)

        return text

    def _vary_sentence_length(self, text: str) -> str:
        """Vary sentence length by combining or splitting sentences."""
        sentences = re.split(r'(?<=[.!?])\s+', text.strip())

        if len(sentences) < 2:
            return text

        # Randomly combine short sentences
        processed_sentences = []
        i = 0
        while i < len(sentences):
            current_sentence = sentences[i].strip()

            # 30% chance to combine with next sentence if both are short
            if (i + 1 < len(sentences) and
                len(current_sentence.split()) < 15 and
                len(sentences[i + 1].split()) < 15 and
                random.random() < 0.3):
                next_sentence = sentences[i + 1].strip()
                # Change period to comma for combination
                if current_sentence.endswith('.'):
                    current_sentence = current_sentence[:-1] + ','
                combined = f"{current_sentence} {next_sentence.lower()}"
                processed_sentences.append(combined)
                i += 2
            else:
                processed_sentences.append(current_sentence)
                i += 1

        return ' '.join(processed_sentences)

    def _add_filler_words(self, text: str) -> str:
        """Add filler words at natural positions."""
        sentences = re.split(r'(?<=[.!?])\s+', text.strip())

        processed_sentences = []
        for sentence in sentences:
            words = sentence.split()
            if len(words) > 10 and random.random() < 0.4:
                # Insert filler word after subject or at natural break
                insert_pos = random.randint(2, len(words) - 2)
                filler = random.choice(self.filler_words)
                words.insert(insert_pos, filler)
            processed_sentences.append(' '.join(words))

        return ' '.join(processed_sentences)

    def _add_hedging(self, text: str) -> str:
        """Add hedging language for realism."""
        sentences = re.split(r'(?<=[.!?])\s+', text.strip())

        processed_sentences = []
        for sentence in sentences:
            if len(sentence.split()) > 8 and random.random() < 0.3:
                hedge = random.choice(self.hedging_words)
                # Insert hedge at the beginning or after first few words
                words = sentence.split()
                insert_pos = random.randint(0, min(3, len(words)))
                words.insert(insert_pos, hedge)
                sentence = ' '.join(words)

            processed_sentences.append(sentence)

        return ' '.join(processed_sentences)

    def _randomize_sentence_structure(self, text: str) -> str:
        """Randomly reorder clauses within sentences."""
        sentences = re.split(r'(?<=[.!?])\s+', text.strip())

        processed_sentences = []
        for sentence in sentences:
            # Simple clause reordering for compound sentences
            if ',' in sentence and random.random() < 0.5:
                parts = sentence.split(',', 1)
                if len(parts) == 2:
                    # Swap clauses
                    sentence = f"{parts[1].strip()}, {parts[0].strip()}"

            processed_sentences.append(sentence)

        return ' '.join(processed_sentences)

def randomize_sentence_length(text: str) -> str:
    """
    Standalone function to vary sentence length.

    Args:
        text: Input text

    Returns:
        Text with varied sentence lengths
    """
    processor = PostProcessor()
    return processor._vary_sentence_length(text)
