import torch.nn as nn


class ScratchTextExtractor(nn.Module):
    def encode_text(self, token_ids, attention_mask=None):
        return token_ids


def create_text_extractor():
    return ScratchTextExtractor()
