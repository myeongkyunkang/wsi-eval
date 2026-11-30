import torch
import torch.nn as nn

from modules.encoder_decoder import EncoderDecoder


class VQA_model(nn.Module):
    def __init__(self, args, tokenizer, text_extractor):
        super(VQA_model, self).__init__()
        self.tokenizer = tokenizer
        self.text_extractor = text_extractor

        self.fc = nn.Sequential(nn.LayerNorm(1723), nn.Linear(1723, args.d_model), nn.Linear(args.d_model, args.n_classes))

        print('use backbone: default')
        self.backbone = EncoderDecoder(args, tokenizer)

        self.forward = self.forward_brca
        self.freeze_extractor()

    def forward_brca(self, images, question_ids, question_masks, mode='sample'):

        img_embeddings = images  # shape 1*N*384

        truncate = int(torch.sum(question_masks))
        question_ids, question_masks = question_ids[:, :truncate], question_masks[:, :truncate]
        q_embeddings = self.text_extractor.encode_text(token_ids=question_ids, attention_mask=question_masks)
        q_embeddings[0, -1] = self.tokenizer.tokenizer_question.token2idx['<sep>']
        q_embeddings = self.backbone.model.tgt_embed(q_embeddings)
        q_embeddings = q_embeddings[question_masks > 0].unsqueeze(0)

        if mode == 'sample':
            output, _ = self.backbone(att_feats=img_embeddings, q_feats=q_embeddings, mode='sample')
        else:
            raise ValueError
        return output

    def freeze_extractor(self):
        for param in self.text_extractor.parameters():
            param.requires_grad = False
