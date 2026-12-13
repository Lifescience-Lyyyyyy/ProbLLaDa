from types import SimpleNamespace

import torch
from torch import nn

from probllada.p2fix.decision import gaussian_flip
from probllada.p2fix.probes import OnlineMoments, embedding_moments, forward_hidden, full_mc, probing


class Toy(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = nn.ModuleDict({
            "wte": nn.Embedding(32, 8), "blocks": nn.ModuleList([nn.Linear(8, 8)]),
            "ln_f": nn.Identity(),
        })
        self.model = SimpleNamespace(transformer=self.backbone)
        self.head = nn.Linear(8, 32)

    def forward(self, tokens, use_cache=False):
        h = self.backbone.wte(tokens)
        h = self.backbone.blocks[0](h + h.mean(dim=1, keepdim=True))
        return SimpleNamespace(logits=self.head(self.backbone.ln_f(h)))


@torch.inference_mode()
def test_online_mc_matches_batch_and_protects_targets():
    torch.manual_seed(7)
    model = Toy().eval()
    tokens = torch.tensor([1, 0, 2, 3, 0])
    editable = torch.tensor([0, 1, 1, 1, 1], dtype=torch.bool)
    targets = tokens.eq(0)
    anchor_logits, anchor = forward_hidden(model, tokens[None], (0,))
    probe = probing("context", tokens, editable, targets, 0, torch.ones(5), torch.zeros(5), 0.5)
    manual_rng = torch.Generator().manual_seed(9)
    draw = probe.draw(tokens, anchor_logits[0].argmax(-1), 0, 8, manual_rng)
    assert draw[:, targets | ~editable].eq(tokens[targets | ~editable]).all()
    _, hidden = forward_hidden(model, draw, (0,))
    estimate = full_mc(model, tokens, anchor_logits[0], anchor["final"][0], targets, probe, mask_id=0,
                       prefixes=(4, 8), depths=(0,), batch_size=4, seed=9)
    torch.testing.assert_close(estimate[8]["moments"]["final"][1], hidden["final"].var(dim=0))
    assert (estimate[8]["scores"]["probe_mi"] >= 0).all()


def test_mixture_factors_and_zero_variance_decision():
    embedding = torch.tensor([[0., 0.], [1., 2.], [3., 4.]])
    clean = torch.tensor([[1, 2], [1, 2]])
    p = torch.full((2, 2), 0.5)
    mean, lex, corr = embedding_moments(embedding, clean, p, torch.tensor([0, 1]),
                                        torch.tensor([True, False]), 0, 0.25)
    support = torch.tensor([0.25, 0.375, 0.375])
    expected = (embedding * support[:, None]).sum(dim=0)
    var = ((embedding - expected).square() * support[:, None]).sum(dim=0)
    torch.testing.assert_close(mean[0], expected)
    torch.testing.assert_close(lex[0].square().sum(dim=0) + corr[0].square(), var)
    samples = torch.multinomial(support, 32768, replacement=True, generator=torch.Generator().manual_seed(19))
    torch.testing.assert_close(embedding[samples].mean(0), mean[0], atol=0.025, rtol=0)
    torch.testing.assert_close(embedding[samples].var(0), var, atol=0.035, rtol=0)
    assert lex[1].count_nonzero() == corr[1].count_nonzero() == 0
    assert torch.equal(gaussian_flip(torch.tensor([0., 1., -1.]), torch.zeros(3)),
                       torch.tensor([0., 0., 1.]))
    moment = OnlineMoments()
    moment.update(embedding[:2])
    moment.update(embedding[2:])
    torch.testing.assert_close(moment.variance(), embedding.var(dim=0))
