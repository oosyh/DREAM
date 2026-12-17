"""Task-valued multiscale evidence and conditional completion. No teachers.
Observed inputs and original padding are the complete inference contract.
Paired region erasures are used only by training_objective.
"""

from types import SimpleNamespace
import math
import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence
from transformers import BertModel, BertConfig
from .config import ModelConfig


def mlp(a, h, b):
    return nn.Sequential(nn.Linear(a, h), nn.GELU(), nn.Linear(h, b))


def mean_mask(x, v):
    return (x * v.to(x.dtype)).sum() / v.sum().clamp_min(1)


def polarity_risk(logit, y, positive_at_zero=True, neutral_weight=1.0):
    target = (y >= 0) if positive_at_zero else (y > 0)
    loss = F.binary_cross_entropy_with_logits(logit, target.to(logit.dtype), reduction="none")
    if neutral_weight != 1.0:
        return loss * torch.where(
            y == 0, torch.full_like(loss, neutral_weight), torch.ones_like(loss)
        )
    return loss


def pool_mask(x, v):
    return (x * v[..., None]).sum(1) / v.sum(1)[:, None].clamp_min(1)


class ContentPool(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.score = nn.Sequential(nn.LayerNorm(d), mlp(d, d, 1))

    def weights(self, x, v):
        a = self.score(x).squeeze(-1).masked_fill(~v, -1e4).softmax(1) * v
        return a / a.sum(1, keepdim=True).clamp_min(1e-8)

    def forward(self, x, v):
        return (x * self.weights(x, v)[..., None]).sum(1)


class Encoder(nn.Module):
    def __init__(self, d=128, config=None, *, vocab_size=None):
        super().__init__()
        config = config or ModelConfig()
        # The release includes the full fine-tuned encoder. No Hub access is needed.
        if vocab_size is None:
            self.bert = BertModel.from_pretrained(config.bert, local_files_only=True)
        else:
            self.bert = BertModel(BertConfig(vocab_size=vocab_size))
        self.text_project = nn.Linear(768, d)
        self.av_project = nn.ModuleList(
            [
                nn.Sequential(nn.Linear(n, d), nn.GELU(), nn.LayerNorm(d))
                for n in (config.audio_dim, config.vision_dim)
            ]
        )
        self.temporal = nn.ModuleList(
            [
                nn.GRU(d, d // 2, 2, batch_first=True, bidirectional=True, dropout=0.0)
                for _ in range(2)
            ]
        )
        self.norm = nn.ModuleList([nn.LayerNorm(d) for _ in range(2)])
        if config.vision_rms is not None:
            self.register_buffer(
                "vision_feature_rms", torch.tensor(config.vision_rms, dtype=torch.float32)
            )

    def one(self, b, i):
        dev = next(self.parameters()).device
        if i == 0:
            t = b["text_m"].to(dev)
            v = t[:, 1].bool()
            h = self.bert(
                input_ids=t[:, 0].long(), attention_mask=t[:, 1], token_type_ids=t[:, 2].long()
            ).last_hidden_state
            return self.text_project(h) * v[..., None], v
        name = ("audio", "vision")[i - 1]
        x = b[name + "_m"].to(dev)
        if i == 2 and hasattr(self, "vision_feature_rms"):
            x = x / self.vision_feature_rms
        v = ~b[name + "_padding_mask"][:, 1:].to(dev).bool()
        assert x.shape[:2] == v.shape
        h = self.av_project[i - 1](x)
        ref = self.av_project[i - 1](torch.zeros_like(x))
        # Separate local observations before a bidirectional recurrent model
        # distributes a short fragment's effect across the whole sequence.
        return (h - ref) * v[..., None], v

    def temporal_pair(self, state, observed, v, i):
        b, t, d = state.shape
        lengths = ((torch.arange(t, device=state.device)[None] + 1) * v).amax(1).clamp_min(1)
        joined = torch.cat((state, observed, torch.zeros_like(observed)), 0)
        packed = pack_padded_sequence(
            joined, lengths.repeat(3).cpu(), batch_first=True, enforce_sorted=False
        )
        packed, _ = self.temporal[i](packed)
        z, _ = pad_packed_sequence(packed, batch_first=True, total_length=t)
        z = self.norm[i](z)
        return (z[:b] - z[2 * b :]) * v[..., None], (z[b : 2 * b] - z[2 * b :]) * v[..., None]

    def forward(self, b):
        pairs = [self.one(b, i) for i in range(3)]
        return dict(content=[p[0] for p in pairs], valid=[p[1] for p in pairs])


class MultiscaleSplit(nn.Module):
    """Length-preserving normalized local operators; H=G+sum(E_s) exactly.
    Positive symmetric stencils use original padding only. Routes are soft
    task-benefit estimators, not entropy, noise labels, or fixed cardinality.
    """

    use_lifting = True

    def __init__(self, d=128, levels=3):
        super().__init__()
        self.levels = levels
        self.kernel_logits = nn.Parameter(torch.zeros(levels, 2))
        self.lifting = nn.ModuleList(
            [nn.Sequential(nn.LayerNorm(3 * d), mlp(3 * d, d, d)) for _ in range(levels)]
        )
        for f in self.lifting:
            nn.init.zeros_(f[1][-1].weight)
            nn.init.zeros_(f[1][-1].bias)
        self.route = nn.ModuleList(
            [nn.Sequential(nn.LayerNorm(3 * d), mlp(3 * d, d, 1)) for _ in range(levels)]
        )

    def smooth(self, x, v, s):
        step = 2**s
        # Independent learnable center and tied left/right weight.
        raw = self.kernel_logits[s]
        k = torch.stack((raw[0], raw[1], raw[0])).softmax(0)
        xt = x.transpose(1, 2)
        weight = k.view(1, 1, 3).expand(x.shape[-1], 1, 3)
        num = F.conv1d(xt, weight, padding=step, dilation=step, groups=x.shape[-1])
        den = F.conv1d(v[:, None].to(x.dtype), k.view(1, 1, 3), padding=step, dilation=step)
        return (num / den.clamp_min(1e-8)).transpose(1, 2) * v[..., None]

    def forward(self, h, v):
        a = h * v[..., None]
        events = []
        routes = []
        detail = []
        for s in range(self.levels):
            average = self.smooth(a, v, s)
            # A contextual embedding may distribute a key word's effect over
            # many positions. Semantic lifting can move such a response into
            # the detail stream even when it is temporally smooth.
            low = (
                (average + self.lifting[s](torch.cat((a, average, a - average), -1))) * v[..., None]
                if self.use_lifting
                else average * v[..., None]
            )
            d = (a - low) * v[..., None]
            q = self.route[s](torch.cat((h, low, d), -1)).sigmoid() * v[..., None]
            events.append(q * d)
            routes.append(q.squeeze(-1))
            detail.append(d)
            a = low
        g = h - sum(events)
        return dict(global_sequence=g * v[..., None], events=events, routes=routes, details=detail)


class _InitializationOrder(nn.Module):
    """Consume the original RNG draws before initializing the task heads.

    This temporary module preserves seed-level training equivalence. Its weights
    are discarded immediately and never enter the optimizer or a checkpoint.
    """

    def __init__(self, d=128, levels=3):
        super().__init__()
        self.d = d
        self.levels = levels
        self.query = nn.ModuleList(
            [nn.Sequential(nn.LayerNorm(2 * d), nn.Linear(2 * d, d, bias=False)) for _ in range(3)]
        )
        self.key = nn.ModuleList([nn.Linear((levels + 1) * d, d, bias=False) for _ in range(3)])
        self.value = nn.ModuleList([nn.Linear(2 * levels * d, d, bias=False) for _ in range(3)])
        self.null_key = nn.Parameter(torch.zeros(3, 1, d))
        self.proposal = nn.ModuleList([nn.Linear(d, d, bias=False) for _ in range(3)])
        self.assess = nn.ModuleList(
            [nn.Sequential(nn.LayerNorm(3 * d), mlp(3 * d, d, d)) for _ in range(3)]
        )
        self.gap = nn.ModuleList([nn.Linear(d, levels) for _ in range(3)])
        self.uncertainty = nn.ModuleList([nn.Linear(d, levels) for _ in range(3)])
        self.pool = nn.ModuleList([ContentPool(d) for _ in range(3)])


class ConditionalFusion(nn.Module):
    """Shared sentiment map with typed global/local/cross-modal access.
    Visible evidence combines global interactions and modality-local effects.
    The exchange module supplies local cross-modal conditional increments.
    """

    def __init__(self, d=128):
        super().__init__()
        self.d = d
        self.text_head = nn.Sequential(nn.LayerNorm(d), mlp(d, 64, 1))
        self.context = nn.Linear(d, d)
        self.av_evidence = nn.ModuleList([nn.Linear(d, d, bias=False) for _ in range(2)])
        self.av_marginal = nn.ModuleList([nn.Linear(d, 1, bias=False) for _ in range(2)])
        self.av_cross = nn.ModuleList([nn.Linear(d, d, bias=False) for _ in range(2)])
        self.gate = nn.Sequential(nn.LayerNorm(9 * d), mlp(9 * d, d, 1))
        self.gap_strength = nn.Parameter(torch.zeros(()))
        self.uncertainty_strength = nn.Parameter(torch.zeros(()))
        with torch.random.fork_rng(devices=[]):
            self.joint_intensity = nn.Sequential(nn.LayerNorm(6 * d), mlp(6 * d, d, 1))
            self.marginal_intensity = nn.ModuleList(
                [nn.Sequential(nn.LayerNorm(d), mlp(d, 64, 1)) for _ in range(3)]
            )

    def polarity_unimodal(self, i, x, freeze=False):
        if i > 0:
            head = self.av_marginal[i - 1]
            return F.linear(x, head.weight.detach() if freeze else head.weight).squeeze(-1)
        if not freeze:
            return self.text_head(x).squeeze(-1)
        norm = self.text_head[0]
        first = self.text_head[1][0]
        last = self.text_head[1][2]
        x = F.layer_norm(
            x, norm.normalized_shape, norm.weight.detach(), norm.bias.detach(), norm.eps
        )
        x = F.gelu(F.linear(x, first.weight.detach(), first.bias.detach()))
        return F.linear(x, last.weight.detach(), last.bias.detach()).squeeze(-1)

    def latent_potential(self, z):
        pred = sum(self.polarity_unimodal(i, z[:, i]) for i in range(3))
        ctx = self.context(z[:, 0]).tanh()
        pred = pred + sum(
            (f(z[:, i + 1]) * ctx).sum(-1) / math.sqrt(self.d)
            for i, f in enumerate(self.av_evidence)
        )
        pred = pred + (self.av_cross[0](z[:, 1]) * self.av_cross[1](z[:, 2])).sum(-1) / math.sqrt(
            self.d
        )
        return pred

    def latent_read(self, g, e):
        # Global context can interact directly. Local cross-modal relations
        # must pass through the exchange module instead of being consumed
        # here and then redundantly requested as a post-fusion correction.
        base = self.latent_potential(g)
        local = sum(
            self.polarity_unimodal(i, g[:, i] + e[:, i]) - self.polarity_unimodal(i, g[:, i])
            for i in range(3)
        )
        return base + local

    def unimodal(self, i, x, freeze=False):
        logit = self.polarity_unimodal(i, x, freeze=freeze)
        head = self.marginal_intensity[i]
        if freeze:
            params = {n: p.detach() for n, p in head.named_parameters()}
            raw = torch.func.functional_call(head, params, (x,))
        else:
            raw = head(x)
        intensity = F.softplus(raw.squeeze(-1))
        return intensity * torch.tanh(logit / 2)

    def factors(self, g, e):
        logit = self.latent_read(g, e)
        intensity = F.softplus(self.joint_intensity(torch.cat((g, e), -1).flatten(1)).squeeze(-1))
        return intensity * torch.tanh(logit / 2), logit, intensity

    def read(self, g, e):
        return self.factors(g, e)[0]

    def potential(self, g):
        return self.read(g, torch.zeros_like(g))


class SummaryEvidenceExchange(nn.Module):
    """Two donor summaries and a null per receiver, in the task-head space."""

    def __init__(self, d=128):
        super().__init__()
        self.d = d
        self.query = nn.ModuleList(
            [nn.Sequential(nn.LayerNorm(2 * d), nn.Linear(2 * d, d, bias=False)) for _ in range(3)]
        )
        self.key = nn.ModuleList(
            [nn.Sequential(nn.LayerNorm(2 * d), nn.Linear(2 * d, d, bias=False)) for _ in range(3)]
        )
        self.value = nn.ModuleList([nn.Linear(d, d, bias=False) for _ in range(3)])
        self.output = nn.ModuleList([nn.Linear(d, d, bias=False) for _ in range(3)])
        self.null_key = nn.Parameter(torch.zeros(3, d))
        for layer in list(self.value) + list(self.output):
            nn.init.eye_(layer.weight)


class NormalizedSummaryEvidenceExchange(SummaryEvidenceExchange):
    """Content direction controls routing; a zero log-score is the null."""

    def __init__(self, d=128):
        super().__init__(d)
        # A modality-specific affine prior keeps queries/keys defined when
        # the observed summary is zero. It is not a missingness indicator.
        for family in (self.query, self.key):
            for stack in family:
                old = stack[-1]
                new = nn.Linear(old.in_features, old.out_features, bias=True)
                with torch.no_grad():
                    new.weight.copy_(old.weight)
                stack[-1] = new
        del self.null_key

    def forward(self, g, e, donor_multiplier=None):
        b = len(g)
        h = self.d // 4
        queries = [self.query[i](torch.cat((g[:, i], e[:, i]), -1)) for i in range(3)]
        keys = [self.key[i](torch.cat((g[:, i], e[:, i]), -1)) for i in range(3)]
        vals = [self.value[i](e[:, i]) for i in range(3)]
        if donor_multiplier is not None:
            vals = [x * donor_multiplier[i] for i, x in enumerate(vals)]
        messages = []
        weights = []
        for i in range(3):
            donors = [j for j in range(3) if j != i]
            q = queries[i].reshape(b, 4, h)
            k = torch.stack([keys[j] for j in donors], 1).reshape(b, 2, 4, h).transpose(1, 2)
            eps = torch.finfo(q.dtype).eps
            q = F.normalize(q, dim=-1, eps=eps)
            k = F.normalize(k, dim=-1, eps=eps)
            # For independent unit directions, dot-product variance is 1/h.
            # sqrt(h) gives unit reference variance; no temperature search.
            donor_logits = (q[:, :, None] * k).sum(-1) * math.sqrt(h)
            logits = torch.cat((torch.zeros_like(donor_logits[:, :, :1]), donor_logits), -1)
            attention = logits.softmax(-1)
            v = torch.stack([torch.zeros_like(vals[i])] + [vals[j] for j in donors], 1)
            v = v.reshape(b, 3, 4, h).transpose(1, 2)
            context = (attention[..., None] * v).sum(2).reshape(b, self.d)
            messages.append(self.output[i](context))
            weights.append(attention)
        return dict(messages=torch.stack(messages, 1), weights=torch.stack(weights, 1))


class LocalEvidenceMemoryExchange(NormalizedSummaryEvidenceExchange):
    """Choose original donor summary or real local evidence, with a summary reference."""

    local_enabled = True
    use_q_prior = True
    use_local_compatibility = True

    def __init__(self, d=128):
        super().__init__(d)
        with torch.random.fork_rng(devices=[]):
            self.memory_key = nn.ModuleList(
                [nn.Sequential(nn.LayerNorm(2 * d), nn.Linear(2 * d, d)) for _ in range(3)]
            )
            self.memory_value = nn.ModuleList([nn.Linear(d, d, bias=False) for _ in range(3)])
            # Independent normally initialized local coordinates; no V_j R_j chain.

    def forward(self, g, e, pieces=None, valid=None):
        base = super().forward(g, e)
        B = len(g)
        heads = 4
        width = self.d // heads
        if pieces is None or not self.local_enabled:
            zero = torch.zeros_like(base["messages"])
            return dict(
                **base,
                summary_messages=base["messages"],
                local_messages=zero,
                local_selected_messages=zero,
                reference_selected_messages=base["messages"],
                local_weights=[[] for _ in range(3)],
                reference_weights=torch.ones(B, 3, heads, 2, device=g.device, dtype=g.dtype),
            )
        values = []
        keys = []
        log_priors = []
        summary_values = []
        for j in range(3):
            v = valid[j].clone()
            if j == 0:
                pos = torch.arange(v.shape[1], device=v.device)[None]
                length = ((pos + 1) * v).amax(1)
                v = v & (pos > 0) & (pos < length[:, None] - 1)
            S = len(pieces[j]["details"])
            detail = torch.stack(pieces[j]["details"], 1)
            routes = torch.stack(pieces[j]["routes"], 1)
            values.append(
                self.memory_value[j](S * detail).reshape(B, -1, heads, width).transpose(1, 2)
            )
            slow = pieces[j]["global_sequence"][:, None].expand(-1, S, -1, -1)
            kk = self.memory_key[j](torch.cat((slow, detail), -1))
            keys.append(
                F.normalize(
                    kk.reshape(B, -1, heads, width).transpose(1, 2),
                    dim=-1,
                    eps=torch.finfo(kk.dtype).eps,
                )
            )
            support = (
                v[:, None, :].expand_as(routes) & (routes > 0)
                if self.use_q_prior
                else v[:, None, :].expand_as(routes)
            )
            count = (S * v.sum(1)).clamp_min(1).to(routes.dtype)
            # Clamping before log avoids log(0) backward NaNs; masked zero-q atoms have no mass.
            prior = (
                routes.clamp_min(torch.finfo(routes.dtype).tiny).log() - count.log()[:, None, None]
                if self.use_q_prior
                else torch.zeros_like(routes) - count.log()[:, None, None]
            )
            log_priors.append(prior.masked_fill(~support, float("-inf")).reshape(B, -1))
            summary_values.append(self.value[j](e[:, j]).reshape(B, heads, width))
        messages = []
        local_messages = []
        reference_messages = []
        local_weights = []
        reference_weights = []
        for i in range(3):
            query = self.query[i](torch.cat((g[:, i], e[:, i]), -1)).reshape(B, heads, width)
            query = F.normalize(query, dim=-1, eps=torch.finfo(query.dtype).eps)
            local = torch.zeros_like(query)
            reference = torch.zeros_like(query)
            weights_i = []
            refs_i = []
            for slot, j in enumerate(j for j in range(3) if j != i):
                score = (query[:, :, None] * keys[j]).sum(-1) * (
                    math.sqrt(width) if self.use_local_compatibility else 0.0
                ) + log_priors[j][:, None]
                logits = torch.cat(
                    (torch.zeros(B, heads, 1, device=g.device, dtype=g.dtype), score), -1
                )
                probabilities = logits.softmax(-1)
                ref = probabilities[..., 0]
                weights = probabilities[..., 1:]
                outer = base["weights"][:, i, :, slot + 1, None]
                reference = reference + outer * ref[..., None] * summary_values[j]
                local = local + outer * (weights[..., None] * values[j]).sum(2)
                weights_i.append(weights)
                refs_i.append(ref)
            messages.append(self.output[i]((reference + local).reshape(B, self.d)))
            local_messages.append(self.output[i](local.reshape(B, self.d)))
            reference_messages.append(self.output[i](reference.reshape(B, self.d)))
            local_weights.append(weights_i)
            reference_weights.append(torch.stack(refs_i, -1))
        result = torch.stack(messages, 1)
        return dict(
            messages=result,
            weights=base["weights"],
            summary_messages=base["messages"],
            local_messages=result - base["messages"],
            local_weights=local_weights,
            reference_weights=torch.stack(reference_weights, 1),
            local_selected_messages=torch.stack(local_messages, 1),
            reference_selected_messages=torch.stack(reference_messages, 1),
        )


def matched_deletion_regions(observed, valid, recipient, width):
    """TRAIN-only matching: same valid width and new deletion count, different changes."""
    bsz, t = valid.shape
    pos = torch.arange(t, device=valid.device)[None]
    lengths = ((pos + 1) * valid).amax(1).clamp_min(1)
    eligible = valid.clone()
    if recipient == 0:
        eligible = eligible & (pos > 0) & (pos < lengths[:, None] - 1)
    changed = (observed[:, 0] != 100) if recipient == 0 else (observed != 0).any(-1)
    changed = changed.to(valid.device) & eligible
    center_a = (torch.rand(bsz, device=valid.device) * lengths).long()
    a = ((pos - center_a[:, None]).abs() <= width // 2) & eligible
    kernel = torch.ones(1, 1, width, device=valid.device)

    def counts(x):
        return F.conv1d(x[:, None].float(), kernel, padding=width // 2).squeeze(1)

    all_new = counts(changed)
    all_size = counts(eligible)
    overlap = counts(changed & a)
    n = (changed & a).sum(1)
    size = a.sum(1)
    choices = (
        (pos < lengths[:, None])
        & (all_new == n[:, None])
        & (all_size == size[:, None])
        & (overlap < n[:, None])
        & (n[:, None] > 0)
    )
    options = choices.sum(1)
    paired = options > 0
    rank = (torch.rand(bsz, device=valid.device) * options.clamp_min(1)).long()
    center_b = ((choices.cumsum(1) > rank[:, None]) & choices).long().argmax(1)
    center_b = torch.where(paired, center_b, center_a)
    b = ((pos - center_b[:, None]).abs() <= width // 2) & eligible
    return a, b, paired, n, (changed & b).sum(1)


def matched_regional_risk(q, regions, damage, paired, active):
    """Three weighted comparisons; the zero-damage reference anchors signed utility."""
    scores = []
    for region in regions:
        survival = torch.where(
            region, torch.log1p(-q.clamp(0, 1 - torch.finfo(q.dtype).eps)), torch.zeros_like(q)
        ).sum(1)
        presence = torch.log((-torch.expm1(survival)).clamp_min(torch.finfo(q.dtype).tiny))
        scores.append(presence - survival)
    da, db = [x.detach() for x in damage]
    ra, rb = scores
    differences = [da, db, da - db]
    logits = [ra, rb, ra - rb]
    valid = [active, paired, paired]
    weights = [d.abs() * v for d, v in zip(differences, valid)]
    terms = [w * F.softplus(-d.sign() * z) for w, d, z in zip(weights, differences, logits)]
    loss = sum(x.sum() for x in terms) / sum(w.sum() for w in weights).clamp_min(1e-8)
    with torch.no_grad():
        strict = paired & ((da - db).abs() > 0)
        stats = dict(
            paired_fraction=paired.float().mean(),
            active_deletion_fraction=active.float().mean(),
            paired_damage_gap=mean_mask((da - db).abs(), paired),
            paired_rank_agreement=mean_mask(((ra - rb).sign() == (da - db).sign()).float(), strict),
            paired_rank_coverage=strict.float().mean(),
        )
    return loss, stats


class DREAM(nn.Module):
    """The paper model. Use predict(batch) for inference or training_objective to train."""

    def __init__(self, config=None, *, vocab_size=None):
        config = config or ModelConfig()
        d = config.hidden_dim
        super().__init__()
        self.config = config or ModelConfig(hidden_dim=d)
        self.d = d
        self.levels = self.config.levels
        self.student = Encoder(d, self.config, vocab_size=vocab_size)
        self.split = nn.ModuleList([MultiscaleSplit(d, self.levels) for _ in range(3)])
        for split in self.split:
            split.use_lifting = self.config.use_lifting
        self.global_pool = nn.ModuleList([ContentPool(d) for _ in range(2)])
        _InitializationOrder(d, self.levels)
        self.fusion = ConditionalFusion(d)
        self.register_buffer("training_steps", torch.tensor(0, dtype=torch.long))
        with torch.random.fork_rng(devices=[]):
            self.exchange = LocalEvidenceMemoryExchange(d)
        self.exchange.local_enabled = self.config.local_enabled
        self.exchange.use_q_prior = self.config.use_q_prior
        self.exchange.use_local_compatibility = self.config.use_local_compatibility
        del self.fusion.gate
        del self.fusion.gap_strength
        del self.fusion.uncertainty_strength

    def polarity_risk(self, logit, y):
        return polarity_risk(logit, y, self.config.positive_at_zero, self.config.neutral_weight)

    def decompose(self, enc):
        pieces = [f(h, v) for f, h, v in zip(self.split, enc["content"], enc["valid"])]
        g = []
        e = []
        for i, (p, v) in enumerate(zip(pieces, enc["valid"])):
            state = p["global_sequence"]
            observed = state + sum(p["events"])
            if i == 0:
                gs = state[:, 0]
                zs = observed[:, 0]
            else:
                state_context, observed_context = self.student.temporal_pair(
                    state, observed, v, i - 1
                )
                gs = self.global_pool[i - 1](state_context, v)
                zs = self.global_pool[i - 1](observed_context, v)
            # G+E equals the same observed summary irrespective of routing.
            # Separation cannot damage the existing visible-information path.
            g.append(gs)
            e.append(zs - gs)
        return pieces, torch.stack(g, 1), torch.stack(e, 1)

    def infer_encoded(self, enc, compensate=True):
        pieces, g, e = self.decompose(enc)
        ex = self.exchange(g, e, pieces, enc["valid"]) if compensate else None
        c = ex["messages"] if ex is not None else torch.zeros_like(e)
        pred, logit, intensity = self.fusion.factors(g, e + c)
        visible = self.fusion.read(g, e)
        return dict(
            prediction=pred,
            visible=visible,
            global_prediction=self.fusion.potential(g),
            polarity_logit=logit,
            intensity=intensity,
            pieces=pieces,
            global_features=g,
            local_features=e,
            exchange=ex,
            encoded=enc,
            correction=pred - visible,
        )

    def infer(self, b):
        return self.infer_encoded(self.student(b))

    def predict(self, b):
        return self.infer(b)["prediction"]

    def evaluation_objective(self, b, *, split):
        if self.training or split not in ("valid", "test"):
            raise ValueError("evaluation split/mode")
        p = self.predict(b)
        y = b["labels"]["M"].to(p.device).reshape(-1)
        return SimpleNamespace(prediction=p, loss=F.mse_loss(p, y))

    def forward(self, batch):
        return self.predict(batch)

    def training_objective(self, b, *, split):
        if not self.training or split != "train":
            raise ValueError("training split/mode")
        out = self.infer(b)
        y = b["labels"]["M"].to(out["prediction"].device).reshape(-1)
        mse = F.mse_loss(out["prediction"], y)
        visible = F.mse_loss(out["visible"], y)
        marginal = torch.stack(
            [
                self.fusion.unimodal(i, out["global_features"][:, i] + out["local_features"][:, i])
                for i in range(3)
            ],
            1,
        )
        receiver_loss = F.mse_loss(marginal, y[:, None].expand_as(marginal))
        step = int(self.training_steps)
        recipient = step % 3
        scale = (step // 3) % self.levels
        self.training_steps.add_(1)
        name = ("text", "audio", "vision")[recipient]
        valid = out["encoded"]["valid"][recipient]
        width = (2 ** (scale + 2) - 1) * (1 if recipient == 0 else 5)
        regions_a, regions_b, paired, count_a, count_b = matched_deletion_regions(
            b[name + "_m"], valid, recipient, width
        )
        if not self.config.paired_regions:
            paired = torch.zeros_like(paired)
        regions = [regions_a, regions_b]
        active = count_a > 0
        views = []
        raw = b[name + "_m"]
        mutable = (raw[:, 0] != 100) if recipient == 0 else (raw != 0).any(-1)
        score_regions = [region & mutable.to(valid.device) for region in regions]
        for region in regions:
            changed = dict(b)
            observed = b[name + "_m"].clone()
            rr = region.to(observed.device)
            if recipient == 0:
                observed[:, 0] = torch.where(
                    rr, torch.full_like(observed[:, 0], 100), observed[:, 0]
                )
            else:
                observed = torch.where(rr[..., None], torch.zeros_like(observed), observed)
            changed[name + "_m"] = observed
            views.append(changed)
        self.eval()
        try:
            with torch.no_grad():
                eo = self.student(b)
                oo = self.infer_encoded(eo)
                erased = []
                damage = []
                original_risk = (oo["prediction"] - y).square() + self.polarity_risk(
                    oo["polarity_logit"], y
                )
                for view in views:
                    er = dict(content=list(eo["content"]), valid=list(eo["valid"]))
                    er["content"][recipient], er["valid"][recipient] = self.student.one(
                        view, recipient
                    )
                    result = self.infer_encoded(er)
                    erased.append(er)
                    damage.append(
                        (result["prediction"] - y).square()
                        + self.polarity_risk(result["polarity_logit"], y)
                        - original_risk
                    )
        finally:
            self.train()
        observed_piece = self.split[recipient](eo["content"][recipient].detach(), valid)
        numer = y.sum() * 0
        denom = y.sum() * 0
        for er, dmg, use in zip(erased, damage, [active, paired]):
            piece = self.split[recipient](er["content"][recipient].detach(), valid)
            dh = (er["content"][recipient] - eo["content"][recipient]).square().mean(-1)
            dg = (piece["global_sequence"] - observed_piece["global_sequence"]).square().mean(-1)
            nh = (dh * valid).sum(1) / valid.sum(1).clamp_min(1)
            ng = (dg * valid).sum(1) / valid.sum(1).clamp_min(1)
            weight = dmg.clamp_min(0) * (nh > 1e-8) * use
            numer = numer + ((ng / nh.clamp_min(1e-8)) * weight).sum()
            denom = denom + weight.sum()
        assignment_loss = numer / denom.clamp_min(1e-8)
        route_loss, stats = matched_regional_risk(
            observed_piece["routes"][scale], score_regions, damage, paired, active
        )
        if not self.config.use_assignment:
            assignment_loss = assignment_loss * 0
        if not self.config.use_regional_rank:
            route_loss = route_loss * 0
        auxiliary = (route_loss + receiver_loss + assignment_loss) / 7
        direction = self.polarity_risk(out["polarity_logit"], y).mean()
        magnitude = F.mse_loss(out["intensity"], y.abs())
        factor_loss = direction + self.config.intensity_weight * magnitude
        total = mse + visible + self.config.auxiliary_weight * auxiliary + factor_loss
        losses = dict(
            total=total,
            mse=mse,
            visible_mse=visible,
            auxiliary=auxiliary,
            route=route_loss,
            receiver_mse=receiver_loss,
            assignment=assignment_loss,
            polarity_nll=direction,
            intensity_mse=magnitude,
            factor_loss=factor_loss,
            erasure_benefit=(damage[0].sum() + (damage[1] * paired).sum())
            / (len(y) + paired.sum()),
            correction_rms=out["correction"].detach().square().mean().sqrt(),
            null_mass=out["exchange"]["weights"][..., 0].detach().mean(),
            paired_count_difference=mean_mask((count_a - count_b).abs().float(), paired),
        )
        losses.update(stats)
        return SimpleNamespace(prediction=out["prediction"], losses=losses)
